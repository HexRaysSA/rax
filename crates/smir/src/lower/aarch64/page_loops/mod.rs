//! Loops of linked regions that translate their addresses in front of a page.
//!
//! [`crate::optimize::page_loops`] gives such a loop a second copy. This module
//! and [`selection`], which x86-64 hosts share, select the loops. `guard`
//! translates the addresses with the code in `stream_guard`, which regions of
//! x86-64 guests share, and `access` uses the translations. The loop count is in
//! a register that the region has taken. The translations, called pins, are in
//! taken registers as well, or in the state if there is none left. A pin is the
//! host address of the base register of the accesses if the loop does not change
//! that register, and the distance between host and guest addresses otherwise.
//!
//! The guard and every callback leave the count and the pins in
//! `Aarch64GuestRegs::page_loop`. Callbacks for ordinary accesses do not change a
//! translation that native code uses, so the fast copy keeps its pins. A loop with
//! another callback has one copy only.
//!
//! The iterations that the guard allows end before the budget does. The fast copy
//! therefore looks at the budget and at requests of others when its count is used
//! up, and stops at the same instruction as the slow copy.
//!
//! None of this changes NZCV.

mod access;
mod guard;
pub(in crate::lower) mod selection;
pub(super) mod stream_guard;

use std::sync::Arc;

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::types::{BlockId, OpWidth};
use crate::ir::{SmirBlock, SmirFunction};
use crate::lower::LowerError;
use crate::optimize::page_loops::{PageLoopRules, PageLoops, Role};

use self::guard::{GuardFailure, GuardLeave};
use self::selection::{BlockMaps, inline_bytes};
use super::Aarch64Lowerer;
use super::loop_edges::BlockTest;
use super::shared_probes::ends_runs;

/// Most translations that the fast copy of a loop keeps.
pub(super) const MAX_PINS: usize = 5;
/// Offset of the count in the state. The pins follow.
pub(super) const COUNT: u32 = Aarch64GuestRegs::PAGE_LOOP_OFFSET as u32;

/// Offset of a pin in the state.
pub(super) fn pin_slot(pin: usize) -> u32 {
    COUNT + 8 * (pin as u32 + 1)
}

/// The end of an iteration that continues out of line.
struct EdgeLeave {
    /// The branch to it, which is taken when the count is 0.
    site: usize,
    /// The test for another edge than the one of the loop, and its target.
    other: Option<(BlockTest, BlockId)>,
    /// Guest address of the loop, if the edge has to look at the budget.
    resume_pc: Option<u64>,
    guard: BlockId,
}

/// The loops of a region that have a fast copy.
#[derive(Default)]
pub(super) struct LinkedPages {
    pages: Option<Arc<PageLoops>>,
    /// Most instructions of an iteration of each loop.
    lengths: Vec<u64>,
    /// Pin and size of the only access of an instruction in a fast copy.
    accesses: FastHashMap<(BlockId, u64), (usize, u32)>,
    /// The register of the count.
    count: Option<u8>,
    pub(super) pins: [Option<u8>; MAX_PINS],
    /// The block that is being lowered.
    block: Option<BlockId>,
    edges: Vec<EdgeLeave>,
    guards: Vec<GuardLeave>,
    /// The branches of the guard that is being emitted to the slow copy.
    failures: Vec<GuardFailure>,
    /// The maps of the lowerer for the function without copies.
    originals: Option<BlockMaps>,
}

/// An edge at the end of an iteration.
#[derive(Clone, Copy)]
pub(super) struct PageEdge {
    /// The register of the count.
    count: u8,
    /// First block of the copy.
    pub(super) head: BlockId,
    guard: BlockId,
    pub(super) is_fast: bool,
}

impl LinkedPages {
    /// The registers that the region has taken for its loops.
    pub(super) fn registers(&self) -> impl Iterator<Item = u8> {
        self.count
            .into_iter()
            .chain(self.pins.iter().copied().flatten())
    }

    pub(super) fn begin_block(&mut self, block: Option<BlockId>) {
        self.block = block;
    }

    /// Take `count` for the count and forget the pins.
    pub(super) fn assign(&mut self, count: Option<u8>) {
        self.count = count;
        self.pins = [None; MAX_PINS];
        self.edges.clear();
        self.guards.clear();
        self.failures.clear();
    }

    /// Weighted number of accesses to each pin.
    pub(super) fn pin_uses(&self) -> [u64; MAX_PINS] {
        let mut uses = [0; MAX_PINS];
        if let Some(pages) = &self.pages {
            for (&(block, _), &(pin, _)) in &self.accesses {
                uses[pin] += pages.weight(block);
            }
        }
        uses
    }
}

/// Position of the access of each instruction of `block` that has exactly one.
fn single_accesses(block: &SmirBlock) -> impl Iterator<Item = usize> {
    let mut found: FastHashMap<u64, Option<usize>> = FastHashMap::default();
    for (position, op) in block.ops.iter().enumerate() {
        if op.kind.reads_memory() || op.kind.writes_memory() {
            found
                .entry(op.guest_pc)
                .and_modify(|only| *only = None)
                .or_insert(Some(position));
        }
    }
    found.into_values().flatten()
}

impl Aarch64Lowerer {
    /// Give the suitable loops of a linked region a second copy. The maps of the
    /// lowerer then name the blocks of the returned function until
    /// [`Self::end_page_loops`]. `free_registers` is the number of host registers
    /// that the region can take besides its scratch registers.
    pub(super) fn begin_page_loops(
        &mut self,
        func: &SmirFunction,
        free_registers: usize,
    ) -> Option<Arc<PageLoops>> {
        self.linked.as_mut()?.pages = LinkedPages::default();
        if !self.fast_tlb_enabled
            || self.has_tagged_memory()
            || self.mem_helper_addr_width != OpWidth::W64
            || !self.budgeted_native_exit_edges
            || self.native_exit_edges.is_empty()
            || free_registers == 0
        {
            return None;
        }
        let mut single = FastHashSet::default();
        for block in func.blocks.iter().filter(|block| self.has_body(block)) {
            single.extend(single_accesses(block).map(|position| (block.id, position)));
        }
        let bytes_at = |block: BlockId, position: usize| {
            let found = func.blocks.iter().find(|other| other.id == block)?;
            inline_bytes(&found.ops.get(position)?.kind)
        };
        let region = &self.linked.as_ref()?.region;
        let maps = BlockMaps {
            instruction_counts: self.block_insn_counts.clone(),
            exit_edges: self.native_exit_edges.clone(),
            branch_types: region.branch_types.clone(),
            fallback_blocks: self.fallback_blocks.clone(),
        };
        let rules = PageLoopRules {
            streams: MAX_PINS,
            blocks: 16,
            operations: 192,
            added_operations: 768,
            span: 512,
            fixed_span: 4096,
            step: 256,
            enters_slowly: guard::ENTERS_SLOWLY,
            checks_alignment: false,
            first_id: 0,
            is_suitable: &|block| {
                self.has_body(block)
                    && maps.can_copy(block, region)
                    && !block.ops.iter().any(|op| ends_runs(&op.kind))
            },
            can_use: &|block, position| {
                single.contains(&(block, position)) && bytes_at(block, position).is_some()
            },
            weight: &|block| self.block_weight(block),
        };
        let pages = PageLoops::new(func, &rules)?;
        let copies = maps.for_copies(&pages);
        if !copies.count_iterations(&pages) {
            return None;
        }

        let mut accesses = FastHashMap::default();
        for block in &pages.func.blocks {
            for (position, op) in block.ops.iter().enumerate() {
                if let Some(pin) = pages.stream(block.id, position)
                    && let Some(bytes) = inline_bytes(&op.kind)
                {
                    accesses.insert((block.id, op.guest_pc), (pin, bytes));
                }
            }
        }
        let length = |block| self.block_insn_counts.get(&block).copied().unwrap_or(0);
        let lengths = pages.loops.iter();
        let lengths = lengths
            .map(|found| found.blocks().map(length).sum::<u64>().max(1))
            .collect();

        self.set_block_maps(copies);
        let pages = Arc::new(pages);
        let linked = self.linked.as_mut()?;
        linked.pages = LinkedPages {
            pages: Some(pages.clone()),
            lengths,
            accesses,
            originals: Some(maps),
            ..Default::default()
        };
        Some(pages)
    }

    fn set_block_maps(&mut self, maps: BlockMaps) {
        if let Some(linked) = &mut self.linked {
            linked.region.branch_types = maps.branch_types;
        }
        self.block_insn_counts = maps.instruction_counts;
        self.native_exit_edges = maps.exit_edges;
        self.fallback_blocks = maps.fallback_blocks;
    }

    /// Let the maps of the lowerer name the blocks of the original function.
    pub(super) fn end_page_loops(&mut self) {
        let linked = self.linked.as_mut();
        if let Some(originals) = linked.and_then(|linked| linked.pages.originals.take()) {
            self.set_block_maps(originals);
        }
    }

    /// What the block without instructions `block` does for a loop.
    pub(super) fn page_role(&self, block: BlockId) -> Option<Role> {
        let linked = self.linked.as_ref()?;
        linked.pages.pages.as_ref()?.role(block)
    }

    /// Whether `block` is the first one of the slow copy of a loop. Only edges from
    /// the guard lead there.
    pub(super) fn starts_page_loop(&self, block: BlockId) -> bool {
        let linked = self.linked.as_ref();
        let pages = linked.and_then(|linked| linked.pages.pages.as_ref());
        pages.is_some_and(|pages| pages.loops.iter().any(|found| found.slow == block))
    }

    /// Whether the edges to `block` contain its code.
    pub(super) fn is_counted_edge(&self, block: BlockId) -> bool {
        matches!(self.page_role(block), Some(Role::Step(_) | Role::Wait(_)))
    }

    /// The end of an iteration that a jump to `target` is.
    pub(super) fn page_edge(&self, target: BlockId) -> Option<PageEdge> {
        let linked = &self.linked.as_ref()?.pages;
        let pages = linked.pages.as_ref()?;
        let (index, is_fast) = match pages.role(target)? {
            Role::Step(index) => (index, true),
            Role::Wait(index) => (index, false),
            Role::Enter(_) | Role::Guard(_) => return None,
        };
        let found = &pages.loops[index];
        Some(PageEdge {
            count: linked.count?,
            head: if is_fast { found.fast } else { found.slow },
            guard: found.guard,
            is_fast,
        })
    }

    /// Count an iteration, or continue out of line if it was the last one of its
    /// copy. The fast copy looks at the budget there, and returns to the runtime
    /// at `resume_pc`. `other` is the test for another edge and its target.
    pub(super) fn emit_page_count(
        &mut self,
        edge: PageEdge,
        other: Option<(BlockTest, BlockId)>,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        let site = self.code.position();
        self.emit(0xb400_0000 | u32::from(edge.count)); // cbz count, <leave>
        self.emit_addsub_imm(edge.count, edge.count, 1, true, false, OpWidth::W64)?;
        if let Some(linked) = &mut self.linked {
            linked.pages.edges.push(EdgeLeave {
                site,
                other,
                resume_pc: edge.is_fast.then_some(resume_pc),
                guard: edge.guard,
            });
        }
        Ok(())
    }

    /// Emit what the loops do out of line. The checks of the budget add parts
    /// that [`Self::emit_loop_leaves`] emits.
    pub(super) fn emit_page_leaves(&mut self) -> Result<(), LowerError> {
        let Some(linked) = &mut self.linked else {
            return Ok(());
        };
        let Some(count) = linked.pages.count else {
            return Ok(());
        };
        let edges = std::mem::take(&mut linked.pages.edges);
        let guards = std::mem::take(&mut linked.pages.guards);
        for edge in edges {
            self.patch_compare_branch_to_current(edge.site, count, false)?;
            if let Some((test, target)) = edge.other {
                self.emit_block_test(test, target);
            }
            if let Some(resume_pc) = edge.resume_pc {
                self.emit_loop_check(&[], None, resume_pc)?;
            }
            self.emit_branch_placeholder(edge.guard);
        }
        for guard in guards {
            self.emit_guard_leave(count, guard)?;
        }
        Ok(())
    }

    /// Store the count for a callback, or load it and the pins.
    pub(super) fn emit_page_state(&mut self, load: bool) {
        let Some(linked) = &self.linked else {
            return;
        };
        let Some(count) = linked.pages.count else {
            return;
        };
        let pins = linked.pages.pins;
        self.emit_state_access(count, COUNT, load);
        if load {
            for (pin, register) in pins.into_iter().enumerate() {
                if let Some(register) = register {
                    self.emit_state_access(register, pin_slot(pin), true);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
