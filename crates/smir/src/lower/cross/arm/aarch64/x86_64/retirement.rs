//! The count of retired instructions.
//!
//! A block counts its instructions where it ends. In a linked region, a block
//! that only one edge leads to instead takes over the instructions that the
//! block before it has not counted, so a path through several such blocks counts
//! once. An exit or a callback in the middle of a block adds what is missing.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::hash::FastHashMap;
use crate::ir::types::{BlockId, DispSize, OpWidth};
use crate::ir::{SmirBlock, SmirFunction, Terminator};

use super::homes::StateWord;
use super::region::Fused;
use super::{Aarch64X86_64Lowerer, RHS, STATE};

/// x86 ALU digit of ADD.
const ADD_DIGIT: u8 = 0;

/// How many edges lead to a block, as far as it matters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entered {
    /// By this block alone, whose end can leave its count to its successor.
    From(BlockId),
    /// By several edges, or by one that must have counted.
    Counted,
}

impl Aarch64X86_64Lowerer {
    /// Add `amount` to a counter in the guest state. Uses `RHS`. RFLAGS keeps its
    /// value if it holds NZCV.
    pub(super) fn emit_add_to_counter(&mut self, counter: i32, amount: i32) {
        let keeps_flags = self.holds_host_nzcv();
        let mut e = self.asm();
        if keeps_flags {
            e.emit_mov_rm(RHS, STATE, counter, OpWidth::W64);
            e.emit_lea_disp(RHS, RHS, amount, DispSize::Auto);
            e.emit_mov_mr(STATE, counter, RHS, OpWidth::W64);
        } else {
            e.emit_alu_mi_disp(
                ADD_DIGIT,
                STATE,
                counter,
                DispSize::Auto,
                i64::from(amount),
                OpWidth::W64,
            );
        }
    }

    /// Add `count` instructions to the retirement count. Uses `RHS` unless the
    /// count has a register. RFLAGS keeps its value if it holds NZCV.
    pub(super) fn emit_count_instructions(&mut self, count: u64) {
        let keeps_flags = self.holds_host_nzcv();
        let mut left = count;
        while left != 0 {
            let step = left.min(i32::MAX as u64);
            match self.homes.word(StateWord::RetiredCount) {
                Some(host) if keeps_flags => self.asm().emit_lea(host, host, step as i32),
                Some(host) => self.asm().emit_add_ri(host, step as i64, OpWidth::W64),
                None => {
                    self.emit_add_to_counter(Aarch64GuestRegs::RETIRED_COUNT_OFFSET, step as i32);
                }
            }
            left -= step;
        }
    }

    /// Weight of the accesses to the retirement count in the guest state that a
    /// register for it saves. Only a linked region has one.
    pub(super) fn retirement_accesses(&self, func: &SmirFunction) -> u32 {
        /// The count is loaded and stored for each addition.
        const ADDITION: u32 = 2;
        if self.linked.is_none() {
            return 0;
        }
        let mut accesses = 0_u32;
        for block in &func.blocks {
            let Some(plan) = self.region.blocks.get(&block.id) else {
                continue;
            };
            if self.page_role(block.id).is_some() {
                continue;
            }
            let successors = block.terminator.successors();
            let adds = successors.is_empty()
                || successors.iter().any(|successor| !self.carries(*successor));
            let checks = successors
                .iter()
                .filter(|successor| {
                    self.native_exit_edges
                        .contains_key(&(block.id, **successor))
                })
                .count() as u32;
            let accessed = checks + if adds { ADDITION } else { 0 };
            accesses = accesses.saturating_add(plan.weight.saturating_mul(accessed));
        }
        accesses
    }

    /// Instructions before `block` that nothing has counted when it starts.
    pub(super) fn carried_count(&self, block: BlockId) -> u64 {
        self.carried_counts.get(&block).copied().unwrap_or(0)
    }

    /// Whether `block` takes over the instructions that are not counted.
    fn carries(&self, block: BlockId) -> bool {
        self.carried_counts.contains_key(&block)
    }

    /// What the edge to `target` has to count if `pending` instructions are left.
    pub(super) fn count_on_edge(&self, target: BlockId, pending: u64) -> u64 {
        if self.carries(target) { 0 } else { pending }
    }

    /// Find the blocks that take over the count of the block before them.
    pub(super) fn plan_retirement(&mut self, func: &SmirFunction) {
        self.carried_counts.clear();
        if self.linked.is_none() {
            return;
        }
        let entered = self.entered_blocks(func);
        for block in entered.keys() {
            self.find_carried_count(*block, &entered);
        }
    }

    /// The blocks that edges in `func` lead to.
    fn entered_blocks(&self, func: &SmirFunction) -> FastHashMap<BlockId, Entered> {
        let mut entered = FastHashMap::default();
        entered.insert(func.entry, Entered::Counted);
        for block in &func.blocks {
            if let Some(fallback) = self.fallback_blocks.get(&block.id) {
                entered.insert(fallback.next_target, Entered::Counted);
                if let Some((_, target)) = fallback.alt_target {
                    entered.insert(target, Entered::Counted);
                }
                continue;
            }
            if self.native_exits.contains_key(&block.id) {
                continue;
            }
            for target in block.terminator.successors() {
                // The guard of a loop reads the count.
                let leaves = self.page_role(block.id).is_some()
                    || self.page_role(target).is_some()
                    || self.native_exits.contains_key(&target)
                    || self.fallback_blocks.contains_key(&target)
                    || self.native_exit_edges.contains_key(&(block.id, target));
                let edge = if leaves || !self.leaves_count(block) {
                    Entered::Counted
                } else {
                    Entered::From(block.id)
                };
                entered
                    .entry(target)
                    .and_modify(|known| *known = Entered::Counted)
                    .or_insert(edge);
            }
        }
        entered
    }

    /// Whether the end of `block` can leave its count to a successor.
    fn leaves_count(&self, block: &SmirBlock) -> bool {
        match block.terminator {
            // A branch that sets PSTATE.BTYPE records the count.
            Terminator::Branch { .. } => self.branch_type_of(block.id) == 0,
            Terminator::CondBranch { .. } => true,
            _ => false,
        }
    }

    /// Set the count for `block` and for the blocks before it.
    fn find_carried_count(&mut self, block: BlockId, entered: &FastHashMap<BlockId, Entered>) {
        let mut path = Vec::new();
        let mut first = block;
        while !self.carries(first)
            && let Some(Entered::From(previous)) = entered.get(&first)
        {
            // No edge from elsewhere leads to a cycle of such blocks.
            if path.len() > entered.len() {
                return;
            }
            path.push((*previous, first));
            first = *previous;
        }
        for (previous, block) in path.into_iter().rev() {
            let count = self.count_through(previous);
            self.carried_counts.insert(block, count);
        }
    }

    /// Instructions that nothing has counted when `block` ends.
    fn count_through(&self, block: BlockId) -> u64 {
        let count = self.block_insn_counts.get(&block).copied().unwrap_or(0);
        self.carried_count(block).saturating_add(count)
    }

    /// Count the instructions of `block` before its terminator. Returns how many
    /// of them the edges of the terminator still have to count.
    pub(super) fn emit_retirement(&mut self, block: &SmirBlock) -> u64 {
        if !self.nzcv_needed_before(self.operation) {
            self.forget_host_nzcv();
        }
        if self.emit_slice_retirement() {
            return 0;
        }
        let pending = self.count_through(block.id);
        if self.linked.is_some() && self.counts_on_edges(block) {
            return pending;
        }
        self.emit_count_instructions(pending);
        0
    }

    /// Whether the edges at the end of `block` count its instructions.
    fn counts_on_edges(&mut self, block: &SmirBlock) -> bool {
        match &block.terminator {
            Terminator::Branch { .. } => self.leaves_count(block),
            Terminator::CondBranch { cond, .. } => {
                if !matches!(self.fused_value(*cond), Some(Fused::Condition(_))) {
                    self.release_host_flags();
                }
                // Without NZCV in RFLAGS, one instruction counts for all edges.
                self.holds_host_nzcv()
                    || block
                        .terminator
                        .successors()
                        .into_iter()
                        .any(|successor| self.carries(successor))
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::ir::FunctionBuilder;
    use crate::ir::types::{ArchReg, ArmReg, FunctionId, VReg};
    use crate::lower::aarch64::A64LinkedRegion;

    /// The counts that the blocks of a function take over. Each block has one
    /// instruction more than its number. `edges` has the targets of each block,
    /// and a block without targets leaves the function.
    fn carried(edges: &[&[usize]], linked: bool) -> Vec<Option<u64>> {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let mut blocks = vec![builder.current_block()];
        for index in 1..edges.len() {
            blocks.push(builder.create_block(0x1000 + 0x100 * index as u64));
        }
        for (block, targets) in blocks.iter().zip(edges) {
            builder.switch_to_block(*block);
            builder.set_terminator(match **targets {
                [target] => Terminator::Branch {
                    target: blocks[target],
                },
                [when_true, when_false] => Terminator::CondBranch {
                    cond: VReg::Arch(ArchReg::Arm(ArmReg::X(0))),
                    true_target: blocks[when_true],
                    false_target: blocks[when_false],
                },
                _ => Terminator::Return { values: Vec::new() },
            });
        }
        let function = builder.finish();
        let mut lowerer = Aarch64X86_64Lowerer::new();
        if linked {
            lowerer.set_linked_region(A64LinkedRegion::default());
        }
        let counts: HashMap<BlockId, u64> = blocks
            .iter()
            .enumerate()
            .map(|(index, &block)| (block, index as u64 + 1))
            .collect();
        lowerer.set_block_insn_counts(counts);
        lowerer.plan_retirement(&function);
        blocks
            .iter()
            .map(|block| lowerer.carried_counts.get(block).copied())
            .collect()
    }

    #[test]
    fn blocks_with_one_entry_take_over_the_count() {
        // Blocks 1 and 3 follow a branch, block 4 a branch in block 3.
        let edges: [&[usize]; 5] = [&[1, 2], &[2], &[], &[4], &[2]];
        assert_eq!(carried(&edges, true), [None, Some(1), None, None, Some(4)]);
        let edges: [&[usize]; 4] = [&[1, 2], &[3], &[], &[]];
        assert_eq!(carried(&edges, true), [None, Some(1), Some(1), Some(1 + 2)]);
        assert_eq!(carried(&edges, false), [None; 4]);
    }

    #[test]
    fn loops_and_double_edges_count_before_the_block() {
        // Block 1 is a loop, and block 2 the target of both edges of block 1.
        let edges: [&[usize]; 2] = [&[1], &[1, 0]];
        assert_eq!(carried(&edges, true), [None, None]);
        let edges: [&[usize]; 2] = [&[1, 1], &[]];
        assert_eq!(carried(&edges, true), [None, None]);
        // Nothing leads to blocks 1 and 2 from outside.
        let edges: [&[usize]; 3] = [&[], &[2], &[1]];
        assert_eq!(carried(&edges, true), [None; 3]);
    }
}
