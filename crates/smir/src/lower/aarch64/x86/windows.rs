//! Accesses that share one lookup in the fast TLB.
//!
//! Instructions in a row often access one stack frame or one object: their addresses
//! differ by constants. They can have an index, and accesses to other objects or to a
//! distant part of the same one can lie between them. The first of these accesses
//! looks up the page of the whole range that they cover and keeps the host address of
//! the range in a temporary, the window. The later ones only have to test whether
//! that has worked, and they use neither registers of the guest nor an address
//! computation. If it has not worked, because the range is in two pages or its
//! page is not in the fast TLB, each access has a lookup of its own in cold code.
//! So every access faults where it would without a window.
//!
//! A translation that the guest invalidates must not be used any more. Only the
//! interpreter and changes of EFLAGS.AC invalidate translations or access
//! rights, and requests of other CPUs end the region at a backward edge.
//! Therefore a window ends at all of them.

use std::collections::{HashMap, HashSet};

use crate::ir::ops::OpKind;
use crate::ir::types::BlockId;
use crate::ir::{SmirFunction, Terminator};
use crate::lower::LowerError;
use crate::optimize::{AccessRun, RunAccess, access_runs};

use super::super::x86_simd::Pin;
use super::control::region_successors;
use super::liveness::{Completing, is_ordinary_access, may_exit, plan};
use super::memory::EffectiveAddress;
use super::page_loops::PageCopies;
use super::state::StaticState;
use super::{RegionEmitter, X86A64RegionOptions};

/// Windows that exist at the same time. They occupy temporaries of the
/// instructions between their accesses.
const MAX_WINDOWS: usize = 2;

/// Largest number of bytes that a window covers. A longer range is in two pages
/// more often.
const MAX_SPAN: i64 = 256;

/// The temporary that holds the host address of the accesses of a run, or 0 if
/// each of them needs a lookup of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Window {
    run: u32,
    pub pointer: u8,
    /// Place in the run to which the pointer leads.
    origin: i64,
}

/// The windows at one point of the emitted code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Windows([Option<Window>; MAX_WINDOWS]);

impl Windows {
    pub const NONE: Self = Self([None; MAX_WINDOWS]);

    fn of_run(&self, run: u32) -> Option<Window> {
        self.iter().find(|window| window.run == run)
    }

    pub fn iter(&self) -> impl Iterator<Item = Window> {
        self.0.into_iter().flatten()
    }

    /// Bit set of the temporaries.
    pub fn temps(&self) -> u32 {
        self.iter()
            .fold(0, |temps, window| temps | 1 << window.pointer)
    }

    /// Forget the windows for which `ends` holds.
    fn end(&mut self, ends: impl Fn(Window) -> bool) {
        for slot in &mut self.0 {
            if slot.is_some_and(&ends) {
                *slot = None;
            }
        }
    }
}

/// The bytes that an access and the later ones of its run cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Range {
    /// Distance of the access from the lowest byte.
    pub offset: i64,
    pub bytes: u32,
    /// One of the accesses writes, so that the page has to be writable.
    pub writes: bool,
}

/// An access that belongs to a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Member {
    run: u32,
    /// Place of the access in the run.
    offset: i64,
    range: Range,
    /// Another access of the run follows.
    continues: bool,
}

/// Accesses of a region that belong to runs, by their block and the position of
/// the operation in the [plan](plan) of the block.
#[derive(Default)]
pub(super) struct Runs {
    members: HashMap<(BlockId, usize), Member>,
    count: u32,
}

/// How an access finds its host address.
#[derive(Clone, Copy, Debug)]
pub(super) enum Lookup {
    /// With a lookup for its own bytes.
    Separate,
    Window(WindowLookup),
    /// With the translation from the guard of its loop.
    Page(Pin),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WindowLookup {
    pub window: Window,
    /// The range whose lookup sets the pointer, unless an earlier access has
    /// done so.
    pub opens: Option<Range>,
    /// Distance of the access from the pointer, less than [`MAX_SPAN`].
    pub displacement: i64,
    is_last: bool,
}

impl WindowLookup {
    /// Register of the pointer if this access sets it.
    pub fn opened(&self) -> Option<u8> {
        self.opens.map(|_| self.window.pointer)
    }
}

impl Runs {
    /// The runs of the blocks in `order`. `predecessors` has the number of edges
    /// to each block. Accesses with a translation from `pages` need no window.
    pub(super) fn new(
        function: &SmirFunction,
        order: &[BlockId],
        predecessors: &HashMap<BlockId, usize>,
        options: &X86A64RegionOptions,
        callouts: &HashSet<BlockId>,
        pages: Option<&PageCopies>,
    ) -> Self {
        let mut result = Self::default();
        // Linear addresses outside 64-bit mode wrap at 32 bits, so that the
        // distance of two addresses is not always the one of their operands.
        if options.mode32 || options.no_memory {
            return result;
        }
        let is_emitted = |id: &BlockId| !options.exits.contains_key(id) && !callouts.contains(id);
        let mut chain: Vec<BlockId> = Vec::new();
        for id in order {
            // A callee can use every register.
            let follows = chain
                .last()
                .and_then(|previous| function.get_block(*previous))
                .filter(|block| !matches!(block.terminator, Terminator::Call { .. }))
                .is_some_and(|block| region_successors(&block.terminator).contains(id))
                && predecessors.get(id) == Some(&1);
            if !follows || !is_emitted(id) {
                result.add_chain(function, &chain, pages);
                chain.clear();
            }
            if is_emitted(id) {
                chain.push(*id);
            }
        }
        result.add_chain(function, &chain, pages);
        result
    }

    /// Add the runs of blocks that execute one after the other.
    fn add_chain(
        &mut self,
        function: &SmirFunction,
        chain: &[BlockId],
        pages: Option<&PageCopies>,
    ) {
        let plans: Vec<_> = chain
            .iter()
            .filter_map(|id| function.get_block(*id))
            .map(|block| (block.id, plan(block, &Completing::default())))
            .collect();
        let mut kinds = Vec::new();
        let mut places = Vec::new();
        for (id, plan) in &plans {
            for (index, op) in plan.ops.iter().enumerate() {
                let operand = plan.read_modify_write;
                // The load of an operand has checked the address for the store.
                let is_checked = operand.is_some_and(|operand| operand.store == index);
                let is_written = operand.is_some_and(|operand| operand.load == index);
                kinds.push(if is_checked { &OpKind::Nop } else { &op.kind });
                places.push(Place {
                    block: *id,
                    index,
                    is_written,
                });
            }
        }
        let ends = |kind: &OpKind| !is_ordinary_access(kind) && may_exit(kind);
        for mut run in access_runs(kinds, MAX_SPAN, ends, |_| true) {
            if let Some(pages) = pages {
                let needs_window =
                    |access: &RunAccess| pages.pin(places[access.position].block).is_none();
                run.accesses.retain(needs_window);
            }
            if run.accesses.len() > 1 {
                self.add_run(&run, &places);
            }
        }
    }

    fn add_run(&mut self, run: &AccessRun, places: &[Place]) {
        // Lowest and highest byte of the later accesses, and whether one writes.
        let mut rest: Option<(i64, i64, bool)> = None;
        for access in run.accesses.iter().rev() {
            let place = &places[access.position];
            let end = access.offset + i64::from(access.bytes);
            let writes = access.writes || place.is_written;
            let (low, high, writes) = match rest {
                Some((low, high, later)) => {
                    (low.min(access.offset), high.max(end), later || writes)
                }
                None => (access.offset, end, writes),
            };
            let member = Member {
                run: self.count,
                offset: access.offset,
                range: Range {
                    offset: access.offset - low,
                    bytes: (high - low) as u32,
                    writes,
                },
                continues: rest.is_some(),
            };
            self.members.insert((place.block, place.index), member);
            rest = Some((low, high, writes));
        }
        self.count += 1;
    }
}

/// Where an operation of a chain of blocks comes from.
struct Place {
    block: BlockId,
    /// Position in the plan of the block.
    index: usize,
    /// The instruction writes the operand back after this load.
    is_written: bool,
}

impl RegionEmitter<'_> {
    /// Decide how the access at operation `index` of the current instruction
    /// finds its host address. The state then has the window that it opens. The
    /// caller has to allocate all registers of the access before, and to call
    /// [`Self::finish_lookup`] afterwards.
    pub(super) fn choose_lookup(
        &mut self,
        index: usize,
        address: &EffectiveAddress,
    ) -> Result<Lookup, LowerError> {
        if let Some(pin) = self.insn.block.and_then(|block| self.page_pin(block)) {
            return Ok(Lookup::Page(pin));
        }
        let member = self
            .insn
            .block
            .and_then(|block| self.runs.members.get(&(block, index)));
        let Some(&member) = member else {
            return Ok(Lookup::Separate);
        };
        let window = self.state.windows.of_run(member.run);
        if !address.is_flat() {
            if !member.continues {
                self.state.windows.end(|other| Some(other) == window);
            }
            return Ok(Lookup::Separate);
        }
        if let Some(window) = window {
            return Ok(Lookup::Window(WindowLookup {
                window,
                opens: None,
                displacement: member.offset - window.origin,
                is_last: !member.continues,
            }));
        }
        let slot = self.state.windows.0.iter().position(Option::is_none);
        let Some(slot) = slot.filter(|_| member.continues && self.has_spare_temps()) else {
            return Ok(Lookup::Separate);
        };
        let pointer = self.alloc_temp()?;
        self.free_temp(pointer);
        let window = Window {
            run: member.run,
            pointer,
            origin: member.offset - member.range.offset,
        };
        self.state.windows.0[slot] = Some(window);
        Ok(Lookup::Window(WindowLookup {
            window,
            opens: Some(member.range),
            displacement: member.range.offset,
            is_last: false,
        }))
    }

    /// Release the window behind the last access of its run.
    pub(super) fn finish_lookup(&mut self, lookup: Lookup) {
        if let Lookup::Window(lookup) = lookup
            && lookup.is_last
        {
            self.state.windows.end(|window| window == lookup.window);
        }
    }

    /// Release the windows whose last access is in the current instruction, which
    /// has a lookup of its own.
    pub(super) fn release_windows(&mut self) {
        let is_finished = |window: Window| {
            self.runs.members.iter().any(|((block, _), member)| {
                Some(*block) == self.insn.block && member.run == window.run && !member.continues
            })
        };
        self.state.windows.end(is_finished);
    }
}

impl StaticState {
    /// End the window whose pointer is in `temp`.
    pub(super) fn end_window_in(&mut self, temp: u8) {
        self.windows.end(|window| window.pointer == temp);
    }
}
