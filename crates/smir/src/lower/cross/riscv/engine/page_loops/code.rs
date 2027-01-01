//! Code of the blocks between the copies of a loop.

use super::super::analysis::{PAGE_ADDENDS, PAGE_COUNT};
use super::super::masm::{Alu, Cc, DivResults, Gpr, Label, Masm, Shift};
use super::super::{Engine, frame};
use crate::ir::types::BlockId;
use crate::lower::LowerError;
use crate::optimize::page_loops::{Role, Stream};

const PAGE_BYTES: u64 = 4096;
/// Iterations that run in the slow copy before the first guard, less one.
const FIRST_ITERATIONS: u64 = 2;
/// Iterations that run in the slow copy after a guard found a translation
/// missing, less one. The guard costs about as much as the translations of three
/// iterations.
const ITERATIONS_AFTER_MISS: u64 = 1;
/// The same when the last page of a table has no translation. The loop may
/// hardly ever use it.
const ITERATIONS_AFTER_UNUSED: u64 = 31;
/// Largest table that is looked up like one access. Few of them lie in two
/// pages.
const MIN_SPLIT_SPAN: u32 = 64;
/// Most iterations of the fast copy after one guard, less one, unless the slice
/// limits them. The hart does not see requests of others while they run.
const MOST_ITERATIONS: u64 = 1023;

impl<'a, M: Masm> Engine<'a, M> {
    /// Stream of the access at `position` of the current block.
    pub(in super::super) fn page_stream(&self, position: usize) -> Option<usize> {
        let block = self.func.blocks[self.block].id;
        self.pages?.stream(block, position)
    }

    /// Host address of the current page of a stream less its guest address.
    pub(in super::super) fn page_addend(&mut self, stream: usize, scratch: Gpr) -> Gpr {
        if let Some(host) = self.regions.int_pins[PAGE_ADDENDS + stream] {
            return host;
        }
        let slot = frame::PAGE_ADDENDS + 8 * stream as i32;
        self.m.load(scratch, M::FRAME, slot, 8, false);
        scratch
    }

    /// The number of iterations left behind the current one. It may be in
    /// `scratch` and then needs [`Self::store_page_count`] after a change.
    fn page_count(&mut self, scratch: Gpr) -> Gpr {
        if let Some(host) = self.regions.int_pins[PAGE_COUNT] {
            return host;
        }
        self.m.load(scratch, M::FRAME, frame::PAGE_COUNT, 8, false);
        scratch
    }

    /// Keeps the condition flags.
    fn store_page_count(&mut self, count: Gpr) {
        if self.regions.int_pins[PAGE_COUNT].is_none() {
            self.m.store(count, M::FRAME, frame::PAGE_COUNT, 8);
        }
    }

    fn set_page_count(&mut self, value: u64) {
        let count = self.regions.int_pins[PAGE_COUNT].unwrap_or(M::T1);
        self.m.imm(count, value);
        self.store_page_count(count);
    }

    /// Emit the code of a block without instructions.
    pub(in super::super) fn lower_page_block(
        &mut self,
        role: Role,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        let Some(pages) = self.pages else {
            return super::super::unsupported("page block without a loop");
        };
        match role {
            Role::Enter(index) => {
                self.set_page_count(FIRST_ITERATIONS);
                self.continue_at(pages.loops[index].slow, next)
            }
            Role::Guard(index) => {
                let found = &pages.loops[index];
                // The runtime takes back the translation for writes of a page
                // that it reserves, so that stores of this hart end the
                // reservation.
                self.settle_reservation();
                let pass = pages.instructions_of_pass(index);
                let pass = pass.filter(|_| self.exact_budget);
                self.translate_streams(&found.streams, found.slow, pass)?;
                self.continue_at(found.fast, next)
            }
            Role::Step(_) | Role::Wait(_) => self.count_iteration(role, None, next),
        }
    }

    /// Whether a jump to `target` counts an iteration in front of it.
    pub(in super::super) fn counts_iterations(&self, target: BlockId) -> bool {
        self.iteration_role(target).is_some()
    }

    fn iteration_role(&self, target: BlockId) -> Option<Role> {
        self.pages?
            .role(target)
            .filter(|role| matches!(role, Role::Step(_) | Role::Wait(_)))
    }

    /// Jump to `target`, or do what it does when it only counts an iteration. The
    /// edge polls the runtime at the guest address `backedge`; see
    /// [`Engine::polled_edge`].
    pub(in super::super) fn jump_to(
        &mut self,
        target: BlockId,
        backedge: Option<u64>,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        if let Some(role) = self.iteration_role(target) {
            let position = self.func.blocks.iter().position(|b| b.id == target);
            let unboxed = self.state.unboxed;
            if let Some(index) = position {
                self.prepare_successors(index)?;
            }
            self.count_iteration(role, backedge, next)?;
            // Code for another edge can follow.
            self.state.unboxed = unboxed;
            return Ok(());
        }
        if let Some(pc) = backedge {
            self.emit_backedge_check(pc)?;
        }
        self.continue_at(target, next)
    }

    /// Jump to `target`, which does not count iterations, unless it follows.
    pub(in super::super) fn continue_at(
        &mut self,
        target: BlockId,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        if next != Some(target) {
            let label = self.block_label(target)?;
            self.m.jump(label);
        }
        Ok(())
    }

    /// Continue with the next iteration of the same copy while iterations are
    /// left, and at the guard otherwise.
    fn count_iteration(
        &mut self,
        role: Role,
        backedge: Option<u64>,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        let Some(pages) = self.pages else {
            return super::super::unsupported("page block without a loop");
        };
        let (index, is_fast) = match role {
            Role::Enter(index) | Role::Guard(index) | Role::Wait(index) => (index, false),
            Role::Step(index) => (index, true),
        };
        let found = &pages.loops[index];
        if let Some(pc) = backedge {
            self.emit_backedge_check(pc)?;
        }
        let count = self.page_count(M::T0);
        self.m.sub_compare(count, count, 1);
        self.store_page_count(count);
        let head = if is_fast { found.fast } else { found.slow };
        let head = self.block_label(head)?;
        self.m.jump_if(Cc::Uge, head);
        self.continue_at(found.guard, next)
    }

    /// Set the number of iterations to those that the slice covers if each has at most
    /// `pass` instructions, and continue at `uncovered` if it covers none.
    fn count_covered_passes(&mut self, pass: u64, uncovered: Label) {
        let left = self.retire_pin();
        let count = self.regions.int_pins[PAGE_COUNT].unwrap_or(M::T1);
        let shift = pass.next_power_of_two().trailing_zeros();
        self.m.shift_imm(Shift::Shr, true, count, left, shift);
        self.m.sub_compare(count, count, 1);
        self.store_page_count(count);
        self.m.jump_if(Cc::Ult, uncovered);
    }

    /// Look up the translation of every stream and count the iterations for
    /// which all of them hold. With `pass`, the slice has to cover them as well.
    fn translate_streams(
        &mut self,
        streams: &'a [Stream],
        slow: BlockId,
        pass: Option<u64>,
    ) -> Result<(), LowerError> {
        let slow = self.block_label(slow)?;
        let continue_slowly = |e: &mut Self, count: u64| {
            e.cold(move |e| {
                e.set_page_count(count);
                e.m.jump(slow);
                Ok(())
            })
        };
        let missing = continue_slowly(self, ITERATIONS_AFTER_MISS);
        match pass {
            Some(pass) => self.count_covered_passes(pass, missing),
            None => self.set_page_count(MOST_ITERATIONS),
        }
        for (index, stream) in streams.iter().enumerate() {
            let address = self.stream_address(stream)?;
            let table = self.tlb_table(stream.writes, M::T1);
            let may_split = stream.step == (0, 0) && stream.span > MIN_SPLIT_SPAN;
            let span = if may_split { 1 } else { stream.span };
            let addend = self.m.probe_tlb(table, address, span, missing);
            match self.regions.int_pins[PAGE_ADDENDS + index] {
                Some(host) => self.m.mov(host, addend),
                None => {
                    let slot = frame::PAGE_ADDENDS + 8 * index as i32;
                    self.m.store(addend, M::FRAME, slot, 8);
                }
            }
            if may_split {
                // The first and the last byte can lie in two pages.
                let last = i64::from(stream.span) - 1;
                self.m.alu_imm(Alu::Add, true, M::T0, address, last);
                let unused = continue_slowly(self, ITERATIONS_AFTER_UNUSED);
                let table = self.tlb_table(stream.writes, M::T1);
                let addend = self.m.probe_tlb(table, M::T0, 1, unused);
                let first = self.page_addend(index, M::T1);
                self.m.cmp(true, addend, first);
                let split = continue_slowly(self, MOST_ITERATIONS);
                self.m.jump_if(Cc::Ne, split);
            }
            self.limit_page_count(stream, address);
        }
        Ok(())
    }

    /// Lowest address of the next iteration of a stream, in `T0` or in a pinned
    /// register.
    fn stream_address(&mut self, stream: &Stream) -> Result<Gpr, LowerError> {
        let mut sum = None;
        for &(register, shift) in &stream.terms {
            let scratch = if sum.is_none() { M::T0 } else { M::T1 };
            let value = self.value(register, scratch)?;
            sum = Some(match (sum, shift) {
                (None, 0) => value,
                (None, _) => {
                    self.m.shift_imm(Shift::Shl, true, M::T0, value, shift);
                    M::T0
                }
                (Some(sum), 0) => {
                    self.m.alu(Alu::Add, true, M::T0, sum, value);
                    M::T0
                }
                (Some(sum), _) => {
                    self.m.add_shifted(M::T0, sum, value, shift);
                    M::T0
                }
            });
        }
        match sum {
            None => {
                self.m.imm(M::T0, stream.low as u64);
                Ok(M::T0)
            }
            Some(sum) if stream.low == 0 => Ok(sum),
            Some(sum) => {
                self.m.alu_imm(Alu::Add, true, M::T0, sum, stream.low);
                Ok(M::T0)
            }
        }
    }

    /// Lower the number of iterations to those in which the stream, whose lowest
    /// byte is at `address` now, stays in its page.
    fn limit_page_count(&mut self, stream: &Stream, address: Gpr) {
        let (_, up) = stream.step;
        let down = -stream.step.0;
        let step = up.max(down) as u64;
        if step == 0 {
            return;
        }
        // Bytes that the address can still move.
        self.m
            .alu_imm(Alu::And, true, M::T0, address, PAGE_BYTES as i64 - 1);
        if up > 0 {
            self.m.imm(M::T1, PAGE_BYTES - u64::from(stream.span));
            self.m.alu(Alu::Sub, true, M::T0, M::T1, M::T0);
        }
        if step.is_power_of_two() {
            if step > 1 {
                let shift = step.trailing_zeros();
                self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, shift);
            }
        } else {
            self.m.imm(M::T2, step);
            self.m.div(false, true, DivResults::Quotient, M::T0, M::T2);
        }
        let count = self.page_count(M::T1);
        self.m.cmp(true, M::T0, count);
        self.m.select(Cc::Ult, count, M::T0, count);
        self.store_page_count(count);
    }
}
