//! The guard of a [loop with two copies](super::super::page_loops).
//!
//! The guard keeps the translation of each stream in
//! [`A32NativeState::windows`]: the host address of the stream, or the value that
//! turns a guest address into a host address.

use super::super::emit::{HostEmitter, Label};
use super::super::fast_copy::Refusals;
use super::super::page_loops::{MOST_ITERATIONS, PageLoop, Refusal, Step, Stream};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Rm, ShiftOp};
use super::memory::{ENTRY_ADDEND, ENTRY_PAGE, window_field};
use super::{BUDGET, Emitter, Stub, state};
use crate::abi::aarch32::region::{A32_PAGE_SHIFT, A32_TLB_ENTRIES, A32NativeState};

const RESERVED: Rm = state(A32NativeState::RESERVED_BUDGET_OFFSET);
/// The iterations that can follow the first one while the guard runs. Negative if
/// not even that one can run.
const COUNT: Rm = state(A32NativeState::SCRATCH_OFFSET);
/// The lowest guest address of a stream while the guard runs.
const ADDRESS: Rm = state(A32NativeState::SCRATCH_OFFSET + 4);

const PAGE: u32 = 1 << A32_PAGE_SHIFT;

/// The part of a guard for a budget that ends before the pages do.
pub(super) struct ShortBudget {
    entry: Label,
    /// Where the guard goes on with the new [`COUNT`].
    resume: Label,
    refused: Label,
    shortest: u32,
    longest: u32,
}

impl Emitter {
    pub(super) fn translate_streams(&mut self, page_loop: &PageLoop, refusals: &Refusals) {
        for refusal in page_loop.refusals() {
            self.provide_copies_for_all(refusals.label(refusal));
        }
        let mut is_counted = false;
        for stream in &page_loop.streams {
            self.translate_stream(stream, refusals);
            is_counted |= self.count_iterations(stream, refusals, is_counted);
        }
        if !is_counted {
            self.asm.mov_imm(COUNT, MOST_ITERATIONS);
        }
        self.reserve_budget(page_loop, refusals.label(Refusal::Now));
    }

    /// Leaves in [`BUDGET`] what the iterations need at least.
    fn reserve_budget(&mut self, page_loop: &PageLoop, refused: Label) {
        const NEEDED: Rm = Rm::Reg(RAX);
        let PageLoop {
            shortest, longest, ..
        } = *page_loop;
        let charge = page_loop.charge();
        let short = ShortBudget {
            entry: self.asm.new_label(),
            resume: self.asm.new_label(),
            refused,
            shortest,
            longest,
        };
        self.asm.bind(short.resume);
        if shortest.is_power_of_two() {
            self.asm.mov(RAX, COUNT);
            let amount = shortest.ilog2() as u8;
            self.asm.shift_imm(ShiftOp::Shl, NEEDED, amount);
        } else {
            self.asm.imul_imm(RAX, COUNT, shortest);
        }
        // An iteration charges this before it looks at the budget.
        self.asm.arith_imm(Arith::Add, NEEDED, charge);
        self.asm.mov(RCX, BUDGET);
        self.asm.arith(Arith::Sub, RCX, NEEDED);
        // The last iteration can be longer than that.
        let least = (longest - charge) as i32;
        self.asm.lea(RDX, RCX, -least);
        self.asm.arith(Arith::Or, RDX, COUNT);
        self.asm.jcc(Cond::Sign, short.entry);
        self.stubs.push(Stub::ShortBudget(short));
        self.asm.store(RESERVED, RCX);
        self.asm.store(BUDGET, RAX);
    }

    /// Computes [`COUNT`] from the budget, which has to last for the longest
    /// iteration at the end.
    pub(super) fn count_with_short_budget(&mut self, short: ShortBudget) {
        const LEFT: Rm = Rm::Reg(RAX);
        self.asm.bind(short.entry);
        self.asm.arith_imm(Arith::Cmp, COUNT, 0);
        self.asm.jcc(Cond::Less, short.refused);
        self.asm.mov(RAX, BUDGET);
        self.asm.arith_imm(Arith::Sub, LEFT, short.longest);
        self.asm.jcc(Cond::Less, short.refused);
        let shift = short.shortest.next_power_of_two().ilog2();
        self.asm.shift_imm(ShiftOp::Shr, LEFT, shift as u8);
        self.asm.store(COUNT, RAX);
        self.asm.jmp(short.resume);
    }

    pub(super) fn return_reserved_budget(&mut self, refund: u32) {
        self.asm.mov(RAX, RESERVED);
        if refund != 0 {
            self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), refund);
        }
        self.asm.arith_store(Arith::Add, BUDGET, RAX);
    }

    /// Translates a stream. Leaves its lowest guest address in EAX unless it can be
    /// split.
    fn translate_stream(&mut self, stream: &Stream, refusals: &Refusals) {
        let field = window_field(stream.slot);
        let table = state(if stream.is_store {
            A32NativeState::WRITE_TABLE_OFFSET
        } else {
            A32NativeState::READ_TABLE_OFFSET
        });
        self.stream_address(stream);
        if stream.align_mask != 0 {
            self.asm.test_imm_8(Rm::Reg(RAX), stream.align_mask);
            self.asm
                .jcc(Cond::NotEqual, refusals.label(Refusal::Always));
        }
        self.find_entry(table);
        self.asm.jcc(Cond::NotEqual, refusals.label(Refusal::Now));
        self.asm.mov_64(RCX, ENTRY_ADDEND);
        self.asm.store_64(field, RCX);
        if stream.can_be_split() {
            self.asm.store(ADDRESS, RAX);
            // An address above the last page has no entry.
            self.asm
                .arith_imm_64(Arith::Add, Rm::Reg(RAX), stream.span as i32 - 1);
            self.find_entry(table);
            self.asm
                .jcc(Cond::NotEqual, refusals.label(Refusal::Unused));
            self.asm.mov_64(RCX, ENTRY_ADDEND);
            self.asm.cmp_mem_64(field, RCX);
            self.asm
                .jcc(Cond::NotEqual, refusals.label(Refusal::Always));
            if stream.host_step.is_some() {
                self.asm.mov(RAX, ADDRESS);
            }
        }
        // The host address in front of the first iteration.
        if let Some(step) = stream.host_step {
            self.asm.arith_64(Arith::Add, RCX, Rm::Reg(RAX));
            if step != 0 {
                self.asm.arith_imm_64(Arith::Sub, Rm::Reg(RCX), step);
            }
            self.asm.store_64(field, RCX);
        }
    }

    /// Lowers [`COUNT`] to the iterations for which the stream at the address in
    /// EAX stays in its page, or sets it unless it `is_counted`. Returns whether the
    /// stream has a limit.
    fn count_iterations(&mut self, stream: &Stream, refusals: &Refusals, is_counted: bool) -> bool {
        const OFFSET: Rm = Rm::Reg(RAX);
        if stream.can_be_split() || stream.step == Step::None && stream.span == 1 {
            return false;
        }
        self.asm.arith_imm(Arith::And, OFFSET, PAGE - 1);
        let last = PAGE - stream.span;
        let log2 = match stream.step {
            Step::None => {
                self.asm.arith_imm(Arith::Cmp, OFFSET, last);
                self.asm.jcc(Cond::Above, refusals.label(Refusal::Always));
                return false;
            }
            Step::Up { log2 } => {
                // The bytes between the stream and the end of its page.
                self.asm.arith_imm(Arith::Sub, OFFSET, last);
                self.asm.neg(OFFSET);
                log2
            }
            Step::Down { log2 } => {
                self.asm.arith_imm(Arith::Cmp, OFFSET, last);
                self.asm.jcc(Cond::Above, refusals.label(Refusal::Now));
                log2
            }
        };
        if log2 != 0 {
            self.asm.shift_imm(ShiftOp::Sar, OFFSET, log2);
        }
        if is_counted {
            self.asm.arith(Arith::Cmp, RAX, COUNT);
            self.asm.cmov(Cond::Greater, RAX, COUNT);
        }
        self.asm.store(COUNT, RAX);
        true
    }

    /// Computes the lowest address of the stream in EAX. Uses ECX.
    fn stream_address(&mut self, stream: &Stream) {
        let mut terms: Vec<_> = stream.terms().collect();
        terms.sort_by_key(|&(_, factor)| factor != 1);
        let mut is_first = true;
        for (register, factor) in terms {
            let target = if is_first { RAX } else { RCX };
            if factor.is_power_of_two() || factor == u32::MAX {
                self.asm.mov(target, self.guest(register));
                if factor.is_power_of_two() && factor != 1 {
                    let amount = factor.ilog2() as u8;
                    self.asm.shift_imm(ShiftOp::Shl, Rm::Reg(target), amount);
                } else if factor == u32::MAX {
                    self.asm.neg(Rm::Reg(target));
                }
            } else {
                self.asm.imul_imm(target, self.guest(register), factor);
            }
            if !is_first {
                self.asm.arith(Arith::Add, RAX, Rm::Reg(RCX));
            }
            is_first = false;
        }
        if is_first {
            self.asm.mov_imm(Rm::Reg(RAX), stream.low);
        } else if stream.low != 0 {
            self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), stream.low);
        }
    }

    /// Finds the entry of a translation table for the address in RAX. RCX then
    /// points to it, and the zero flag tells whether it is for the page. Uses RDX.
    fn find_entry(&mut self, table: Rm) {
        const SLOT: Rm = Rm::Reg(RCX);
        self.asm.mov_64(RDX, Rm::Reg(RAX));
        self.asm
            .shift_imm_64(ShiftOp::Shr, Rm::Reg(RDX), A32_PAGE_SHIFT as u8);
        self.asm.mov(RCX, Rm::Reg(RDX));
        self.asm
            .arith_imm(Arith::And, SLOT, A32_TLB_ENTRIES as u32 - 1);
        self.asm.shift_imm(ShiftOp::Shl, SLOT, 4);
        self.asm.arith_64(Arith::Add, RCX, table);
        self.asm.cmp_mem_64(ENTRY_PAGE, RDX);
    }
}
