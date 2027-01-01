//! The guard of a [loop with two copies](super::super::page_loops).
//!
//! The guard keeps the translation of each stream in one of the [`WINDOWS`]
//! registers: the host address of the stream, or the value that turns a guest
//! address into a host address. Nothing here changes NZCV.

use super::super::copy_state::Transition;
use super::super::emit::Label;
use super::super::fast_copy::Refusals;
use super::super::page_loops::{MOST_ITERATIONS, PageLoop, Refusal, Step, Stream};
use super::asm::{LogicalImmediate, Multiply, Pair, Reg, Shift, Shifted, Transfer, ZR};
use super::{
    AddImmediate, BUDGET, Emitter, READ_TABLE, STATE, Stub, T0, T1, T2, T3, T4, T5, WINDOWS,
    WRITE_TABLE,
};
use crate::abi::aarch32::region::{
    A32_PAGE_SHIFT, A32_TLB_ENTRIES, A32NativeState, A32TranslationTable,
};

/// The iterations that can follow the first one. Negative if not even that one can
/// run.
const COUNT: Reg = T5;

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
            let label = refusals.label(refusal);
            self.switch_control_for(label);
            self.provide_copies_for_all(label);
        }
        let mut is_counted = false;
        for stream in &page_loop.streams {
            self.translate_stream(stream, refusals);
            is_counted |= self.count_iterations(stream, refusals, is_counted);
            self.keep_host_address(stream);
        }
        if !is_counted {
            self.asm.constant(COUNT, MOST_ITERATIONS);
        }
        self.reserve_budget(page_loop, refusals.label(Refusal::Now));
    }

    /// Leaves in [`BUDGET`] what the iterations need at least.
    fn reserve_budget(&mut self, page_loop: &PageLoop, refused: Label) {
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
            let amount = shortest.ilog2() as u8;
            self.asm
                .shifted(Shifted::Orr, T0, ZR, COUNT, Shift::Lsl, amount);
        } else {
            self.asm.constant(T2, shortest);
            self.asm.multiply(Multiply::Madd, T0, COUNT, T2, ZR);
        }
        // An iteration charges this before it looks at the budget.
        self.asm.add_immediate(AddImmediate::Add, T0, T0, charge);
        self.asm.rrr(Shifted::Sub, T2, BUDGET, T0);
        // The last iteration can be longer than that.
        let mut rest = T2;
        if longest != charge {
            self.asm
                .add_immediate(AddImmediate::Sub, T1, T2, longest - charge);
            rest = T1;
        }
        self.asm.rrr(Shifted::Orr, T1, rest, COUNT);
        self.asm.tbnz(T1, 31, short.entry);
        self.push_stub(Stub::ShortBudget(short));
        self.asm.transfer(
            Transfer::Str,
            T2,
            STATE,
            A32NativeState::RESERVED_BUDGET_OFFSET,
        );
        self.asm.mov(BUDGET, T0);
    }

    /// Computes [`COUNT`] from the budget, which has to last for the longest
    /// iteration at the end.
    pub(super) fn count_with_short_budget(&mut self, short: ShortBudget) {
        let refused = self.asm.new_label();
        self.asm.bind(short.entry);
        self.asm.tbnz(COUNT, 31, refused);
        self.asm
            .add_immediate(AddImmediate::Sub, COUNT, BUDGET, short.longest);
        self.shift_right_signed(COUNT, short.shortest.next_power_of_two().ilog2());
        self.asm.tbz(COUNT, 31, short.resume);
        self.asm.bind(refused);
        self.asm.b(short.refused);
    }

    pub(super) fn return_reserved_budget(&mut self, refund: u32) {
        self.asm.transfer(
            Transfer::Ldr,
            T0,
            STATE,
            A32NativeState::RESERVED_BUDGET_OFFSET,
        );
        self.asm.rrr(Shifted::Add, BUDGET, BUDGET, T0);
        if refund != 0 {
            self.asm
                .add_immediate(AddImmediate::Add, BUDGET, BUDGET, refund);
        }
    }

    /// Loads the difference between the host and the guest addresses of a stream.
    /// Leaves the lowest guest address of the stream in [`T1`].
    fn translate_stream(&mut self, stream: &Stream, refusals: &Refusals) {
        let pin = WINDOWS[stream.slot];
        self.stream_address(stream);
        if stream.align_mask != 0 {
            let mask = u32::from(stream.align_mask);
            self.logical_constant(LogicalImmediate::And, T0, T1, mask);
            self.asm.cbnz(T0, refusals.label(Refusal::Always));
        }
        self.look_up(T1, stream, pin, refusals.label(Refusal::Now));
        if stream.can_be_split() {
            // An address above the last page has no entry.
            self.asm
                .add_immediate_x(AddImmediate::Add, T3, T1, stream.span - 1);
            self.look_up(T3, stream, T4, refusals.label(Refusal::Unused));
            self.asm.shifted_x(Shifted::Eor, T0, T4, pin, Shift::Lsl, 0);
            self.asm.cbnz_x(T0, refusals.label(Refusal::Always));
        }
    }

    /// Lowers [`COUNT`] to the iterations for which the stream at [`T1`] stays in
    /// its page, or sets it unless it `is_counted`. Returns whether the stream has a
    /// limit.
    fn count_iterations(&mut self, stream: &Stream, refusals: &Refusals, is_counted: bool) -> bool {
        if stream.can_be_split() || stream.step == Step::None && stream.span == 1 {
            return false;
        }
        self.logical_constant(LogicalImmediate::And, T0, T1, PAGE - 1);
        // The bytes between the stream and the end of its page.
        self.asm.constant(T2, PAGE - stream.span);
        self.asm.rrr(Shifted::Sub, T2, T2, T0);
        let limit = if is_counted { T3 } else { COUNT };
        match stream.step {
            Step::None => {
                let always = self.jump_stub(refusals.label(Refusal::Always));
                self.asm.tbnz(T2, 31, always);
                return false;
            }
            Step::Up { log2 } => {
                self.asm
                    .shifted(Shifted::Orr, limit, ZR, T2, Shift::Asr, log2);
            }
            Step::Down { log2 } => {
                self.asm
                    .shifted(Shifted::Orr, limit, ZR, T0, Shift::Lsr, log2);
                self.asm
                    .shifted(Shifted::Orr, limit, limit, T2, Shift::Asr, 31);
            }
        }
        if is_counted {
            self.asm.rrr(Shifted::Sub, T0, limit, COUNT);
            self.asm.shifted(Shifted::And, T0, T0, T0, Shift::Asr, 31);
            self.asm.rrr(Shifted::Add, COUNT, COUNT, T0);
        }
        true
    }

    /// Turns the difference between the addresses into the host address in front
    /// of the first iteration, if the accesses use that. The guest address is in
    /// [`T1`].
    fn keep_host_address(&mut self, stream: &Stream) {
        if let Some(step) = stream.host_step {
            let pin = WINDOWS[stream.slot];
            self.asm
                .shifted_x(Shifted::Add, pin, pin, T1, Shift::Lsl, 0);
            self.move_address(pin, -step);
        }
    }

    /// Adds a small number to a host address.
    pub(super) fn move_address(&mut self, address: Reg, distance: i32) {
        let op = if distance < 0 {
            AddImmediate::Sub
        } else {
            AddImmediate::Add
        };
        if distance != 0 {
            self.asm
                .add_immediate_x(op, address, address, distance.unsigned_abs());
        }
    }

    /// Computes the lowest address of the stream in [`T1`].
    fn stream_address(&mut self, stream: &Stream) {
        let mut terms: Vec<_> = stream.terms().collect();
        terms.sort_by_key(|&(_, factor)| factor != 1);
        let mut sum = None;
        for (register, factor) in terms {
            if sum.is_none() && factor == 1 {
                sum = Some(register);
                continue;
            }
            let base = sum.unwrap_or(ZR);
            let negated = factor.wrapping_neg();
            if factor.is_power_of_two() {
                let amount = factor.ilog2() as u8;
                self.asm
                    .shifted(Shifted::Add, T1, base, register, Shift::Lsl, amount);
            } else if negated.is_power_of_two() {
                let amount = negated.ilog2() as u8;
                self.asm
                    .shifted(Shifted::Sub, T1, base, register, Shift::Lsl, amount);
            } else {
                self.asm.constant(T0, factor);
                self.asm.multiply(Multiply::Madd, T1, register, T0, base);
            }
            sum = Some(T1);
        }
        match sum {
            Some(sum) => self.add_constant(T1, sum, stream.low),
            None => self.asm.constant(T1, stream.low),
        }
    }

    /// Loads the difference between the host and the guest addresses of the page
    /// with `address`, or goes to `miss`. Uses [`T0`] and [`T2`].
    fn look_up(&mut self, address: Reg, stream: &Stream, difference: Reg, miss: Label) {
        let table = if stream.is_store {
            WRITE_TABLE
        } else {
            READ_TABLE
        };
        self.asm
            .ubfx(T2, address, A32_PAGE_SHIFT, A32_TLB_ENTRIES.ilog2());
        self.asm
            .shifted_x(Shifted::Add, T2, table, T2, Shift::Lsl, 4);
        let entries = A32TranslationTable::ENTRIES_OFFSET as i32;
        self.asm.pair(Pair::LdpX, T0, difference, T2, entries);
        self.asm.shifted_x(
            Shifted::Eor,
            T0,
            T0,
            address,
            Shift::Lsr,
            A32_PAGE_SHIFT as u8,
        );
        self.asm.cbnz_x(T0, miss);
    }

    fn shift_right_signed(&mut self, register: Reg, amount: u32) {
        if amount != 0 {
            self.asm.sbfx(register, register, amount, 32 - amount);
        }
    }

    /// A label in reach of TBZ and TBNZ that leads to `target`.
    pub(super) fn jump_stub(&mut self, target: Label) -> Label {
        self.detour(target, Transition::default())
    }
}
