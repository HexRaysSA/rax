//! Comparison of an address with the [last page](super::super::recent_pages) of its
//! base register.

use super::super::crossings::Apart;
use super::super::emit::Label;
use super::super::op::Value;
use super::super::recent_pages::{Lookup, PageCheck, recent_page_of};
use super::asm::{LogicalImmediate, Pair, Reg, Shift, Shifted, Transfer};
use super::{
    AddImmediate, Emitter, READ_TABLE, STATE, Stub, T0, T1, T2, WRITE_TABLE, add_immediate,
};
use crate::abi::aarch32::region::{A32_PAGE_SHIFT, A32NativeState};

/// Some bytes of guest memory.
#[derive(Clone, Copy)]
pub(super) struct Span {
    /// Holds the address, which came from `base`.
    pub(super) address: Reg,
    pub(super) base: Value,
    pub(super) size: u32,
    /// Bits that the address must not have.
    pub(super) align_mask: u32,
    pub(super) apart: Apart,
}

/// An access that is not in the last page of its base register.
pub(super) struct OtherPage {
    entry: Label,
    /// The code behind the comparison.
    resume: Label,
    slow: Label,
    span: Span,
    table: Reg,
    /// The address of the instruction.
    pc: u32,
}

impl Emitter {
    /// Finds what turns the address of `span` into its host address and returns the
    /// register that has it. If `table` does not have it, the code goes to `slow` with
    /// the address in [`T1`]. Uses [`T0`] to [`T3`](super::T3) and [`T5`](super::T5).
    pub(super) fn locate(&mut self, span: Span, table: Reg, lookup: Lookup, slow: Label) -> Reg {
        match lookup {
            Lookup::Recent { pc } if [READ_TABLE, WRITE_TABLE].contains(&table) => {
                self.compare_page(span, table, pc, slow);
                T2
            }
            Lookup::Recent { .. } => {
                self.look_into(span, table, slow);
                T2
            }
            Lookup::Table { distance } => {
                self.look_into(span, table, slow);
                self.expect_distance(distance)
            }
        }
    }

    fn look_into(&mut self, span: Span, table: Reg, slow: Label) {
        self.move_to_address(span.address);
        self.probe_pages(span, table, slow);
    }

    fn move_to_address(&mut self, address: Reg) {
        if address != T1 {
            self.asm.mov(T1, address);
        }
    }

    /// Loads the distance of the recent page into [`T2`] if the bytes are there.
    fn compare_page(&mut self, span: Span, table: Reg, pc: u32, slow: Label) {
        let entry = self.asm.new_label();
        let resume = self.asm.new_label();
        let check = PageCheck::new(span.size, span.align_mask);
        let place = recent_page_of(span.base) as i32;
        self.asm.pair(Pair::LdpX, T0, T2, table, place);
        self.asm
            .shifted_x(Shifted::Eor, T0, T0, span.address, Shift::Lsl, 0);
        if check.last_unit != 0 {
            let field = add_immediate(check.last_unit).expect("a transfer is below 4 KiB");
            self.asm.add_immediate_x(AddImmediate::Add, T0, T0, field);
        }
        let others = !u64::from(check.offset_bits());
        self.asm
            .logical_constant_x(LogicalImmediate::And, T0, T0, others);
        self.asm.cbnz_x(T0, entry);
        self.asm.bind(resume);
        self.push_stub(Stub::OtherPage(OtherPage {
            entry,
            resume,
            slow,
            span,
            table,
            pc,
        }));
    }

    /// Emits the code out of line for one access.
    pub(super) fn change_page(&mut self, other: OtherPage) {
        let OtherPage {
            entry,
            resume,
            slow,
            span,
            table,
            pc,
        } = other;
        let report = self.asm.new_label();
        let can_cross = Self::can_cross(span.size, span.align_mask);
        let missing = if can_cross {
            self.asm.new_label()
        } else {
            slow
        };
        self.asm.bind(entry);
        self.move_to_address(span.address);
        self.check_alignment(span.align_mask, slow);
        self.find_page(span.size, table, missing);
        let page_mask = !((1 << A32_PAGE_SHIFT) - 1);
        self.logical_constant(LogicalImmediate::And, T0, T1, page_mask);
        let place = recent_page_of(span.base) as i32;
        self.asm.pair(Pair::StpX, T0, T2, table, place);

        let left = A32NativeState::PAGE_CHANGES_LEFT_OFFSET;
        self.asm.transfer(Transfer::LdrX, T0, STATE, left);
        self.asm.add_immediate_x(AddImmediate::Sub, T0, T0, 1);
        self.asm.transfer(Transfer::StrX, T0, STATE, left);
        self.asm.cbz_x(T0, report);
        self.asm.b(resume);

        self.asm.bind(report);
        self.asm.constant(T0, pc);
        let place = A32NativeState::PAGE_CHANGE_PC_OFFSET;
        self.asm.transfer(Transfer::StrX, T0, STATE, place);
        self.asm.b(resume);
        if can_cross {
            let crossing = self.crossing(missing, resume, slow, span, table);
            self.cross(crossing);
        }
    }
}
