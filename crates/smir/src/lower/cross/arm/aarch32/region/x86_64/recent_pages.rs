//! Comparison of an address with the [last page](super::super::recent_pages) of its
//! base register.

use super::super::crossings::Apart;
use super::super::emit::Label;
use super::super::op::Value;
use super::super::recent_pages::{Lookup, PageCheck, recent_page_of};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Rm, ShiftOp, mem};
use super::memory::ENTRY_ADDEND;
use super::{Emitter, Stub, state};
use crate::abi::aarch32::region::{A32_PAGE_SHIFT, A32NativeState};

/// Keeps a host address for a few instructions. A probe and an exception return use the
/// fields in front of it.
const KEPT: Rm = state(A32NativeState::SCRATCH_OFFSET + 24);

/// Some bytes of guest memory.
#[derive(Clone, Copy)]
pub(super) struct Span {
    /// Where the address came from.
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
    table: u32,
    /// The address of the instruction.
    pc: u32,
}

impl Emitter {
    /// Turns the address of `span` in EAX into its host address in RAX. If the table
    /// whose pointer is at the offset `table` does not have it, the code goes to `slow`
    /// with EAX unchanged. Uses RCX and RDX.
    pub(super) fn locate(&mut self, span: Span, table: u32, lookup: Lookup, slow: Label) {
        match lookup {
            Lookup::Recent { pc } if Self::has_recent_pages(table) => {
                self.compare_page(span, table, pc, slow);
            }
            _ => self.probe_pages(span, table, slow),
        }
    }

    /// Whether native code looks at the recent pages of a table.
    pub(super) fn has_recent_pages(table: u32) -> bool {
        [
            A32NativeState::READ_TABLE_OFFSET,
            A32NativeState::WRITE_TABLE_OFFSET,
        ]
        .contains(&table)
    }

    fn compare_page(&mut self, span: Span, table: u32, pc: u32, slow: Label) {
        const OFFSET: Rm = Rm::Reg(RCX);
        let entry = self.asm.new_label();
        let resume = self.asm.new_label();
        let check = PageCheck::new(span.size, span.align_mask);
        let place = recent_page_of(span.base);
        let others = !check.offset_bits();
        self.asm.mov_64(RDX, state(table));
        if check.last_unit == 0 {
            self.asm.mov(RCX, Rm::Reg(RAX));
            self.asm.arith_imm(Arith::And, OFFSET, others);
            self.asm.arith_64(Arith::Cmp, RCX, mem(RDX, place));
        } else {
            self.asm.mov_64(RCX, mem(RDX, place));
            self.asm.arith_64(Arith::Xor, RCX, Rm::Reg(RAX));
            self.asm
                .arith_imm_64(Arith::Add, OFFSET, check.last_unit as i32);
            self.asm.arith_imm_64(Arith::And, OFFSET, others as i32);
        }
        self.asm.jcc(Cond::NotEqual, entry);
        self.asm.arith_64(Arith::Add, RAX, mem(RDX, place + 8));
        self.asm.bind(resume);
        self.stubs.push(Stub::OtherPage(OtherPage {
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
        self.check_alignment(span.align_mask, slow);
        self.find_page(span.size, table, missing);
        let place = recent_page_of(span.base);
        self.asm.store_64(KEPT, RAX);
        self.asm
            .shift_imm(ShiftOp::Shl, Rm::Reg(RDX), A32_PAGE_SHIFT as u8);
        self.asm.mov_64(RCX, ENTRY_ADDEND);
        self.asm.mov_64(RAX, state(table));
        self.asm.store_64(mem(RAX, place), RDX);
        self.asm.store_64(mem(RAX, place + 8), RCX);
        self.asm.mov_64(RAX, KEPT);

        let left = state(A32NativeState::PAGE_CHANGES_LEFT_OFFSET);
        self.asm.arith_imm_64(Arith::Sub, left, 1);
        self.asm.jcc(Cond::Equal, report);
        self.asm.jmp(resume);

        self.asm.bind(report);
        // The upper half is zero.
        self.asm
            .mov_imm(state(A32NativeState::PAGE_CHANGE_PC_OFFSET), pc);
        self.asm.jmp(resume);
        if can_cross {
            let crossing = self.crossing(missing, resume, slow, span, table);
            self.cross(crossing);
        }
    }
}
