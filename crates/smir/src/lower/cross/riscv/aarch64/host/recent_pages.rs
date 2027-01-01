//! Comparisons with the pages that the last accesses used.

use super::encoding::*;
use super::{A, Assembler, B, PAGE_BYTES};
use crate::lower::cross::riscv::engine::masm::{Alu, Cc, Gpr, Label, Masm};

impl Assembler {
    /// [`Masm::probe_recent_page`].
    pub(super) fn compare_recent_page(
        &mut self,
        table: Gpr,
        entry: i32,
        address: Gpr,
        size: u32,
        other: Label,
    ) -> Gpr {
        self.emit(pair(true, false, A, B, table, entry));
        // The tag has no bits below the number of the page.
        let page = !0xfff | i64::from(size - 1);
        self.alu_imm(Alu::And, true, Self::T1, address, page);
        self.cmp(true, A, Self::T1);
        self.jump_if(Cc::Ne, other);
        B
    }

    /// [`Masm::probe_recent_range`].
    pub(super) fn compare_recent_range(
        &mut self,
        table: Gpr,
        entry: i32,
        address: Gpr,
        span: u32,
        other: Label,
    ) -> Gpr {
        self.emit(pair(true, false, A, B, table, entry));
        // The offset of the first byte, with bits above it if the page is another
        // one. The addend of an unused entry has bits below those of a page.
        self.three(EOR, true, A, A, address);
        self.emit(three_registers(ORR, true, A, A, B, 64 - 12));
        self.cmp_imm(true, A, i64::from(PAGE_BYTES - span));
        self.jump_if(Cc::Ugt, other);
        B
    }
}
