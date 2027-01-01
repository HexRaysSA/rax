//! Accesses that start in one page and end in the next one.
//!
//! A lookup compares the page of the last byte with the entry of the first one, so
//! such an access misses even if the fast TLB has both pages. A loop over vectors
//! without alignment does that once for each page that it walks, and a callback
//! moves all registers twice. The code of a miss therefore looks for both pages
//! before it calls back. The entries are the ones that a hit would use, so this
//! happens under the same conditions.
//!
//! If the pages follow each other in the host, the ordinary code of the access runs
//! with the host address of its first byte. Otherwise it runs with the address of
//! the call block in the frame. A load finds its bytes there. A store leaves them
//! there for [`Stub::StoreToTwoPages`]. An access of a vector or of a pair is one
//! access for other CPUs only within 16 aligned bytes, so none across two pages is.
//! The parts of it that are one access are aligned, and both directions move those
//! at once, see [`X86Emitter::emit_store_to_two_pages`].
//!
//! [`X86Emitter::emit_store_to_two_pages`]: crate::lower::x86_64::X86Emitter::emit_store_to_two_pages

use crate::abi::aarch64::A64FastTlbEntry;
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::Mem;
use super::stubs::Stub;
use super::tlb::{CMP_OPCODE, TlbTable};
use super::{ACC, ADDR, Aarch64X86_64Lowerer, HI, RHS, STATE};

/// Offsets of what a store keeps in the call block, behind its operand of up to 32
/// bytes: the host addresses of its first byte and of its second page, and the number
/// of bytes in front of that page or zero if the store is complete.
const FIRST_BYTE: i32 = 32;
const SECOND_PAGE: i32 = 40;
const FIRST_COUNT: i32 = 48;

impl Aarch64X86_64Lowerer {
    /// Make an access of `bytes` bytes that has missed: with the entries of two pages,
    /// or by `callback`. `inline` and `callback` are those of
    /// [`Self::finish_access`]. This is code of a cold path.
    pub(super) fn emit_missed_access(
        &mut self,
        address: PhysReg,
        bytes: i64,
        writes: bool,
        inline: &impl Fn(&mut Self, Mem) -> Result<(), LowerError>,
        callback: impl FnOnce(&mut Self, PhysReg) -> Result<(), LowerError> + Send + 'static,
    ) -> Result<(), LowerError> {
        debug_assert!(self.emitting_cold_path);
        // Pages with allocation tags are in another table.
        if !matches!(bytes, 16 | 32) || self.omit_frame || self.tagged_memory.is_some() {
            return callback(self, address);
        }
        let bytes = bytes as u8;
        self.emit_copy(ACC, address, OpWidth::W64);
        self.emit_stub_call(Stub::LookUpTwoPages { bytes, writes });
        let missing = self.emit_jcc_placeholder(X86Cond::Ne);
        inline(self, Mem::at(ACC, 0))?;
        if writes {
            self.emit_stub_call(Stub::StoreToTwoPages(bytes));
        }
        self.emit_cold_path(vec![missing], move |s| callback(s, address));
        Ok(())
    }

    /// Body of [`Stub::LookUpTwoPages`]. `ACC` has the guest address. ZF is clear if a
    /// page is missing. Otherwise `ACC` has the address of the operand. Keeps all other
    /// registers except `RHS`: a store has its operands there already, and the callback
    /// needs the guest address.
    pub(super) fn emit_two_page_lookup_stub(
        &mut self,
        bytes: u8,
        writes: bool,
    ) -> Result<(), LowerError> {
        let (bytes, width) = (i32::from(bytes), OpWidth::W64);
        let table = TlbTable::new(writes, false);
        let block = self.call_block();
        for register in [HI, ADDR] {
            self.asm().emit_push(register);
        }
        self.asm().emit_mov_rr(ADDR, ACC, width);
        let mut missing = Vec::with_capacity(2);
        for (last_byte, distance) in [(false, RHS), (true, ACC)] {
            let offset = if last_byte { bytes - 1 } else { 0 };
            self.asm().emit_lea(HI, ADDR, offset);
            self.emit_entry_offset(HI);
            self.emit_add_table(ACC, table);
            self.asm().emit_and_ri(HI, -4096, width);
            self.emit_alu_operand(CMP_OPCODE, HI, Mem::at(ACC, 0));
            missing.push(self.emit_jcc_placeholder(X86Cond::Ne));
            let addend = A64FastTlbEntry::HOST_ADDEND_OFFSET;
            self.asm().emit_mov_rm(distance, ACC, addend, width);
        }
        // RCX and RDX have the distances from the guest to the host now, and RAX has the
        // second page.
        self.asm().emit_xchg(HI, ACC, width);
        if writes {
            self.emit_plan_store(block)?;
        } else {
            let mut e = self.asm();
            e.emit_push(STATE);
            e.emit_load_from_two_pages(bytes, PhysReg::Rbp, block);
            e.emit_pop(STATE);
            e.emit_mov_rr(ACC, ADDR, width);
        }
        self.asm().emit_cmp_rr(ACC, ACC, OpWidth::W32);
        for jump in missing {
            self.patch_rel32_to_current(jump)?;
        }
        let mut e = self.asm();
        e.emit_pop(ADDR);
        e.emit_pop(HI);
        e.emit_ret();
        Ok(())
    }

    /// Set `ACC` to the host address of a store if its pages follow each other. Set it
    /// to `block` in the frame otherwise, and keep there what
    /// [`Stub::StoreToTwoPages`] needs. `RHS` and `HI` have the distances of the pages,
    /// `ACC` the guest address of the second one and `ADDR` that of the first byte.
    fn emit_plan_store(&mut self, block: i32) -> Result<(), LowerError> {
        let width = OpWidth::W64;
        let frame = PhysReg::Rbp;
        self.asm().emit_cmp_rr(RHS, HI, width);
        let apart = self.emit_jcc_placeholder(X86Cond::Ne);
        let mut e = self.asm();
        e.emit_lea_sib(ACC, Some(ADDR), RHS, 1, 0);
        e.emit_mov_mi_disp(frame, block + FIRST_COUNT, DispSize::Auto, 0, width);
        let done = self.emit_jmp_placeholder();
        self.patch_rel32_to_current(apart)?;
        let mut e = self.asm();
        e.emit_add_rr(HI, ACC, width);
        e.emit_mov_mr(frame, block + SECOND_PAGE, HI, width);
        e.emit_sub_rr(ACC, ADDR, width);
        e.emit_mov_mr(frame, block + FIRST_COUNT, ACC, width);
        e.emit_add_rr(ADDR, RHS, width);
        e.emit_mov_mr(frame, block + FIRST_BYTE, ADDR, width);
        e.emit_lea(ACC, frame, block);
        self.patch_rel32_to_current(done)
    }

    /// Body of [`Stub::StoreToTwoPages`]. Every scratch register is free.
    pub(super) fn emit_split_store_stub(&mut self, bytes: u8) -> Result<(), LowerError> {
        let (frame, block) = (PhysReg::Rbp, self.call_block());
        let mut e = self.asm();
        e.emit_mov_rm(ACC, frame, block + FIRST_COUNT, OpWidth::W64);
        e.emit_test_rr(ACC, ACC, OpWidth::W32);
        let complete = self.emit_jcc_placeholder(X86Cond::E);
        let mut e = self.asm();
        e.emit_mov_rm(RHS, frame, block + FIRST_BYTE, OpWidth::W64);
        e.emit_mov_rm(HI, frame, block + SECOND_PAGE, OpWidth::W64);
        e.emit_push(STATE);
        e.emit_lea(STATE, frame, block);
        e.emit_store_to_two_pages(i32::from(bytes));
        e.emit_pop(STATE);
        self.patch_rel32_to_current(complete)?;
        self.asm().emit_ret();
        Ok(())
    }
}
