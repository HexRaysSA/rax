//! Loads and stores of two registers at a host address.
//!
//! `FEAT_LSE2` makes a pair of general-purpose registers or of S registers one
//! access for the other CPUs if all its bytes are in 16 aligned ones, see the
//! accessor `Mem` in
//! `docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`. Two words are
//! then one doubleword, which an x86-64 processor transfers at once inside of a
//! cache line. For two doublewords, processors with AVX guarantee that only of
//! `MOVDQA` and the like (Intel SDM volume 3A, section 10.1.1), which need an
//! aligned address. Other processors have no such load or store, so there the
//! doublewords stay two accesses.

use crate::ir::types::{OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::access::Stored;
use super::asm::{Mem, PUNPCKLDQ, X0, X2};
use super::{Aarch64X86_64Lowerer, HI, RHS};

const WORD: i64 = 4;
const DOUBLEWORD: i64 = 8;

impl Aarch64X86_64Lowerer {
    /// A pair of registers in 16 aligned bytes is one access. Set this if the
    /// guest has `FEAT_LSE2` and other CPUs run on the same memory.
    pub fn set_single_pairs(&mut self, single: bool) {
        self.single_pairs = single;
    }

    fn has_single_pairs(&self, size: i64) -> bool {
        self.single_pairs && (size == WORD || size == DOUBLEWORD && self.host.avx)
    }

    /// Put the address of `mem` in `address`.
    pub(super) fn emit_address_of(&mut self, address: PhysReg, mem: Mem) {
        match mem.index {
            Some(index) => self
                .asm()
                .emit_lea_sib(address, Some(mem.base), index, 1, mem.disp),
            None => self.asm().emit_lea(address, mem.base, mem.disp),
        }
    }

    /// Jump if the address of `mem` is no multiple of 16. Uses `scratch`.
    fn emit_misaligned_jump(&mut self, mem: Mem, scratch: PhysReg) -> usize {
        self.emit_address_of(scratch, mem);
        self.asm().emit_test_ri(scratch, 15, OpWidth::W32);
        self.emit_jcc_placeholder(X86Cond::Ne)
    }

    /// Load `first` and `second` with `size` bytes each, zero-extended. `first` is
    /// not in the address, and `second` may be. Uses `HI`, which may be `first`,
    /// and `X0` and `X2`.
    pub(super) fn emit_host_pair_load(
        &mut self,
        [first, second]: [PhysReg; 2],
        mem: Mem,
        size: i64,
    ) {
        let one_by_one = move |s: &mut Self| {
            s.emit_host_load(first, mem, size, false);
            s.emit_host_load(second, mem.offset(size as i32), size, false);
        };
        if !self.has_single_pairs(size) {
            return one_by_one(self);
        }
        if size == WORD {
            self.emit_host_load(first, mem, DOUBLEWORD, false);
            let mut e = self.asm();
            e.emit_mov_rr(second, first, OpWidth::W64);
            e.emit_shr_ri(second, 32, OpWidth::W64);
            e.emit_mov_rr(first, first, OpWidth::W32);
            return;
        }
        let misaligned = self.emit_misaligned_jump(mem, HI);
        self.load_aligned_vector128(X0, mem);
        self.vector_to_gpr(first, X0);
        self.emit_extract_element(second, X0, DOUBLEWORD as u32, 1);
        self.emit_cold_path(vec![misaligned], move |s| {
            one_by_one(s);
            Ok(())
        });
    }

    /// Store the low `size` bytes of `first`, which may be in `HI`, and of the
    /// register `second` of the guest. Uses `HI`, `RHS`, `X0` and `X2`.
    pub(super) fn emit_host_pair_store(
        &mut self,
        mem: Mem,
        first: Stored,
        second: VReg,
        size: i64,
    ) -> Result<(), LowerError> {
        let one_by_one = move |s: &mut Self| {
            s.emit_host_store(mem, first, size);
            // The second value may use HI again, since the first one is stored.
            let value = s.read_stored(second, size)?;
            s.emit_host_store(mem.offset(size as i32), value, size);
            Ok(())
        };
        if !self.has_single_pairs(size) {
            return one_by_one(self);
        }
        if size == WORD {
            self.emit_stored_value(HI, first);
            self.load_vreg_to(second, RHS, OpWidth::W64)?;
            let mut e = self.asm();
            e.emit_mov_rr(HI, HI, OpWidth::W32);
            e.emit_shl_ri(RHS, 32, OpWidth::W64);
            e.emit_or_rr(HI, RHS, OpWidth::W64);
            self.emit_host_store(mem, Stored::General(HI), DOUBLEWORD);
            return Ok(());
        }
        let misaligned = self.emit_misaligned_jump(mem, RHS);
        let both_zero = matches!(first, Stored::Immediate(0)) && second == VReg::Imm(0);
        if both_zero {
            self.zero_vector(X0);
        } else {
            match first {
                Stored::Vector(register) => self.copy_vector(X0, register),
                Stored::General(register) => self.gpr_to_vector(X0, register),
                Stored::Immediate(_) => {
                    self.emit_stored_value(HI, first);
                    self.gpr_to_vector(X0, HI);
                }
            }
            let value = self.read_gpr(second, RHS)?;
            self.emit_insert_element(X0, value, DOUBLEWORD as u32, 1);
        }
        self.store_aligned_vector128(mem, X0);
        self.emit_cold_path(vec![misaligned], one_by_one);
        Ok(())
    }

    /// Load two vector registers of `size` bytes, with zeros above them. Uses
    /// `HI`.
    pub(super) fn emit_host_vector_pair_load(
        &mut self,
        [first, second]: [PhysReg; 2],
        mem: Mem,
        size: i64,
    ) {
        if size == WORD && self.has_single_pairs(size) {
            self.emit_host_load(HI, mem, DOUBLEWORD, false);
            self.gpr32_to_vector(first, HI);
            self.asm().emit_shr_ri(HI, 32, OpWidth::W64);
            return self.gpr32_to_vector(second, HI);
        }
        self.emit_host_vector_load(first, mem, size);
        self.emit_host_vector_load(second, mem.offset(size as i32), size);
    }

    /// Store the low `size` bytes of two vector registers. Uses `X2`.
    pub(super) fn emit_host_vector_pair_store(
        &mut self,
        mem: Mem,
        [first, second]: [PhysReg; 2],
        size: i64,
    ) {
        if size == WORD && self.has_single_pairs(size) {
            self.vector_op(PUNPCKLDQ, X2, first, second);
            return self.store_vector64(mem, X2);
        }
        self.emit_host_vector_store(mem, first, size);
        self.emit_host_vector_store(mem.offset(size as i32), second, size);
    }
}
