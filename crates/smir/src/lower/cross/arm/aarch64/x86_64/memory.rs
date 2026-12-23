//! Fault-checked scalar memory lowering for `Aarch64X86_64Lowerer`.
//! `vector_memory` lowers accesses to V registers.

use crate::ir::types::{Address, MemWidth, OpWidth, SignExtend, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::{X86Cond, X86Emitter};

use super::vector_memory::is_vector_register;
use super::{
    A64_CLEAR_EXCL_FN_OFFSET, A64_CTX_OFFSET, A64_EXCLUSIVE_ADDR_OFFSET, A64_EXCLUSIVE_SIZE_OFFSET,
    A64_EXCLUSIVE_VALID_OFFSET, A64_LOAD_EXCL_FN_OFFSET, A64_LOAD_FN_OFFSET,
    A64_PAIR_LOAD_FN_OFFSET, A64_PAIR_STORE_FN_OFFSET, A64_STORE_EXCL_FN_OFFSET,
    A64_STORE_FN_OFFSET, ACC, ADDR, Aarch64X86_64Lowerer, B0, B1, B3, HI, RHS, STATE,
};

impl Aarch64X86_64Lowerer {
    pub(super) fn scalar_mem_width(width: MemWidth) -> Result<(OpWidth, i64), LowerError> {
        match width {
            MemWidth::B1 => Ok((OpWidth::W8, 1)),
            MemWidth::B2 => Ok((OpWidth::W16, 2)),
            MemWidth::B4 => Ok((OpWidth::W32, 4)),
            MemWidth::B8 => Ok((OpWidth::W64, 8)),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 scalar memory width {width:?}"),
            }),
        }
    }

    /// Invoke a `ctx`-first memory callback (`load_fn`, `store_fn`,
    /// `atomic_rmw_fn`, `cas_fn`, `cas_pair_fn`) with `STATE` saved across the
    /// call. When `returns_pair` is true, normalizes a two-word `A64LoadRet`
    /// into `(RAX = value, RDX = ok)` on both Unix and Windows x86-64.
    pub(super) fn emit_ctx_helper_call(&mut self, target: PhysReg, returns_pair: bool) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(STATE);
        e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
        e.emit_mov_rm(STATE, STATE, A64_CTX_OFFSET, OpWidth::W64);
        drop(e);
        crate::lower::x86_64::helper_abi::emit_host_c_call(&mut self.code, target, returns_pair);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
        e.emit_pop(STATE);
    }

    /// Invoke a `state`-first callback (`vec_load_fn`, `vec_store_fn`,
    /// `fp_op_fn`, `simd_op_fn`) with `STATE` saved across the call.
    pub(super) fn emit_state_helper_call(&mut self, target: PhysReg, returns_pair: bool) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(STATE);
        e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
        drop(e);
        crate::lower::x86_64::helper_abi::emit_host_c_call(&mut self.code, target, returns_pair);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
        e.emit_pop(STATE);
    }

    fn setup_mem_load(&mut self, size: i64, signed: bool) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(B3, STATE, A64_LOAD_FN_OFFSET, OpWidth::W64);
        e.emit_mov_ri(HI, size, OpWidth::W64);
        e.emit_mov_ri(RHS, i64::from(signed), OpWidth::W64);
    }

    fn setup_mem_store(&mut self, size: i64) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(B3, STATE, A64_STORE_FN_OFFSET, OpWidth::W64);
        e.emit_mov_ri(RHS, size, OpWidth::W64);
    }

    /// Call `load_fn(ctx, ADDR, size, signed) -> A64LoadRet { value: RAX, ok: RDX }`.
    /// Bails cleanly at `guest_pc` if `load_fn == 0` or `ok == 0`.
    pub(super) fn emit_checked_mem_load(
        &mut self,
        guest_pc: u64,
        size: i64,
        signed: bool,
    ) -> Result<(), LowerError> {
        self.setup_mem_load(size, signed);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_ctx_helper_call(B3, true);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(HI, HI, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_fault_bail(guest_pc);
        self.patch_rel32_to_current(ok)
    }

    /// Call `store_fn(ctx, ADDR, HI, size) -> ok: RAX`.
    /// Bails cleanly at `guest_pc` if `store_fn == 0` or `ok == 0`.
    pub(super) fn emit_checked_mem_store(
        &mut self,
        guest_pc: u64,
        size: i64,
    ) -> Result<(), LowerError> {
        self.setup_mem_store(size);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_ctx_helper_call(B3, false);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_fault_bail(guest_pc);
        self.patch_rel32_to_current(ok)
    }

    pub(super) fn lower_load(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        sign: SignExtend,
    ) -> Result<(), LowerError> {
        let (_op_width, size) = Self::scalar_mem_width(width)?;
        let signed = matches!(sign, SignExtend::Sign);
        self.load_addr_to(addr, guest_pc, ADDR)?;
        if self.fast_tlb_enabled {
            self.emit_fast_tlb_mem_load(guest_pc, size, signed);
        } else {
            self.emit_checked_mem_load(guest_pc, size, signed)?;
        }
        self.store_reg_to(dst, ACC, OpWidth::W64)
    }

    pub(super) fn lower_load_exclusive(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let (_op_width, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, guest_pc, ADDR)?;
        if self.atomic_helpers {
            // If `load_excl_fn` is populated, delegate to the CPU's real
            // exclusive monitor (`load_excl_fn(ctx, addr, size) -> A64LoadRet`).
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(B3, STATE, A64_LOAD_EXCL_FN_OFFSET, OpWidth::W64);
                e.emit_test_rr(B3, B3, OpWidth::W64);
            }
            let use_inline = self.emit_jcc_placeholder(X86Cond::E);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_ri(HI, size, OpWidth::W64);
            }
            self.emit_ctx_helper_call(B3, true);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_test_rr(HI, HI, OpWidth::W64);
            }
            let ok_excl = self.emit_jcc_placeholder(X86Cond::Ne);
            self.emit_fault_bail(guest_pc);
            self.patch_rel32_to_current(ok_excl)?;
            self.store_reg_to(dst, ACC, OpWidth::W64)?;
            let done_excl = self.emit_jmp_placeholder();

            self.patch_rel32_to_current(use_inline)?;
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_sub_ri(PhysReg::Rsp, 16, OpWidth::W64);
                e.emit_mov_mr(PhysReg::Rsp, 0, ADDR, OpWidth::W64);
            }
            self.emit_checked_mem_load(guest_pc, size, false)?;
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(B0, PhysReg::Rsp, 0, OpWidth::W64);
                e.emit_add_ri(PhysReg::Rsp, 16, OpWidth::W64);
                e.emit_mov_mr(STATE, A64_EXCLUSIVE_ADDR_OFFSET, B0, OpWidth::W64);
                e.emit_mov_ri(B0, size, OpWidth::W64);
                e.emit_mov_mr(STATE, A64_EXCLUSIVE_SIZE_OFFSET, B0, OpWidth::W64);
                e.emit_mov_ri(B0, 1, OpWidth::W64);
                e.emit_mov_mr(STATE, A64_EXCLUSIVE_VALID_OFFSET, B0, OpWidth::W64);
            }
            self.store_reg_to(dst, ACC, OpWidth::W64)?;
            return self.patch_rel32_to_current(done_excl);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(PhysReg::Rsp, 16, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 0, ADDR, OpWidth::W64);
        }
        self.emit_checked_mem_load(guest_pc, size, false)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B0, PhysReg::Rsp, 0, OpWidth::W64);
            e.emit_add_ri(PhysReg::Rsp, 16, OpWidth::W64);
            e.emit_mov_mr(STATE, A64_EXCLUSIVE_ADDR_OFFSET, B0, OpWidth::W64);
            e.emit_mov_ri(B0, size, OpWidth::W64);
            e.emit_mov_mr(STATE, A64_EXCLUSIVE_SIZE_OFFSET, B0, OpWidth::W64);
            e.emit_mov_ri(B0, 1, OpWidth::W64);
            e.emit_mov_mr(STATE, A64_EXCLUSIVE_VALID_OFFSET, B0, OpWidth::W64);
        }
        self.store_reg_to(dst, ACC, OpWidth::W64)
    }

    pub(super) fn lower_store(
        &mut self,
        guest_pc: u64,
        src: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, guest_pc, ADDR)?;
        self.load_vreg_to(src, HI, op_width)?;
        if self.fast_tlb_enabled {
            self.emit_fast_tlb_mem_store(guest_pc, size);
            Ok(())
        } else {
            self.emit_checked_mem_store(guest_pc, size)
        }
    }

    /// Call `pair_load_fn(ctx, ADDR, size, &out1, &out2) -> ok`, which checks
    /// both halves before it reads either, leaving the values in `ACC` and `HI`.
    /// Bails cleanly at `guest_pc` if `pair_load_fn == 0` or `ok == 0`.
    pub(super) fn emit_checked_pair_load(
        &mut self,
        guest_pc: u64,
        size: i64,
    ) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, A64_PAIR_LOAD_FN_OFFSET, OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(PhysReg::Rsp, 16, OpWidth::W64);
            e.emit_mov_ri(HI, size, OpWidth::W64);
            e.emit_mov_rr(RHS, PhysReg::Rsp, OpWidth::W64);
            e.emit_mov_rr(B0, PhysReg::Rsp, OpWidth::W64);
            e.emit_add_ri(B0, 8, OpWidth::W64);
        }
        self.emit_ctx_helper_call(B3, false);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_fault_bail(guest_pc);
        self.patch_rel32_to_current(ok)?;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(ACC, PhysReg::Rsp, 0, OpWidth::W64);
        e.emit_mov_rm(HI, PhysReg::Rsp, 8, OpWidth::W64);
        e.emit_add_ri(PhysReg::Rsp, 16, OpWidth::W64);
        Ok(())
    }

    /// Call `pair_store_fn(ctx, ADDR, HI, RHS, size) -> ok`, which checks both
    /// halves before it writes either. Bails cleanly at `guest_pc` if
    /// `pair_store_fn == 0` or `ok == 0`.
    pub(super) fn emit_checked_pair_store(
        &mut self,
        guest_pc: u64,
        size: i64,
    ) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, A64_PAIR_STORE_FN_OFFSET, OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(B0, size, OpWidth::W64);
        }
        self.emit_ctx_helper_call(B3, false);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_fault_bail(guest_pc);
        self.patch_rel32_to_current(ok)
    }

    /// Perform both loads before publishing either destination so a second-word
    /// fault preserves both `dst1` and `dst2`. When `atomic_pair_helpers` is
    /// enabled, `pair_load_fn` checks both halves, and the fast TLB can serve
    /// the pair inline.
    pub(super) fn lower_load_pair(
        &mut self,
        guest_pc: u64,
        dst1: VReg,
        dst2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if is_vector_register(dst1) || is_vector_register(dst2) {
            return self.lower_vector_load_pair(guest_pc, [dst1, dst2], addr, width);
        }
        let (_op_width, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, guest_pc, ADDR)?;
        if self.atomic_pair_helpers {
            if self.fast_tlb_enabled && matches!(size, 4 | 8) {
                self.emit_fast_tlb_pair_load(guest_pc, size);
            } else {
                self.emit_checked_pair_load(guest_pc, size)?;
            }
            self.store_reg_to(dst2, HI, OpWidth::W64)?;
            return self.store_reg_to(dst1, ACC, OpWidth::W64);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(PhysReg::Rsp, 16, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 0, ADDR, OpWidth::W64);
        }
        self.emit_checked_mem_load(guest_pc, size, false)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(PhysReg::Rsp, 8, ACC, OpWidth::W64);
            e.emit_mov_rm(ADDR, PhysReg::Rsp, 0, OpWidth::W64);
            e.emit_add_ri(ADDR, size, OpWidth::W64);
        }
        self.emit_checked_mem_load(guest_pc, size, false)?;
        self.store_reg_to(dst2, ACC, OpWidth::W64)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_add_ri(PhysReg::Rsp, 16, OpWidth::W64);
        }
        self.store_reg_to(dst1, ACC, OpWidth::W64)
    }

    pub(super) fn lower_store_pair(
        &mut self,
        guest_pc: u64,
        src1: VReg,
        src2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if is_vector_register(src1) || is_vector_register(src2) {
            return self.lower_vector_store_pair(guest_pc, [src1, src2], addr, width);
        }
        let (op_width, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, guest_pc, ADDR)?;
        if self.atomic_pair_helpers {
            self.load_vreg_to(src1, HI, op_width)?;
            self.load_vreg_to(src2, RHS, op_width)?;
            if self.fast_tlb_enabled && matches!(size, 4 | 8) {
                self.emit_fast_tlb_pair_store(guest_pc, size);
                return Ok(());
            }
            return self.emit_checked_pair_store(guest_pc, size);
        }
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(PhysReg::Rsp, 16, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 0, ADDR, OpWidth::W64);
        }

        self.load_vreg_to(src1, HI, op_width)?;
        self.emit_checked_mem_store(guest_pc, size)?;

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ADDR, PhysReg::Rsp, 0, OpWidth::W64);
            e.emit_add_ri(ADDR, size, OpWidth::W64);
        }
        self.load_vreg_to(src2, HI, op_width)?;
        self.emit_checked_mem_store(guest_pc, size)?;

        let mut e = X86Emitter::new(&mut self.code);
        e.emit_add_ri(PhysReg::Rsp, 16, OpWidth::W64);
        Ok(())
    }

    pub(super) fn lower_store_exclusive(
        &mut self,
        guest_pc: u64,
        status: VReg,
        src: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_mem_width(width)?;
        self.load_addr_to(addr, guest_pc, ADDR)?;
        self.load_vreg_to(src, HI, op_width)?;
        if self.atomic_helpers {
            // `store_excl_fn(ctx, addr, value, size) -> A64LoadRet { value: status, ok }`
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(B3, STATE, A64_STORE_EXCL_FN_OFFSET, OpWidth::W64);
                e.emit_test_rr(B3, B3, OpWidth::W64);
            }
            let use_inline = self.emit_jcc_placeholder(X86Cond::E);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_ri(RHS, size, OpWidth::W64);
            }
            self.emit_ctx_helper_call(B3, true);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_test_rr(HI, HI, OpWidth::W64);
            }
            let ok_excl = self.emit_jcc_placeholder(X86Cond::Ne);
            self.emit_fault_bail(guest_pc);
            self.patch_rel32_to_current(ok_excl)?;
            self.store_reg_to(status, ACC, OpWidth::W32)?;
            let done_excl = self.emit_jmp_placeholder();

            self.patch_rel32_to_current(use_inline)?;
            self.lower_store_exclusive_inline(status, size)?;
            return self.patch_rel32_to_current(done_excl);
        }
        self.lower_store_exclusive_inline(status, size)
    }

    fn lower_store_exclusive_inline(&mut self, status: VReg, size: i64) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B0, STATE, A64_EXCLUSIVE_VALID_OFFSET, OpWidth::W64);
            e.emit_cmp_ri(B0, 1, OpWidth::W64);
        }
        let fail_valid = self.emit_jcc_placeholder(X86Cond::Ne);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B0, STATE, A64_EXCLUSIVE_ADDR_OFFSET, OpWidth::W64);
            e.emit_cmp_rr(B0, ADDR, OpWidth::W64);
        }
        let fail_addr = self.emit_jcc_placeholder(X86Cond::Ne);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B0, STATE, A64_EXCLUSIVE_SIZE_OFFSET, OpWidth::W64);
            e.emit_cmp_ri(B0, size, OpWidth::W64);
        }
        let fail_size = self.emit_jcc_placeholder(X86Cond::Ne);

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, A64_STORE_FN_OFFSET, OpWidth::W64);
            e.emit_mov_ri(RHS, size, OpWidth::W64);
        }
        self.emit_ctx_helper_call(B3, false);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
            e.emit_setcc(X86Cond::E, ACC);
            e.emit_movzx(ACC, ACC, OpWidth::W8, OpWidth::W64);
        }
        let done = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(fail_valid)?;
        self.patch_rel32_to_current(fail_addr)?;
        self.patch_rel32_to_current(fail_size)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(ACC, 1, OpWidth::W64);
        }

        self.patch_rel32_to_current(done)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_xor_rr(B0, B0, OpWidth::W64);
            e.emit_mov_mr(STATE, A64_EXCLUSIVE_VALID_OFFSET, B0, OpWidth::W64);
        }
        self.store_reg_to(status, ACC, OpWidth::W32)
    }

    pub(super) fn lower_clear_exclusive(&mut self) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_xor_rr(ACC, ACC, OpWidth::W64);
            e.emit_mov_mr(STATE, A64_EXCLUSIVE_VALID_OFFSET, ACC, OpWidth::W64);
        }
        if self.atomic_helpers {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(B3, STATE, A64_CLEAR_EXCL_FN_OFFSET, OpWidth::W64);
                e.emit_test_rr(B3, B3, OpWidth::W64);
            }
            let skip = self.emit_jcc_placeholder(X86Cond::E);
            self.emit_ctx_helper_call(B3, false);
            self.patch_rel32_to_current(skip)?;
        }
        let _ = B1;
        Ok(())
    }
}
