//! Atomic memory lowering (`AtomicLoad`, `AtomicStore`, `AtomicRmw`, `Cas`, `CasPair`)
//! for `Aarch64X86_64Lowerer`.

use crate::smir::ir::types::{Address, AtomicOp, MemWidth, MemoryOrder, OpWidth, VReg};
use crate::smir::lower::LowerError;
use crate::smir::lower::cross::aarch64_x86_abi::{encode_atomic_op, encode_memory_order};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};

use super::{
    A64_ATOMIC_RMW_FN_OFFSET, A64_CAS_FN_OFFSET, A64_CAS_PAIR_FN_OFFSET, ACC, ADDR,
    Aarch64X86_64Lowerer, B0, B1, B3, HI, RHS, STATE,
};

impl Aarch64X86_64Lowerer {
    pub(super) fn lower_atomic_load(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let (_op_width, size) = Self::scalar_mem_width(width)?;
        if matches!(order, MemoryOrder::SeqCst) {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mfence();
        }
        self.load_addr_to(addr, guest_pc, ADDR)?;
        self.emit_checked_mem_load(guest_pc, size, false)?;
        if matches!(
            order,
            MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mfence();
        }
        self.store_reg_to(dst, ACC, OpWidth::W64)
    }

    pub(super) fn lower_atomic_store(
        &mut self,
        guest_pc: u64,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_mem_width(width)?;
        if matches!(
            order,
            MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mfence();
        }
        self.load_addr_to(addr, guest_pc, ADDR)?;
        self.load_vreg_to(src, HI, op_width)?;
        self.emit_checked_mem_store(guest_pc, size)?;
        if matches!(
            order,
            MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            // ARMv8 RCsc forbids STLR -> LDAR reordering; x86 TSO permits
            // Store -> Load reordering without MFENCE.
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mfence();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_atomic_rmw(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        src: VReg,
        op: AtomicOp,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if !self.atomic_helpers {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 AtomicRmw {op:?} {width:?} requires an atomic memory helper"),
            });
        }
        let (op_width, size) = Self::scalar_mem_width(width)?;
        // Callback: extern "C" fn(ctx, addr, src, op_code, size, order_code) -> A64LoadRet
        self.load_addr_to(addr, guest_pc, ADDR)?;
        self.load_vreg_to(src, HI, op_width)?;
        self.emit_normalize_gpr_width(HI, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, A64_ATOMIC_RMW_FN_OFFSET, OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(RHS, encode_atomic_op(op) as i64, OpWidth::W64);
            e.emit_mov_ri(B0, size, OpWidth::W64);
            e.emit_mov_ri(B1, encode_memory_order(order) as i64, OpWidth::W64);
        }
        self.emit_ctx_helper_call(B3, true);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(HI, HI, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_fault_bail(guest_pc);
        self.patch_rel32_to_current(ok)?;
        self.emit_normalize_gpr_width(ACC, op_width)?;
        self.store_reg_to(dst, ACC, OpWidth::W64)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_cas(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        success: VReg,
        addr: &Address,
        expected: VReg,
        new_val: VReg,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if !self.atomic_helpers {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 CAS {width:?} requires an atomic compare-and-swap helper"),
            });
        }
        let (op_width, size) = Self::scalar_mem_width(width)?;
        // Callback: extern "C" fn(ctx, addr, expected, new_val, size, order_code) -> A64LoadRet
        // We save `expected` on the stack across the helper call so we can
        // compute `success = (old == expected)` cleanly without extra return words.
        self.load_addr_to(addr, guest_pc, ADDR)?;
        self.load_vreg_to(expected, HI, op_width)?;
        self.emit_normalize_gpr_width(HI, op_width)?;
        self.load_vreg_to(new_val, RHS, op_width)?;
        self.emit_normalize_gpr_width(RHS, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(PhysReg::Rsp, 16, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 0, HI, OpWidth::W64);
            e.emit_mov_rm(B3, STATE, A64_CAS_FN_OFFSET, OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_ri(B0, size, OpWidth::W64);
            e.emit_mov_ri(B1, encode_memory_order(order) as i64, OpWidth::W64);
        }
        self.emit_ctx_helper_call(B3, true);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(HI, HI, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_fault_bail(guest_pc);
        self.patch_rel32_to_current(ok)?;

        self.emit_normalize_gpr_width(ACC, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B0, PhysReg::Rsp, 0, OpWidth::W64);
            e.emit_add_ri(PhysReg::Rsp, 16, OpWidth::W64);
            e.emit_cmp_rr(ACC, B0, OpWidth::W64);
            e.emit_setcc(X86Cond::E, B1);
            e.emit_movzx(B1, B1, OpWidth::W8, OpWidth::W64);
        }
        self.store_reg_to(dst, ACC, OpWidth::W64)?;
        self.store_reg_to(success, B1, OpWidth::W64)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower_cas_pair(
        &mut self,
        guest_pc: u64,
        dst_lo: VReg,
        dst_hi: VReg,
        success: VReg,
        addr: &Address,
        expected_lo: VReg,
        expected_hi: VReg,
        new_lo: VReg,
        new_hi: VReg,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if !self.atomic_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 CASP requires an atomic compare-and-swap-pair helper".into(),
            });
        }
        let (op_width, size) = (OpWidth::W64, 8i64);

        // Allocate 64-byte `A64CasPairArgs` on stack (16-byte aligned):
        // [0]=expected_lo, [8]=expected_hi, [16]=new_lo, [24]=new_hi,
        // [32]=old_lo, [40]=old_hi, [48]=size, [56]=success
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(PhysReg::Rsp, 64, OpWidth::W64);
        }
        self.load_vreg_to(expected_lo, ACC, op_width)?;
        self.emit_normalize_gpr_width(ACC, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(PhysReg::Rsp, 0, ACC, OpWidth::W64);
        }
        self.load_vreg_to(expected_hi, ACC, op_width)?;
        self.emit_normalize_gpr_width(ACC, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(PhysReg::Rsp, 8, ACC, OpWidth::W64);
        }
        self.load_vreg_to(new_lo, ACC, op_width)?;
        self.emit_normalize_gpr_width(ACC, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(PhysReg::Rsp, 16, ACC, OpWidth::W64);
        }
        self.load_vreg_to(new_hi, ACC, op_width)?;
        self.emit_normalize_gpr_width(ACC, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(PhysReg::Rsp, 24, ACC, OpWidth::W64);
            e.emit_mov_ri(ACC, size, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rsp, 48, ACC, OpWidth::W64);
        }

        // Callback: extern "C" fn(ctx, addr, args_ptr, order_code) -> ok
        self.load_addr_to(addr, guest_pc, ADDR)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, A64_CAS_PAIR_FN_OFFSET, OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(HI, PhysReg::Rsp, OpWidth::W64);
            e.emit_mov_ri(RHS, encode_memory_order(order) as i64, OpWidth::W64);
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

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, PhysReg::Rsp, 32, OpWidth::W64);
        }
        self.store_reg_to(dst_lo, ACC, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, PhysReg::Rsp, 40, OpWidth::W64);
        }
        self.store_reg_to(dst_hi, ACC, op_width)?;
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, PhysReg::Rsp, 56, OpWidth::W64);
            e.emit_add_ri(PhysReg::Rsp, 64, OpWidth::W64);
        }
        self.store_reg_to(success, ACC, OpWidth::W64)
    }
}
