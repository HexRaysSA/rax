//! Ordered loads and stores, and atomic read-modify-write operations.
//!
//! An access that finds its page in the fast TLB uses a locked host instruction,
//! which is atomic for every other observer of guest RAM and orders all accesses
//! around it. Other accesses use callbacks. x86-64 orders ordinary loads and
//! stores as `LDAR` and `STLR` require, except for a store and a later load.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_64::{encode_atomic_op, encode_memory_order};
use crate::ir::types::{Address, AtomicOp, DispSize, MemWidth, MemoryOrder, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::access::{Outcome, Receiver};
use super::asm::Mem;
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

/// Offsets in `A64CasPairArgs`.
mod pair {
    pub(super) const EXPECTED: i32 = 0;
    pub(super) const NEW: i32 = 16;
    pub(super) const OLD: i32 = 32;
    pub(super) const SIZE: i32 = 48;
    pub(super) const SUCCESS: i32 = 56;
}

/// One locked instruction for an operation whose old value nobody reads: the
/// opcode of its 8-bit form with a register source.
fn locked_opcode(op: AtomicOp) -> Option<u8> {
    match op {
        AtomicOp::Add => Some(0x00),
        AtomicOp::Or => Some(0x08),
        AtomicOp::And => Some(0x20),
        AtomicOp::Sub => Some(0x28),
        AtomicOp::Xor => Some(0x30),
        _ => None,
    }
}

impl Aarch64X86_64Lowerer {
    pub(super) fn lower_atomic_load(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        _order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let (_, size) = Self::scalar_mem_width(width)?;
        let address = self.guest_address(addr, guest_pc)?;
        if !self.fast_tlb_enabled {
            self.emit_load_call(guest_pc, address, size, false)?;
            return self.write_gpr(dst, ACC);
        }
        let misses = self.emit_aligned_tlb_lookup(guest_pc, address, size, false, B0)?;
        let work = self.dst_gpr(dst, ACC);
        self.emit_host_load(work, Mem::at(B0, 0), size, false);
        self.write_gpr(dst, work)?;
        self.emit_cold_path(misses, move |s| {
            s.emit_load_call(guest_pc, address, size, false)?;
            s.write_gpr(dst, ACC)
        });
        Ok(())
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
        // A later load must not pass a store with release semantics.
        let fenced = order != MemoryOrder::Relaxed;
        let address = self.guest_address(addr, guest_pc)?;
        if !self.fast_tlb_enabled {
            return self.emit_checked_ordered_store(guest_pc, src, address, size, fenced);
        }
        let misses = self.emit_aligned_tlb_lookup(guest_pc, address, size, true, B0)?;
        if fenced {
            self.load_vreg_to(src, HI, OpWidth::W64)?;
            self.asm()
                .emit_xchg_mr_disp(B0, 0, DispSize::Auto, HI, op_width);
        } else {
            let value = self.read_gpr(src, HI)?;
            self.asm().emit_mov_mr(B0, 0, value, op_width);
        }
        self.emit_cold_path(misses, move |s| {
            s.emit_checked_ordered_store(guest_pc, src, address, size, fenced)
        });
        Ok(())
    }

    fn emit_checked_ordered_store(
        &mut self,
        guest_pc: u64,
        src: VReg,
        address: PhysReg,
        size: i64,
        fenced: bool,
    ) -> Result<(), LowerError> {
        self.load_vreg_to(src, HI, OpWidth::W64)?;
        self.emit_store_call(guest_pc, address, size)?;
        if fenced {
            self.asm().emit_mfence();
        }
        Ok(())
    }

    /// Load the low `width` bits of `vreg`, zero-extended.
    pub(super) fn load_zero_extended(
        &mut self,
        vreg: VReg,
        dst: PhysReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        self.load_vreg_to(vreg, dst, width)?;
        self.emit_normalize_gpr_width(dst, width)
    }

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
        let address = self.guest_address(addr, guest_pc)?;
        // atomic_rmw_fn(ctx, address, src, op, size, order) -> { old, ok }
        let checked = move |s: &mut Self| {
            s.load_zero_extended(src, HI, op_width)?;
            s.emit_copy(ADDR, address, OpWidth::W64);
            s.emit_mov_imm(RHS, encode_atomic_op(op) as i64, OpWidth::W64);
            s.emit_mov_imm(B0, size, OpWidth::W64);
            s.emit_checked_call(
                guest_pc,
                Aarch64GuestRegs::ATOMIC_RMW_FN_OFFSET,
                Receiver::Context,
                Outcome::Value,
                Some(encode_memory_order(order) as i64),
            )?;
            s.store_reg_to(dst, ACC, op_width)
        };
        if !self.fast_tlb_enabled {
            return checked(self);
        }
        let misses = self.emit_aligned_tlb_lookup(guest_pc, address, size, true, ADDR)?;
        self.emit_host_rmw(dst, src, op, op_width)?;
        self.emit_cold_path(misses, checked);
        Ok(())
    }

    /// Apply `op` to the value at the host address in `ADDR`.
    fn emit_host_rmw(
        &mut self,
        dst: VReg,
        src: VReg,
        op: AtomicOp,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        const AUTO: DispSize = DispSize::Auto;
        if self.is_unread(dst)
            && let Some(opcode) = locked_opcode(op)
        {
            let value = self.read_gpr(src, HI)?;
            let mut e = self.asm();
            e.emit_lock_prefix();
            e.emit_alu_mem_disp(
                opcode,
                value,
                ADDR,
                0,
                AUTO,
                width,
                crate::ir::ops::X86AluEncoding::RmReg,
            );
            return Ok(());
        }
        match op {
            AtomicOp::Swap => {
                self.load_vreg_to(src, HI, OpWidth::W64)?;
                self.asm().emit_xchg_mr_disp(ADDR, 0, AUTO, HI, width);
                self.store_reg_to(dst, HI, width)
            }
            AtomicOp::Add | AtomicOp::Sub => {
                self.load_vreg_to(src, HI, OpWidth::W64)?;
                let mut e = self.asm();
                if op == AtomicOp::Sub {
                    e.emit_neg(HI, OpWidth::W64);
                }
                e.emit_lock_prefix();
                e.emit_xadd_mr_disp(ADDR, 0, AUTO, HI, width);
                self.store_reg_to(dst, HI, width)
            }
            _ => {
                let value = self.read_gpr(src, RHS)?;
                self.emit_host_load(ACC, Mem::at(ADDR, 0), i64::from(width.bits() / 8), false);
                let retry = self.code.position();
                self.emit_atomic_result(op, value, width);
                {
                    let mut e = self.asm();
                    e.emit_lock_prefix();
                    e.emit_cmpxchg_mr_disp(ADDR, 0, AUTO, HI, width);
                }
                let lost = self.emit_jcc_placeholder(X86Cond::Ne);
                self.patch_rel32(lost, retry)?;
                self.store_reg_to(dst, ACC, width)
            }
        }
    }

    /// Compute the new value for the old one in `ACC` in the low `width` bits of
    /// `HI`.
    fn emit_atomic_result(&mut self, op: AtomicOp, value: PhysReg, width: OpWidth) {
        let word = OpWidth::W64;
        let mut e = self.asm();
        let keeps_old = match op {
            AtomicOp::Max => X86Cond::Ge,
            AtomicOp::Min => X86Cond::Le,
            AtomicOp::Umax => X86Cond::Ae,
            AtomicOp::Umin => X86Cond::Be,
            AtomicOp::Neg => {
                e.emit_mov_rr(HI, ACC, word);
                return e.emit_neg(HI, word);
            }
            AtomicOp::Swap => return e.emit_mov_rr(HI, value, word),
            AtomicOp::Add
            | AtomicOp::Sub
            | AtomicOp::And
            | AtomicOp::Or
            | AtomicOp::Xor
            | AtomicOp::Nand => {
                e.emit_mov_rr(HI, ACC, word);
                match op {
                    AtomicOp::Add => e.emit_add_rr(HI, value, word),
                    AtomicOp::Sub => e.emit_sub_rr(HI, value, word),
                    AtomicOp::Or => e.emit_or_rr(HI, value, word),
                    AtomicOp::Xor => e.emit_xor_rr(HI, value, word),
                    _ => e.emit_and_rr(HI, value, word),
                }
                if op == AtomicOp::Nand {
                    e.emit_not(HI, word);
                }
                return;
            }
        };
        e.emit_mov_rr(HI, value, word);
        e.emit_cmp_rr(ACC, value, width);
        e.emit_cmovcc(keeps_old, HI, ACC, word);
    }

    pub(super) fn lower_cas(
        &mut self,
        guest_pc: u64,
        [dst, success]: [VReg; 2],
        addr: &Address,
        [expected, new]: [VReg; 2],
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if !self.atomic_helpers {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 CAS {width:?} requires an atomic compare-and-swap helper"),
            });
        }
        let (op_width, size) = Self::scalar_mem_width(width)?;
        let address = self.guest_address(addr, guest_pc)?;
        let checked = move |s: &mut Self| {
            s.load_zero_extended(expected, HI, op_width)?;
            s.load_zero_extended(new, RHS, op_width)?;
            s.emit_cas_call(guest_pc, address, size, order)?;
            if !s.is_unread(success) {
                s.load_zero_extended(expected, RHS, op_width)?;
                s.asm().emit_cmp_rr(ACC, RHS, OpWidth::W64);
                s.emit_equality_value(HI);
                s.store_reg_to(dst, ACC, op_width)?;
                return s.write_gpr(success, HI);
            }
            s.store_reg_to(dst, ACC, op_width)
        };
        if !self.fast_tlb_enabled {
            return checked(self);
        }
        let misses = self.emit_aligned_tlb_lookup(guest_pc, address, size, true, ADDR)?;
        self.load_vreg_to(expected, ACC, OpWidth::W64)?;
        let value = self.read_gpr(new, RHS)?;
        {
            let mut e = self.asm();
            e.emit_lock_prefix();
            e.emit_cmpxchg_mr_disp(ADDR, 0, DispSize::Auto, value, op_width);
        }
        if !self.is_unread(success) {
            self.emit_equality_value(HI);
        }
        self.store_reg_to(dst, ACC, op_width)?;
        self.write_gpr(success, HI)?;
        self.emit_cold_path(misses, checked);
        Ok(())
    }

    /// `cas_fn(ctx, address, HI, RHS, size, order) -> { ACC: old, HI: ok }`.
    /// `HI` is the expected value and `RHS` the new one.
    pub(super) fn emit_cas_call(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        size: i64,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        self.emit_copy(ADDR, address, OpWidth::W64);
        self.emit_mov_imm(B0, size, OpWidth::W64);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::CAS_FN_OFFSET,
            Receiver::Context,
            Outcome::Value,
            Some(encode_memory_order(order) as i64),
        )
    }

    /// Set `dst` to 1 if ZF is set and to 0 otherwise.
    fn emit_equality_value(&mut self, dst: PhysReg) {
        let mut e = self.asm();
        e.emit_setcc(X86Cond::E, dst);
        e.emit_movzx(dst, dst, OpWidth::W8, OpWidth::W32);
    }

    pub(super) fn lower_cas_pair(
        &mut self,
        guest_pc: u64,
        dsts: [VReg; 2],
        success: VReg,
        addr: &Address,
        expected: [VReg; 2],
        new: [VReg; 2],
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if !self.atomic_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 CASP requires an atomic compare-and-swap-pair helper".into(),
            });
        }
        let address = self.guest_address(addr, guest_pc)?;
        let checked = move |s: &mut Self| {
            s.emit_checked_cas_pair(guest_pc, dsts, success, address, expected, new, order)
        };
        if !self.fast_tlb_enabled || !self.host.cmpxchg16b {
            return checked(self);
        }
        let misses = self.emit_aligned_tlb_lookup(guest_pc, address, 16, true, ADDR)?;
        self.emit_load_new_pair(new)?;
        self.load_vreg_to(expected[0], ACC, OpWidth::W64)?;
        self.load_vreg_to(expected[1], HI, OpWidth::W64)?;
        self.emit_host_cas_pair();
        self.emit_equality_value(RHS);
        self.write_gpr(dsts[0], ACC)?;
        self.write_gpr(dsts[1], HI)?;
        self.write_gpr(success, RHS)?;
        self.emit_cold_path(misses, checked);
        Ok(())
    }

    /// Load the new value for [`Self::emit_host_cas_pair`]. `CMPXCHG16B` takes it
    /// from RCX:RBX, but RBX can be the home of a guest register, so that half
    /// waits in `B0`.
    pub(super) fn emit_load_new_pair(&mut self, new: [VReg; 2]) -> Result<(), LowerError> {
        self.load_vreg_to(new[0], B0, OpWidth::W64)?;
        self.load_vreg_to(new[1], RHS, OpWidth::W64)
    }

    /// Replace the 16 bytes at the host address in `ADDR` if they are the value in
    /// `ACC` and `HI`, which receive the old one. Sets ZF if they were.
    pub(super) fn emit_host_cas_pair(&mut self) {
        let mut e = self.asm();
        e.emit_xchg(PhysReg::Rbx, B0, OpWidth::W64);
        e.emit_lock_prefix();
        e.emit_cmpxchg16b_disp(ADDR, 0, DispSize::Auto);
        e.emit_mov_rr(PhysReg::Rbx, B0, OpWidth::W64);
    }

    /// Replace the 16 bytes at `address` through the callback if they are the
    /// value in the frame at the slots `expected`. Sets ZF if they were.
    pub(super) fn emit_cas_pair_of_frame(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        expected: [i32; 2],
        new: [VReg; 2],
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let block = self.call_block();
        for (half, recorded) in [0, 8].into_iter().zip(expected) {
            let slot = block + pair::EXPECTED + half;
            let mut e = self.asm();
            e.emit_mov_rm(ACC, PhysReg::Rbp, recorded, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rbp, slot, ACC, OpWidth::W64);
        }
        self.emit_cas_pair_argument(block + pair::NEW, new)?;
        self.emit_cas_pair_call(guest_pc, address, block, order)?;
        self.asm().emit_alu_mi_disp(
            7, // CMP
            PhysReg::Rbp,
            block + pair::SUCCESS,
            DispSize::Auto,
            1,
            OpWidth::W64,
        );
        Ok(())
    }

    fn emit_cas_pair_argument(&mut self, slot: i32, values: [VReg; 2]) -> Result<(), LowerError> {
        for (value, slot) in values.into_iter().zip([slot, slot + 8]) {
            let value = self.read_gpr(value, ACC)?;
            self.asm()
                .emit_mov_mr(PhysReg::Rbp, slot, value, OpWidth::W64);
        }
        Ok(())
    }

    fn emit_checked_cas_pair(
        &mut self,
        guest_pc: u64,
        dsts: [VReg; 2],
        success: VReg,
        address: PhysReg,
        expected: [VReg; 2],
        new: [VReg; 2],
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let block = self.call_block();
        self.emit_cas_pair_argument(block + pair::EXPECTED, expected)?;
        self.emit_cas_pair_argument(block + pair::NEW, new)?;
        self.emit_cas_pair_call(guest_pc, address, block, order)?;
        for (dst, slot) in [
            (dsts[0], pair::OLD),
            (dsts[1], pair::OLD + 8),
            (success, pair::SUCCESS),
        ] {
            self.asm()
                .emit_mov_rm(ACC, PhysReg::Rbp, block + slot, OpWidth::W64);
            self.write_gpr(dst, ACC)?;
        }
        Ok(())
    }

    /// `cas_pair_fn(ctx, address, &A64CasPairArgs, order) -> ok` for pairs of
    /// doublewords. The frame has the arguments at `block`.
    fn emit_cas_pair_call(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        block: i32,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        self.emit_copy(ADDR, address, OpWidth::W64);
        {
            let mut e = self.asm();
            e.emit_mov_mi_disp(
                PhysReg::Rbp,
                block + pair::SIZE,
                DispSize::Auto,
                8,
                OpWidth::W64,
            );
            e.emit_lea(HI, PhysReg::Rbp, block);
        }
        self.emit_mov_imm(RHS, encode_memory_order(order) as i64, OpWidth::W64);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::CAS_PAIR_FN_OFFSET,
            Receiver::Context,
            Outcome::Status,
            None,
        )
    }
}
