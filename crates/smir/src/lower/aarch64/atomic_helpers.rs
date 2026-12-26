//! MMU-helper-backed lowering for atomics, exclusives, and fault-atomic pairs
//! on AArch64 hosts (`self.mem_helpers == true`).
//!
//! When `mem_helpers` is enabled, atomic, exclusive, and pair memory operations
//! must never emit raw host LSE / `LDXR` / `LDP` / `STP` against guest virtual
//! addresses; they route through the CPU's MMU-translated runtime callbacks in
//! [`Aarch64GuestRegs`], preserving fault precision and non-replay guarantees.
//! A compare-and-swap accesses a page that the inline fast TLB maps itself; see
//! `fast_atomic`.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_64::{encode_atomic_op, encode_memory_order};
use crate::ir::types::{Address, AtomicOp, MemWidth, MemoryOrder, OpWidth, SignExtend, VReg};
use crate::lower::LowerError;

use super::{A64_STATE_REG, Aarch64Lowerer};

impl Aarch64Lowerer {
    /// Emit an inner-shareable data memory barrier (`dmb ish`) when required by
    /// `order` in helper-backed atomic operations.
    fn emit_dmb_ish(&mut self) {
        self.emit(0xd503_3bbf); // dmb ish
    }

    pub(super) fn emit_jit_atomic_load(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if matches!(order, MemoryOrder::SeqCst) {
            self.emit_dmb_ish();
        }
        self.emit_jit_mem_load_op(guest_pc, dst, addr, width, SignExtend::Zero)?;
        if matches!(
            order,
            MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            self.emit_dmb_ish();
        }
        Ok(())
    }

    pub(super) fn emit_jit_atomic_store(
        &mut self,
        guest_pc: u64,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        if matches!(
            order,
            MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            self.emit_dmb_ish();
        }
        self.emit_jit_mem_store_op(guest_pc, src, addr, width)?;
        if matches!(
            order,
            MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            self.emit_dmb_ish();
        }
        Ok(())
    }

    /// Lower `AtomicRmw` through `Aarch64GuestRegs::atomic_rmw_fn`:
    /// `extern "C" fn(ctx, addr, src, op_code, size, order_code) -> A64LoadRet`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_jit_atomic_rmw(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        src: VReg,
        op: AtomicOp,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let size = Self::mem_width_bytes(width)?;
        let op_code = encode_atomic_op(op) as i64;
        let order_code = encode_memory_order(order) as i64;

        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30); // sp_delta = 16
        self.emit_mem_helper_addr_with_delta(addr, 16)?; // x1 = addr
        self.emit_load_mem_operand(2, src, 16)?; // x2 = src
        self.emit_ldst_unsigned(
            0,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CTX_OFFSET as u32 / 8,
        ); // x0 = ctx
        self.emit_mov_imm(3, op_code, OpWidth::W64)?; // x3 = op_code
        self.emit_mov_imm(4, i64::from(size), OpWidth::W32)?; // w4 = size
        self.emit_mov_imm(5, order_code, OpWidth::W64)?; // x5 = order_code
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::ATOMIC_RMW_FN_OFFSET as u32 / 8,
        );
        let null_fn = self.code.position();
        self.emit(0xb400_0000 | 9); // cbz x9, <fault>
        self.emit_blr_reg(9); // -> x0 = old, x1 = ok
        self.emit_pop_scratch(30);

        let cbz_ok = self.code.position();
        self.emit(0xb400_0000 | 1); // cbz x1, <fault_after_pop>
        self.emit_store_spilled_mem_dst(0, dst, 0)?;
        self.emit_mem_helper_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000); // b <done>

        // Null fn pointer path still has LR pushed on stack.
        self.patch_compare_branch_to_current(null_fn, 9, false)?;
        self.emit_pop_scratch(30);
        self.patch_compare_branch_to_current(cbz_ok, 1, false)?;
        self.emit_mem_helper_reload()?;
        self.emit_mem_fault_exit(guest_pc)?;
        self.patch_branch_to_current(done)?;
        Ok(())
    }

    /// Lower `Cas` through `Aarch64GuestRegs::cas_fn`:
    /// `extern "C" fn(ctx, addr, expected, new_val, size, order_code) -> A64LoadRet`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_jit_cas(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        success: Option<VReg>,
        addr: &Address,
        expected: VReg,
        new_val: VReg,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let size = Self::mem_width_bytes(width)?;
        let order_code = encode_memory_order(order) as i64;
        let mask = match size {
            1 => 0xffu64,
            2 => 0xffffu64,
            4 => 0xffff_ffffu64,
            _ => u64::MAX,
        };

        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30);
        self.emit_mem_helper_addr_with_delta(addr, 16)?; // x1 = addr
        self.emit_load_mem_operand(2, expected, 16)?; // x2 = expected
        self.emit_load_mem_operand(3, new_val, 16)?; // x3 = new_val
        self.emit_ldst_unsigned(
            0,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CTX_OFFSET as u32 / 8,
        );
        self.emit_mov_imm(4, i64::from(size), OpWidth::W32)?; // w4 = size
        self.emit_mov_imm(5, order_code, OpWidth::W64)?; // x5 = order_code
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CAS_FN_OFFSET as u32 / 8,
        );
        let null_fn = self.code.position();
        self.emit(0xb400_0000 | 9); // cbz x9, <fault_pop>
        self.emit_blr_reg(9); // -> x0 = old, x1 = ok
        self.emit_pop_scratch(30);

        let cbz_ok = self.code.position();
        self.emit(0xb400_0000 | 1); // cbz x1, <fault>
        if let Some(succ_reg) = success {
            // Re-load expected into x2 and compare masked values into x3 = (old == expected).
            self.emit_load_mem_operand(2, expected, 0)?;
            if mask != u64::MAX {
                self.emit_mov_imm(3, mask as i64, OpWidth::W64)?;
                self.emit_logic_reg_n(2, 2, 3, 0b00, false, OpWidth::W64)?;
                self.emit_logic_reg_n(4, 0, 3, 0b00, false, OpWidth::W64)?;
                self.emit_addsub_reg(31, 4, 2, true, true, OpWidth::W64)?; // cmp x4, x2
            } else {
                self.emit_addsub_reg(31, 0, 2, true, true, OpWidth::W64)?; // cmp x0, x2
            }
            // cset x3, eq (csinc x3, xzr, xzr, ne -> cond=1)
            self.emit(0x9a9f_17e3);
            self.emit_store_spilled_mem_dst(3, succ_reg, 0)?;
        }
        self.emit_store_spilled_mem_dst(0, dst, 0)?;
        self.emit_mem_helper_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000);

        self.patch_compare_branch_to_current(null_fn, 9, false)?;
        self.emit_pop_scratch(30);
        self.patch_compare_branch_to_current(cbz_ok, 1, false)?;
        self.emit_mem_helper_reload()?;
        self.emit_mem_fault_exit(guest_pc)?;
        self.patch_branch_to_current(done)?;
        Ok(())
    }

    /// Lower `CasPair` through `Aarch64GuestRegs::cas_pair_fn`:
    /// `extern "C" fn(ctx, addr, args: *mut A64CasPairArgs, order_code) -> ok`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_jit_cas_pair(
        &mut self,
        guest_pc: u64,
        dst_lo: VReg,
        dst_hi: VReg,
        success: Option<VReg>,
        addr: &Address,
        expected_lo: VReg,
        expected_hi: VReg,
        new_lo: VReg,
        new_hi: VReg,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let order_code = encode_memory_order(order) as i64;
        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30); // +16
        // Reserve 64 bytes on stack for A64CasPairArgs (8 * u64), sp_delta = 80.
        self.emit_addsub_imm(31, 31, 64, true, false, OpWidth::W64)?;
        self.emit_load_mem_operand(9, expected_lo, 80)?;
        self.emit_ldst_unsigned(9, 31, 3, 0b00, 0); // expected_lo @ 0
        self.emit_load_mem_operand(9, expected_hi, 80)?;
        self.emit_ldst_unsigned(9, 31, 3, 0b00, 1); // expected_hi @ 8
        self.emit_load_mem_operand(9, new_lo, 80)?;
        self.emit_ldst_unsigned(9, 31, 3, 0b00, 2); // new_lo @ 16
        self.emit_load_mem_operand(9, new_hi, 80)?;
        self.emit_ldst_unsigned(9, 31, 3, 0b00, 3); // new_hi @ 24
        self.emit_mov_imm(9, 8, OpWidth::W64)?;
        self.emit_ldst_unsigned(9, 31, 3, 0b00, 6); // size = 8 @ 48

        self.emit_mem_helper_addr_with_delta(addr, 80)?; // x1 = addr
        self.emit_ldst_unsigned(
            0,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CTX_OFFSET as u32 / 8,
        );
        self.emit_addsub_imm(2, 31, 0, false, false, OpWidth::W64)?; // x2 = sp (args_ptr)
        self.emit_mov_imm(3, order_code, OpWidth::W64)?; // x3 = order
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CAS_PAIR_FN_OFFSET as u32 / 8,
        );
        let null_fn = self.code.position();
        self.emit(0xb400_0000 | 9); // cbz x9, <fault_cleanup>
        self.emit_blr_reg(9); // -> x0 = ok
        let cbz_ok = self.code.position();
        self.emit(0xb400_0000); // cbz x0, <fault_cleanup>

        // Load old_lo @ 32, old_hi @ 40, success @ 56 before freeing stack args.
        self.emit_ldst_unsigned(1, 31, 3, 0b01, 4);
        self.emit_ldst_unsigned(2, 31, 3, 0b01, 5);
        self.emit_ldst_unsigned(3, 31, 3, 0b01, 7);
        self.emit_addsub_imm(31, 31, 64, false, false, OpWidth::W64)?;
        self.emit_pop_scratch(30);
        self.emit_store_spilled_mem_dst(1, dst_lo, 0)?;
        self.emit_store_spilled_mem_dst(2, dst_hi, 0)?;
        if let Some(succ) = success {
            self.emit_store_spilled_mem_dst(3, succ, 0)?;
        }
        self.emit_mem_helper_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000);

        self.patch_compare_branch_to_current(null_fn, 9, false)?;
        self.patch_compare_branch_to_current(cbz_ok, 0, false)?;
        self.emit_addsub_imm(31, 31, 64, false, false, OpWidth::W64)?;
        self.emit_pop_scratch(30);
        self.emit_mem_helper_reload()?;
        self.emit_mem_fault_exit(guest_pc)?;
        self.patch_branch_to_current(done)?;
        Ok(())
    }

    /// Lower `LoadExclusive` through `Aarch64GuestRegs::load_excl_fn`:
    /// `extern "C" fn(ctx, addr, size) -> A64LoadRet`.
    pub(super) fn emit_jit_load_exclusive(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let size = Self::mem_width_bytes(width)?;
        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30);
        self.emit_mem_helper_addr_with_delta(addr, 16)?; // x1 = addr
        self.emit_ldst_unsigned(
            0,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CTX_OFFSET as u32 / 8,
        );
        self.emit_mov_imm(2, i64::from(size), OpWidth::W32)?;
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::LOAD_EXCL_FN_OFFSET as u32 / 8,
        );
        let null_fn = self.code.position();
        self.emit(0xb400_0000 | 9);
        self.emit_blr_reg(9); // -> x0 = value, x1 = ok
        self.emit_pop_scratch(30);

        let cbz_ok = self.code.position();
        self.emit(0xb400_0000 | 1);
        if matches!(
            order,
            MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            self.emit_dmb_ish();
        }
        self.emit_store_spilled_mem_dst(0, dst, 0)?;
        self.emit_mem_helper_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000);

        self.patch_compare_branch_to_current(null_fn, 9, false)?;
        self.emit_pop_scratch(30);
        self.patch_compare_branch_to_current(cbz_ok, 1, false)?;
        self.emit_mem_helper_reload()?;
        self.emit_mem_fault_exit(guest_pc)?;
        self.patch_branch_to_current(done)?;
        Ok(())
    }

    /// Lower `StoreExclusive` through `Aarch64GuestRegs::store_excl_fn`:
    /// `extern "C" fn(ctx, addr, value, size) -> A64LoadRet` (`value = status`, `ok = access_ok`).
    pub(super) fn emit_jit_store_exclusive(
        &mut self,
        guest_pc: u64,
        status: VReg,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let size = Self::mem_width_bytes(width)?;
        if matches!(
            order,
            MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            self.emit_dmb_ish();
        }
        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30);
        self.emit_mem_helper_addr_with_delta(addr, 16)?; // x1 = addr
        self.emit_load_mem_operand(2, src, 16)?; // x2 = value
        self.emit_ldst_unsigned(
            0,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CTX_OFFSET as u32 / 8,
        );
        self.emit_mov_imm(3, i64::from(size), OpWidth::W32)?;
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::STORE_EXCL_FN_OFFSET as u32 / 8,
        );
        let null_fn = self.code.position();
        self.emit(0xb400_0000 | 9);
        self.emit_blr_reg(9); // -> x0 = status (0=ok, 1=fail), x1 = access_ok
        self.emit_pop_scratch(30);

        let cbz_ok = self.code.position();
        self.emit(0xb400_0000 | 1);
        if matches!(
            order,
            MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
        ) {
            self.emit_dmb_ish();
        }
        self.emit_store_spilled_mem_dst(0, status, 0)?;
        self.emit_mem_helper_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000);

        self.patch_compare_branch_to_current(null_fn, 9, false)?;
        self.emit_pop_scratch(30);
        self.patch_compare_branch_to_current(cbz_ok, 1, false)?;
        self.emit_mem_helper_reload()?;
        self.emit_mem_fault_exit(guest_pc)?;
        self.patch_branch_to_current(done)?;
        Ok(())
    }

    /// Lower `ClearExclusive` through `Aarch64GuestRegs::clear_excl_fn(ctx)` when
    /// `mem_helpers` is enabled so the CPU's shared exclusive monitor clears.
    pub(super) fn emit_jit_clear_exclusive(&mut self) -> Result<(), LowerError> {
        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30);
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CLEAR_EXCL_FN_OFFSET as u32 / 8,
        );
        let skip = self.code.position();
        self.emit(0xb400_0000 | 9);
        self.emit_ldst_unsigned(
            0,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CTX_OFFSET as u32 / 8,
        );
        self.emit_blr_reg(9);
        self.patch_compare_branch_to_current(skip, 9, false)?;
        self.emit_pop_scratch(30);
        self.emit_mem_helper_reload()?;
        Ok(())
    }

    /// Lower `LoadPair` via fault-atomic `pair_load_fn(ctx, addr, size, out1, out2) -> ok`
    /// when `pair_load_fn != 0` (falling back to fault-bail if null).
    pub(super) fn emit_jit_atomic_pair_load(
        &mut self,
        guest_pc: u64,
        dst1: VReg,
        dst2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let size = Self::mem_width_bytes(width)?;
        if !matches!(size, 4 | 8) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 pair load width {width:?}"),
            });
        }
        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30); // +16
        self.emit_addsub_imm(31, 31, 16, true, false, OpWidth::W64)?; // out_pair @ [sp], sp_delta = 32
        self.emit_mem_helper_addr_with_delta(addr, 32)?; // x1 = addr
        self.emit_ldst_unsigned(
            0,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CTX_OFFSET as u32 / 8,
        );
        self.emit_mov_imm(2, i64::from(size), OpWidth::W32)?; // w2 = size
        self.emit_addsub_imm(3, 31, 0, false, false, OpWidth::W64)?; // x3 = &out1
        self.emit_addsub_imm(4, 31, 8, false, false, OpWidth::W64)?; // x4 = &out2
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::PAIR_LOAD_FN_OFFSET as u32 / 8,
        );
        let null_fn = self.code.position();
        self.emit(0xb400_0000 | 9);
        self.emit_blr_reg(9); // -> x0 = ok
        let cbz_ok = self.code.position();
        self.emit(0xb400_0000);

        self.emit_ldst_unsigned(1, 31, 3, 0b01, 0); // v1
        self.emit_ldst_unsigned(2, 31, 3, 0b01, 1); // v2
        self.emit_addsub_imm(31, 31, 16, false, false, OpWidth::W64)?;
        self.emit_pop_scratch(30);
        if self.mem_helper_addr_width == OpWidth::W32 {
            self.emit_mov_reg(1, 1, OpWidth::W32)?;
            self.emit_mov_reg(2, 2, OpWidth::W32)?;
        }
        self.emit_store_spilled_mem_dst(1, dst1, 0)?;
        self.emit_store_spilled_mem_dst(2, dst2, 0)?;
        self.emit_mem_helper_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000);

        self.patch_compare_branch_to_current(null_fn, 9, false)?;
        self.patch_compare_branch_to_current(cbz_ok, 0, false)?;
        self.emit_addsub_imm(31, 31, 16, false, false, OpWidth::W64)?;
        self.emit_pop_scratch(30);
        self.emit_mem_helper_reload()?;
        self.emit_mem_fault_exit(guest_pc)?;
        self.patch_branch_to_current(done)?;
        Ok(())
    }

    /// Lower `StorePair` via fault-atomic `pair_store_fn(ctx, addr, v1, v2, size) -> ok`.
    pub(super) fn emit_jit_atomic_pair_store(
        &mut self,
        guest_pc: u64,
        src1: VReg,
        src2: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let size = Self::mem_width_bytes(width)?;
        if !matches!(size, 4 | 8) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 pair store width {width:?}"),
            });
        }
        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30); // sp_delta = 16
        self.emit_mem_helper_addr_with_delta(addr, 16)?; // x1 = addr
        self.emit_load_mem_operand(2, src1, 16)?; // x2 = v1
        self.emit_load_mem_operand(3, src2, 16)?; // x3 = v2
        self.emit_ldst_unsigned(
            0,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::CTX_OFFSET as u32 / 8,
        );
        self.emit_mov_imm(4, i64::from(size), OpWidth::W32)?; // w4 = size
        self.emit_ldst_unsigned(
            9,
            A64_STATE_REG,
            3,
            0b01,
            Aarch64GuestRegs::PAIR_STORE_FN_OFFSET as u32 / 8,
        );
        let null_fn = self.code.position();
        self.emit(0xb400_0000 | 9);
        self.emit_blr_reg(9); // -> x0 = ok
        self.emit_pop_scratch(30);

        let cbz_ok = self.code.position();
        self.emit(0xb400_0000);
        self.emit_mem_helper_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000);

        self.patch_compare_branch_to_current(null_fn, 9, false)?;
        self.emit_pop_scratch(30);
        self.patch_compare_branch_to_current(cbz_ok, 0, false)?;
        self.emit_mem_helper_reload()?;
        self.emit_mem_fault_exit(guest_pc)?;
        self.patch_branch_to_current(done)?;
        Ok(())
    }
}
