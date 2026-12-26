//! Load-exclusive, store-exclusive and clear-exclusive.
//!
//! A load-exclusive that finds its page in the fast TLB arms a monitor in the
//! frame: address, size and value. The store-exclusive compares the memory with
//! the recorded value and replaces it in one locked instruction, so a changed
//! value fails it. Architecturally a store of the same value by another observer
//! would fail it too, so a CPU with peers must not use this monitor, see
//! [`Aarch64X86_64Lowerer::set_shared_memory`]. That leaves devices as other
//! observers. Whether a store of the same CPU clears the monitor is
//! IMPLEMENTATION DEFINED.
//!
//! Every other exclusive access uses the monitor of the runtime. Only one of the
//! two monitors is ever armed: arming the one in the frame clears the other, and
//! the code around interpreted instructions and exits passes an armed monitor on
//! to the runtime.
//!
//! Without callbacks for exclusive accesses, the runtime monitor is a record in
//! the guest state that only the address and the size are compared with.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, DispSize, MemWidth, MemoryOrder, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::access::{Outcome, Receiver};
use super::asm::Mem;
use super::stubs::Stub;
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS, STATE};

/// Bytes of the monitor in the frame.
const MONITOR_BYTES: usize = 32;
/// Size of the access that armed it, or zero.
const SIZE: i32 = 0;
const ADDRESS: i32 = 8;
const VALUE: i32 = 16;
/// Nonzero once the monitor of the runtime has been cleared.
const RUNTIME_CLEARED: i32 = 24;

/// Whether `kind` uses an exclusive monitor.
pub(super) fn uses_monitor(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::LoadExclusive { .. } | OpKind::StoreExclusive { .. } | OpKind::ClearExclusive
    )
}

impl Aarch64X86_64Lowerer {
    /// Reserve the monitor in the frame.
    pub(super) fn reserve_monitor(&mut self) {
        self.monitor = Some(self.frame_slot(MONITOR_BYTES));
    }

    fn set_frame_word(&mut self, slot: i32, value: i64) {
        self.asm()
            .emit_mov_mi_disp(PhysReg::Rbp, slot, DispSize::Auto, value, OpWidth::W64);
    }

    fn compare_frame_word(&mut self, slot: i32, value: i64) {
        self.asm().emit_alu_mi_disp(
            7, // CMP
            PhysReg::Rbp,
            slot,
            DispSize::Auto,
            value,
            OpWidth::W64,
        );
    }

    /// Disarm the monitor in the frame. The runtime may have armed its own.
    pub(super) fn emit_reset_monitor(&mut self) {
        if let Some(monitor) = self.monitor {
            self.set_frame_word(monitor + SIZE, 0);
            self.set_frame_word(monitor + RUNTIME_CLEARED, 0);
        }
    }

    /// Pass an armed monitor on to the runtime. Everything a callback may destroy
    /// has been stored.
    pub(super) fn emit_hand_off_monitor(&mut self) {
        if self.monitor.is_some() {
            self.emit_stub_call(Stub::HandOffMonitor);
        }
    }

    pub(super) fn emit_hand_off_stub(&mut self) -> Result<(), LowerError> {
        let Some(monitor) = self.monitor else {
            return Ok(());
        };
        self.compare_frame_word(monitor + SIZE, 0);
        let idle = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = self.asm();
            // The return address leaves RSP misaligned.
            e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_mov_rm(ADDR, PhysReg::Rbp, monitor + ADDRESS, OpWidth::W64);
            e.emit_mov_rm(HI, PhysReg::Rbp, monitor + SIZE, OpWidth::W64);
            e.emit_mov_rm(
                ACC,
                STATE,
                Aarch64GuestRegs::LOAD_EXCL_FN_OFFSET,
                OpWidth::W64,
            );
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let absent = self.emit_jcc_placeholder(X86Cond::E);
        // The runtime reads the memory again. If the value has changed, or if the
        // access is refused, no monitor may stay armed.
        self.emit_ctx_helper_call(ACC, true);
        self.asm().emit_test_rr(HI, HI, OpWidth::W64);
        let refused = self.emit_jcc_placeholder(X86Cond::E);
        self.asm().emit_alu_mem_disp(
            0x38, // CMP
            ACC,
            PhysReg::Rbp,
            monitor + VALUE,
            DispSize::Auto,
            OpWidth::W64,
            crate::ir::ops::X86AluEncoding::RegRm,
        );
        let armed = self.emit_jcc_placeholder(X86Cond::E);
        self.patch_rel32_to_current(refused)?;
        self.emit_clear_runtime_monitor()?;
        let cleared = self.emit_jmp_placeholder();
        self.patch_rel32_to_current(absent)?;
        self.emit_arm_state_monitor(HI);
        self.patch_all_to_current(&[armed, cleared])?;
        self.asm().emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
        self.patch_rel32_to_current(idle)?;
        self.emit_reset_monitor();
        self.asm().emit_ret();
        Ok(())
    }

    /// Call `clear_excl_fn(ctx)` if the runtime provides it, and disarm the
    /// record in the guest state. Everything a callback may destroy has been
    /// stored.
    fn emit_clear_runtime_monitor(&mut self) -> Result<(), LowerError> {
        {
            let mut e = self.asm();
            e.emit_mov_mi_disp(
                STATE,
                Aarch64GuestRegs::EXCLUSIVE_VALID_OFFSET,
                DispSize::Auto,
                0,
                OpWidth::W64,
            );
            e.emit_mov_rm(
                ACC,
                STATE,
                Aarch64GuestRegs::CLEAR_EXCL_FN_OFFSET,
                OpWidth::W64,
            );
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let absent = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_ctx_helper_call(ACC, false);
        self.patch_rel32_to_current(absent)
    }

    /// [`Self::emit_clear_runtime_monitor`] between other operations.
    fn emit_spilled_clear(&mut self) -> Result<(), LowerError> {
        let live = self.homes.live_temporaries(self.operation);
        self.emit_spill(&live)?;
        self.emit_clear_runtime_monitor()?;
        self.emit_reload(&live)
    }

    /// Record an exclusive load from the address in `ADDR` of the size in `size`
    /// in the guest state.
    fn emit_arm_state_monitor(&mut self, size: PhysReg) {
        let mut e = self.asm();
        e.emit_mov_mr(
            STATE,
            Aarch64GuestRegs::EXCLUSIVE_ADDR_OFFSET,
            ADDR,
            OpWidth::W64,
        );
        e.emit_mov_mr(
            STATE,
            Aarch64GuestRegs::EXCLUSIVE_SIZE_OFFSET,
            size,
            OpWidth::W64,
        );
        e.emit_mov_mi_disp(
            STATE,
            Aarch64GuestRegs::EXCLUSIVE_VALID_OFFSET,
            DispSize::Auto,
            1,
            OpWidth::W64,
        );
    }

    pub(super) fn lower_load_exclusive(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        _order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let (_, size) = Self::scalar_mem_width(width)?;
        let address = self.guest_address(addr, guest_pc)?;
        let Some(monitor) = self.monitor else {
            return self.emit_runtime_load_exclusive(guest_pc, dst, address, size);
        };
        let misses = self.emit_aligned_tlb_lookup(address, size, false, B0);
        self.emit_host_load(ACC, Mem::at(B0, 0), size, false);
        {
            let mut e = self.asm();
            e.emit_mov_mr(PhysReg::Rbp, monitor + ADDRESS, address, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rbp, monitor + VALUE, ACC, OpWidth::W64);
        }
        self.set_frame_word(monitor + SIZE, size);
        self.compare_frame_word(monitor + RUNTIME_CLEARED, 0);
        let first = self.emit_jcc_placeholder(X86Cond::E);
        self.write_gpr(dst, ACC)?;
        self.emit_cold_path(vec![first], move |s| {
            s.emit_spilled_clear()?;
            s.set_frame_word(monitor + RUNTIME_CLEARED, 1);
            s.asm()
                .emit_mov_rm(ACC, PhysReg::Rbp, monitor + VALUE, OpWidth::W64);
            s.write_gpr(dst, ACC)
        });
        self.emit_cold_path(misses, move |s| {
            s.emit_runtime_load_exclusive(guest_pc, dst, address, size)
        });
        Ok(())
    }

    /// Arm the monitor of the runtime.
    fn emit_runtime_load_exclusive(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        self.emit_reset_monitor();
        let mut absent = Vec::new();
        if self.atomic_helpers {
            absent.push(self.emit_test_callback(Aarch64GuestRegs::LOAD_EXCL_FN_OFFSET));
            // load_excl_fn(ctx, address, size) -> { value, ok }
            self.emit_copy(ADDR, address, OpWidth::W64);
            self.emit_mov_imm(HI, size, OpWidth::W64);
            self.emit_checked_call(
                guest_pc,
                Aarch64GuestRegs::LOAD_EXCL_FN_OFFSET,
                Receiver::Context,
                Outcome::Value,
                None,
            )?;
            self.write_gpr(dst, ACC)?;
        }
        let without_callback = move |s: &mut Self| {
            let block = s.call_block();
            s.asm()
                .emit_mov_mr(PhysReg::Rbp, block, address, OpWidth::W64);
            s.emit_load_call(guest_pc, address, size, false)?;
            s.asm().emit_mov_rm(ADDR, PhysReg::Rbp, block, OpWidth::W64);
            s.emit_mov_imm(HI, size, OpWidth::W64);
            s.emit_arm_state_monitor(HI);
            s.write_gpr(dst, ACC)
        };
        if self.atomic_helpers {
            self.emit_cold_path(absent, without_callback);
            Ok(())
        } else {
            without_callback(self)
        }
    }

    /// Jump if the callback in the guest state at `callback` is missing.
    fn emit_test_callback(&mut self, callback: i32) -> usize {
        self.asm().emit_alu_mi_disp(
            7, // CMP
            STATE,
            callback,
            DispSize::Auto,
            0,
            OpWidth::W64,
        );
        self.emit_jcc_placeholder(X86Cond::E)
    }

    pub(super) fn lower_store_exclusive(
        &mut self,
        guest_pc: u64,
        status: VReg,
        src: VReg,
        addr: &Address,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let (op_width, size) = Self::scalar_mem_width(width)?;
        let address = self.guest_address(addr, guest_pc)?;
        let Some(monitor) = self.monitor else {
            return self.emit_runtime_store_exclusive(guest_pc, status, src, address, size);
        };
        self.compare_frame_word(monitor + SIZE, size);
        let other_size = self.emit_jcc_placeholder(X86Cond::Ne);
        self.asm().emit_alu_mem_disp(
            0x38, // CMP
            address,
            PhysReg::Rbp,
            monitor + ADDRESS,
            DispSize::Auto,
            OpWidth::W64,
            crate::ir::ops::X86AluEncoding::RegRm,
        );
        let other_address = self.emit_jcc_placeholder(X86Cond::Ne);
        let misses = self.emit_aligned_tlb_lookup(address, size, true, ADDR);
        let value = self.read_gpr(src, RHS)?;
        {
            let mut e = self.asm();
            e.emit_mov_rm(ACC, PhysReg::Rbp, monitor + VALUE, OpWidth::W64);
            e.emit_lock_prefix();
            e.emit_cmpxchg_mr_disp(ADDR, 0, DispSize::Auto, value, op_width);
        }
        self.emit_exclusive_status(monitor, status)?;

        // The monitor of the runtime may be armed instead. If neither matches, the
        // runtime still checks the access, because a fault has priority.
        self.emit_cold_path(vec![other_size, other_address], move |s| {
            s.set_frame_word(monitor + SIZE, 0);
            s.emit_runtime_store_exclusive(guest_pc, status, src, address, size)
        });
        self.emit_cold_path(misses, move |s| {
            s.asm()
                .emit_mov_rm(HI, PhysReg::Rbp, monitor + VALUE, OpWidth::W64);
            s.load_zero_extended(src, RHS, op_width)?;
            s.emit_cas_call(guest_pc, address, size, order)?;
            s.asm().emit_alu_mem_disp(
                0x38, // CMP
                ACC,
                PhysReg::Rbp,
                monitor + VALUE,
                DispSize::Auto,
                OpWidth::W64,
                crate::ir::ops::X86AluEncoding::RegRm,
            );
            s.emit_exclusive_status(monitor, status)
        });
        Ok(())
    }

    /// Disarm the monitor in the frame and publish 0 if ZF is set, otherwise 1.
    fn emit_exclusive_status(&mut self, monitor: i32, status: VReg) -> Result<(), LowerError> {
        {
            let mut e = self.asm();
            e.emit_setcc(X86Cond::Ne, ACC);
            e.emit_movzx(ACC, ACC, OpWidth::W8, OpWidth::W32);
        }
        self.set_frame_word(monitor + SIZE, 0);
        self.write_gpr(status, ACC)
    }

    /// Store if the monitor of the runtime permits it.
    fn emit_runtime_store_exclusive(
        &mut self,
        guest_pc: u64,
        status: VReg,
        src: VReg,
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        let without_callback =
            move |s: &mut Self| s.emit_state_monitor_store(guest_pc, status, src, address, size);
        if !self.atomic_helpers {
            return without_callback(self);
        }
        let absent = self.emit_test_callback(Aarch64GuestRegs::STORE_EXCL_FN_OFFSET);
        // store_excl_fn(ctx, address, value, size) -> { status, ok }
        self.load_vreg_to(src, HI, OpWidth::W64)?;
        self.emit_copy(ADDR, address, OpWidth::W64);
        self.emit_mov_imm(RHS, size, OpWidth::W64);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::STORE_EXCL_FN_OFFSET,
            Receiver::Context,
            Outcome::Value,
            None,
        )?;
        self.store_reg_to(status, ACC, OpWidth::W32)?;
        self.emit_cold_path(vec![absent], without_callback);
        Ok(())
    }

    /// Store if the record in the guest state has this address and size.
    fn emit_state_monitor_store(
        &mut self,
        guest_pc: u64,
        status: VReg,
        src: VReg,
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        let mut failures = Vec::with_capacity(3);
        for (slot, value) in [
            (Aarch64GuestRegs::EXCLUSIVE_VALID_OFFSET, 1),
            (Aarch64GuestRegs::EXCLUSIVE_SIZE_OFFSET, size),
        ] {
            self.asm().emit_alu_mi_disp(
                7, // CMP
                STATE,
                slot,
                DispSize::Auto,
                value,
                OpWidth::W64,
            );
            failures.push(self.emit_jcc_placeholder(X86Cond::Ne));
        }
        self.asm().emit_alu_mem_disp(
            0x38, // CMP
            address,
            STATE,
            Aarch64GuestRegs::EXCLUSIVE_ADDR_OFFSET,
            DispSize::Auto,
            OpWidth::W64,
            crate::ir::ops::X86AluEncoding::RegRm,
        );
        failures.push(self.emit_jcc_placeholder(X86Cond::Ne));
        self.load_vreg_to(src, HI, OpWidth::W64)?;
        self.emit_store_call(guest_pc, address, size)?;
        self.disarm_state_monitor();
        self.emit_mov_imm(ACC, 0, OpWidth::W32);
        self.write_gpr(status, ACC)?;
        self.emit_cold_path(failures, move |s| {
            s.disarm_state_monitor();
            s.emit_mov_imm(ACC, 1, OpWidth::W32);
            s.write_gpr(status, ACC)
        });
        Ok(())
    }

    fn disarm_state_monitor(&mut self) {
        self.asm().emit_mov_mi_disp(
            STATE,
            Aarch64GuestRegs::EXCLUSIVE_VALID_OFFSET,
            DispSize::Auto,
            0,
            OpWidth::W64,
        );
    }

    pub(super) fn lower_clear_exclusive(&mut self) -> Result<(), LowerError> {
        if !self.atomic_helpers {
            self.disarm_state_monitor();
            return Ok(());
        }
        let Some(monitor) = self.monitor else {
            return self.emit_spilled_clear();
        };
        self.set_frame_word(monitor + SIZE, 0);
        self.compare_frame_word(monitor + RUNTIME_CLEARED, 0);
        let first = self.emit_jcc_placeholder(X86Cond::E);
        self.emit_cold_path(vec![first], move |s| {
            s.emit_spilled_clear()?;
            s.set_frame_word(monitor + RUNTIME_CLEARED, 1);
            Ok(())
        });
        Ok(())
    }
}
