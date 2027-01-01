//! Load-exclusive, store-exclusive and clear-exclusive.
//!
//! A load-exclusive that finds its page in the fast TLB arms a monitor in the
//! frame: address, size and value. The store-exclusive compares the memory with
//! the recorded value and replaces it in one locked instruction, so a changed
//! value fails it. Architecturally a store of the same value by another observer
//! would fail it too. A CPU with peers uses a version of the location where that
//! makes a difference, see `armed_monitor` and `open_granule`. Whether a store of
//! the same CPU clears the monitor is IMPLEMENTATION DEFINED.
//!
//! Every other exclusive access uses the monitor of the runtime. Only one of the
//! two monitors is ever armed: arming the one in the frame clears the other, and
//! the code around interpreted instructions and exits passes an armed monitor on
//! to the runtime. If the memory has another value then, the runtime clears its
//! monitor and gets the event that a store of another CPU sends when it clears one.
//!
//! Without callbacks for exclusive accesses, the runtime monitor is a record in
//! the guest state that only the address and the size are compared with.
//!
//! A pair of words is one doubleword. A pair of doublewords needs `CMPXCHG16B`
//! for the monitor in the frame, and a callback of its own.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::exclusive_monitor::A64FrameMonitor;
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, DispSize, MemoryOrder, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::access::{Outcome, Receiver};
use super::asm::Mem;
use super::encoded_access::{Transfer, decode};
use super::open_granule::ExclusiveStore;
use super::stubs::Stub;
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS, STATE};

/// Bytes of the monitor in the frame, which begins with an [`A64FrameMonitor`].
const MONITOR_BYTES: usize = 64;
const SIZE: i32 = A64FrameMonitor::SIZE_OFFSET;
const ADDRESS: i32 = A64FrameMonitor::ADDRESS_OFFSET;
const VALUE: i32 = A64FrameMonitor::VALUE_OFFSET;
const HOST: i32 = A64FrameMonitor::HOST_OFFSET;
/// Nonzero once the monitor of the runtime has been cleared.
const RUNTIME_CLEARED: i32 = size_of::<A64FrameMonitor>() as i32;
/// Size of a pair of doublewords.
const PAIR_SIZE: i64 = 16;

/// The registers of an exclusive access. `None` is `XZR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExclusiveValue {
    /// One register, for up to 8 bytes.
    Single(VReg),
    /// The lower and the upper half of a doubleword.
    Words([Option<VReg>; 2]),
    Doublewords([Option<VReg>; 2]),
}

/// The operand for a register of an [`ExclusiveValue`].
fn or_zero(register: Option<VReg>) -> VReg {
    register.unwrap_or(VReg::Imm(0))
}

pub(super) fn access_width(size: i64) -> OpWidth {
    match size {
        1 => OpWidth::W8,
        2 => OpWidth::W16,
        4 => OpWidth::W32,
        _ => OpWidth::W64,
    }
}

/// Whether `kind` uses an exclusive monitor.
pub(super) fn uses_monitor(kind: &OpKind) -> bool {
    let is_pair = |host| matches!(decode(host), Some(Transfer::ExclusivePair { .. }));
    match kind {
        OpKind::LoadExclusive { .. } | OpKind::StoreExclusive { .. } | OpKind::ClearExclusive => {
            true
        }
        OpKind::ArmHostAccess(access) => is_pair(access.host),
        _ => false,
    }
}

/// Whether `kind` is a store-exclusive.
pub(super) fn is_exclusive_store(kind: &OpKind) -> bool {
    match kind {
        OpKind::StoreExclusive { .. } => true,
        OpKind::ArmHostAccess(access) => uses_monitor(kind) && access.stores(),
        _ => false,
    }
}

/// The number of bytes that `kind` loads if it is a load-exclusive.
pub(super) fn exclusive_load_size(kind: &OpKind) -> Option<u32> {
    match kind {
        OpKind::LoadExclusive { width, .. } => Some(width.bytes()),
        OpKind::ArmHostAccess(access) if !access.stores() => match decode(access.host) {
            Some(Transfer::ExclusivePair { size, .. }) => Some(2 * u32::from(size)),
            _ => None,
        },
        _ => None,
    }
}

impl Aarch64X86_64Lowerer {
    /// Reserve the monitor in the frame.
    pub(super) fn reserve_monitor(&mut self) {
        self.monitor = Some(self.frame_slot(MONITOR_BYTES));
    }

    /// Compare the register `value` with the word of the frame at `slot`.
    pub(super) fn compare_with_frame(&mut self, value: PhysReg, slot: i32) {
        self.asm().emit_alu_mem_disp(
            0x38, // CMP
            value,
            PhysReg::Rbp,
            slot,
            DispSize::Auto,
            OpWidth::W64,
            crate::ir::ops::X86AluEncoding::RegRm,
        );
    }

    /// Write what an exclusive load has left in `ACC` and, for a pair of
    /// doublewords, in `HI` to its registers.
    fn write_exclusive(&mut self, value: ExclusiveValue) -> Result<(), LowerError> {
        let registers = match value {
            ExclusiveValue::Single(register) => return self.write_gpr(register, ACC),
            ExclusiveValue::Words(registers) => {
                let mut e = self.asm();
                e.emit_mov_rr(HI, ACC, OpWidth::W64);
                e.emit_shr_ri(HI, 32, OpWidth::W64);
                self.emit_normalize_gpr_width(ACC, OpWidth::W32)?;
                registers
            }
            ExclusiveValue::Doublewords(registers) => registers,
        };
        for (register, loaded) in registers.into_iter().zip([ACC, HI]) {
            if let Some(register) = register {
                self.write_gpr(register, loaded)?;
            }
        }
        Ok(())
    }

    /// The register with the up to 8 bytes that an exclusive access stores: the
    /// home of a guest register with undefined bits above them, or `RHS`. May
    /// change `HI`.
    pub(super) fn read_exclusive(&mut self, value: ExclusiveValue) -> Result<PhysReg, LowerError> {
        let registers = match value {
            ExclusiveValue::Single(register) => return self.read_gpr(register, RHS),
            ExclusiveValue::Words(registers) => registers.map(or_zero),
            ExclusiveValue::Doublewords(_) => {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64 pair of doublewords in one register".into(),
                });
            }
        };
        self.load_zero_extended(registers[0], RHS, OpWidth::W32)?;
        self.load_vreg_to(registers[1], HI, OpWidth::W64)?;
        let mut e = self.asm();
        e.emit_shl_ri(HI, 32, OpWidth::W64);
        e.emit_or_rr(RHS, HI, OpWidth::W64);
        Ok(RHS)
    }

    /// The load-exclusive or store-exclusive of a pair of registers.
    pub(super) fn lower_exclusive_pair(
        &mut self,
        guest_pc: u64,
        registers: [Option<VReg>; 2],
        status: Option<VReg>,
        addr: &Address,
        size: u8,
        store: bool,
    ) -> Result<(), LowerError> {
        let value = match size {
            4 => ExclusiveValue::Words(registers),
            _ => ExclusiveValue::Doublewords(registers),
        };
        let bytes = 2 * i64::from(size);
        if bytes == PAIR_SIZE && !self.atomic_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 LDXP and STXP require a helper for exclusive pairs".into(),
            });
        }
        if store {
            let order = MemoryOrder::SeqCst;
            self.lower_store_exclusive(guest_pc, status, value, addr, bytes, order)
        } else {
            self.lower_load_exclusive(guest_pc, value, addr, bytes)
        }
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

    /// Jump if the monitor in the frame is armed.
    pub(super) fn emit_test_monitor(&mut self) -> Option<usize> {
        let monitor = self.monitor?;
        self.compare_frame_word(monitor + SIZE, 0);
        Some(self.emit_jcc_placeholder(X86Cond::Ne))
    }

    /// Disarm the monitor in the frame. The runtime may have armed its own.
    pub(super) fn emit_reset_monitor(&mut self) {
        if let Some(monitor) = self.monitor {
            self.disarm_frame_monitor(monitor);
            self.set_frame_word(monitor + HOST, 0);
            self.set_frame_word(monitor + RUNTIME_CLEARED, 0);
        }
    }

    pub(super) fn disarm_frame_monitor(&mut self, monitor: i32) {
        self.set_frame_word(monitor + SIZE, 0);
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
            e.emit_lea(ADDR, PhysReg::Rbp, monitor);
            let callback = Aarch64GuestRegs::PASS_ON_MONITOR_FN_OFFSET;
            e.emit_mov_rm(ACC, STATE, callback, OpWidth::W64);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let missing = self.emit_jcc_placeholder(X86Cond::E);
        // pass_on_monitor_fn(ctx, monitor) -> armed. If it is not, no monitor may stay
        // armed.
        self.emit_ctx_helper_call(ACC, false);
        self.asm().emit_test_rr(ACC, ACC, OpWidth::W64);
        let armed = self.emit_jcc_placeholder(X86Cond::Ne);
        let refusal = self.code.position();
        self.emit_clear_runtime_monitor()?;
        self.asm().emit_alu_mi_disp(
            1, // OR
            STATE,
            Aarch64GuestRegs::EXIT_FLAGS_OFFSET,
            DispSize::Auto,
            Aarch64GuestRegs::EXIT_MONITOR_LOST as i64,
            OpWidth::W64,
        );
        let cleared = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(missing)?;
        self.emit_repeated_load(monitor, refusal)?;
        self.patch_all_to_current(&[armed, cleared])?;
        self.asm().emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
        self.patch_rel32_to_current(idle)?;
        self.emit_reset_monitor();
        self.asm().emit_ret();
        Ok(())
    }

    /// Arm the monitor of a runtime without `pass_on_monitor_fn` by another load, or
    /// go to `refusal` if that does not return the value in the frame.
    fn emit_repeated_load(&mut self, monitor: i32, refusal: usize) -> Result<(), LowerError> {
        // Such a runtime has no pairs of doublewords.
        self.compare_frame_word(monitor + SIZE, PAIR_SIZE);
        let pair = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = self.asm();
            e.emit_mov_rm(ADDR, PhysReg::Rbp, monitor + ADDRESS, OpWidth::W64);
            e.emit_mov_rm(HI, PhysReg::Rbp, monitor + SIZE, OpWidth::W64);
            let callback = Aarch64GuestRegs::LOAD_EXCL_FN_OFFSET;
            e.emit_mov_rm(ACC, STATE, callback, OpWidth::W64);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let present = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_arm_state_monitor(HI);
        let recorded = self.emit_jmp_placeholder();

        self.patch_rel32_to_current(present)?;
        self.emit_ctx_helper_call(ACC, true);
        self.asm().emit_test_rr(HI, HI, OpWidth::W64);
        let refused = self.emit_jcc_placeholder(X86Cond::E);
        self.compare_with_frame(ACC, monitor + VALUE);
        let changed = self.emit_jcc_placeholder(X86Cond::Ne);
        for jump in [pair, refused, changed] {
            self.patch_rel32(jump, refusal)?;
        }
        self.patch_rel32_to_current(recorded)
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

    /// The monitor in the frame, if accesses of `size` bytes can use it.
    fn frame_monitor(&self, size: i64) -> Option<i32> {
        self.monitor
            .filter(|_| size < PAIR_SIZE || self.host.cmpxchg16b)
    }

    pub(super) fn lower_load_exclusive(
        &mut self,
        guest_pc: u64,
        value: ExclusiveValue,
        addr: &Address,
        size: i64,
    ) -> Result<(), LowerError> {
        let address = self.guest_address(addr, guest_pc)?;
        let Some(monitor) = self.frame_monitor(size) else {
            return self.emit_runtime_load_exclusive(guest_pc, value, address, size);
        };
        let is_pair = size == PAIR_SIZE;
        let misses = if self.needs_open_granule((self.block, self.operation)) {
            self.emit_open_load(address, size, monitor)
        } else {
            if !self.open_loads.is_empty() {
                self.set_frame_word(monitor + HOST, 0);
            }
            self.emit_aligned_tlb_lookup(guest_pc, address, size, false, B0)?
        };
        // The store-exclusive compares both halves, so their loads need not be
        // atomic together.
        self.emit_host_load(ACC, Mem::at(B0, 0), size.min(8), false);
        if is_pair {
            self.emit_host_load(HI, Mem::at(B0, 8), 8, false);
        }
        {
            let mut e = self.asm();
            e.emit_mov_mr(PhysReg::Rbp, monitor + ADDRESS, address, OpWidth::W64);
            e.emit_mov_mr(PhysReg::Rbp, monitor + VALUE, ACC, OpWidth::W64);
            if is_pair {
                e.emit_mov_mr(PhysReg::Rbp, monitor + VALUE + 8, HI, OpWidth::W64);
            }
        }
        self.set_frame_word(monitor + SIZE, size);
        self.compare_frame_word(monitor + RUNTIME_CLEARED, 0);
        let first = self.emit_jcc_placeholder(X86Cond::E);
        self.write_exclusive(value)?;
        self.emit_cold_path(vec![first], move |s| {
            s.emit_spilled_clear()?;
            s.set_frame_word(monitor + RUNTIME_CLEARED, 1);
            s.emit_load_frame_pair(monitor + VALUE, is_pair);
            s.write_exclusive(value)
        });
        self.emit_cold_path(misses, move |s| {
            s.emit_runtime_load_exclusive(guest_pc, value, address, size)
        });
        Ok(())
    }

    /// Load `ACC` from the frame at `slot`, and `HI` from the word after it if
    /// `is_pair`.
    fn emit_load_frame_pair(&mut self, slot: i32, is_pair: bool) {
        let mut e = self.asm();
        e.emit_mov_rm(ACC, PhysReg::Rbp, slot, OpWidth::W64);
        if is_pair {
            e.emit_mov_rm(HI, PhysReg::Rbp, slot + 8, OpWidth::W64);
        }
    }

    /// `exclusive_pair_fn(ctx, address, &pair, store) -> { ACC: status, HI: ok }`
    /// with the pair in the frame at `block`.
    fn emit_exclusive_pair_call(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        block: i32,
        store: bool,
    ) -> Result<(), LowerError> {
        self.emit_copy(ADDR, address, OpWidth::W64);
        self.asm().emit_lea(HI, PhysReg::Rbp, block);
        self.emit_mov_imm(RHS, i64::from(store), OpWidth::W64);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::EXCLUSIVE_PAIR_FN_OFFSET,
            Receiver::Context,
            Outcome::Value,
            None,
        )
    }

    /// Arm the monitor of the runtime.
    fn emit_runtime_load_exclusive(
        &mut self,
        guest_pc: u64,
        value: ExclusiveValue,
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        self.emit_reset_monitor();
        if size == PAIR_SIZE {
            let block = self.call_block();
            self.emit_exclusive_pair_call(guest_pc, address, block, false)?;
            self.emit_load_frame_pair(block, true);
            return self.write_exclusive(value);
        }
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
            self.write_exclusive(value)?;
        }
        let without_callback = move |s: &mut Self| {
            let block = s.call_block();
            s.asm()
                .emit_mov_mr(PhysReg::Rbp, block, address, OpWidth::W64);
            s.emit_load_call(guest_pc, address, size, false)?;
            s.asm().emit_mov_rm(ADDR, PhysReg::Rbp, block, OpWidth::W64);
            s.emit_mov_imm(HI, size, OpWidth::W64);
            s.emit_arm_state_monitor(HI);
            s.write_exclusive(value)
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

    /// `status` is `None` for `XZR`.
    pub(super) fn lower_store_exclusive(
        &mut self,
        guest_pc: u64,
        status: Option<VReg>,
        value: ExclusiveValue,
        addr: &Address,
        size: i64,
        order: MemoryOrder,
    ) -> Result<(), LowerError> {
        let address = self.guest_address(addr, guest_pc)?;
        let store = ExclusiveStore {
            guest_pc,
            status,
            value,
            address,
            size,
            order,
        };
        let Some(monitor) = self.frame_monitor(size) else {
            // A load of another size may have armed the one in the frame.
            if let Some(monitor) = self.monitor {
                self.disarm_frame_monitor(monitor);
            }
            return self.emit_runtime_store_exclusive(store);
        };
        self.compare_frame_word(monitor + SIZE, size);
        let other_size = self.emit_jcc_placeholder(X86Cond::Ne);
        self.compare_with_frame(address, monitor + ADDRESS);
        let other_address = self.emit_jcc_placeholder(X86Cond::Ne);
        let mut has_version = Vec::new();
        if size != PAIR_SIZE && !self.open_loads.is_empty() {
            self.compare_frame_word(monitor + HOST, 0);
            has_version.push(self.emit_jcc_placeholder(X86Cond::Ne));
        }
        let misses = self.emit_aligned_tlb_lookup(guest_pc, address, size, true, ADDR)?;
        if let ExclusiveValue::Doublewords(registers) = value {
            self.emit_load_new_pair(registers.map(or_zero))?;
            self.emit_load_frame_pair(monitor + VALUE, true);
            self.emit_host_cas_pair();
        } else {
            let source = self.read_exclusive(value)?;
            let width = access_width(size);
            let mut e = self.asm();
            e.emit_mov_rm(ACC, PhysReg::Rbp, monitor + VALUE, OpWidth::W64);
            e.emit_lock_prefix();
            e.emit_cmpxchg_mr_disp(ADDR, 0, DispSize::Auto, source, width);
        }
        self.emit_exclusive_status(monitor, status)?;
        self.emit_cold_path(has_version, move |s| s.emit_open_store(store, monitor));

        // The monitor of the runtime may be armed instead. If neither matches, the
        // runtime still checks the access, because a fault has priority.
        self.emit_cold_path(vec![other_size, other_address], move |s| {
            s.disarm_frame_monitor(monitor);
            s.emit_runtime_store_exclusive(store)
        });
        self.emit_cold_path(misses, move |s| {
            if let ExclusiveValue::Doublewords(registers) = value {
                let recorded = [0, 8].map(|half| monitor + VALUE + half);
                let new = registers.map(or_zero);
                s.emit_cas_pair_of_frame(guest_pc, address, recorded, new, order)?;
            } else {
                let source = s.read_exclusive(value)?;
                s.emit_copy(RHS, source, OpWidth::W64);
                s.emit_normalize_gpr_width(RHS, access_width(size))?;
                s.asm()
                    .emit_mov_rm(HI, PhysReg::Rbp, monitor + VALUE, OpWidth::W64);
                s.emit_cas_call(guest_pc, address, size, order)?;
                s.compare_with_frame(ACC, monitor + VALUE);
            }
            s.emit_exclusive_status(monitor, status)
        });
        Ok(())
    }

    /// Disarm the monitor in the frame and publish 0 if ZF is set, otherwise 1.
    fn emit_exclusive_status(
        &mut self,
        monitor: i32,
        status: Option<VReg>,
    ) -> Result<(), LowerError> {
        {
            let mut e = self.asm();
            e.emit_setcc(X86Cond::Ne, ACC);
            e.emit_movzx(ACC, ACC, OpWidth::W8, OpWidth::W32);
        }
        self.disarm_frame_monitor(monitor);
        self.write_status(status)
    }

    pub(super) fn write_status(&mut self, status: Option<VReg>) -> Result<(), LowerError> {
        match status {
            Some(status) => self.store_reg_to(status, ACC, OpWidth::W32),
            None => Ok(()),
        }
    }

    /// Store if the monitor of the runtime permits it.
    pub(super) fn emit_runtime_store_exclusive(
        &mut self,
        store: ExclusiveStore,
    ) -> Result<(), LowerError> {
        let ExclusiveStore {
            guest_pc,
            status,
            value,
            address,
            size,
            order: _,
        } = store;
        if let ExclusiveValue::Doublewords(registers) = value {
            let block = self.call_block();
            for (register, slot) in registers.into_iter().zip([block, block + 8]) {
                let register = self.read_gpr(or_zero(register), ACC)?;
                self.asm()
                    .emit_mov_mr(PhysReg::Rbp, slot, register, OpWidth::W64);
            }
            self.emit_exclusive_pair_call(guest_pc, address, block, true)?;
            return self.write_status(status);
        }
        let without_callback =
            move |s: &mut Self| s.emit_state_monitor_store(guest_pc, status, value, address, size);
        if !self.atomic_helpers {
            return without_callback(self);
        }
        let absent = self.emit_test_callback(Aarch64GuestRegs::STORE_EXCL_FN_OFFSET);
        // store_excl_fn(ctx, address, value, size) -> { status, ok }
        let source = self.read_exclusive(value)?;
        self.emit_copy(HI, source, OpWidth::W64);
        self.emit_copy(ADDR, address, OpWidth::W64);
        let open_granule = if self.open_loads.is_empty() {
            0
        } else {
            A64FrameMonitor::OPEN_GRANULE as i64
        };
        self.emit_mov_imm(RHS, size | open_granule, OpWidth::W64);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::STORE_EXCL_FN_OFFSET,
            Receiver::Context,
            Outcome::Value,
            None,
        )?;
        self.write_status(status)?;
        self.emit_cold_path(vec![absent], without_callback);
        Ok(())
    }

    /// Store if the record in the guest state has this address and size.
    fn emit_state_monitor_store(
        &mut self,
        guest_pc: u64,
        status: Option<VReg>,
        value: ExclusiveValue,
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
        let source = self.read_exclusive(value)?;
        self.emit_copy(HI, source, OpWidth::W64);
        self.emit_store_call(guest_pc, address, size)?;
        self.disarm_state_monitor();
        self.emit_mov_imm(ACC, 0, OpWidth::W32);
        self.write_status(status)?;
        self.emit_cold_path(failures, move |s| {
            s.disarm_state_monitor();
            s.emit_mov_imm(ACC, 1, OpWidth::W32);
            s.write_status(status)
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
