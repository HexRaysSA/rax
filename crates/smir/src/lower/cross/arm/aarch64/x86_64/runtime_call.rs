//! Instructions that the CPU behind the guest state executes in the middle of a
//! block, and accesses to fields of that CPU.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::level_tables::A64LevelTables;
use crate::abi::aarch64::pauth_results::A64PauthLookup;
use crate::ir::ops::{ArmCpuField, ArmRuntimeOp};
use crate::ir::types::{DispSize, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::{Mem, X0};
use super::{A64_CTX_OFFSET, A64_PC_OFFSET, ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS, STATE};

/// Where a guest instruction is.
#[derive(Clone, Copy, Debug)]
pub(super) struct Position {
    pub(super) guest_pc: u64,
    /// Instructions before this one that nothing has counted. The block counts
    /// them when it ends, so a callback that leaves has to.
    pub(super) completed: u64,
}

/// An access that the runtime completes.
#[derive(Clone, Copy, Debug)]
pub(super) struct CalloutAccess {
    pub(super) bytes: u32,
    /// `Aarch64GuestRegs::ACCESS_*` bits.
    pub(super) access: u64,
    /// Position of the inline code, if the runtime can ask for its repetition.
    start: Option<usize>,
}

impl CalloutAccess {
    /// An access of `bytes` bytes. `access` has the `Aarch64GuestRegs::ACCESS_*` bits.
    pub(super) fn new(bytes: u32, access: u64) -> Self {
        Self {
            bytes,
            access,
            start: None,
        }
    }

    /// Permit the repetition of the inline code at `start` once the TLB has the page.
    pub(super) fn retried_at(self, start: usize) -> Self {
        Self {
            access: self.access | Aarch64GuestRegs::ACCESS_RETRIES,
            start: Some(start),
            ..self
        }
    }
}

impl Aarch64X86_64Lowerer {
    pub(super) fn position(&self, guest_pc: u64) -> Position {
        let before = guest_pc.wrapping_sub(self.block_pc) / 4;
        Position {
            guest_pc,
            completed: self.carried_count(self.block).wrapping_add(before),
        }
    }

    /// Call the callback in the guest state at `callback` as
    /// `callback(STATE, guest_pc, completed, HI, B0, sixth) -> continue`. It may
    /// read and change all of the guest state. `arguments` loads `RHS` and `B0`
    /// while every other register may already have been stored and destroyed.
    ///
    /// If the callback returns 0, the function leaves at the PC in the guest
    /// state. If it is missing, the function leaves at the instruction. With `start`,
    /// the position of the code for the instruction, the callback can also ask for its
    /// repetition with [`Aarch64GuestRegs::ACCESS_REPEATS`].
    fn emit_instruction_call(
        &mut self,
        position: Position,
        callback: i32,
        sixth: Option<i64>,
        start: Option<usize>,
        arguments: impl FnOnce(&mut Self),
    ) -> Result<(), LowerError> {
        {
            let mut e = self.asm();
            e.emit_mov_rm(ACC, STATE, callback, OpWidth::W64);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let missing = self.emit_jcc_placeholder(X86Cond::E);
        let live = self.homes.live_temporaries(self.operation);
        self.publish_nzcv_before_exit()?;
        self.emit_spill_temporaries(&live)?;
        self.emit_publish_guest_state();
        arguments(self);
        self.emit_mov_imm(ADDR, position.guest_pc as i64, OpWidth::W64);
        self.emit_mov_imm(HI, position.completed as i64, OpWidth::W64);
        if let Some(value) = sixth {
            self.emit_mov_imm(PhysReg::R9, value, OpWidth::W64);
        }
        self.asm().emit_mov_rm(ACC, STATE, callback, OpWidth::W64);
        self.emit_state_helper_call(ACC, false);
        self.emit_reload_guest_state();
        self.emit_reload_temporaries(&live)?;
        self.asm().emit_test_rr(ACC, ACC, OpWidth::W64);
        let leaves = self.emit_jcc_placeholder(X86Cond::E);
        if let Some(start) = start {
            let repeats = Aarch64GuestRegs::ACCESS_REPEATS as i64;
            self.asm().emit_test_ri(ACC, repeats, OpWidth::W32);
            let again = self.emit_jcc_placeholder(X86Cond::Ne);
            self.patch_rel32(again, start)?;
        }
        self.emit_cold_path(vec![leaves], |s| {
            s.asm().emit_mov_rm(ACC, STATE, A64_PC_OFFSET, OpWidth::W64);
            s.emit_exit_to_acc_with_reason(Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL, 0);
            Ok(())
        });
        self.emit_cold_path(vec![missing], move |s| s.emit_fault_bail(position.guest_pc));
        Ok(())
    }

    /// Let the CPU execute the instruction `raw`. RFLAGS does not hold NZCV, and
    /// no guest register has changed since the instruction began.
    pub(super) fn emit_instruction_helper(
        &mut self,
        position: Position,
        raw: u32,
    ) -> Result<(), LowerError> {
        let callback = Aarch64GuestRegs::INSTRUCTION_HELPER_FN_OFFSET;
        self.emit_instruction_call(position, callback, None, None, |s| {
            s.emit_mov_imm(RHS, i64::from(raw), OpWidth::W64);
        })
    }

    /// Let the runtime complete the load or store at `position`, whose address is in
    /// `address`, and use the inline TLB for its pages from then on. The runtime
    /// interprets the instruction, or repeats the inline code if `callout` permits it.
    pub(super) fn emit_access_callout(
        &mut self,
        position: Position,
        address: PhysReg,
        callout: CalloutAccess,
    ) -> Result<(), LowerError> {
        let callback = Aarch64GuestRegs::ACCESS_CALLOUT_FN_OFFSET;
        let slot = self.call_block();
        self.asm()
            .emit_mov_mr(PhysReg::Rbp, slot, address, OpWidth::W64);
        let access = Some(callout.access as i64);
        self.emit_instruction_call(position, callback, access, callout.start, move |s| {
            s.asm().emit_mov_rm(RHS, PhysReg::Rbp, slot, OpWidth::W64);
            s.emit_mov_imm(B0, i64::from(callout.bytes), OpWidth::W64);
        })
    }

    pub(super) fn lower_runtime(
        &mut self,
        guest_pc: u64,
        operation: &ArmRuntimeOp,
    ) -> Result<(), LowerError> {
        if !operation.valid() {
            return Err(LowerError::UnsupportedOp {
                op: format!("invalid AArch64 {operation:?}"),
            });
        }
        match *operation {
            ArmRuntimeOp::Execute { raw, target } => {
                let position = self.position(guest_pc);
                if let Some(lookup) = A64PauthLookup::of(raw) {
                    return self.lower_recorded_pauth(position, raw, lookup, target);
                }
                self.emit_instruction_helper(position, raw)?;
                self.emit_branch_target(target)
            }
            ArmRuntimeOp::Load { dst, field } => self.lower_load_field(dst, field),
            ArmRuntimeOp::Store { src, field } => self.lower_store_field(src, field),
            ArmRuntimeOp::Sequence(ref sequence) => self.lower_sequence(guest_pc, sequence),
            ArmRuntimeOp::SelectLevel { offset, sets_event } => {
                self.lower_level_selection(offset, sets_event)
            }
            ArmRuntimeOp::SelectRegions { offset } => {
                let mem = self.field_mem(ArmCpuField { offset, bytes: 8 })?;
                let mut e = self.asm();
                e.emit_mov_rm(ACC, mem.base, mem.disp, OpWidth::W64);
                let slot = Aarch64GuestRegs::JUMP_TABLE_PTR_OFFSET;
                e.emit_mov_mr(STATE, slot, ACC, OpWidth::W64);
                Ok(())
            }
        }
    }

    /// Copy the [`A64LevelTables`] at `offset` in the CPU to the guest state, and set
    /// the event register if `sets_event`.
    fn lower_level_selection(&mut self, offset: u32, sets_event: bool) -> Result<(), LowerError> {
        let tables = i32::try_from(offset)
            .ok()
            .filter(|offset| offset.checked_add(A64LevelTables::BYTES as i32).is_some())
            .ok_or_else(|| LowerError::UnsupportedOp {
                op: format!("AArch64 tables of an exception level at {offset:#x}"),
            })?;
        let mut e = self.asm();
        e.emit_mov_rm(HI, STATE, A64_CTX_OFFSET, OpWidth::W64);
        for (field, slot) in A64LevelTables::COPIES {
            e.emit_mov_rm(ACC, HI, tables + field, OpWidth::W64);
            e.emit_mov_mr(STATE, slot, ACC, OpWidth::W64);
        }
        if sets_event {
            let register = tables + A64LevelTables::EVENT_REGISTER_OFFSET;
            e.emit_mov_rm(ACC, HI, register, OpWidth::W64);
            e.emit_mov_mi_disp(ACC, 0, DispSize::Auto, 1, OpWidth::W8);
        }
        Ok(())
    }

    fn field_mem(&mut self, field: ArmCpuField) -> Result<Mem, LowerError> {
        let offset = i32::try_from(field.offset).map_err(|_| LowerError::UnsupportedOp {
            op: format!("AArch64 CPU field at {:#x}", field.offset),
        })?;
        self.asm()
            .emit_mov_rm(HI, STATE, A64_CTX_OFFSET, OpWidth::W64);
        Ok(Mem::at(HI, offset))
    }

    pub(super) fn lower_load_field(
        &mut self,
        dst: VReg,
        field: ArmCpuField,
    ) -> Result<(), LowerError> {
        let mem = self.field_mem(field)?;
        let work = self.dst_gpr(dst, ACC);
        self.emit_host_load(work, mem, i64::from(field.bytes), false);
        self.write_gpr(dst, work)
    }

    pub(super) fn lower_store_field(
        &mut self,
        src: VReg,
        field: ArmCpuField,
    ) -> Result<(), LowerError> {
        let mem = self.field_mem(field)?;
        let value = self.read_gpr(src, ACC)?;
        let width = match field.bytes {
            1 => OpWidth::W8,
            4 => OpWidth::W32,
            _ => OpWidth::W64,
        };
        self.asm().emit_mov_mr(mem.base, mem.disp, value, width);
        Ok(())
    }

    /// Load a field of 16 bytes to the vector register `dst`.
    pub(super) fn lower_load_vector_field(
        &mut self,
        dst: VReg,
        field: ArmCpuField,
    ) -> Result<(), LowerError> {
        let mem = self.field_mem(field)?;
        let work = self.dst_vector(dst, X0);
        self.load_vector128(work, mem);
        self.write_vector(dst, work)
    }

    pub(super) fn lower_store_vector_field(
        &mut self,
        src: VReg,
        field: ArmCpuField,
    ) -> Result<(), LowerError> {
        let mem = self.field_mem(field)?;
        let value = self.read_vector(src, X0)?;
        self.store_vector128(mem, value);
        Ok(())
    }
}
