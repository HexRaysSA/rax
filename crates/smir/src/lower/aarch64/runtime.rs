//! Operations on the CPU that entered native code, and the transfer of the
//! complete guest state that its callbacks need.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::ops::{ArmCpuField, ArmRuntimeOp};
use crate::ir::types::{OpWidth, VReg};
use crate::lower::LowerError;

use super::pauth::RecordedPauth;
use super::{A64_GUEST_CTX_OFFSET, A64_STATE_REG, Aarch64Lowerer};

/// Where an instruction is that a callback executes.
#[derive(Clone, Copy, Debug)]
pub(super) struct InstructionPosition {
    pub(super) guest_pc: u64,
    /// Instructions of the block before this one.
    pub(super) completed: u64,
}

/// Calls of the routines that spill and reload the guest state, which follow
/// the slow paths of the function.
#[derive(Default)]
pub(super) struct StateTransferCalls {
    spills: Vec<usize>,
    reloads: Vec<usize>,
}

impl Aarch64Lowerer {
    /// Emit the transfer of the guest state to and from the state struct once
    /// per function, and call it. Without this, every callback has its own copy
    /// of more than a hundred instructions.
    pub fn set_shared_state_transfer(&mut self, enable: bool) {
        self.state_transfer = enable.then(StateTransferCalls::default);
    }

    /// Call the shared spill routine, if there is one.
    pub(super) fn try_call_state_spill(&mut self) -> bool {
        self.try_call_state_transfer(|calls| &mut calls.spills)
    }

    /// Call the shared reload routine, if there is one.
    pub(super) fn try_call_state_reload(&mut self) -> bool {
        self.try_call_state_transfer(|calls| &mut calls.reloads)
    }

    fn try_call_state_transfer(
        &mut self,
        list: impl FnOnce(&mut StateTransferCalls) -> &mut Vec<usize>,
    ) -> bool {
        if self.state_transfer.is_none() {
            return false;
        }
        // X30 is the return address to the trampoline, which a linked region
        // has on its stack.
        let saves_link = self.linked.is_none();
        if saves_link {
            self.emit_push_scratch(30);
        }
        let call = self.code.position();
        self.emit(0x9400_0000); // bl <routine>
        if saves_link {
            self.emit_pop_scratch(30);
        }
        if let Some(calls) = &mut self.state_transfer {
            list(calls).push(call);
        }
        true
    }

    /// Emit the routines that the function calls.
    pub(super) fn emit_state_transfer_routines(&mut self) -> Result<(), LowerError> {
        let Some(calls) = self.state_transfer.take() else {
            return Ok(());
        };
        if !calls.spills.is_empty() {
            self.patch_state_transfer_calls(&calls.spills)?;
            self.emit_state_spill()?;
            self.emit(0xd65f_03c0); // ret
        }
        if !calls.reloads.is_empty() {
            self.patch_state_transfer_calls(&calls.reloads)?;
            self.emit_state_reload()?;
            self.emit(0xd65f_03c0); // ret
        }
        self.state_transfer = Some(StateTransferCalls::default());
        Ok(())
    }

    fn patch_state_transfer_calls(&mut self, calls: &[usize]) -> Result<(), LowerError> {
        let routine = self.code.position();
        for &call in calls {
            let imm26 = Self::branch_scaled_imm(call, routine, 26)?;
            self.code.patch_i32(call, (0x9400_0000 | imm26) as i32);
        }
        Ok(())
    }

    pub(super) fn lower_runtime_operation(
        &mut self,
        guest_pc: u64,
        operation: &ArmRuntimeOp,
    ) -> Result<(), LowerError> {
        if !operation.valid() {
            return Err(LowerError::InvalidOperand {
                op: "ArmRuntime".into(),
                operand: format!("{operation:x?}"),
            });
        }
        match *operation {
            ArmRuntimeOp::Execute { raw, target } => match RecordedPauth::of(raw, target) {
                Some(recorded) => self.lower_recorded_pauth(guest_pc, recorded),
                None => self.emit_instruction_helper(guest_pc, raw, target),
            },
            ArmRuntimeOp::Load { dst, field } => {
                let dst = Self::dst_gpr_arm_or_x86(dst)?;
                self.emit_ldst_unsigned(dst, A64_STATE_REG, 3, 0b01, A64_GUEST_CTX_OFFSET / 8);
                self.emit_cpu_field_access(dst, dst, field, true)
            }
            ArmRuntimeOp::Store { src, field } => {
                let source = match src {
                    VReg::Imm(_) => None,
                    register => Some(Self::gpr_arm_or_x86(register)?),
                };
                let avoid: Vec<u8> = source.into_iter().collect();
                let scratches = self.take_scratches(&avoid, 2, true)?;
                let [cpu, value] = [scratches.registers[0], scratches.registers[1]];
                self.emit_ldst_unsigned(cpu, A64_STATE_REG, 3, 0b01, A64_GUEST_CTX_OFFSET / 8);
                if let VReg::Imm(immediate) = src {
                    self.emit_mov_imm(value, immediate, OpWidth::W64)?;
                }
                self.emit_cpu_field_access(source.unwrap_or(value), cpu, field, false)?;
                self.release_scratches(&scratches);
                Ok(())
            }
            ArmRuntimeOp::Sequence(ref sequence) => self.lower_sequence(guest_pc, sequence),
        }
    }

    /// Load or store `register` at `field` of the CPU at the address in `cpu`,
    /// which may change.
    pub(super) fn emit_cpu_field_access(
        &mut self,
        register: u8,
        cpu: u8,
        field: ArmCpuField,
        is_load: bool,
    ) -> Result<(), LowerError> {
        const REACH: u32 = 1 << 12;
        let size = u32::from(field.bytes).trailing_zeros();
        let mut offset = field.offset;
        if offset >> size >= REACH {
            let pages = offset / REACH;
            if pages >= REACH {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 CPU field at {:#x}", field.offset),
                });
            }
            // add cpu, cpu, #pages, lsl #12
            self.emit(0x9140_0000 | pages << 10 | u32::from(cpu) << 5 | u32::from(cpu));
            offset %= REACH;
        }
        self.emit_ldst_unsigned(register, cpu, size, u32::from(is_load), offset >> size);
        Ok(())
    }

    /// Call `instruction_helper_fn(state, guest_pc, completed, raw)`.
    pub(super) fn emit_instruction_helper(
        &mut self,
        guest_pc: u64,
        raw: u32,
        target: Option<VReg>,
    ) -> Result<(), LowerError> {
        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30);
        self.emit_mov_imm(3, i64::from(raw), OpWidth::W64)?;
        let position = self.instruction_position(guest_pc);
        let callback = Aarch64GuestRegs::INSTRUCTION_HELPER_FN_OFFSET;
        self.emit_instruction_callback(position, callback, target, None)
    }

    /// The position of an instruction of the current block.
    pub(super) fn instruction_position(&self, guest_pc: u64) -> InstructionPosition {
        InstructionPosition {
            guest_pc,
            completed: guest_pc.wrapping_sub(self.block_pc) / 4,
        }
    }

    /// Finish the call of a callback that executes the instruction at
    /// `position`, after the spill, the save of X30 and the arguments from the
    /// fourth on. The first ones are the state and the position.
    ///
    /// The callback returns 0 if native code has to leave, and has then stored
    /// the PC and the number of instructions. Without a callback, native code
    /// leaves before the instruction. Otherwise it continues with the reloaded
    /// state, and with the PC that the callback stored in `target`. With `start`,
    /// the offset of the code for the instruction, the callback can also ask for
    /// its repetition with [`Aarch64GuestRegs::ACCESS_REPEATS`].
    pub(super) fn emit_instruction_callback(
        &mut self,
        position: InstructionPosition,
        callback: i32,
        target: Option<VReg>,
        start: Option<usize>,
    ) -> Result<(), LowerError> {
        self.emit_mov_reg(0, A64_STATE_REG, OpWidth::W64)?;
        self.emit_mov_imm(1, position.guest_pc as i64, OpWidth::W64)?;
        self.emit_mov_imm(2, position.completed as i64, OpWidth::W64)?;
        self.emit_ldst_unsigned(9, A64_STATE_REG, 3, 0b01, callback as u32 / 8);
        let null_callback = self.code.position();
        self.emit(0xb400_0000 | 9); // cbz x9, <null_callback>
        self.emit_blr_reg(9); // -> x0 = whether native code continues
        self.emit_pop_scratch(30);
        let leaves = self.code.position();
        self.emit(0xb400_0000); // cbz x0, <leaves>
        if let Some(start) = start {
            const { assert!(Aarch64GuestRegs::ACCESS_REPEATS == 1 << 1) };
            let completed = self.code.position();
            self.emit(0x3608_0000); // tbz x0, #1, <completed>
            self.emit_mem_helper_reload()?;
            self.emit_branch_to_offset(start)?;
            let imm14 = Self::branch_scaled_imm(completed, self.code.position(), 14)?;
            self.code
                .patch_i32(completed, (0x3608_0000 | imm14 << 5) as i32);
        }
        if let Some(target) = target {
            let pc = Aarch64GuestRegs::PC_OFFSET as u32 / 8;
            self.emit_ldst_unsigned(9, A64_STATE_REG, 3, 0b01, pc);
            self.emit_store_spilled_mem_dst(9, target, 0)?;
        }
        self.emit_mem_helper_reload()?;
        let done = self.code.position();
        self.emit(0x1400_0000); // b <done>

        self.patch_compare_branch_to_current(null_callback, 9, false)?;
        self.emit_pop_scratch(30);
        self.emit_mem_helper_reload()?;
        self.emit_mem_fault_exit(position.guest_pc)?;

        self.patch_compare_branch_to_current(leaves, 0, false)?;
        self.emit_mem_helper_reload()?;
        self.emit_leave_after_callback()?;
        self.patch_branch_to_current(done)
    }
}
