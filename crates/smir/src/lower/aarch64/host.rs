//! A64 instructions emitted in their original encoding.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{ArmHostAccess, ArmHostOp, GeneralUse, OpKind, SmirOp};
use crate::ir::types::{Address, ArchReg, ArmReg, OpId, OpWidth, VReg};
use crate::lower::LowerError;

use super::Aarch64Lowerer;
use super::fast_tlb::{FastTlbAccess, FastTlbProbe};
use super::runtime::InstructionPosition;
use super::state_regs::A64OperandBacking;

/// One guest load or store that the runtime interprets if the host cannot
/// access its memory directly.
#[derive(Clone, Copy, Debug)]
pub(super) struct InterpretedAccess {
    position: InstructionPosition,
    bytes: u32,
    /// `Aarch64GuestRegs::ACCESS_*`
    access: u64,
    /// Offset of the inline access, if the runtime can ask for its repetition.
    start: Option<usize>,
}

impl InterpretedAccess {
    /// Permit the repetition of the inline access at the code offset `start`.
    pub(super) fn repeatable_at(self, start: usize) -> Self {
        Self {
            access: self.access | Aarch64GuestRegs::ACCESS_REPEATABLE,
            start: Some(start),
            ..self
        }
    }
}

impl Aarch64Lowerer {
    /// Emit the instruction of `operation`, whose general-purpose register is a
    /// host register here. The other operands are guest registers that live in
    /// the host registers of the same name.
    pub(super) fn lower_host_instruction(
        &mut self,
        operation: ArmHostOp,
    ) -> Result<(), LowerError> {
        let word = match operation.general {
            _ if !operation.valid() => None,
            None => Some(operation.raw),
            Some(register) => operation.with_general(Self::gpr_arm_or_x86(register)?),
        };
        let Some(word) = word else {
            return Err(LowerError::InvalidOperand {
                op: "ArmHost".into(),
                operand: format!("{operation:x?}"),
            });
        };
        self.emit(word);
        Ok(())
    }

    /// Offset of the pointer to the TLB that serves `access`.
    pub(super) fn host_access_table(access: &ArmHostAccess) -> i32 {
        match (access.unprivileged, access.stores()) {
            (false, false) => Aarch64GuestRegs::READ_TLB_PTR_OFFSET,
            (false, true) => Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET,
            (true, false) => Aarch64GuestRegs::USER_READ_TLB_PTR_OFFSET,
            (true, true) => Aarch64GuestRegs::USER_WRITE_TLB_PTR_OFFSET,
        }
    }

    /// The access of the instruction at `guest_pc`, for the runtime.
    pub(super) fn interpreted_access(
        &self,
        guest_pc: u64,
        bytes: u32,
        stores: bool,
        unprivileged: bool,
    ) -> InterpretedAccess {
        let mut access = 0;
        if stores {
            access |= Aarch64GuestRegs::ACCESS_WRITES;
        }
        if unprivileged {
            access |= Aarch64GuestRegs::ACCESS_UNPRIVILEGED;
        }
        InterpretedAccess {
            position: self.instruction_position(guest_pc),
            bytes,
            access,
            start: None,
        }
    }

    /// Emit the transfer of `access` at the host address of an inline TLB hit,
    /// then its writeback. A miss interprets the whole instruction.
    pub(super) fn lower_host_access(
        &mut self,
        guest_pc: u64,
        access: &ArmHostAccess,
    ) -> Result<(), LowerError> {
        let bytes = access.bytes().filter(|_| self.mem_helpers);
        let Some(bytes) = bytes else {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 host access {access:x?}"),
            });
        };
        // The host zeroes the block that contains the address, so only the page
        // of the address matters.
        let bytes = if access.clears_block() { 1 } else { bytes };
        let interpreted =
            self.interpreted_access(guest_pc, bytes, access.stores(), access.unprivileged);
        if !self.wide_fast_tlb_supported(&access.address) {
            return self.emit_access_callout(interpreted, &access.address);
        }
        if access.is_exclusive() {
            return self.lower_exclusive_access(guest_pc, access, bytes, interpreted);
        }

        let table_offset = Self::host_access_table(access);
        let operands: Vec<VReg> = access
            .general_fields()
            .flat_map(|field| field.registers(access.host))
            .collect();
        let probe = self.emit_fast_tlb_probe_in(
            table_offset,
            &access.address,
            &operands,
            bytes,
            access.needs_alignment(),
        )?;
        self.emit_host_transfer(access, &probe)?;
        self.finish_fast_tlb_access(
            guest_pc,
            &access.address,
            probe,
            FastTlbAccess::Host(interpreted),
        );
        if let Some(writeback) = &access.writeback {
            let update = OpKind::Add {
                dst: writeback.register,
                src1: writeback.register,
                src2: writeback.amount.clone(),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            };
            self.lower_op(&SmirOp::new(OpId(0), guest_pc, update))?;
            self.resume_slow_path_here();
        }
        Ok(())
    }

    /// Emit the transfer of `access` at the host address of `probe`. A guest
    /// register that is in no host register passes through a free one.
    fn emit_host_transfer(
        &mut self,
        access: &ArmHostAccess,
        probe: &FastTlbProbe,
    ) -> Result<(), LowerError> {
        let mut word = access.with_base(probe.host_addr());
        let mut results = Vec::new();
        for (field, scratch) in access.general_fields().zip(probe.free()) {
            let renamed = field.registers(access.host).find_map(|register| {
                let backing = self.resolve_hybrid_backing(register);
                match (backing, register) {
                    (
                        Some(A64OperandBacking::Phys(host)),
                        VReg::Arch(ArchReg::Arm(ArmReg::X(number))),
                    ) if host == number => None,
                    (backing, register) => Some((backing, register)),
                }
            });
            let Some((backing, register)) = renamed else {
                continue;
            };
            if field.pair {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 host access to a pair with {register:?}"),
                });
            }
            let host = match backing {
                Some(A64OperandBacking::Phys(host)) => host,
                _ => scratch,
            };
            word = word & !(31 << field.shift) | u32::from(host) << field.shift;
            if host != scratch {
                continue;
            }
            if field.usage != GeneralUse::Write {
                self.emit_fetch_stored(scratch, register, probe.stack_bytes())?;
            }
            if field.usage != GeneralUse::Read {
                results.push((scratch, register));
            }
        }
        self.emit(word);
        for (scratch, register) in results {
            self.emit_deliver_loaded(scratch, register, probe.stack_bytes())?;
        }
        Ok(())
    }

    /// Call `access_callout_fn(state, guest_pc, completed, addr, bytes, access)`.
    ///
    /// The callback executes the instruction on the state, so its writeback and
    /// its vector registers arrive with the reload.
    pub(super) fn emit_access_callout(
        &mut self,
        access: InterpretedAccess,
        addr: &Address,
    ) -> Result<(), LowerError> {
        self.emit_mem_helper_spill()?;
        self.emit_push_scratch(30);
        self.emit_mem_helper_addr(addr)?; // x1 = addr
        self.emit_mov_reg(3, 1, OpWidth::W64)?;
        self.emit_mov_imm(4, i64::from(access.bytes), OpWidth::W64)?;
        self.emit_mov_imm(5, access.access as i64, OpWidth::W64)?;
        let callback = Aarch64GuestRegs::ACCESS_CALLOUT_FN_OFFSET;
        self.emit_instruction_callback(access.position, callback, None, access.start)
    }
}
