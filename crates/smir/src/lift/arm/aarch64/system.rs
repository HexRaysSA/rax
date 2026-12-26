//! system.rs

use crate::lift::arm::aarch64::*;

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::*;
use crate::lift::{LiftContext, LiftError};
use rax_model_arm::decoder::{DecodedInsn, Operand};

impl Aarch64Lifter {
    pub(super) fn supported_sysreg(sysreg: u16) -> Option<SysRegAccess> {
        match sysreg {
            SYSREG_NZCV => Some(SysRegAccess {
                reg: ArmReg::Nzcv,
                mask: NZCV_MASK,
                read_width: OpWidth::W32,
                write_width: OpWidth::W32,
            }),
            SYSREG_FPCR => Some(SysRegAccess {
                reg: ArmReg::Fpcr,
                mask: FPCR_SYSREG_MASK,
                read_width: OpWidth::W64,
                write_width: OpWidth::W64,
            }),
            SYSREG_FPSR => Some(SysRegAccess {
                reg: ArmReg::Fpsr,
                mask: FPSR_SYSREG_MASK,
                read_width: OpWidth::W64,
                write_width: OpWidth::W64,
            }),
            _ => None,
        }
    }

    pub(crate) fn lift_mrs(
        &self,
        insn: &DecodedInsn,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (rd, sysreg) = match (insn.operands.get(0), insn.operands.get(1)) {
            (Some(Operand::Reg(rd)), Some(Operand::SysReg(sysreg))) => (rd, sysreg),
            _ => return Err(LiftError::Internal("invalid MRS operands".to_string())),
        };
        let Some(access) = Self::supported_sysreg(*sysreg) else {
            return Err(LiftError::Unsupported {
                addr: pc,
                mnemonic: format!("MRS sysreg {sysreg:#06x}"),
            });
        };

        let masked = ctx.alloc_vreg();
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::And {
                dst: masked,
                src1: VReg::Arch(ArchReg::Arm(access.reg)),
                src2: SrcOperand::Imm(access.mask),
                width: access.read_width,
                flags: FlagUpdate::None,
            },
        );
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::Mov {
                dst: self.dst_reg(rd, ctx),
                src: SrcOperand::Reg(masked),
                width: OpWidth::W64,
            },
        );
        Ok(())
    }

    pub(crate) fn lift_msr(
        &self,
        insn: &DecodedInsn,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (sysreg, rt) = match (insn.operands.get(0), insn.operands.get(1)) {
            (Some(Operand::SysReg(sysreg)), Some(Operand::Reg(rt))) => (sysreg, rt),
            _ => return Err(LiftError::Internal("invalid MSR operands".to_string())),
        };
        let Some(access) = Self::supported_sysreg(*sysreg) else {
            return Err(LiftError::Unsupported {
                addr: pc,
                mnemonic: format!("MSR sysreg {sysreg:#06x}"),
            });
        };

        let writable = if access.reg == ArmReg::Fpcr && !self.alternate_fp {
            access.mask & !FPCR_ALTERNATE
        } else {
            access.mask
        };

        let masked = ctx.alloc_vreg();
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::And {
                dst: masked,
                src1: self.arm_reg(rt),
                src2: SrcOperand::Imm(writable),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::Mov {
                dst: VReg::Arch(ArchReg::Arm(access.reg)),
                src: SrcOperand::Reg(masked),
                width: access.write_width,
            },
        );
        Ok(())
    }
}
