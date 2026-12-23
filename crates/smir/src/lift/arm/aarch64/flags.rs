//! Architectural flag conversion.

use crate::lift::arm::aarch64::*;

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::*;
use crate::lift::LiftContext;

impl Aarch64Lifter {
    pub(super) fn lift_axflag(&self, pc: u64, ops: &mut Vec<SmirOp>, ctx: &mut LiftContext) {
        let nzcv = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));

        let v_to_z = ctx.alloc_vreg();
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::Shl {
                dst: v_to_z,
                src: nzcv,
                amount: SrcOperand::Imm(2),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );

        let z_or_v = ctx.alloc_vreg();
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::Or {
                dst: z_or_v,
                src1: nzcv,
                src2: SrcOperand::Reg(v_to_z),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );

        let z_bit = ctx.alloc_vreg();
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::And {
                dst: z_bit,
                src1: z_or_v,
                src2: SrcOperand::Imm(NZCV_Z),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );

        let v_to_c = ctx.alloc_vreg();
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::Shl {
                dst: v_to_c,
                src: nzcv,
                amount: SrcOperand::Imm(1),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );

        let c_raw = ctx.alloc_vreg();
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::And {
                dst: c_raw,
                src1: nzcv,
                src2: SrcOperand::Imm(NZCV_C),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );

        let c_bit = ctx.alloc_vreg();
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::AndNot {
                dst: c_bit,
                src1: c_raw,
                src2: SrcOperand::Reg(v_to_c),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );

        let result = ctx.alloc_vreg();
        Self::push_lifted_op(
            ops,
            pc,
            OpKind::Or {
                dst: result,
                src1: z_bit,
                src2: SrcOperand::Reg(c_bit),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );

        Self::push_lifted_op(
            ops,
            pc,
            OpKind::Mov {
                dst: nzcv,
                src: SrcOperand::Reg(result),
                width: OpWidth::W32,
            },
        );
    }
}
