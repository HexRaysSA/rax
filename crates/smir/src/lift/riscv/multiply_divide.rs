//! M extension products, quotients and remainders.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::lift::riscv::*;

use crate::lift::{ControlFlow, LiftContext, LiftError};

impl RiscVLifter {
    /// M extension multiply/divide operations
    pub(super) fn lift_op_m(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let rd = Self::rd(insn);
        let rs1_reg = Self::rs1(insn);
        let rs2_reg = Self::rs2(insn);
        let funct3 = Self::funct3(insn);

        let rs1 = self.get_x_reg(rs1_reg, ctx);
        let rs2 = self.get_x_reg(rs2_reg, ctx);
        let width = self.op_width();

        let mut ops = Vec::new();

        if let Some(dst) = self.def_x_reg(rd, ctx) {
            let kind = match funct3 {
                0b000 => OpKind::MulS {
                    // MUL (lower bits)
                    dst_lo: dst,
                    dst_hi: None,
                    src1: rs1,
                    src2: SrcOperand::Reg(rs2),
                    width,
                    flags: FlagUpdate::None,
                },
                0b001 => {
                    // MULH (upper bits, signed * signed)
                    let lo = ctx.alloc_vreg();
                    OpKind::MulS {
                        dst_lo: lo,
                        dst_hi: Some(dst),
                        src1: rs1,
                        src2: SrcOperand::Reg(rs2),
                        width,
                        flags: FlagUpdate::None,
                    }
                }
                0b010 => {
                    // MULHSU (signed * unsigned, high word). No direct SMIR op,
                    // but the identity mulhsu(a,b) = mulhu(a,b) - (a<0 ? b : 0)
                    // holds (s_a = u_a - 2^64*(a<0)).
                    let lo = ctx.alloc_vreg();
                    let hi = ctx.alloc_vreg();
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::MulU {
                            dst_lo: lo,
                            dst_hi: Some(hi),
                            src1: rs1,
                            src2: SrcOperand::Reg(rs2),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ));
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Cmp {
                            src1: rs1,
                            src2: SrcOperand::Imm(0),
                            width,
                        },
                    ));
                    let neg = ctx.alloc_vreg();
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::SetCC {
                            dst: neg,
                            cond: Condition::Slt,
                            width,
                        },
                    ));
                    let zero = ctx.alloc_vreg();
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Mov {
                            dst: zero,
                            src: SrcOperand::Imm(0),
                            width,
                        },
                    ));
                    let subv = ctx.alloc_vreg();
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Select {
                            dst: subv,
                            cond: neg,
                            src_true: rs2,
                            src_false: zero,
                            width,
                        },
                    ));
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Sub {
                            dst,
                            src1: hi,
                            src2: SrcOperand::Reg(subv),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ));
                    return Ok((ops, ControlFlow::NextInsn));
                }
                0b011 => {
                    // MULHU (upper bits, unsigned * unsigned)
                    let lo = ctx.alloc_vreg();
                    OpKind::MulU {
                        dst_lo: lo,
                        dst_hi: Some(dst),
                        src1: rs1,
                        src2: SrcOperand::Reg(rs2),
                        width,
                        flags: FlagUpdate::None,
                    }
                }
                _ => Self::division(funct3, dst, rs1, rs2, width, ctx),
            };

            ops.push(SmirOp::new(ctx.next_op_id(), addr, kind));
        }

        Ok((ops, ControlFlow::NextInsn))
    }

    /// DIV, DIVU, REM and REMU, which `funct3` 4 to 7 selects. For RISC-V
    /// registers `DivS` and `DivU` have the results that the ISA defines for a
    /// divisor of zero and for the quotient of the least number and -1.
    fn division(
        funct3: u8,
        dst: VReg,
        src1: VReg,
        divisor: VReg,
        width: OpWidth,
        ctx: &mut LiftContext,
    ) -> OpKind {
        let (quot, rem) = if funct3 & 0b010 != 0 {
            (ctx.alloc_vreg(), Some(dst))
        } else {
            (dst, None)
        };
        let src2 = SrcOperand::Reg(divisor);
        let flags = FlagUpdate::None;
        if funct3 & 0b001 == 0 {
            OpKind::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            }
        } else {
            OpKind::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            }
        }
    }

    /// M extension 32-bit multiply/divide operations
    pub(super) fn lift_op32_m(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let rd = Self::rd(insn);
        let rs1_reg = Self::rs1(insn);
        let rs2_reg = Self::rs2(insn);
        let funct3 = Self::funct3(insn);

        let rs1 = self.get_x_reg(rs1_reg, ctx);
        let rs2 = self.get_x_reg(rs2_reg, ctx);
        let width = OpWidth::W32;

        let mut ops = Vec::new();

        if let Some(dst) = self.def_x_reg(rd, ctx) {
            let tmp = ctx.alloc_vreg();

            let inner_kind = match funct3 {
                0b000 => OpKind::MulS {
                    // MULW
                    dst_lo: tmp,
                    dst_hi: None,
                    src1: rs1,
                    src2: SrcOperand::Reg(rs2),
                    width,
                    flags: FlagUpdate::None,
                },
                // DIVW, DIVUW, REMW and REMUW
                0b100..=0b111 => Self::division(funct3, tmp, rs1, rs2, width, ctx),
                _ => {
                    return Err(LiftError::Unsupported {
                        addr,
                        mnemonic: format!("OP-32-M funct3={funct3:#05b}"),
                    });
                }
            };

            ops.push(SmirOp::new(ctx.next_op_id(), addr, inner_kind));
            ops.push(SmirOp::new(
                ctx.next_op_id(),
                addr,
                OpKind::SignExtend {
                    dst,
                    src: tmp,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                },
            ));
        }

        Ok((ops, ControlFlow::NextInsn))
    }
}
