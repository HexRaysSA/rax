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
                // DIV/DIVU/REM/REMU: SMIR's DivS/DivU trap (x86 #DE) on a zero
                // divisor and don't implement RISC-V's div-by-zero/overflow
                // results; lifted via a non-trapping sequence below instead.
                0b100 | 0b101 | 0b110 | 0b111 => {
                    let ovf_min = match width {
                        OpWidth::W32 => i32::MIN as i64,
                        _ => i64::MIN,
                    };
                    return self.lift_div_rem(insn, addr, dst, rs1, rs2, width, ovf_min, ctx);
                }
                _ => unreachable!(),
            };

            ops.push(SmirOp::new(ctx.next_op_id(), addr, kind));
        }

        Ok((ops, ControlFlow::NextInsn))
    }

    /// Lift DIV/DIVU/REM/REMU via a non-trapping sequence implementing RISC-V's
    /// divide-by-zero and signed MIN/-1 overflow results (SMIR's DivS/DivU trap
    /// like x86 #DE, so the divisor is first sanitized and the special results
    /// are selected afterward). `width` is the operation width.
    pub(super) fn lift_div_rem(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        dst: VReg,
        rs1: VReg,
        rs2: VReg,
        width: OpWidth,
        ovf_min: i64,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let funct3 = Self::funct3(insn);
        let signed = matches!(funct3, 0b100 | 0b110); // DIV, REM
        let is_rem = matches!(funct3, 0b110 | 0b111);
        let mut ops = Vec::new();
        let mk = |ctx: &mut LiftContext, k: OpKind| SmirOp::new(ctx.next_op_id(), addr, k);
        let mov = |ctx: &mut LiftContext, ops: &mut Vec<SmirOp>, v: i64| -> VReg {
            let t = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                ctx.next_op_id(),
                addr,
                OpKind::Mov {
                    dst: t,
                    src: SrcOperand::Imm(v),
                    width,
                },
            ));
            t
        };
        let setcc = |ctx: &mut LiftContext,
                     ops: &mut Vec<SmirOp>,
                     a: VReg,
                     b: i64,
                     cond: Condition|
         -> VReg {
            ops.push(SmirOp::new(
                ctx.next_op_id(),
                addr,
                OpKind::Cmp {
                    src1: a,
                    src2: SrcOperand::Imm(b),
                    width,
                },
            ));
            let r = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                ctx.next_op_id(),
                addr,
                OpKind::SetCC {
                    dst: r,
                    cond,
                    width: OpWidth::W64,
                },
            ));
            r
        };

        // is_zero = (rs2 == 0)
        let is_zero = setcc(ctx, &mut ops, rs2, 0, Condition::Eq);
        // For signed forms, detect MIN / -1 overflow.
        let (need_special, ovf) = if signed {
            let min = ovf_min;
            let is_min = setcc(ctx, &mut ops, rs1, min, Condition::Eq);
            let is_neg1 = setcc(ctx, &mut ops, rs2, -1, Condition::Eq);
            let ovf = ctx.alloc_vreg();
            ops.push(mk(
                ctx,
                OpKind::And {
                    dst: ovf,
                    src1: is_min,
                    src2: SrcOperand::Reg(is_neg1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            ));
            let nsp = ctx.alloc_vreg();
            ops.push(mk(
                ctx,
                OpKind::Or {
                    dst: nsp,
                    src1: is_zero,
                    src2: SrcOperand::Reg(ovf),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            ));
            (nsp, Some(ovf))
        } else {
            (is_zero, None)
        };

        // safe_divisor = need_special ? 1 : rs2  (avoids /0 and signed MIN/-1).
        let one = mov(ctx, &mut ops, 1);
        let safe = ctx.alloc_vreg();
        ops.push(mk(
            ctx,
            OpKind::Select {
                dst: safe,
                cond: need_special,
                src_true: one,
                src_false: rs2,
                width,
            },
        ));
        // Raw quotient / remainder over the sanitized divisor.
        let raw = ctx.alloc_vreg();
        let divkind = if signed {
            OpKind::DivS {
                quot: if is_rem { ctx.alloc_vreg() } else { raw },
                rem: if is_rem { Some(raw) } else { None },
                src1: rs1,
                src2: SrcOperand::Reg(safe),
                width,
                flags: FlagUpdate::None,
            }
        } else {
            OpKind::DivU {
                quot: if is_rem { ctx.alloc_vreg() } else { raw },
                rem: if is_rem { Some(raw) } else { None },
                src1: rs1,
                src2: SrcOperand::Reg(safe),
                width,
                flags: FlagUpdate::None,
            }
        };
        ops.push(mk(ctx, divkind));

        // Apply the overflow special-case for signed forms.
        let after_ovf = if let Some(ovf) = ovf {
            let ov_val = mov(ctx, &mut ops, if is_rem { 0 } else { ovf_min });
            let t = ctx.alloc_vreg();
            ops.push(mk(
                ctx,
                OpKind::Select {
                    dst: t,
                    cond: ovf,
                    src_true: ov_val,
                    src_false: raw,
                    width,
                },
            ));
            t
        } else {
            raw
        };
        // Apply the divide-by-zero special-case: REM->dividend, DIV->all-ones.
        let zero_val = if is_rem { rs1 } else { mov(ctx, &mut ops, -1) };
        ops.push(mk(
            ctx,
            OpKind::Select {
                dst,
                cond: is_zero,
                src_true: zero_val,
                src_false: after_ovf,
                width,
            },
        ));

        Ok((ops, ControlFlow::NextInsn))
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

        // Word div/rem: sign/zero-extend the operands to 64 bits, run the
        // non-trapping div sequence at W64 with a 32-bit overflow min, then
        // sign-extend the low 32 bits of the result into rd. (Operating the div
        // directly at W32 trips the interp's x86-style quotient-overflow #DE.)
        if matches!(funct3, 0b100 | 0b101 | 0b110 | 0b111) {
            let signed = matches!(funct3, 0b100 | 0b110);
            let ext_kind = |dst, src| {
                if signed {
                    OpKind::SignExtend {
                        dst,
                        src,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    }
                } else {
                    OpKind::ZeroExtend {
                        dst,
                        src,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    }
                }
            };
            let mut ops2 = Vec::new();
            let e1 = ctx.alloc_vreg();
            ops2.push(SmirOp::new(ctx.next_op_id(), addr, ext_kind(e1, rs1)));
            let e2 = ctx.alloc_vreg();
            ops2.push(SmirOp::new(ctx.next_op_id(), addr, ext_kind(e2, rs2)));
            let tmp = ctx.alloc_vreg();
            let (dr_ops, cf) =
                self.lift_div_rem(insn, addr, tmp, e1, e2, OpWidth::W64, -(1i64 << 31), ctx)?;
            ops2.extend(dr_ops);
            if let Some(dst) = self.def_x_reg(rd, ctx) {
                ops2.push(SmirOp::new(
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
            return Ok((ops2, cf));
        }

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
