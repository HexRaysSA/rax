//! Integer arithmetic and word operations.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::lift::riscv::*;
use rax_model_riscv::{Op as RvOp, decode as rv_decode};

use crate::lift::{ControlFlow, LiftContext, LiftError};

impl RiscVLifter {
    /// Integer register-immediate operations
    pub(super) fn lift_op_imm(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let rd = Self::rd(insn);
        let rs1_reg = Self::rs1(insn);
        let funct3 = Self::funct3(insn);
        let imm = Self::imm_i(insn);
        let shamt = (imm & 0x3F) as u8; // 6-bit shift amount for RV64

        // Route non-base OP-IMM (Zbb/Zbs immediates, unary count/extend) through
        // the decode-driven bit-manip path.
        let dop = rv_decode(insn, self.rv_xlen(), &self.decoder_isa()).op;
        if !matches!(
            dop,
            RvOp::Addi
                | RvOp::Slti
                | RvOp::Sltiu
                | RvOp::Xori
                | RvOp::Ori
                | RvOp::Andi
                | RvOp::Slli
                | RvOp::Srli
                | RvOp::Srai
        ) {
            return self.lift_zb_imm(insn, addr, ctx);
        }

        let rs1 = self.get_x_reg(rs1_reg, ctx);
        let width = self.op_width();

        let mut ops = Vec::new();

        if let Some(dst) = self.def_x_reg(rd, ctx) {
            let kind = match funct3 {
                0b000 => OpKind::Add {
                    // ADDI
                    dst,
                    src1: rs1,
                    src2: SrcOperand::Imm(imm),
                    width,
                    flags: FlagUpdate::None,
                },
                0b010 => {
                    // SLTI (set less than immediate)
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Cmp {
                            src1: rs1,
                            src2: SrcOperand::Imm(imm),
                            width,
                        },
                    ));
                    OpKind::SetCC {
                        dst,
                        cond: Condition::Slt,
                        width: OpWidth::W64,
                    }
                }
                0b011 => {
                    // SLTIU (set less than immediate unsigned)
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Cmp {
                            src1: rs1,
                            src2: SrcOperand::Imm(imm),
                            width,
                        },
                    ));
                    OpKind::SetCC {
                        dst,
                        cond: Condition::Ult,
                        width: OpWidth::W64,
                    }
                }
                0b100 => OpKind::Xor {
                    // XORI
                    dst,
                    src1: rs1,
                    src2: SrcOperand::Imm(imm),
                    width,
                    flags: FlagUpdate::None,
                },
                0b110 => OpKind::Or {
                    // ORI
                    dst,
                    src1: rs1,
                    src2: SrcOperand::Imm(imm),
                    width,
                    flags: FlagUpdate::None,
                },
                0b111 => OpKind::And {
                    // ANDI
                    dst,
                    src1: rs1,
                    src2: SrcOperand::Imm(imm),
                    width,
                    flags: FlagUpdate::None,
                },
                // SLLI: RV64 funct6 (bits[31:26]) must be 0; other funct6 values
                // are Zbb/Zbs/crypto immediates handled elsewhere (or not yet
                // lifted) — never silently lower them as a plain shift.
                0b001 if (insn >> 26) & 0x3F == 0 => OpKind::Shl {
                    dst,
                    src: rs1,
                    amount: SrcOperand::Imm(shamt as i64),
                    width,
                    flags: FlagUpdate::None,
                },
                // SRLI (funct6 == 0) / SRAI (funct6 == 0b010000). Any other funct6
                // (RORI/BEXTI/...) is not this instruction.
                0b101 if (insn >> 26) & 0x3F == 0 => OpKind::Shr {
                    dst,
                    src: rs1,
                    amount: SrcOperand::Imm(shamt as i64),
                    width,
                    flags: FlagUpdate::None,
                },
                0b101 if (insn >> 26) & 0x3F == 0b010000 => OpKind::Sar {
                    dst,
                    src: rs1,
                    amount: SrcOperand::Imm(shamt as i64),
                    width,
                    flags: FlagUpdate::None,
                },
                _ => {
                    return Err(LiftError::Unsupported {
                        addr,
                        mnemonic: format!("OP-IMM funct3={funct3:#05b} insn={insn:#010x}"),
                    });
                }
            };

            ops.push(SmirOp::new(ctx.next_op_id(), addr, kind));
        }

        Ok((ops, ControlFlow::NextInsn))
    }

    /// Emit `dst = term0 ^ term1 ^ term2` where each term is a rotate / shift /
    /// identity of `src`, optionally sign-extending a 32-bit result to 64 bits.
    pub(super) fn crypto_xor3(
        &mut self,
        ctx: &mut LiftContext,
        ops: &mut Vec<SmirOp>,
        addr: GuestAddr,
        src: VReg,
        dst: VReg,
        terms: &[(CryptoTerm, i64)],
        sext32: bool,
    ) {
        let mk = |ctx: &mut LiftContext, k: OpKind| SmirOp::new(ctx.next_op_id(), addr, k);
        let term =
            |ctx: &mut LiftContext, ops: &mut Vec<SmirOp>, kind: CryptoTerm, amt: i64| -> VReg {
                if matches!(kind, CryptoTerm::X) {
                    return src;
                }
                let (tw, op): (OpWidth, u8) = match kind {
                    CryptoTerm::R => (OpWidth::W32, 0),
                    CryptoTerm::RW => (OpWidth::W64, 0),
                    CryptoTerm::L => (OpWidth::W32, 1),
                    CryptoTerm::S => (OpWidth::W32, 2),
                    CryptoTerm::SW => (OpWidth::W64, 2),
                    CryptoTerm::X => unreachable!(),
                };
                let t = ctx.alloc_vreg();
                let k = match op {
                    0 => OpKind::Ror {
                        dst: t,
                        src,
                        amount: SrcOperand::Imm(amt),
                        width: tw,
                        flags: FlagUpdate::None,
                    },
                    1 => OpKind::Rol {
                        dst: t,
                        src,
                        amount: SrcOperand::Imm(amt),
                        width: tw,
                        flags: FlagUpdate::None,
                    },
                    _ => OpKind::Shr {
                        dst: t,
                        src,
                        amount: SrcOperand::Imm(amt),
                        width: tw,
                        flags: FlagUpdate::None,
                    },
                };
                ops.push(mk(ctx, k));
                t
            };
        let xw = if sext32 { OpWidth::W32 } else { OpWidth::W64 };
        let a = term(ctx, ops, terms[0].0, terms[0].1);
        let b = term(ctx, ops, terms[1].0, terms[1].1);
        let c = term(ctx, ops, terms[2].0, terms[2].1);
        let ab = ctx.alloc_vreg();
        ops.push(mk(
            ctx,
            OpKind::Xor {
                dst: ab,
                src1: a,
                src2: SrcOperand::Reg(b),
                width: xw,
                flags: FlagUpdate::None,
            },
        ));
        if sext32 {
            let abc = ctx.alloc_vreg();
            ops.push(mk(
                ctx,
                OpKind::Xor {
                    dst: abc,
                    src1: ab,
                    src2: SrcOperand::Reg(c),
                    width: xw,
                    flags: FlagUpdate::None,
                },
            ));
            ops.push(mk(
                ctx,
                OpKind::SignExtend {
                    dst,
                    src: abc,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                },
            ));
        } else {
            ops.push(mk(
                ctx,
                OpKind::Xor {
                    dst,
                    src1: ab,
                    src2: SrcOperand::Reg(c),
                    width: xw,
                    flags: FlagUpdate::None,
                },
            ));
        }
    }

    /// 32-bit integer register-immediate operations (RV64 only)
    pub(super) fn lift_op_imm32(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let rd = Self::rd(insn);
        let rs1_reg = Self::rs1(insn);
        let funct3 = Self::funct3(insn);
        let imm = Self::imm_i(insn);
        let shamt = (imm & 0x1F) as u8; // 5-bit shift amount for 32-bit ops

        // Route non-base OP-IMM-32 (Zba slli.uw, Zbb roriw/clzw/cpopw/ctzw)
        // through the decode-driven word bit-manip path.
        let dop = rv_decode(insn, self.rv_xlen(), &self.decoder_isa()).op;
        if !matches!(dop, RvOp::Addiw | RvOp::Slliw | RvOp::Srliw | RvOp::Sraiw) {
            return self.lift_zb_imm32(insn, addr, ctx);
        }

        let rs1 = self.get_x_reg(rs1_reg, ctx);
        let width = OpWidth::W32;

        let mut ops = Vec::new();

        if let Some(dst) = self.def_x_reg(rd, ctx) {
            let tmp = ctx.alloc_vreg();

            let kind = match funct3 {
                0b000 => {
                    // ADDIW
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Add {
                            dst: tmp,
                            src1: rs1,
                            src2: SrcOperand::Imm(imm),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ));
                    OpKind::SignExtend {
                        dst,
                        src: tmp,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    }
                }
                // SLLIW: funct7 must be 0 (Zba slli.uw uses funct7 0b0000010 and
                // a 6-bit shamt — not this instruction).
                0b001 if Self::funct7(insn) == 0 => {
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Shl {
                            dst: tmp,
                            src: rs1,
                            amount: SrcOperand::Imm(shamt as i64),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ));
                    OpKind::SignExtend {
                        dst,
                        src: tmp,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    }
                }
                // SRLIW (funct7 == 0) / SRAIW (funct7 == 0b0100000). RORIW
                // (funct7 == 0b0110000) is not lowered here.
                0b101 if matches!(Self::funct7(insn), 0x00 | 0x20) => {
                    let arith = Self::funct7(insn) == 0x20;
                    let shift = if arith {
                        OpKind::Sar {
                            dst: tmp,
                            src: rs1,
                            amount: SrcOperand::Imm(shamt as i64),
                            width,
                            flags: FlagUpdate::None,
                        }
                    } else {
                        OpKind::Shr {
                            dst: tmp,
                            src: rs1,
                            amount: SrcOperand::Imm(shamt as i64),
                            width,
                            flags: FlagUpdate::None,
                        }
                    };
                    ops.push(SmirOp::new(ctx.next_op_id(), addr, shift));
                    OpKind::SignExtend {
                        dst,
                        src: tmp,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    }
                }
                _ => {
                    return Err(LiftError::Unsupported {
                        addr,
                        mnemonic: format!("OP-IMM-32 funct3={funct3:#05b} insn={insn:#010x}"),
                    });
                }
            };

            ops.push(SmirOp::new(ctx.next_op_id(), addr, kind));
        }

        Ok((ops, ControlFlow::NextInsn))
    }

    /// Count of an XLEN-wide shift by `register`. RV32 uses the low five bits,
    /// but a SMIR shift masks its count with six and shifts everything out at
    /// 32 or more.
    pub(super) fn register_shift_count(
        &self,
        register: VReg,
        addr: GuestAddr,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> SrcOperand {
        if self.op_width() == OpWidth::W64 {
            return SrcOperand::Reg(register);
        }
        let count = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            ctx.next_op_id(),
            addr,
            OpKind::And {
                dst: count,
                src1: register,
                src2: SrcOperand::Imm(0x1F),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        ));
        SrcOperand::Reg(count)
    }

    /// Integer register-register operations
    pub(super) fn lift_op(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let rd = Self::rd(insn);
        let rs1_reg = Self::rs1(insn);
        let rs2_reg = Self::rs2(insn);
        let funct3 = Self::funct3(insn);
        let funct7 = Self::funct7(insn);

        let rs1 = self.get_x_reg(rs1_reg, ctx);
        let rs2 = self.get_x_reg(rs2_reg, ctx);
        let width = self.op_width();

        // M extension (multiply/divide)
        if funct7 == 0x01 && self.extensions.m {
            return self.lift_op_m(insn, addr, ctx);
        }
        // Anything that isn't a base RV64I register ALU op (Zba/Zbb/Zbs/Zbc/
        // Zicond/crypto) is lowered through the decode-driven bit-manip path.
        let is_base = funct7 == 0x00 || (funct7 == 0x20 && matches!(funct3, 0b000 | 0b101));
        if !is_base {
            return self.lift_zb_op(insn, addr, ctx);
        }

        let mut ops = Vec::new();

        if let Some(dst) = self.def_x_reg(rd, ctx) {
            let kind = match (funct7, funct3) {
                (0x00, 0b000) => OpKind::Add {
                    // ADD
                    dst,
                    src1: rs1,
                    src2: SrcOperand::Reg(rs2),
                    width,
                    flags: FlagUpdate::None,
                },
                (0x20, 0b000) => OpKind::Sub {
                    // SUB
                    dst,
                    src1: rs1,
                    src2: SrcOperand::Reg(rs2),
                    width,
                    flags: FlagUpdate::None,
                },
                (0x00, 0b001) => OpKind::Shl {
                    // SLL
                    dst,
                    src: rs1,
                    amount: self.register_shift_count(rs2, addr, &mut ops, ctx),
                    width,
                    flags: FlagUpdate::None,
                },
                (0x00, 0b010) => {
                    // SLT
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Cmp {
                            src1: rs1,
                            src2: SrcOperand::Reg(rs2),
                            width,
                        },
                    ));
                    OpKind::SetCC {
                        dst,
                        cond: Condition::Slt,
                        width: OpWidth::W64,
                    }
                }
                (0x00, 0b011) => {
                    // SLTU
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Cmp {
                            src1: rs1,
                            src2: SrcOperand::Reg(rs2),
                            width,
                        },
                    ));
                    OpKind::SetCC {
                        dst,
                        cond: Condition::Ult,
                        width: OpWidth::W64,
                    }
                }
                (0x00, 0b100) => OpKind::Xor {
                    // XOR
                    dst,
                    src1: rs1,
                    src2: SrcOperand::Reg(rs2),
                    width,
                    flags: FlagUpdate::None,
                },
                (0x00, 0b101) => OpKind::Shr {
                    // SRL
                    dst,
                    src: rs1,
                    amount: self.register_shift_count(rs2, addr, &mut ops, ctx),
                    width,
                    flags: FlagUpdate::None,
                },
                (0x20, 0b101) => OpKind::Sar {
                    // SRA
                    dst,
                    src: rs1,
                    amount: self.register_shift_count(rs2, addr, &mut ops, ctx),
                    width,
                    flags: FlagUpdate::None,
                },
                (0x00, 0b110) => OpKind::Or {
                    // OR
                    dst,
                    src1: rs1,
                    src2: SrcOperand::Reg(rs2),
                    width,
                    flags: FlagUpdate::None,
                },
                (0x00, 0b111) => OpKind::And {
                    // AND
                    dst,
                    src1: rs1,
                    src2: SrcOperand::Reg(rs2),
                    width,
                    flags: FlagUpdate::None,
                },
                _ => {
                    return Err(LiftError::InvalidEncoding {
                        addr,
                        bytes: insn.to_le_bytes().to_vec(),
                    });
                }
            };

            ops.push(SmirOp::new(ctx.next_op_id(), addr, kind));
        }

        Ok((ops, ControlFlow::NextInsn))
    }

    /// 32-bit register-register operations (RV64 only)
    pub(super) fn lift_op32(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let rd = Self::rd(insn);
        let rs1_reg = Self::rs1(insn);
        let rs2_reg = Self::rs2(insn);
        let funct3 = Self::funct3(insn);
        let funct7 = Self::funct7(insn);

        let rs1 = self.get_x_reg(rs1_reg, ctx);
        let rs2 = self.get_x_reg(rs2_reg, ctx);
        let width = OpWidth::W32;

        // M extension (multiply/divide) - 32-bit variants
        if funct7 == 0x01 && self.extensions.m {
            return self.lift_op32_m(insn, addr, ctx);
        }
        // Non-base word ALU (Zba add.uw/sh*add.uw, Zbb rolw/rorw, Zbkb packw)
        // share the decode-driven bit-manip path.
        let dop = rv_decode(insn, self.rv_xlen(), &self.decoder_isa()).op;
        if !matches!(
            dop,
            RvOp::Addw | RvOp::Subw | RvOp::Sllw | RvOp::Sltw | RvOp::Srlw | RvOp::Sraw
        ) {
            return self.lift_zb_op(insn, addr, ctx);
        }

        let mut ops = Vec::new();

        if let Some(dst) = self.def_x_reg(rd, ctx) {
            let tmp = ctx.alloc_vreg();

            let inner_kind = match (funct7, funct3) {
                (0x00, 0b000) => OpKind::Add {
                    // ADDW
                    dst: tmp,
                    src1: rs1,
                    src2: SrcOperand::Reg(rs2),
                    width,
                    flags: FlagUpdate::None,
                },
                (0x20, 0b000) => OpKind::Sub {
                    // SUBW
                    dst: tmp,
                    src1: rs1,
                    src2: SrcOperand::Reg(rs2),
                    width,
                    flags: FlagUpdate::None,
                },
                (0x00, 0b010) => {
                    // IDA compatibility SLTW: signed compare of low 32-bit operands.
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::Cmp {
                            src1: rs1,
                            src2: SrcOperand::Reg(rs2),
                            width,
                        },
                    ));
                    OpKind::SetCC {
                        dst: tmp,
                        cond: Condition::Slt,
                        width,
                    }
                }
                // Word shifts: RISC-V masks the shift amount to 5 bits, but the
                // SMIR shift only zeroes at >= width.bits() (after a 6-bit mask),
                // so pre-mask rs2 to 0x1F.
                (0x00, 0b001) | (0x00, 0b101) | (0x20, 0b101) => {
                    let amt = ctx.alloc_vreg();
                    ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        addr,
                        OpKind::And {
                            dst: amt,
                            src1: rs2,
                            src2: SrcOperand::Imm(0x1F),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        },
                    ));
                    let amount = SrcOperand::Reg(amt);
                    match (funct7, funct3) {
                        (0x00, 0b001) => OpKind::Shl {
                            dst: tmp,
                            src: rs1,
                            amount,
                            width,
                            flags: FlagUpdate::None,
                        },
                        (0x00, 0b101) => OpKind::Shr {
                            dst: tmp,
                            src: rs1,
                            amount,
                            width,
                            flags: FlagUpdate::None,
                        },
                        _ => OpKind::Sar {
                            dst: tmp,
                            src: rs1,
                            amount,
                            width,
                            flags: FlagUpdate::None,
                        },
                    }
                }
                _ => {
                    return Err(LiftError::Unsupported {
                        addr,
                        mnemonic: format!("OP-32 funct7={funct7:#x} funct3={funct3:#05b}"),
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
