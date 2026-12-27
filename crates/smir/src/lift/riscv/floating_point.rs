//! Floating-point register effects and classification.

use crate::abi::riscv::helpers::RiscVFpOpCode;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::lift::riscv::*;

use crate::lift::{LiftContext, LiftError};

impl RiscVLifter {
    /// Emit a bit-exact [`OpKind::RvFp`] for a scalar OP-FP / FMA instruction
    /// whose result depends on `fflags` / NaN-canonicalisation / dynamic
    /// rounding. Routes the source/destination register *files* per
    /// [`rax_model_riscv::float::fp_uses_int_src1`] /
    /// [`rax_model_riscv::float::fp_writes_int_dst`], threads `fcsr` in and out, and
    /// updates `fcsr` even when an integer destination is `x0` (exceptions still
    /// accrue). Read all source vregs (incl. `fcsr_src`) BEFORE defining any
    /// destination so a `rd == rs1` aliasing case reads the old value.
    ///
    /// Binary128 operations decode but have no result, because registers hold
    /// 64 bits.
    pub(super) fn emit_rvfp(
        &mut self,
        d: &rax_model_riscv::Insn,
        addr: GuestAddr,
        ctx: &mut LiftContext,
        ops: &mut Vec<SmirOp>,
    ) -> Result<(), LiftError> {
        use rax_model_riscv::float::{fp_operand_count, fp_uses_int_src1, fp_writes_int_dst};
        let op = d.op;
        if RiscVFpOpCode::from_op(op).is_none() {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: format!("{op:?}"),
            });
        }
        let src1 = if fp_uses_int_src1(op) {
            self.get_x_reg(d.rs1, ctx)
        } else {
            VReg::Arch(ArchReg::RiscV(RiscVReg::F(d.rs1)))
        };
        // Other instructions encode the operation in these fields.
        let operands = fp_operand_count(op);
        let source = |register, position: usize| {
            if position <= operands {
                VReg::Arch(ArchReg::RiscV(RiscVReg::F(register)))
            } else {
                VReg::Imm(0)
            }
        };
        let src2 = source(d.rs2, 2);
        let src3 = source(d.rs3, 3);
        let fcsr_src = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0x003)));
        let fcsr_dst = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(0x003)));
        let dst = if fp_writes_int_dst(op) {
            // rd == x0 discards the result but `fcsr` must still update.
            self.def_x_reg(d.rd, ctx)
                .unwrap_or_else(|| ctx.alloc_vreg())
        } else {
            VReg::Arch(ArchReg::RiscV(RiscVReg::F(d.rd)))
        };
        ops.push(SmirOp::new(
            ctx.next_op_id(),
            addr,
            OpKind::RvFp {
                dst,
                fcsr_dst,
                src1,
                src2,
                src3,
                fcsr_src,
                op,
                rm_field: d.rm(),
                xlen: self.xlen,
            },
        ));
        Ok(())
    }

    /// Emit the RISC-V FCLASS 10-bit classification of FP value `f` (the value
    /// must already be unboxed for .S/.H) into integer register `dst`.
    pub(super) fn emit_fclass(
        &mut self,
        ctx: &mut LiftContext,
        ops: &mut Vec<SmirOp>,
        addr: GuestAddr,
        f: VReg,
        mant_bits: u32,
        exp_bits: u32,
        dst: VReg,
    ) {
        let w = OpWidth::W64;
        let emask = (1i64 << exp_bits) - 1;
        let mmask = (1i64 << mant_bits) - 1;
        let push = |ctx: &mut LiftContext, ops: &mut Vec<SmirOp>, k: OpKind| {
            ops.push(SmirOp::new(ctx.next_op_id(), addr, k));
        };
        let shr = |ctx: &mut LiftContext, ops: &mut Vec<SmirOp>, src: VReg, amt: i64| -> VReg {
            let r = ctx.alloc_vreg();
            push(
                ctx,
                ops,
                OpKind::Shr {
                    dst: r,
                    src,
                    amount: SrcOperand::Imm(amt),
                    width: w,
                    flags: FlagUpdate::None,
                },
            );
            r
        };
        let andi = |ctx: &mut LiftContext, ops: &mut Vec<SmirOp>, src: VReg, imm: i64| -> VReg {
            let r = ctx.alloc_vreg();
            push(
                ctx,
                ops,
                OpKind::And {
                    dst: r,
                    src1: src,
                    src2: SrcOperand::Imm(imm),
                    width: w,
                    flags: FlagUpdate::None,
                },
            );
            r
        };
        let cmpset = |ctx: &mut LiftContext,
                      ops: &mut Vec<SmirOp>,
                      a: VReg,
                      imm: i64,
                      cond: Condition|
         -> VReg {
            push(
                ctx,
                ops,
                OpKind::Cmp {
                    src1: a,
                    src2: SrcOperand::Imm(imm),
                    width: w,
                },
            );
            let r = ctx.alloc_vreg();
            push(
                ctx,
                ops,
                OpKind::SetCC {
                    dst: r,
                    cond,
                    width: w,
                },
            );
            r
        };
        let andv = |ctx: &mut LiftContext, ops: &mut Vec<SmirOp>, a: VReg, b: VReg| -> VReg {
            let r = ctx.alloc_vreg();
            push(
                ctx,
                ops,
                OpKind::And {
                    dst: r,
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: w,
                    flags: FlagUpdate::None,
                },
            );
            r
        };
        let not1 = |ctx: &mut LiftContext, ops: &mut Vec<SmirOp>, a: VReg| -> VReg {
            let r = ctx.alloc_vreg();
            push(
                ctx,
                ops,
                OpKind::Xor {
                    dst: r,
                    src1: a,
                    src2: SrcOperand::Imm(1),
                    width: w,
                    flags: FlagUpdate::None,
                },
            );
            r
        };

        let exp_sh = shr(ctx, ops, f, mant_bits as i64);
        let exp = andi(ctx, ops, exp_sh, emask);
        let sign_sh = shr(ctx, ops, f, (mant_bits + exp_bits) as i64);
        let sign = andi(ctx, ops, sign_sh, 1);
        let mant = andi(ctx, ops, f, mmask);
        let mq_sh = shr(ctx, ops, mant, (mant_bits - 1) as i64);
        let mq = andi(ctx, ops, mq_sh, 1);

        let emax = cmpset(ctx, ops, exp, emask, Condition::Eq);
        let ezero = cmpset(ctx, ops, exp, 0, Condition::Eq);
        let mzero = cmpset(ctx, ops, mant, 0, Condition::Eq);
        let mnz = not1(ctx, ops, mzero);
        let pos = not1(ctx, ops, sign);
        let nmq = not1(ctx, ops, mq);
        let enorm = {
            let a = not1(ctx, ops, emax);
            let b = not1(ctx, ops, ezero);
            andv(ctx, ops, a, b)
        };

        // (class bit index, condition vreg)
        let emz = andv(ctx, ops, emax, mzero);
        let emnz = andv(ctx, ops, emax, mnz);
        let ezmz = andv(ctx, ops, ezero, mzero);
        let ezmnz = andv(ctx, ops, ezero, mnz);
        let bits: [(i64, VReg); 10] = [
            (0, andv(ctx, ops, emz, sign)),   // -inf
            (7, andv(ctx, ops, emz, pos)),    // +inf
            (9, andv(ctx, ops, emnz, mq)),    // qNaN
            (8, andv(ctx, ops, emnz, nmq)),   // sNaN
            (3, andv(ctx, ops, ezmz, sign)),  // -0
            (4, andv(ctx, ops, ezmz, pos)),   // +0
            (2, andv(ctx, ops, ezmnz, sign)), // -subnormal
            (5, andv(ctx, ops, ezmnz, pos)),  // +subnormal
            (1, andv(ctx, ops, enorm, sign)), // -normal
            (6, andv(ctx, ops, enorm, pos)),  // +normal
        ];
        // acc = OR of (bit << k); first term initializes via Shl into acc.
        let mut acc: Option<VReg> = None;
        for (k, b) in bits {
            let t = ctx.alloc_vreg();
            push(
                ctx,
                ops,
                OpKind::Shl {
                    dst: t,
                    src: b,
                    amount: SrcOperand::Imm(k),
                    width: w,
                    flags: FlagUpdate::None,
                },
            );
            acc = Some(match acc {
                None => t,
                Some(a) => {
                    let r = ctx.alloc_vreg();
                    push(
                        ctx,
                        ops,
                        OpKind::Or {
                            dst: r,
                            src1: a,
                            src2: SrcOperand::Reg(t),
                            width: w,
                            flags: FlagUpdate::None,
                        },
                    );
                    r
                }
            });
        }
        push(
            ctx,
            ops,
            OpKind::Mov {
                dst,
                src: SrcOperand::Reg(acc.unwrap()),
                width: w,
            },
        );
    }
}
