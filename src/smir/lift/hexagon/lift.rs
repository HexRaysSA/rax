//! Lift decoded Hexagon instructions and delegate generated opcodes.

use super::HexagonLifter;
use crate::isa::hexagon::decode::{
    AddrMode, CmpKind, DecodedInsn, ExtendKind, MemOpKind, MemOpSrc, MemWidth as HexMemWidth,
};
use crate::isa::hexagon::opcode::decode_word;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{
    Address, Condition, DispSize, GuestAddr, MemWidth, OpId, OpWidth, ShiftOp, SignExtend,
    SrcOperand,
};
use crate::smir::lift::{ControlFlow, LiftContext, LiftError};

impl HexagonLifter {
    /// Lift a single Hexagon instruction to SMIR operations
    pub(crate) fn lift_insn_inner(
        &mut self,
        insn: &DecodedInsn,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let mut ops = Vec::new();
        let mut op_id = 0u16;

        macro_rules! push_op {
            ($kind:expr) => {{
                ops.push(SmirOp::new(OpId(op_id), addr, $kind));
                op_id += 1;
            }};
        }

        let control_flow = match insn {
            // ================================================================
            // Immediate Extension
            // ================================================================
            DecodedInsn::ImmExt { value } => {
                ctx.set_extended_imm(*value);
                ControlFlow::Fallthrough
            }

            // ================================================================
            // Arithmetic
            // ================================================================
            DecodedInsn::Add { dst, src1, src2 } => {
                push_op!(OpKind::Add {
                    dst: self.hex_reg(*dst),
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::AddImm { dst, src, imm } => {
                let imm = ctx.extend_imm(*imm);
                push_op!(OpKind::Add {
                    dst: self.hex_reg(*dst),
                    src1: self.hex_reg(*src),
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Sub { dst, src1, src2 } => {
                push_op!(OpKind::Sub {
                    dst: self.hex_reg(*dst),
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::SubImmRev { dst, src, imm } => {
                // dst = imm - src
                let imm = ctx.extend_imm(*imm);
                let tmp = ctx.alloc_vreg();
                push_op!(OpKind::Mov {
                    dst: tmp,
                    src: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                push_op!(OpKind::Sub {
                    dst: self.hex_reg(*dst),
                    src1: tmp,
                    src2: SrcOperand::Reg(self.hex_reg(*src)),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Mul { dst, src1, src2 } => {
                push_op!(OpKind::MulU {
                    dst_lo: self.hex_reg(*dst),
                    dst_hi: None,
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Abs { dst, src, sat: _ } => {
                // abs(src) = src >= 0 ? src : -src
                let src_val = self.hex_reg(*src);
                let neg = ctx.alloc_vreg();
                let cond = ctx.alloc_vreg();

                push_op!(OpKind::Neg {
                    dst: neg,
                    src: src_val,
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // Check if src < 0 (sign bit set)
                push_op!(OpKind::Sar {
                    dst: cond,
                    src: src_val,
                    amount: SrcOperand::Imm(31),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                push_op!(OpKind::Select {
                    dst: self.hex_reg(*dst),
                    cond,
                    src_true: neg,
                    src_false: src_val,
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::NegSat { dst, src } => {
                push_op!(OpKind::Neg {
                    dst: self.hex_reg(*dst),
                    src: self.hex_reg(*src),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Max { dst, src1, src2 } => {
                // Signed max
                let cmp_result = ctx.alloc_vreg();
                push_op!(OpKind::Cmp {
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                });
                push_op!(OpKind::SetCC {
                    dst: cmp_result,
                    cond: Condition::Sgt,
                    width: OpWidth::W32,
                });
                push_op!(OpKind::Select {
                    dst: self.hex_reg(*dst),
                    cond: cmp_result,
                    src_true: self.hex_reg(*src1),
                    src_false: self.hex_reg(*src2),
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Maxu { dst, src1, src2 } => {
                // Unsigned max
                let cmp_result = ctx.alloc_vreg();
                push_op!(OpKind::Cmp {
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                });
                push_op!(OpKind::SetCC {
                    dst: cmp_result,
                    cond: Condition::Ugt,
                    width: OpWidth::W32,
                });
                push_op!(OpKind::Select {
                    dst: self.hex_reg(*dst),
                    cond: cmp_result,
                    src_true: self.hex_reg(*src1),
                    src_false: self.hex_reg(*src2),
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Min { dst, src1, src2 } => {
                let cmp_result = ctx.alloc_vreg();
                push_op!(OpKind::Cmp {
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                });
                push_op!(OpKind::SetCC {
                    dst: cmp_result,
                    cond: Condition::Slt,
                    width: OpWidth::W32,
                });
                push_op!(OpKind::Select {
                    dst: self.hex_reg(*dst),
                    cond: cmp_result,
                    src_true: self.hex_reg(*src1),
                    src_false: self.hex_reg(*src2),
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Minu { dst, src1, src2 } => {
                let cmp_result = ctx.alloc_vreg();
                push_op!(OpKind::Cmp {
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                });
                push_op!(OpKind::SetCC {
                    dst: cmp_result,
                    cond: Condition::Ult,
                    width: OpWidth::W32,
                });
                push_op!(OpKind::Select {
                    dst: self.hex_reg(*dst),
                    cond: cmp_result,
                    src_true: self.hex_reg(*src1),
                    src_false: self.hex_reg(*src2),
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            // ================================================================
            // Logical
            // ================================================================
            DecodedInsn::And { dst, src1, src2 } => {
                push_op!(OpKind::And {
                    dst: self.hex_reg(*dst),
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::AndImm { dst, src, imm } => {
                push_op!(OpKind::And {
                    dst: self.hex_reg(*dst),
                    src1: self.hex_reg(*src),
                    src2: SrcOperand::Imm(*imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Or { dst, src1, src2 } => {
                push_op!(OpKind::Or {
                    dst: self.hex_reg(*dst),
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::OrImm { dst, src, imm } => {
                push_op!(OpKind::Or {
                    dst: self.hex_reg(*dst),
                    src1: self.hex_reg(*src),
                    src2: SrcOperand::Imm(*imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Xor { dst, src1, src2 } => {
                push_op!(OpKind::Xor {
                    dst: self.hex_reg(*dst),
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                ControlFlow::Fallthrough
            }

            // ================================================================
            // Data Movement
            // ================================================================
            DecodedInsn::Mov { dst, src } => {
                push_op!(OpKind::Mov {
                    dst: self.hex_reg(*dst),
                    src: SrcOperand::Reg(self.hex_reg(*src)),
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::MovImm { dst, imm } => {
                let imm = ctx.extend_imm(*imm);
                push_op!(OpKind::Mov {
                    dst: self.hex_reg(*dst),
                    src: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::Extend { dst, src, kind } => {
                let (from_width, sign) = match kind {
                    ExtendKind::Sxt8 => (OpWidth::W8, true),
                    ExtendKind::Sxt16 => (OpWidth::W16, true),
                    ExtendKind::Zxt8 => (OpWidth::W8, false),
                    ExtendKind::Zxt16 => (OpWidth::W16, false),
                };

                if sign {
                    push_op!(OpKind::SignExtend {
                        dst: self.hex_reg(*dst),
                        src: self.hex_reg(*src),
                        from_width,
                        to_width: OpWidth::W32,
                    });
                } else {
                    push_op!(OpKind::ZeroExtend {
                        dst: self.hex_reg(*dst),
                        src: self.hex_reg(*src),
                        from_width,
                        to_width: OpWidth::W32,
                    });
                }
                ControlFlow::Fallthrough
            }

            DecodedInsn::Combine { dst, high, low } => {
                // Combine two 32-bit values into a 64-bit pair (stored in Rdd)
                // This maps to a pair of registers Rd:Rd+1
                use crate::isa::hexagon::decode::CombineOperand;

                let high_val = match high {
                    CombineOperand::Reg(r) => SrcOperand::Reg(self.hex_reg(*r)),
                    CombineOperand::Imm(i) => SrcOperand::Imm(*i as i64),
                };
                let low_val = match low {
                    CombineOperand::Reg(r) => SrcOperand::Reg(self.hex_reg(*r)),
                    CombineOperand::Imm(i) => SrcOperand::Imm(*i as i64),
                };

                // Store low part in Rd
                push_op!(OpKind::Mov {
                    dst: self.hex_reg(*dst),
                    src: low_val,
                    width: OpWidth::W32,
                });
                // Store high part in Rd+1
                push_op!(OpKind::Mov {
                    dst: self.hex_reg(*dst + 1),
                    src: high_val,
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            // ================================================================
            // Shifts
            // ================================================================
            DecodedInsn::ShiftImm {
                dst,
                src,
                kind,
                amount,
            } => {
                let shift_op = self.hex_shift(*kind);
                match shift_op {
                    ShiftOp::Lsl => push_op!(OpKind::Shl {
                        dst: self.hex_reg(*dst),
                        src: self.hex_reg(*src),
                        amount: SrcOperand::Imm(*amount as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    ShiftOp::Lsr => push_op!(OpKind::Shr {
                        dst: self.hex_reg(*dst),
                        src: self.hex_reg(*src),
                        amount: SrcOperand::Imm(*amount as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    ShiftOp::Asr => push_op!(OpKind::Sar {
                        dst: self.hex_reg(*dst),
                        src: self.hex_reg(*src),
                        amount: SrcOperand::Imm(*amount as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    _ => {}
                }
                ControlFlow::Fallthrough
            }

            // Register-amount single-word shifts are BIDIRECTIONAL: the count is
            // sxtn7(Rt) in [-64, 63] and a negative count reverses direction, so
            // SMIR Shl/Shr/Sar (which mask the count and are unidirectional) are
            // WRONG here. The Hexagon decoder maps these to ShiftKind as:
            //   Lsl -> S2_asl_r_r (arithmetic-left, kind 0)
            //   Asr -> S2_asr_r_r (arithmetic-right, kind 1)
            //   Lsr -> S2_lsr_r_r (logical-right,   kind 3)
            // (S2_lsl_r_r decodes to Unknown and is lifted in lift_unknown_op.)
            DecodedInsn::ShiftReg {
                dst,
                src,
                amt,
                kind,
            } => {
                let bidir_kind = match self.hex_shift(*kind) {
                    ShiftOp::Lsl => 0u8, // asl_r_r: arithmetic left
                    ShiftOp::Asr => 1u8, // asr_r_r: arithmetic right
                    ShiftOp::Lsr => 3u8, // lsr_r_r: logical right
                    _ => {
                        return Err(LiftError::Unsupported {
                            addr,
                            mnemonic: "shift_reg".to_string(),
                        });
                    }
                };
                push_op!(OpKind::BidirShift {
                    dst: self.hex_reg(*dst),
                    src: SrcOperand::Reg(self.hex_reg(*src)),
                    amount: SrcOperand::Reg(self.hex_reg(*amt)),
                    kind: bidir_kind,
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            // ================================================================
            // Memory
            // ================================================================
            // Predicated loads CANCEL when the predicate is false (no register
            // write, no post-increment). The simple Load op below always commits,
            // so reject predicated forms and let the interpreter handle them.
            // Predicated load (`if (Pu) Rd = memX(...)` / `if (!Pu) ...`, incl.
            // the `.new` predicate forms). CANCEL on a false predicate: no Rd
            // write, no base post-increment, no fault. We emit `PredLoad`
            // (conditional-commit) so the interp loads + writes Rd only when the
            // predicate's bit 0 holds. For `if (!Pu)` the lifter passes an
            // inverted cond (handled by `emit_pred_truth`). The `.new` predicate
            // reads `P{pred}` directly (its producer compare was lifted earlier
            // in the same SmirBlock; sequential SMIR holds the new value).
            //
            // Decoder-confirmed predicated load addr modes: `_io` (Offset),
            // `_pi` (PostIncImm), `_rr` (RegScaled), `_abs` (Abs). No predicated
            // circular/brev/post-inc-reg/GP/abs-set loads exist.
            DecodedInsn::Load {
                dst,
                addr: load_addr,
                width,
                sign,
                pred: Some(pcond),
            } => {
                let cond =
                    self.emit_pred_truth(&mut ops, &mut op_id, addr, ctx, pcond.pred, pcond.sense);
                let smir_addr = self
                    .emit_postinc_load_ea(&mut ops, &mut op_id, addr, ctx, load_addr)
                    .unwrap_or_else(|| self.hex_addr(load_addr, ctx));
                let mem_width = self.hex_mem_width(*width);
                let sign_ext = self.hex_sign(*sign);

                let pred_postinc = if let AddrMode::PostIncImm { base, offset } = load_addr {
                    Some((*base, ctx.extend_imm(*offset) as i64))
                } else {
                    None
                };

                if matches!(width, HexMemWidth::Double) {
                    // `memd` predicated load writes a register PAIR conditionally
                    // (two PredLoad: lo at EA, hi at EA+4, sharing `cond`).
                    // MATERIALISE the EA into a temp first (a pure `Lea`, no
                    // memory access / no fault) so the high-half access does NOT
                    // recompute through the base/index registers — for the `_rr`
                    // form the EVEN dst can BE the index register (`r3:2` with
                    // index r2), and the committed low-half load would otherwise
                    // clobber it before the high-half EA is computed. The interp
                    // reads the doubleword atomically off one EA, so we must too.
                    let even = *dst & !1;
                    let ea_tmp = ctx.alloc_vreg();
                    push_op!(OpKind::Lea {
                        dst: ea_tmp,
                        addr: smir_addr,
                    });
                    if let Some((base, inc)) = pred_postinc {
                        let lo = ctx.alloc_vreg();
                        let hi = ctx.alloc_vreg();
                        push_op!(OpKind::PredLoad {
                            dst: lo,
                            cond,
                            addr: Address::Direct(ea_tmp),
                            width: MemWidth::B4,
                            signed: SignExtend::Zero,
                        });
                        push_op!(OpKind::PredLoad {
                            dst: hi,
                            cond,
                            addr: Address::BaseOffset {
                                base: ea_tmp,
                                offset: 4,
                                disp_size: DispSize::Auto,
                            },
                            width: MemWidth::B4,
                            signed: SignExtend::Zero,
                        });
                        self.emit_gated_postinc_imm(
                            &mut ops, &mut op_id, addr, ctx, base, inc, cond,
                        );
                        push_op!(OpKind::Select {
                            dst: self.hex_reg(even),
                            cond,
                            src_true: lo,
                            src_false: self.hex_reg(even),
                            width: OpWidth::W32,
                        });
                        push_op!(OpKind::Select {
                            dst: self.hex_reg(even + 1),
                            cond,
                            src_true: hi,
                            src_false: self.hex_reg(even + 1),
                            width: OpWidth::W32,
                        });
                    } else {
                        push_op!(OpKind::PredLoad {
                            dst: self.hex_reg(even),
                            cond,
                            addr: Address::Direct(ea_tmp),
                            width: MemWidth::B4,
                            signed: SignExtend::Zero,
                        });
                        push_op!(OpKind::PredLoad {
                            dst: self.hex_reg(even + 1),
                            cond,
                            addr: Address::BaseOffset {
                                base: ea_tmp,
                                offset: 4,
                                disp_size: DispSize::Auto,
                            },
                            width: MemWidth::B4,
                            signed: SignExtend::Zero,
                        });
                    }
                } else {
                    if let Some((base, inc)) = pred_postinc {
                        let loaded = ctx.alloc_vreg();
                        push_op!(OpKind::PredLoad {
                            dst: loaded,
                            cond,
                            addr: smir_addr,
                            width: mem_width,
                            signed: sign_ext,
                        });
                        self.emit_gated_postinc_imm(
                            &mut ops, &mut op_id, addr, ctx, base, inc, cond,
                        );
                        push_op!(OpKind::Select {
                            dst: self.hex_reg(*dst),
                            cond,
                            src_true: loaded,
                            src_false: self.hex_reg(*dst),
                            width: OpWidth::W32,
                        });
                    } else {
                        push_op!(OpKind::PredLoad {
                            dst: self.hex_reg(*dst),
                            cond,
                            addr: smir_addr,
                            width: mem_width,
                            signed: sign_ext,
                        });
                    }
                }
                ControlFlow::Fallthrough
            }

            // Post-increment by the modifier register, circular and bit-reverse
            // loads. The EA uses the OLD base (bit-reversed for `:brev`); the base
            // register is then updated:
            //   memX(Rx++Mu)            Rx += M[modsel]           (raw M)
            //   memX(Rx++Mu:brev)       EA = brev(Rx); Rx += M    (raw M)
            //   memX(Rx++#imm:circ(Mu)) Rx = circ_add(Rx, imm, M, CS)
            //   memX(Rx++I:circ(Mu))    Rx = circ_add(Rx, ireg(M)<<sh, M, CS)
            DecodedInsn::Load {
                dst,
                addr:
                    am @ (AddrMode::PostIncReg { .. }
                    | AddrMode::PostIncBrev { .. }
                    | AddrMode::PostIncCircImm { .. }
                    | AddrMode::PostIncCircReg { .. }),
                width,
                sign,
                pred: _,
            } => {
                let ea = self
                    .emit_postinc_load_ea(&mut ops, &mut op_id, addr, ctx, am)
                    .expect("post-increment load EA");
                let mem_width = self.hex_mem_width(*width);
                let sign_ext = self.hex_sign(*sign);
                let staged_update =
                    self.emit_postinc_update_value(&mut ops, &mut op_id, addr, ctx, am);
                if matches!(width, HexMemWidth::Double) {
                    let even = *dst & !1;
                    let lo = ctx.alloc_vreg();
                    let hi = ctx.alloc_vreg();
                    push_op!(OpKind::LoadPair {
                        dst1: lo,
                        dst2: hi,
                        addr: ea,
                        width: MemWidth::B4,
                    });
                    self.emit_commit_postinc_update(&mut ops, &mut op_id, addr, staged_update);
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(even),
                        src: SrcOperand::Reg(lo),
                        width: OpWidth::W32,
                    });
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(even + 1),
                        src: SrcOperand::Reg(hi),
                        width: OpWidth::W32,
                    });
                } else {
                    let loaded = ctx.alloc_vreg();
                    push_op!(OpKind::Load {
                        dst: loaded,
                        addr: ea,
                        width: mem_width,
                        sign: sign_ext,
                    });
                    self.emit_commit_postinc_update(&mut ops, &mut op_id, addr, staged_update);
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(*dst),
                        src: SrcOperand::Reg(loaded),
                        width: OpWidth::W32,
                    });
                }
                ControlFlow::Fallthrough
            }

            DecodedInsn::Load {
                dst,
                addr: load_addr,
                width,
                sign,
                pred: _,
            } => {
                let smir_addr = self
                    .emit_postinc_load_ea(&mut ops, &mut op_id, addr, ctx, load_addr)
                    .unwrap_or_else(|| self.hex_addr(load_addr, ctx));
                let mem_width = self.hex_mem_width(*width);
                let sign_ext = self.hex_sign(*sign);

                // `memX(Re=##addr)` absolute-set: write the address register Re
                // with the absolute address. Emit this BEFORE the load so that if
                // Re == dst the load result wins (matches the interpreter, which
                // applies the base update before the dst write).
                if let AddrMode::AbsSet { areg, addr: abs } = load_addr {
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(*areg),
                        src: SrcOperand::Imm(*abs as i32 as i64),
                        width: OpWidth::W32,
                    });
                }

                let staged_update =
                    self.emit_postinc_update_value(&mut ops, &mut op_id, addr, ctx, load_addr);

                if matches!(width, HexMemWidth::Double) {
                    // `memd` writes a register PAIR (Rdd): the even register gets
                    // the low 32 bits at the EA, the odd register the high 32 bits
                    // at EA+4. A single 64-bit Load to R(even) would truncate to 32
                    // bits and leave R(odd) stale, so emit a LoadPair (two 32-bit
                    // loads at EA and EA+4) instead.
                    let even = *dst & !1;
                    if staged_update.is_some() {
                        let lo = ctx.alloc_vreg();
                        let hi = ctx.alloc_vreg();
                        push_op!(OpKind::LoadPair {
                            dst1: lo,
                            dst2: hi,
                            addr: smir_addr,
                            width: MemWidth::B4,
                        });
                        self.emit_commit_postinc_update(&mut ops, &mut op_id, addr, staged_update);
                        push_op!(OpKind::Mov {
                            dst: self.hex_reg(even),
                            src: SrcOperand::Reg(lo),
                            width: OpWidth::W32,
                        });
                        push_op!(OpKind::Mov {
                            dst: self.hex_reg(even + 1),
                            src: SrcOperand::Reg(hi),
                            width: OpWidth::W32,
                        });
                    } else {
                        push_op!(OpKind::LoadPair {
                            dst1: self.hex_reg(even),
                            dst2: self.hex_reg(even + 1),
                            addr: smir_addr,
                            width: MemWidth::B4,
                        });
                    }
                } else {
                    if staged_update.is_some() {
                        let loaded = ctx.alloc_vreg();
                        push_op!(OpKind::Load {
                            dst: loaded,
                            addr: smir_addr,
                            width: mem_width,
                            sign: sign_ext,
                        });
                        self.emit_commit_postinc_update(&mut ops, &mut op_id, addr, staged_update);
                        push_op!(OpKind::Mov {
                            dst: self.hex_reg(*dst),
                            src: SrcOperand::Reg(loaded),
                            width: OpWidth::W32,
                        });
                    } else {
                        push_op!(OpKind::Load {
                            dst: self.hex_reg(*dst),
                            addr: smir_addr,
                            width: mem_width,
                            sign: sign_ext,
                        });
                    }
                }
                ControlFlow::Fallthrough
            }

            // Predicated FIFO load: CANCEL on a false predicate (no Ryy write, no
            // base update). The unconditional path below always commits, so reject.
            DecodedInsn::LoadAlign { pred: Some(_), .. } => {
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: "pred_loadalign".to_string(),
                });
            }

            // Shift-and-insert FIFO load (`Ryy = memX_fifo(...)`, loadalign): a
            // read-modify of the register PAIR Ryy. The freshly-loaded (zero-
            // extended) byte/halfword is shifted into the TOP of Ryy while the
            // rest shifts right:
            //   Ryy = (Ryy u>> w) | (zxt(load) << (64-w)),  w = 8 (b) / 16 (h)
            // Composed from a LoadPair-style read of the current Ryy + 64-bit
            // shift/or + write-back. The EA / base-update mirror the regular Load
            // arms (incl. the modifier/circular/bit-reverse + abs-set forms).
            DecodedInsn::LoadAlign {
                dst_pair,
                addr: am,
                width,
                pred: _,
            } => {
                let even = *dst_pair & !1;
                let odd = even + 1;
                let w_bits: u32 = match width {
                    HexMemWidth::Byte => 8,
                    HexMemWidth::Half => 16,
                    _ => {
                        return Err(LiftError::Unsupported {
                            addr,
                            mnemonic: "loadalign_width".to_string(),
                        });
                    }
                };

                // --- effective address (bit-reversed base for `:brev`) ---
                let ea = self
                    .emit_postinc_load_ea(&mut ops, &mut op_id, addr, ctx, am)
                    .unwrap_or_else(|| self.hex_addr(am, ctx));

                // `memX_fifo(Re=##addr)`: write Re BEFORE the access (matches the
                // interp applying the base update, then loading).
                if let AddrMode::AbsSet { areg, addr: abs } = am {
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(*areg),
                        src: SrcOperand::Imm(*abs as i32 as i64),
                        width: OpWidth::W32,
                    });
                }

                let staged_update =
                    self.emit_postinc_update_value(&mut ops, &mut op_id, addr, ctx, am);
                let even_src = match staged_update {
                    Some((base, update)) if base == even => update,
                    _ => self.hex_reg(even),
                };
                let odd_src = match staged_update {
                    Some((base, update)) if base == odd => update,
                    _ => self.hex_reg(odd),
                };

                // --- load (zero-extended) into a temp ---
                let loaded = ctx.alloc_vreg();
                push_op!(OpKind::Load {
                    dst: loaded,
                    addr: ea,
                    width: if w_bits == 8 {
                        MemWidth::B1
                    } else {
                        MemWidth::B2
                    },
                    sign: SignExtend::Zero,
                });

                // --- old64 = even | (odd << 32) ---
                let hi = ctx.alloc_vreg();
                let old64 = ctx.alloc_vreg();
                push_op!(OpKind::Shl {
                    dst: hi,
                    src: odd_src,
                    amount: SrcOperand::Imm(32),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                push_op!(OpKind::Or {
                    dst: old64,
                    src1: even_src,
                    src2: SrcOperand::Reg(hi),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });

                // --- result = (old64 >> w) | (loaded << (64-w)) ---
                let shifted = ctx.alloc_vreg();
                let ins = ctx.alloc_vreg();
                let result = ctx.alloc_vreg();
                push_op!(OpKind::Shr {
                    dst: shifted,
                    src: old64,
                    amount: SrcOperand::Imm(w_bits as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                push_op!(OpKind::Shl {
                    dst: ins,
                    src: loaded,
                    amount: SrcOperand::Imm((64 - w_bits) as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                push_op!(OpKind::Or {
                    dst: result,
                    src1: shifted,
                    src2: SrcOperand::Reg(ins),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });

                // --- write back the pair: even = result[31:0], odd = result[63:32] ---
                self.emit_commit_postinc_update(&mut ops, &mut op_id, addr, staged_update);
                push_op!(OpKind::Mov {
                    dst: self.hex_reg(even),
                    src: SrcOperand::Reg(result),
                    width: OpWidth::W32,
                });
                let odd_tmp = ctx.alloc_vreg();
                push_op!(OpKind::Shr {
                    dst: odd_tmp,
                    src: result,
                    amount: SrcOperand::Imm(32),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                push_op!(OpKind::Mov {
                    dst: self.hex_reg(odd),
                    src: SrcOperand::Reg(odd_tmp),
                    width: OpWidth::W32,
                });

                ControlFlow::Fallthrough
            }
            // Byte-unpack load (`L2_loadb{s,z}w{2,4}` + `_io/_pi/_pr/_pbr/_pci/
            // _pcr/_ap/_ur`): load `count` (2 or 4) contiguous bytes starting at
            // the EA and unpack each byte into a halfword lane — byte `i` (at
            // EA+i) lands in halfword lane `i` (bits `16*i`), SIGN-extended for
            // `membh` (bsw) or ZERO-extended for `memubh` (bzw). `count==2` writes
            // the single 32-bit register `dst` (lanes 0,1); `count==4` writes the
            // register PAIR whose even half is `dst` (even = lanes 0,1, odd =
            // lanes 2,3). Mirrors the interpreter `LoadUnpack` arm exactly.
            //
            // None of these forms are predicated today (the decoder always sets
            // `pred: None`), so reject any predicated form for safety.
            DecodedInsn::LoadUnpack { pred: Some(_), .. } => {
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: "pred_load_unpack".to_string(),
                });
            }
            DecodedInsn::LoadUnpack {
                dst,
                addr: am,
                count,
                sign,
                pred: None,
            } => {
                let count = *count as u32;
                let sign_ext = self.hex_sign(*sign);

                // --- effective address (bit-reversed base for `:brev`) ---
                let ea = self
                    .emit_postinc_load_ea(&mut ops, &mut op_id, addr, ctx, am)
                    .unwrap_or_else(|| self.hex_addr(am, ctx));

                // `memX(Re=##addr)` absolute-set: write Re BEFORE the access, so
                // an Re==dst alias lets the loaded value win (matches the regular
                // Load arm + the interpreter applying the base update first).
                if let AddrMode::AbsSet { areg, addr: abs } = am {
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(*areg),
                        src: SrcOperand::Imm(*abs as i32 as i64),
                        width: OpWidth::W32,
                    });
                }

                let staged_update =
                    self.emit_postinc_update_value(&mut ops, &mut op_id, addr, ctx, am);

                // Accumulate the unpacked halfword lanes into a 64-bit temp.
                // `result |= zxt16(sxt/zxt-byte(load(EA+i))) << (16*i)`.
                let result = ctx.alloc_vreg();
                push_op!(OpKind::Mov {
                    dst: result,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                for i in 0..count {
                    // Load byte i at EA+i, sign/zero-extended to 32 bits.
                    let byte_addr = match &ea {
                        Address::Direct(r) if i > 0 => {
                            let off = ctx.alloc_vreg();
                            push_op!(OpKind::Add {
                                dst: off,
                                src1: *r,
                                src2: SrcOperand::Imm(i as i64),
                                width: OpWidth::W32,
                                flags: FlagUpdate::None,
                            });
                            Address::Direct(off)
                        }
                        Address::Direct(r) => Address::Direct(*r),
                        Address::Absolute(a) => Address::Absolute(*a + i as u64),
                        other => {
                            // BaseOffset / GpRel / BaseIndexScale: fold the +i into
                            // the displacement via a fresh BaseOffset on a computed
                            // base is awkward; instead materialise the EA once.
                            // For the common `_io`/`_ur`/`_gp` modes this branch
                            // adds the lane offset onto the resolved displacement.
                            match other {
                                Address::BaseOffset {
                                    base,
                                    offset,
                                    disp_size,
                                } => Address::BaseOffset {
                                    base: *base,
                                    offset: offset + i as i64,
                                    disp_size: *disp_size,
                                },
                                Address::GpRel { offset } => Address::GpRel {
                                    offset: offset.wrapping_add(i as i32),
                                },
                                Address::BaseIndexScale {
                                    base,
                                    index,
                                    scale,
                                    disp,
                                    disp_size,
                                } => Address::BaseIndexScale {
                                    base: *base,
                                    index: *index,
                                    scale: *scale,
                                    disp: disp + i as i32,
                                    disp_size: *disp_size,
                                },
                                _ => other.clone(),
                            }
                        }
                    };
                    let b = ctx.alloc_vreg();
                    push_op!(OpKind::Load {
                        dst: b,
                        addr: byte_addr,
                        width: MemWidth::B1,
                        sign: sign_ext,
                    });
                    // Keep only the low 16 bits of the (sign/zero-)extended byte
                    // so each lane is a clean halfword.
                    let lane = ctx.alloc_vreg();
                    push_op!(OpKind::And {
                        dst: lane,
                        src1: b,
                        src2: SrcOperand::Imm(0xffff),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let shifted = if i == 0 {
                        lane
                    } else {
                        let s = ctx.alloc_vreg();
                        push_op!(OpKind::Shl {
                            dst: s,
                            src: lane,
                            amount: SrcOperand::Imm((16 * i) as i64),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        s
                    };
                    let acc = ctx.alloc_vreg();
                    push_op!(OpKind::Or {
                        dst: acc,
                        src1: result,
                        src2: SrcOperand::Reg(shifted),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    push_op!(OpKind::Mov {
                        dst: result,
                        src: SrcOperand::Reg(acc),
                        width: OpWidth::W64,
                    });
                }

                // --- write the destination register(s) ---
                self.emit_commit_postinc_update(&mut ops, &mut op_id, addr, staged_update);
                if count == 2 {
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(*dst),
                        src: SrcOperand::Reg(result),
                        width: OpWidth::W32,
                    });
                } else {
                    let even = *dst & !1;
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(even),
                        src: SrcOperand::Reg(result),
                        width: OpWidth::W32,
                    });
                    let hi = ctx.alloc_vreg();
                    push_op!(OpKind::Shr {
                        dst: hi,
                        src: result,
                        amount: SrcOperand::Imm(32),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(even + 1),
                        src: SrcOperand::Reg(hi),
                        width: OpWidth::W32,
                    });
                }

                ControlFlow::Fallthrough
            }

            // Predicated stores CANCEL on a false predicate; new-value (`.new`)
            // stores read a same-packet producer's value (no static src register).
            // The simple Store op below models neither, so reject and let the
            // interpreter handle them.
            // Predicated store (`if (Pu) memX(...) = Rt` / `if (!Pu) ...`, incl.
            // the `.new` predicate forms and the `storerf` high-half store).
            // CANCEL on a false predicate: no memory write, no base post-
            // increment, no fault. Emit `PredStore` (conditional-commit). For
            // `if (!Pu)` the lifter passes an inverted cond. `.new` predicate
            // reads `P{pred}` directly (its producer compare was lifted earlier
            // in the same block).
            //
            // Decoder-confirmed predicated store addr modes: `_io` (Offset),
            // `_pi` (PostIncImm), `_rr` (RegScaled), `_abs` (Abs). No predicated
            // circular/brev/post-inc-reg/GP/abs-set Store forms exist (the
            // predicated new-value circular/brev forms decode to `StoreNew`).
            DecodedInsn::Store {
                src,
                addr: store_addr,
                width,
                pred: Some(pcond),
                src_new,
                high_half,
            } => {
                let cond =
                    self.emit_pred_truth(&mut ops, &mut op_id, addr, ctx, pcond.pred, pcond.sense);
                let smir_addr = self.hex_addr(store_addr, ctx);
                let mem_width = self.hex_mem_width(*width);

                // `src_new` is not produced by the decoder for the Store variant
                // today (predicated new-value stores decode to StoreNew), but
                // honour it for forward-compatibility: resolve the in-packet
                // producer for the .new source register.
                let src_reg = if *src_new {
                    match self.resolve_new_value_src(*src) {
                        Some(r) => r,
                        None => {
                            return Err(LiftError::Unsupported {
                                addr,
                                mnemonic: "pred_store_new_unresolved".to_string(),
                            });
                        }
                    }
                } else {
                    *src
                };

                if matches!(width, HexMemWidth::Double) {
                    // `memd` predicated store writes a register PAIR
                    // conditionally: two PredStore (even at EA, odd at EA+4).
                    let even = src_reg & !1;
                    let ea_hi = self.offset_addr(&smir_addr, 4);
                    push_op!(OpKind::PredStore {
                        src: SrcOperand::Reg(self.hex_reg(even)),
                        cond,
                        addr: smir_addr,
                        width: MemWidth::B4,
                    });
                    push_op!(OpKind::PredStore {
                        src: SrcOperand::Reg(self.hex_reg(even + 1)),
                        cond,
                        addr: ea_hi,
                        width: MemWidth::B4,
                    });
                } else {
                    // `storerf` high-half store: store Rt[31:16]. Shift right by
                    // 16 into a temp first (the shift is pure; gating is on the
                    // PredStore commit).
                    let store_src = if *high_half {
                        let tmp = ctx.alloc_vreg();
                        push_op!(OpKind::Shr {
                            dst: tmp,
                            src: self.hex_reg(src_reg),
                            amount: SrcOperand::Imm(16),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                        tmp
                    } else {
                        self.hex_reg(src_reg)
                    };
                    push_op!(OpKind::PredStore {
                        src: SrcOperand::Reg(store_src),
                        cond,
                        addr: smir_addr,
                        width: mem_width,
                    });
                }

                // Predicated post-increment-immediate: gate the base advance.
                if let AddrMode::PostIncImm { base, offset } = store_addr {
                    let offset = ctx.extend_imm(*offset);
                    self.emit_gated_postinc_imm(
                        &mut ops,
                        &mut op_id,
                        addr,
                        ctx,
                        *base,
                        offset as i64,
                        cond,
                    );
                }
                ControlFlow::Fallthrough
            }

            // Modifier-register / circular / bit-reverse post-increment stores.
            // The store reads the OLD src value and uses the OLD base (bit-
            // reversed for `:brev`) for the EA; the base register is then updated
            // by the M / circular rule (same as the load forms above).
            DecodedInsn::Store {
                src,
                addr:
                    am @ (AddrMode::PostIncReg { .. }
                    | AddrMode::PostIncBrev { .. }
                    | AddrMode::PostIncCircImm { .. }
                    | AddrMode::PostIncCircReg { .. }),
                width,
                pred: _,
                src_new: _,
                high_half,
            } => {
                let base = match am {
                    AddrMode::PostIncReg { base, .. }
                    | AddrMode::PostIncBrev { base, .. }
                    | AddrMode::PostIncCircImm { base, .. }
                    | AddrMode::PostIncCircReg { base, .. } => *base,
                    _ => unreachable!(),
                };
                let base_reg = self.hex_reg(base);
                let ea_reg = if matches!(am, AddrMode::PostIncBrev { .. }) {
                    self.emit_brev(&mut ops, &mut op_id, addr, ctx, base_reg)
                } else {
                    base_reg
                };
                let ea = Address::Direct(ea_reg);
                let mem_width = self.hex_mem_width(*width);
                // storerf high-half store: store Rt[31:16].
                let store_src = if *high_half {
                    let tmp = ctx.alloc_vreg();
                    push_op!(OpKind::Shr {
                        dst: tmp,
                        src: self.hex_reg(*src),
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    tmp
                } else {
                    self.hex_reg(*src)
                };
                if matches!(width, HexMemWidth::Double) {
                    let even = *src & !1;
                    push_op!(OpKind::StorePair {
                        src1: self.hex_reg(even),
                        src2: self.hex_reg(even + 1),
                        addr: ea,
                        width: MemWidth::B4,
                    });
                } else {
                    push_op!(OpKind::Store {
                        src: store_src,
                        addr: ea,
                        width: mem_width,
                    });
                }
                self.emit_mod_postinc(&mut ops, &mut op_id, addr, ctx, base, am);
                ControlFlow::Fallthrough
            }

            DecodedInsn::Store {
                src,
                addr,
                width,
                pred: _,
                src_new: _,
                high_half,
            } => {
                let smir_addr = self.hex_addr(addr, ctx);
                let mem_width = self.hex_mem_width(*width);

                // `storerf` high-half store: the stored halfword is Rt[31:16].
                // Shift the source right by 16 into a temp and store its low 16
                // bits (width is always Half for this form).
                let store_src = if *high_half {
                    let tmp = ctx.alloc_vreg();
                    push_op!(OpKind::Shr {
                        dst: tmp,
                        src: self.hex_reg(*src),
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    tmp
                } else {
                    self.hex_reg(*src)
                };

                if matches!(width, HexMemWidth::Double) {
                    // `memd` stores a register PAIR (Rss): combined = (odd<<32)|even.
                    // A single 64-bit Store of R(even) reads only its 32 bits and
                    // writes the high 4 bytes as zero, so emit a StorePair (two
                    // 32-bit stores: even at EA, odd at EA+4) instead.
                    let even = *src & !1;
                    push_op!(OpKind::StorePair {
                        src1: self.hex_reg(even),
                        src2: self.hex_reg(even + 1),
                        addr: smir_addr,
                        width: MemWidth::B4,
                    });
                } else {
                    push_op!(OpKind::Store {
                        src: store_src,
                        addr: smir_addr,
                        width: mem_width,
                    });
                }

                // Handle post-increment
                if let AddrMode::PostIncImm { base, offset } = addr {
                    let offset = ctx.extend_imm(*offset);
                    push_op!(OpKind::Add {
                        dst: self.hex_reg(*base),
                        src1: self.hex_reg(*base),
                        src2: SrcOperand::Imm(offset as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
                // `memX(Re=##addr)=Rt` absolute-set: write Re with the absolute
                // address. Emit AFTER the store so that if Re == src the store
                // reads the OLD src value (matches the interpreter, which stores
                // self.regs.r[src] before/independently of the base update).
                if let AddrMode::AbsSet { areg, addr: abs } = addr {
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(*areg),
                        src: SrcOperand::Imm(*abs as i32 as i64),
                        width: OpWidth::W32,
                    });
                }
                ControlFlow::Fallthrough
            }

            // Predicated store-immediate (`if (Pv) memX(Rs+#u)=#s6` /
            // `if (!Pv) ...`). CANCEL on a false predicate. Emit `PredStore`
            // with an IMMEDIATE source operand (no temp register needed). Only
            // the `_io` (Offset) addressing mode exists for the predicated
            // store-imm; the extender (if any) is consumed but dropped to match
            // the oracle (see the unconditional StoreImm arm's note).
            DecodedInsn::StoreImm {
                value,
                addr: store_addr,
                width,
                pred: Some(pcond),
            } => {
                let _ext = ctx.take_extended_imm();
                let cond =
                    self.emit_pred_truth(&mut ops, &mut op_id, addr, ctx, pcond.pred, pcond.sense);
                let smir_addr = self.hex_addr(store_addr, ctx);
                let mem_width = self.hex_mem_width(*width);
                push_op!(OpKind::PredStore {
                    src: SrcOperand::Imm(*value as i64),
                    cond,
                    addr: smir_addr,
                    width: mem_width,
                });
                ControlFlow::Fallthrough
            }

            DecodedInsn::StoreImm {
                value,
                addr,
                width,
                pred: _,
            } => {
                // EXTENDER ROUTING: for `S4_storeir{b,h,i}_io` a constant extender
                // (`##big`) applies to the stored VALUE, not the address offset.
                // The default `hex_addr(Offset{..})` path calls `extend_imm` on the
                // OFFSET, which would WRONGLY consume the pending extender into the
                // address. Take the extender here FIRST so the offset stays raw,
                // then route it to the value.
                //
                // NOTE: the rax HexagonVcpu interpreter (the verification oracle)
                // DROPS the store-immediate extender — its decoder calls
                // `store_imm_io` with `immext = None`, so it stores only the
                // sign-extended #s6 (`value`). To stay 0-divergence against the
                // oracle we must match that, so we store `value` unchanged here and
                // do NOT fold the extender into the value. We still consume the
                // pending extender so it cannot leak into the address offset (which
                // is the bug this routing fix prevents). See the structured-output
                // note for the interp-side extender bug (a context/decode fix that
                // is out of scope for the lifter).
                let _ext = ctx.take_extended_imm();
                let smir_addr = self.hex_addr(addr, ctx);
                let mem_width = self.hex_mem_width(*width);
                let tmp = ctx.alloc_vreg();

                push_op!(OpKind::Mov {
                    dst: tmp,
                    src: SrcOperand::Imm(*value as i64),
                    width: OpWidth::W32,
                });
                push_op!(OpKind::Store {
                    src: tmp,
                    addr: smir_addr,
                    width: mem_width,
                });
                ControlFlow::Fallthrough
            }

            // ================================================================
            // Comparisons
            // ================================================================
            DecodedInsn::Cmp {
                pred,
                src1,
                src2,
                kind,
            } => {
                let cond = self.hex_cmp_to_cond(*kind);
                push_op!(OpKind::Cmp {
                    src1: self.hex_reg(*src1),
                    src2: SrcOperand::Reg(self.hex_reg(*src2)),
                    width: OpWidth::W32,
                });
                let truth = ctx.alloc_vreg();
                push_op!(OpKind::SetCC {
                    dst: truth,
                    cond,
                    width: OpWidth::W32,
                });
                self.emit_pred_full(&mut ops, &mut op_id, addr, ctx, *pred, truth);
                ControlFlow::Fallthrough
            }

            DecodedInsn::CmpImm {
                pred,
                src,
                imm,
                kind,
                unsigned: _,
            } => {
                let imm = ctx.extend_imm(*imm);
                let cond = self.hex_cmp_to_cond(*kind);
                push_op!(OpKind::Cmp {
                    src1: self.hex_reg(*src),
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                let truth = ctx.alloc_vreg();
                push_op!(OpKind::SetCC {
                    dst: truth,
                    cond,
                    width: OpWidth::W32,
                });
                self.emit_pred_full(&mut ops, &mut op_id, addr, ctx, *pred, truth);
                ControlFlow::Fallthrough
            }

            // ================================================================
            // Control Flow
            // ================================================================
            DecodedInsn::Jump { offset } => {
                let target = self.pcrel_target(ctx, addr, *offset);
                ControlFlow::Branch { target }
            }

            DecodedInsn::JumpCond {
                offset,
                pred,
                sense,
                pred_new: _,
            } => {
                let target = self.pcrel_target(ctx, addr, *offset);
                let fallthrough = addr + 4;

                // The truth value (low predicate bit) decides the branch; the
                // `cond_vreg` carries it (or its inverse) into a `CondBranchReg`
                // so the interpreter reads the ACTUAL computed predicate (the
                // `CondBranch` mapping in `lift_block` allocates a fresh vreg and
                // never reads this one — `CondBranchReg` threads the real vreg).
                let cond_vreg =
                    self.emit_pred_truth(&mut ops, &mut op_id, addr, ctx, *pred, *sense);

                ControlFlow::CondBranchReg {
                    cond: cond_vreg,
                    taken: target,
                    not_taken: fallthrough,
                }
            }

            DecodedInsn::JumpReg { src } => {
                // Hardware masks the low two bits of the indirect target.
                let masked = self.emit_align4(&mut ops, &mut op_id, addr, ctx, self.hex_reg(*src));
                ControlFlow::IndirectBranch { target: masked }
            }

            DecodedInsn::JumpRegCond { .. }
            | DecodedInsn::Call { .. }
            | DecodedInsn::CallReg { .. } => {
                return self.lift_guarded_transfer(insn, addr, ctx);
            }

            // ================================================================
            // Stack Frame
            // ================================================================
            DecodedInsn::AllocFrame { base, size } => {
                // allocframe(Rs):
                // SP = SP - framesize - 8
                // mem[SP+framesize] = LR:FP
                // FP = SP + framesize
                let sp = self.hex_reg(29);
                let fp = self.hex_reg(30);
                let lr = self.hex_reg(31);

                let total_size = *size + 8;

                // SP = SP - total_size
                push_op!(OpKind::Sub {
                    dst: sp,
                    src1: self.hex_reg(*base),
                    src2: SrcOperand::Imm(total_size as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });

                // Store FP at [SP + size]
                push_op!(OpKind::Store {
                    src: fp,
                    addr: Address::BaseOffset {
                        base: sp,
                        offset: *size as i64,
                        disp_size: DispSize::Auto,
                    },
                    width: MemWidth::B4,
                });

                // Store LR at [SP + size + 4]
                push_op!(OpKind::Store {
                    src: lr,
                    addr: Address::BaseOffset {
                        base: sp,
                        offset: (*size + 4) as i64,
                        disp_size: DispSize::Auto,
                    },
                    width: MemWidth::B4,
                });

                // FP = SP + size
                push_op!(OpKind::Add {
                    dst: fp,
                    src1: sp,
                    src2: SrcOperand::Imm(*size as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });

                ControlFlow::Fallthrough
            }

            DecodedInsn::DeallocFrame { .. } | DecodedInsn::DeallocReturn { .. } => {
                return self.lift_deallocation(insn, addr, ctx);
            }

            DecodedInsn::Trap0 => {
                push_op!(OpKind::Swi { imm: 0 });
                ControlFlow::Syscall
            }

            DecodedInsn::TfrCrR { .. } | DecodedInsn::TfrRrCr { .. } => {
                return self.lift_control_transfer(insn, addr, ctx);
            }

            // Control-register PAIR transfers.
            //
            // `Rdd = Css` (tfrcpp): read the even/odd control-register pair into a
            // GPR pair. `src` is the EVEN control-register number of the pair (the
            // encoding stores the c-reg number directly, e.g. `c7:6` -> src=6).
            // The interpreter (cpu.rs) does
            //   new_r[dst]   = control(src);
            //   new_r[dst+1] = control(src+1);
            // so lift to two Movs reading the SMIR c-reg value regs into the GPRs.
            // Only lift when BOTH halves of the pair are modeled value registers
            // (LC/SA/M/CS/USR/GP) — see `hex_creg_value`. A pair whose half is an
            // unmodeled c-reg (C5 reserved, C10 UGP) or the PC (C9) is rejected.
            DecodedInsn::TfrCrRPair { dst, src } => match self.hex_creg_pair_values(*src) {
                Some((lo, hi)) => {
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(*dst),
                        src: SrcOperand::Reg(lo),
                        width: OpWidth::W32,
                    });
                    push_op!(OpKind::Mov {
                        dst: self.hex_reg(*dst + 1),
                        src: SrcOperand::Reg(hi),
                        width: OpWidth::W32,
                    });
                    ControlFlow::Fallthrough
                }
                None => {
                    return Err(LiftError::Unsupported {
                        addr,
                        mnemonic: "tfrcpp".to_string(),
                    });
                }
            },
            // `Cdd = Rss` (tfrpcp): write a GPR pair into the control-register pair.
            // The interpreter does
            //   set_control(dst,   r[src]);
            //   set_control(dst+1, r[src+1]);
            // Lift to two Movs writing the GPRs into the SMIR c-reg value regs.
            // Same modeled-pair gating as tfrcpp, including the even-pair-base
            // requirement. GP is defensively masked in case a modeled pair ever
            // reaches it, matching set_control(11).
            DecodedInsn::TfrRrCrPair { dst, src } => match self.hex_creg_pair_values(*dst) {
                Some((lo, hi)) => {
                    self.emit_creg_value_write(
                        &mut ops,
                        &mut op_id,
                        addr,
                        ctx,
                        lo,
                        self.hex_reg(*src),
                    );
                    self.emit_creg_value_write(
                        &mut ops,
                        &mut op_id,
                        addr,
                        ctx,
                        hi,
                        self.hex_reg(*src + 1),
                    );
                    ControlFlow::Fallthrough
                }
                None => {
                    return Err(LiftError::Unsupported {
                        addr,
                        mnemonic: "tfrpcp".to_string(),
                    });
                }
            },
            DecodedInsn::DcZero { base } => {
                // `dczeroa(Rs)`: zero the 32-byte cache line at `Rs & !31`.
                // Compute the aligned base address, materialize a zero register,
                // then write 32 zero bytes via four 8-byte StorePairs (each
                // StorePair{B4} stores src1 at EA and src2 at EA+4).
                let aligned = ctx.alloc_vreg();
                push_op!(OpKind::And {
                    dst: aligned,
                    src1: self.hex_reg(*base),
                    src2: SrcOperand::Imm(0xFFFF_FFE0u32 as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let zero = ctx.alloc_vreg();
                push_op!(OpKind::Mov {
                    dst: zero,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                for i in 0..4i64 {
                    push_op!(OpKind::StorePair {
                        src1: zero,
                        src2: zero,
                        addr: Address::BaseOffset {
                            base: aligned,
                            offset: i * 8,
                            disp_size: DispSize::Auto,
                        },
                        width: MemWidth::B4,
                    });
                }
                ControlFlow::Fallthrough
            }

            // ================================================================
            // Loop Setup
            // ================================================================
            DecodedInsn::LoopStartReg { .. } | DecodedInsn::LoopStartImm { .. } => {
                return self.lift_loop_setup(insn, addr, ctx);
            }

            DecodedInsn::ClearCond { dst, pred } => {
                return Ok(self.lift_duplex_clear(*dst, *pred, addr, ctx));
            }

            // New-value store (`memX(...)=Nt8.new`): the stored value is the
            // register produced earlier in THIS packet, selected by `Nt8`. We
            // resolve `Nt8` against the packet's GPR producers (built by
            // `lift_insn` as it lifts the packet in order — the producer was
            // lifted earlier in this same SmirBlock, so its sequential SMIR write
            // already holds the `.new` value). Once resolved we delegate to the
            // ordinary `Store` lift (the SMIR Store just reads that GPR).
            //
            // PREDICATED new-value stores (`if (Pv[.new]) ...`): resolve the
            // .new producer to its source register (via `resolve_new_value_src`,
            // exactly like the unpredicated StoreNew below) and re-decode as a
            // predicated `Store` carrying that register — this routes into the
            // predicated-Store arm above (PredStore, conditional commit, with
            // gated post-increment), covering all the predicated new-value
            // addr modes (`_io`/`_pi`/`_rr`/`_abs`). The `if (p0.new)` predicate
            // reads `P{pred}` directly there (its compare was lifted earlier in
            // the same block).
            DecodedInsn::StoreNew {
                nt,
                addr: am,
                width,
                pred: Some(pcond),
            } => {
                let src = match self.resolve_new_value_src(*nt) {
                    Some(r) => r,
                    None => {
                        return Err(LiftError::Unsupported {
                            addr,
                            mnemonic: "pred_store_new_unresolved".to_string(),
                        });
                    }
                };
                let store = DecodedInsn::Store {
                    src,
                    addr: am.clone(),
                    width: *width,
                    pred: Some(*pcond),
                    src_new: false,
                    high_half: false,
                };
                return self.lift_insn_inner(&store, addr, ctx);
            }
            DecodedInsn::StoreNew {
                nt,
                addr: am,
                width,
                pred: None,
            } => {
                let src = match self.resolve_new_value_src(*nt) {
                    Some(r) => r,
                    None => {
                        // No matching in-packet producer (e.g. a bare new-value
                        // store with no preceding producer — only valid inside a
                        // real packet). Reject rather than store a wrong reg.
                        return Err(LiftError::Unsupported {
                            addr,
                            mnemonic: "store_new_unresolved".to_string(),
                        });
                    }
                };
                let store = DecodedInsn::Store {
                    src,
                    addr: am.clone(),
                    width: *width,
                    pred: None,
                    src_new: false,
                    high_half: false,
                };
                return self.lift_insn_inner(&store, addr, ctx);
            }

            // Load-locked (`Rd=memw_locked(Rs)` / `Rdd=memd_locked(Rs)`): a plain
            // load at `Rs+0` that ALSO arms an LL reservation on the accessed
            // address (consumed by a later store-conditional). Maps to
            // `OpKind::LoadExclusive`, which both loads and marks the FlatMemory
            // exclusive monitor (initially clear, matching the interpreter's
            // `lock_addr = None`). The arming is an invisible side effect here —
            // LL and SC are always separate packets in this harness — but it is the
            // architecturally-correct op. For `memw` the load width is B4 -> Rd; for
            // `memd` (B8) the doubleword value is split into the even/odd GPR pair.
            DecodedInsn::LoadLocked { dst, base, width } => {
                let ea = Address::Direct(self.hex_reg(*base));
                match width {
                    HexMemWidth::Double => {
                        // LoadExclusive (B8) reads the full doubleword AND arms the
                        // monitor at the SC width (B8). Split into even = low 32,
                        // odd = high 32.
                        let val64 = ctx.alloc_vreg();
                        push_op!(OpKind::LoadExclusive {
                            dst: val64,
                            addr: ea,
                            width: MemWidth::B8,
                        });
                        let even = *dst & !1;
                        push_op!(OpKind::Mov {
                            dst: self.hex_reg(even),
                            src: SrcOperand::Reg(val64),
                            width: OpWidth::W32,
                        });
                        let hi = ctx.alloc_vreg();
                        push_op!(OpKind::Shr {
                            dst: hi,
                            src: val64,
                            amount: SrcOperand::Imm(32),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        push_op!(OpKind::Mov {
                            dst: self.hex_reg(even + 1),
                            src: SrcOperand::Reg(hi),
                            width: OpWidth::W32,
                        });
                    }
                    _ => {
                        push_op!(OpKind::LoadExclusive {
                            dst: self.hex_reg(*dst),
                            addr: ea,
                            width: MemWidth::B4,
                        });
                    }
                }
                ControlFlow::Fallthrough
            }

            // Store-conditional / store-release at `Rs+0`. The locked forms
            // (`success_pred = Some(Pd)`) use the exclusive monitor and write the
            // success predicate. Release stores (`success_pred = None`) are plain
            // unconditional stores with no reservation or predicate side effect.
            DecodedInsn::StoreCond {
                src,
                base,
                width,
                success_pred,
            } => {
                let ea = Address::Direct(self.hex_reg(*base));
                // Materialise the value to store. For `memd` combine the even/odd
                // GPR pair into a 64-bit value: `combined = even | (odd << 32)`.
                let store_src = match width {
                    HexMemWidth::Double => {
                        let even = *src & !1;
                        let hi = ctx.alloc_vreg();
                        push_op!(OpKind::Shl {
                            dst: hi,
                            src: self.hex_reg(even + 1),
                            amount: SrcOperand::Imm(32),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        let combined = ctx.alloc_vreg();
                        push_op!(OpKind::Or {
                            dst: combined,
                            src1: self.hex_reg(even),
                            src2: SrcOperand::Reg(hi),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        combined
                    }
                    _ => self.hex_reg(*src),
                };
                let sc_width = if matches!(width, HexMemWidth::Double) {
                    MemWidth::B8
                } else {
                    MemWidth::B4
                };
                if let Some(pd) = success_pred {
                    let status = ctx.alloc_vreg();
                    push_op!(OpKind::StoreExclusive {
                        status,
                        src: store_src,
                        addr: ea,
                        width: sc_width,
                    });
                    // success_truth = status XOR 1  (0 -> 1 success, 1 -> 0 fail)
                    let success_truth = ctx.alloc_vreg();
                    push_op!(OpKind::Xor {
                        dst: success_truth,
                        src1: status,
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    self.emit_pred_full(&mut ops, &mut op_id, addr, ctx, *pd, success_truth);
                } else {
                    push_op!(OpKind::Store {
                        src: store_src,
                        addr: ea,
                        width: sc_width,
                    });
                }
                ControlFlow::Fallthrough
            }

            // Vector byte splice (`Rdd=vspliceb(Rss,Rtt,#u3|Pu)`): the LOW `N` bytes
            // come from Rss and the high `8-N` bytes from Rtt, where `N` is the `#u3`
            // immediate (`ib`) or `Pu & 7` (`rb`). Matches the interpreter's
            //   bits = N*8;  result = (Rtt << bits) | (Rss & ((1<<bits)-1))
            // N is masked to 0..=7 so `bits` is 0..=56 and every shift is < 64
            // (never the shift-by-64 UB boundary). For the `_ib` (immediate) form N
            // is constant: we fold the mask/shift at lift time. For the `_rb`
            // (predicate) form N is runtime (`Pu & 7`), so we compute `bits` and the
            // low mask dynamically. Both write the even/odd GPR pair of Rdd.
            DecodedInsn::Vsplice {
                dst,
                src_low,
                src_high,
                amount,
            } => {
                use crate::isa::hexagon::decode::SpliceAmount;
                let rss_even = *src_low & !1;
                let rtt_even = *src_high & !1;
                let dst_even = *dst & !1;

                // rss64 = R(rss_even) | (R(rss_even+1) << 32)
                let rss64 = self.emit_combine_pair(&mut ops, &mut op_id, addr, ctx, rss_even);
                // rtt64 = R(rtt_even) | (R(rtt_even+1) << 32)
                let rtt64 = self.emit_combine_pair(&mut ops, &mut op_id, addr, ctx, rtt_even);

                let result = ctx.alloc_vreg();
                match amount {
                    SpliceAmount::Imm(v) => {
                        let n = (*v & 0x7) as u32;
                        let bits = n * 8;
                        // low_mask = bits==0 ? 0 : (1<<bits)-1
                        let low_mask: u64 = if bits == 0 { 0 } else { (1u64 << bits) - 1 };
                        // hi = rtt64 << bits
                        let hi = ctx.alloc_vreg();
                        push_op!(OpKind::Shl {
                            dst: hi,
                            src: rtt64,
                            amount: SrcOperand::Imm(bits as i64),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        // lo = rss64 & low_mask
                        let lo = ctx.alloc_vreg();
                        push_op!(OpKind::And {
                            dst: lo,
                            src1: rss64,
                            src2: SrcOperand::Imm(low_mask as i64),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        push_op!(OpKind::Or {
                            dst: result,
                            src1: hi,
                            src2: SrcOperand::Reg(lo),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                    }
                    SpliceAmount::Pred(p) => {
                        // bits = (P{p} & 7) * 8  (runtime, 0..=56)
                        let n = ctx.alloc_vreg();
                        push_op!(OpKind::And {
                            dst: n,
                            src1: self.hex_pred(*p),
                            src2: SrcOperand::Imm(7),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                        let bits = ctx.alloc_vreg();
                        push_op!(OpKind::Shl {
                            dst: bits,
                            src: n,
                            amount: SrcOperand::Imm(3),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                        // low_mask = (1 << bits) - 1  (bits in 0..=56, so 1<<bits is
                        // well-defined; bits==0 -> 1-1 == 0, matching the interp).
                        let one = ctx.alloc_vreg();
                        push_op!(OpKind::Mov {
                            dst: one,
                            src: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                        });
                        let shifted_one = ctx.alloc_vreg();
                        push_op!(OpKind::Shl {
                            dst: shifted_one,
                            src: one,
                            amount: SrcOperand::Reg(bits),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        let low_mask = ctx.alloc_vreg();
                        push_op!(OpKind::Sub {
                            dst: low_mask,
                            src1: shifted_one,
                            src2: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        // hi = rtt64 << bits
                        let hi = ctx.alloc_vreg();
                        push_op!(OpKind::Shl {
                            dst: hi,
                            src: rtt64,
                            amount: SrcOperand::Reg(bits),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        // lo = rss64 & low_mask
                        let lo = ctx.alloc_vreg();
                        push_op!(OpKind::And {
                            dst: lo,
                            src1: rss64,
                            src2: SrcOperand::Reg(low_mask),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        push_op!(OpKind::Or {
                            dst: result,
                            src1: hi,
                            src2: SrcOperand::Reg(lo),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                    }
                }

                // Write back the pair: even = result[31:0], odd = result[63:32].
                push_op!(OpKind::Mov {
                    dst: self.hex_reg(dst_even),
                    src: SrcOperand::Reg(result),
                    width: OpWidth::W32,
                });
                let odd_tmp = ctx.alloc_vreg();
                push_op!(OpKind::Shr {
                    dst: odd_tmp,
                    src: result,
                    amount: SrcOperand::Imm(32),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                push_op!(OpKind::Mov {
                    dst: self.hex_reg(dst_even + 1),
                    src: SrcOperand::Reg(odd_tmp),
                    width: OpWidth::W32,
                });
                ControlFlow::Fallthrough
            }

            // Read-modify-write memops (`memX(Rs+#u) OP= Rt|#imm`): load the
            // current value (zero-extended to 32 bits), apply the op in 32-bit
            // arithmetic, and store the low `width` bytes back. Mirrors the
            // interpreter's load_mem(Unsigned) -> op -> store_mem(width) path.
            DecodedInsn::MemOp {
                base,
                offset,
                width,
                op,
                src,
            } => {
                let mem_width = self.hex_mem_width(*width);
                let ea = Address::BaseOffset {
                    base: self.hex_reg(*base),
                    offset: *offset as i64,
                    disp_size: DispSize::Auto,
                };

                // cur = zxt(mem[ea])
                let cur = ctx.alloc_vreg();
                push_op!(OpKind::Load {
                    dst: cur,
                    addr: ea.clone(),
                    width: mem_width,
                    sign: SignExtend::Zero,
                });

                // The modify operand: a register or a #u5 immediate.
                let src_op = match src {
                    MemOpSrc::Reg(r) => SrcOperand::Reg(self.hex_reg(*r)),
                    MemOpSrc::Imm(v) => SrcOperand::Imm(*v as i64),
                };

                let result = ctx.alloc_vreg();
                match op {
                    MemOpKind::Add => push_op!(OpKind::Add {
                        dst: result,
                        src1: cur,
                        src2: src_op,
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    MemOpKind::Sub => push_op!(OpKind::Sub {
                        dst: result,
                        src1: cur,
                        src2: src_op,
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    MemOpKind::And => push_op!(OpKind::And {
                        dst: result,
                        src1: cur,
                        src2: src_op,
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    MemOpKind::Or => push_op!(OpKind::Or {
                        dst: result,
                        src1: cur,
                        src2: src_op,
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    MemOpKind::SetBit | MemOpKind::ClrBit => {
                        // mask = 1 << (src & 0x1f); SetBit: cur | mask;
                        // ClrBit: cur & ~mask. For a register src the shift amount
                        // must be masked to 5 bits BEFORE the shift (the SMIR Shl
                        // would otherwise zero a >=32 amount, diverging from the
                        // Hexagon `1 << (src & 0x1f)`).
                        let mask = ctx.alloc_vreg();
                        match src {
                            MemOpSrc::Imm(v) => {
                                push_op!(OpKind::Mov {
                                    dst: mask,
                                    src: SrcOperand::Imm(1i64 << (*v & 0x1f)),
                                    width: OpWidth::W32,
                                });
                            }
                            MemOpSrc::Reg(r) => {
                                let amt = ctx.alloc_vreg();
                                push_op!(OpKind::And {
                                    dst: amt,
                                    src1: self.hex_reg(*r),
                                    src2: SrcOperand::Imm(0x1f),
                                    width: OpWidth::W32,
                                    flags: FlagUpdate::None,
                                });
                                push_op!(OpKind::Mov {
                                    dst: mask,
                                    src: SrcOperand::Imm(1),
                                    width: OpWidth::W32,
                                });
                                push_op!(OpKind::Shl {
                                    dst: mask,
                                    src: mask,
                                    amount: SrcOperand::Reg(amt),
                                    width: OpWidth::W32,
                                    flags: FlagUpdate::None,
                                });
                            }
                        }
                        if matches!(op, MemOpKind::SetBit) {
                            push_op!(OpKind::Or {
                                dst: result,
                                src1: cur,
                                src2: SrcOperand::Reg(mask),
                                width: OpWidth::W32,
                                flags: FlagUpdate::None,
                            });
                        } else {
                            push_op!(OpKind::AndNot {
                                dst: result,
                                src1: cur,
                                src2: SrcOperand::Reg(mask),
                                width: OpWidth::W32,
                                flags: FlagUpdate::None,
                            });
                        }
                    }
                }

                push_op!(OpKind::Store {
                    src: result,
                    addr: ea,
                    width: mem_width,
                });
                ControlFlow::Fallthrough
            }
            // A `.tmp` vmem load that feeds a same-packet histogram: this load is
            // the input source for the deferred `VHist` op (recorded in
            // `pending_hist`). Emit the VHist now, splicing in this load's
            // effective address; the load itself is NOT committed (`.tmp`), so it
            // produces no architectural register write.
            DecodedInsn::VLoad {
                base,
                offset,
                aligned,
                commit: false,
                post_inc: None,
                post_inc_mod: None,
                pred: None,
                ..
            } if self.pending_hist.is_some() => {
                let ph = self.pending_hist.take().unwrap();
                let input = Address::BaseOffset {
                    base: self.hex_reg(*base),
                    offset: *offset as i64,
                    disp_size: DispSize::Auto,
                };
                push_op!(OpKind::VHist {
                    input,
                    aligned: *aligned,
                    mask_q: ph.mask_q,
                    use_q: ph.use_q,
                    imm_match: ph.imm_match,
                    sat: ph.sat,
                    kind: ph.kind,
                });
                ControlFlow::Fallthrough
            }
            // HVX vector loads/stores are handled by the interpreter path.
            DecodedInsn::VLoad { .. } | DecodedInsn::VStore { .. } => {
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: "vmem".to_string(),
                });
            }
            // HVX V65 scatter/gather are handled by the interpreter path.
            DecodedInsn::VScatter { .. } | DecodedInsn::VGather { .. } => {
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: "vscatter_gather".to_string(),
                });
            }

            // New-value compound compare-and-branch (`_jumpnv`): `src1` is an
            // `Ns8` producer back-distance, NOT a register, until resolved against
            // the packet's in-flight GPR producers (identical to a new-value
            // store). The producer was lifted earlier in this packet, so resolve
            // `src1` to that GPR and delegate to the regular compare-jump lift
            // with `new_value: false` (the SMIR Cmp then reads the GPR directly).
            // `_jumpnv` forms never write a predicate (`write_pred = None`).
            DecodedInsn::CompoundCmpJump {
                kind,
                src1,
                src2,
                write_pred,
                sense,
                new_value: true,
                offset,
            } => {
                let resolved = match self.resolve_new_value_src(*src1) {
                    Some(r) => r,
                    None => {
                        return Err(LiftError::Unsupported {
                            addr,
                            mnemonic: "compound_cmpjump_nv_unresolved".to_string(),
                        });
                    }
                };
                let resolved_insn = DecodedInsn::CompoundCmpJump {
                    kind: *kind,
                    src1: resolved,
                    src2: *src2,
                    write_pred: *write_pred,
                    sense: *sense,
                    new_value: false,
                    offset: *offset,
                };
                // Delegate with the REAL instruction `addr`: the non-new-value
                // arm computes the branch TARGET relative to the packet start
                // (`self.packet_start_pc`, set for this packet) and the FALL-
                // THROUGH relative to `addr` (the jump ends the packet, so its
                // `addr + 4` is the next-packet address).
                return self.lift_insn_inner(&resolved_insn, addr, ctx);
            }

            // J4 predicate-writing compound compare-and-jump
            // (`J4_<cmp>_<cond>_jump_<hint>`): compute the compare into a fresh
            // truth vreg, write the `.new` predicate (P0/P1), then branch when
            // `result == sense`. The branch cond vreg is the truth value (or its
            // inverse for `f*` forms).
            DecodedInsn::CompoundCmpJump {
                kind,
                src1,
                src2,
                write_pred,
                sense,
                new_value: false,
                offset,
            } => {
                // The packet-start PC is the base even when the branch follows
                // its new-value producer in the packet.
                let target = self.pcrel_target(ctx, addr, *offset);
                let fallthrough = addr + 4;

                // Compute the compare RESULT (1 if the compare holds, else 0) into
                // `result`.
                let result = ctx.alloc_vreg();
                use crate::isa::hexagon::decode::CmpJumpKind;
                match kind {
                    CmpJumpKind::TstBit0 => {
                        // result = (Rs & 1) != 0.
                        let bit = ctx.alloc_vreg();
                        push_op!(OpKind::And {
                            dst: bit,
                            src1: self.hex_reg(*src1),
                            src2: SrcOperand::Imm(1),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                        push_op!(OpKind::Cmp {
                            src1: bit,
                            src2: SrcOperand::Imm(0),
                            width: OpWidth::W32,
                        });
                        push_op!(OpKind::SetCC {
                            dst: result,
                            cond: Condition::Ne,
                            width: OpWidth::W32,
                        });
                    }
                    _ => {
                        let (src2_operand, cond) = match kind {
                            CmpJumpKind::Eq => {
                                (SrcOperand::Reg(self.hex_reg(*src2)), Condition::Eq)
                            }
                            CmpJumpKind::Gt => {
                                (SrcOperand::Reg(self.hex_reg(*src2)), Condition::Sgt)
                            }
                            CmpJumpKind::Gtu => {
                                (SrcOperand::Reg(self.hex_reg(*src2)), Condition::Ugt)
                            }
                            CmpJumpKind::Lt => {
                                (SrcOperand::Reg(self.hex_reg(*src2)), Condition::Slt)
                            }
                            CmpJumpKind::Ltu => {
                                (SrcOperand::Reg(self.hex_reg(*src2)), Condition::Ult)
                            }
                            CmpJumpKind::EqImm(imm) => {
                                (SrcOperand::Imm(*imm as i64), Condition::Eq)
                            }
                            CmpJumpKind::GtImm(imm) => {
                                (SrcOperand::Imm(*imm as i64), Condition::Sgt)
                            }
                            CmpJumpKind::GtuImm(imm) => {
                                (SrcOperand::Imm(*imm as u32 as i64), Condition::Ugt)
                            }
                            CmpJumpKind::EqN1 => (SrcOperand::Imm(-1), Condition::Eq),
                            CmpJumpKind::GtN1 => (SrcOperand::Imm(-1), Condition::Sgt),
                            CmpJumpKind::TstBit0 => unreachable!(),
                        };
                        push_op!(OpKind::Cmp {
                            src1: self.hex_reg(*src1),
                            src2: src2_operand,
                            width: OpWidth::W32,
                        });
                        push_op!(OpKind::SetCC {
                            dst: result,
                            cond,
                            width: OpWidth::W32,
                        });
                    }
                }

                // Predicate-writing `_jump` forms set P0/P1 to the compare result
                // as a FULL predicate byte (0x00/0xff), matching hardware; `result`
                // itself stays 0/1 for the branch-condition test below.
                if let Some(p) = write_pred {
                    self.emit_pred_full(&mut ops, &mut op_id, addr, ctx, *p, result);
                }

                // Branch when `result == sense`. For `f*` (sense=false) invert the
                // truth value into the branch condition vreg.
                let cond_vreg = if *sense {
                    result
                } else {
                    let inv = ctx.alloc_vreg();
                    push_op!(OpKind::Xor {
                        dst: inv,
                        src1: result,
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    inv
                };

                ControlFlow::CondBranchReg {
                    cond: cond_vreg,
                    taken: target,
                    not_taken: fallthrough,
                }
            }

            // `if (cmp.<kind>(Rs,#0)) jump #r13:2`: a DIRECT PC-relative branch
            // conditioned on a register compare against zero. The `jumpr` mnemonic
            // is misleading — the target is `PC + offset`, not a register.
            DecodedInsn::JumpRegZero { src, kind, offset } => {
                let target = self.pcrel_target(ctx, addr, *offset);
                let fallthrough = addr + 4;
                let cond = match kind {
                    CmpKind::Eq => Condition::Eq,
                    CmpKind::Ne => Condition::Ne,
                    CmpKind::Gte => Condition::Sge,
                    CmpKind::Lte => Condition::Sle,
                    other => {
                        return Err(LiftError::Unsupported {
                            addr,
                            mnemonic: format!("jumpr_cmpzero:{other:?}"),
                        });
                    }
                };
                push_op!(OpKind::Cmp {
                    src1: self.hex_reg(*src),
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                let cond_vreg = ctx.alloc_vreg();
                push_op!(OpKind::SetCC {
                    dst: cond_vreg,
                    cond,
                    width: OpWidth::W32,
                });
                ControlFlow::CondBranchReg {
                    cond: cond_vreg,
                    taken: target,
                    not_taken: fallthrough,
                }
            }

            // `Rd = <Rs | #u6> ; jump #r`: write Rd unconditionally, then take the
            // PC-relative branch.
            DecodedInsn::JumpSet { dst, value, offset } => {
                use crate::isa::hexagon::decode::JumpSetSrc;
                let src = match value {
                    JumpSetSrc::Reg(reg) => SrcOperand::Reg(self.hex_reg(*reg)),
                    JumpSetSrc::Imm(imm) => SrcOperand::Imm(*imm as i64),
                };
                push_op!(OpKind::Mov {
                    dst: self.hex_reg(*dst),
                    src,
                    width: OpWidth::W32,
                });
                let target = self.pcrel_target(ctx, addr, *offset);
                ControlFlow::Branch { target }
            }

            // Architectural NOP (`A2_nop`, `J2_pause`, ...): the decoder maps these
            // to `DecodedInsn::Nop`, which the interpreter treats as having NO
            // observable state change beyond advancing PC (see `load_atomic`/the
            // `J2_pause` decode comment: "no observable state change beyond
            // advancing PC"; the `#u8` pause cycle count is timing-only and not
            // architectural state). The PC advance is the block fall-through, so
            // lift to an EMPTY op list with `Fallthrough` — no registers, memory,
            // or predicates are touched.
            DecodedInsn::Nop => ControlFlow::Fallthrough,

            // ================================================================
            // Unknown to the DecodedInsn path — re-decode at the opcode level
            // and dispatch the scalar or HVX instruction by its generated opcode.
            // ================================================================
            DecodedInsn::Unknown(word) => {
                let dop = decode_word(*word).ok_or_else(|| LiftError::Unsupported {
                    addr,
                    mnemonic: format!("unknown: {:#010x}", word),
                })?;
                let extra = self.lift_unknown_op(&dop, addr, ctx, &mut op_id)?;
                ops.extend(extra);
                ControlFlow::Fallthrough
            }
        };

        Ok((ops, control_flow))
    }
}
