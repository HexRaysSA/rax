//! Bidirectional shifts, bit tests and packed extension.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn shifts(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs,
            rt,
            rd_n,
            rx_n,
            rd,
            rx,
            ..
        } = self.regs;
        match op {
            // S2 register-amount BIDIRECTIONAL shifts (single-word & pair)
            // count = sxtn7(Rt) in [-64,63]; negative reverses the direction.
            // kind: 0=asl(arith-left) 1=asr(arith-right) 2=lsl(log-left)
            //       3=lsr(log-right). S2_asl_r_r/asr_r_r/lsr_r_r take the
            // DecodedInsn path; only S2_lsl_r_r (-> Unknown) and the pair/acc
            // forms reach here.
            //
            // Single-word logical-left (the one base reg shift that decodes to
            // Unknown). Width W32, kind 2.
            Opcode::S2_lsl_r_r => {
                self.emit(OpKind::BidirShift {
                    dst: rd,
                    src: SrcOperand::Reg(rs),
                    amount: SrcOperand::Reg(rt),
                    kind: 2,
                    width: OpWidth::W32,
                });
            }

            // Pair (64-bit) register-amount bidirectional shifts.
            Opcode::S2_asl_r_p | Opcode::S2_asr_r_p | Opcode::S2_lsr_r_p | Opcode::S2_lsl_r_p => {
                let kind = match op {
                    Opcode::S2_asl_r_p => 0u8,
                    Opcode::S2_asr_r_p => 1u8,
                    Opcode::S2_lsl_r_p => 2u8,
                    _ => 3u8, // S2_lsr_r_p
                };
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::BidirShift {
                    dst: r,
                    src: SrcOperand::Reg(a),
                    amount: SrcOperand::Reg(rt),
                    kind,
                    width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
            }

            // Single-word register-amount bidirectional shift-accumulate:
            // Rx {+= -= &= |=} bidir_shift(Rs, sxtn7(Rt)).  (No xor form on the
            // single-word side; the pair side has _xor.)
            Opcode::S2_asl_r_r_acc
            | Opcode::S2_asl_r_r_nac
            | Opcode::S2_asl_r_r_and
            | Opcode::S2_asl_r_r_or
            | Opcode::S2_asr_r_r_acc
            | Opcode::S2_asr_r_r_nac
            | Opcode::S2_asr_r_r_and
            | Opcode::S2_asr_r_r_or
            | Opcode::S2_lsr_r_r_acc
            | Opcode::S2_lsr_r_r_nac
            | Opcode::S2_lsr_r_r_and
            | Opcode::S2_lsr_r_r_or
            | Opcode::S2_lsl_r_r_acc
            | Opcode::S2_lsl_r_r_nac
            | Opcode::S2_lsl_r_r_and
            | Opcode::S2_lsl_r_r_or => {
                let kind = match op {
                    Opcode::S2_asl_r_r_acc
                    | Opcode::S2_asl_r_r_nac
                    | Opcode::S2_asl_r_r_and
                    | Opcode::S2_asl_r_r_or => 0u8,
                    Opcode::S2_asr_r_r_acc
                    | Opcode::S2_asr_r_r_nac
                    | Opcode::S2_asr_r_r_and
                    | Opcode::S2_asr_r_r_or => 1u8,
                    Opcode::S2_lsl_r_r_acc
                    | Opcode::S2_lsl_r_r_nac
                    | Opcode::S2_lsl_r_r_and
                    | Opcode::S2_lsl_r_r_or => 2u8,
                    _ => 3u8, // lsr_r_r_*
                };
                let sh = self.ctx.alloc_vreg();
                self.emit(OpKind::BidirShift {
                    dst: sh,
                    src: SrcOperand::Reg(rs),
                    amount: SrcOperand::Reg(rt),
                    kind,
                    width: OpWidth::W32,
                });
                match op {
                    Opcode::S2_asl_r_r_acc
                    | Opcode::S2_asr_r_r_acc
                    | Opcode::S2_lsr_r_r_acc
                    | Opcode::S2_lsl_r_r_acc => self.emit(OpKind::Add {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_r_r_nac
                    | Opcode::S2_asr_r_r_nac
                    | Opcode::S2_lsr_r_r_nac
                    | Opcode::S2_lsl_r_r_nac => self.emit(OpKind::Sub {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_r_r_and
                    | Opcode::S2_asr_r_r_and
                    | Opcode::S2_lsr_r_r_and
                    | Opcode::S2_lsl_r_r_and => self.emit(OpKind::And {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    _ => self.emit(OpKind::Or {
                        dst: rx,
                        src1: rx,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                }
            }

            // Pair register-amount bidirectional shift-accumulate:
            // Rxx {+= -= &= |= ^=} bidir_shift(Rss, sxtn7(Rt)).
            Opcode::S2_asl_r_p_acc
            | Opcode::S2_asl_r_p_nac
            | Opcode::S2_asl_r_p_and
            | Opcode::S2_asl_r_p_or
            | Opcode::S2_asl_r_p_xor
            | Opcode::S2_asr_r_p_acc
            | Opcode::S2_asr_r_p_nac
            | Opcode::S2_asr_r_p_and
            | Opcode::S2_asr_r_p_or
            | Opcode::S2_asr_r_p_xor
            | Opcode::S2_lsr_r_p_acc
            | Opcode::S2_lsr_r_p_nac
            | Opcode::S2_lsr_r_p_and
            | Opcode::S2_lsr_r_p_or
            | Opcode::S2_lsr_r_p_xor
            | Opcode::S2_lsl_r_p_acc
            | Opcode::S2_lsl_r_p_nac
            | Opcode::S2_lsl_r_p_and
            | Opcode::S2_lsl_r_p_or
            | Opcode::S2_lsl_r_p_xor => {
                let kind = match op {
                    Opcode::S2_asl_r_p_acc
                    | Opcode::S2_asl_r_p_nac
                    | Opcode::S2_asl_r_p_and
                    | Opcode::S2_asl_r_p_or
                    | Opcode::S2_asl_r_p_xor => 0u8,
                    Opcode::S2_asr_r_p_acc
                    | Opcode::S2_asr_r_p_nac
                    | Opcode::S2_asr_r_p_and
                    | Opcode::S2_asr_r_p_or
                    | Opcode::S2_asr_r_p_xor => 1u8,
                    Opcode::S2_lsl_r_p_acc
                    | Opcode::S2_lsl_r_p_nac
                    | Opcode::S2_lsl_r_p_and
                    | Opcode::S2_lsl_r_p_or
                    | Opcode::S2_lsl_r_p_xor => 2u8,
                    _ => 3u8, // lsr_r_p_*
                };
                let a = self.read_pair(self.field(b's'));
                let sh = self.ctx.alloc_vreg();
                self.emit(OpKind::BidirShift {
                    dst: sh,
                    src: SrcOperand::Reg(a),
                    amount: SrcOperand::Reg(rt),
                    kind,
                    width: OpWidth::W64,
                });
                let acc = self.read_pair(rx_n);
                let r = self.ctx.alloc_vreg();
                match op {
                    Opcode::S2_asl_r_p_acc
                    | Opcode::S2_asr_r_p_acc
                    | Opcode::S2_lsr_r_p_acc
                    | Opcode::S2_lsl_r_p_acc => self.emit(OpKind::Add {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_r_p_nac
                    | Opcode::S2_asr_r_p_nac
                    | Opcode::S2_lsr_r_p_nac
                    | Opcode::S2_lsl_r_p_nac => self.emit(OpKind::Sub {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_r_p_and
                    | Opcode::S2_asr_r_p_and
                    | Opcode::S2_lsr_r_p_and
                    | Opcode::S2_lsl_r_p_and => self.emit(OpKind::And {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_asl_r_p_or
                    | Opcode::S2_asr_r_p_or
                    | Opcode::S2_lsr_r_p_or
                    | Opcode::S2_lsl_r_p_or => self.emit(OpKind::Or {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                    _ => self.emit(OpKind::Xor {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    }),
                }
                self.write_pair(rx_n, r);
            }

            // S4_lsli: Rd = lsl(#s6, Rt) — logical-left BIDIRECTIONAL shift of an
            // immediate source by sxtn7(Rt). Width W32, kind 2.
            Opcode::S4_lsli => {
                let imm = self.signed_imm(b'i');
                self.emit(OpKind::BidirShift {
                    dst: rd,
                    src: SrcOperand::Imm((imm as u32) as i64),
                    amount: SrcOperand::Reg(rt),
                    kind: 2,
                    width: OpWidth::W32,
                });
            }

            // S2/S6 immediate single-word shifts & rotate
            // (S2_asl_i_r / asr_i_r / lsr_i_r are handled by the DecodedInsn path.)
            Opcode::S6_rol_i_r => {
                let n = self.unsigned_imm(b'i');
                self.emit(OpKind::Rol {
                    dst: rd,
                    src: rs,
                    amount: SrcOperand::Imm(n as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }

            // S2 immediate pair shifts
            Opcode::S2_asl_i_p => {
                let n = self.unsigned_imm(b'i');
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: r,
                    src: a,
                    amount: SrcOperand::Imm(n as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::S2_asr_i_p => {
                let n = self.unsigned_imm(b'i');
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: r,
                    src: a,
                    amount: SrcOperand::Imm(n as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::S2_lsr_i_p => {
                let n = self.unsigned_imm(b'i');
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: r,
                    src: a,
                    amount: SrcOperand::Imm(n as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::S6_rol_i_p => {
                let n = self.unsigned_imm(b'i');
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Rol {
                    dst: r,
                    src: a,
                    amount: SrcOperand::Imm(n as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }

            // S2/S4 bit manipulation
            Opcode::S2_setbit_i => {
                let n = self.unsigned_imm(b'i');
                self.emit(OpKind::Or {
                    dst: rd,
                    src1: rs,
                    src2: SrcOperand::Imm(1i64 << n),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::S2_clrbit_i => {
                let n = self.unsigned_imm(b'i');
                self.emit(OpKind::And {
                    dst: rd,
                    src1: rs,
                    src2: SrcOperand::Imm(!(1i64 << n) & 0xffff_ffff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::S2_togglebit_i => {
                let n = self.unsigned_imm(b'i');
                self.emit(OpKind::Xor {
                    dst: rd,
                    src1: rs,
                    src2: SrcOperand::Imm(1i64 << n),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::S2_tstbit_i => {
                // Pd = (Rs & (1<<n)) != 0
                let n = self.unsigned_imm(b'i');
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rs,
                    src2: SrcOperand::Imm(1i64 << n),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, m, SrcOperand::Imm(0), Condition::Ne);
            }
            Opcode::S4_ntstbit_i => {
                let n = self.unsigned_imm(b'i');
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rs,
                    src2: SrcOperand::Imm(1i64 << n),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, m, SrcOperand::Imm(0), Condition::Eq);
            }
            // extractu: Rd = zero-extend(width, Rs >> offset). width=#u5(i),
            // offset=#U5(I); both unextended. width 0 -> 0.
            Opcode::S2_extractu => {
                let width = self.unsigned_imm(b'i');
                let offset = self.unsigned_imm(b'I');
                let v = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: v,
                    src: rs,
                    amount: SrcOperand::Imm(offset as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let mask: i64 = if width == 0 {
                    0
                } else if width >= 32 {
                    0xffff_ffff
                } else {
                    (1i64 << width) - 1
                };
                self.emit(OpKind::And {
                    dst: rd,
                    src1: v,
                    src2: SrcOperand::Imm(mask),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // S2_insert: Rx = (Rx & ~(mask<<off)) | ((Rs & mask) << off).
            Opcode::S2_insert => {
                let width = self.unsigned_imm(b'i');
                let offset = self.unsigned_imm(b'I');
                let mask: i64 = if width >= 32 {
                    0xffff_ffff
                } else {
                    (1i64 << width) - 1
                };
                // (Rs & mask) << off
                let sm = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sm,
                    src1: rs,
                    src2: SrcOperand::Imm(mask),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let sml = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: sml,
                    src: sm,
                    amount: SrcOperand::Imm(offset as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // Rx & ~(mask<<off)
                let clear: i64 = !((mask << offset) as u32 as i64) & 0xffff_ffff;
                let kept = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: kept,
                    src1: rx,
                    src2: SrcOperand::Imm(clear),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Or {
                    dst: rx,
                    src1: kept,
                    src2: SrcOperand::Reg(sml),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // register-amount set/clear/toggle/test bit
            // bit = fBIDIR_LSHIFTL(1, sxtn7(Rt), 4_8) — a logical-left bidir shift
            // of the constant 1, evaluated in 64-bit (so a count in [32,63] lands
            // the bit in the high word; a negative count yields 0).
            //   S2_setbit_r:    Rd = Rs |  (bit as u32)
            //   S2_clrbit_r:    Rd = Rs & ~(bit as u32)
            //   S2_togglebit_r: Rd = Rs ^  (bit as u32)
            Opcode::S2_setbit_r | Opcode::S2_clrbit_r | Opcode::S2_togglebit_r => {
                let bit = self.ctx.alloc_vreg();
                self.emit(OpKind::BidirShift {
                    dst: bit,
                    src: SrcOperand::Imm(1),
                    amount: SrcOperand::Reg(rt),
                    kind: 2,
                    width: OpWidth::W64,
                });
                match op {
                    Opcode::S2_setbit_r => self.emit(OpKind::Or {
                        dst: rd,
                        src1: rs,
                        src2: SrcOperand::Reg(bit),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    Opcode::S2_togglebit_r => self.emit(OpKind::Xor {
                        dst: rd,
                        src1: rs,
                        src2: SrcOperand::Reg(bit),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    }),
                    // clrbit: Rd = Rs & ~bit  (compute ~bit in W32, then AND).
                    _ => {
                        let nbit = self.ctx.alloc_vreg();
                        self.emit(OpKind::Not {
                            dst: nbit,
                            src: bit,
                            width: OpWidth::W32,
                        });
                        self.emit(OpKind::And {
                            dst: rd,
                            src1: rs,
                            src2: SrcOperand::Reg(nbit),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                }
            }
            // Pd = (fCAST4_8u(Rs) & bit) != 0  (AND done in 64-bit, so a high-word
            // bit never matches the zero-extended 32-bit Rs).  S4_ntstbit_r is the
            // logical negation.
            Opcode::S2_tstbit_r | Opcode::S4_ntstbit_r => {
                let bit = self.ctx.alloc_vreg();
                self.emit(OpKind::BidirShift {
                    dst: bit,
                    src: SrcOperand::Imm(1),
                    amount: SrcOperand::Reg(rt),
                    kind: 2,
                    width: OpWidth::W64,
                });
                // rsz = Rs zero-extended to 64 bits, then m = rsz & bit (W64).
                let rsz = self.ctx.alloc_vreg();
                self.emit(OpKind::ZeroExtend {
                    dst: rsz,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let m = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: m,
                    src1: rsz,
                    src2: SrcOperand::Reg(bit),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let cond = if op == Opcode::S2_tstbit_r {
                    Condition::Ne
                } else {
                    Condition::Eq
                };
                self.emit(OpKind::Cmp {
                    src1: m,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                let truth = self.ctx.alloc_vreg();
                self.emit(OpKind::SetCC {
                    dst: truth,
                    cond,
                    width: OpWidth::W64,
                });
                self.pred_full(rd_n, truth);
            }
            // clb/cl0/cl1/ct0/ct1 — bit counts. SMIR Clz/Ctz over 32-bit.
            Opcode::S2_cl0 => {
                // count leading zeros of Rs
                self.emit(OpKind::Clz {
                    dst: rd,
                    src: rs,
                    width: OpWidth::W32,
                });
            }
            Opcode::S2_cl1 => {
                // count leading ones = clz(~Rs)
                let n = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: n,
                    src: rs,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Clz {
                    dst: rd,
                    src: n,
                    width: OpWidth::W32,
                });
            }
            Opcode::S2_ct0 => {
                // count trailing zeros of Rs (Ctz returns width when 0; sem does
                // cl1(brev(~Rs)) which for Rs==0 gives 32 — matches Ctz of 0).
                self.emit(OpKind::Ctz {
                    dst: rd,
                    src: rs,
                    width: OpWidth::W32,
                });
            }
            Opcode::S2_ct1 => {
                // count trailing ones = ctz(~Rs)
                let n = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: n,
                    src: rs,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Ctz {
                    dst: rd,
                    src: n,
                    width: OpWidth::W32,
                });
            }
            Opcode::S2_brev => {
                self.emit(OpKind::Rbit {
                    dst: rd,
                    src: rs,
                    width: OpWidth::W32,
                });
            }
            Opcode::S2_vsplatrb => {
                // Rd = (Rs & 0xff) replicated into 4 bytes.
                let b = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: b,
                    src1: rs,
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // multiply by 0x01010101
                self.emit(OpKind::MulU {
                    dst_lo: rd,
                    dst_hi: None,
                    src1: b,
                    src2: SrcOperand::Imm(0x0101_0101),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rdd = (Rs & 0xffff) replicated into 4 halfwords of a pair.
            Opcode::S2_vsplatrh => {
                let h = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: h,
                    src1: rs,
                    src2: SrcOperand::Imm(0xffff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let hz = self.ctx.alloc_vreg();
                self.emit(OpKind::ZeroExtend {
                    dst: hz,
                    src: h,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let r = self.ctx.alloc_vreg();
                // 0x0001_0001_0001_0001 splats the halfword into all 4 lanes.
                self.emit(OpKind::MulU {
                    dst_lo: r,
                    dst_hi: None,
                    src1: hz,
                    src2: SrcOperand::Imm(0x0001_0001_0001_0001),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }

            // S2 vector (within-GPR SIMD) sign/zero extend, truncate/pack,
            // and shuffle. Pure permutation/extend ops over 32-bit GPRs and
            // 64-bit GPR pairs — composed from 64-bit shift/mask/or. Lane
            // order mirrors sem/shift_ext.rs EXACTLY (byte/half lane i lives
            // at bits 8*i / 16*i). No USR/saturation side effects.

            // Rdd: sign/zero-extend each of the 4 bytes of Rs into a halfword
            // lane. lane i (bits 16*i) = {s,z}xt(byte i of Rs).
            Opcode::S2_vsxtbh | Opcode::S2_vzxtbh => {
                let signed = matches!(op, Opcode::S2_vsxtbh);
                let mut acc = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: acc,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                for i in 0..4u32 {
                    // byte i -> low 8 bits of a temp.
                    let b = self.ctx.alloc_vreg();
                    if i == 0 {
                        self.emit(OpKind::And {
                            dst: b,
                            src1: rs,
                            src2: SrcOperand::Imm(0xff),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    } else {
                        let sh = self.ctx.alloc_vreg();
                        self.emit(OpKind::Shr {
                            dst: sh,
                            src: rs,
                            amount: SrcOperand::Imm((8 * i) as i64),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                        self.emit(OpKind::And {
                            dst: b,
                            src1: sh,
                            src2: SrcOperand::Imm(0xff),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                    }
                    // Extend the byte to a 16-bit halfword value.
                    let half = self.ctx.alloc_vreg();
                    if signed {
                        self.emit(OpKind::SignExtend {
                            dst: half,
                            src: b,
                            from_width: OpWidth::W8,
                            to_width: OpWidth::W32,
                        });
                    } else {
                        // already zero in [8..32) from the mask above.
                        self.emit(OpKind::Mov {
                            dst: half,
                            src: SrcOperand::Reg(b),
                            width: OpWidth::W32,
                        });
                    }
                    // mask to 16 bits, widen to 64, shift into lane i, OR in.
                    let h16 = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: h16,
                        src1: half,
                        src2: SrcOperand::Imm(0xffff),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let placed = if i == 0 {
                        h16
                    } else {
                        let p = self.ctx.alloc_vreg();
                        self.emit(OpKind::Shl {
                            dst: p,
                            src: h16,
                            amount: SrcOperand::Imm((16 * i) as i64),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        p
                    };
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Or {
                        dst: next,
                        src1: acc,
                        src2: SrcOperand::Reg(placed),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    acc = next;
                }
                self.write_pair(rd_n, acc);
            }

            // Rdd: sign/zero-extend each of the 2 halfwords of Rs into a word
            // lane. lane i (bits 32*i) = {s,z}xt(half i of Rs).
            Opcode::S2_vsxthw | Opcode::S2_vzxthw => {
                let signed = matches!(op, Opcode::S2_vsxthw);
                // low half -> word 0
                let lo = self.ctx.alloc_vreg();
                if signed {
                    self.emit(OpKind::SignExtend {
                        dst: lo,
                        src: rs,
                        from_width: OpWidth::W16,
                        to_width: OpWidth::W32,
                    });
                } else {
                    self.emit(OpKind::And {
                        dst: lo,
                        src1: rs,
                        src2: SrcOperand::Imm(0xffff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
                // high half -> word 1
                let hsh = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: hsh,
                    src: rs,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let hi = self.ctx.alloc_vreg();
                if signed {
                    self.emit(OpKind::SignExtend {
                        dst: hi,
                        src: hsh,
                        from_width: OpWidth::W16,
                        to_width: OpWidth::W32,
                    });
                } else {
                    self.emit(OpKind::And {
                        dst: hi,
                        src1: hsh,
                        src2: SrcOperand::Imm(0xffff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
                self.write_pair(rd_n, lo); // lo into even
                // odd register gets the high word directly.
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg((rd_n & !1) + 1),
                    src: SrcOperand::Reg(hi),
                    width: OpWidth::W32,
                });
            }

            // Rd: pack the even (vtrunehb) or odd (vtrunohb) byte of each of the
            // 4 halfwords of the pair Rss into the 4 bytes of Rd.
            Opcode::S2_vtrunehb | Opcode::S2_vtrunohb => {
                let odd = matches!(op, Opcode::S2_vtrunohb);
                let src = self.read_pair(self.field(b's'));
                let mut acc = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: acc,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                for i in 0..4u32 {
                    // byte index in the 8-byte pair: 2*i (even) or 2*i+1 (odd).
                    let bidx = 2 * i + if odd { 1 } else { 0 };
                    let sh = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: sh,
                        src: src,
                        amount: SrcOperand::Imm((8 * bidx) as i64),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let b = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: b,
                        src1: sh,
                        src2: SrcOperand::Imm(0xff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let placed = if i == 0 {
                        b
                    } else {
                        let p = self.ctx.alloc_vreg();
                        self.emit(OpKind::Shl {
                            dst: p,
                            src: b,
                            amount: SrcOperand::Imm((8 * i) as i64),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                        p
                    };
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Or {
                        dst: next,
                        src1: acc,
                        src2: SrcOperand::Reg(placed),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    acc = next;
                }
                self.emit(OpKind::Mov {
                    dst: rd,
                    src: SrcOperand::Reg(acc),
                    width: OpWidth::W32,
                });
            }

            // Two-source pair shuffles / truncate-pack. Each output lane copies
            // one source lane (no arithmetic), so build the 64-bit result by
            // extracting `(src >> 8*srcbyte) & lanemask` and OR-ing it into the
            // accumulator at `8*dstbyte`. `plan` lists (dst_byte, which_src,
            // src_byte, lane_bytes) tuples. `which_src`: 0=Rss(s), 1=Rtt(t).
            Opcode::S2_vtrunewh
            | Opcode::S2_vtrunowh
            | Opcode::S2_shuffeb
            | Opcode::S2_shuffob
            | Opcode::S2_shuffeh
            | Opcode::S2_shuffoh => {
                let rss = self.read_pair(self.field(b's'));
                let rtt = self.read_pair(self.field(b't'));
                // (dst_byte_offset, src(0=ss,1=tt), src_byte_offset, lane_bytes)
                let plan: &[(u32, u8, u32, u32)] = match op {
                    // vtrunewh: halves [tt0, tt2, ss0, ss2] -> lanes 0..3.
                    Opcode::S2_vtrunewh => {
                        &[(0, 1, 0, 2), (2, 1, 4, 2), (4, 0, 0, 2), (6, 0, 4, 2)]
                    }
                    // vtrunowh: halves [tt1, tt3, ss1, ss3] -> lanes 0..3.
                    Opcode::S2_vtrunowh => {
                        &[(0, 1, 2, 2), (2, 1, 6, 2), (4, 0, 2, 2), (6, 0, 6, 2)]
                    }
                    // shuffeb: dst byte 2i = tt[2i], 2i+1 = ss[2i].
                    Opcode::S2_shuffeb => &[
                        (0, 1, 0, 1),
                        (1, 0, 0, 1),
                        (2, 1, 2, 1),
                        (3, 0, 2, 1),
                        (4, 1, 4, 1),
                        (5, 0, 4, 1),
                        (6, 1, 6, 1),
                        (7, 0, 6, 1),
                    ],
                    // shuffob: dst byte 2i = ss[2i+1], 2i+1 = tt[2i+1].
                    Opcode::S2_shuffob => &[
                        (0, 0, 1, 1),
                        (1, 1, 1, 1),
                        (2, 0, 3, 1),
                        (3, 1, 3, 1),
                        (4, 0, 5, 1),
                        (5, 1, 5, 1),
                        (6, 0, 7, 1),
                        (7, 1, 7, 1),
                    ],
                    // shuffeh: half lane 2i = tt[2i], 2i+1 = ss[2i] (bytes).
                    Opcode::S2_shuffeh => &[(0, 1, 0, 2), (2, 0, 0, 2), (4, 1, 4, 2), (6, 0, 4, 2)],
                    // shuffoh: half lane 2i = ss[2i+1], 2i+1 = tt[2i+1].
                    Opcode::S2_shuffoh => &[(0, 0, 2, 2), (2, 1, 2, 2), (4, 0, 6, 2), (6, 1, 6, 2)],
                    _ => unreachable!(),
                };
                let mut acc = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: acc,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                for &(dst_b, which, src_b, lane_bytes) in plan {
                    let src = if which == 0 { rss } else { rtt };
                    let mask: i64 = if lane_bytes == 1 { 0xff } else { 0xffff };
                    let sh = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: sh,
                        src,
                        amount: SrcOperand::Imm((8 * src_b) as i64),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let m = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: m,
                        src1: sh,
                        src2: SrcOperand::Imm(mask),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let placed = if dst_b == 0 {
                        m
                    } else {
                        let p = self.ctx.alloc_vreg();
                        self.emit(OpKind::Shl {
                            dst: p,
                            src: m,
                            amount: SrcOperand::Imm((8 * dst_b) as i64),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        p
                    };
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Or {
                        dst: next,
                        src1: acc,
                        src2: SrcOperand::Reg(placed),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    acc = next;
                }
                self.write_pair(rd_n, acc);
            }

            // S2_valignib: Rdd = (Rss u>> sh*8) | (Rtt << (8-sh)*8), sh = #u3.
            // `sh` is a compile-time immediate, so handle the sh==0 boundary
            // (where the interp's `Rtt << 64` yields 0, i.e. result == Rss)
            // explicitly to avoid any shift-by-64 ambiguity. For sh in 1..8 the
            // two shift amounts are < 64.
            Opcode::S2_valignib => {
                let sh = (self.unsigned_imm(b'i') & 0x7) as i64;
                let rss = self.read_pair(self.field(b's'));
                if sh == 0 {
                    self.write_pair(rd_n, rss);
                } else {
                    let rtt = self.read_pair(self.field(b't'));
                    let lo = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: lo,
                        src: rss,
                        amount: SrcOperand::Imm(sh * 8),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let hi = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: hi,
                        src: rtt,
                        amount: SrcOperand::Imm((8 - sh) * 8),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let r = self.ctx.alloc_vreg();
                    self.emit(OpKind::Or {
                        dst: r,
                        src1: lo,
                        src2: SrcOperand::Reg(hi),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    self.write_pair(rd_n, r);
                }
            }

            _ => return false,
        }
        true
    }
}
