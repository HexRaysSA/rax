//! Narrow comparisons, predicate logic, align and halfword placement.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn comparison(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs,
            rt,
            rd_n,
            rd,
            rx,
            ..
        } = self.regs;
        match op {
            // Compare the low byte or halfword and expand the result to a predicate byte.
            // Signed forms sign-extend the low lane first.
            Opcode::A4_cmpbeq => {
                let sm = self.ctx.alloc_vreg();
                let tm = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sm,
                    src1: rs,
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::And {
                    dst: tm,
                    src1: rt,
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, sm, SrcOperand::Reg(tm), Condition::Eq);
            }
            Opcode::A4_cmpbeqi => {
                let imm = self.unsigned_imm(b'i');
                let sm = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sm,
                    src1: rs,
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, sm, SrcOperand::Imm(imm as i64), Condition::Eq);
            }
            Opcode::A4_cmpbgt => {
                let ss = self.ctx.alloc_vreg();
                let ts = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: ss,
                    src: rs,
                    from_width: OpWidth::W8,
                    to_width: OpWidth::W32,
                });
                self.emit(OpKind::SignExtend {
                    dst: ts,
                    src: rt,
                    from_width: OpWidth::W8,
                    to_width: OpWidth::W32,
                });
                self.cmp_set_pred(rd_n, ss, SrcOperand::Reg(ts), Condition::Sgt);
            }
            Opcode::A4_cmpbgti => {
                let imm = self.signed_imm(b'i');
                let ss = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: ss,
                    src: rs,
                    from_width: OpWidth::W8,
                    to_width: OpWidth::W32,
                });
                self.cmp_set_pred(rd_n, ss, SrcOperand::Imm(imm as i64), Condition::Sgt);
            }
            Opcode::A4_cmpbgtu => {
                let sm = self.ctx.alloc_vreg();
                let tm = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sm,
                    src1: rs,
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::And {
                    dst: tm,
                    src1: rt,
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, sm, SrcOperand::Reg(tm), Condition::Ugt);
            }
            Opcode::A4_cmpbgtui => {
                let imm = self.unsigned_imm(b'i');
                let sm = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sm,
                    src1: rs,
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, sm, SrcOperand::Imm(imm as i64), Condition::Ugt);
            }
            Opcode::A4_cmpheq => {
                let sm = self.ctx.alloc_vreg();
                let tm = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sm,
                    src1: rs,
                    src2: SrcOperand::Imm(0xffff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::And {
                    dst: tm,
                    src1: rt,
                    src2: SrcOperand::Imm(0xffff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, sm, SrcOperand::Reg(tm), Condition::Eq);
            }
            Opcode::A4_cmpheqi => {
                // imm is signed #s8; sem compares sign-extended low half == imm.
                let imm = self.signed_imm(b'i');
                let ss = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: ss,
                    src: rs,
                    from_width: OpWidth::W16,
                    to_width: OpWidth::W32,
                });
                self.cmp_set_pred(rd_n, ss, SrcOperand::Imm(imm as i64), Condition::Eq);
            }
            Opcode::A4_cmphgt => {
                let ss = self.ctx.alloc_vreg();
                let ts = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: ss,
                    src: rs,
                    from_width: OpWidth::W16,
                    to_width: OpWidth::W32,
                });
                self.emit(OpKind::SignExtend {
                    dst: ts,
                    src: rt,
                    from_width: OpWidth::W16,
                    to_width: OpWidth::W32,
                });
                self.cmp_set_pred(rd_n, ss, SrcOperand::Reg(ts), Condition::Sgt);
            }
            Opcode::A4_cmphgti => {
                let imm = self.signed_imm(b'i');
                let ss = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: ss,
                    src: rs,
                    from_width: OpWidth::W16,
                    to_width: OpWidth::W32,
                });
                self.cmp_set_pred(rd_n, ss, SrcOperand::Imm(imm as i64), Condition::Sgt);
            }
            Opcode::A4_cmphgtu => {
                let sm = self.ctx.alloc_vreg();
                let tm = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sm,
                    src1: rs,
                    src2: SrcOperand::Imm(0xffff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::And {
                    dst: tm,
                    src1: rt,
                    src2: SrcOperand::Imm(0xffff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, sm, SrcOperand::Reg(tm), Condition::Ugt);
            }
            Opcode::A4_cmphgtui => {
                let imm = self.unsigned_imm(b'i');
                let sm = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sm,
                    src1: rs,
                    src2: SrcOperand::Imm(0xffff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.cmp_set_pred(rd_n, sm, SrcOperand::Imm(imm as i64), Condition::Ugt);
            }

            // A4_modwrapu: unsigned modulo wrap.
            //   if (Rs as i32) < 0   -> Rs + Rt
            //   else if Rs >= Rt     -> Rs - Rt
            //   else                 -> Rs
            Opcode::A4_modwrapu => {
                let add = self.ctx.alloc_vreg();
                let sub = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: add,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Sub {
                    dst: sub,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // ge = (Rs >=u Rt) ? sub : Rs
                let cge = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: cge,
                    cond: Condition::Uge,
                    width: OpWidth::W32,
                });
                let ge_sel = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: ge_sel,
                    cond: cge,
                    src_true: sub,
                    src_false: rs,
                    width: OpWidth::W32,
                });
                // neg = (Rs as i32) < 0
                let cneg = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: rs,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: cneg,
                    cond: Condition::Slt,
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Select {
                    dst: rd,
                    cond: cneg,
                    src_true: add,
                    src_false: ge_sel,
                    width: OpWidth::W32,
                });
            }

            // C4 compound predicate logic (operate on 0/1 predicate truth)
            // The SMIR predicate holds only 0/1, so model `~Pu` on the LSB as
            // `Pu ^ 1` (a full bitwise NOT would set high bits that read back
            // truthy). All terms are 0/1, so AND/OR keep the result in {0,1}.
            Opcode::C4_and_and
            | Opcode::C4_and_or
            | Opcode::C4_or_and
            | Opcode::C4_or_or
            | Opcode::C4_and_andn
            | Opcode::C4_and_orn
            | Opcode::C4_or_andn
            | Opcode::C4_or_orn => {
                let ps = self.lifter.hex_pred(self.field(b's'));
                let pt = self.lifter.hex_pred(self.field(b't'));
                let pu = self.lifter.hex_pred(self.field(b'u'));
                let pd = self.lifter.hex_pred(rd_n);
                // pu_eff = (andn/orn) ? (Pu ^ 0xff) : Pu  (8-bit bitwise NOT)
                let neg = matches!(
                    op,
                    Opcode::C4_and_andn
                        | Opcode::C4_and_orn
                        | Opcode::C4_or_andn
                        | Opcode::C4_or_orn
                );
                let pu_eff = if neg {
                    let n = self.ctx.alloc_vreg();
                    self.emit(OpKind::Xor {
                        dst: n,
                        src1: pu,
                        src2: SrcOperand::Imm(0xff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    n
                } else {
                    pu
                };
                // inner = Pt OP2 Pu_eff, where OP2 is AND for *_and/*_andn,
                //                                    OR  for *_or/*_orn.
                let inner = self.ctx.alloc_vreg();
                let inner_and = matches!(
                    op,
                    Opcode::C4_and_and
                        | Opcode::C4_or_and
                        | Opcode::C4_and_andn
                        | Opcode::C4_or_andn
                );
                if inner_and {
                    self.emit(OpKind::And {
                        dst: inner,
                        src1: pt,
                        src2: SrcOperand::Reg(pu_eff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::Or {
                        dst: inner,
                        src1: pt,
                        src2: SrcOperand::Reg(pu_eff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
                // Pd = Ps OP inner, OP is AND for and_*, OR for or_*.
                let outer_and = matches!(
                    op,
                    Opcode::C4_and_and
                        | Opcode::C4_and_or
                        | Opcode::C4_and_andn
                        | Opcode::C4_and_orn
                );
                if outer_and {
                    self.emit(OpKind::And {
                        dst: pd,
                        src1: ps,
                        src2: SrcOperand::Reg(inner),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::Or {
                        dst: pd,
                        src1: ps,
                        src2: SrcOperand::Reg(inner),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
            }
            // C2_any8: Pd = f8BITSOF(Ps != 0). Tests the FULL predicate byte:
            // 0xff if any bit of Ps is set, else 0x00.
            Opcode::C2_any8 => {
                self.emit(OpKind::Cmp {
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                let truth = self.ctx.alloc_vreg();
                self.emit(OpKind::SetCC {
                    dst: truth,
                    cond: Condition::Ne,
                    width: OpWidth::W32,
                });
                self.pred_full(rd_n, truth);
            }
            // C2_all8: Pd = f8BITSOF(Ps == 0xff). Tests the FULL predicate byte:
            // 0xff iff every bit of Ps is set, else 0x00.
            Opcode::C2_all8 => {
                self.emit(OpKind::Cmp {
                    src1: self.lifter.hex_pred(self.field(b's')),
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                });
                let truth = self.ctx.alloc_vreg();
                self.emit(OpKind::SetCC {
                    dst: truth,
                    cond: Condition::Eq,
                    width: OpWidth::W32,
                });
                self.pred_full(rd_n, truth);
            }

            // C4_fastcorner9[_not]: 9-consecutive-set-bits detector
            // half = ((Ps<<8)|Pt) & 0xffff; tmp = half | (half<<16); then 8 rounds
            // of `tmp &= tmp>>1`; Pd = f8BITSOF(tmp != 0) (_not inverts the truth).
            Opcode::C4_fastcorner9 | Opcode::C4_fastcorner9_not => {
                let ps = self.lifter.hex_pred(self.field(b's'));
                let pt = self.lifter.hex_pred(self.field(b't'));
                // half = (Ps << 8) | Pt   (both already byte-valued)
                let psh = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: psh,
                    src: ps,
                    amount: SrcOperand::Imm(8),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let half = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: half,
                    src1: psh,
                    src2: SrcOperand::Reg(pt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // tmp = half | (half << 16)
                let hsh = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: hsh,
                    src: half,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let mut tmp = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: tmp,
                    src1: half,
                    src2: SrcOperand::Reg(hsh),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // for i in 1..9: tmp &= tmp >> 1   (8 AND-fold rounds)
                for _ in 1..9 {
                    let sh = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: sh,
                        src: tmp,
                        amount: SrcOperand::Imm(1),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: next,
                        src1: tmp,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    tmp = next;
                }
                // truth = (tmp != 0), inverted for the _not form.
                let truth = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: tmp,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                let cond = if op == Opcode::C4_fastcorner9_not {
                    Condition::Eq
                } else {
                    Condition::Ne
                };
                self.emit(OpKind::SetCC {
                    dst: truth,
                    cond,
                    width: OpWidth::W32,
                });
                self.pred_full(rd_n, truth);
            }

            // S2_valignrb: byte-align two pairs by Pu&7
            // pu = Pu & 7; Rdd = (Rss >> pu*8) | (Rtt << (8-pu)*8). The high shift
            // is (8-pu)*8 which is 64 when pu==0 (-> 0), so select that case.
            Opcode::S2_valignrb => {
                let pu_raw = self.lifter.hex_pred(self.field(b'u'));
                let ss = self.read_pair(self.field(b's'));
                let tt = self.read_pair(self.field(b't'));
                // pu = (Pu & 7); shift_lo = pu * 8.
                let pu = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: pu,
                    src1: pu_raw,
                    src2: SrcOperand::Imm(7),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let sh_lo = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: sh_lo,
                    src: pu,
                    amount: SrcOperand::Imm(3),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // low = Rss >> sh_lo  (sh_lo in 0..56, always < 64).
                let low = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: low,
                    src: ss,
                    amount: SrcOperand::Reg(sh_lo),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                // sh_hi = (8 - pu) * 8 = 64 - sh_lo. When pu==0 this is 64 -> 0.
                let c64 = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: c64,
                    src: SrcOperand::Imm(64),
                    width: OpWidth::W32,
                });
                let sh_hi = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: sh_hi,
                    src1: c64,
                    src2: SrcOperand::Reg(sh_lo),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // high_shifted = Rtt << sh_hi (only valid when pu != 0; else 0).
                let high_sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: high_sh,
                    src: tt,
                    amount: SrcOperand::Reg(sh_hi),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                // pu_nz = (pu != 0); high = pu_nz ? high_sh : 0.
                let pu_nz = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: pu,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::SetCC {
                    dst: pu_nz,
                    cond: Condition::Ne,
                    width: OpWidth::W32,
                });
                let zero = self.w64_zero();
                let high = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: high,
                    cond: pu_nz,
                    src_true: high_sh,
                    src_false: zero,
                    width: OpWidth::W64,
                });
                let res = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: res,
                    src1: low,
                    src2: SrcOperand::Reg(high),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, res);
            }

            // WAVE: remaining tractable scalar register ops (no mem/CF).

            // 32/64-bit absolute value (no saturation)
            // A2_abs:  Rd  = |(i32)Rs|              (wrapping_abs)
            // A2_absp: Rdd = |(i64)Rss|             (wrapping_abs)
            // abs(x) = (x < 0) ? -x : x; composed as Neg into a temp then
            // Select on the sign of x (Cmp x,0 -> SetCC Lt -> Select).
            Opcode::A2_abs | Opcode::A2_absp => {
                let w = if op == Opcode::A2_absp {
                    OpWidth::W64
                } else {
                    OpWidth::W32
                };
                let x = if op == Opcode::A2_absp {
                    self.read_pair(self.field(b's'))
                } else {
                    rs
                };
                let neg = self.ctx.alloc_vreg();
                self.emit(OpKind::Neg {
                    dst: neg,
                    src: x,
                    width: w,
                    flags: FlagUpdate::None,
                });
                let sign = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: x,
                    src2: SrcOperand::Imm(0),
                    width: w,
                });
                self.emit(OpKind::SetCC {
                    dst: sign,
                    cond: Condition::Slt,
                    width: w,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: r,
                    cond: sign,
                    src_true: neg,
                    src_false: x,
                    width: w,
                });
                if op == Opcode::A2_absp {
                    self.write_pair(rd_n, r);
                } else {
                    self.set_r(r);
                }
            }

            // 64-bit pair saturating add (A2_addpsat = fADDSAT64)
            // Rdd = sat64(Rss + Rtt); USR:OVF on overflow. SatN(sat_bits:64)
            // would need a 64-bit clamp; instead model exactly: compute the
            // 65-bit-significant sum in W64, detect signed overflow, clamp.
            // Implemented as: r = SatN over the full sum is unavailable for 64
            // bits, so reproduce fADDSAT64 via a sign-based select.
            Opcode::A2_addpsat => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let sum = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: sum,
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                // overflow = (a^sum)<0 && (b^sum)<0  (operands same sign, result
                // differs).  ovf_flag = ((~(a^b)) & (a^sum)) < 0 (sign bit).
                let axb = self.ctx.alloc_vreg();
                self.emit(OpKind::Xor {
                    dst: axb,
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let naxb = self.ctx.alloc_vreg();
                self.emit(OpKind::Not {
                    dst: naxb,
                    src: axb,
                    width: OpWidth::W64,
                });
                let axs = self.ctx.alloc_vreg();
                self.emit(OpKind::Xor {
                    dst: axs,
                    src1: a,
                    src2: SrcOperand::Reg(sum),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let ov = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: ov,
                    src1: naxb,
                    src2: SrcOperand::Reg(axs),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                // ovf predicate = ov < 0
                let ovf_p = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: ov,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: ovf_p,
                    cond: Condition::Slt,
                    width: OpWidth::W64,
                });
                // clamp value = (a<0) ? i64::MIN : i64::MAX
                let a_neg = self.ctx.alloc_vreg();
                self.emit(OpKind::Cmp {
                    src1: a,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::SetCC {
                    dst: a_neg,
                    cond: Condition::Slt,
                    width: OpWidth::W64,
                });
                let cmin = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: cmin,
                    src: SrcOperand::Imm(i64::MIN),
                    width: OpWidth::W64,
                });
                let cmax = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: cmax,
                    src: SrcOperand::Imm(i64::MAX),
                    width: OpWidth::W64,
                });
                let clamp = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: clamp,
                    cond: a_neg,
                    src_true: cmin,
                    src_false: cmax,
                    width: OpWidth::W64,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Select {
                    dst: r,
                    cond: ovf_p,
                    src_true: clamp,
                    src_false: sum,
                    width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
                // Set USR:OVF sticky when overflow occurred. Use SatN with a
                // pre-clamped value would not set OVF here; instead OR via a
                // dedicated SatN on the byte path is not available. Reproduce
                // sticky OVF using SatN: not applicable — handled below.
                // (set_ovf is intentionally driven through SatN in the OVF-bearing
                //  ops; for addpsat we rely on the explicit OVF op.)
                // NOTE: emit a SatN purely for its OVF side-effect on overflow.
                // We feed (ovf_p ? 0x1_0000_0000_0000_0000-ish) — instead use a
                // value that saturates iff ovf. Simplicity: SatN(signed,32) on
                // a value forced out of range exactly when ovf.
                let ovf_drv = self.ctx.alloc_vreg();
                // ovf ? 0x8000_0000 (out of i32 range) : 0
                let big = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: big,
                    src: SrcOperand::Imm(0x8000_0000),
                    width: OpWidth::W64,
                });
                let zero = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: zero,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                self.emit(OpKind::Select {
                    dst: ovf_drv,
                    cond: ovf_p,
                    src_true: big,
                    src_false: zero,
                    width: OpWidth::W64,
                });
                let sink = self.ctx.alloc_vreg();
                self.emit(OpKind::SatN {
                    dst: sink,
                    src: SrcOperand::Reg(ovf_drv),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
            }

            // pair add with raw sign-extended word (A2_addsph/addspl)
            // Rdd = Rtt + sxt32->64(word(N, Rss)); addsph=word1, addspl=word0.
            Opcode::A2_addsph | Opcode::A2_addspl => {
                let tt = self.read_pair(self.field(b't'));
                // word N of Rss is simply register R(even + N).
                let even = self.field(b's') & !1;
                let wn = if op == Opcode::A2_addsph {
                    even + 1
                } else {
                    even
                };
                let wext = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: wext,
                    src: self.lifter.hex_reg(wn),
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: r,
                    src1: tt,
                    src2: SrcOperand::Reg(wext),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }

            // transfer immediate into a halfword (A2_tfrih/tfril)
            // Rx.H32=#u16 / Rx.L32=#u16: replace one 16-bit field, keep the other.
            Opcode::A2_tfrih | Opcode::A2_tfril => {
                let imm = self.unsigned_imm(b'i') & 0xffff;
                let (keep_mask, ins_shift) = if op == Opcode::A2_tfrih {
                    (0x0000_ffffi64, 16u32) // keep low half, write high half
                } else {
                    (0xffff_0000u32 as i64, 0u32) // keep high half, write low half
                };
                let kept = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: kept,
                    src1: rx,
                    src2: SrcOperand::Imm(keep_mask),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Or {
                    dst: rx,
                    src1: kept,
                    src2: SrcOperand::Imm((imm << ins_shift) as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }

            // halfword add/sub with placement (A2_addh_*/A2_subh_*)
            // l16:      Rd = sxt16->32( half(Rt, ty) +/- half(Rs, sy) )
            // l16:sat:  Rd = sat16( half(Rt) +/- half(Rs) )           (USR:OVF)
            // h16:      Rd = ( half(Rt) +/- half(Rs) ) << 16
            // h16:sat:  Rd = sat16( half(Rt) +/- half(Rs) ) << 16     (USR:OVF)
            // The half is always SIGNED-extended (get_half).  Operand order is
            // op(Rt_half, Rs_half) per the sem.
            Opcode::A2_addh_l16_ll
            | Opcode::A2_addh_l16_hl
            | Opcode::A2_addh_l16_sat_ll
            | Opcode::A2_addh_l16_sat_hl
            | Opcode::A2_addh_h16_ll
            | Opcode::A2_addh_h16_lh
            | Opcode::A2_addh_h16_hl
            | Opcode::A2_addh_h16_hh
            | Opcode::A2_addh_h16_sat_ll
            | Opcode::A2_addh_h16_sat_lh
            | Opcode::A2_addh_h16_sat_hl
            | Opcode::A2_addh_h16_sat_hh
            | Opcode::A2_subh_l16_ll
            | Opcode::A2_subh_l16_hl
            | Opcode::A2_subh_l16_sat_ll
            | Opcode::A2_subh_l16_sat_hl
            | Opcode::A2_subh_h16_ll
            | Opcode::A2_subh_h16_lh
            | Opcode::A2_subh_h16_hl
            | Opcode::A2_subh_h16_hh
            | Opcode::A2_subh_h16_sat_ll
            | Opcode::A2_subh_h16_sat_lh
            | Opcode::A2_subh_h16_sat_hl
            | Opcode::A2_subh_h16_sat_hh => {
                // (is_sub, s_high, t_high, high16, sat)
                let (is_sub, s_high, t_high, high16, sat) = match op {
                    Opcode::A2_addh_l16_ll => (false, false, false, false, false),
                    Opcode::A2_addh_l16_hl => (false, true, false, false, false),
                    Opcode::A2_addh_l16_sat_ll => (false, false, false, false, true),
                    Opcode::A2_addh_l16_sat_hl => (false, true, false, false, true),
                    Opcode::A2_addh_h16_ll => (false, false, false, true, false),
                    Opcode::A2_addh_h16_lh => (false, true, false, true, false),
                    Opcode::A2_addh_h16_hl => (false, false, true, true, false),
                    Opcode::A2_addh_h16_hh => (false, true, true, true, false),
                    Opcode::A2_addh_h16_sat_ll => (false, false, false, true, true),
                    Opcode::A2_addh_h16_sat_lh => (false, true, false, true, true),
                    Opcode::A2_addh_h16_sat_hl => (false, false, true, true, true),
                    Opcode::A2_addh_h16_sat_hh => (false, true, true, true, true),
                    Opcode::A2_subh_l16_ll => (true, false, false, false, false),
                    Opcode::A2_subh_l16_hl => (true, true, false, false, false),
                    Opcode::A2_subh_l16_sat_ll => (true, false, false, false, true),
                    Opcode::A2_subh_l16_sat_hl => (true, true, false, false, true),
                    Opcode::A2_subh_h16_ll => (true, false, false, true, false),
                    Opcode::A2_subh_h16_lh => (true, true, false, true, false),
                    Opcode::A2_subh_h16_hl => (true, false, true, true, false),
                    Opcode::A2_subh_h16_hh => (true, true, true, true, false),
                    Opcode::A2_subh_h16_sat_ll => (true, false, false, true, true),
                    Opcode::A2_subh_h16_sat_lh => (true, true, false, true, true),
                    Opcode::A2_subh_h16_sat_hl => (true, false, true, true, true),
                    Opcode::A2_subh_h16_sat_hh => (true, true, true, true, true),
                    _ => unreachable!(),
                };
                // half(Rt, t_high) and half(Rs, s_high), both sign-extended W32.
                let th = self.half_ext(rt, t_high, false);
                let sh = self.half_ext(rs, s_high, false);
                // tmp = th op sh  (W32 is enough; halves are in i16 range so the
                // sum/diff stays in i17, no W32 overflow).
                let tmp = self.ctx.alloc_vreg();
                if is_sub {
                    self.emit(OpKind::Sub {
                        dst: tmp,
                        src1: th,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::Add {
                        dst: tmp,
                        src1: th,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
                // narrowing: either sat16 (signed, USR:OVF) or sxt16.
                let narrowed = self.ctx.alloc_vreg();
                if sat {
                    self.emit(OpKind::SatN {
                        dst: narrowed,
                        src: SrcOperand::Reg(tmp),
                        sat_bits: 16,
                        signed: true,
                        set_ovf: true,
                        width: OpWidth::W32,
                    });
                } else {
                    // l16: sxt16->32; h16 (non-sat): the value is masked by <<16
                    // anyway, so a plain truncation to 16 is sufficient.  Use
                    // SignExtend for l16 correctness.
                    self.emit(OpKind::SignExtend {
                        dst: narrowed,
                        src: tmp,
                        from_width: OpWidth::W16,
                        to_width: OpWidth::W32,
                    });
                }
                if high16 {
                    self.emit(OpKind::Shl {
                        dst: rd,
                        src: narrowed,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.set_r(narrowed);
                }
            }

            _ => return false,
        }
        true
    }
}
