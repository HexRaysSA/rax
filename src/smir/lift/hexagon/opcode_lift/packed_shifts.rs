//! Packed shifts, negation, and complex rotations.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn packed_shifts(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers { rt, rd_n, rx_n, .. } = self.regs;
        match op {
            // SIMD per-lane IMMEDIATE vector shifts (S2_*_i_v{h,w})
            // Each lane of the Rss pair is sign/zero-extended to W64, shifted
            // by the constant `ui()`, and the low `bits` redeposited. asl/asr
            // sign-extend (get_half/get_word), lsr zero-extends (get_uhalf/
            // get_uword). No saturation (plain forms).
            //   bits: 16 (vh, 4 lanes) / 32 (vw, 2 lanes).
            //   shop: Shl(asl) / Sar(asr) / Shr(lsr).
            //   signed lane extract for asl/asr, unsigned for lsr.
            Opcode::S2_asl_i_vh
            | Opcode::S2_asr_i_vh
            | Opcode::S2_lsr_i_vh
            | Opcode::S2_asl_i_vw
            | Opcode::S2_asr_i_vw
            | Opcode::S2_lsr_i_vw => {
                let sh = self.unsigned_imm(b'i') as i64;
                let src = self.read_pair(self.field(b's'));
                let (bits, lanes): (u8, u32) = match op {
                    Opcode::S2_asl_i_vh | Opcode::S2_asr_i_vh | Opcode::S2_lsr_i_vh => (16, 4),
                    _ => (32, 2),
                };
                // 0=asl(Shl,signed) 1=asr(Sar,signed) 2=lsr(Shr,unsigned).
                let mode = match op {
                    Opcode::S2_asl_i_vh | Opcode::S2_asl_i_vw => 0u8,
                    Opcode::S2_asr_i_vh | Opcode::S2_asr_i_vw => 1u8,
                    _ => 2u8,
                };
                let signed = mode != 2;
                let acc = self.w64_zero();
                for i in 0..lanes {
                    let lane = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src,
                            lsb: (i as u8) * bits,
                            width_bits: bits,
                            sign_extend: signed,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let shifted = self.ctx.alloc_vreg();
                    match mode {
                        0 => self.emit(OpKind::Shl {
                            dst: shifted,
                            src: lane,
                            amount: SrcOperand::Imm(sh),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        }),
                        1 => self.emit(OpKind::Sar {
                            dst: shifted,
                            src: lane,
                            amount: SrcOperand::Imm(sh),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        }),
                        _ => self.emit(OpKind::Shr {
                            dst: shifted,
                            src: lane,
                            amount: SrcOperand::Imm(sh),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        }),
                    }
                    let next = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: acc,
                            src: shifted,
                            lsb: (i as u8) * bits,
                            width_bits: bits,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // SIMD per-lane REGISTER bidirectional vector shifts (S2_*_r_v{h,w})
            // count = sxtn7(Rt). Each lane: sign/zero-extend to W64, BidirShift
            // by Rt, redeposit low `bits`. asl=kind0, asr=kind1, lsl=kind2,
            // lsr=kind3. asl/asr sign-extend the lane; lsl/lsr zero-extend.
            Opcode::S2_asl_r_vh
            | Opcode::S2_asr_r_vh
            | Opcode::S2_lsr_r_vh
            | Opcode::S2_lsl_r_vh
            | Opcode::S2_asl_r_vw
            | Opcode::S2_asr_r_vw
            | Opcode::S2_lsr_r_vw
            | Opcode::S2_lsl_r_vw => {
                let src = self.read_pair(self.field(b's'));
                let (bits, lanes): (u8, u32) = match op {
                    Opcode::S2_asl_r_vh
                    | Opcode::S2_asr_r_vh
                    | Opcode::S2_lsr_r_vh
                    | Opcode::S2_lsl_r_vh => (16, 4),
                    _ => (32, 2),
                };
                let kind = match op {
                    Opcode::S2_asl_r_vh | Opcode::S2_asl_r_vw => 0u8,
                    Opcode::S2_asr_r_vh | Opcode::S2_asr_r_vw => 1u8,
                    Opcode::S2_lsl_r_vh | Opcode::S2_lsl_r_vw => 2u8,
                    _ => 3u8,
                };
                // asl/asr (kind 0/1) operate on the sign-extended lane; lsl/lsr
                // (kind 2/3) on the zero-extended lane (matches get_half vs
                // get_uhalf / get_word vs get_uword in the sem).
                let signed = kind <= 1;
                let acc = self.w64_zero();
                for i in 0..lanes {
                    let lane = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src,
                            lsb: (i as u8) * bits,
                            width_bits: bits,
                            sign_extend: signed,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let shifted = self.ctx.alloc_vreg();
                    self.emit(OpKind::BidirShift {
                        dst: shifted,
                        src: SrcOperand::Reg(lane),
                        amount: SrcOperand::Reg(rt),
                        kind,
                        width: OpWidth::W64,
                    });
                    let next = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: acc,
                            src: shifted,
                            lsb: (i as u8) * bits,
                            width_bits: bits,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // vasrw to single word, halfword-truncated (S2_asr_*_svw_trun)
            // For each of the 2 words of Rss: shift (imm asr or bidir asr by
            // sxtn7(Rt)) the sign-extended word in W64, take the low 16 bits,
            // deposit into halfword `i` of the 32-bit Rd. No saturation.
            Opcode::S2_asr_i_svw_trun | Opcode::S2_asr_r_svw_trun => {
                let is_reg = matches!(op, Opcode::S2_asr_r_svw_trun);
                let sh = if is_reg {
                    0
                } else {
                    self.unsigned_imm(b'i') as i64
                };
                let src = self.read_pair(self.field(b's'));
                let acc = self.w64_zero();
                for i in 0..2u32 {
                    // Sign-extended word lane -> W64.
                    let word = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src,
                            lsb: (i as u8) * 32,
                            width_bits: 32,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let shifted = self.ctx.alloc_vreg();
                    if is_reg {
                        self.emit(OpKind::BidirShift {
                            dst: shifted,
                            src: SrcOperand::Reg(word),
                            amount: SrcOperand::Reg(rt),
                            kind: 1, // arithmetic right (asr)
                            width: OpWidth::W64,
                        });
                    } else {
                        self.emit(OpKind::Sar {
                            dst: shifted,
                            src: word,
                            amount: SrcOperand::Imm(sh),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                    }
                    // Deposit low 16 bits into halfword `i` of the result.
                    let next = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: acc,
                            src: shifted,
                            lsb: (i as u8) * 16,
                            width_bits: 16,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.set_r(acc);
            }

            // CROSS ADD/SUB (S4_vxaddsub* / S4_vxsubadd*), saturating
            // Each lane combines a lane of Rss with the ADJACENT lane of Rtt,
            // one lane adding, the next subtracting (or vice versa), then
            // signed-saturates (set_ovf:true). The :rnd:>>1 (hr) halfword forms
            // add 1 then arithmetic-shift-right by 1 before saturation.
            //   bits 16 (h/hr, 4 lanes) / 32 (w, 2 lanes).
            //   For lane i: if (i even) op0 else op1, where op0/op1 are
            //   {add,sub} chosen by the opcode; the Rtt lane index is i^1.
            Opcode::S4_vxaddsubh
            | Opcode::S4_vxsubaddh
            | Opcode::S4_vxaddsubhr
            | Opcode::S4_vxsubaddhr
            | Opcode::S4_vxaddsubw
            | Opcode::S4_vxsubaddw => {
                let rss = self.read_pair(self.field(b's'));
                let rtt = self.read_pair(self.field(b't'));
                let (bits, lanes, sat_bits): (u8, u32, u8) = match op {
                    Opcode::S4_vxaddsubw | Opcode::S4_vxsubaddw => (32, 2, 32),
                    _ => (16, 4, 16),
                };
                let rnd = matches!(op, Opcode::S4_vxaddsubhr | Opcode::S4_vxsubaddhr);
                // even_add: lane 0 adds (vxaddsub*) vs subtracts (vxsubadd*).
                let even_add = matches!(
                    op,
                    Opcode::S4_vxaddsubh | Opcode::S4_vxaddsubhr | Opcode::S4_vxaddsubw
                );
                let acc = self.w64_zero();
                for i in 0..lanes {
                    // Rss lane i (signed), Rtt lane i^1 (signed).
                    let a = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: rss,
                            lsb: (i as u8) * bits,
                            width_bits: bits,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let b = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: rtt,
                            lsb: ((i ^ 1) as u8) * bits,
                            width_bits: bits,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    // even lanes use even_add, odd lanes the opposite.
                    let do_add = if i % 2 == 0 { even_add } else { !even_add };
                    let raw = if do_add {
                        self.add_w64(a, b)
                    } else {
                        self.sub_w64(a, b)
                    };
                    // hr: (raw + 1) >> 1 (arithmetic) before saturation.
                    let pre = if rnd {
                        let p1 = self.ctx.alloc_vreg();
                        self.emit(OpKind::Add {
                            dst: p1,
                            src1: raw,
                            src2: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        let sh = self.ctx.alloc_vreg();
                        self.emit(OpKind::Sar {
                            dst: sh,
                            src: p1,
                            amount: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        sh
                    } else {
                        raw
                    };
                    let sat = self.satn_w64(pre, sat_bits, true);
                    let next = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: acc,
                            src: sat,
                            lsb: (i as u8) * bits,
                            width_bits: bits,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // S2_vcnegh: per-half conditional negate-with-saturate
            // For each of the 4 halves i: if Rt bit i set -> sat_n(-h,16)
            // (set_ovf), else -> h (unchanged). Composed by selecting the
            // pre-clamp value (-h vs h) on the Rt bit, then ONE SatN: when the
            // bit is clear the unchanged in-range half never clamps (no OVF),
            // exactly matching the sem.
            Opcode::S2_vcnegh => {
                let rss = self.read_pair(self.field(b's'));
                let acc = self.w64_zero();
                for i in 0..4u32 {
                    let h = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: rss,
                            lsb: (i as u8) * 16,
                            width_bits: 16,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let neg = self.ctx.alloc_vreg();
                    self.emit(OpKind::Neg {
                        dst: neg,
                        src: h,
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    // cond = (Rt >> i) & 1.
                    let shifted = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: shifted,
                        src: rt,
                        amount: SrcOperand::Imm(i as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let bit = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: bit,
                        src1: shifted,
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let pre = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: pre,
                        cond: bit,
                        src_true: neg,
                        src_false: h,
                        width: OpWidth::W64,
                    });
                    let sat = self.satn_w64(pre, 16, true);
                    let next = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: acc,
                            src: sat,
                            lsb: (i as u8) * 16,
                            width_bits: 16,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // S2_vrcnegh: per-half conditional-negate REDUCE-accumulate
            // acc (the full 64-bit Rxx pair) += sum over 4 halves of
            // (Rt bit i ? -h : h). NO saturation here (the sem uses plain
            // `-get_half`, not sat_n), so no OVF. The negated half is the
            // sign-extended-to-64 value so the wrapping add matches the sem.
            Opcode::S2_vrcnegh => {
                let rss = self.read_pair(self.field(b's'));
                let acc = self.read_pair(rx_n);
                for i in 0..4u32 {
                    let h = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: rss,
                            lsb: (i as u8) * 16,
                            width_bits: 16,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let neg = self.ctx.alloc_vreg();
                    self.emit(OpKind::Neg {
                        dst: neg,
                        src: h,
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let shifted = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: shifted,
                        src: rt,
                        amount: SrcOperand::Imm(i as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let bit = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: bit,
                        src1: shifted,
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let term = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: term,
                        cond: bit,
                        src_true: neg,
                        src_false: h,
                        width: OpWidth::W64,
                    });
                    self.emit(OpKind::Add {
                        dst: acc,
                        src1: acc,
                        src2: SrcOperand::Reg(term),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                }
                self.write_pair(rx_n, acc);
            }

            // S2_vcrotate: complex (per-half-pair) rotate by Rt control
            // Two pairs of halves; the low pair uses Rt[1:0], the high pair
            // Rt[3:2]. Per pair, control c selects (result_lo, result_hi):
            //   c==0: (a, b)            c==1: (b, sat(-a))
            //   c==2: (sat(-b), a)      c==3: (sat(-a), sat(-b))
            // where a = lower half of the pair, b = upper. We pre-select the
            // pre-clamp value (a, b, -a, -b) per result lane on the control,
            // then ONE SatN per lane: in-range a/b never clamps so OVF fires
            // exactly when a selected sat(-x) clamps (x == -32768).
            Opcode::S2_vcrotate => {
                let rss = self.read_pair(self.field(b's'));
                let acc = self.w64_zero();
                // pair p: halves 2p (a) and 2p+1 (b); control = Rt[2p+1:2p].
                for p in 0..2u32 {
                    let la = 2 * p;
                    let lb = 2 * p + 1;
                    let a = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: rss,
                            lsb: (la as u8) * 16,
                            width_bits: 16,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let b = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: rss,
                            lsb: (lb as u8) * 16,
                            width_bits: 16,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let nega = self.ctx.alloc_vreg();
                    self.emit(OpKind::Neg {
                        dst: nega,
                        src: a,
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let negb = self.ctx.alloc_vreg();
                    self.emit(OpKind::Neg {
                        dst: negb,
                        src: b,
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    // control = (Rt >> (2p)) & 3.
                    let cshift = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: cshift,
                        src: rt,
                        amount: SrcOperand::Imm((2 * p) as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let ctl = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: ctl,
                        src1: cshift,
                        src2: SrcOperand::Imm(3),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    // Booleans for the control value (ctl == 1/2/3).
                    macro_rules! ctl_eq {
                        ($val:expr) => {{
                            self.emit(OpKind::Cmp {
                                src1: ctl,
                                src2: SrcOperand::Imm($val),
                                width: OpWidth::W32,
                            });
                            let c = self.ctx.alloc_vreg();
                            self.emit(OpKind::SetCC {
                                dst: c,
                                cond: Condition::Eq,
                                width: OpWidth::W32,
                            });
                            c
                        }};
                    }
                    let is1 = ctl_eq!(1);
                    let is2 = ctl_eq!(2);
                    let is3 = ctl_eq!(3);
                    // result_lo pre-clamp: c0->a, c1->b, c2->-b, c3->-a.
                    // Build by chained selects (start from c0 default a).
                    let lo01 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: lo01,
                        cond: is1,
                        src_true: b,
                        src_false: a,
                        width: OpWidth::W64,
                    });
                    let lo012 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: lo012,
                        cond: is2,
                        src_true: negb,
                        src_false: lo01,
                        width: OpWidth::W64,
                    });
                    let lo = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: lo,
                        cond: is3,
                        src_true: nega,
                        src_false: lo012,
                        width: OpWidth::W64,
                    });
                    // result_hi pre-clamp: c0->b, c1->-a, c2->a, c3->-b.
                    let hi01 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: hi01,
                        cond: is1,
                        src_true: nega,
                        src_false: b,
                        width: OpWidth::W64,
                    });
                    let hi012 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: hi012,
                        cond: is2,
                        src_true: a,
                        src_false: hi01,
                        width: OpWidth::W64,
                    });
                    let hi = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: hi,
                        cond: is3,
                        src_true: negb,
                        src_false: hi012,
                        width: OpWidth::W64,
                    });
                    let lo_sat = self.satn_w64(lo, 16, true);
                    let hi_sat = self.satn_w64(hi, 16, true);
                    let n1 = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: acc,
                            src: lo_sat,
                            lsb: (la as u8) * 16,
                            width_bits: 16,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    let n2 = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: n1,
                            src: hi_sat,
                            lsb: (lb as u8) * 16,
                            width_bits: 16,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(n2),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // S4_vrcrotate[_acc]: 4 complex byte-pair rotate-accumulate
            // control byte = Rt[ui*8 +: 8]; pair p uses bits [2p+1:2p].
            // Per pair (tmpr = signed byte 2p, tmpi = signed byte 2p+1):
            //   c0: +tmpr/+tmpi  c1: +tmpi/-tmpr  c2: -tmpi/+tmpr  c3: -tmpr/-tmpi
            // Accumulate real into sumr (word0), imag into sumi (word1). No sat;
            // values wrap in 32 bits. The _acc form seeds sums from old Rxx
            // word lanes (sign-extended). All composed in W64.
            Opcode::S4_vrcrotate | Opcode::S4_vrcrotate_acc => {
                let is_acc = matches!(op, Opcode::S4_vrcrotate_acc);
                let rss = self.read_pair(self.field(b's'));
                let ui = self.unsigned_imm(b'i') as i64;
                // Seed sumr/sumi (W64). _acc: old Rxx word lanes sign-extended.
                let sumr = self.ctx.alloc_vreg();
                let sumi = self.ctx.alloc_vreg();
                if is_acc {
                    self.emit(OpKind::SignExtend {
                        dst: sumr,
                        src: self.lifter.hex_reg(rx_n & !1),
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    });
                    self.emit(OpKind::SignExtend {
                        dst: sumi,
                        src: self.lifter.hex_reg((rx_n & !1) + 1),
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    });
                } else {
                    self.emit(OpKind::Mov {
                        dst: sumr,
                        src: SrcOperand::Imm(0),
                        width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: sumi,
                        src: SrcOperand::Imm(0),
                        width: OpWidth::W64,
                    });
                }
                for p in 0..4u32 {
                    let tmpr = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: rss,
                            lsb: ((2 * p) as u8) * 8,
                            width_bits: 8,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let tmpi = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: rss,
                            lsb: ((2 * p + 1) as u8) * 8,
                            width_bits: 8,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let ntr = self.ctx.alloc_vreg();
                    self.emit(OpKind::Neg {
                        dst: ntr,
                        src: tmpr,
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let nti = self.ctx.alloc_vreg();
                    self.emit(OpKind::Neg {
                        dst: nti,
                        src: tmpi,
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    // control = (Rt >> (ui*8 + 2p)) & 3.
                    let cshift = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: cshift,
                        src: rt,
                        amount: SrcOperand::Imm(ui * 8 + (2 * p) as i64),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let ctl = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: ctl,
                        src1: cshift,
                        src2: SrcOperand::Imm(3),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    macro_rules! ctl_eq {
                        ($val:expr) => {{
                            self.emit(OpKind::Cmp {
                                src1: ctl,
                                src2: SrcOperand::Imm($val),
                                width: OpWidth::W32,
                            });
                            let c = self.ctx.alloc_vreg();
                            self.emit(OpKind::SetCC {
                                dst: c,
                                cond: Condition::Eq,
                                width: OpWidth::W32,
                            });
                            c
                        }};
                    }
                    let is1 = ctl_eq!(1);
                    let is2 = ctl_eq!(2);
                    let is3 = ctl_eq!(3);
                    // real term: c0->tmpr c1->tmpi c2->-tmpi c3->-tmpr.
                    let r01 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: r01,
                        cond: is1,
                        src_true: tmpi,
                        src_false: tmpr,
                        width: OpWidth::W64,
                    });
                    let r012 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: r012,
                        cond: is2,
                        src_true: nti,
                        src_false: r01,
                        width: OpWidth::W64,
                    });
                    let rterm = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: rterm,
                        cond: is3,
                        src_true: ntr,
                        src_false: r012,
                        width: OpWidth::W64,
                    });
                    // imag term: c0->tmpi c1->-tmpr c2->tmpr c3->-tmpi.
                    let i01 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: i01,
                        cond: is1,
                        src_true: ntr,
                        src_false: tmpi,
                        width: OpWidth::W64,
                    });
                    let i012 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: i012,
                        cond: is2,
                        src_true: tmpr,
                        src_false: i01,
                        width: OpWidth::W64,
                    });
                    let iterm = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: iterm,
                        cond: is3,
                        src_true: nti,
                        src_false: i012,
                        width: OpWidth::W64,
                    });
                    self.emit(OpKind::Add {
                        dst: sumr,
                        src1: sumr,
                        src2: SrcOperand::Reg(rterm),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    self.emit(OpKind::Add {
                        dst: sumi,
                        src1: sumi,
                        src2: SrcOperand::Reg(iterm),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                }
                // Pack sumr -> word0, sumi -> word1 (low 32 bits each).
                let acc = self.w64_zero();
                let n1 = {
                    let r = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: r,
                        dst_in: acc,
                        src: sumr,
                        lsb: 0,
                        width_bits: 32,
                        op_width: OpWidth::W64,
                    });
                    r
                };
                let n2 = {
                    let r = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: r,
                        dst_in: n1,
                        src: sumi,
                        lsb: 32,
                        width_bits: 32,
                        op_width: OpWidth::W64,
                    });
                    r
                };
                self.write_pair(if is_acc { rx_n } else { rd_n }, n2);
            }

            _ => return false,
        }
        true
    }
}
