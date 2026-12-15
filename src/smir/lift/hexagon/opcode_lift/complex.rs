//! Complex multiply, indexed reductions, pair bitfields and polynomial products.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand, VReg};

impl OpcodeEmitter<'_> {
    pub(super) fn complex(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs,
            rt,
            ru,
            rd_n,
            rx_n,
            rd,
            rx,
        } = self.regs;
        match op {
            // COMPLEX HALFWORD MAC (M2_cmpyi/cmpyr/cmaci/cmacr _s0)
            // Real-only / imag-only 16x16 complex products, 32-bit-ish result
            // (the sum of two 16x16 signed products fits in i33) written sign-
            // extended into the Rdd PAIR. No <<1, no sat. The cmac forms add
            // the full 64-bit Rxx pair accumulator.
            //   imag (i): Rs.H*Rt.L + Rs.L*Rt.H
            //   real (r): Rs.L*Rt.L - Rs.H*Rt.H
            Opcode::M2_cmpyi_s0
            | Opcode::M2_cmpyr_s0
            | Opcode::M2_cmaci_s0
            | Opcode::M2_cmacr_s0 => {
                let is_imag = matches!(op, Opcode::M2_cmpyi_s0 | Opcode::M2_cmaci_s0);
                let is_acc = matches!(op, Opcode::M2_cmaci_s0 | Opcode::M2_cmacr_s0);
                let prod = if is_imag {
                    // Rs.H*Rt.L + Rs.L*Rt.H
                    let p0 = self.cmpy_prod16(true, false, false);
                    let p1 = self.cmpy_prod16(false, true, false);
                    self.add_w64(p0, p1)
                } else {
                    // Rs.L*Rt.L - Rs.H*Rt.H
                    let p0 = self.cmpy_prod16(false, false, false);
                    let p1 = self.cmpy_prod16(true, true, false);
                    self.sub_w64(p0, p1)
                };
                if is_acc {
                    let acc = self.read_pair(rx_n);
                    let v = self.add_w64(acc, prod);
                    self.write_pair(rx_n, v);
                } else {
                    self.write_pair(rd_n, prod);
                }
            }

            // VECTOR REDUCE COMPLEX MULTIPLY (M2_vrcmpy{i,r}_s0[c] / vrcmac*)
            // Sum of 4 signed 16x16 products over the Rss/Rtt pair halves
            // (fits i34) written sign-extended into the Rdd pair, or added to
            // the full 64-bit Rxx pair. No <<1, no sat -> no OVF.
            //   i : Rss.h1*Rtt.h0 + Rss.h0*Rtt.h1 + Rss.h3*Rtt.h2 + Rss.h2*Rtt.h3
            //   r : Rss.h0*Rtt.h0 - Rss.h1*Rtt.h1 + Rss.h2*Rtt.h2 - Rss.h3*Rtt.h3
            //   ic: Rss.h1*Rtt.h0 - Rss.h0*Rtt.h1 + Rss.h3*Rtt.h2 - Rss.h2*Rtt.h3
            //   rc: Rss.h0*Rtt.h0 + Rss.h1*Rtt.h1 + Rss.h2*Rtt.h2 + Rss.h3*Rtt.h3
            Opcode::M2_vrcmpyi_s0
            | Opcode::M2_vrcmpyr_s0
            | Opcode::M2_vrcmpyi_s0c
            | Opcode::M2_vrcmpyr_s0c
            | Opcode::M2_vrcmaci_s0
            | Opcode::M2_vrcmacr_s0
            | Opcode::M2_vrcmaci_s0c
            | Opcode::M2_vrcmacr_s0c => {
                let is_imag = matches!(
                    op,
                    Opcode::M2_vrcmpyi_s0
                        | Opcode::M2_vrcmpyi_s0c
                        | Opcode::M2_vrcmaci_s0
                        | Opcode::M2_vrcmaci_s0c
                );
                let conj = matches!(
                    op,
                    Opcode::M2_vrcmpyi_s0c
                        | Opcode::M2_vrcmpyr_s0c
                        | Opcode::M2_vrcmaci_s0c
                        | Opcode::M2_vrcmacr_s0c
                );
                let is_acc = matches!(
                    op,
                    Opcode::M2_vrcmaci_s0
                        | Opcode::M2_vrcmacr_s0
                        | Opcode::M2_vrcmaci_s0c
                        | Opcode::M2_vrcmacr_s0c
                );
                // Four products with signs depending on imag/conj.
                // Lane k (k=0 low pair-of-halves, k=1 high): two products.
                //   imag : (+) Rss[2k+1]*Rtt[2k]  (conj? - : +) Rss[2k]*Rtt[2k+1]
                //   real : (+) Rss[2k]*Rtt[2k]    (conj? + : -) Rss[2k+1]*Rtt[2k+1]
                let mut sum: Option<VReg> = None;
                macro_rules! accumulate {
                    ($term:expr, $add:expr) => {{
                        let t = $term;
                        sum = Some(match sum {
                            None => {
                                if $add {
                                    t
                                } else {
                                    let z = self.w64_zero();
                                    self.sub_w64(z, t)
                                }
                            }
                            Some(s) => {
                                if $add {
                                    self.add_w64(s, t)
                                } else {
                                    self.sub_w64(s, t)
                                }
                            }
                        });
                    }};
                }
                for k in 0..2u32 {
                    let lo = (2 * k) as u8;
                    let hi = (2 * k + 1) as u8;
                    if is_imag {
                        // + Rss[hi]*Rtt[lo]
                        let p0 = self.pair_mpy16_w64(hi, lo, false);
                        accumulate!(p0, true);
                        // (conj? -:+) Rss[lo]*Rtt[hi]
                        let p1 = self.pair_mpy16_w64(lo, hi, false);
                        accumulate!(p1, !conj);
                    } else {
                        // + Rss[lo]*Rtt[lo]
                        let p0 = self.pair_mpy16_w64(lo, lo, false);
                        accumulate!(p0, true);
                        // (conj? +:-) Rss[hi]*Rtt[hi]
                        let p1 = self.pair_mpy16_w64(hi, hi, false);
                        accumulate!(p1, conj);
                    }
                }
                let prod = sum.unwrap();
                if is_acc {
                    let acc = self.read_pair(rx_n);
                    let v = self.add_w64(acc, prod);
                    self.write_pair(rx_n, v);
                } else {
                    self.write_pair(rd_n, prod);
                }
            }

            // VECTOR COMPLEX MULTIPLY :sat (M2_vcmpy* / M2_vcmac* _sat_{r,i})
            // 2 complex lanes packed into a word each; each word saturates to
            // signed-32 (set_ovf:true). s1 forms <<1 the pre-sat product sum.
            // The _sat_r real lanes: w0 = sat(Rss.h0*Rtt.h0 - Rss.h1*Rtt.h1),
            // w1 = sat(Rss.h2*Rtt.h2 - Rss.h3*Rtt.h3). The _sat_i imag lanes:
            // w0 = sat(Rss.h1*Rtt.h0 + Rss.h0*Rtt.h1), w1 similarly on h2/h3.
            // The vcmac forms add the (sign-extended) old Rxx word lane first.
            Opcode::M2_vcmpy_s0_sat_r
            | Opcode::M2_vcmpy_s1_sat_r
            | Opcode::M2_vcmpy_s0_sat_i
            | Opcode::M2_vcmpy_s1_sat_i
            | Opcode::M2_vcmac_s0_sat_r
            | Opcode::M2_vcmac_s0_sat_i => {
                let is_imag = matches!(
                    op,
                    Opcode::M2_vcmpy_s0_sat_i
                        | Opcode::M2_vcmpy_s1_sat_i
                        | Opcode::M2_vcmac_s0_sat_i
                );
                let s1 = matches!(op, Opcode::M2_vcmpy_s1_sat_r | Opcode::M2_vcmpy_s1_sat_i);
                let is_acc = matches!(op, Opcode::M2_vcmac_s0_sat_r | Opcode::M2_vcmac_s0_sat_i);
                let acc_p = if is_acc {
                    Some(self.read_pair(rx_n))
                } else {
                    None
                };
                let acc = self.w64_zero();
                for lane in 0..2u32 {
                    let h_lo = (2 * lane) as u8; // 0 or 2
                    let h_hi = (2 * lane + 1) as u8; // 1 or 3
                    // pair-half products on the Rss/Rtt pairs (no <<1 inside; we
                    // scale the SUM below to match the sem's (a+b)<<1 / (a-b)<<1).
                    let pre = if is_imag {
                        // Rss[h_hi]*Rtt[h_lo] + Rss[h_lo]*Rtt[h_hi]
                        let a = self.pair_mpy16_w64(h_hi, h_lo, false);
                        let b = self.pair_mpy16_w64(h_lo, h_hi, false);
                        self.add_w64(a, b)
                    } else {
                        // Rss[h_lo]*Rtt[h_lo] - Rss[h_hi]*Rtt[h_hi]
                        let a = self.pair_mpy16_w64(h_lo, h_lo, false);
                        let b = self.pair_mpy16_w64(h_hi, h_hi, false);
                        self.sub_w64(a, b)
                    };
                    let scaled = if s1 {
                        let s = self.ctx.alloc_vreg();
                        self.emit(OpKind::Shl {
                            dst: s,
                            src: pre,
                            amount: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        s
                    } else {
                        pre
                    };
                    // _acc: add the sign-extended old Rxx word `lane`.
                    let val = if let Some(accp) = acc_p {
                        let aw = {
                            let v = self.ctx.alloc_vreg();
                            self.emit(OpKind::Bfx {
                                dst: v,
                                src: accp,
                                lsb: (lane as u8) * 32,
                                width_bits: 32,
                                sign_extend: true,
                                op_width: OpWidth::W64,
                            });
                            v
                        };
                        self.add_w64(aw, scaled)
                    } else {
                        scaled
                    };
                    let sat = self.satn_w64(val, 32, true);
                    let next = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: acc,
                            src: sat,
                            lsb: (lane as u8) * 32,
                            width_bits: 32,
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
                self.write_pair(if is_acc { rx_n } else { rd_n }, acc);
            }

            // M2_vrcmpys (vector reduce complex multiply by scalar) :<<1:sat
            // h = word (hi=>1, lo=>0) of Rtt, reused as two halves h0/h1.
            //   w1 = sat( (Rss.h1*h0)<<1 + (Rss.h3*h1)<<1 [+ acc.w1] )
            //   w0 = sat( (Rss.h0*h0)<<1 + (Rss.h2*h1)<<1 [+ acc.w0] )
            // The _s1rp (round-pack) forms add 0x8000, saturate, then keep the
            // high half of each sat word, packing two halves into a 32-bit Rd.
            // All within i64; set_ovf:true (the sem uses sat_n).
            Opcode::M2_vrcmpys_s1_h
            | Opcode::M2_vrcmpys_s1_l
            | Opcode::M2_vrcmpys_acc_s1_h
            | Opcode::M2_vrcmpys_acc_s1_l
            | Opcode::M2_vrcmpys_s1rp_h
            | Opcode::M2_vrcmpys_s1rp_l => {
                let hi = matches!(
                    op,
                    Opcode::M2_vrcmpys_s1_h
                        | Opcode::M2_vrcmpys_acc_s1_h
                        | Opcode::M2_vrcmpys_s1rp_h
                );
                let is_acc = matches!(
                    op,
                    Opcode::M2_vrcmpys_acc_s1_h | Opcode::M2_vrcmpys_acc_s1_l
                );
                let is_rp = matches!(op, Opcode::M2_vrcmpys_s1rp_h | Opcode::M2_vrcmpys_s1rp_l);
                let rss = self.read_pair(self.field(b's'));
                let rtt = self.read_pair(self.field(b't'));
                let acc_p = if is_acc {
                    Some(self.read_pair(rx_n))
                } else {
                    None
                };
                // h = the selected 32-bit word of Rtt -> its two halves.
                let hword = {
                    let v = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: v,
                        src: rtt,
                        lsb: if hi { 32 } else { 0 },
                        width_bits: 32,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    v
                };
                // signed half lane of `hword`.
                macro_rules! hhalf {
                    ($n:expr) => {{
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: hword,
                            lsb: ($n as u8) * 16,
                            width_bits: 16,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    }};
                }
                // signed half lane of the Rss pair.
                macro_rules! shalf {
                    ($n:expr) => {{
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: rss,
                            lsb: ($n as u8) * 16,
                            width_bits: 16,
                            sign_extend: true,
                            op_width: OpWidth::W64,
                        });
                        v
                    }};
                }
                macro_rules! mul64 {
                    ($a:expr, $b:expr) => {{
                        let p = self.ctx.alloc_vreg();
                        self.emit(OpKind::MulS {
                            dst_lo: p,
                            dst_hi: None,
                            src1: $a,
                            src2: SrcOperand::Reg($b),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        let s = self.ctx.alloc_vreg();
                        self.emit(OpKind::Shl {
                            dst: s,
                            src: p,
                            amount: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        s
                    }};
                }
                let h0 = hhalf!(0);
                let h1 = hhalf!(1);
                // word `wi`: wi==0 uses Rss halves 0,2 ; wi==1 uses 1,3.
                // Build the saturated word; collected into `words`.
                macro_rules! sat_word {
                    ($wi:expr, $sa:expr, $sb:expr) => {{
                        let sla = shalf!($sa);
                        let slb = shalf!($sb);
                        let pa = mul64!(sla, h0);
                        let pb = mul64!(slb, h1);
                        let mut sum = self.add_w64(pa, pb);
                        if let Some(accp) = acc_p {
                            let aw = {
                                let v = self.ctx.alloc_vreg();
                                self.emit(OpKind::Bfx {
                                    dst: v,
                                    src: accp,
                                    lsb: ($wi as u8) * 32,
                                    width_bits: 32,
                                    sign_extend: true,
                                    op_width: OpWidth::W64,
                                });
                                v
                            };
                            sum = self.add_w64(aw, sum);
                        }
                        if is_rp {
                            let r = self.ctx.alloc_vreg();
                            self.emit(OpKind::Add {
                                dst: r,
                                src1: sum,
                                src2: SrcOperand::Imm(0x8000),
                                width: OpWidth::W64,
                                flags: FlagUpdate::None,
                            });
                            sum = r;
                        }
                        self.satn_w64(sum, 32, true)
                    }};
                }
                let word0 = sat_word!(0u32, 0u8, 2u8);
                let word1 = sat_word!(1u32, 1u8, 3u8);
                let words = [word0, word1];
                if is_rp {
                    // Pack the HIGH half of each saturated word into Rd: low
                    // half from w0[31:16], high half from w1[31:16].
                    let acc = self.w64_zero();
                    let lo = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: words[0],
                            lsb: 16,
                            width_bits: 16,
                            sign_extend: false,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let n1 = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: acc,
                            src: lo,
                            lsb: 0,
                            width_bits: 16,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    let hh = {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfx {
                            dst: v,
                            src: words[1],
                            lsb: 16,
                            width_bits: 16,
                            sign_extend: false,
                            op_width: OpWidth::W64,
                        });
                        v
                    };
                    let n2 = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: n1,
                            src: hh,
                            lsb: 16,
                            width_bits: 16,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    self.set_r(n2);
                } else {
                    // Pack the two saturated words into the Rdd/Rxx pair.
                    let acc = self.w64_zero();
                    let n1 = {
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Bfi {
                            dst: r,
                            dst_in: acc,
                            src: words[0],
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
                            src: words[1],
                            lsb: 32,
                            width_bits: 32,
                            op_width: OpWidth::W64,
                        });
                        r
                    };
                    self.write_pair(if is_acc { rx_n } else { rd_n }, n2);
                }
            }

            // VECTOR REDUCE MAX/MIN WITH INDEX (A4_vrmax*/vrmin*)
            // Seed best-value from old Rxx word0 (low half for the _h forms),
            // best-addr from old Rxx word1. Scan the 4 half (or 2 word) lanes of
            // Rss; on a strictly-better lane, update best AND addr := Ru |
            // (i<<shift) (shift 1 for halves, 2 for words). Result word0 =
            // best (low 32 bits), word1 = addr. All comparisons in signed W64;
            // unsigned lanes are zero-extended (always >= 0) so signed-64 Cmp
            // is correct. No saturation -> no OVF.
            Opcode::A4_vrmaxh
            | Opcode::A4_vrmaxuh
            | Opcode::A4_vrminh
            | Opcode::A4_vrminuh
            | Opcode::A4_vrmaxw
            | Opcode::A4_vrmaxuw
            | Opcode::A4_vrminw
            | Opcode::A4_vrminuw => {
                let is_max = matches!(
                    op,
                    Opcode::A4_vrmaxh | Opcode::A4_vrmaxuh | Opcode::A4_vrmaxw | Opcode::A4_vrmaxuw
                );
                let uns = matches!(
                    op,
                    Opcode::A4_vrmaxuh
                        | Opcode::A4_vrminuh
                        | Opcode::A4_vrmaxuw
                        | Opcode::A4_vrminuw
                );
                let is_word = matches!(
                    op,
                    Opcode::A4_vrmaxw | Opcode::A4_vrmaxuw | Opcode::A4_vrminw | Opcode::A4_vrminuw
                );
                let (bits, lanes, idx_shift): (u8, u32, i64) =
                    if is_word { (32, 2, 2) } else { (16, 4, 1) };
                let signed = !uns;
                let src = self.read_pair(self.field(b's'));
                let accp = self.read_pair(rx_n);
                // best = lane 0-width of Rxx word0, sign/zero-extended to W64.
                let best = {
                    let v = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: v,
                        src: accp,
                        lsb: 0,
                        width_bits: bits,
                        sign_extend: signed,
                        op_width: OpWidth::W64,
                    });
                    v
                };
                // addr = Rxx word1 (low 32 bits).
                let addr = {
                    let v = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: v,
                        src: accp,
                        lsb: 32,
                        width_bits: 32,
                        sign_extend: false,
                        op_width: OpWidth::W32,
                    });
                    v
                };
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
                    // better = max ? best < lane : best > lane.
                    self.emit(OpKind::Cmp {
                        src1: best,
                        src2: SrcOperand::Reg(lane),
                        width: OpWidth::W64,
                    });
                    let better = self.ctx.alloc_vreg();
                    self.emit(OpKind::SetCC {
                        dst: better,
                        cond: if is_max {
                            Condition::Slt
                        } else {
                            Condition::Sgt
                        },
                        width: OpWidth::W64,
                    });
                    // best = better ? lane : best.
                    let nbest = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: nbest,
                        cond: better,
                        src_true: lane,
                        src_false: best,
                        width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: best,
                        src: SrcOperand::Reg(nbest),
                        width: OpWidth::W64,
                    });
                    // cand_addr = Ru | (i << idx_shift).
                    let cand = self.ctx.alloc_vreg();
                    self.emit(OpKind::Or {
                        dst: cand,
                        src1: ru,
                        src2: SrcOperand::Imm((i as i64) << idx_shift),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let naddr = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: naddr,
                        cond: better,
                        src_true: cand,
                        src_false: addr,
                        width: OpWidth::W32,
                    });
                    self.emit(OpKind::Mov {
                        dst: addr,
                        src: SrcOperand::Reg(naddr),
                        width: OpWidth::W32,
                    });
                }
                // Pack: word0 = best (low 32 bits), word1 = addr.
                let acc = self.w64_zero();
                let n1 = {
                    let r = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: r,
                        dst_in: acc,
                        src: best,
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
                        src: addr,
                        lsb: 32,
                        width_bits: 32,
                        op_width: OpWidth::W64,
                    });
                    r
                };
                self.write_pair(rx_n, n2);
            }

            // REGISTER-PAIR EXTRACT / INSERT (S2/S4 *_rp)
            // width  = Rtt[37:32]  (6 bits, 0..63)        [runtime]
            // offset = sxtn(7, Rtt[6:0])  in [-64, 63]    [runtime]
            // extract: shifted = bidir_lshiftr(src, offset); then zxtn/sxtn to
            //          `width` bits. insert: deposit `width` low bits of Rs at
            //          bit `offset` into the OLD Rx (width==0 -> mask 0 -> Rx
            //          unchanged; offset<0 -> result 0). Composed with runtime
            //          Shl/Shr + Select + runtime masks. No saturation -> no OVF.
            Opcode::S2_extractu_rp
            | Opcode::S2_extractup_rp
            | Opcode::S4_extract_rp
            | Opcode::S4_extractp_rp
            | Opcode::S2_insert_rp
            | Opcode::S2_insertp_rp => {
                let is_pair = matches!(
                    op,
                    Opcode::S2_extractup_rp | Opcode::S4_extractp_rp | Opcode::S2_insertp_rp
                );
                let is_insert = matches!(op, Opcode::S2_insert_rp | Opcode::S2_insertp_rp);
                let is_signed = matches!(op, Opcode::S4_extract_rp | Opcode::S4_extractp_rp);
                let rtt = self.read_pair(self.field(b't'));
                // width = Rtt[37:32] (low 6 bits of word1).
                let width = {
                    let v = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: v,
                        src: rtt,
                        lsb: 32,
                        width_bits: 6,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    v
                };
                // offset = sxtn(7, Rtt[6:0]) -> signed, in a W64 temp.
                let offset = {
                    let v = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: v,
                        src: rtt,
                        lsb: 0,
                        width_bits: 7,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    v
                };
                // offset < 0 ?
                self.emit(OpKind::Cmp {
                    src1: offset,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                let off_neg = self.ctx.alloc_vreg();
                self.emit(OpKind::SetCC {
                    dst: off_neg,
                    cond: Condition::Slt,
                    width: OpWidth::W64,
                });
                // mask = (1 << width) - 1 (W64). width 0..63 -> exact zxtn mask.
                let one = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: one,
                    src: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                });
                let one_sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: one_sh,
                    src: one,
                    amount: SrcOperand::Reg(width),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let mask = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: mask,
                    src1: one_sh,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });

                if !is_insert {
                    // ----- EXTRACT -----
                    // src value (zero-extended Rs / the Rss pair) in W64.
                    let src = if is_pair {
                        self.read_pair(self.field(b's'))
                    } else {
                        let z = self.ctx.alloc_vreg();
                        self.emit(OpKind::ZeroExtend {
                            dst: z,
                            src: rs,
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        z
                    };
                    // bidir_lshiftr(src, offset):
                    //   offset>=0: src >> offset
                    //   offset<0 : (src << (-offset-1)) << 1
                    let right = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: right,
                        src,
                        amount: SrcOperand::Reg(offset),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    // s = -offset - 1 (only meaningful when offset<0).
                    let negoff = self.ctx.alloc_vreg();
                    self.emit(OpKind::Neg {
                        dst: negoff,
                        src: offset,
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let s = self.ctx.alloc_vreg();
                    self.emit(OpKind::Sub {
                        dst: s,
                        src1: negoff,
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let lsh = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: lsh,
                        src,
                        amount: SrcOperand::Reg(s),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let left = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: left,
                        src: lsh,
                        amount: SrcOperand::Imm(1),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let shifted = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: shifted,
                        cond: off_neg,
                        src_true: left,
                        src_false: right,
                        width: OpWidth::W64,
                    });
                    // masked = shifted & mask (zxtn).
                    let masked = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: masked,
                        src1: shifted,
                        src2: SrcOperand::Reg(mask),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let result = if is_signed {
                        // sxtn: sign-bit = mask ^ (mask >> 1) (handles width 0).
                        let mask_sh = self.ctx.alloc_vreg();
                        self.emit(OpKind::Shr {
                            dst: mask_sh,
                            src: mask,
                            amount: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        let sign_bit = self.ctx.alloc_vreg();
                        self.emit(OpKind::Xor {
                            dst: sign_bit,
                            src1: mask,
                            src2: SrcOperand::Reg(mask_sh),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        // is_neg = (masked & sign_bit) != 0.
                        let andv = self.ctx.alloc_vreg();
                        self.emit(OpKind::And {
                            dst: andv,
                            src1: masked,
                            src2: SrcOperand::Reg(sign_bit),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        self.emit(OpKind::Cmp {
                            src1: andv,
                            src2: SrcOperand::Imm(0),
                            width: OpWidth::W64,
                        });
                        let is_neg = self.ctx.alloc_vreg();
                        self.emit(OpKind::SetCC {
                            dst: is_neg,
                            cond: Condition::Ne,
                            width: OpWidth::W64,
                        });
                        // ext = masked | ~mask.
                        let notmask = self.ctx.alloc_vreg();
                        self.emit(OpKind::Not {
                            dst: notmask,
                            src: mask,
                            width: OpWidth::W64,
                        });
                        let ext = self.ctx.alloc_vreg();
                        self.emit(OpKind::Or {
                            dst: ext,
                            src1: masked,
                            src2: SrcOperand::Reg(notmask),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Select {
                            dst: r,
                            cond: is_neg,
                            src_true: ext,
                            src_false: masked,
                            width: OpWidth::W64,
                        });
                        r
                    } else {
                        masked
                    };
                    if is_pair {
                        self.write_pair(rd_n, result);
                    } else {
                        self.set_r(result);
                    }
                } else {
                    // ----- INSERT -----
                    // offset<0 -> result 0 (whole reg/pair). Otherwise:
                    //   x = (old_x & ~(mask << off)) | ((src & mask) << off)
                    let src = if is_pair {
                        self.read_pair(self.field(b's'))
                    } else {
                        let z = self.ctx.alloc_vreg();
                        self.emit(OpKind::ZeroExtend {
                            dst: z,
                            src: rs,
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        z
                    };
                    let oldx = if is_pair {
                        self.read_pair(rx_n)
                    } else {
                        let z = self.ctx.alloc_vreg();
                        self.emit(OpKind::ZeroExtend {
                            dst: z,
                            src: rx,
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        z
                    };
                    // shifted_mask = mask << offset (offset>=0 path).
                    let smask = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: smask,
                        src: mask,
                        amount: SrcOperand::Reg(offset),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let not_smask = self.ctx.alloc_vreg();
                    self.emit(OpKind::Not {
                        dst: not_smask,
                        src: smask,
                        width: OpWidth::W64,
                    });
                    let cleared = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: cleared,
                        src1: oldx,
                        src2: SrcOperand::Reg(not_smask),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let src_masked = self.ctx.alloc_vreg();
                    self.emit(OpKind::And {
                        dst: src_masked,
                        src1: src,
                        src2: SrcOperand::Reg(mask),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let src_sh = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: src_sh,
                        src: src_masked,
                        amount: SrcOperand::Reg(offset),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let combined = self.ctx.alloc_vreg();
                    self.emit(OpKind::Or {
                        dst: combined,
                        src1: cleared,
                        src2: SrcOperand::Reg(src_sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    // offset<0 -> 0.
                    let zero = self.w64_zero();
                    let result = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: result,
                        cond: off_neg,
                        src_true: zero,
                        src_false: combined,
                        width: OpWidth::W64,
                    });
                    if is_pair {
                        self.write_pair(rx_n, result);
                    } else {
                        self.emit(OpKind::Mov {
                            dst: rx,
                            src: SrcOperand::Reg(result),
                            width: OpWidth::W32,
                        });
                    }
                }
            }

            // carry-less (GF(2)) polynomial multiply
            // pmpyw: Rdd = pmpyw(Rs, Rt) — one 32x32 -> 64-bit carry-less product.
            // pmpyw_acc: Rxx ^= pmpyw(Rs, Rt) — XOR into the existing pair.
            // vpmpyh: Rdd = vpmpyh(Rs, Rt) — two 16x16 -> 32-bit carry-less,
            //         interleaved into the dst pair. vpmpyh_acc XORs into Rxx.
            Opcode::M4_pmpyw | Opcode::M4_pmpyw_acc | Opcode::M4_vpmpyh | Opcode::M4_vpmpyh_acc => {
                let acc = matches!(op, Opcode::M4_pmpyw_acc | Opcode::M4_vpmpyh_acc);
                let (elem_bits, lanes) = match op {
                    Opcode::M4_pmpyw | Opcode::M4_pmpyw_acc => (32u8, 1u8),
                    _ => (16u8, 2u8),
                };
                // Destination pair is Rxx for the _acc forms, Rdd otherwise.
                let dst_base = if acc { rx_n } else { rd_n } & !1;
                self.emit(OpKind::ClMul {
                    dst: self.lifter.hex_reg(dst_base),
                    dst_hi: Some(self.lifter.hex_reg(dst_base + 1)),
                    src1: SrcOperand::Reg(rs),
                    src2: SrcOperand::Reg(rt),
                    elem_bits,
                    lanes,
                    acc,
                });
            }

            // M7 wide complex multiply (32x32, i128 acc, :<<1, :sat[,:rnd])
            // Per the sem call sites: m7_wcmpy(ctx, d, add, w0, w1, w2, w3, rnd).
            Opcode::M7_wcmpyrw
            | Opcode::M7_wcmpyrwc
            | Opcode::M7_wcmpyiw
            | Opcode::M7_wcmpyiwc
            | Opcode::M7_wcmpyrw_rnd
            | Opcode::M7_wcmpyrwc_rnd
            | Opcode::M7_wcmpyiw_rnd
            | Opcode::M7_wcmpyiwc_rnd => {
                let (add, w0, w1, w2, w3, rnd) = match op {
                    Opcode::M7_wcmpyrw => (false, 0, 0, 1, 1, false),
                    Opcode::M7_wcmpyrwc => (true, 0, 0, 1, 1, false),
                    Opcode::M7_wcmpyiw => (true, 0, 1, 1, 0, false),
                    Opcode::M7_wcmpyiwc => (false, 1, 0, 0, 1, false),
                    Opcode::M7_wcmpyrw_rnd => (false, 0, 0, 1, 1, true),
                    Opcode::M7_wcmpyrwc_rnd => (true, 0, 0, 1, 1, true),
                    Opcode::M7_wcmpyiw_rnd => (true, 0, 1, 1, 0, true),
                    Opcode::M7_wcmpyiwc_rnd => (false, 1, 0, 0, 1, true),
                    _ => unreachable!(),
                };
                let ss = self.field(b's') & !1;
                let tt = self.field(b't') & !1;
                self.emit(OpKind::CmpyW128Sat {
                    dst: rd,
                    rss_lo: self.lifter.hex_reg(ss),
                    rss_hi: self.lifter.hex_reg(ss + 1),
                    rtt_lo: self.lifter.hex_reg(tt),
                    rtt_hi: self.lifter.hex_reg(tt + 1),
                    w0,
                    w1,
                    w2,
                    w3,
                    add,
                    rnd,
                });
            }

            // register-amount saturating shift (fSAT_ORIG_SHL)
            Opcode::S2_asl_r_r_sat | Opcode::S2_asr_r_r_sat => {
                self.emit(OpKind::SatOrigShl {
                    dst: rd,
                    src: SrcOperand::Reg(rs),
                    amount: SrcOperand::Reg(rt),
                    right: matches!(op, Opcode::S2_asr_r_r_sat),
                    width: OpWidth::W32,
                });
            }

            _ => return false,
        }
        true
    }
}
