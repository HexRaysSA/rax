//! Halfword product scaling, rounding, saturation and accumulation.

use super::{OpcodeEmitter, Registers};
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{OpWidth, SrcOperand, VReg};

impl OpcodeEmitter<'_> {
    // Signed 16x16 product (full i64) of half `sh` of `rs` and half `th` of
    // `rt`, optionally `:<<1` scaled. `sh`/`th` select the HIGH half (true)
    // vs LOW half (false). Mirrors `mpy16ss(get_half(rs,..), get_half(rt,..))`.
    pub(super) fn cmpy_prod16(&mut self, sh: bool, th: bool, s1: bool) -> VReg {
        let Registers { rs, rt, .. } = self.regs;
        let ha = self.half_ext(rs, sh, false);
        let hb = self.half_ext(rt, th, false);
        let wa = self.word_se_w64(ha);
        let wb = self.word_se_w64(hb);
        let p = self.ctx.alloc_vreg();
        self.emit(OpKind::MulS {
            dst_lo: p,
            dst_hi: None,
            src1: wa,
            src2: SrcOperand::Reg(wb),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        if s1 {
            let s = self.ctx.alloc_vreg();
            self.emit(OpKind::Shl {
                dst: s,
                src: p,
                amount: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            });
            s
        } else {
            p
        }
    }

    // Signed 32x16 product (full i64) of word lane `w` (0/1) of the Rss pair
    // (even base `base`) and half `th` (high=true) of `rt`. Mirrors
    // `mpy3216ss(get_word(rss,w), get_half(rt,th))`: word is `Rss as i32`,
    // half is `Rt as i16`, product fits i64.
    pub(super) fn mpy3216_w64(&mut self, base: u8, w: u8, th: bool) -> VReg {
        let Registers { rt, .. } = self.regs;
        let word = self.word_se_w64(self.lifter.hex_reg((base & !1) + w));
        let h = self.half_ext(rt, th, false);
        let hw = self.word_se_w64(h);
        let p = self.ctx.alloc_vreg();
        self.emit(OpKind::MulS {
            dst_lo: p,
            dst_hi: None,
            src1: word,
            src2: SrcOperand::Reg(hw),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        p
    }

    // Multiply the selected halves, optionally scale by two and accumulate.
    // Rounding and saturating variants use mpy16_sr.
    //   sh/th: select Rs/Rt high half (true) vs low half (false).
    //   uns:    unsigned halves (mpyu/mpyud) vs signed (mpy/mpyd).
    //   s1:     fSCALE(1,..) — left-shift the product by one.
    //   accumulate: 0 = Set (Rd=prod), 1 = Add (Rx+=), 2 = Sub (Rx-=).
    //   wide:   64-bit Rdd/Rxx (mpyd/mpyud) vs 32-bit Rd/Rx.
    // For the wide form the full product is built in W64 so the `:<<1` and
    // accumulate stay exact; the narrow form keeps low-32 arithmetic.
    pub(super) fn mpy16(
        &mut self,
        sh: bool,
        th: bool,
        uns: bool,
        s1: bool,
        accumulate: u8,
        wide: bool,
    ) {
        let Registers {
            rs,
            rt,
            rd_n,
            rx_n,
            rx,
            ..
        } = self.regs;
        let ha = self.half_ext(rs, sh, uns);
        let hb = self.half_ext(rt, th, uns);
        if wide {
            // Widen the (already 16-bit-valued, 32-bit) halves to 64 and
            // multiply: signed for mpyd, unsigned for mpyud.
            let wa = self.ctx.alloc_vreg();
            let wb = self.ctx.alloc_vreg();
            if uns {
                self.emit(OpKind::ZeroExtend {
                    dst: wa,
                    src: ha,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::ZeroExtend {
                    dst: wb,
                    src: hb,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
            } else {
                self.emit(OpKind::SignExtend {
                    dst: wa,
                    src: ha,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::SignExtend {
                    dst: wb,
                    src: hb,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
            }
            let prod = self.ctx.alloc_vreg();
            if uns {
                self.emit(OpKind::MulU {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: wa,
                    src2: SrcOperand::Reg(wb),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
            } else {
                self.emit(OpKind::MulS {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: wa,
                    src2: SrcOperand::Reg(wb),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
            }
            let scaled = if s1 {
                let s = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: s,
                    src: prod,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                s
            } else {
                prod
            };
            if accumulate == 0 {
                self.write_pair(rd_n, scaled);
            } else {
                let acc = self.read_pair(rx_n);
                let r = self.ctx.alloc_vreg();
                if accumulate == 1 {
                    self.emit(OpKind::Add {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(scaled),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::Sub {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(scaled),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                }
                self.write_pair(rx_n, r);
            }
        } else {
            // Narrow 32-bit form: low-32 product (signed/unsigned agree on
            // low 32 bits), optional `:<<1`, optional accumulate.
            let prod = self.ctx.alloc_vreg();
            self.emit(OpKind::MulU {
                dst_lo: prod,
                dst_hi: None,
                src1: ha,
                src2: SrcOperand::Reg(hb),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            });
            let scaled = if s1 {
                let s = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: s,
                    src: prod,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                s
            } else {
                prod
            };
            if accumulate == 0 {
                self.set_r(scaled);
            } else if accumulate == 1 {
                self.emit(OpKind::Add {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(scaled),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            } else {
                self.emit(OpKind::Sub {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(scaled),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
        }
    }

    // Preserve the full pre-clamp value in W64 so SatN can set USR.OVF.
    //   sh/th: select Rs/Rt high (true) vs low (false) half.
    //   s1:     fSCALE(1,..) — left-shift the product by one.
    //   accumulate: 0 = Set (Rd=), 1 = Add (Rx+=), 2 = Sub (Rx-=).
    //   rnd:    fROUND — add 0x8000 (only with Acc::Set per the sem).
    //   sat:    fSAT — signed-32 saturate with USR:OVF (set_ovf:true).
    //   wide:   64-bit Rdd/Rxx result (mpyd_rnd) vs 32-bit Rd/Rx.
    // All these forms are signed 16x16 (`M2_mpy*`, never `mpyu`).
    pub(super) fn mpy16_sr(
        &mut self,
        sh: bool,
        th: bool,
        s1: bool,
        accumulate: u8,
        rnd: bool,
        sat: bool,
        wide: bool,
    ) {
        let Registers {
            rs,
            rt,
            rd_n,
            rx_n,
            rx,
            ..
        } = self.regs;
        // Signed 16-bit halves, sign-extended to W32 then to W64 so the
        // 16x16 product and any `:<<1`/accumulate stay exact in i64.
        let ha = self.half_ext(rs, sh, false);
        let hb = self.half_ext(rt, th, false);
        let wa = self.ctx.alloc_vreg();
        let wb = self.ctx.alloc_vreg();
        self.emit(OpKind::SignExtend {
            dst: wa,
            src: ha,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        });
        self.emit(OpKind::SignExtend {
            dst: wb,
            src: hb,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        });
        let prod = self.ctx.alloc_vreg();
        self.emit(OpKind::MulS {
            dst_lo: prod,
            dst_hi: None,
            src1: wa,
            src2: SrcOperand::Reg(wb),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        let scaled = if s1 {
            let s = self.ctx.alloc_vreg();
            self.emit(OpKind::Shl {
                dst: s,
                src: prod,
                amount: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            });
            s
        } else {
            prod
        };
        // Combine with accumulator / rounding constant -> full i64 value.
        let val = if accumulate == 0 {
            if rnd {
                let v = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: v,
                    src1: scaled,
                    src2: SrcOperand::Imm(0x8000),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                v
            } else {
                scaled
            }
        } else {
            // Read OLD Rx, sign-extended s32 -> W64 (the sem uses
            // `Rx as i32 as i64`), then add/sub the scaled product.
            let acc = self.ctx.alloc_vreg();
            self.emit(OpKind::SignExtend {
                dst: acc,
                src: rx,
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            });
            let v = self.ctx.alloc_vreg();
            if accumulate == 1 {
                self.emit(OpKind::Add {
                    dst: v,
                    src1: acc,
                    src2: SrcOperand::Reg(scaled),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
            } else {
                self.emit(OpKind::Sub {
                    dst: v,
                    src1: acc,
                    src2: SrcOperand::Reg(scaled),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
            }
            v
        };
        // fSAT (signed-32, sticky OVF) when present.
        let result = if sat {
            let r = self.ctx.alloc_vreg();
            self.emit(OpKind::SatN {
                dst: r,
                src: SrcOperand::Reg(val),
                sat_bits: 32,
                signed: true,
                set_ovf: true,
                width: OpWidth::W64,
            });
            r
        } else {
            val
        };
        if wide {
            self.write_pair(if accumulate == 0 { rd_n } else { rx_n }, result);
        } else if accumulate == 0 {
            self.set_r(result);
        } else {
            self.emit(OpKind::Mov {
                dst: rx,
                src: SrcOperand::Reg(result),
                width: OpWidth::W32,
            });
        }
    }

    // One halfword lane of the SIMD vmpy2/vmac2 family. Computes the
    // signed[*unsigned] 16x16 product of half `lane` of Rs/Rt as a full
    // i64 (so `:<<1` and accumulate stay exact), optionally accumulates the
    // sign-extended s32 lane of the Rxx pair, optionally saturates to s32
    // with sticky USR:OVF, and returns the resulting W64 temp.
    //   lane: 0 -> low half, 1 -> high half.
    //   uns:  Rt half is unsigned (vmpy2su / vmac2su).
    //   s1:   fSCALE(1,..).
    //   acc:  accumulate the old word lane `lane` of the Rxx pair.
    //   sat:  fSAT (signed-32, set_ovf:true).
    pub(super) fn vmpy2_lane(
        &mut self,
        lane: u8,
        uns: bool,
        s1: bool,
        accumulate: bool,
        sat: bool,
    ) -> VReg {
        let Registers { rs, rt, rx_n, .. } = self.regs;
        let high = lane == 1;
        let ha = self.half_ext(rs, high, false);
        let hb = self.half_ext(rt, high, uns);
        let wa = self.ctx.alloc_vreg();
        let wb = self.ctx.alloc_vreg();
        self.emit(OpKind::SignExtend {
            dst: wa,
            src: ha,
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
        });
        // Zero-extend the unsigned Rt half (already masked to 16 bits by
        // half_ext for the unsigned case); sign-extend otherwise.
        if uns {
            self.emit(OpKind::ZeroExtend {
                dst: wb,
                src: hb,
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            });
        } else {
            self.emit(OpKind::SignExtend {
                dst: wb,
                src: hb,
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            });
        }
        let prod = self.ctx.alloc_vreg();
        self.emit(OpKind::MulS {
            dst_lo: prod,
            dst_hi: None,
            src1: wa,
            src2: SrcOperand::Reg(wb),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        let scaled = if s1 {
            let s = self.ctx.alloc_vreg();
            self.emit(OpKind::Shl {
                dst: s,
                src: prod,
                amount: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            });
            s
        } else {
            prod
        };
        let val = if accumulate {
            // Old word lane `lane` of Rxx, sign-extended s32 -> W64.
            let acc = self.ctx.alloc_vreg();
            self.emit(OpKind::SignExtend {
                dst: acc,
                src: self.lifter.hex_reg((rx_n & !1) + lane),
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            });
            let v = self.ctx.alloc_vreg();
            self.emit(OpKind::Add {
                dst: v,
                src1: acc,
                src2: SrcOperand::Reg(scaled),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            });
            v
        } else {
            scaled
        };
        if sat {
            let r = self.ctx.alloc_vreg();
            self.emit(OpKind::SatN {
                dst: r,
                src: SrcOperand::Reg(val),
                sat_bits: 32,
                signed: true,
                set_ovf: true,
                width: OpWidth::W64,
            });
            r
        } else {
            val
        }
    }

    // Full SIMD vmpy2/vmac2 op: two independent halfword lanes -> the
    // even/odd words of the destination pair. For `acc` the destination is
    // the in-place Rxx pair; otherwise the fresh Rdd pair.
    pub(super) fn vmpy2(&mut self, uns: bool, s1: bool, acc: bool, sat: bool) {
        let Registers { rd_n, rx_n, .. } = self.regs;
        let w0 = self.vmpy2_lane(0, uns, s1, acc, sat);
        let w1 = self.vmpy2_lane(1, uns, s1, acc, sat);
        let base = if acc { rx_n } else { rd_n } & !1;
        self.emit(OpKind::Mov {
            dst: self.lifter.hex_reg(base),
            src: SrcOperand::Reg(w0),
            width: OpWidth::W32,
        });
        self.emit(OpKind::Mov {
            dst: self.lifter.hex_reg(base + 1),
            src: SrcOperand::Reg(w1),
            width: OpWidth::W32,
        });
    }

    // Packed-halfword vmpy2 (`:rnd:sat` -> single Rd). Per lane:
    // h = sat32(prod[<<1] + 0x8000); the result word's half N = h[31:16].
    // Bits[31:16] of a sat32 value = (h >> 16) as a 16-bit lane; we pack
    // lane0 into Rd[15:0] and lane1 into Rd[31:16].
    pub(super) fn vmpy2_pack(&mut self, s1: bool) {
        let Registers { rs, rt, .. } = self.regs;
        let r = self.ctx.alloc_vreg();
        self.emit(OpKind::Mov {
            dst: r,
            src: SrcOperand::Imm(0),
            width: OpWidth::W32,
        });
        for lane in 0u8..2 {
            // sat32(prod[<<1] + 0x8000) in a W64 temp.
            let high = lane == 1;
            let ha = self.half_ext(rs, high, false);
            let hb = self.half_ext(rt, high, false);
            let wa = self.ctx.alloc_vreg();
            let wb = self.ctx.alloc_vreg();
            self.emit(OpKind::SignExtend {
                dst: wa,
                src: ha,
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            });
            self.emit(OpKind::SignExtend {
                dst: wb,
                src: hb,
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            });
            let prod = self.ctx.alloc_vreg();
            self.emit(OpKind::MulS {
                dst_lo: prod,
                dst_hi: None,
                src1: wa,
                src2: SrcOperand::Reg(wb),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            });
            let scaled = if s1 {
                let s = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: s,
                    src: prod,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                s
            } else {
                prod
            };
            let rnd = self.ctx.alloc_vreg();
            self.emit(OpKind::Add {
                dst: rnd,
                src1: scaled,
                src2: SrcOperand::Imm(0x8000),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            });
            let sat = self.ctx.alloc_vreg();
            self.emit(OpKind::SatN {
                dst: sat,
                src: SrcOperand::Reg(rnd),
                sat_bits: 32,
                signed: true,
                set_ovf: true,
                width: OpWidth::W64,
            });
            // half N of Rd = bits[31:16] of the sat32 value.
            let hi16 = self.ctx.alloc_vreg();
            self.emit(OpKind::Shr {
                dst: hi16,
                src: sat,
                amount: SrcOperand::Imm(16),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            });
            self.emit(OpKind::Bfi {
                dst: r,
                dst_in: r,
                src: hi16,
                lsb: lane * 16,
                width_bits: 16,
                op_width: OpWidth::W32,
            });
        }
        self.set_r(r);
    }
}
