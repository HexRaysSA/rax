//! Saturating conversions, bit permutations, CABAC and system hints.

use super::{OpcodeEmitter, Registers};
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::OpKind;
use crate::ir::types::{Condition, FenceKind, OpWidth, SrcOperand};
use rax_model_hexagon::opcode::Opcode;

impl OpcodeEmitter<'_> {
    pub(super) fn pack(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs,
            rt,
            rd_n,
            rx_n,
            rx,
            ..
        } = self.regs;
        match op {
            // vector saturate + pack to byte/half (set USR:OVF)
            // Source is the Rss pair; each lane is SIGNED-extracted, then
            // sat_n (signed) / satu_n (unsigned) to the narrow width with the
            // FULL pre-clamp value fed to SatN (set_ovf:true), then packed into
            // the half-width lane of the 32-bit Rd. Lane order == sem.
            //   vsathb : 4 signed halves -> signed byte   -> Rd bytes
            //   vsathub: 4 signed halves -> unsigned byte -> Rd bytes
            //   vsatwh : 2 signed words  -> signed half    -> Rd halves
            //   vsatwuh: 2 signed words  -> unsigned half  -> Rd halves
            Opcode::S2_vsathb | Opcode::S2_vsathub | Opcode::S2_vsatwh | Opcode::S2_vsatwuh => {
                let src = self.read_pair(self.field(b's'));
                // (src_lane_bits, dst_lane_bits, lanes, sat_signed)
                let (sbits, dbits, lanes, ssign) = match op {
                    Opcode::S2_vsathb => (16u8, 8u8, 4u32, true),
                    Opcode::S2_vsathub => (16, 8, 4, false),
                    Opcode::S2_vsatwh => (32, 16, 2, true),
                    _ => (32, 16, 2, false), // vsatwuh
                };
                let acc = self.w64_zero();
                for i in 0..lanes {
                    // get_{half,word}(src, i) is SIGNED.
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src,
                        lsb: (i as u8) * sbits,
                        width_bits: sbits,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let sat = self.ctx.alloc_vreg();
                    self.emit(OpKind::SatN {
                        dst: sat,
                        src: SrcOperand::Reg(lane),
                        sat_bits: dbits,
                        signed: ssign,
                        set_ovf: true,
                        width: OpWidth::W64,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: sat,
                        lsb: (i as u8) * dbits,
                        width_bits: dbits,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.set_r(acc);
            }

            // ---- vector saturate, NO pack (each saturated lane kept in its
            // own SOURCE-width slot of the Rdd pair) ----
            //   vsathb_nopack : 4 halves -> sat signed byte   -> set_half lanes
            //   vsathub_nopack: 4 halves -> sat unsigned byte -> set_half lanes
            //   vsatwh_nopack : 2 words  -> sat signed half   -> set_word lanes
            //   vsatwuh_nopack: 2 words  -> sat unsigned half -> set_word lanes
            Opcode::S2_vsathb_nopack
            | Opcode::S2_vsathub_nopack
            | Opcode::S2_vsatwh_nopack
            | Opcode::S2_vsatwuh_nopack => {
                let src = self.read_pair(self.field(b's'));
                // (src/slot lane bits, sat bits, lanes, sat signed)
                let (sbits, dbits, lanes, ssign) = match op {
                    Opcode::S2_vsathb_nopack => (16u8, 8u8, 4u32, true),
                    Opcode::S2_vsathub_nopack => (16, 8, 4, false),
                    Opcode::S2_vsatwh_nopack => (32, 16, 2, true),
                    _ => (32, 16, 2, false), // vsatwuh_nopack
                };
                let acc = self.w64_zero();
                for i in 0..lanes {
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src,
                        lsb: (i as u8) * sbits,
                        width_bits: sbits,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let sat = self.ctx.alloc_vreg();
                    self.emit(OpKind::SatN {
                        dst: sat,
                        src: SrcOperand::Reg(lane),
                        sat_bits: dbits,
                        signed: ssign,
                        set_ovf: true,
                        width: OpWidth::W64,
                    });
                    // The sem deposits `v = ctx.sat_n(..) as u64` into the FULL
                    // source-width lane via set_half/set_word, i.e. the low
                    // `sbits` bits of the SIGN-EXTENDED clamped value (a negative
                    // signed-clamp result keeps its sign bits up to the slot
                    // width). The SatN result temp already holds that sign-
                    // extended value in W64, so deposit `sbits` bits of it
                    // directly (NOT masked to the narrow sat width).
                    let _ = dbits;
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: sat,
                        lsb: (i as u8) * sbits,
                        width_bits: sbits,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // scalar (single-register) saturate + pack of 2 halves
            //   svsathb : 2 signed halves of Rs -> sat SIGNED byte   -> Rd[0..2]
            //   svsathub: 2 signed halves of Rs -> sat UNSIGNED byte -> Rd[0..2]
            Opcode::S2_svsathb | Opcode::S2_svsathub => {
                let ssign = matches!(op, Opcode::S2_svsathb);
                let acc = self.w64_zero();
                for i in 0..2u32 {
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src: rs,
                        lsb: (i as u8) * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let sat = self.ctx.alloc_vreg();
                    self.emit(OpKind::SatN {
                        dst: sat,
                        src: SrcOperand::Reg(lane),
                        sat_bits: 8,
                        signed: ssign,
                        set_ovf: true,
                        width: OpWidth::W64,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: sat,
                        lsb: (i as u8) * 8,
                        width_bits: 8,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.set_r(acc);
            }

            // asr halves then saturate to unsigned byte (+ optional rnd)
            //   asrhub_sat    : satu_n((h >> sh), 8)            -> Rd bytes
            //   asrhub_rnd_sat: satu_n(((h >> sh) + 1) >> 1, 8) -> Rd bytes
            // `h` is the SIGNED half (arithmetic >> via Sar). USR:OVF set on clamp.
            Opcode::S5_asrhub_sat | Opcode::S5_asrhub_rnd_sat => {
                let rnd = matches!(op, Opcode::S5_asrhub_rnd_sat);
                let src = self.read_pair(self.field(b's'));
                let sh = self.unsigned_imm(b'i') as i64;
                let acc = self.w64_zero();
                for i in 0..4u32 {
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src,
                        lsb: (i as u8) * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    // arithmetic shift right by sh (signed half).
                    let shifted = self.ctx.alloc_vreg();
                    self.emit(OpKind::Sar {
                        dst: shifted,
                        src: lane,
                        amount: SrcOperand::Imm(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let pre = if rnd {
                        // ((x) + 1) >> 1, arithmetic.
                        let p1 = self.ctx.alloc_vreg();
                        self.emit(OpKind::Add {
                            dst: p1,
                            src1: shifted,
                            src2: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        let r = self.ctx.alloc_vreg();
                        self.emit(OpKind::Sar {
                            dst: r,
                            src: p1,
                            amount: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        r
                    } else {
                        shifted
                    };
                    let sat = self.ctx.alloc_vreg();
                    self.emit(OpKind::SatN {
                        dst: sat,
                        src: SrcOperand::Reg(pre),
                        sat_bits: 8,
                        signed: false,
                        set_ovf: true,
                        width: OpWidth::W64,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: sat,
                        lsb: (i as u8) * 8,
                        width_bits: 8,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.set_r(acc);
            }

            // asr halves with rounding, NO saturate (pair out)
            // S5_vasrhrnd: lane i = (((h_i >> sh) + 1) >> 1), kept in half slot.
            Opcode::S5_vasrhrnd => {
                let src = self.read_pair(self.field(b's'));
                let sh = self.unsigned_imm(b'i') as i64;
                let acc = self.w64_zero();
                for i in 0..4u32 {
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src,
                        lsb: (i as u8) * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let shifted = self.ctx.alloc_vreg();
                    self.emit(OpKind::Sar {
                        dst: shifted,
                        src: lane,
                        amount: SrcOperand::Imm(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let p1 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Add {
                        dst: p1,
                        src1: shifted,
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let rounded = self.ctx.alloc_vreg();
                    self.emit(OpKind::Sar {
                        dst: rounded,
                        src: p1,
                        amount: SrcOperand::Imm(1),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: rounded,
                        lsb: (i as u8) * 16,
                        width_bits: 16,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // round + pack words to halves
            // For each word lane i (signed): w = word + 0x8000; the result half i
            // = w[31:16].  vrndpackwhs additionally sat32(w) (set USR:OVF) BEFORE
            // taking bits[31:16].
            Opcode::S2_vrndpackwh | Opcode::S2_vrndpackwhs => {
                let sat = matches!(op, Opcode::S2_vrndpackwhs);
                let src = self.read_pair(self.field(b's'));
                let acc = self.w64_zero();
                for i in 0..2u32 {
                    // signed word lane i.
                    let lane = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: lane,
                        src,
                        lsb: (i as u8) * 32,
                        width_bits: 32,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let rnd = self.ctx.alloc_vreg();
                    self.emit(OpKind::Add {
                        dst: rnd,
                        src1: lane,
                        src2: SrcOperand::Imm(0x8000),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let w = if sat {
                        let s = self.ctx.alloc_vreg();
                        self.emit(OpKind::SatN {
                            dst: s,
                            src: SrcOperand::Reg(rnd),
                            sat_bits: 32,
                            signed: true,
                            set_ovf: true,
                            width: OpWidth::W64,
                        });
                        s
                    } else {
                        rnd
                    };
                    // half 1 of w = bits[31:16].
                    let hi = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: hi,
                        src: w,
                        lsb: 16,
                        width_bits: 16,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: hi,
                        lsb: (i as u8) * 16,
                        width_bits: 16,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.set_r(acc);
            }

            // bit permute / split
            // A4_bitspliti: Rdd = { Rs >> #sh (word1) ; zxtn(#sh, Rs) (word0) }.
            // A4_bitsplit : same but #sh = Rt & 0x1f (runtime).
            Opcode::A4_bitspliti => {
                let sh = (self.unsigned_imm(b'i') & 0x1f) as i64;
                // word1 = Rs >> sh (logical, 32-bit).
                let hi = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: hi,
                    src: rs,
                    amount: SrcOperand::Imm(sh),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // word0 = Rs & ((1<<sh)-1)  (sh in 0..31; sh==0 -> 0).
                let lo = self.ctx.alloc_vreg();
                let mask: i64 = if sh == 0 {
                    0
                } else {
                    ((1u64 << sh) - 1) as i64
                };
                self.emit(OpKind::And {
                    dst: lo,
                    src1: rs,
                    src2: SrcOperand::Imm(mask),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(rd_n & !1),
                    src: SrcOperand::Reg(lo),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg((rd_n & !1) + 1),
                    src: SrcOperand::Reg(hi),
                    width: OpWidth::W32,
                });
            }
            Opcode::A4_bitsplit => {
                // sh = zxtn(5, Rt) = Rt & 0x1f.
                let sh = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: sh,
                    src1: rt,
                    src2: SrcOperand::Imm(0x1f),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // word1 = Rs >> sh (logical, runtime amount).
                let hi = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: hi,
                    src: rs,
                    amount: SrcOperand::Reg(sh),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                // mask = (1u32 << sh) - 1, built at runtime via Shl + Sub.
                let one = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: one,
                    src: SrcOperand::Imm(1),
                    width: OpWidth::W32,
                });
                let one_sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: one_sh,
                    src: one,
                    amount: SrcOperand::Reg(sh),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let mask = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: mask,
                    src1: one_sh,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let lo = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: lo,
                    src1: rs,
                    src2: SrcOperand::Reg(mask),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(rd_n & !1),
                    src: SrcOperand::Reg(lo),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg((rd_n & !1) + 1),
                    src: SrcOperand::Reg(hi),
                    width: OpWidth::W32,
                });
            }

            // bit interleave / deinterleave of a 64-bit pair
            // interleave(odd=Rss.w1, even=Rss.w0): result bit 2i = even[i],
            // bit 2i+1 = odd[i].  deinterleave is the inverse (even bits -> w0,
            // odd bits -> w1).  Composed via the standard 5-stage shift/mask
            // butterfly (Hacker's Delight "perfect outer shuffle"); verified
            // against the sem reference for all-zero / all-one / mixed inputs.
            //
            //   spread(v):  v&=lo32; v=(v|v<<16)&M16; v=(v|v<<8)&M8;
            //               v=(v|v<<4)&M4; v=(v|v<<2)&M2; v=(v|v<<1)&M1
            //   interleave: spread(even) | (spread(odd) << 1)
            //   compress(v):v&=M1; v=(v|v>>1)&M2; v=(v|v>>2)&M4; v=(v|v>>4)&M8;
            //               v=(v|v>>8)&M16; v=(v|v>>16)&lo32
            //   deinterleave: (compress(mixed>>1) << 32) | compress(mixed)
            Opcode::S2_interleave => {
                const M16: i64 = 0x0000_FFFF_0000_FFFFu64 as i64;
                const M8: i64 = 0x00FF_00FF_00FF_00FFu64 as i64;
                const M4: i64 = 0x0F0F_0F0F_0F0F_0F0Fu64 as i64;
                const M2: i64 = 0x3333_3333_3333_3333u64 as i64;
                const M1: i64 = 0x5555_5555_5555_5555u64 as i64;
                let src = self.read_pair(self.field(b's'));
                // spread the low 32 bits of `inp` into even bit positions.
                macro_rules! spread {
                    ($inp:expr) => {{
                        let v0 = self.ctx.alloc_vreg();
                        self.emit(OpKind::And {
                            dst: v0,
                            src1: $inp,
                            src2: SrcOperand::Imm(0xFFFF_FFFF),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        let mut cur = v0;
                        for &(sh, mask) in &[(16i64, M16), (8, M8), (4, M4), (2, M2), (1, M1)] {
                            let sl = self.ctx.alloc_vreg();
                            self.emit(OpKind::Shl {
                                dst: sl,
                                src: cur,
                                amount: SrcOperand::Imm(sh),
                                width: OpWidth::W64,
                                flags: FlagUpdate::None,
                            });
                            let orr = self.ctx.alloc_vreg();
                            self.emit(OpKind::Or {
                                dst: orr,
                                src1: cur,
                                src2: SrcOperand::Reg(sl),
                                width: OpWidth::W64,
                                flags: FlagUpdate::None,
                            });
                            let m = self.ctx.alloc_vreg();
                            self.emit(OpKind::And {
                                dst: m,
                                src1: orr,
                                src2: SrcOperand::Imm(mask),
                                width: OpWidth::W64,
                                flags: FlagUpdate::None,
                            });
                            cur = m;
                        }
                        cur
                    }};
                }
                // even := low 32 bits of Rss (already in place).
                let e = spread!(src);
                // odd := high 32 bits of Rss -> shift down to low 32, spread.
                let odd_in = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: odd_in,
                    src,
                    amount: SrcOperand::Imm(32),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let o = spread!(odd_in);
                let o1 = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: o1,
                    src: o,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: r,
                    src1: e,
                    src2: SrcOperand::Reg(o1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }
            Opcode::S2_deinterleave => {
                const M16: i64 = 0x0000_FFFF_0000_FFFFu64 as i64;
                const M8: i64 = 0x00FF_00FF_00FF_00FFu64 as i64;
                const M4: i64 = 0x0F0F_0F0F_0F0F_0F0Fu64 as i64;
                const M2: i64 = 0x3333_3333_3333_3333u64 as i64;
                const M1: i64 = 0x5555_5555_5555_5555u64 as i64;
                let src = self.read_pair(self.field(b's'));
                // compress the even bit positions of `inp` into the low 32 bits.
                macro_rules! compress {
                    ($inp:expr) => {{
                        let v0 = self.ctx.alloc_vreg();
                        self.emit(OpKind::And {
                            dst: v0,
                            src1: $inp,
                            src2: SrcOperand::Imm(M1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        let mut cur = v0;
                        for &(sh, mask) in
                            &[(1i64, M2), (2, M4), (4, M8), (8, M16), (16, 0xFFFF_FFFFi64)]
                        {
                            let sr = self.ctx.alloc_vreg();
                            self.emit(OpKind::Shr {
                                dst: sr,
                                src: cur,
                                amount: SrcOperand::Imm(sh),
                                width: OpWidth::W64,
                                flags: FlagUpdate::None,
                            });
                            let orr = self.ctx.alloc_vreg();
                            self.emit(OpKind::Or {
                                dst: orr,
                                src1: cur,
                                src2: SrcOperand::Reg(sr),
                                width: OpWidth::W64,
                                flags: FlagUpdate::None,
                            });
                            let m = self.ctx.alloc_vreg();
                            self.emit(OpKind::And {
                                dst: m,
                                src1: orr,
                                src2: SrcOperand::Imm(mask),
                                width: OpWidth::W64,
                                flags: FlagUpdate::None,
                            });
                            cur = m;
                        }
                        cur
                    }};
                }
                let even = compress!(src);
                let shifted = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: shifted,
                    src,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let odd = compress!(shifted);
                let odd_hi = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: odd_hi,
                    src: odd,
                    amount: SrcOperand::Imm(32),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: r,
                    src1: even,
                    src2: SrcOperand::Reg(odd_hi),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }

            // pair->pair even/odd byte truncate-pack
            // S6_vtrunehb_ppp: Rdd byte i      = Rtt byte 2i   (i in 0..4)
            //                  Rdd byte i+4    = Rss byte 2i
            // S6_vtrunohb_ppp: like above but byte 2i+1 (odd).
            Opcode::S6_vtrunehb_ppp | Opcode::S6_vtrunohb_ppp => {
                let odd = matches!(op, Opcode::S6_vtrunohb_ppp);
                let rss = self.read_pair(self.field(b's'));
                let rtt = self.read_pair(self.field(b't'));
                let acc = self.w64_zero();
                let off = if odd { 1u8 } else { 0u8 };
                for i in 0..4u32 {
                    // low 4 dst bytes from Rtt.
                    let bt = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: bt,
                        src: rtt,
                        lsb: (2 * i as u8) * 8 + off * 8,
                        width_bits: 8,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    let n1 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: n1,
                        dst_in: acc,
                        src: bt,
                        lsb: (i as u8) * 8,
                        width_bits: 8,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(n1),
                        width: OpWidth::W64,
                    });
                    // high 4 dst bytes from Rss.
                    let bs = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: bs,
                        src: rss,
                        lsb: (2 * i as u8) * 8 + off * 8,
                        width_bits: 8,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    let n2 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: n2,
                        dst_in: acc,
                        src: bs,
                        lsb: (i as u8 + 4) * 8,
                        width_bits: 8,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(n2),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rd_n, acc);
            }

            // replicate Rs byte across the Rdd pair
            // S6_vsplatrbp: Rdd = (Rs & 0xff) broadcast into all 8 bytes.
            // (The single source uses field `s`, matching the sem.)
            Opcode::S6_vsplatrbp => {
                let b = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: b,
                    src1: rs,
                    src2: SrcOperand::Imm(0xff),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                let bz = self.ctx.alloc_vreg();
                self.emit(OpKind::ZeroExtend {
                    dst: bz,
                    src: b,
                    from_width: OpWidth::W8,
                    to_width: OpWidth::W64,
                });
                // 0x0101010101010101 splats the byte into all 8 lanes.
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: r,
                    dst_hi: None,
                    src1: bz,
                    src2: SrcOperand::Imm(0x0101_0101_0101_0101u64 as i64),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }

            // S2_lfsp: linear-feedback shift (pair)
            // parity = popcount(Rss & Rtt) & 1; Rdd = (Rss >> 1) | (parity << 63).
            Opcode::S2_lfsp => {
                let rss = self.read_pair(self.field(b's'));
                let rtt = self.read_pair(self.field(b't'));
                let and = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: and,
                    src1: rss,
                    src2: SrcOperand::Reg(rtt),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let pc = self.ctx.alloc_vreg();
                self.emit(OpKind::Popcnt {
                    dst: pc,
                    src: and,
                    width: OpWidth::W64,
                });
                let parity = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: parity,
                    src1: pc,
                    src2: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let pbit = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: pbit,
                    src: parity,
                    amount: SrcOperand::Imm(63),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let shr = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: shr,
                    src: rss,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: r,
                    src1: shr,
                    src2: SrcOperand::Reg(pbit),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }

            // tableidx{b,h,w,d}: Rx read-modify bitfield insert
            // width=#u4, offset=#S6 + N (N = elem-size log2: b=0,h=1,w=2,d=3).
            // field = zxtn(width, bidir_lshiftr(Rs, offset)); deposit `width`
            // bits of field at bit N of Rx.  The offset is a compile-time signed
            // constant (no immext in any encoding form), so the bidir shift folds
            // to a single Shl/Shr at lift time.
            Opcode::S2_tableidxb
            | Opcode::S2_tableidxh
            | Opcode::S2_tableidxw
            | Opcode::S2_tableidxd => {
                let n: u8 = match op {
                    Opcode::S2_tableidxb => 0,
                    Opcode::S2_tableidxh => 1,
                    Opcode::S2_tableidxw => 2,
                    _ => 3, // tableidxd
                };
                let width = (self.unsigned_imm(b'i') & 0xf) as u8; // u4
                let offset = (self.signed_imm(b'I') as i64).wrapping_add(n as i64);
                if width == 0 {
                    // Rx keeps its value, but the packet still writes it. A
                    // second write of Rx or a `.new` operand can see that.
                    self.emit(OpKind::Mov {
                        dst: rx,
                        src: SrcOperand::Reg(rx),
                        width: OpWidth::W32,
                    });
                } else {
                    // bidir_lshiftr(Rs as u64, offset): offset>=0 -> >> offset,
                    // offset<0 -> (Rs << (-offset-1)) << 1. Fold at lift time.
                    let rsz = self.ctx.alloc_vreg();
                    self.emit(OpKind::ZeroExtend {
                        dst: rsz,
                        src: rs,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    });
                    let shifted = self.ctx.alloc_vreg();
                    if offset >= 0 {
                        self.emit(OpKind::Shr {
                            dst: shifted,
                            src: rsz,
                            amount: SrcOperand::Imm(offset),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                    } else {
                        // left shift by (-offset): two stages mirror the sem's
                        // `(x << (-off-1)) << 1` (avoids a >=64 single shift).
                        let s1 = self.ctx.alloc_vreg();
                        self.emit(OpKind::Shl {
                            dst: s1,
                            src: rsz,
                            amount: SrcOperand::Imm(-offset - 1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        self.emit(OpKind::Shl {
                            dst: shifted,
                            src: s1,
                            amount: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                    }
                    // field = low `width` bits; deposit at bit N of Rx.
                    let field = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: field,
                        src: shifted,
                        lsb: 0,
                        width_bits: width,
                        sign_extend: false,
                        op_width: OpWidth::W64,
                    });
                    let rxz = self.ctx.alloc_vreg();
                    self.emit(OpKind::ZeroExtend {
                        dst: rxz,
                        src: rx,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    });
                    let merged = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: merged,
                        dst_in: rxz,
                        src: field,
                        lsb: n,
                        width_bits: width,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: rx,
                        src: SrcOperand::Reg(merged),
                        width: OpWidth::W32,
                    });
                }
            }

            // A5_ACS: Rxx,Pe = vacsh(Rss,Rtt)
            // Per halfword lane i (0..4):
            //   xv = (i16)Rxx.h[i] + (i16)Rtt.h[i]   (full 32-bit, no sat)
            //   sv = (i16)Rss.h[i] - (i16)Rtt.h[i]   (full 32-bit, no sat)
            //   Pe[2i] = Pe[2i+1] = (xv > sv)
            //   Rxx.h[i] = fSATH(max(xv,sv))   (sat to s16, set USR:OVF on clamp)
            // The SMIR predicate now stores the FULL byte, so build the per-lane
            // mask: each lane i with (xv > sv) sets the 2-bit group `0b11 << (2i)`.
            Opcode::A5_ACS => {
                let rss = self.read_pair(self.field(b's'));
                let rtt = self.read_pair(self.field(b't'));
                let rxx = self.read_pair(rx_n);
                let acc = self.w64_zero();
                // Predicate accumulator: per-lane 2-bit groups (0b11 << 2i).
                let pe_acc = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: pe_acc,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                for i in 0..4u32 {
                    let xh = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: xh,
                        src: rxx,
                        lsb: (i as u8) * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let sh = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: sh,
                        src: rss,
                        lsb: (i as u8) * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let th = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfx {
                        dst: th,
                        src: rtt,
                        lsb: (i as u8) * 16,
                        width_bits: 16,
                        sign_extend: true,
                        op_width: OpWidth::W64,
                    });
                    let xv = self.ctx.alloc_vreg();
                    self.emit(OpKind::Add {
                        dst: xv,
                        src1: xh,
                        src2: SrcOperand::Reg(th),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let sv = self.ctx.alloc_vreg();
                    self.emit(OpKind::Sub {
                        dst: sv,
                        src1: sh,
                        src2: SrcOperand::Reg(th),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    // gt = (xv > sv) ? 1 : 0 (signed).
                    let gt = self.ctx.alloc_vreg();
                    self.emit(OpKind::Cmp {
                        src1: xv,
                        src2: SrcOperand::Reg(sv),
                        width: OpWidth::W64,
                    });
                    self.emit(OpKind::SetCC {
                        dst: gt,
                        cond: Condition::Sgt,
                        width: OpWidth::W64,
                    });
                    // OR (gt ? 0b11<<2i : 0) into the predicate accumulator.
                    let grp = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: grp,
                        src: SrcOperand::Imm(0b11i64 << (i * 2)),
                        width: OpWidth::W32,
                    });
                    let zero = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: zero,
                        src: SrcOperand::Imm(0),
                        width: OpWidth::W32,
                    });
                    let sel = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: sel,
                        cond: gt,
                        src_true: grp,
                        src_false: zero,
                        width: OpWidth::W32,
                    });
                    let np = self.ctx.alloc_vreg();
                    self.emit(OpKind::Or {
                        dst: np,
                        src1: pe_acc,
                        src2: SrcOperand::Reg(sel),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    self.emit(OpKind::Mov {
                        dst: pe_acc,
                        src: SrcOperand::Reg(np),
                        width: OpWidth::W32,
                    });
                    // max(xv, sv).
                    let max = self.ctx.alloc_vreg();
                    self.emit(OpKind::Select {
                        dst: max,
                        cond: gt,
                        src_true: xv,
                        src_false: sv,
                        width: OpWidth::W64,
                    });
                    // fSATH(16) with sticky USR:OVF.
                    let sat = self.ctx.alloc_vreg();
                    self.emit(OpKind::SatN {
                        dst: sat,
                        src: SrcOperand::Reg(max),
                        sat_bits: 16,
                        signed: true,
                        set_ovf: true,
                        width: OpWidth::W64,
                    });
                    let next = self.ctx.alloc_vreg();
                    self.emit(OpKind::Bfi {
                        dst: next,
                        dst_in: acc,
                        src: sat,
                        lsb: (i as u8) * 16,
                        width_bits: 16,
                        op_width: OpWidth::W64,
                    });
                    self.emit(OpKind::Mov {
                        dst: acc,
                        src: SrcOperand::Reg(next),
                        width: OpWidth::W64,
                    });
                }
                self.write_pair(rx_n, acc);
                // Pe = full per-lane mask (already only bits 0..7).
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_pred(self.field(b'e')),
                    src: SrcOperand::Reg(pe_acc),
                    width: OpWidth::W32,
                });
            }

            // S2_cabacdecbin: Rdd = decbin(Rss,Rtt) (+P0)
            // CABAC binary arithmetic decode. A PURE FUNCTION of Rss/Rtt and the
            // constant H.264 transition tables (no hidden global state — it is
            // oracle-backed like the recip seed tables). The OpKind::HexCabacDecBin
            // interp arm ports the decode + tables verbatim, writing Rdd AND P0.
            Opcode::S2_cabacdecbin => {
                let rss = self.read_pair(self.field(b's'));
                let rtt = self.read_pair(self.field(b't'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexCabacDecBin {
                    dst: r,
                    pred: self.lifter.hex_pred(0), // writes P0
                    src1: rss,
                    src2: rtt,
                });
                self.write_pair(rd_n, r);
            }

            // A4_tlbmatch: Pd = tlbmatch(Rss,Rt)
            // A PURE FUNCTION of the register inputs: the matched "TLB entry" IS
            // the seeded register pair Rss (NOT hidden TLB state), so it is fully
            // reproducible. (Earlier excluded by mistake; re-assessed — it reads
            // no hidden state.) OpKind::HexTlbMatch interp arm.
            Opcode::A4_tlbmatch => {
                let rss = self.read_pair(self.field(b's'));
                self.emit(OpKind::HexTlbMatch {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: rss,
                    src2: rt,
                });
            }

            // Release operations establish release ordering before visibility.
            Opcode::R6_release_at_vi | Opcode::R6_release_st_vi => {
                self.emit(OpKind::Fence {
                    kind: FenceKind::Full,
                });
            }

            // The packet interpreter activates newly programmed USR
            // trap enables only after publishing this solo fence.
            Opcode::Y2_isync => {
                self.emit(OpKind::Fence {
                    kind: FenceKind::ISync,
                });
            }

            Opcode::Y2_icinva => {
                use rax_model_hexagon::decode::SystemOperation;
                self.emit(OpKind::HexagonSystem(SystemOperation::InvalidateAddress {
                    base: rs,
                }));
            }

            // Full hardware synchronization barriers.
            Opcode::Y2_syncht | Opcode::Y2_barrier => {
                self.emit(OpKind::Fence {
                    kind: FenceKind::Full,
                });
            }

            // Cache hints that emit no architectural ordering barrier.
            // The decoder handles DCZEROA separately as a memory write.
            Opcode::Y2_dccleana
            | Opcode::Y2_dccleaninva
            | Opcode::Y2_dcinva
            | Opcode::Y2_dcfetchbo
            | Opcode::Y4_l2fetch
            | Opcode::Y5_l2fetch => {}

            _ => return false,
        }
        true
    }
}
