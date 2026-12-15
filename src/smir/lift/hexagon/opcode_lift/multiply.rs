//! Shifted arithmetic and scalar multiply-accumulate.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn multiply(&mut self) -> bool {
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
            // S4 add/sub-with-shift compounds, S2_addasl
            // S2_addasl_rrri: Rd = Rt + (Rs << #u3).
            Opcode::S2_addasl_rrri => {
                let n = self.unsigned_imm(b'i');
                let sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: sh,
                    src: rs,
                    amount: SrcOperand::Imm(n as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rd,
                    src1: rt,
                    src2: SrcOperand::Reg(sh),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }

            // M2 scalar multiplies that map to MulS/MulU/MulAdd/MulSub
            // Rdd = (i32)Rs * (i32)Rt  (full signed 64-bit product, pair dst).
            Opcode::M2_dpmpyss_s0 => {
                let lo = self.lifter.hex_reg(rd_n & !1);
                let hi = self.lifter.hex_reg((rd_n & !1) + 1);
                self.emit(OpKind::MulS {
                    dst_lo: lo,
                    dst_hi: Some(hi),
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::M2_dpmpyuu_s0 => {
                let lo = self.lifter.hex_reg(rd_n & !1);
                let hi = self.lifter.hex_reg((rd_n & !1) + 1);
                self.emit(OpKind::MulU {
                    dst_lo: lo,
                    dst_hi: Some(hi),
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rxx +/-= (i32)Rs * (i32)Rt   (signed 64-bit product accumulate).
            // The 32x32 signed product fits in 64 bits, so a W64 MulS of the
            // sign-extended operands (dst_hi=None) gives the full product.
            Opcode::M2_dpmpyss_acc_s0 | Opcode::M2_dpmpyss_nac_s0 => {
                let se_s = self.ctx.alloc_vreg();
                let se_t = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: se_s,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::SignExtend {
                    dst: se_t,
                    src: rt,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let prod = self.ctx.alloc_vreg();
                self.emit(OpKind::MulS {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: se_s,
                    src2: SrcOperand::Reg(se_t),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let acc = self.read_pair(rx_n);
                let r = self.ctx.alloc_vreg();
                if matches!(op, Opcode::M2_dpmpyss_acc_s0) {
                    self.emit(OpKind::Add {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(prod),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::Sub {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(prod),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                }
                self.write_pair(rx_n, r);
            }
            // Rxx +/-= (u32)Rs * (u32)Rt   (unsigned 64-bit product accumulate).
            Opcode::M2_dpmpyuu_acc_s0 | Opcode::M2_dpmpyuu_nac_s0 => {
                let ze_s = self.ctx.alloc_vreg();
                let ze_t = self.ctx.alloc_vreg();
                self.emit(OpKind::ZeroExtend {
                    dst: ze_s,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::ZeroExtend {
                    dst: ze_t,
                    src: rt,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let prod = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: ze_s,
                    src2: SrcOperand::Reg(ze_t),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let acc = self.read_pair(rx_n);
                let r = self.ctx.alloc_vreg();
                if matches!(op, Opcode::M2_dpmpyuu_acc_s0) {
                    self.emit(OpKind::Add {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(prod),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::Sub {
                        dst: r,
                        src1: acc,
                        src2: SrcOperand::Reg(prod),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                }
                self.write_pair(rx_n, r);
            }

            // Rd = ((i32)Rs * (i32)Rt + 0x80000000) >> 32  (rounded high half).
            Opcode::M2_dpmpyss_rnd_s0 => {
                let se_s = self.ctx.alloc_vreg();
                let se_t = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: se_s,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::SignExtend {
                    dst: se_t,
                    src: rt,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let prod = self.ctx.alloc_vreg();
                self.emit(OpKind::MulS {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: se_s,
                    src2: SrcOperand::Reg(se_t),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let rnd = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: rnd,
                    src1: prod,
                    src2: SrcOperand::Imm(0x8000_0000),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Sar {
                    dst: rd,
                    src: rnd,
                    amount: SrcOperand::Imm(32),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
            }

            // Rd = high 32 bits of signed/unsigned 32x32 product.
            Opcode::M2_mpy_up => {
                let lo = self.ctx.alloc_vreg();
                self.emit(OpKind::MulS {
                    dst_lo: lo,
                    dst_hi: Some(rd),
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            Opcode::M2_mpyu_up => {
                let lo = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: lo,
                    dst_hi: Some(rd),
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rd = ((i32)Rs * (u32)Rt) >> 32. The product fits in i64; zero-
            // extending Rt makes it non-negative as i64, so a signed W64 multiply
            // yields the correct signed*unsigned product.
            Opcode::M2_mpysu_up => {
                let se_s = self.ctx.alloc_vreg();
                let ze_t = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: se_s,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::ZeroExtend {
                    dst: ze_t,
                    src: rt,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let prod = self.ctx.alloc_vreg();
                self.emit(OpKind::MulS {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: se_s,
                    src2: SrcOperand::Reg(ze_t),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Sar {
                    dst: rd,
                    src: prod,
                    amount: SrcOperand::Imm(32),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
            }
            // Rd = ((i32)Rs * (i32)Rt) >> 31  (Q1.31 high-half, no saturation).
            Opcode::M2_mpy_up_s1 => {
                let se_s = self.ctx.alloc_vreg();
                let se_t = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: se_s,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::SignExtend {
                    dst: se_t,
                    src: rt,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let prod = self.ctx.alloc_vreg();
                self.emit(OpKind::MulS {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: se_s,
                    src2: SrcOperand::Reg(se_t),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Sar {
                    dst: rd,
                    src: prod,
                    amount: SrcOperand::Imm(31),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
            }
            // Rd = sat32( ((i32)Rs * (i32)Rt) >> 31 )  (Q1.31 high-half, :sat).
            Opcode::M2_mpy_up_s1_sat => {
                let se_s = self.ctx.alloc_vreg();
                let se_t = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: se_s,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::SignExtend {
                    dst: se_t,
                    src: rt,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let prod = self.ctx.alloc_vreg();
                self.emit(OpKind::MulS {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: se_s,
                    src2: SrcOperand::Reg(se_t),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: sh,
                    src: prod,
                    amount: SrcOperand::Imm(31),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::SatN {
                    dst: rd,
                    src: SrcOperand::Reg(sh),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
            }
            // Rx = sat32( (i32)Rx +/- (((i32)Rs * (i32)Rt) >> 31) )  (M4).
            Opcode::M4_mac_up_s1_sat | Opcode::M4_nac_up_s1_sat => {
                let se_s = self.ctx.alloc_vreg();
                let se_t = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: se_s,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::SignExtend {
                    dst: se_t,
                    src: rt,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let prod = self.ctx.alloc_vreg();
                self.emit(OpKind::MulS {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: se_s,
                    src2: SrcOperand::Reg(se_t),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: sh,
                    src: prod,
                    amount: SrcOperand::Imm(31),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let acc = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: acc,
                    src: rx,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let sum = self.ctx.alloc_vreg();
                if matches!(op, Opcode::M4_mac_up_s1_sat) {
                    self.emit(OpKind::Add {
                        dst: sum,
                        src1: acc,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                } else {
                    self.emit(OpKind::Sub {
                        dst: sum,
                        src1: acc,
                        src2: SrcOperand::Reg(sh),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                }
                self.emit(OpKind::SatN {
                    dst: rx,
                    src: SrcOperand::Reg(sum),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
            }
            // hmmpy: Rd = sat32( ((i32)Rs * Rt.{H|L}) << 1 [+0x8000] >> 16 )
            //   fMPY3216SS(Rs, half) = (Rs as i32 as i64) * (half as i16 as i64)
            //   $th: high (true) vs low (false) half of Rt; $rnd: +0x8000.
            Opcode::M2_hmmpyh_s1
            | Opcode::M2_hmmpyl_s1
            | Opcode::M2_hmmpyh_rs1
            | Opcode::M2_hmmpyl_rs1 => {
                let th = matches!(op, Opcode::M2_hmmpyh_s1 | Opcode::M2_hmmpyh_rs1);
                let rnd = matches!(op, Opcode::M2_hmmpyh_rs1 | Opcode::M2_hmmpyl_rs1);
                let se_s = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: se_s,
                    src: rs,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let half = self.half_ext(rt, th, false);
                let se_t = self.ctx.alloc_vreg();
                self.emit(OpKind::SignExtend {
                    dst: se_t,
                    src: half,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let prod = self.ctx.alloc_vreg();
                self.emit(OpKind::MulS {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: se_s,
                    src2: SrcOperand::Reg(se_t),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let scaled = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: scaled,
                    src: prod,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let rounded = if rnd {
                    let r = self.ctx.alloc_vreg();
                    self.emit(OpKind::Add {
                        dst: r,
                        src1: scaled,
                        src2: SrcOperand::Imm(0x8000),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    r
                } else {
                    scaled
                };
                let sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: sh,
                    src: rounded,
                    amount: SrcOperand::Imm(16),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::SatN {
                    dst: rd,
                    src: SrcOperand::Reg(sh),
                    sat_bits: 32,
                    signed: true,
                    set_ovf: true,
                    width: OpWidth::W64,
                });
            }
            // Rd = Rs * #u8 (extendable). Low 32 bits.
            Opcode::M2_mpysip => {
                let imm = self.unsigned_imm(b'i');
                let iv = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: iv,
                    src: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::MulU {
                    dst_lo: rd,
                    dst_hi: None,
                    src1: rs,
                    src2: SrcOperand::Reg(iv),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rd = Rs * (-#u8)  (not extendable).
            Opcode::M2_mpysin => {
                let imm = self.unsigned_imm(b'i').wrapping_neg();
                let iv = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: iv,
                    src: SrcOperand::Imm(imm as i32 as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::MulU {
                    dst_lo: rd,
                    dst_hi: None,
                    src1: rs,
                    src2: SrcOperand::Reg(iv),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rx += Rs * Rt   (MulAdd: dst = acc + src1*src2; low 32).
            Opcode::M2_maci => {
                self.emit(OpKind::MulAdd {
                    dst: rx,
                    acc: rx,
                    src1: rs,
                    src2: rt,
                    width: OpWidth::W32,
                });
            }
            // Rx -= Rs * Rt   (MulSub: dst = acc - src1*src2).
            Opcode::M2_mnaci => {
                self.emit(OpKind::MulSub {
                    dst: rx,
                    acc: rx,
                    src1: rs,
                    src2: rt,
                    width: OpWidth::W32,
                });
            }
            // Rx += Rs * #u8 (extendable).
            Opcode::M2_macsip => {
                let imm = self.unsigned_imm(b'i');
                let iv = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: iv,
                    src: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::MulAdd {
                    dst: rx,
                    acc: rx,
                    src1: rs,
                    src2: iv,
                    width: OpWidth::W32,
                });
            }
            // Rx -= Rs * #u8 (extendable).
            Opcode::M2_macsin => {
                let imm = self.unsigned_imm(b'i');
                let iv = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: iv,
                    src: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::MulSub {
                    dst: rx,
                    acc: rx,
                    src1: rs,
                    src2: iv,
                    width: OpWidth::W32,
                });
            }
            // Rx += Rs + Rt
            Opcode::M2_acci => {
                let s = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: s,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(s),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rx += Rs + #s8 (extendable)
            Opcode::M2_accii => {
                let imm = self.signed_imm(b'i');
                let s = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: s,
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(s),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rx -= (Rs + Rt)
            Opcode::M2_nacci => {
                let s = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: s,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Sub {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(s),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rx -= (Rs + #s8) (extendable)
            Opcode::M2_naccii => {
                let imm = self.signed_imm(b'i');
                let s = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: s,
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Sub {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(s),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rx += Rt - Rs
            Opcode::M2_subacc => {
                let s = self.ctx.alloc_vreg();
                self.emit(OpKind::Sub {
                    dst: s,
                    src1: rt,
                    src2: SrcOperand::Reg(rs),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(s),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rx ^= Rs ^ Rt
            Opcode::M2_xor_xacc => {
                let s = self.ctx.alloc_vreg();
                self.emit(OpKind::Xor {
                    dst: s,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Xor {
                    dst: rx,
                    src1: rx,
                    src2: SrcOperand::Reg(s),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rxx ^= Rss ^ Rtt
            Opcode::M4_xor_xacc => {
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let x = self.read_pair(rx_n);
                let s = self.ctx.alloc_vreg();
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Xor {
                    dst: s,
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Xor {
                    dst: r,
                    src1: x,
                    src2: SrcOperand::Reg(s),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rx_n, r);
            }

            _ => return false,
        }
        true
    }
}
