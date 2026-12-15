//! Floating-point comparisons, conversions and arithmetic.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::{HexDfOp, HexFpOp, HexFpRecipKind, OpKind};
use crate::smir::ir::types::{Condition, OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn floating(&mut self) -> bool {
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
            // HexFp operations implement the scalar floating-point result.
            // Integer mantissa products and immediate construction use integer IR.
            // compares -> predicate Pd (0x00/0xff)
            Opcode::F2_sfcmpeq | Opcode::F2_sfcmpgt | Opcode::F2_sfcmpge | Opcode::F2_sfcmpuo => {
                let hfop = match op {
                    Opcode::F2_sfcmpeq => HexFpOp::SfCmpEq,
                    Opcode::F2_sfcmpgt => HexFpOp::SfCmpGt,
                    Opcode::F2_sfcmpge => HexFpOp::SfCmpGe,
                    _ => HexFpOp::SfCmpUo,
                };
                self.emit(OpKind::HexFp {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: rs,
                    src2: rt,
                    op: hfop,
                });
            }
            Opcode::F2_dfcmpeq | Opcode::F2_dfcmpgt | Opcode::F2_dfcmpge | Opcode::F2_dfcmpuo => {
                let hfop = match op {
                    Opcode::F2_dfcmpeq => HexFpOp::DfCmpEq,
                    Opcode::F2_dfcmpgt => HexFpOp::DfCmpGt,
                    Opcode::F2_dfcmpge => HexFpOp::DfCmpGe,
                    _ => HexFpOp::DfCmpUo,
                };
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                self.emit(OpKind::HexFp {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: a,
                    src2: b,
                    op: hfop,
                });
            }

            // classify -> predicate Pd (imm = class mask, field `i`)
            Opcode::F2_sfclass => {
                let imm = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: imm,
                    src: SrcOperand::Imm(self.unsigned_imm(b'i') as i64),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::HexFp {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: rs,
                    src2: imm,
                    op: HexFpOp::SfClass,
                });
            }
            Opcode::F2_dfclass => {
                let imm = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: imm,
                    src: SrcOperand::Imm(self.unsigned_imm(b'i') as i64),
                    width: OpWidth::W32,
                });
                let a = self.read_pair(self.field(b's'));
                self.emit(OpKind::HexFp {
                    dst: self.lifter.hex_pred(rd_n),
                    src1: a,
                    src2: imm,
                    op: HexFpOp::DfClass,
                });
            }

            // single-precision GPR-result binary/unary FP
            Opcode::F2_sfmin
            | Opcode::F2_sfmax
            | Opcode::F2_sfadd
            | Opcode::F2_sfsub
            | Opcode::F2_sfmpy => {
                let hfop = match op {
                    Opcode::F2_sfmin => HexFpOp::SfMin,
                    Opcode::F2_sfmax => HexFpOp::SfMax,
                    Opcode::F2_sfadd => HexFpOp::SfAdd,
                    Opcode::F2_sfsub => HexFpOp::SfSub,
                    _ => HexFpOp::SfMpy,
                };
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: rs,
                    src2: rt,
                    op: hfop,
                });
                self.set_r(r);
            }

            // double-precision GPR-pair-result binary FP
            Opcode::F2_dfmin | Opcode::F2_dfmax | Opcode::F2_dfadd | Opcode::F2_dfsub => {
                let hfop = match op {
                    Opcode::F2_dfmin => HexFpOp::DfMin,
                    Opcode::F2_dfmax => HexFpOp::DfMax,
                    Opcode::F2_dfadd => HexFpOp::DfAdd,
                    _ => HexFpOp::DfSub,
                };
                let a = self.read_pair(self.field(b's'));
                let b = self.read_pair(self.field(b't'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: a,
                    src2: b,
                    op: hfop,
                });
                self.write_pair(rd_n, r);
            }

            // df -> sf narrowing (pair in, GPR out)
            Opcode::F2_conv_df2sf => {
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: a,
                    src2: a,
                    op: HexFpOp::ConvDf2Sf,
                });
                self.set_r(r);
            }
            // sf -> df widening (GPR in, pair out)
            Opcode::F2_conv_sf2df => {
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: rs,
                    src2: rs,
                    op: HexFpOp::ConvSf2Df,
                });
                self.write_pair(rd_n, r);
            }

            // int (32-bit GPR) -> float, GPR result
            Opcode::F2_conv_w2sf | Opcode::F2_conv_uw2sf => {
                let hfop = if matches!(op, Opcode::F2_conv_w2sf) {
                    HexFpOp::ConvW2Sf
                } else {
                    HexFpOp::ConvUw2Sf
                };
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: rs,
                    src2: rs,
                    op: hfop,
                });
                self.set_r(r);
            }
            // int (32-bit GPR) -> float, pair result
            Opcode::F2_conv_w2df | Opcode::F2_conv_uw2df => {
                let hfop = if matches!(op, Opcode::F2_conv_w2df) {
                    HexFpOp::ConvW2Df
                } else {
                    HexFpOp::ConvUw2Df
                };
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: rs,
                    src2: rs,
                    op: hfop,
                });
                self.write_pair(rd_n, r);
            }
            // int (64-bit pair) -> float, GPR result
            Opcode::F2_conv_d2sf | Opcode::F2_conv_ud2sf => {
                let hfop = if matches!(op, Opcode::F2_conv_d2sf) {
                    HexFpOp::ConvD2Sf
                } else {
                    HexFpOp::ConvUd2Sf
                };
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: a,
                    src2: a,
                    op: hfop,
                });
                self.set_r(r);
            }
            // int (64-bit pair) -> float, pair result
            Opcode::F2_conv_d2df | Opcode::F2_conv_ud2df => {
                let hfop = if matches!(op, Opcode::F2_conv_d2df) {
                    HexFpOp::ConvD2Df
                } else {
                    HexFpOp::ConvUd2Df
                };
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: a,
                    src2: a,
                    op: hfop,
                });
                self.write_pair(rd_n, r);
            }

            // sf -> int, GPR result (32-bit dest)
            Opcode::F2_conv_sf2w
            | Opcode::F2_conv_sf2w_chop
            | Opcode::F2_conv_sf2uw
            | Opcode::F2_conv_sf2uw_chop => {
                let hfop = match op {
                    Opcode::F2_conv_sf2w => HexFpOp::ConvSf2W,
                    Opcode::F2_conv_sf2w_chop => HexFpOp::ConvSf2WChop,
                    Opcode::F2_conv_sf2uw => HexFpOp::ConvSf2Uw,
                    _ => HexFpOp::ConvSf2UwChop,
                };
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: rs,
                    src2: rs,
                    op: hfop,
                });
                self.set_r(r);
            }
            // sf -> int, pair result (64-bit dest)
            Opcode::F2_conv_sf2d
            | Opcode::F2_conv_sf2d_chop
            | Opcode::F2_conv_sf2ud
            | Opcode::F2_conv_sf2ud_chop => {
                let hfop = match op {
                    Opcode::F2_conv_sf2d => HexFpOp::ConvSf2D,
                    Opcode::F2_conv_sf2d_chop => HexFpOp::ConvSf2DChop,
                    Opcode::F2_conv_sf2ud => HexFpOp::ConvSf2Ud,
                    _ => HexFpOp::ConvSf2UdChop,
                };
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: rs,
                    src2: rs,
                    op: hfop,
                });
                self.write_pair(rd_n, r);
            }
            // df -> int, GPR result (32-bit dest)
            Opcode::F2_conv_df2w
            | Opcode::F2_conv_df2w_chop
            | Opcode::F2_conv_df2uw
            | Opcode::F2_conv_df2uw_chop => {
                let hfop = match op {
                    Opcode::F2_conv_df2w => HexFpOp::ConvDf2W,
                    Opcode::F2_conv_df2w_chop => HexFpOp::ConvDf2WChop,
                    Opcode::F2_conv_df2uw => HexFpOp::ConvDf2Uw,
                    _ => HexFpOp::ConvDf2UwChop,
                };
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: a,
                    src2: a,
                    op: hfop,
                });
                self.set_r(r);
            }
            // df -> int, pair result (64-bit dest)
            Opcode::F2_conv_df2d
            | Opcode::F2_conv_df2d_chop
            | Opcode::F2_conv_df2ud
            | Opcode::F2_conv_df2ud_chop => {
                let hfop = match op {
                    Opcode::F2_conv_df2d => HexFpOp::ConvDf2D,
                    Opcode::F2_conv_df2d_chop => HexFpOp::ConvDf2DChop,
                    Opcode::F2_conv_df2ud => HexFpOp::ConvDf2Ud,
                    _ => HexFpOp::ConvDf2UdChop,
                };
                let a = self.read_pair(self.field(b's'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp {
                    dst: r,
                    src1: a,
                    src2: a,
                    op: hfop,
                });
                self.write_pair(rd_n, r);
            }

            // single-precision fused multiply-add (Rx {+,-}= Rs*Rt)
            // Single IEEE rounding (native fma); result bits match the sem.
            // The library forms force nearest-even and apply the Hexagon
            // infinity, overflow and signed-zero rules in HexFp3.
            Opcode::F2_sffma | Opcode::F2_sffms | Opcode::F2_sffma_lib | Opcode::F2_sffms_lib => {
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFp3 {
                    dst: r,
                    src1: rs,
                    src2: rt,
                    src3: rx, // accumulator Rx (field `x`)
                    negate_product: matches!(op, Opcode::F2_sffms | Opcode::F2_sffms_lib),
                    lib: matches!(op, Opcode::F2_sffma_lib | Opcode::F2_sffms_lib),
                });
                // Write back to Rx (field `x`).
                self.emit(OpKind::Mov {
                    dst: rx,
                    src: SrcOperand::Reg(r),
                    width: OpWidth::W32,
                });
            }

            // ---- scaled fused multiply-add (`:scale`): Rx += Rs*Rt, then
            // * 2^Pu (Pu read as a two's-complement signed-8 scale folded into
            // the EXACT product before the single rounding). Lifted via the
            // exact integer fma core in the OpKind::HexFpScFma interp arm —
            // native f32::mul_add then a separate scale would double-round. ----
            Opcode::F2_sffma_sc => {
                let pu = self.lifter.hex_pred(self.field(b'u'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFpScFma {
                    dst: r,
                    src1: rs,
                    src2: rt,
                    src3: rx,  // accumulator Rx (field `x`)
                    scale: pu, // Pu predicate byte (read as i8 scale)
                });
                self.emit(OpKind::Mov {
                    dst: rx,
                    src: SrcOperand::Reg(r),
                    width: OpWidth::W32,
                });
            }

            // reciprocal / inverse-sqrt seed + fixup
            // Byte-for-byte port of arch_sf_recip_common / arch_sf_invsqrt_common
            // (seed tables + Pe predicate) in the OpKind::HexFpRecip interp arm.
            // sfrecipa/sfinvsqrta write Rd AND the FULL predicate byte Pe (field
            // `e`); the fixup ops (sffixupn/d/r) write only Rd.
            Opcode::F2_sfrecipa => {
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFpRecip {
                    dst: r,
                    pred: Some(self.lifter.hex_pred(self.field(b'e'))),
                    src1: rs,
                    src2: rt,
                    kind: HexFpRecipKind::SfRecipa,
                });
                self.set_r(r);
            }
            Opcode::F2_sfinvsqrta => {
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFpRecip {
                    dst: r,
                    pred: Some(self.lifter.hex_pred(self.field(b'e'))),
                    src1: rs,
                    src2: rs, // Rt unused by the invsqrt kind
                    kind: HexFpRecipKind::SfInvSqrtA,
                });
                self.set_r(r);
            }
            Opcode::F2_sffixupn | Opcode::F2_sffixupd => {
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFpRecip {
                    dst: r,
                    pred: None,
                    src1: rs,
                    src2: rt,
                    kind: if matches!(op, Opcode::F2_sffixupn) {
                        HexFpRecipKind::SfFixupN
                    } else {
                        HexFpRecipKind::SfFixupD
                    },
                });
                self.set_r(r);
            }
            Opcode::F2_sffixupr => {
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFpRecip {
                    dst: r,
                    pred: None,
                    src1: rs,
                    src2: rs, // Rt unused by the invsqrt kind
                    kind: HexFpRecipKind::SfFixupR,
                });
                self.set_r(r);
            }

            // double-precision integer multiplies (pure integer, no FP)
            // dfmpyll: prod = lo(Rss)*lo(Rtt) (u32*u32->u64);
            //          Rdd = (prod>>32)<<1; if lo32(prod)!=0 { Rdd |= 1 }
            Opcode::F2_dfmpyll => {
                let s_even = self.field(b's') & !1;
                let t_even = self.field(b't') & !1;
                let a = self.ctx.alloc_vreg();
                let b = self.ctx.alloc_vreg();
                self.emit(OpKind::ZeroExtend {
                    dst: a,
                    src: self.lifter.hex_reg(s_even),
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                self.emit(OpKind::ZeroExtend {
                    dst: b,
                    src: self.lifter.hex_reg(t_even),
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let prod = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: prod,
                    dst_hi: None,
                    src1: a,
                    src2: SrcOperand::Reg(b),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                // hi2 = (prod >> 32) << 1
                let hi = self.ctx.alloc_vreg();
                self.emit(OpKind::Shr {
                    dst: hi,
                    src: prod,
                    amount: SrcOperand::Imm(32),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let hi2 = self.ctx.alloc_vreg();
                self.emit(OpKind::Shl {
                    dst: hi2,
                    src: hi,
                    amount: SrcOperand::Imm(1),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                // lobit = (lo32(prod) != 0) ? 1 : 0
                let lo32 = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: lo32,
                    src1: prod,
                    src2: SrcOperand::Imm(0xffff_ffff),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Cmp {
                    src1: lo32,
                    src2: SrcOperand::Imm(0),
                    width: OpWidth::W64,
                });
                let nz = self.ctx.alloc_vreg();
                self.emit(OpKind::SetCC {
                    dst: nz,
                    cond: Condition::Ne,
                    width: OpWidth::W64,
                });
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: r,
                    src1: hi2,
                    src2: SrcOperand::Reg(nz),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                self.write_pair(rd_n, r);
            }

            // double-precision high-half multiply + accumulate
            // V68 PRM p. 529. Read all inputs before publishing either half
            // of Rxx. The unsigned product is at most 32 + 21 = 53 bits.
            Opcode::F2_dfmpylh => {
                let accumulator = self.read_pair(rx_n);
                let low = self.ctx.alloc_vreg();
                self.emit(OpKind::ZeroExtend {
                    dst: low,
                    src: self.lifter.hex_reg(self.field(b's') & !1),
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                });
                let fraction = self.ctx.alloc_vreg();
                self.emit(OpKind::And {
                    dst: fraction,
                    src1: self.lifter.hex_reg(self.field(b't') | 1),
                    src2: SrcOperand::Imm(0x000f_ffff),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let mantissa = self.ctx.alloc_vreg();
                self.emit(OpKind::Or {
                    dst: mantissa,
                    src1: fraction,
                    src2: SrcOperand::Imm(0x0010_0000),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let product = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: product,
                    dst_hi: None,
                    src1: low,
                    src2: SrcOperand::Reg(mantissa),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let addend = self.add_w64(product, product);
                let result = self.add_w64(accumulator, addend);
                self.write_pair(rx_n, result);
            }
            // Rxx += dfmpyhh(Rss, Rtt): EXACT high-32-bit-mantissa multiply,
            // fixed-weight accumulate of Rxx (read-modify, field `x`), single
            // round-to-nearest-even. Needs the EXACT f64 rounding core in the
            // OpKind::HexFpDf interp arm (native f64 double-rounds).
            Opcode::F2_dfmpyhh => {
                let ss = self.read_pair(self.field(b's'));
                let tt = self.read_pair(self.field(b't'));
                let xx = self.read_pair(rx_n);
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFpDf {
                    dst: r,
                    src1: ss,
                    src2: tt,
                    src3: xx,
                    op: HexDfOp::DfMpyHh,
                });
                self.write_pair(rx_n, r);
            }
            // double-precision fixup (conditional exact 2^±52 scale)
            // Rdd = dfmpyfix(Rss, Rtt): denormal-normalisation fixup, an exact
            // power-of-two scale (no rounding). OpKind::HexFpDf interp arm.
            Opcode::F2_dfmpyfix => {
                let ss = self.read_pair(self.field(b's'));
                let tt = self.read_pair(self.field(b't'));
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::HexFpDf {
                    dst: r,
                    src1: ss,
                    src2: tt,
                    src3: ss, // unused by DfMpyFix
                    op: HexDfOp::DfMpyFix,
                });
                self.write_pair(rd_n, r);
            }
            // immediate make: pure integer construction (no FP op)
            // sfimm_p: v = ((127-6)<<23) + (imm<<17)
            // sfimm_n: same | (1<<31)
            Opcode::F2_sfimm_p | Opcode::F2_sfimm_n => {
                let imm = self.unsigned_imm(b'i');
                let mut v = ((127u32 - 6) << 23).wrapping_add(imm << 17);
                if matches!(op, Opcode::F2_sfimm_n) {
                    v |= 1 << 31;
                }
                self.emit(OpKind::Mov {
                    dst: rd,
                    src: SrcOperand::Imm(v as i32 as i64),
                    width: OpWidth::W32,
                });
            }
            // dfimm_p: v = ((1023-6)<<52) + (imm<<46); dfimm_n: | (1<<63)
            Opcode::F2_dfimm_p | Opcode::F2_dfimm_n => {
                let imm = self.unsigned_imm(b'i') as u64;
                let mut v = ((1023u64 - 6) << 52).wrapping_add(imm << 46);
                if matches!(op, Opcode::F2_dfimm_n) {
                    v |= 1u64 << 63;
                }
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: r,
                    src: SrcOperand::Imm(v as i64),
                    width: OpWidth::W64,
                });
                self.write_pair(rd_n, r);
            }

            _ => return false,
        }
        true
    }
}
