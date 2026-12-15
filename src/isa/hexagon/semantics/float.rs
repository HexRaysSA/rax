//! Map scalar floating-point operands to the shared ISA evaluator.

use super::{SemCtx, fld};
use crate::isa::hexagon::fp::{FpStatus, HexDfOp, HexFpOp, HexFpRecipKind};
use crate::isa::hexagon::opcode::{DecodedOp, Opcode};

pub fn exec(op: Opcode, d: &DecodedOp, ctx: &mut SemCtx, packet_fp: &mut bool) -> bool {
    let mut status = FpStatus::new(ctx.regs.usr());
    let rd = fld(d, b'd');
    let x = fld(d, b'x');
    let s = fld(d, b's');
    let t = fld(d, b't');
    let imm = d.field(b'i').map_or(0, |f| f.value);
    let src = || u64::from(ctx.r(s));
    let rhs = || u64::from(ctx.r(t));
    let pair = || ctx.rp(s);
    let other = || ctx.rp(t);
    match op {
        Opcode::F2_sfcmpeq => ctx.set_p(rd, status.eval(HexFpOp::SfCmpEq, src(), rhs()) as u8),
        Opcode::F2_sfcmpgt => ctx.set_p(rd, status.eval(HexFpOp::SfCmpGt, src(), rhs()) as u8),
        Opcode::F2_sfcmpge => ctx.set_p(rd, status.eval(HexFpOp::SfCmpGe, src(), rhs()) as u8),
        Opcode::F2_sfcmpuo => ctx.set_p(rd, status.eval(HexFpOp::SfCmpUo, src(), rhs()) as u8),
        Opcode::F2_dfcmpeq => ctx.set_p(rd, status.eval(HexFpOp::DfCmpEq, pair(), other()) as u8),
        Opcode::F2_dfcmpgt => ctx.set_p(rd, status.eval(HexFpOp::DfCmpGt, pair(), other()) as u8),
        Opcode::F2_dfcmpge => ctx.set_p(rd, status.eval(HexFpOp::DfCmpGe, pair(), other()) as u8),
        Opcode::F2_dfcmpuo => ctx.set_p(rd, status.eval(HexFpOp::DfCmpUo, pair(), other()) as u8),
        Opcode::F2_sfclass => ctx.set_p(
            rd,
            status.eval(HexFpOp::SfClass, src(), u64::from(imm)) as u8,
        ),
        Opcode::F2_dfclass => ctx.set_p(
            rd,
            status.eval(HexFpOp::DfClass, pair(), u64::from(imm)) as u8,
        ),
        Opcode::F2_sfmin => ctx.set_r(rd, status.eval(HexFpOp::SfMin, src(), rhs()) as u32),
        Opcode::F2_sfmax => ctx.set_r(rd, status.eval(HexFpOp::SfMax, src(), rhs()) as u32),
        Opcode::F2_dfmin => ctx.set_rp(rd, status.eval(HexFpOp::DfMin, pair(), other())),
        Opcode::F2_dfmax => ctx.set_rp(rd, status.eval(HexFpOp::DfMax, pair(), other())),
        Opcode::F2_sfadd => ctx.set_r(rd, status.eval(HexFpOp::SfAdd, src(), rhs()) as u32),
        Opcode::F2_sfsub => ctx.set_r(rd, status.eval(HexFpOp::SfSub, src(), rhs()) as u32),
        Opcode::F2_sfmpy => ctx.set_r(rd, status.eval(HexFpOp::SfMpy, src(), rhs()) as u32),
        Opcode::F2_dfadd => ctx.set_rp(rd, status.eval(HexFpOp::DfAdd, pair(), other())),
        Opcode::F2_dfsub => ctx.set_rp(rd, status.eval(HexFpOp::DfSub, pair(), other())),
        Opcode::F2_conv_df2sf => ctx.set_r(rd, status.eval(HexFpOp::ConvDf2Sf, pair(), 0) as u32),
        Opcode::F2_conv_sf2df => ctx.set_rp(rd, status.eval(HexFpOp::ConvSf2Df, src(), 0)),
        Opcode::F2_conv_w2sf => ctx.set_r(rd, status.eval(HexFpOp::ConvW2Sf, src(), 0) as u32),
        Opcode::F2_conv_uw2sf => ctx.set_r(rd, status.eval(HexFpOp::ConvUw2Sf, src(), 0) as u32),
        Opcode::F2_conv_d2sf => ctx.set_r(rd, status.eval(HexFpOp::ConvD2Sf, pair(), 0) as u32),
        Opcode::F2_conv_ud2sf => ctx.set_r(rd, status.eval(HexFpOp::ConvUd2Sf, pair(), 0) as u32),
        Opcode::F2_conv_w2df => ctx.set_rp(rd, status.eval(HexFpOp::ConvW2Df, src(), 0)),
        Opcode::F2_conv_uw2df => ctx.set_rp(rd, status.eval(HexFpOp::ConvUw2Df, src(), 0)),
        Opcode::F2_conv_d2df => ctx.set_rp(rd, status.eval(HexFpOp::ConvD2Df, pair(), 0)),
        Opcode::F2_conv_ud2df => ctx.set_rp(rd, status.eval(HexFpOp::ConvUd2Df, pair(), 0)),
        Opcode::F2_conv_sf2w => ctx.set_r(rd, status.eval(HexFpOp::ConvSf2W, src(), 0) as u32),
        Opcode::F2_conv_sf2w_chop => {
            ctx.set_r(rd, status.eval(HexFpOp::ConvSf2WChop, src(), 0) as u32)
        }
        Opcode::F2_conv_sf2uw => ctx.set_r(rd, status.eval(HexFpOp::ConvSf2Uw, src(), 0) as u32),
        Opcode::F2_conv_sf2uw_chop => {
            ctx.set_r(rd, status.eval(HexFpOp::ConvSf2UwChop, src(), 0) as u32)
        }
        Opcode::F2_conv_sf2d => ctx.set_rp(rd, status.eval(HexFpOp::ConvSf2D, src(), 0)),
        Opcode::F2_conv_sf2d_chop => ctx.set_rp(rd, status.eval(HexFpOp::ConvSf2DChop, src(), 0)),
        Opcode::F2_conv_sf2ud => ctx.set_rp(rd, status.eval(HexFpOp::ConvSf2Ud, src(), 0)),
        Opcode::F2_conv_sf2ud_chop => ctx.set_rp(rd, status.eval(HexFpOp::ConvSf2UdChop, src(), 0)),
        Opcode::F2_conv_df2w => ctx.set_r(rd, status.eval(HexFpOp::ConvDf2W, pair(), 0) as u32),
        Opcode::F2_conv_df2w_chop => {
            ctx.set_r(rd, status.eval(HexFpOp::ConvDf2WChop, pair(), 0) as u32)
        }
        Opcode::F2_conv_df2uw => ctx.set_r(rd, status.eval(HexFpOp::ConvDf2Uw, pair(), 0) as u32),
        Opcode::F2_conv_df2uw_chop => {
            ctx.set_r(rd, status.eval(HexFpOp::ConvDf2UwChop, pair(), 0) as u32)
        }
        Opcode::F2_conv_df2d => ctx.set_rp(rd, status.eval(HexFpOp::ConvDf2D, pair(), 0)),
        Opcode::F2_conv_df2d_chop => ctx.set_rp(rd, status.eval(HexFpOp::ConvDf2DChop, pair(), 0)),
        Opcode::F2_conv_df2ud => ctx.set_rp(rd, status.eval(HexFpOp::ConvDf2Ud, pair(), 0)),
        Opcode::F2_conv_df2ud_chop => {
            ctx.set_rp(rd, status.eval(HexFpOp::ConvDf2UdChop, pair(), 0))
        }

        Opcode::F2_sfimm_p | Opcode::F2_sfimm_n => {
            let sign = u32::from(op == Opcode::F2_sfimm_n) << 31;
            ctx.set_r(rd, sign | (((127u32 - 6) << 23) + (imm << 17)));
        }
        Opcode::F2_dfimm_p | Opcode::F2_dfimm_n => {
            let sign = u64::from(op == Opcode::F2_dfimm_n) << 63;
            ctx.set_rp(rd, sign | (((1023u64 - 6) << 52) + (u64::from(imm) << 46)));
        }
        Opcode::F2_sffma | Opcode::F2_sffms | Opcode::F2_sffma_lib | Opcode::F2_sffms_lib => {
            let subtract = matches!(op, Opcode::F2_sffms | Opcode::F2_sffms_lib);
            let lib = matches!(op, Opcode::F2_sffma_lib | Opcode::F2_sffms_lib);
            let value = status.fused(ctx.r(s), ctx.r(t), ctx.r(x), subtract, lib);
            ctx.set_r(x, value);
        }
        Opcode::F2_sffma_sc => {
            let scale = ctx.p(fld(d, b'u'));
            let result = status.scaled_fma(ctx.r(s), ctx.r(t), ctx.r(x), scale);
            ctx.set_r(x, result);
        }
        Opcode::F2_dfmpyhh => {
            let result = status.double_product(HexDfOp::DfMpyHh, pair(), other(), ctx.rp(x));
            ctx.set_rp(x, result);
        }
        Opcode::F2_dfmpyfix => {
            let result = status.double_product(HexDfOp::DfMpyFix, pair(), other(), 0);
            ctx.set_rp(rd, result);
        }
        Opcode::F2_sfrecipa
        | Opcode::F2_sfinvsqrta
        | Opcode::F2_sffixupn
        | Opcode::F2_sffixupd
        | Opcode::F2_sffixupr => {
            let kind = match op {
                Opcode::F2_sfrecipa => HexFpRecipKind::SfRecipa,
                Opcode::F2_sfinvsqrta => HexFpRecipKind::SfInvSqrtA,
                Opcode::F2_sffixupn => HexFpRecipKind::SfFixupN,
                Opcode::F2_sffixupd => HexFpRecipKind::SfFixupD,
                _ => HexFpRecipKind::SfFixupR,
            };
            let (value, adjustment) = status.reciprocal(kind, ctx.r(s), ctx.r(t));
            ctx.set_r(rd, value);
            if matches!(kind, HexFpRecipKind::SfRecipa | HexFpRecipKind::SfInvSqrtA) {
                ctx.set_p(fld(d, b'e'), adjustment);
            }
        }
        _ => return false,
    }
    // Immediate constructors only assemble bits. The remaining forms
    // use the FP unit, including :lib and class tests that cancel new flags.
    *packet_fp |= !matches!(
        op,
        Opcode::F2_sfimm_p | Opcode::F2_sfimm_n | Opcode::F2_dfimm_p | Opcode::F2_dfimm_n
    );
    ctx.usr_or |= status.flags;
    true
}
