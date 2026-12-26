//! Which operations and operands belong to the vector part of the x86 ISA.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{ArchReg, VReg, X86Reg};

/// Whether `op` belongs to the vector, floating-point, MMX or x87 part of the
/// x86 instruction set, by its kind or because it uses one of the registers.
///
/// An instruction with at least one such operation is a vector instruction.
pub fn is_x86_vector_op(op: &SmirOp) -> bool {
    let vector_register = |reg: &VReg| {
        matches!(
            reg,
            VReg::Arch(ArchReg::X86(
                X86Reg::Xmm(_) | X86Reg::Ymm(_) | X86Reg::Zmm(_) | X86Reg::Mm(_) | X86Reg::K(_)
            ))
        )
    };
    is_vector_kind(&op.kind)
        || op.kind.dests().iter().any(vector_register)
        || op.kind.source_vregs().iter().any(vector_register)
}

/// Whether `kind` is a vector, floating-point, MMX or x87 operation.
pub(super) fn is_vector_kind(kind: &OpKind) -> bool {
    is_generic_vector_kind(kind) || is_x86_fp_kind(kind) || is_x86_integer_kind(kind)
}

/// Operations that several guest instruction sets share.
fn is_generic_vector_kind(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::FAdd { .. }
            | OpKind::FSub { .. }
            | OpKind::FMul { .. }
            | OpKind::FDiv { .. }
            | OpKind::FFma { .. }
            | OpKind::FAbs { .. }
            | OpKind::FNeg { .. }
            | OpKind::FSqrt { .. }
            | OpKind::FMin { .. }
            | OpKind::FMax { .. }
            | OpKind::FCmp { .. }
            | OpKind::FConvert { .. }
            | OpKind::IntToFp { .. }
            | OpKind::FpToInt { .. }
            | OpKind::FRound { .. }
            | OpKind::VAdd { .. }
            | OpKind::VSub { .. }
            | OpKind::VAddSubSat { .. }
            | OpKind::VMax { .. }
            | OpKind::VMin { .. }
            | OpKind::VMinMax { .. }
            | OpKind::VMul { .. }
            | OpKind::VMulShiftSat { .. }
            | OpKind::VDiv { .. }
            | OpKind::VUnary { .. }
            | OpKind::VReduce { .. }
            | OpKind::VFMinMaxNm { .. }
            | OpKind::VPermute { .. }
            | OpKind::VPermute2 { .. }
            | OpKind::VTableLookup { .. }
            | OpKind::VAnd { .. }
            | OpKind::VAndNot { .. }
            | OpKind::VOr { .. }
            | OpKind::VXor { .. }
            | OpKind::VBitSelect { .. }
            | OpKind::VLane { .. }
            | OpKind::VLaneUnary { .. }
            | OpKind::VWidenMul { .. }
            | OpKind::VWidenExt { .. }
            | OpKind::VWidenAddSub { .. }
            | OpKind::VPackSat { .. }
            | OpKind::VBlend { .. }
            | OpKind::VShift { .. }
            | OpKind::VCmp { .. }
            | OpKind::VMov { .. }
            | OpKind::VBroadcast { .. }
            | OpKind::VInsertLane { .. }
            | OpKind::VExtractLane { .. }
            | OpKind::VShuffle { .. }
            | OpKind::VInterleave { .. }
            | OpKind::VByteShuffle { .. }
            | OpKind::VHorizontalBin { .. }
            | OpKind::VLoad { .. }
            | OpKind::PredVLoad { .. }
            | OpKind::VStore { .. }
            | OpKind::VFma { .. }
            | OpKind::VDotProduct { .. }
            | OpKind::VDotProductExt { .. }
            | OpKind::VDotProductBF16 { .. }
            | OpKind::VMultiplyAdd52 { .. }
            | OpKind::VPopcnt { .. }
            | OpKind::VLeadingZeros { .. }
            | OpKind::VConflict { .. }
            | OpKind::VShuffleBitQM { .. }
            | OpKind::VCompress { .. }
            | OpKind::VExpand { .. }
            | OpKind::VCvtFP32ToBF16 { .. }
            | OpKind::VCvtBF16ToFP32 { .. }
            | OpKind::VCvtFpToIntSat { .. }
            | OpKind::VFP16Arith { .. }
            | OpKind::VMpsadbw { .. }
            | OpKind::VSadBytes { .. }
    )
}

/// x86 floating-point operations, including the control registers.
fn is_x86_fp_kind(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::X86FpCompare { .. }
            | OpKind::X86VectorFpCompare { .. }
            | OpKind::X86GetExponent { .. }
            | OpKind::X86GetMantissa { .. }
            | OpKind::X86RoundScale { .. }
            | OpKind::X86Reduce { .. }
            | OpKind::X86Range { .. }
            | OpKind::X86FixupImm { .. }
            | OpKind::X86Exp2 { .. }
            | OpKind::X86Recip14 { .. }
            | OpKind::X86Rsqrt14 { .. }
            | OpKind::X86RecipFp16 { .. }
            | OpKind::X86RsqrtFp16 { .. }
            | OpKind::X86Recip28 { .. }
            | OpKind::X86Rsqrt28 { .. }
            | OpKind::X86ScaleF { .. }
            | OpKind::X86FpToInt { .. }
            | OpKind::X86ScalarFpToIntSat { .. }
            | OpKind::X86IntToFp { .. }
            | OpKind::X86FpConvert { .. }
            | OpKind::X86PackedFpConvert { .. }
            | OpKind::X86PackedIntToFp { .. }
            | OpKind::X86PackedFpToInt { .. }
            | OpKind::X86PackedIntToFp16 { .. }
            | OpKind::X86PackedFp16ToInt { .. }
            | OpKind::X86PackedFpConvertStore { .. }
            | OpKind::X86Convert16ToFp32 { .. }
            | OpKind::X86Round { .. }
            | OpKind::X86DotProduct { .. }
            | OpKind::X86FpBinary { .. }
            | OpKind::X86Sqrt { .. }
            | OpKind::X86Fma { .. }
            | OpKind::X86FP16Fma { .. }
            | OpKind::X86FP16Complex { .. }
            | OpKind::X86FourFma { .. }
            | OpKind::X86ThreeDNow { .. }
            | OpKind::X86LoadMxcsr { .. }
            | OpKind::X86StoreMxcsr { .. }
            | OpKind::X86X87Control { .. }
            | OpKind::X86X87Data { .. }
    )
}

/// x86 integer, permutation and cryptographic vector operations.
fn is_x86_integer_kind(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::VX86MinMax { .. }
            | OpKind::X86FourDotProduct { .. }
            | OpKind::X86PermuteBytesWords { .. }
            | OpKind::X86NarrowInt { .. }
            | OpKind::X86Phminposuw { .. }
            | OpKind::X86MovMask { .. }
            | OpKind::X86MovdQ { .. }
            | OpKind::X86Aes { .. }
            | OpKind::X86Sha32 { .. }
            | OpKind::X86Sha512Msg1 { .. }
            | OpKind::X86Sha512Msg2 { .. }
            | OpKind::X86Sha512Rounds2 { .. }
            | OpKind::X86Sm3Msg1 { .. }
            | OpKind::X86Sm3Msg2 { .. }
            | OpKind::X86Sm3Rounds2 { .. }
            | OpKind::X86Sm4 { .. }
            | OpKind::X86PackedStringCompare { .. }
            | OpKind::X86PackedShiftImm { .. }
            | OpKind::X86PackedAlignRight { .. }
            | OpKind::X86PackedShuffleImm { .. }
            | OpKind::X86PackedShift { .. }
            | OpKind::X86PackedShiftVariable { .. }
            | OpKind::X86PackedRotate { .. }
            | OpKind::X86XopPackedBit { .. }
            | OpKind::X86TernaryLogic { .. }
            | OpKind::X86PackedFunnelShift { .. }
            | OpKind::X86MultiShiftQB { .. }
            | OpKind::X86RequireSse4a
            | OpKind::X86RequireXop
            | OpKind::X86Sse4aBitfield { .. }
            | OpKind::X86Sse4aMovntStore { .. }
            | OpKind::X86Opmask(_)
    )
}
