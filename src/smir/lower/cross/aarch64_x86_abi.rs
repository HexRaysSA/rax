//! Shared ABI descriptor encodings between `Aarch64X86_64Lowerer` and its
//! runtime helpers (`atomic_rmw_fn`, `cas_fn`, `cas_pair_fn`, `fp_op_fn`,
//! `simd_op_fn`). Kept unconditional so lowering builds with
//! `--no-default-features`.

use crate::smir::ir::ops::{
    ArmSimdLongKind, ArmSimdLongOp, ArmSimdNarrowKind, ArmSimdNarrowMode, ArmSimdNarrowOp,
    ArmSimdPart, ArmSimdSaturatingForm, ArmSimdSaturatingKind, ArmSimdSaturatingOp,
};
use crate::smir::ir::types::{
    AtomicOp, FpPrecision, FpRoundMode, MemoryOrder, OpWidth, ShiftOp, VLaneOp, VecCmpCond,
    VecElementType, VecPermuteKind, VecReduceOp, VecUnaryOp, VecWidth,
};

// ============================================================================
// Atomic operation / ordering codes
// ============================================================================

pub fn encode_atomic_op(op: AtomicOp) -> u64 {
    match op {
        AtomicOp::Add => 0,
        AtomicOp::Sub => 1,
        AtomicOp::Neg => 2,
        AtomicOp::And => 3,
        AtomicOp::Or => 4,
        AtomicOp::Xor => 5,
        AtomicOp::Nand => 6,
        AtomicOp::Max => 7,
        AtomicOp::Min => 8,
        AtomicOp::Umax => 9,
        AtomicOp::Umin => 10,
        AtomicOp::Swap => 11,
    }
}

pub fn decode_atomic_op(code: u64) -> Option<AtomicOp> {
    Some(match code {
        0 => AtomicOp::Add,
        1 => AtomicOp::Sub,
        2 => AtomicOp::Neg,
        3 => AtomicOp::And,
        4 => AtomicOp::Or,
        5 => AtomicOp::Xor,
        6 => AtomicOp::Nand,
        7 => AtomicOp::Max,
        8 => AtomicOp::Min,
        9 => AtomicOp::Umax,
        10 => AtomicOp::Umin,
        11 => AtomicOp::Swap,
        _ => return None,
    })
}

pub fn encode_memory_order(order: MemoryOrder) -> u64 {
    match order {
        MemoryOrder::Relaxed => 0,
        MemoryOrder::Acquire => 1,
        MemoryOrder::Release => 2,
        MemoryOrder::AcqRel => 3,
        MemoryOrder::SeqCst => 4,
    }
}

pub fn decode_memory_order(code: u64) -> Option<MemoryOrder> {
    Some(match code {
        0 => MemoryOrder::Relaxed,
        1 => MemoryOrder::Acquire,
        2 => MemoryOrder::Release,
        3 => MemoryOrder::AcqRel,
        4 => MemoryOrder::SeqCst,
        _ => return None,
    })
}

// ============================================================================
// Scalar FP helper descriptor
// ============================================================================

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A64FpOpCode {
    FAdd = 0,
    FSub = 1,
    FMul = 2,
    FDiv = 3,
    FFma = 4,
    FSqrt = 5,
    FAbs = 6,
    FNeg = 7,
    FMin = 8,
    FMax = 9,
    FCmp = 10,
    FConvert = 11,
    IntToFp = 12,
    FpToInt = 13,
    FRound = 14,
}

impl A64FpOpCode {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::FAdd,
            1 => Self::FSub,
            2 => Self::FMul,
            3 => Self::FDiv,
            4 => Self::FFma,
            5 => Self::FSqrt,
            6 => Self::FAbs,
            7 => Self::FNeg,
            8 => Self::FMin,
            9 => Self::FMax,
            10 => Self::FCmp,
            11 => Self::FConvert,
            12 => Self::IntToFp,
            13 => Self::FpToInt,
            14 => Self::FRound,
            _ => return None,
        })
    }
}

pub fn encode_fp_precision(p: FpPrecision) -> Option<u8> {
    match p {
        FpPrecision::F16 => Some(0),
        FpPrecision::F32 => Some(1),
        FpPrecision::F64 => Some(2),
        FpPrecision::F80 => None,
    }
}

pub fn decode_fp_precision(v: u8) -> Option<FpPrecision> {
    match v {
        0 => Some(FpPrecision::F16),
        1 => Some(FpPrecision::F32),
        2 => Some(FpPrecision::F64),
        _ => None,
    }
}

pub fn encode_int_width(w: OpWidth) -> Option<u8> {
    match w {
        OpWidth::W8 => Some(0),
        OpWidth::W16 => Some(1),
        OpWidth::W32 => Some(2),
        OpWidth::W64 => Some(3),
        OpWidth::W128 => None,
    }
}

pub fn decode_int_width_bits(v: u8) -> Option<u32> {
    match v {
        0 => Some(8),
        1 => Some(16),
        2 => Some(32),
        3 => Some(64),
        _ => None,
    }
}

pub fn encode_round_mode(m: FpRoundMode) -> u8 {
    match m {
        FpRoundMode::RoundNearest => 0,
        FpRoundMode::RoundNearestTiesAway => 1,
        FpRoundMode::RoundTowardZero => 2,
        FpRoundMode::RoundUp => 3,
        FpRoundMode::RoundDown => 4,
        FpRoundMode::Dynamic => 5,
    }
}

pub fn decode_round_mode(v: u8) -> Option<FpRoundMode> {
    Some(match v {
        0 => FpRoundMode::RoundNearest,
        1 => FpRoundMode::RoundNearestTiesAway,
        2 => FpRoundMode::RoundTowardZero,
        3 => FpRoundMode::RoundUp,
        4 => FpRoundMode::RoundDown,
        5 => FpRoundMode::Dynamic,
        _ => return None,
    })
}

/// Pack scalar FP descriptor:
/// - `[7:0]`   opcode ([`A64FpOpCode`])
/// - `[11:8]`  primary precision (0=F16, 1=F32, 2=F64)
/// - `[15:12]` secondary precision (FConvert `to`) or integer width (`0..=3`)
/// - `[19:16]` rounding mode ([`FpRoundMode`])
/// - `[20]`    signed / exact / signal_all_nans flag
pub fn pack_fp_desc(
    op: A64FpOpCode,
    prec: u8,
    prec2_or_width: u8,
    round_mode: u8,
    flag: bool,
) -> u64 {
    u64::from(op as u8)
        | (u64::from(prec & 0xF) << 8)
        | (u64::from(prec2_or_width & 0xF) << 12)
        | (u64::from(round_mode & 0xF) << 16)
        | (u64::from(flag) << 20)
}

pub fn unpack_fp_desc(desc: u64) -> Option<(A64FpOpCode, u8, u8, u8, bool)> {
    let op = A64FpOpCode::from_u8((desc & 0xFF) as u8)?;
    let prec = ((desc >> 8) & 0xF) as u8;
    let prec2 = ((desc >> 12) & 0xF) as u8;
    let round = ((desc >> 16) & 0xF) as u8;
    let flag = ((desc >> 20) & 1) != 0;
    Some((op, prec, prec2, round, flag))
}

// ============================================================================
// SIMD helper descriptor
// ============================================================================

#[repr(u64)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A64SimdOpCode {
    VAdd = 1,
    VSub = 2,
    VMul = 3,
    VDiv = 4,
    VMax = 5,
    VMin = 6,
    VFMinMaxNm = 7,
    VFma = 8,
    VUnary = 9,
    VReduce = 10,
    VPermute2 = 11,
    VTableLookup = 12,
    VAddSubSat = 13,
    VLane = 14,
    VNavg = 15,
    VShift = 16,
    VShiftAcc = 17,
    VCmp = 18,
    VInterleave = 19,
    VShuffle = 20,
    VByteShuffle = 21,
    VHorizontalBin = 22,
    ArmSimdSaturating = 23,
    ArmSimdLong = 24,
    ArmSimdNarrow = 25,
}

impl A64SimdOpCode {
    pub fn from_u64(v: u64) -> Option<Self> {
        Some(match v {
            1 => Self::VAdd,
            2 => Self::VSub,
            3 => Self::VMul,
            4 => Self::VDiv,
            5 => Self::VMax,
            6 => Self::VMin,
            7 => Self::VFMinMaxNm,
            8 => Self::VFma,
            9 => Self::VUnary,
            10 => Self::VReduce,
            11 => Self::VPermute2,
            12 => Self::VTableLookup,
            13 => Self::VAddSubSat,
            14 => Self::VLane,
            15 => Self::VNavg,
            16 => Self::VShift,
            17 => Self::VShiftAcc,
            18 => Self::VCmp,
            19 => Self::VInterleave,
            20 => Self::VShuffle,
            21 => Self::VByteShuffle,
            22 => Self::VHorizontalBin,
            23 => Self::ArmSimdSaturating,
            24 => Self::ArmSimdLong,
            25 => Self::ArmSimdNarrow,
            _ => return None,
        })
    }
}

pub fn encode_elem(e: VecElementType) -> u8 {
    match e {
        VecElementType::I8 => 0,
        VecElementType::I16 => 1,
        VecElementType::I32 => 2,
        VecElementType::I64 => 3,
        VecElementType::F16 => 4,
        VecElementType::F32 => 5,
        VecElementType::F64 => 6,
    }
}

pub fn decode_elem(v: u8) -> Option<VecElementType> {
    Some(match v {
        0 => VecElementType::I8,
        1 => VecElementType::I16,
        2 => VecElementType::I32,
        3 => VecElementType::I64,
        4 => VecElementType::F16,
        5 => VecElementType::F32,
        6 => VecElementType::F64,
        _ => return None,
    })
}

pub fn encode_vec_unary(op: VecUnaryOp) -> u8 {
    match op {
        VecUnaryOp::FAbs => 0,
        VecUnaryOp::FNeg => 1,
        VecUnaryOp::FSqrt => 2,
        VecUnaryOp::FRecipEstimate => 3,
        VecUnaryOp::FRsqrtEstimate => 4,
        VecUnaryOp::Neg => 5,
        VecUnaryOp::Abs => 6,
        VecUnaryOp::Clz => 7,
        VecUnaryOp::Cls => 8,
        VecUnaryOp::Rbit => 9,
        VecUnaryOp::Cnt => 10,
        VecUnaryOp::Not => 11,
        VecUnaryOp::Rev16 => 12,
        VecUnaryOp::Rev32 => 13,
        VecUnaryOp::Rev64 => 14,
    }
}

pub fn decode_vec_unary(v: u8) -> Option<VecUnaryOp> {
    Some(match v {
        0 => VecUnaryOp::FAbs,
        1 => VecUnaryOp::FNeg,
        2 => VecUnaryOp::FSqrt,
        3 => VecUnaryOp::FRecipEstimate,
        4 => VecUnaryOp::FRsqrtEstimate,
        5 => VecUnaryOp::Neg,
        6 => VecUnaryOp::Abs,
        7 => VecUnaryOp::Clz,
        8 => VecUnaryOp::Cls,
        9 => VecUnaryOp::Rbit,
        10 => VecUnaryOp::Cnt,
        11 => VecUnaryOp::Not,
        12 => VecUnaryOp::Rev16,
        13 => VecUnaryOp::Rev32,
        14 => VecUnaryOp::Rev64,
        _ => return None,
    })
}

pub fn encode_vec_reduce(op: VecReduceOp) -> u8 {
    match op {
        VecReduceOp::Add => 0,
        VecReduceOp::SMax => 1,
        VecReduceOp::UMax => 2,
        VecReduceOp::SMin => 3,
        VecReduceOp::UMin => 4,
        VecReduceOp::FMax => 5,
        VecReduceOp::FMin => 6,
        VecReduceOp::FMaxNm => 7,
        VecReduceOp::FMinNm => 8,
        VecReduceOp::SAddLong => 9,
        VecReduceOp::UAddLong => 10,
    }
}

pub fn decode_vec_reduce(v: u8) -> Option<VecReduceOp> {
    Some(match v {
        0 => VecReduceOp::Add,
        1 => VecReduceOp::SMax,
        2 => VecReduceOp::UMax,
        3 => VecReduceOp::SMin,
        4 => VecReduceOp::UMin,
        5 => VecReduceOp::FMax,
        6 => VecReduceOp::FMin,
        7 => VecReduceOp::FMaxNm,
        8 => VecReduceOp::FMinNm,
        9 => VecReduceOp::SAddLong,
        10 => VecReduceOp::UAddLong,
        _ => return None,
    })
}

pub fn encode_vec_permute(k: VecPermuteKind) -> u8 {
    match k {
        VecPermuteKind::Zip1 => 0,
        VecPermuteKind::Zip2 => 1,
        VecPermuteKind::Uzp1 => 2,
        VecPermuteKind::Uzp2 => 3,
        VecPermuteKind::Trn1 => 4,
        VecPermuteKind::Trn2 => 5,
    }
}

pub fn decode_vec_permute(v: u8) -> Option<VecPermuteKind> {
    Some(match v {
        0 => VecPermuteKind::Zip1,
        1 => VecPermuteKind::Zip2,
        2 => VecPermuteKind::Uzp1,
        3 => VecPermuteKind::Uzp2,
        4 => VecPermuteKind::Trn1,
        5 => VecPermuteKind::Trn2,
        _ => return None,
    })
}

pub fn encode_vec_cmp(c: VecCmpCond) -> u8 {
    match c {
        VecCmpCond::Eq => 0,
        VecCmpCond::Ne => 1,
        VecCmpCond::Lt => 2,
        VecCmpCond::Le => 3,
        VecCmpCond::Gt => 4,
        VecCmpCond::Ge => 5,
        VecCmpCond::Ltu => 6,
        VecCmpCond::Leu => 7,
        VecCmpCond::Gtu => 8,
        VecCmpCond::Geu => 9,
        VecCmpCond::False => 10,
        VecCmpCond::True => 11,
    }
}

pub fn decode_vec_cmp(v: u8) -> Option<VecCmpCond> {
    Some(match v {
        0 => VecCmpCond::Eq,
        1 => VecCmpCond::Ne,
        2 => VecCmpCond::Lt,
        3 => VecCmpCond::Le,
        4 => VecCmpCond::Gt,
        5 => VecCmpCond::Ge,
        6 => VecCmpCond::Ltu,
        7 => VecCmpCond::Leu,
        8 => VecCmpCond::Gtu,
        9 => VecCmpCond::Geu,
        10 => VecCmpCond::False,
        11 => VecCmpCond::True,
        _ => return None,
    })
}

pub fn encode_vlane_op(op: VLaneOp) -> u8 {
    match op {
        VLaneOp::Add => 0,
        VLaneOp::Sub => 1,
        VLaneOp::Mul => 2,
        VLaneOp::Min => 3,
        VLaneOp::Max => 4,
        VLaneOp::And => 5,
        VLaneOp::Or => 6,
        VLaneOp::Xor => 7,
        VLaneOp::AndNot => 8,
        VLaneOp::OrNot => 9,
        VLaneOp::Not => 10,
        VLaneOp::AddSat => 11,
        VLaneOp::SubSat => 12,
        VLaneOp::Avg => 13,
        VLaneOp::AvgRnd => 14,
        VLaneOp::Sign => 15,
        VLaneOp::AbsDiff => 16,
        VLaneOp::ShiftSigned8 => 17,
        VLaneOp::ShiftSigned8Rnd => 18,
    }
}

pub fn decode_vlane_op(v: u8) -> Option<VLaneOp> {
    Some(match v {
        0 => VLaneOp::Add,
        1 => VLaneOp::Sub,
        2 => VLaneOp::Mul,
        3 => VLaneOp::Min,
        4 => VLaneOp::Max,
        5 => VLaneOp::And,
        6 => VLaneOp::Or,
        7 => VLaneOp::Xor,
        8 => VLaneOp::AndNot,
        9 => VLaneOp::OrNot,
        10 => VLaneOp::Not,
        11 => VLaneOp::AddSat,
        12 => VLaneOp::SubSat,
        13 => VLaneOp::Avg,
        14 => VLaneOp::AvgRnd,
        15 => VLaneOp::Sign,
        16 => VLaneOp::AbsDiff,
        17 => VLaneOp::ShiftSigned8,
        18 => VLaneOp::ShiftSigned8Rnd,
        _ => return None,
    })
}

pub fn encode_shift_op(op: ShiftOp) -> u8 {
    match op {
        ShiftOp::Lsl => 0,
        ShiftOp::Lsr => 1,
        ShiftOp::Asr => 2,
        ShiftOp::Ror => 3,
        ShiftOp::Rrx => 4,
    }
}

pub fn decode_shift_op(v: u8) -> Option<ShiftOp> {
    Some(match v {
        0 => ShiftOp::Lsl,
        1 => ShiftOp::Lsr,
        2 => ShiftOp::Asr,
        3 => ShiftOp::Ror,
        4 => ShiftOp::Rrx,
        _ => return None,
    })
}

/// Pack common SIMD metadata into `arg0`:
/// `[7:0]` elem, `[15:8]` lanes, `[23:16]` subop, `[31:24]` flags, `[39:32]` aux.
pub fn pack_simd_meta(elem: VecElementType, lanes: u8, subop: u8, flags: u8, aux: u8) -> u64 {
    u64::from(encode_elem(elem))
        | (u64::from(lanes) << 8)
        | (u64::from(subop) << 16)
        | (u64::from(flags) << 24)
        | (u64::from(aux) << 32)
}

pub fn unpack_simd_meta(arg0: u64) -> Option<(VecElementType, u8, u8, u8, u8)> {
    let elem = decode_elem((arg0 & 0xFF) as u8)?;
    let lanes = ((arg0 >> 8) & 0xFF) as u8;
    let subop = ((arg0 >> 16) & 0xFF) as u8;
    let flags = ((arg0 >> 24) & 0xFF) as u8;
    let aux = ((arg0 >> 32) & 0xFF) as u8;
    Some((elem, lanes, subop, flags, aux))
}

/// Pack an [`ArmSimdSaturatingOp`] into `(arg0, arg1)` (excluding register IDs).
pub fn pack_arm_saturating(op: &ArmSimdSaturatingOp) -> (u64, u64) {
    let form = match op.form {
        ArmSimdSaturatingForm::Scalar => 0u8,
        ArmSimdSaturatingForm::Vector64 => 1,
        ArmSimdSaturatingForm::Vector128 => 2,
    };
    let (kind_tag, flag_bits, aux_byte) = match op.kind {
        ArmSimdSaturatingKind::Add => (0u8, 0u8, 0u8),
        ArmSimdSaturatingKind::Subtract => (1, 0, 0),
        ArmSimdSaturatingKind::MixedAccumulate => (2, 0, 0),
        ArmSimdSaturatingKind::Absolute => (3, 0, 0),
        ArmSimdSaturatingKind::Negate => (4, 0, 0),
        ArmSimdSaturatingKind::ShiftRegister { rounding } => (5, u8::from(rounding), 0),
        ArmSimdSaturatingKind::ShiftImmediate { amount } => (6, 0, amount),
        ArmSimdSaturatingKind::ShiftSignedToUnsigned { amount } => (7, 0, amount),
        ArmSimdSaturatingKind::DoublingMultiplyHigh { rounding, lane } => (
            8,
            u8::from(rounding) | (u8::from(lane.is_some()) << 1),
            lane.unwrap_or(0),
        ),
    };
    let arg0 = pack_simd_meta(
        op.elem,
        form,
        kind_tag,
        flag_bits | (u8::from(op.signed) << 4) | (u8::from(op.src2.is_some()) << 5),
        aux_byte,
    );
    (arg0, 0)
}

pub fn unpack_arm_saturating(
    arg0: u64,
) -> Option<(
    VecElementType,
    ArmSimdSaturatingForm,
    ArmSimdSaturatingKind,
    bool,
    bool,
)> {
    let (elem, form_tag, kind_tag, flags, aux) = unpack_simd_meta(arg0)?;
    let form = match form_tag {
        0 => ArmSimdSaturatingForm::Scalar,
        1 => ArmSimdSaturatingForm::Vector64,
        2 => ArmSimdSaturatingForm::Vector128,
        _ => return None,
    };
    let signed = (flags & (1 << 4)) != 0;
    let has_src2 = (flags & (1 << 5)) != 0;
    let kind = match kind_tag {
        0 => ArmSimdSaturatingKind::Add,
        1 => ArmSimdSaturatingKind::Subtract,
        2 => ArmSimdSaturatingKind::MixedAccumulate,
        3 => ArmSimdSaturatingKind::Absolute,
        4 => ArmSimdSaturatingKind::Negate,
        5 => ArmSimdSaturatingKind::ShiftRegister {
            rounding: (flags & 1) != 0,
        },
        6 => ArmSimdSaturatingKind::ShiftImmediate { amount: aux },
        7 => ArmSimdSaturatingKind::ShiftSignedToUnsigned { amount: aux },
        8 => ArmSimdSaturatingKind::DoublingMultiplyHigh {
            rounding: (flags & 1) != 0,
            lane: ((flags & 2) != 0).then_some(aux),
        },
        _ => return None,
    };
    Some((elem, form, kind, signed, has_src2))
}

fn encode_part(part: ArmSimdPart) -> u8 {
    match part {
        ArmSimdPart::LowerHalf => 0,
        ArmSimdPart::UpperHalf => 1,
        ArmSimdPart::Scalar => 2,
    }
}

fn decode_part(v: u8) -> Option<ArmSimdPart> {
    Some(match v {
        0 => ArmSimdPart::LowerHalf,
        1 => ArmSimdPart::UpperHalf,
        2 => ArmSimdPart::Scalar,
        _ => return None,
    })
}

pub fn pack_arm_long(op: &ArmSimdLongOp) -> (u64, u64) {
    let (kind_tag, extra_flags, aux) = match op.kind {
        ArmSimdLongKind::Add => (0u8, 0u8, 0u8),
        ArmSimdLongKind::Subtract => (1, 0, 0),
        ArmSimdLongKind::AddWide => (2, 0, 0),
        ArmSimdLongKind::SubtractWide => (3, 0, 0),
        ArmSimdLongKind::AbsoluteDifference => (4, 0, 0),
        ArmSimdLongKind::AbsoluteDifferenceAccumulate => (5, 0, 0),
        ArmSimdLongKind::Multiply => (6, 0, 0),
        ArmSimdLongKind::MultiplyAccumulate => (7, 0, 0),
        ArmSimdLongKind::MultiplySubtract => (8, 0, 0),
        ArmSimdLongKind::SaturatingDoublingMultiply => (9, 0, 0),
        ArmSimdLongKind::SaturatingDoublingMultiplyAccumulate => (10, 0, 0),
        ArmSimdLongKind::SaturatingDoublingMultiplySubtract => (11, 0, 0),
        ArmSimdLongKind::ShiftLeft { amount } => (12, 0, amount),
        ArmSimdLongKind::PairwiseAdd { width, accumulate } => (
            13,
            u8::from(accumulate) | (u8::from(width == VecWidth::V128) << 1),
            0,
        ),
    };
    let flags = extra_flags | (u8::from(op.signed) << 4) | (u8::from(op.src2.is_some()) << 5);
    (
        pack_simd_meta(op.elem, encode_part(op.part), kind_tag, flags, aux),
        0,
    )
}

pub fn unpack_arm_long(
    arg0: u64,
) -> Option<(VecElementType, ArmSimdPart, ArmSimdLongKind, bool, bool)> {
    let (elem, part_tag, kind_tag, flags, aux) = unpack_simd_meta(arg0)?;
    let part = decode_part(part_tag)?;
    let signed = (flags & (1 << 4)) != 0;
    let has_src2 = (flags & (1 << 5)) != 0;
    let kind = match kind_tag {
        0 => ArmSimdLongKind::Add,
        1 => ArmSimdLongKind::Subtract,
        2 => ArmSimdLongKind::AddWide,
        3 => ArmSimdLongKind::SubtractWide,
        4 => ArmSimdLongKind::AbsoluteDifference,
        5 => ArmSimdLongKind::AbsoluteDifferenceAccumulate,
        6 => ArmSimdLongKind::Multiply,
        7 => ArmSimdLongKind::MultiplyAccumulate,
        8 => ArmSimdLongKind::MultiplySubtract,
        9 => ArmSimdLongKind::SaturatingDoublingMultiply,
        10 => ArmSimdLongKind::SaturatingDoublingMultiplyAccumulate,
        11 => ArmSimdLongKind::SaturatingDoublingMultiplySubtract,
        12 => ArmSimdLongKind::ShiftLeft { amount: aux },
        13 => ArmSimdLongKind::PairwiseAdd {
            width: if (flags & 2) != 0 {
                VecWidth::V128
            } else {
                VecWidth::V64
            },
            accumulate: (flags & 1) != 0,
        },
        _ => return None,
    };
    Some((elem, part, kind, signed, has_src2))
}

fn encode_narrow_mode(m: ArmSimdNarrowMode) -> u8 {
    match m {
        ArmSimdNarrowMode::Truncate => 0,
        ArmSimdNarrowMode::SignedSaturate => 1,
        ArmSimdNarrowMode::UnsignedSaturate => 2,
        ArmSimdNarrowMode::SignedToUnsigned => 3,
    }
}

fn decode_narrow_mode(v: u8) -> Option<ArmSimdNarrowMode> {
    Some(match v {
        0 => ArmSimdNarrowMode::Truncate,
        1 => ArmSimdNarrowMode::SignedSaturate,
        2 => ArmSimdNarrowMode::UnsignedSaturate,
        3 => ArmSimdNarrowMode::SignedToUnsigned,
        _ => return None,
    })
}

pub fn pack_arm_narrow(op: &ArmSimdNarrowOp) -> (u64, u64) {
    let (kind_tag, extra_flags, aux) = match op.kind {
        ArmSimdNarrowKind::Extract { mode } => (0u8, encode_narrow_mode(mode), 0u8),
        ArmSimdNarrowKind::HighArithmetic { subtract, rounding } => {
            (1, u8::from(subtract) | (u8::from(rounding) << 1), 0)
        }
        ArmSimdNarrowKind::ShiftRight {
            amount,
            rounding,
            mode,
        } => (
            2,
            encode_narrow_mode(mode) | (u8::from(rounding) << 2),
            amount,
        ),
    };
    let flags = extra_flags | (u8::from(op.src2.is_some()) << 5);
    (
        pack_simd_meta(op.elem, encode_part(op.part), kind_tag, flags, aux),
        0,
    )
}

pub fn unpack_arm_narrow(
    arg0: u64,
) -> Option<(VecElementType, ArmSimdPart, ArmSimdNarrowKind, bool)> {
    let (elem, part_tag, kind_tag, flags, aux) = unpack_simd_meta(arg0)?;
    let part = decode_part(part_tag)?;
    let has_src2 = (flags & (1 << 5)) != 0;
    let kind = match kind_tag {
        0 => ArmSimdNarrowKind::Extract {
            mode: decode_narrow_mode(flags & 3)?,
        },
        1 => ArmSimdNarrowKind::HighArithmetic {
            subtract: (flags & 1) != 0,
            rounding: (flags & 2) != 0,
        },
        2 => ArmSimdNarrowKind::ShiftRight {
            amount: aux,
            rounding: (flags & 4) != 0,
            mode: decode_narrow_mode(flags & 3)?,
        },
        _ => return None,
    };
    Some((elem, part, kind, has_src2))
}
