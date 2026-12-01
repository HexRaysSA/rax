//! Compact zero-heap-allocation 128-bit descriptor codec for the AVX-512 /
//! AVX10 / VNNI software lowering bridge.

use crate::smir::ir::ops::{OpKind, SmirOp, X86OpHint, X86SatFpFormat};
use crate::smir::ir::types::{
    ArchReg, Avx10FP16Op, FpRoundMode, OpWidth, ShiftOp, VReg, VecElementType, VecWidth,
    X86NarrowMode, X86Reg,
};
use crate::smir::lower::CodeBuffer;

use super::Avx10Lowerer;

// ============================================================================
// Compact 128-bit descriptor codec (zero heap allocation, passed in RSI + RDX)
// ============================================================================

const TAG_VDOT_PRODUCT: u8 = 0;
const TAG_VDOT_PRODUCT_EXT: u8 = 1;
const TAG_VMUL_ADD52: u8 = 2;
const TAG_VPOPCNT: u8 = 3;
const TAG_VCONFLICT: u8 = 4;
const TAG_VLEADING_ZEROS: u8 = 5;
const TAG_VPERMUTE: u8 = 6;
const TAG_X86_PERMUTE_BW: u8 = 7;
pub(super) const TAG_VSHUFFLE_BIT_QM: u8 = 8;
const TAG_VCOMPRESS: u8 = 9;
const TAG_VEXPAND: u8 = 10;
const TAG_X86_NARROW_INT: u8 = 11;
const TAG_VDOT_PRODUCT_BF16: u8 = 12;
const TAG_VCVT_FP32_TO_BF16: u8 = 13;
const TAG_VCVT_BF16_TO_FP32: u8 = 14;
const TAG_VFP16_ARITH: u8 = 15;
pub(super) const TAG_X86_SCALAR_FP_TO_INT_SAT: u8 = 16;
const TAG_VCVT_FP_TO_INT_SAT: u8 = 17;
const TAG_VMINMAX: u8 = 18;
const TAG_X86_PACKED_SHIFT_VAR: u8 = 19;
const TAG_X86_PACKED_ROTATE: u8 = 20;
const TAG_X86_TERNARY_LOGIC: u8 = 21;
const TAG_X86_PACKED_FUNNEL_SHIFT: u8 = 22;
const TAG_X86_MULTISHIFT_QB: u8 = 23;
const TAG_VMPSADBW: u8 = 24;

const REG_NONE: u8 = 0xFF;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Avx10SwDesc {
    pub(crate) lo: u64,
    pub(crate) hi: u64,
    /// When `Some(idx)`, destination is an x86 GPR (`X86ScalarFpToIntSat`).
    pub(crate) dst_gpr: Option<u8>,
}

fn enc_vec(r: VReg) -> Option<u8> {
    match r {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(n) | X86Reg::Ymm(n) | X86Reg::Zmm(n))) if n < 32 => {
            Some(n)
        }
        _ => None,
    }
}

fn dec_vec(idx: u8) -> Option<VReg> {
    (idx < 32).then_some(VReg::Arch(ArchReg::X86(X86Reg::Zmm(idx))))
}

fn enc_k_opt(mask: Option<VReg>) -> Option<u8> {
    match mask {
        None => Some(REG_NONE),
        Some(VReg::Arch(ArchReg::X86(X86Reg::K(k)))) if k < 8 => Some(k),
        Some(_) => None,
    }
}

fn dec_k_opt(idx: u8) -> Option<Option<VReg>> {
    if idx == REG_NONE {
        Some(None)
    } else if idx < 8 {
        Some(Some(VReg::Arch(ArchReg::X86(X86Reg::K(idx)))))
    } else {
        None
    }
}

fn enc_gpr(r: VReg) -> Option<u8> {
    match r {
        VReg::Arch(ArchReg::X86(x)) => x.gpr_index().filter(|&i| i < 32),
        _ => None,
    }
}

fn dec_gpr(idx: u8) -> Option<VReg> {
    (idx < 32).then_some(VReg::Arch(ArchReg::X86(X86Reg::gpr(idx))))
}

fn enc_width(w: VecWidth) -> u8 {
    match w {
        VecWidth::V64 => 0,
        VecWidth::V128 => 1,
        VecWidth::V256 => 2,
        VecWidth::V512 => 3,
    }
}

fn dec_width(v: u8) -> Option<VecWidth> {
    Some(match v {
        0 => VecWidth::V64,
        1 => VecWidth::V128,
        2 => VecWidth::V256,
        3 => VecWidth::V512,
        _ => return None,
    })
}

fn enc_elem(e: VecElementType) -> u8 {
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

fn dec_elem(v: u8) -> Option<VecElementType> {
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

fn enc_sat_fp(f: X86SatFpFormat) -> u8 {
    match f {
        X86SatFpFormat::F16 => 0,
        X86SatFpFormat::BF16 => 1,
        X86SatFpFormat::F32 => 2,
        X86SatFpFormat::F64 => 3,
    }
}

fn dec_sat_fp(v: u8) -> Option<X86SatFpFormat> {
    Some(match v {
        0 => X86SatFpFormat::F16,
        1 => X86SatFpFormat::BF16,
        2 => X86SatFpFormat::F32,
        3 => X86SatFpFormat::F64,
        _ => return None,
    })
}

fn enc_op_width(w: OpWidth) -> Option<u8> {
    Some(match w {
        OpWidth::W8 => 0,
        OpWidth::W16 => 1,
        OpWidth::W32 => 2,
        OpWidth::W64 => 3,
        OpWidth::W128 => return None,
    })
}

fn dec_op_width(v: u8) -> Option<OpWidth> {
    Some(match v {
        0 => OpWidth::W8,
        1 => OpWidth::W16,
        2 => OpWidth::W32,
        3 => OpWidth::W64,
        _ => return None,
    })
}

fn enc_round(r: FpRoundMode) -> u8 {
    match r {
        FpRoundMode::RoundNearest => 0,
        FpRoundMode::RoundDown => 1,
        FpRoundMode::RoundUp => 2,
        FpRoundMode::RoundTowardZero => 3,
        FpRoundMode::RoundNearestTiesAway => 4,
        FpRoundMode::Dynamic => 5,
    }
}

fn dec_round(v: u8) -> Option<FpRoundMode> {
    Some(match v {
        0 => FpRoundMode::RoundNearest,
        1 => FpRoundMode::RoundDown,
        2 => FpRoundMode::RoundUp,
        3 => FpRoundMode::RoundTowardZero,
        4 => FpRoundMode::RoundNearestTiesAway,
        5 => FpRoundMode::Dynamic,
        _ => return None,
    })
}

fn enc_shift(s: ShiftOp) -> Option<u8> {
    Some(match s {
        ShiftOp::Lsl => 0,
        ShiftOp::Lsr => 1,
        ShiftOp::Asr => 2,
        ShiftOp::Ror => 3,
        ShiftOp::Rrx => return None,
    })
}

fn dec_shift(v: u8) -> Option<ShiftOp> {
    Some(match v {
        0 => ShiftOp::Lsl,
        1 => ShiftOp::Lsr,
        2 => ShiftOp::Asr,
        3 => ShiftOp::Ror,
        _ => return None,
    })
}

fn enc_narrow_mode(m: X86NarrowMode) -> u8 {
    match m {
        X86NarrowMode::Truncate => 0,
        X86NarrowMode::SignedSaturate => 1,
        X86NarrowMode::UnsignedSaturate => 2,
    }
}

fn dec_narrow_mode(v: u8) -> Option<X86NarrowMode> {
    Some(match v {
        0 => X86NarrowMode::Truncate,
        1 => X86NarrowMode::SignedSaturate,
        2 => X86NarrowMode::UnsignedSaturate,
        _ => return None,
    })
}

fn enc_fp16_op(o: Avx10FP16Op) -> u8 {
    match o {
        Avx10FP16Op::Add => 0,
        Avx10FP16Op::Sub => 1,
        Avx10FP16Op::Mul => 2,
        Avx10FP16Op::Div => 3,
        Avx10FP16Op::Sqrt => 4,
        Avx10FP16Op::Min => 5,
        Avx10FP16Op::Max => 6,
    }
}

fn dec_fp16_op(v: u8) -> Option<Avx10FP16Op> {
    Some(match v {
        0 => Avx10FP16Op::Add,
        1 => Avx10FP16Op::Sub,
        2 => Avx10FP16Op::Mul,
        3 => Avx10FP16Op::Div,
        4 => Avx10FP16Op::Sqrt,
        5 => Avx10FP16Op::Min,
        6 => Avx10FP16Op::Max,
        _ => return None,
    })
}

#[allow(clippy::too_many_arguments)]
fn pack_desc(
    tag: u8,
    dst: u8,
    src1: u8,
    src2: u8,
    src3: u8,
    mask: u8,
    width: u8,
    elem1: u8,
    elem2: u8,
    subop: u8,
    imm: u8,
    flags: u8,
    extra: u8,
    dst_gpr: Option<u8>,
) -> Avx10SwDesc {
    let lo = u64::from(tag)
        | (u64::from(dst) << 8)
        | (u64::from(src1) << 16)
        | (u64::from(src2) << 24)
        | (u64::from(src3) << 32)
        | (u64::from(mask) << 40)
        | (u64::from(width & 0xF) << 48)
        | (u64::from(elem1 & 0xF) << 52)
        | (u64::from(elem2 & 0xF) << 56)
        | (u64::from(subop & 0xF) << 60);
    let hi = u64::from(imm) | (u64::from(flags) << 8) | (u64::from(extra & 0xF) << 16);
    Avx10SwDesc { lo, hi, dst_gpr }
}

fn is_classic_madd_or_mpsadbw(op: &SmirOp) -> bool {
    matches!(
        &op.kind,
        OpKind::VDotProduct {
            acc: VReg::Imm(0),
            mask: None,
            src_elem: VecElementType::I8,
            acc_elem: VecElementType::I16,
            src1_unsigned: true,
            saturate: true,
            zeroing: false,
            width: VecWidth::V128 | VecWidth::V256,
            ..
        } | OpKind::VDotProduct {
            acc: VReg::Imm(0),
            mask: None,
            src_elem: VecElementType::I16,
            acc_elem: VecElementType::I32,
            src1_unsigned: false,
            saturate: false,
            zeroing: false,
            width: VecWidth::V128 | VecWidth::V256,
            ..
        }
    ) || matches!(
        (&op.kind, op.x86_hint),
        (
            OpKind::VMpsadbw { .. },
            Some(X86OpHint::SseOp { .. } | X86OpHint::VexOp { .. })
        )
    )
}

impl Avx10SwDesc {
    /// Encode `op` into a compact 128-bit descriptor if it is a validated
    /// AVX-512 / AVX10 / VNNI operation eligible for software-bridge lowering.
    pub(crate) fn encode(op: &SmirOp) -> Option<Self> {
        if is_classic_madd_or_mpsadbw(op) {
            return None;
        }
        // Validate exact canonical operand shape via `Avx10Lowerer` so no
        // malformed IR can ever bypass fail-closed admission.
        if !Avx10Lowerer::new()
            .try_lower(&op.kind, &mut CodeBuffer::new())
            .is_some_and(|r| r.is_ok())
        {
            return None;
        }
        let mk_flags = |b0: bool, b1: bool, b2: bool, b3: bool, b4: bool| {
            u8::from(b0)
                | (u8::from(b1) << 1)
                | (u8::from(b2) << 2)
                | (u8::from(b3) << 3)
                | (u8::from(b4) << 4)
        };
        match &op.kind {
            OpKind::VDotProduct {
                dst,
                acc,
                src1,
                src2,
                mask,
                src_elem,
                acc_elem,
                width,
                src1_unsigned,
                saturate,
                zeroing,
            } => Some(pack_desc(
                TAG_VDOT_PRODUCT,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                enc_vec(*src2)?,
                if *acc == VReg::Imm(0) {
                    REG_NONE
                } else {
                    enc_vec(*acc)?
                },
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*src_elem),
                enc_elem(*acc_elem),
                0,
                0,
                mk_flags(*zeroing, *src1_unsigned, false, *saturate, false),
                0,
                None,
            )),
            OpKind::VDotProductExt {
                dst,
                acc,
                src1,
                src2,
                mask,
                src_elem,
                acc_elem,
                width,
                src1_signed,
                src2_signed,
                saturate,
                zeroing,
            } => Some(pack_desc(
                TAG_VDOT_PRODUCT_EXT,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                enc_vec(*src2)?,
                enc_vec(*acc)?,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*src_elem),
                enc_elem(*acc_elem),
                0,
                0,
                mk_flags(*zeroing, *src1_signed, *src2_signed, *saturate, false),
                0,
                None,
            )),
            OpKind::VMultiplyAdd52 {
                dst,
                acc,
                src1,
                src2,
                mask,
                width,
                high,
                zeroing,
            } => Some(pack_desc(
                TAG_VMUL_ADD52,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                enc_vec(*src2)?,
                enc_vec(*acc)?,
                enc_k_opt(*mask)?,
                enc_width(*width),
                0,
                0,
                0,
                0,
                mk_flags(*zeroing, false, *high, false, false),
                0,
                None,
            )),
            OpKind::VPopcnt {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => Some(pack_desc(
                TAG_VPOPCNT,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                REG_NONE,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::VConflict {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => Some(pack_desc(
                TAG_VCONFLICT,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                REG_NONE,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::VLeadingZeros {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => Some(pack_desc(
                TAG_VLEADING_ZEROS,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                REG_NONE,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::VPermute {
                dst,
                src1,
                src2,
                indices,
                elem,
                width,
                overwrite_table,
            } => Some(pack_desc(
                TAG_VPERMUTE,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                match src2 {
                    Some(r) => enc_vec(*r)?,
                    None => REG_NONE,
                },
                enc_vec(*indices)?,
                REG_NONE,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                0,
                mk_flags(false, false, *overwrite_table, false, false),
                0,
                None,
            )),
            OpKind::X86PermuteBytesWords {
                dst,
                table1,
                table2,
                indices,
                mask,
                elem,
                width,
                overwrite_table,
                zeroing,
            } => Some(pack_desc(
                TAG_X86_PERMUTE_BW,
                enc_vec(*dst)?,
                enc_vec(*table1)?,
                match table2 {
                    Some(r) => enc_vec(*r)?,
                    None => REG_NONE,
                },
                enc_vec(*indices)?,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                0,
                mk_flags(*zeroing, false, *overwrite_table, false, false),
                0,
                None,
            )),
            OpKind::VShuffleBitQM {
                dst,
                src,
                indices,
                mask,
                width,
            } => {
                let VReg::Arch(ArchReg::X86(X86Reg::K(dst_k))) = *dst else {
                    return None;
                };
                if dst_k >= 8 {
                    return None;
                }
                Some(pack_desc(
                    TAG_VSHUFFLE_BIT_QM,
                    dst_k,
                    enc_vec(*src)?,
                    enc_vec(*indices)?,
                    REG_NONE,
                    enc_k_opt(*mask)?,
                    enc_width(*width),
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    None,
                ))
            }
            OpKind::VCompress {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => Some(pack_desc(
                TAG_VCOMPRESS,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                REG_NONE,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::VExpand {
                dst,
                src,
                mask,
                elem,
                width,
                zeroing,
            } => Some(pack_desc(
                TAG_VEXPAND,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                REG_NONE,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::X86NarrowInt {
                dst,
                src,
                mask,
                src_elem,
                dst_elem,
                width,
                mode,
                zeroing,
            } => Some(pack_desc(
                TAG_X86_NARROW_INT,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                REG_NONE,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*src_elem),
                enc_elem(*dst_elem),
                enc_narrow_mode(*mode),
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::VDotProductBF16 {
                dst,
                acc,
                src1,
                src2,
                mask,
                width,
                zeroing,
            } => Some(pack_desc(
                TAG_VDOT_PRODUCT_BF16,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                enc_vec(*src2)?,
                enc_vec(*acc)?,
                enc_k_opt(*mask)?,
                enc_width(*width),
                0,
                0,
                0,
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::VCvtFP32ToBF16 {
                dst,
                src1,
                src2,
                mask,
                width,
                zeroing,
            } => Some(pack_desc(
                TAG_VCVT_FP32_TO_BF16,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                match src2 {
                    Some(r) => enc_vec(*r)?,
                    None => REG_NONE,
                },
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                0,
                0,
                0,
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::VCvtBF16ToFP32 { dst, src, width } => Some(pack_desc(
                TAG_VCVT_BF16_TO_FP32,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                REG_NONE,
                REG_NONE,
                REG_NONE,
                enc_width(*width),
                0,
                0,
                0,
                0,
                0,
                0,
                None,
            )),
            OpKind::VFP16Arith {
                dst,
                src1,
                src2,
                mask,
                op: fp16_op,
                round,
                width,
                lanes,
                zeroing,
            } => Some(pack_desc(
                TAG_VFP16_ARITH,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                enc_vec(*src2)?,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                0,
                0,
                enc_fp16_op(*fp16_op),
                *lanes,
                mk_flags(*zeroing, false, false, false, false),
                enc_round(*round),
                None,
            )),
            OpKind::X86ScalarFpToIntSat {
                dst,
                src,
                elem,
                int_width,
                signed,
                suppress_exceptions,
            } => {
                let gpr_idx = enc_gpr(*dst)?;
                Some(pack_desc(
                    TAG_X86_SCALAR_FP_TO_INT_SAT,
                    gpr_idx,
                    enc_vec(*src)?,
                    REG_NONE,
                    REG_NONE,
                    REG_NONE,
                    0,
                    enc_elem(*elem),
                    enc_op_width(*int_width)?,
                    0,
                    0,
                    mk_flags(false, *signed, false, false, *suppress_exceptions),
                    0,
                    Some(gpr_idx),
                ))
            }
            OpKind::VCvtFpToIntSat {
                dst,
                src,
                mask,
                fp_elem,
                int_elem,
                width,
                signed,
                truncate,
                round,
                zeroing,
                suppress_exceptions,
            } => Some(pack_desc(
                TAG_VCVT_FP_TO_INT_SAT,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                REG_NONE,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_sat_fp(*fp_elem),
                enc_elem(*int_elem),
                enc_round(*round),
                0,
                mk_flags(*zeroing, *signed, *truncate, false, *suppress_exceptions),
                0,
                None,
            )),
            OpKind::VMinMax {
                dst,
                src1,
                src2,
                mask,
                elem,
                width,
                imm,
                zeroing,
                scalar,
                suppress_exceptions,
            } => Some(pack_desc(
                TAG_VMINMAX,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                enc_vec(*src2)?,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                *imm,
                mk_flags(*zeroing, false, false, *scalar, *suppress_exceptions),
                0,
                None,
            )),
            OpKind::X86PackedShiftVariable {
                dst,
                src,
                count,
                mask,
                width,
                elem,
                shift,
                zeroing,
            } => Some(pack_desc(
                TAG_X86_PACKED_SHIFT_VAR,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                enc_vec(*count)?,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                enc_shift(*shift)?,
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::X86PackedRotate {
                dst,
                src,
                count,
                mask,
                amount,
                width,
                elem,
                left,
                zeroing,
            } => Some(pack_desc(
                TAG_X86_PACKED_ROTATE,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                match count {
                    Some(r) => enc_vec(*r)?,
                    None => REG_NONE,
                },
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                *amount,
                mk_flags(*zeroing, false, *left, false, false),
                0,
                None,
            )),
            OpKind::X86TernaryLogic {
                dst,
                src1,
                src2,
                src3,
                mask,
                imm,
                width,
                elem,
                zeroing,
            } => Some(pack_desc(
                TAG_X86_TERNARY_LOGIC,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                enc_vec(*src2)?,
                enc_vec(*src3)?,
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                *imm,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::X86PackedFunnelShift {
                dst,
                src,
                fill,
                count,
                mask,
                amount,
                width,
                elem,
                left,
                zeroing,
            } => Some(pack_desc(
                TAG_X86_PACKED_FUNNEL_SHIFT,
                enc_vec(*dst)?,
                enc_vec(*src)?,
                enc_vec(*fill)?,
                match count {
                    Some(r) => enc_vec(*r)?,
                    None => REG_NONE,
                },
                enc_k_opt(*mask)?,
                enc_width(*width),
                enc_elem(*elem),
                0,
                0,
                *amount,
                mk_flags(*zeroing, false, *left, false, false),
                0,
                None,
            )),
            OpKind::X86MultiShiftQB {
                dst,
                control,
                source,
                mask,
                width,
                zeroing,
            } => Some(pack_desc(
                TAG_X86_MULTISHIFT_QB,
                enc_vec(*dst)?,
                enc_vec(*control)?,
                enc_vec(*source)?,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                0,
                0,
                0,
                0,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            OpKind::VMpsadbw {
                dst,
                src1,
                src2,
                mask,
                width,
                imm,
                zeroing,
            } => Some(pack_desc(
                TAG_VMPSADBW,
                enc_vec(*dst)?,
                enc_vec(*src1)?,
                enc_vec(*src2)?,
                REG_NONE,
                enc_k_opt(*mask)?,
                enc_width(*width),
                0,
                0,
                0,
                *imm,
                mk_flags(*zeroing, false, false, false, false),
                0,
                None,
            )),
            _ => None,
        }
    }

    pub(super) fn decode(lo: u64, hi: u64) -> Option<OpKind> {
        let tag = (lo & 0xFF) as u8;
        let dst = ((lo >> 8) & 0xFF) as u8;
        let src1 = ((lo >> 16) & 0xFF) as u8;
        let src2 = ((lo >> 24) & 0xFF) as u8;
        let src3 = ((lo >> 32) & 0xFF) as u8;
        let mask = ((lo >> 40) & 0xFF) as u8;
        let width = ((lo >> 48) & 0xF) as u8;
        let elem1 = ((lo >> 52) & 0xF) as u8;
        let elem2 = ((lo >> 56) & 0xF) as u8;
        let subop = ((lo >> 60) & 0xF) as u8;
        let imm = (hi & 0xFF) as u8;
        let flags = ((hi >> 8) & 0xFF) as u8;
        let extra = ((hi >> 16) & 0xF) as u8;

        let b0 = (flags & 1) != 0;
        let b1 = (flags & 2) != 0;
        let b2 = (flags & 4) != 0;
        let b3 = (flags & 8) != 0;
        let b4 = (flags & 16) != 0;

        let opt_vec = |r: u8| -> Option<Option<VReg>> {
            if r == REG_NONE {
                Some(None)
            } else {
                dec_vec(r).map(Some)
            }
        };

        Some(match tag {
            TAG_VDOT_PRODUCT => OpKind::VDotProduct {
                dst: dec_vec(dst)?,
                acc: if src3 == REG_NONE {
                    VReg::Imm(0)
                } else {
                    dec_vec(src3)?
                },
                src1: dec_vec(src1)?,
                src2: dec_vec(src2)?,
                mask: dec_k_opt(mask)?,
                src_elem: dec_elem(elem1)?,
                acc_elem: dec_elem(elem2)?,
                width: dec_width(width)?,
                src1_unsigned: b1,
                saturate: b3,
                zeroing: b0,
            },
            TAG_VDOT_PRODUCT_EXT => OpKind::VDotProductExt {
                dst: dec_vec(dst)?,
                acc: dec_vec(src3)?,
                src1: dec_vec(src1)?,
                src2: dec_vec(src2)?,
                mask: dec_k_opt(mask)?,
                src_elem: dec_elem(elem1)?,
                acc_elem: dec_elem(elem2)?,
                width: dec_width(width)?,
                src1_signed: b1,
                src2_signed: b2,
                saturate: b3,
                zeroing: b0,
            },
            TAG_VMUL_ADD52 => OpKind::VMultiplyAdd52 {
                dst: dec_vec(dst)?,
                acc: dec_vec(src3)?,
                src1: dec_vec(src1)?,
                src2: dec_vec(src2)?,
                mask: dec_k_opt(mask)?,
                width: dec_width(width)?,
                high: b2,
                zeroing: b0,
            },
            TAG_VPOPCNT => OpKind::VPopcnt {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                mask: dec_k_opt(mask)?,
                elem: dec_elem(elem1)?,
                width: dec_width(width)?,
                zeroing: b0,
            },
            TAG_VCONFLICT => OpKind::VConflict {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                mask: dec_k_opt(mask)?,
                elem: dec_elem(elem1)?,
                width: dec_width(width)?,
                zeroing: b0,
            },
            TAG_VLEADING_ZEROS => OpKind::VLeadingZeros {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                mask: dec_k_opt(mask)?,
                elem: dec_elem(elem1)?,
                width: dec_width(width)?,
                zeroing: b0,
            },
            TAG_VPERMUTE => OpKind::VPermute {
                dst: dec_vec(dst)?,
                src1: dec_vec(src1)?,
                src2: opt_vec(src2)?,
                indices: dec_vec(src3)?,
                elem: dec_elem(elem1)?,
                width: dec_width(width)?,
                overwrite_table: b2,
            },
            TAG_X86_PERMUTE_BW => OpKind::X86PermuteBytesWords {
                dst: dec_vec(dst)?,
                table1: dec_vec(src1)?,
                table2: opt_vec(src2)?,
                indices: dec_vec(src3)?,
                mask: dec_k_opt(mask)?,
                elem: dec_elem(elem1)?,
                width: dec_width(width)?,
                overwrite_table: b2,
                zeroing: b0,
            },
            TAG_VSHUFFLE_BIT_QM => {
                if dst >= 8 {
                    return None;
                }
                OpKind::VShuffleBitQM {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::K(dst))),
                    src: dec_vec(src1)?,
                    indices: dec_vec(src2)?,
                    mask: dec_k_opt(mask)?,
                    width: dec_width(width)?,
                }
            }
            TAG_VCOMPRESS => OpKind::VCompress {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                mask: dec_k_opt(mask)?,
                elem: dec_elem(elem1)?,
                width: dec_width(width)?,
                zeroing: b0,
            },
            TAG_VEXPAND => OpKind::VExpand {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                mask: dec_k_opt(mask)?,
                elem: dec_elem(elem1)?,
                width: dec_width(width)?,
                zeroing: b0,
            },
            TAG_X86_NARROW_INT => OpKind::X86NarrowInt {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                mask: dec_k_opt(mask)?,
                src_elem: dec_elem(elem1)?,
                dst_elem: dec_elem(elem2)?,
                width: dec_width(width)?,
                mode: dec_narrow_mode(subop)?,
                zeroing: b0,
            },
            TAG_VDOT_PRODUCT_BF16 => OpKind::VDotProductBF16 {
                dst: dec_vec(dst)?,
                acc: dec_vec(src3)?,
                src1: dec_vec(src1)?,
                src2: dec_vec(src2)?,
                mask: dec_k_opt(mask)?,
                width: dec_width(width)?,
                zeroing: b0,
            },
            TAG_VCVT_FP32_TO_BF16 => OpKind::VCvtFP32ToBF16 {
                dst: dec_vec(dst)?,
                src1: dec_vec(src1)?,
                src2: opt_vec(src2)?,
                mask: dec_k_opt(mask)?,
                width: dec_width(width)?,
                zeroing: b0,
            },
            TAG_VCVT_BF16_TO_FP32 => OpKind::VCvtBF16ToFP32 {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                width: dec_width(width)?,
            },
            TAG_VFP16_ARITH => OpKind::VFP16Arith {
                dst: dec_vec(dst)?,
                src1: dec_vec(src1)?,
                src2: dec_vec(src2)?,
                mask: dec_k_opt(mask)?,
                op: dec_fp16_op(subop)?,
                round: dec_round(extra)?,
                width: dec_width(width)?,
                lanes: imm,
                zeroing: b0,
            },
            TAG_X86_SCALAR_FP_TO_INT_SAT => OpKind::X86ScalarFpToIntSat {
                dst: dec_gpr(dst)?,
                src: dec_vec(src1)?,
                elem: dec_elem(elem1)?,
                int_width: dec_op_width(elem2)?,
                signed: b1,
                suppress_exceptions: b4,
            },
            TAG_VCVT_FP_TO_INT_SAT => OpKind::VCvtFpToIntSat {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                mask: dec_k_opt(mask)?,
                fp_elem: dec_sat_fp(elem1)?,
                int_elem: dec_elem(elem2)?,
                width: dec_width(width)?,
                signed: b1,
                truncate: b2,
                round: dec_round(subop)?,
                zeroing: b0,
                suppress_exceptions: b4,
            },
            TAG_VMINMAX => OpKind::VMinMax {
                dst: dec_vec(dst)?,
                src1: dec_vec(src1)?,
                src2: dec_vec(src2)?,
                mask: dec_k_opt(mask)?,
                elem: dec_elem(elem1)?,
                width: dec_width(width)?,
                imm,
                zeroing: b0,
                scalar: b3,
                suppress_exceptions: b4,
            },
            TAG_X86_PACKED_SHIFT_VAR => OpKind::X86PackedShiftVariable {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                count: dec_vec(src2)?,
                mask: dec_k_opt(mask)?,
                width: dec_width(width)?,
                elem: dec_elem(elem1)?,
                shift: dec_shift(subop)?,
                zeroing: b0,
            },
            TAG_X86_PACKED_ROTATE => OpKind::X86PackedRotate {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                count: opt_vec(src2)?,
                mask: dec_k_opt(mask)?,
                amount: imm,
                width: dec_width(width)?,
                elem: dec_elem(elem1)?,
                left: b2,
                zeroing: b0,
            },
            TAG_X86_TERNARY_LOGIC => OpKind::X86TernaryLogic {
                dst: dec_vec(dst)?,
                src1: dec_vec(src1)?,
                src2: dec_vec(src2)?,
                src3: dec_vec(src3)?,
                mask: dec_k_opt(mask)?,
                imm,
                width: dec_width(width)?,
                elem: dec_elem(elem1)?,
                zeroing: b0,
            },
            TAG_X86_PACKED_FUNNEL_SHIFT => OpKind::X86PackedFunnelShift {
                dst: dec_vec(dst)?,
                src: dec_vec(src1)?,
                fill: dec_vec(src2)?,
                count: opt_vec(src3)?,
                mask: dec_k_opt(mask)?,
                amount: imm,
                width: dec_width(width)?,
                elem: dec_elem(elem1)?,
                left: b2,
                zeroing: b0,
            },
            TAG_X86_MULTISHIFT_QB => OpKind::X86MultiShiftQB {
                dst: dec_vec(dst)?,
                control: dec_vec(src1)?,
                source: dec_vec(src2)?,
                mask: dec_k_opt(mask)?,
                width: dec_width(width)?,
                zeroing: b0,
            },
            TAG_VMPSADBW => OpKind::VMpsadbw {
                dst: dec_vec(dst)?,
                src1: dec_vec(src1)?,
                src2: dec_vec(src2)?,
                mask: dec_k_opt(mask)?,
                width: dec_width(width)?,
                imm,
                zeroing: b0,
            },
            _ => return None,
        })
    }
}
