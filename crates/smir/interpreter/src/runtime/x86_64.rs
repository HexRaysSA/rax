//! Standalone runtime helper callbacks for `Aarch64X86_64Lowerer`.
//!
//! All floating-point operations evaluate through the interpreter's pure-integer
//! AArch64 FP kernels (`SmirInterpreter::arm_eval_*`), so guest `FPCR`/`FPSR`
//! rounding, flushing, default-NaN, and NaN propagation are exact without ever
//! mutating host MXCSR.

use crate::interpret::{ArmFpOperation, SmirInterpreter, aarch64_fp_control, arm_fp_rounding};
use rax_smir::abi::aarch64::x86_64::{
    A64FpOpCode, A64SimdOpCode, decode_fp_precision, decode_int_width_bits, decode_round_mode,
    decode_shift_op, decode_vec_cmp, decode_vec_permute, decode_vec_reduce, decode_vec_unary,
    decode_vlane_op, unpack_arm_long, unpack_arm_narrow, unpack_arm_saturating, unpack_fp_desc,
    unpack_simd_meta,
};
use rax_smir::abi::aarch64::{A64SimdOpArgs, Aarch64GuestRegs};
use rax_smir::ir::ops::{
    ARM_FPSR_QC, ArmSimdLongKind, ArmSimdNarrowKind, ArmSimdNarrowMode, ArmSimdPart,
    ArmSimdSaturatingForm, ArmSimdSaturatingKind,
};
use rax_smir::ir::types::{
    FpPrecision, FpRoundMode, ShiftOp, VecCmpCond, VecElementType, VecPermuteKind, VecReduceOp,
    VecUnaryOp,
};

// ============================================================================
// Scalar FP helper
// ============================================================================

/// Exact AArch64 scalar FP helper called from x86-64 lowered blocks via
/// `Aarch64GuestRegs::fp_op_fn`.
///
/// Reads `state.fpcr`, updates `state.fpsr` (and `state.nzcv` for `FCmp`), and
/// returns the raw IEEE-754 / integer bits (zero-extended to `u64`).
///
/// # Safety
/// `state` must point to a valid, exclusively borrowed [`Aarch64GuestRegs`] for
/// the duration of the synchronous native call.
pub unsafe extern "C" fn aarch64_x86_fp_helper(
    state: *mut Aarch64GuestRegs,
    desc: u64,
    a: u64,
    b: u64,
    c: u64,
) -> u64 {
    let Some(st) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let Some((op, prec_tag, prec2_or_width, round_tag, flag)) = unpack_fp_desc(desc) else {
        return 0;
    };
    let control = aarch64_fp_control(st.fpcr as u32);

    let (result, status): (u64, u32) = match op {
        A64FpOpCode::FAdd
        | A64FpOpCode::FSub
        | A64FpOpCode::FMul
        | A64FpOpCode::FDiv
        | A64FpOpCode::FSqrt => {
            let Some(prec) = decode_fp_precision(prec_tag) else {
                return 0;
            };
            let arm_op = match op {
                A64FpOpCode::FAdd => ArmFpOperation::Add,
                A64FpOpCode::FSub => ArmFpOperation::Subtract,
                A64FpOpCode::FMul => ArmFpOperation::Multiply,
                A64FpOpCode::FDiv => ArmFpOperation::Divide,
                A64FpOpCode::FSqrt => ArmFpOperation::SquareRoot,
                _ => return 0,
            };
            match prec {
                FpPrecision::F16 => {
                    let (bits, st_bits) = SmirInterpreter::arm_eval_half_arithmetic(
                        arm_op, a as u16, b as u16, control,
                    );
                    (u64::from(bits), st_bits)
                }
                FpPrecision::F32 => {
                    let (bits, st_bits) = SmirInterpreter::arm_eval_arithmetic(
                        arm_op,
                        a & 0xffff_ffff,
                        b & 0xffff_ffff,
                        false,
                        control,
                    );
                    (bits & 0xffff_ffff, st_bits)
                }
                FpPrecision::F64 => {
                    SmirInterpreter::arm_eval_arithmetic(arm_op, a, b, true, control)
                }
                FpPrecision::F80 => return 0,
            }
        }
        A64FpOpCode::FFma => {
            let Some(prec) = decode_fp_precision(prec_tag) else {
                return 0;
            };
            // SMIR FFma computes src1 * src2 + src3; arm_eval_fused takes
            // (accumulator = src3, first = src1, second = src2).
            match prec {
                FpPrecision::F16 => {
                    let (bits, st_bits) =
                        SmirInterpreter::arm_eval_half_fused(c as u16, a as u16, b as u16, control);
                    (u64::from(bits), st_bits)
                }
                FpPrecision::F32 => {
                    let (bits, st_bits) = SmirInterpreter::arm_eval_fused(
                        c & 0xffff_ffff,
                        a & 0xffff_ffff,
                        b & 0xffff_ffff,
                        false,
                        control,
                    );
                    (bits & 0xffff_ffff, st_bits)
                }
                FpPrecision::F64 => SmirInterpreter::arm_eval_fused(c, a, b, true, control),
                FpPrecision::F80 => return 0,
            }
        }
        A64FpOpCode::FAbs => {
            let Some(prec) = decode_fp_precision(prec_tag) else {
                return 0;
            };
            let bits = match prec {
                FpPrecision::F16 => a & 0x7fff,
                FpPrecision::F32 => a & 0x7fff_ffff,
                FpPrecision::F64 => a & 0x7fff_ffff_ffff_ffff,
                FpPrecision::F80 => return 0,
            };
            (bits, 0)
        }
        A64FpOpCode::FNeg => {
            let Some(prec) = decode_fp_precision(prec_tag) else {
                return 0;
            };
            let bits = match prec {
                FpPrecision::F16 => (a ^ 0x8000) & 0xffff,
                FpPrecision::F32 => (a ^ 0x8000_0000) & 0xffff_ffff,
                FpPrecision::F64 => a ^ 0x8000_0000_0000_0000,
                FpPrecision::F80 => return 0,
            };
            (bits, 0)
        }
        A64FpOpCode::FMin | A64FpOpCode::FMax => {
            let Some(prec) = decode_fp_precision(prec_tag) else {
                return 0;
            };
            let maximum = op == A64FpOpCode::FMax;
            match prec {
                FpPrecision::F16 => {
                    let (bits, st_bits) = SmirInterpreter::arm_eval_half_minmax(
                        a as u16, b as u16, maximum, true, control,
                    );
                    (u64::from(bits), st_bits)
                }
                FpPrecision::F32 => {
                    let (bits, st_bits) = SmirInterpreter::arm_eval_minmax(
                        a & 0xffff_ffff,
                        b & 0xffff_ffff,
                        false,
                        maximum,
                        true,
                        control,
                    );
                    (bits & 0xffff_ffff, st_bits)
                }
                FpPrecision::F64 => {
                    SmirInterpreter::arm_eval_minmax(a, b, true, maximum, true, control)
                }
                FpPrecision::F80 => return 0,
            }
        }
        A64FpOpCode::FCmp => {
            let Some(prec) = decode_fp_precision(prec_tag) else {
                return 0;
            };
            let (flags, st_bits) = match prec {
                FpPrecision::F16 => {
                    SmirInterpreter::arm_eval_half_compare(a as u16, b as u16, flag, control)
                }
                FpPrecision::F32 => SmirInterpreter::arm_eval_compare(
                    a & 0xffff_ffff,
                    b & 0xffff_ffff,
                    false,
                    flag,
                    control,
                ),
                FpPrecision::F64 => SmirInterpreter::arm_eval_compare(a, b, true, flag, control),
                FpPrecision::F80 => return 0,
            };
            st.nzcv = u64::from(flags);
            (0, st_bits)
        }
        A64FpOpCode::FConvert => {
            let (Some(from), Some(to)) = (
                decode_fp_precision(prec_tag),
                decode_fp_precision(prec2_or_width),
            ) else {
                return 0;
            };
            match (from, to) {
                (FpPrecision::F16, FpPrecision::F16) => (a & 0xffff, 0),
                (FpPrecision::F32, FpPrecision::F32) => (a & 0xffff_ffff, 0),
                (FpPrecision::F64, FpPrecision::F64) => (a, 0),
                (FpPrecision::F32, FpPrecision::F64) => {
                    SmirInterpreter::arm_eval_precision_conversion(a & 0xffff_ffff, true, control)
                }
                (FpPrecision::F64, FpPrecision::F32) => {
                    let (bits, st_bits) =
                        SmirInterpreter::arm_eval_precision_conversion(a, false, control);
                    (bits & 0xffff_ffff, st_bits)
                }
                (FpPrecision::F16, FpPrecision::F32) => {
                    let (bits, st_bits) = SmirInterpreter::arm_eval_half_precision_conversion(
                        (a & 0xffff) as u32,
                        true,
                        control,
                    );
                    (u64::from(bits), st_bits)
                }
                (FpPrecision::F32, FpPrecision::F16) => {
                    let (bits, st_bits) = SmirInterpreter::arm_eval_half_precision_conversion(
                        (a & 0xffff_ffff) as u32,
                        false,
                        control,
                    );
                    (u64::from(bits & 0xffff), st_bits)
                }
                (FpPrecision::F16, FpPrecision::F64) => {
                    SmirInterpreter::arm_eval_half_double_precision_conversion(
                        a & 0xffff,
                        true,
                        control,
                    )
                }
                (FpPrecision::F64, FpPrecision::F16) => {
                    let (bits, st_bits) =
                        SmirInterpreter::arm_eval_half_double_precision_conversion(
                            a, false, control,
                        );
                    (bits & 0xffff, st_bits)
                }
                _ => return 0,
            }
        }
        A64FpOpCode::IntToFp => {
            let (Some(prec), Some(int_bits)) = (
                decode_fp_precision(prec_tag),
                decode_int_width_bits(prec2_or_width),
            ) else {
                return 0;
            };
            let (bits, st_bits) =
                SmirInterpreter::arm_eval_scalar_int_to_fp(a, int_bits, flag, prec, control);
            let mask = match prec {
                FpPrecision::F16 => 0xffff,
                FpPrecision::F32 => 0xffff_ffff,
                _ => u64::MAX,
            };
            (bits & mask, st_bits)
        }
        A64FpOpCode::FpToInt => {
            let (Some(prec), Some(int_bits), Some(mode)) = (
                decode_fp_precision(prec_tag),
                decode_int_width_bits(prec2_or_width),
                decode_round_mode(round_tag),
            ) else {
                return 0;
            };
            let eff_bits = if int_bits < 16 { 32 } else { int_bits };
            let (bits, st_bits) =
                SmirInterpreter::arm_eval_scalar_fp_to_int(a, prec, eff_bits, flag, mode, control);
            let mask = if int_bits >= 64 {
                u64::MAX
            } else {
                (1u64 << int_bits) - 1
            };
            (bits & mask, st_bits)
        }
        A64FpOpCode::FRound => {
            let (Some(prec), Some(mode)) =
                (decode_fp_precision(prec_tag), decode_round_mode(round_tag))
            else {
                return 0;
            };
            let eff_mode = match mode {
                FpRoundMode::Dynamic => arm_fp_rounding(control),
                other => other,
            };
            match prec {
                FpPrecision::F16 => {
                    let (bits, st_bits) = SmirInterpreter::arm_eval_half_round_integral(
                        a as u16, eff_mode, flag, control,
                    );
                    (u64::from(bits), st_bits)
                }
                FpPrecision::F32 => {
                    let (bits, st_bits) = SmirInterpreter::arm_eval_round_integral(
                        a & 0xffff_ffff,
                        false,
                        eff_mode,
                        flag,
                        control,
                    );
                    (bits & 0xffff_ffff, st_bits)
                }
                FpPrecision::F64 => {
                    SmirInterpreter::arm_eval_round_integral(a, true, eff_mode, flag, control)
                }
                FpPrecision::F80 => return 0,
            }
        }
    };

    st.fpsr |= u64::from(status);
    result
}

// ============================================================================
// Lane helpers for 128-bit vectors
// ============================================================================

#[inline]
fn get_lane_128(v: &[u64; 2], lane: u8, bits: u32) -> u64 {
    let bit_off = u32::from(lane) * bits;
    if bit_off >= 128 {
        return 0;
    }
    let word = (bit_off / 64) as usize;
    let shift = bit_off % 64;
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    (v[word] >> shift) & mask
}

#[inline]
fn set_lane_128(v: &mut [u64; 2], lane: u8, bits: u32, val: u64) {
    let bit_off = u32::from(lane) * bits;
    if bit_off >= 128 {
        return;
    }
    let word = (bit_off / 64) as usize;
    let shift = bit_off % 64;
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    v[word] = (v[word] & !(mask << shift)) | ((val & mask) << shift);
}

#[inline]
fn sext_lane(val: u64, bits: u32) -> i64 {
    if bits >= 64 {
        val as i64
    } else {
        let shift = 64 - bits;
        ((val << shift) as i64) >> shift
    }
}

#[inline]
fn integer_lane_i128(value: u64, bits: u32, signed: bool) -> i128 {
    if signed {
        i128::from(sext_lane(value, bits))
    } else {
        i128::from(value)
    }
}

#[inline]
fn bounds_i128(bits: u32, signed: bool) -> (i128, i128) {
    if signed {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    } else {
        (0, (1i128 << bits) - 1)
    }
}

fn saturating_shift(value: i128, amount: i32, bits: u32, signed: bool, rounding: bool) -> i128 {
    if amount >= 0 {
        if amount as u32 >= bits {
            let (minimum, maximum) = bounds_i128(bits, signed);
            return match value.cmp(&0) {
                std::cmp::Ordering::Less => minimum - 1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => maximum + 1,
            };
        }
        return value << amount;
    }
    let right = (-amount) as u32;
    if right > bits {
        return match (rounding, value < 0) {
            (false, true) => -1,
            _ => 0,
        };
    }
    let bias = if rounding { 1i128 << (right - 1) } else { 0 };
    (value + bias) >> right
}

fn eval_fp_lane_binop(
    op: ArmFpOperation,
    a: u64,
    b: u64,
    elem: VecElementType,
    control: u32,
) -> Option<(u64, u32)> {
    Some(match elem {
        VecElementType::F16 => {
            let (r, s) = SmirInterpreter::arm_eval_half_arithmetic(op, a as u16, b as u16, control);
            (u64::from(r), s)
        }
        VecElementType::F32 => SmirInterpreter::arm_eval_arithmetic(op, a, b, false, control),
        VecElementType::F64 => SmirInterpreter::arm_eval_arithmetic(op, a, b, true, control),
        _ => return None,
    })
}

fn eval_fp_lane_minmax(
    a: u64,
    b: u64,
    elem: VecElementType,
    maximum: bool,
    number: bool,
    control: u32,
) -> Option<(u64, u32)> {
    Some(match elem {
        VecElementType::F16 => {
            let (r, s) =
                SmirInterpreter::arm_eval_half_minmax(a as u16, b as u16, maximum, number, control);
            (u64::from(r), s)
        }
        VecElementType::F32 => {
            SmirInterpreter::arm_eval_minmax(a, b, false, maximum, number, control)
        }
        VecElementType::F64 => {
            SmirInterpreter::arm_eval_minmax(a, b, true, maximum, number, control)
        }
        _ => return None,
    })
}

// ============================================================================
// Vector / NEON SIMD helper
// ============================================================================

/// Exact AArch64 NEON / AdvSIMD helper called from x86-64 lowered blocks via
/// `Aarch64GuestRegs::simd_op_fn`. Returns `1` on success and `0` on an invalid
/// or unsupported descriptor (causing a clean native exit).
///
/// # Safety
/// `state` and `args` must point to valid, exclusively borrowed structs for the
/// duration of the synchronous native call.
pub unsafe extern "C" fn aarch64_x86_simd_helper(
    state: *mut Aarch64GuestRegs,
    args: *mut A64SimdOpArgs,
    op_code: u64,
    arg0: u64,
    arg1: u64,
) -> u64 {
    let (Some(st), Some(io)) = (unsafe { state.as_mut() }, unsafe { args.as_mut() }) else {
        return 0;
    };
    let Some(op) = A64SimdOpCode::from_u64(op_code) else {
        return 0;
    };
    let control = aarch64_fp_control(st.fpcr as u32);
    let src1 = io.src1;
    let src2 = io.src2;
    let src3 = io.src3;
    let old_dst = io.dst;
    let mut dst = [0u64; 2];
    let mut status = 0u32;

    match op {
        A64SimdOpCode::VAdd | A64SimdOpCode::VSub | A64SimdOpCode::VMul | A64SimdOpCode::VDiv => {
            let Some((elem, lanes, _, _, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let bits = elem.bytes() * 8;
            if usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            for lane in 0..lanes {
                let a = get_lane_128(&src1, lane, bits);
                let b = get_lane_128(&src2, lane, bits);
                let r = if elem.is_float() {
                    let fop = match op {
                        A64SimdOpCode::VAdd => ArmFpOperation::Add,
                        A64SimdOpCode::VSub => ArmFpOperation::Subtract,
                        A64SimdOpCode::VMul => ArmFpOperation::Multiply,
                        A64SimdOpCode::VDiv => ArmFpOperation::Divide,
                        _ => return 0,
                    };
                    let Some((res, s)) = eval_fp_lane_binop(fop, a, b, elem, control) else {
                        return 0;
                    };
                    status |= s;
                    res
                } else {
                    match op {
                        A64SimdOpCode::VAdd => a.wrapping_add(b),
                        A64SimdOpCode::VSub => a.wrapping_sub(b),
                        A64SimdOpCode::VMul => a.wrapping_mul(b),
                        A64SimdOpCode::VDiv => {
                            if b == 0 {
                                0
                            } else {
                                a.wrapping_div(b)
                            }
                        }
                        _ => return 0,
                    }
                };
                set_lane_128(&mut dst, lane, bits, r);
            }
        }

        A64SimdOpCode::VMax | A64SimdOpCode::VMin | A64SimdOpCode::VFMinMaxNm => {
            let Some((elem, lanes, _, flags, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let signed = (flags & 1) != 0;
            let is_min = match op {
                A64SimdOpCode::VMin => true,
                A64SimdOpCode::VMax => false,
                A64SimdOpCode::VFMinMaxNm => (flags & 2) != 0,
                _ => return 0,
            };
            let number = op == A64SimdOpCode::VFMinMaxNm;
            let bits = elem.bytes() * 8;
            if usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            for lane in 0..lanes {
                let a = get_lane_128(&src1, lane, bits);
                let b = get_lane_128(&src2, lane, bits);
                let r = if elem.is_float() {
                    let Some((res, s)) = eval_fp_lane_minmax(a, b, elem, !is_min, number, control)
                    else {
                        return 0;
                    };
                    status |= s;
                    res
                } else if is_min {
                    if signed {
                        sext_lane(a, bits).min(sext_lane(b, bits)) as u64
                    } else {
                        a.min(b)
                    }
                } else if signed {
                    sext_lane(a, bits).max(sext_lane(b, bits)) as u64
                } else {
                    a.max(b)
                };
                set_lane_128(&mut dst, lane, bits, r);
            }
        }

        A64SimdOpCode::VFma => {
            let Some((elem, lanes, _, flags, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            if !elem.is_float() {
                return 0;
            }
            let neg_prod = (flags & 1) != 0;
            let neg_acc = (flags & 2) != 0;
            let bits = elem.bytes() * 8;
            if usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            let sign_bit = 1u64 << (bits - 1);
            for lane in 0..lanes {
                let mut a = get_lane_128(&src1, lane, bits);
                let b = get_lane_128(&src2, lane, bits);
                let mut acc = get_lane_128(&src3, lane, bits);
                if neg_prod {
                    a ^= sign_bit;
                }
                if neg_acc {
                    acc ^= sign_bit;
                }
                let (r, s) = match elem {
                    VecElementType::F16 => {
                        let (r16, s) = SmirInterpreter::arm_eval_half_fused(
                            acc as u16, a as u16, b as u16, control,
                        );
                        (u64::from(r16), s)
                    }
                    VecElementType::F32 => {
                        SmirInterpreter::arm_eval_fused(acc, a, b, false, control)
                    }
                    VecElementType::F64 => {
                        SmirInterpreter::arm_eval_fused(acc, a, b, true, control)
                    }
                    _ => return 0,
                };
                status |= s;
                set_lane_128(&mut dst, lane, bits, r);
            }
        }

        A64SimdOpCode::VUnary => {
            let Some((elem, lanes, subop, _, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let Some(uop) = decode_vec_unary(subop) else {
                return 0;
            };
            let bits = elem.bytes() * 8;
            if usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            match uop {
                VecUnaryOp::Rev16 | VecUnaryOp::Rev32 | VecUnaryOp::Rev64 => {
                    let container_bits = match uop {
                        VecUnaryOp::Rev16 => 16u32,
                        VecUnaryOp::Rev32 => 32,
                        VecUnaryOp::Rev64 => 64,
                        _ => return 0,
                    };
                    if bits >= container_bits {
                        return 0;
                    }
                    let group = (container_bits / bits) as u8;
                    let mut base = 0u8;
                    while base < lanes {
                        for k in 0..group {
                            let v = get_lane_128(&src1, base + (group - 1 - k), bits);
                            set_lane_128(&mut dst, base + k, bits, v);
                        }
                        base = base.saturating_add(group);
                    }
                }
                _ => {
                    let mask = if bits >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << bits) - 1
                    };
                    let sign_bit = 1u64 << (bits - 1);
                    for lane in 0..lanes {
                        let a = get_lane_128(&src1, lane, bits);
                        let r = match uop {
                            VecUnaryOp::FAbs => a & !sign_bit,
                            VecUnaryOp::FNeg => a ^ sign_bit,
                            VecUnaryOp::FSqrt => {
                                let Some((res, s)) = eval_fp_lane_binop(
                                    ArmFpOperation::SquareRoot,
                                    a,
                                    0,
                                    elem,
                                    control,
                                ) else {
                                    return 0;
                                };
                                status |= s;
                                res
                            }
                            VecUnaryOp::Neg => 0u64.wrapping_sub(a) & mask,
                            VecUnaryOp::Abs => {
                                let s = sext_lane(a, bits);
                                s.wrapping_abs() as u64 & mask
                            }
                            VecUnaryOp::Clz => {
                                let shifted = a << (64 - bits);
                                u64::from(shifted.leading_zeros().min(bits))
                            }
                            VecUnaryOp::Cls => {
                                let s = sext_lane(a, bits);
                                let x = if s < 0 { !a } else { a } & mask;
                                let lz = (x << (64 - bits)).leading_zeros().min(bits);
                                u64::from(lz.saturating_sub(1))
                            }
                            VecUnaryOp::Rbit => u64::from((a as u8).reverse_bits()),
                            VecUnaryOp::Cnt => u64::from((a as u8).count_ones()),
                            VecUnaryOp::Not => (!a) & mask,
                            _ => return 0,
                        };
                        set_lane_128(&mut dst, lane, bits, r);
                    }
                }
            }
        }

        A64SimdOpCode::VReduce => {
            let Some((elem, lanes, subop, _, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let Some(rop) = decode_vec_reduce(subop) else {
                return 0;
            };
            let bits = elem.bytes() * 8;
            if lanes == 0 || usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            let mask = if bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            let val = match rop {
                VecReduceOp::Add => {
                    let mut acc = 0u64;
                    for i in 0..lanes {
                        acc = acc.wrapping_add(get_lane_128(&src1, i, bits));
                    }
                    acc & mask
                }
                VecReduceOp::SMax => {
                    let mut acc = sext_lane(get_lane_128(&src1, 0, bits), bits);
                    for i in 1..lanes {
                        acc = acc.max(sext_lane(get_lane_128(&src1, i, bits), bits));
                    }
                    acc as u64 & mask
                }
                VecReduceOp::SMin => {
                    let mut acc = sext_lane(get_lane_128(&src1, 0, bits), bits);
                    for i in 1..lanes {
                        acc = acc.min(sext_lane(get_lane_128(&src1, i, bits), bits));
                    }
                    acc as u64 & mask
                }
                VecReduceOp::UMax => {
                    let mut acc = get_lane_128(&src1, 0, bits);
                    for i in 1..lanes {
                        acc = acc.max(get_lane_128(&src1, i, bits));
                    }
                    acc
                }
                VecReduceOp::UMin => {
                    let mut acc = get_lane_128(&src1, 0, bits);
                    for i in 1..lanes {
                        acc = acc.min(get_lane_128(&src1, i, bits));
                    }
                    acc
                }
                VecReduceOp::SAddLong => {
                    let mut acc = 0i128;
                    for i in 0..lanes {
                        acc += i128::from(sext_lane(get_lane_128(&src1, i, bits), bits));
                    }
                    acc as u64
                }
                VecReduceOp::UAddLong => {
                    let mut acc = 0u128;
                    for i in 0..lanes {
                        acc += u128::from(get_lane_128(&src1, i, bits));
                    }
                    acc as u64
                }
                VecReduceOp::FMax
                | VecReduceOp::FMin
                | VecReduceOp::FMaxNm
                | VecReduceOp::FMinNm => {
                    let maximum = matches!(rop, VecReduceOp::FMax | VecReduceOp::FMaxNm);
                    let number = matches!(rop, VecReduceOp::FMaxNm | VecReduceOp::FMinNm);
                    // Pairwise tree reduction matches AArch64 FMAXV/FMINV/FMAXNMV/FMINNMV.
                    let mut vals = [0u64; 8];
                    let mut count = usize::from(lanes);
                    if count > 8 {
                        return 0;
                    }
                    for (i, slot) in vals.iter_mut().enumerate().take(count) {
                        *slot = get_lane_128(&src1, i as u8, bits);
                    }
                    while count > 1 {
                        let next_count = count / 2;
                        for i in 0..next_count {
                            let Some((r, s)) = eval_fp_lane_minmax(
                                vals[2 * i],
                                vals[2 * i + 1],
                                elem,
                                maximum,
                                number,
                                control,
                            ) else {
                                return 0;
                            };
                            status |= s;
                            vals[i] = r;
                        }
                        count = next_count;
                    }
                    vals[0]
                }
            };
            let res_bits = if matches!(rop, VecReduceOp::SAddLong | VecReduceOp::UAddLong) {
                (bits * 2).min(64)
            } else {
                bits
            };
            set_lane_128(&mut dst, 0, res_bits, val);
        }

        A64SimdOpCode::VPermute2 => {
            let Some((elem, lanes, subop, _, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let Some(kind) = decode_vec_permute(subop) else {
                return 0;
            };
            let bits = elem.bytes() * 8;
            let n = usize::from(lanes);
            if n * (bits as usize) > 128 {
                return 0;
            }
            let half = n / 2;
            for d in 0..n {
                let v = match kind {
                    VecPermuteKind::Zip1 => {
                        if d % 2 == 0 {
                            get_lane_128(&src1, (d / 2) as u8, bits)
                        } else {
                            get_lane_128(&src2, (d / 2) as u8, bits)
                        }
                    }
                    VecPermuteKind::Zip2 => {
                        if d % 2 == 0 {
                            get_lane_128(&src1, (half + d / 2) as u8, bits)
                        } else {
                            get_lane_128(&src2, (half + d / 2) as u8, bits)
                        }
                    }
                    VecPermuteKind::Uzp1 => {
                        let idx = 2 * d;
                        if idx < n {
                            get_lane_128(&src1, idx as u8, bits)
                        } else {
                            get_lane_128(&src2, (idx - n) as u8, bits)
                        }
                    }
                    VecPermuteKind::Uzp2 => {
                        let idx = 2 * d + 1;
                        if idx < n {
                            get_lane_128(&src1, idx as u8, bits)
                        } else {
                            get_lane_128(&src2, (idx - n) as u8, bits)
                        }
                    }
                    VecPermuteKind::Trn1 => {
                        if d % 2 == 0 {
                            get_lane_128(&src1, d as u8, bits)
                        } else {
                            get_lane_128(&src2, (d - 1) as u8, bits)
                        }
                    }
                    VecPermuteKind::Trn2 => {
                        if d % 2 == 0 {
                            get_lane_128(&src1, (d + 1) as u8, bits)
                        } else {
                            get_lane_128(&src2, d as u8, bits)
                        }
                    }
                };
                set_lane_128(&mut dst, d as u8, bits, v);
            }
        }

        A64SimdOpCode::VTableLookup => {
            let Some((_, lanes, table_base, flags, num_tables)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let is_tbx = (flags & 1) != 0;
            let num_tables = usize::from(num_tables);
            if num_tables == 0 || num_tables > 4 || lanes > 16 {
                return 0;
            }
            let mut tbl = [0u8; 64];
            for t in 0..num_tables {
                let reg_idx = (usize::from(table_base) + t) % 32;
                let lo = st.v[reg_idx * 2].to_le_bytes();
                let hi = st.v[reg_idx * 2 + 1].to_le_bytes();
                tbl[t * 16..t * 16 + 8].copy_from_slice(&lo);
                tbl[t * 16 + 8..t * 16 + 16].copy_from_slice(&hi);
            }
            let table_size = num_tables * 16;
            let mut out = [0u8; 16];
            if is_tbx {
                out[0..8].copy_from_slice(&old_dst[0].to_le_bytes());
                out[8..16].copy_from_slice(&old_dst[1].to_le_bytes());
            }
            let n = usize::from(lanes);
            for byte in 0..n {
                let idx = get_lane_128(&src1, byte as u8, 8) as usize;
                if idx < table_size {
                    out[byte] = tbl[idx];
                } else if !is_tbx {
                    out[byte] = 0;
                }
            }
            if n == 8 {
                out[8..16].fill(0);
            }
            dst[0] = u64::from_le_bytes(out[0..8].try_into().unwrap());
            dst[1] = u64::from_le_bytes(out[8..16].try_into().unwrap());
        }

        A64SimdOpCode::VAddSubSat => {
            let Some((elem, lanes, _, flags, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let subtract = (flags & 1) != 0;
            let signed = (flags & 2) != 0;
            let bits = elem.bytes() * 8;
            if usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            let mask = if bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            let (min, max) = bounds_i128(bits, signed);
            for lane in 0..lanes {
                let a = integer_lane_i128(get_lane_128(&src1, lane, bits), bits, signed);
                let b = integer_lane_i128(get_lane_128(&src2, lane, bits), bits, signed);
                let raw = if subtract { a - b } else { a + b };
                let clamped = raw.clamp(min, max) as u64 & mask;
                set_lane_128(&mut dst, lane, bits, clamped);
            }
        }

        A64SimdOpCode::VLane => {
            let Some((elem, lanes, subop, flags, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let Some(lop) = decode_vlane_op(subop) else {
                return 0;
            };
            let signed = (flags & 1) != 0;
            let bits = elem.bytes() * 8;
            if usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            for lane in 0..lanes {
                let a = get_lane_128(&src1, lane, bits);
                let b = get_lane_128(&src2, lane, bits);
                let r = SmirInterpreter::apply_lane_op(lop, a, b, bits, signed);
                set_lane_128(&mut dst, lane, bits, r);
            }
        }

        A64SimdOpCode::VNavg => {
            let Some((elem, lanes, _, flags, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let signed = (flags & 1) != 0;
            let bits = elem.bytes() * 8;
            if usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            for lane in 0..lanes {
                let a = integer_lane_i128(get_lane_128(&src1, lane, bits), bits, signed);
                let b = integer_lane_i128(get_lane_128(&src2, lane, bits), bits, signed);
                let r = ((a - b) >> 1) as u64;
                set_lane_128(&mut dst, lane, bits, r);
            }
        }

        A64SimdOpCode::VShift | A64SimdOpCode::VShiftAcc => {
            let Some((elem, lanes, subop, _, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let Some(shift) = decode_shift_op(subop) else {
                return 0;
            };
            let bits = elem.bytes() * 8;
            if usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            let mask = if bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            let amt = (arg1 as u32) % bits;
            let acc = op == A64SimdOpCode::VShiftAcc;
            if acc {
                dst = old_dst;
            }
            for lane in 0..lanes {
                let a = get_lane_128(&src1, lane, bits);
                let shifted = match shift {
                    ShiftOp::Lsl => a.wrapping_shl(amt) & mask,
                    ShiftOp::Lsr => a.wrapping_shr(amt) & mask,
                    ShiftOp::Asr => (sext_lane(a, bits) >> amt) as u64 & mask,
                    ShiftOp::Ror | ShiftOp::Rrx => {
                        if amt == 0 {
                            a
                        } else {
                            ((a >> amt) | (a << (bits - amt))) & mask
                        }
                    }
                };
                let final_val = if acc {
                    get_lane_128(&old_dst, lane, bits).wrapping_add(shifted) & mask
                } else {
                    shifted
                };
                set_lane_128(&mut dst, lane, bits, final_val);
            }
        }

        A64SimdOpCode::VCmp => {
            let Some((elem, lanes, subop, _, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let Some(cond) = decode_vec_cmp(subop) else {
                return 0;
            };
            let bits = elem.bytes() * 8;
            if usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            let true_val = if bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            for lane in 0..lanes {
                let a = get_lane_128(&src1, lane, bits);
                let b = get_lane_128(&src2, lane, bits);
                let matched = if elem.is_float() {
                    let (flags, s) = match elem {
                        VecElementType::F16 => SmirInterpreter::arm_eval_half_compare(
                            a as u16, b as u16, false, control,
                        ),
                        VecElementType::F32 => {
                            SmirInterpreter::arm_eval_compare(a, b, false, false, control)
                        }
                        VecElementType::F64 => {
                            SmirInterpreter::arm_eval_compare(a, b, true, false, control)
                        }
                        _ => return 0,
                    };
                    status |= s;
                    let nzcv = flags >> 28;
                    let eq = nzcv == 0b0110;
                    let lt = nzcv == 0b1000;
                    let gt = nzcv == 0b0010;
                    let un = nzcv == 0b0011;
                    match cond {
                        VecCmpCond::Eq => eq,
                        VecCmpCond::Ne => !eq && !un,
                        VecCmpCond::Lt | VecCmpCond::Ltu => lt,
                        VecCmpCond::Le | VecCmpCond::Leu => lt || eq,
                        VecCmpCond::Gt | VecCmpCond::Gtu => gt,
                        VecCmpCond::Ge | VecCmpCond::Geu => gt || eq,
                        VecCmpCond::False => false,
                        VecCmpCond::True => true,
                    }
                } else {
                    match cond {
                        VecCmpCond::Eq => a == b,
                        VecCmpCond::Ne => a != b,
                        VecCmpCond::Lt => sext_lane(a, bits) < sext_lane(b, bits),
                        VecCmpCond::Le => sext_lane(a, bits) <= sext_lane(b, bits),
                        VecCmpCond::Gt => sext_lane(a, bits) > sext_lane(b, bits),
                        VecCmpCond::Ge => sext_lane(a, bits) >= sext_lane(b, bits),
                        VecCmpCond::Ltu => a < b,
                        VecCmpCond::Leu => a <= b,
                        VecCmpCond::Gtu => a > b,
                        VecCmpCond::Geu => a >= b,
                        VecCmpCond::False => false,
                        VecCmpCond::True => true,
                    }
                };
                if matched {
                    set_lane_128(&mut dst, lane, bits, true_val);
                }
            }
        }

        A64SimdOpCode::VInterleave => {
            let Some((elem, lanes, _, flags, block_lanes)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let high = (flags & 1) != 0;
            let bits = elem.bytes() * 8;
            if block_lanes == 0
                || block_lanes % 2 != 0
                || lanes % block_lanes != 0
                || usize::from(lanes) * (bits as usize) > 128
            {
                return 0;
            }
            let half = block_lanes / 2;
            let src_start = if high { half } else { 0 };
            let mut block_base = 0u8;
            while block_base < lanes {
                for i in 0..half {
                    let s = block_base + src_start + i;
                    set_lane_128(
                        &mut dst,
                        block_base + 2 * i,
                        bits,
                        get_lane_128(&src1, s, bits),
                    );
                    set_lane_128(
                        &mut dst,
                        block_base + 2 * i + 1,
                        bits,
                        get_lane_128(&src2, s, bits),
                    );
                }
                block_base += block_lanes;
            }
        }

        A64SimdOpCode::VShuffle => {
            let Some((elem, lanes, _, flags, _)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let has_src2 = (flags & 1) != 0;
            let bits = elem.bytes() * 8;
            if lanes == 0 || usize::from(lanes) * (bits as usize) > 128 {
                return 0;
            }
            for lane in 0..lanes {
                let raw_idx = get_lane_128(&src3, lane, bits) as usize;
                let total = if has_src2 {
                    usize::from(lanes) * 2
                } else {
                    usize::from(lanes)
                };
                let idx = raw_idx % total;
                let v = if idx < usize::from(lanes) {
                    get_lane_128(&src1, idx as u8, bits)
                } else {
                    get_lane_128(&src2, (idx - usize::from(lanes)) as u8, bits)
                };
                set_lane_128(&mut dst, lane, bits, v);
            }
        }

        A64SimdOpCode::VByteShuffle => {
            let Some((_, lanes, _, _, block_lanes)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            if block_lanes == 0
                || !block_lanes.is_power_of_two()
                || lanes % block_lanes != 0
                || lanes > 16
            {
                return 0;
            }
            let mask = block_lanes - 1;
            let mut block_base = 0u8;
            while block_base < lanes {
                for i in 0..block_lanes {
                    let ctl = get_lane_128(&src2, block_base + i, 8) as u8;
                    let v = if ctl & 0x80 != 0 {
                        0
                    } else {
                        get_lane_128(&src1, block_base + (ctl & mask), 8)
                    };
                    set_lane_128(&mut dst, block_base + i, 8, v);
                }
                block_base += block_lanes;
            }
        }

        A64SimdOpCode::VHorizontalBin => {
            let Some((elem, lanes, _, flags, block_lanes)) = unpack_simd_meta(arg0) else {
                return 0;
            };
            let subtract = (flags & 1) != 0;
            let saturate = (flags & 2) != 0;
            let bits = elem.bytes() * 8;
            if block_lanes == 0
                || block_lanes % 2 != 0
                || lanes % block_lanes != 0
                || usize::from(lanes) * (bits as usize) > 128
            {
                return 0;
            }
            let half = block_lanes / 2;
            let (min, max) = bounds_i128(bits, true);
            let mut block_base = 0u8;
            while block_base < lanes {
                for i in 0..half {
                    let a1 = get_lane_128(&src1, block_base + 2 * i, bits);
                    let b1 = get_lane_128(&src1, block_base + 2 * i + 1, bits);
                    let a2 = get_lane_128(&src2, block_base + 2 * i, bits);
                    let b2 = get_lane_128(&src2, block_base + 2 * i + 1, bits);
                    let combine = |x: u64, y: u64, status: &mut u32| -> Option<u64> {
                        if elem.is_float() {
                            let fop = if subtract {
                                ArmFpOperation::Subtract
                            } else {
                                ArmFpOperation::Add
                            };
                            let (r, s) = eval_fp_lane_binop(fop, x, y, elem, control)?;
                            *status |= s;
                            Some(r)
                        } else if saturate {
                            let sx = i128::from(sext_lane(x, bits));
                            let sy = i128::from(sext_lane(y, bits));
                            let raw = if subtract { sx - sy } else { sx + sy };
                            Some(raw.clamp(min, max) as u64)
                        } else if subtract {
                            Some(x.wrapping_sub(y))
                        } else {
                            Some(x.wrapping_add(y))
                        }
                    };
                    let Some(r1) = combine(a1, b1, &mut status) else {
                        return 0;
                    };
                    let Some(r2) = combine(a2, b2, &mut status) else {
                        return 0;
                    };
                    set_lane_128(&mut dst, block_base + i, bits, r1);
                    set_lane_128(&mut dst, block_base + half + i, bits, r2);
                }
                block_base += block_lanes;
            }
        }

        A64SimdOpCode::ArmSimdSaturating => {
            let Some((elem, form, kind, signed, has_src2)) = unpack_arm_saturating(arg0) else {
                return 0;
            };
            let bits = elem.bytes() * 8;
            let lanes = match form {
                ArmSimdSaturatingForm::Scalar => 1,
                ArmSimdSaturatingForm::Vector64 => 64 / bits,
                ArmSimdSaturatingForm::Vector128 => 128 / bits,
            };
            let (minimum, maximum) = bounds_i128(bits, signed);
            let mut saturated = false;
            for lane in 0..lanes {
                let first_raw = get_lane_128(&src1, lane as u8, bits);
                let source_signed = match kind {
                    ArmSimdSaturatingKind::MixedAccumulate => !signed,
                    ArmSimdSaturatingKind::ShiftSignedToUnsigned { .. } => true,
                    _ => signed,
                };
                let first = integer_lane_i128(first_raw, bits, source_signed);
                let source_lane = match kind {
                    ArmSimdSaturatingKind::DoublingMultiplyHigh {
                        lane: Some(index), ..
                    } => index,
                    _ => lane as u8,
                };
                let second_raw = if has_src2 {
                    get_lane_128(&src2, source_lane, bits)
                } else {
                    0
                };
                let second = integer_lane_i128(second_raw, bits, signed);
                let value = match kind {
                    ArmSimdSaturatingKind::Add => first + second,
                    ArmSimdSaturatingKind::Subtract => first - second,
                    ArmSimdSaturatingKind::MixedAccumulate => {
                        let accumulator = get_lane_128(&old_dst, lane as u8, bits);
                        first + integer_lane_i128(accumulator, bits, signed)
                    }
                    ArmSimdSaturatingKind::Absolute => first.abs(),
                    ArmSimdSaturatingKind::Negate => -first,
                    ArmSimdSaturatingKind::ShiftRegister { rounding } => {
                        let amount = i32::from(second_raw as u8 as i8);
                        saturating_shift(first, amount, bits, signed, rounding)
                    }
                    ArmSimdSaturatingKind::ShiftImmediate { amount }
                    | ArmSimdSaturatingKind::ShiftSignedToUnsigned { amount } => first << amount,
                    ArmSimdSaturatingKind::DoublingMultiplyHigh { rounding, .. } => {
                        let product = 2 * first * second;
                        let bias = if rounding { 1i128 << (bits - 1) } else { 0 };
                        (product + bias) >> bits
                    }
                };
                let clipped = value.clamp(minimum, maximum);
                saturated |= clipped != value;
                set_lane_128(&mut dst, lane as u8, bits, clipped as u64);
            }
            if saturated {
                status |= ARM_FPSR_QC;
            }
        }

        A64SimdOpCode::ArmSimdLong => {
            let Some((elem, part, kind, signed, has_src2)) = unpack_arm_long(arg0) else {
                return 0;
            };
            let bits = elem.bytes() * 8;
            let wide_bits = bits * 2;
            let (lanes, source_offset) = match (kind, part) {
                (ArmSimdLongKind::PairwiseAdd { width, .. }, _) => {
                    (width.bytes() * 8 / wide_bits, 0)
                }
                (_, ArmSimdPart::Scalar) => (1, 0),
                (_, ArmSimdPart::UpperHalf) => (64 / bits, 64 / bits),
                _ => (64 / bits, 0),
            };
            let mut saturated = false;
            let sat_signed = |val: i128, wbits: u32| -> (i128, bool) {
                let (min, max) = bounds_i128(wbits, true);
                let c = val.clamp(min, max);
                (c, c != val)
            };
            for lane in 0..lanes {
                let pairwise = matches!(kind, ArmSimdLongKind::PairwiseAdd { .. });
                let wide_first = matches!(
                    kind,
                    ArmSimdLongKind::AddWide | ArmSimdLongKind::SubtractWide
                );
                let first_bits = if wide_first { wide_bits } else { bits };
                let first_index = if wide_first {
                    lane
                } else if pairwise {
                    2 * lane
                } else {
                    lane + source_offset
                };
                let first = integer_lane_i128(
                    get_lane_128(&src1, first_index as u8, first_bits),
                    first_bits,
                    signed,
                );
                let second = if pairwise {
                    integer_lane_i128(
                        get_lane_128(&src1, (2 * lane + 1) as u8, bits),
                        bits,
                        signed,
                    )
                } else if has_src2 {
                    integer_lane_i128(
                        get_lane_128(&src2, (lane + source_offset) as u8, bits),
                        bits,
                        signed,
                    )
                } else {
                    0
                };
                let accumulator = integer_lane_i128(
                    get_lane_128(&old_dst, lane as u8, wide_bits),
                    wide_bits,
                    true,
                );
                let value = match kind {
                    ArmSimdLongKind::Add | ArmSimdLongKind::AddWide => first + second,
                    ArmSimdLongKind::Subtract | ArmSimdLongKind::SubtractWide => first - second,
                    ArmSimdLongKind::AbsoluteDifference => (first - second).abs(),
                    ArmSimdLongKind::AbsoluteDifferenceAccumulate => {
                        accumulator + (first - second).abs()
                    }
                    ArmSimdLongKind::Multiply => first * second,
                    ArmSimdLongKind::MultiplyAccumulate => accumulator + first * second,
                    ArmSimdLongKind::MultiplySubtract => accumulator - first * second,
                    ArmSimdLongKind::ShiftLeft { amount } => first << amount,
                    ArmSimdLongKind::PairwiseAdd { accumulate, .. } => {
                        let mut sum = first + second;
                        if accumulate {
                            sum += accumulator;
                        }
                        sum
                    }
                    ArmSimdLongKind::SaturatingDoublingMultiply
                    | ArmSimdLongKind::SaturatingDoublingMultiplyAccumulate
                    | ArmSimdLongKind::SaturatingDoublingMultiplySubtract => {
                        let (product, prod_sat) = sat_signed(2 * first * second, wide_bits);
                        let combined = match kind {
                            ArmSimdLongKind::SaturatingDoublingMultiplyAccumulate => {
                                accumulator + product
                            }
                            ArmSimdLongKind::SaturatingDoublingMultiplySubtract => {
                                accumulator - product
                            }
                            _ => product,
                        };
                        let (val, acc_sat) = sat_signed(combined, wide_bits);
                        saturated |= prod_sat || acc_sat;
                        val
                    }
                };
                set_lane_128(&mut dst, lane as u8, wide_bits, value as u64);
            }
            if saturated {
                status |= ARM_FPSR_QC;
            }
        }

        A64SimdOpCode::ArmSimdNarrow => {
            let Some((elem, part, kind, has_src2)) = unpack_arm_narrow(arg0) else {
                return 0;
            };
            let bits = elem.bytes() * 8;
            let wide_bits = bits * 2;
            let wide_mask = u128::MAX >> (128 - wide_bits);
            let lanes = match part {
                ArmSimdPart::Scalar => 1,
                _ => 64 / bits,
            };
            let dst_offset = match part {
                ArmSimdPart::UpperHalf => 64 / bits,
                _ => 0,
            };
            if part == ArmSimdPart::UpperHalf {
                dst[0] = old_dst[0];
            }
            let narrow_lane = |val: i128, nbits: u32, mode: ArmSimdNarrowMode| -> (u64, bool) {
                let mask = (1u64 << nbits) - 1;
                let (res, sat) = match mode {
                    ArmSimdNarrowMode::Truncate => (val, false),
                    ArmSimdNarrowMode::SignedSaturate => {
                        let (min, max) = bounds_i128(nbits, true);
                        let c = val.clamp(min, max);
                        (c, c != val)
                    }
                    ArmSimdNarrowMode::UnsignedSaturate | ArmSimdNarrowMode::SignedToUnsigned => {
                        let c = val.clamp(0, i128::from(mask));
                        (c, c != val)
                    }
                };
                (res as u64 & mask, sat)
            };
            let mut saturated = false;
            for lane in 0..lanes {
                let raw = get_lane_128(&src1, lane as u8, wide_bits);
                let (value, clipped) = match kind {
                    ArmSimdNarrowKind::HighArithmetic { subtract, rounding } => {
                        let second = if has_src2 {
                            get_lane_128(&src2, lane as u8, wide_bits)
                        } else {
                            0
                        };
                        let mut sum = if subtract {
                            u128::from(raw).wrapping_sub(u128::from(second))
                        } else {
                            u128::from(raw) + u128::from(second)
                        };
                        if rounding {
                            sum = sum.wrapping_add(1u128 << (bits - 1));
                        }
                        (((sum & wide_mask) >> bits) as u64, false)
                    }
                    ArmSimdNarrowKind::Extract { mode } => {
                        let signed = matches!(
                            mode,
                            ArmSimdNarrowMode::SignedSaturate | ArmSimdNarrowMode::SignedToUnsigned
                        );
                        narrow_lane(integer_lane_i128(raw, wide_bits, signed), bits, mode)
                    }
                    ArmSimdNarrowKind::ShiftRight {
                        amount,
                        rounding,
                        mode,
                    } => {
                        let signed = matches!(
                            mode,
                            ArmSimdNarrowMode::SignedSaturate | ArmSimdNarrowMode::SignedToUnsigned
                        );
                        let mut wide = integer_lane_i128(raw, wide_bits, signed);
                        if rounding {
                            wide += 1i128 << (amount - 1);
                        }
                        narrow_lane(wide >> amount, bits, mode)
                    }
                };
                set_lane_128(&mut dst, (lane + dst_offset) as u8, bits, value);
                saturated |= clipped;
            }
            if saturated {
                status |= ARM_FPSR_QC;
            }
        }
    }

    io.dst = dst;
    st.fpsr |= u64::from(status);
    1
}
