use super::*;
use crate::aarch64::cpu::AArch64Cpu;

/// VFP modified FP immediate expansion for half precision.
pub(crate) fn vfp_expand_imm_f16(imm8: u8) -> u16 {
    let sign = ((imm8 >> 7) & 1) as u16;
    let frac = (imm8 & 0x3F) as u16;
    (sign << 15) | (if (imm8 >> 6) & 1 == 1 { 0x3000 } else { 0x4000 }) | (frac << 6)
}

/// VFP modified FP immediate expanded for an `esize`-byte element.
pub(crate) fn vfp_expand_imm(imm8: u8, esize: usize) -> u64 {
    match esize {
        2 => vfp_expand_imm_f16(imm8) as u64,
        4 => vfp_expand_imm_f32(imm8) as u64,
        _ => vfp_expand_imm_f64(imm8),
    }
}

pub(crate) fn vfp_expand_imm_f32(imm8: u8) -> u32 {
    let imm8 = imm8 as u32;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    // exp(8) = NOT(b6) : b6*5 : imm8<5:4>
    let exp = ((!b6 & 1) << 7) | (if b6 != 0 { 0b11111 } else { 0 } << 2) | ((imm8 >> 4) & 0x3);
    let mant = (imm8 & 0xF) << 19;
    (sign << 31) | (exp << 23) | mant
}

/// VFPExpandImm for double precision: 8-bit immediate -> f64 bit pattern.
pub(crate) fn vfp_expand_imm_f64(imm8: u8) -> u64 {
    let imm8 = imm8 as u64;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    // exp(11) = NOT(b6) : b6*8 : imm8<5:4>
    let exp = ((!b6 & 1) << 10) | (if b6 != 0 { 0xFF } else { 0 } << 2) | ((imm8 >> 4) & 0x3);
    let mant = (imm8 & 0xF) << 48;
    (sign << 63) | (exp << 52) | mant
}

pub(crate) fn fp_int_scaled_exact(abs_int: u128, precision_bits: u32) -> bool {
    if abs_int == 0 {
        return true;
    }
    let normalized = abs_int >> abs_int.trailing_zeros();
    128 - normalized.leading_zeros() <= precision_bits
}

pub(crate) fn fp_to_int_status(scaled: f64, signed: bool, bits: u32) -> u32 {
    if scaled.is_nan() || scaled.is_infinite() {
        return FPSR_IOC;
    }
    let rounded = scaled.trunc();
    fp_to_int_rounded_status(scaled, rounded, signed, bits)
}

pub(crate) fn fp_status_fjcvtzs(bits: u64) -> u32 {
    let input = f64::from_bits(bits);
    if is_nan64(bits) || !input.is_finite() {
        return FPSR_IOC;
    }
    let rounded = input.trunc();
    if rounded < i32::MIN as f64 || rounded > i32::MAX as f64 {
        return FPSR_IOC;
    }
    if input != rounded { FPSR_IXC } else { 0 }
}

pub(crate) fn fp_to_int_rounded_status(input: f64, rounded: f64, signed: bool, bits: u32) -> u32 {
    if input.is_nan() || input.is_infinite() {
        return FPSR_IOC;
    }
    let invalid = if signed {
        rounded < -(1i128 << (bits - 1)) as f64 || rounded >= (1u128 << (bits - 1)) as f64
    } else {
        rounded < 0.0 || rounded >= (1u128 << bits) as f64
    };
    if invalid {
        FPSR_IOC
    } else if input != rounded {
        FPSR_IXC
    } else {
        0
    }
}

pub(crate) fn fp_status_fjcvtzs_with_fpcr(bits: u64, fpcr: u32) -> u32 {
    fp_status_merge_input_status(
        fp_status_fjcvtzs(fp64_flush_input_with_fpcr(bits, fpcr)),
        fp_fz_input_status(8, bits, fpcr),
        fpcr,
    )
}

pub(crate) fn fp_status_int_to_fp_scaled(abs_int: u128, dst_prec: usize, result: u64) -> u32 {
    let overflow = match dst_prec {
        2 => fp16_is_inf(result as u16),
        4 => fp32_is_inf(result as u32),
        _ => fp64_is_inf(result),
    };
    if overflow {
        return FPSR_OFC | FPSR_IXC;
    }

    let precision_bits = match dst_prec {
        2 => 11,
        4 => 24,
        _ => 53,
    };
    if fp_int_scaled_exact(abs_int, precision_bits) {
        return 0;
    }
    fp_status_assume_inexact(dst_prec, result)
}

pub(crate) fn fp_scaled_int_exact(
    abs_int: u128,
    fbits: u32,
    precision_bits: u32,
    min_subnormal_exp: i32,
) -> bool {
    if abs_int == 0 {
        return true;
    }
    let trailing = abs_int.trailing_zeros();
    let normalized = abs_int >> trailing;
    let exponent = trailing as i32 - fbits as i32;
    128 - normalized.leading_zeros() <= precision_bits && exponent >= min_subnormal_exp
}

pub(crate) fn fp_status_scaled_int_to_fp(
    abs_int: u128,
    fbits: u32,
    dst_prec: usize,
    result: u64,
) -> u32 {
    let overflow = match dst_prec {
        2 => fp16_is_inf(result as u16),
        4 => fp32_is_inf(result as u32),
        _ => fp64_is_inf(result),
    };
    if overflow {
        return FPSR_OFC | FPSR_IXC;
    }

    let (precision_bits, min_subnormal_exp) = match dst_prec {
        2 => (11, -24),
        4 => (24, -149),
        _ => (53, -1074),
    };
    if fp_scaled_int_exact(abs_int, fbits, precision_bits, min_subnormal_exp) {
        return 0;
    }
    fp_status_assume_inexact(dst_prec, result)
}

pub(crate) fn round_shift_u128_with_fpcr(v: u128, shift: u32, negative: bool, fpcr: u32) -> u128 {
    if shift == 0 {
        return v;
    }
    if shift >= 128 {
        return match (fpcr >> 22) & 0x3 {
            1 if !negative && v != 0 => 1,
            2 if negative && v != 0 => 1,
            _ => 0,
        };
    }
    let truncated = v >> shift;
    let rem = v & ((1u128 << shift) - 1);
    if rem == 0 {
        return truncated;
    }
    let increment = match (fpcr >> 22) & 0x3 {
        0 => {
            let half = 1u128 << (shift - 1);
            rem > half || (rem == half && (truncated & 1) != 0)
        }
        1 => !negative,
        2 => negative,
        _ => false,
    };
    truncated + u128::from(increment)
}

pub(crate) fn round_scaled_int_to_fp_bits(
    abs_int: u128,
    negative: bool,
    fbits: u32,
    precision_bits: u32,
    exp_bits: u32,
    frac_bits: u32,
    exp_bias: i32,
    fpcr: u32,
) -> u64 {
    debug_assert_eq!(precision_bits, frac_bits + 1);
    if abs_int == 0 {
        return 0;
    }

    let sign = if negative {
        1u64 << (exp_bits + frac_bits)
    } else {
        0
    };
    let frac_mask = (1u64 << frac_bits) - 1;
    let max_exp = (1u64 << exp_bits) - 1;
    let min_exp = 1 - exp_bias;
    let bit_len = 128 - abs_int.leading_zeros();
    let mut exponent = bit_len as i32 - 1 - fbits as i32;

    if exponent < min_exp {
        let sub_scale = frac_bits as i32 - fbits as i32 - min_exp;
        let sub_sig = if sub_scale >= 0 {
            abs_int << sub_scale as u32
        } else {
            round_shift_u128_with_fpcr(abs_int, (-sub_scale) as u32, negative, fpcr)
        };
        if sub_sig >= (1u128 << frac_bits) {
            return sign | (1u64 << frac_bits);
        }
        return sign | sub_sig as u64;
    }

    let mut sig = if bit_len <= precision_bits {
        abs_int << (precision_bits - bit_len)
    } else {
        round_shift_u128_with_fpcr(abs_int, bit_len - precision_bits, negative, fpcr)
    };
    if sig == (1u128 << precision_bits) {
        sig >>= 1;
        exponent += 1;
    }

    let biased_exp = (exponent + exp_bias) as u64;
    if biased_exp >= max_exp {
        let round_to_inf = match (fpcr >> 22) & 0x3 {
            0 => true,
            1 => !negative,
            2 => negative,
            _ => false,
        };
        return if round_to_inf {
            sign | (max_exp << frac_bits)
        } else {
            sign | ((max_exp - 1) << frac_bits) | frac_mask
        };
    }

    sign | (biased_exp << frac_bits) | ((sig as u64) & frac_mask)
}

pub(crate) fn round_int_to_fp_bits(
    abs_int: u128,
    negative: bool,
    precision_bits: u32,
    exp_bits: u32,
    frac_bits: u32,
    exp_bias: i32,
    fpcr: u32,
) -> u64 {
    round_scaled_int_to_fp_bits(
        abs_int,
        negative,
        0,
        precision_bits,
        exp_bits,
        frac_bits,
        exp_bias,
        fpcr,
    )
}

pub(crate) fn int_to_fp16_bits_with_fpcr(abs_int: u128, negative: bool, fpcr: u32) -> u16 {
    round_int_to_fp_bits(abs_int, negative, 11, 5, 10, 15, fpcr) as u16
}

pub(crate) fn int_to_fp32_bits_with_fpcr(abs_int: u128, negative: bool, fpcr: u32) -> u32 {
    round_int_to_fp_bits(abs_int, negative, 24, 8, 23, 127, fpcr) as u32
}

pub(crate) fn int_to_fp64_bits_with_fpcr(abs_int: u128, negative: bool, fpcr: u32) -> u64 {
    round_int_to_fp_bits(abs_int, negative, 53, 11, 52, 1023, fpcr)
}

pub(crate) fn scaled_int_to_fp16_bits_with_fpcr(
    abs_int: u128,
    negative: bool,
    fbits: u32,
    fpcr: u32,
) -> u16 {
    round_scaled_int_to_fp_bits(abs_int, negative, fbits, 11, 5, 10, 15, fpcr) as u16
}

pub(crate) fn scaled_int_to_fp32_bits_with_fpcr(
    abs_int: u128,
    negative: bool,
    fbits: u32,
    fpcr: u32,
) -> u32 {
    round_scaled_int_to_fp_bits(abs_int, negative, fbits, 24, 8, 23, 127, fpcr) as u32
}

pub(crate) fn scaled_int_to_fp64_bits_with_fpcr(
    abs_int: u128,
    negative: bool,
    fbits: u32,
    fpcr: u32,
) -> u64 {
    round_scaled_int_to_fp_bits(abs_int, negative, fbits, 53, 11, 52, 1023, fpcr)
}

/// One element of a NEON fixed-point <-> floating-point conversion (`bits` is
/// 16, 32 or 64, `fbits` is the fixed-point fractional width). Returns the raw
/// result element and FPSR exception bits produced by that element.
pub(crate) fn fixed_point_convert(
    opcode: u32,
    u: u32,
    bits: u32,
    a: u64,
    fbits: u32,
    fpcr: u32,
) -> (u64, u32) {
    if bits == 16 {
        // FP16 variants (FEAT_FP16).
        if opcode == 0b11100 {
            let (negative, raw) = if u == 0 {
                let x = a as u16 as i16;
                (x < 0, (x as i128).unsigned_abs())
            } else {
                (false, a as u16 as u128)
            };
            let raw_r = scaled_int_to_fp16_bits_with_fpcr(raw, negative, fbits, fpcr);
            let status = fp_status_scaled_int_to_fp(raw, fbits, 2, raw_r as u64);
            let (r, status) = fp16_int_to_fp_output_status_with_fpcr(raw, raw_r, status, fpcr);
            (r as u64, status)
        } else {
            let scale = (2.0f64).powi(fbits as i32);
            let a = fp16_flush_input_with_fpcr(a as u16, fpcr);
            let f = (AArch64Cpu::fp16_to_f32(a) as f64) * scale;
            let t = f.trunc();
            let status = fp_to_int_status(f, u == 0, bits);
            let r = if u == 0 {
                (t.clamp(i16::MIN as f64, i16::MAX as f64) as i16 as u16) as u64
            } else {
                t.clamp(0.0, u16::MAX as f64) as u16 as u64
            };
            (r, status)
        }
    } else if opcode == 0b11100 {
        // SCVTF / UCVTF: integer * 2^-fbits -> float
        if bits == 32 {
            let (negative, raw) = if u == 0 {
                let x = a as u32 as i32;
                (x < 0, (x as i128).unsigned_abs())
            } else {
                (false, a as u32 as u128)
            };
            let r = scaled_int_to_fp32_bits_with_fpcr(raw, negative, fbits, fpcr);
            let status = fp_status_scaled_int_to_fp(raw, fbits, 4, r as u64);
            (r as u64, status)
        } else {
            let (negative, raw) = if u == 0 {
                let x = a as i64;
                (x < 0, (x as i128).unsigned_abs())
            } else {
                (false, a as u128)
            };
            let r = scaled_int_to_fp64_bits_with_fpcr(raw, negative, fbits, fpcr);
            let status = fp_status_scaled_int_to_fp(raw, fbits, 8, r);
            (r, status)
        }
    } else {
        // FCVTZS / FCVTZU: float * 2^fbits -> integer (round toward zero)
        let scale = (2.0f64).powi(fbits as i32);
        if bits == 32 {
            let input_status = fp_fz_input_status(4, a, fpcr);
            let a = fp32_flush_input_with_fpcr(a as u32, fpcr);
            let f = (f32::from_bits(a) as f64) * scale;
            let t = f.trunc();
            let status =
                fp_status_merge_input_status(fp_to_int_status(f, u == 0, bits), input_status, fpcr);
            let r = if u == 0 {
                (t.clamp(i32::MIN as f64, i32::MAX as f64) as i32 as u32) as u64
            } else {
                t.clamp(0.0, u32::MAX as f64) as u32 as u64
            };
            (r, status)
        } else {
            let input_status = fp_fz_input_status(8, a, fpcr);
            let a = fp64_flush_input_with_fpcr(a, fpcr);
            let f = f64::from_bits(a) * scale;
            let t = f.trunc();
            let status =
                fp_status_merge_input_status(fp_to_int_status(f, u == 0, bits), input_status, fpcr);
            let r = if u == 0 {
                (t.clamp(i64::MIN as f64, i64::MAX as f64) as i64) as u64
            } else {
                t.clamp(0.0, u64::MAX as f64) as u64
            };
            (r, status)
        }
    }
}

/// Decode the FP three-same opcode from (U, size<1>, opcode) into an `FpKind`.
pub(crate) fn fp_three_same_decode(u: u32, a: u32, opcode: u32) -> Option<FpKind> {
    use FpKind::*;
    Some(match (u, a, opcode) {
        (0, 0, 0b11000) => MaxNm,
        (0, 0, 0b11001) => Mla,
        (0, 0, 0b11010) => Add,
        (0, 0, 0b11011) => Mulx,
        (0, 0, 0b11100) => CmEq,
        (0, 0, 0b11110) => Max,
        (0, 0, 0b11111) => Recps,
        (0, 1, 0b11000) => MinNm,
        (0, 1, 0b11001) => Mls,
        (0, 1, 0b11010) => Sub,
        (0, 1, 0b11110) => Min,
        (0, 1, 0b11111) => Rsqrts,
        (1, 0, 0b11000) => MaxNmp,
        (1, 0, 0b11010) => Addp,
        (1, 0, 0b11011) => Mul,
        (1, 0, 0b11100) => CmGe,
        (1, 0, 0b11101) => AcGe,
        (1, 0, 0b11110) => Maxp,
        (1, 0, 0b11111) => Div,
        (1, 1, 0b11000) => MinNmp,
        (1, 1, 0b11010) => Abd,
        (1, 1, 0b11100) => CmGt,
        (1, 1, 0b11101) => AcGt,
        (1, 1, 0b11110) => Minp,
        _ => return None,
    })
}

/// FMAX per ARM: NaN propagates; +0 is greater than -0.
#[inline]
/// One element of an FP precision conversion before any FPCR output flushing.
/// `src_prec`/`dst_prec` are byte widths (2=f16, 4=f32, 8=f64). NaN goes through
/// FPConvertNaN; `round_odd` selects FCVTX (f64->f32 round-to-odd, which carries
/// its own NaN handling). Other narrowing conversions use FPCR rounding.
pub(crate) fn fp_cvt_elem_raw(
    bits: u64,
    src_prec: usize,
    dst_prec: usize,
    round_odd: bool,
    fpcr: u32,
) -> u64 {
    let bits = fp_cvt_input_bits_with_fpcr(bits, src_prec, dst_prec, fpcr);
    if round_odd {
        return round_odd_f64_to_f32(f64::from_bits(bits)) as u64;
    }
    let is_nan = match src_prec {
        4 => is_nan32(bits as u32),
        8 => is_nan64(bits),
        _ => (bits as u16) & 0x7C00 == 0x7C00 && (bits as u16) & 0x3FF != 0,
    };
    if is_nan {
        return fp_convert_nan(bits, src_prec, dst_prec);
    }
    let val = match src_prec {
        4 => f32::from_bits(bits as u32) as f64,
        8 => f64::from_bits(bits),
        _ => fp16_to_f64(bits as u16),
    };
    match dst_prec {
        4 if src_prec == 8 => f64_to_f32_bits_with_fpcr(val, fpcr) as u64,
        4 => (val as f32).to_bits() as u64,
        8 => val.to_bits(),
        _ => f64_to_fp16_bits_with_fpcr(val, fpcr) as u64,
    }
}

#[inline]
pub(crate) fn fp_cvt_input_bits_with_fpcr(
    bits: u64,
    src_prec: usize,
    dst_prec: usize,
    fpcr: u32,
) -> u64 {
    if src_prec == 2 && dst_prec > src_prec {
        bits
    } else {
        fp_flush_input_bits_with_fpcr(bits, (src_prec * 8) as u32, fpcr)
    }
}

/// One element of an FP precision conversion (FCVTL/FCVTN and the scalar FCVT).
pub(crate) fn fp_cvt_elem(
    bits: u64,
    src_prec: usize,
    dst_prec: usize,
    round_odd: bool,
    fpcr: u32,
) -> u64 {
    let result = fp_cvt_elem_raw(bits, src_prec, dst_prec, round_odd, fpcr);
    fp_flush_output_bits_with_fpcr(result, (dst_prec * 8) as u32, fpcr)
}

/// FRINT32/FRINT64 (FEAT_FRINTTS): round an f32 to an integral value within the
/// signed `intsize`-bit range. `z`=round-toward-zero (FRINT*Z), else round per
/// the current mode (FPCR default = ties-even). Out-of-range / NaN / Inf yield
/// INT{intsize}_MIN as a float (qemu frint_s, vfp_helper.c).
pub(crate) fn frint_ts_f32(bits: u32, intsize: u32, z: bool) -> u32 {
    let overflow = (0x100 + 126 + intsize) << 23;
    if (bits >> 23) & 0xFF == 0xFF {
        return overflow; // NaN / Inf
    }
    let x = f32::from_bits(bits);
    let r = if z { x.trunc() } else { x.round_ties_even() };
    let rb = r.to_bits();
    let rexp = (rb >> 23) & 0xFF;
    if rexp < 126 + intsize {
        return rb;
    }
    if rexp == 126 + intsize && (rb >> 31) & 1 == 1 && rb & 0x7F_FFFF == 0 {
        return rb; // exactly INT{intsize}_MIN
    }
    overflow
}

pub(crate) fn frint_ts_f32_with_fpcr(bits: u32, intsize: u32, z: bool, fpcr: u32) -> u32 {
    frint_ts_f32(fp32_flush_input_with_fpcr(bits, fpcr), intsize, z)
}

/// FRINT32/FRINT64 for f64 (qemu frint_d).
pub(crate) fn frint_ts_f64(bits: u64, intsize: u32, z: bool) -> u64 {
    let overflow = (0x800u64 + 1022 + intsize as u64) << 52;
    if (bits >> 52) & 0x7FF == 0x7FF {
        return overflow; // NaN / Inf
    }
    let x = f64::from_bits(bits);
    let r = if z { x.trunc() } else { x.round_ties_even() };
    let rb = r.to_bits();
    let rexp = ((rb >> 52) & 0x7FF) as u32;
    if rexp < 1022 + intsize {
        return rb;
    }
    if rexp == 1022 + intsize && (rb >> 63) & 1 == 1 && rb & 0xF_FFFF_FFFF_FFFF == 0 {
        return rb;
    }
    overflow
}

pub(crate) fn frint_ts_f64_with_fpcr(bits: u64, intsize: u32, z: bool, fpcr: u32) -> u64 {
    frint_ts_f64(fp64_flush_input_with_fpcr(bits, fpcr), intsize, z)
}

pub(crate) fn fp_status_frint_ts_f32(bits: u32, intsize: u32, z: bool) -> u32 {
    let x = f32::from_bits(bits);
    if is_nan32(bits) || !x.is_finite() {
        return FPSR_IOC;
    }
    let rounded = if z { x.trunc() } else { x.round_ties_even() } as f64;
    let limit = 2.0f64.powi((intsize - 1) as i32);
    if rounded < -limit || rounded >= limit {
        return FPSR_IOC;
    }
    if x.fract() != 0.0 { FPSR_IXC } else { 0 }
}

pub(crate) fn fp_status_frint_ts_f32_with_fpcr(bits: u32, intsize: u32, z: bool, fpcr: u32) -> u32 {
    let input_status = if fpcr & FPCR_AH != 0 {
        0
    } else {
        fp_fz_input_status(4, bits as u64, fpcr)
    };
    fp_status_frint_ts_f32(fp32_flush_input_with_fpcr(bits, fpcr), intsize, z) | input_status
}

pub(crate) fn fp_status_frint_ts_f64(bits: u64, intsize: u32, z: bool) -> u32 {
    let x = f64::from_bits(bits);
    if is_nan64(bits) || !x.is_finite() {
        return FPSR_IOC;
    }
    let rounded = if z { x.trunc() } else { x.round_ties_even() };
    let limit = 2.0f64.powi((intsize - 1) as i32);
    if rounded < -limit || rounded >= limit {
        return FPSR_IOC;
    }
    if x.fract() != 0.0 { FPSR_IXC } else { 0 }
}

pub(crate) fn fp_status_frint_ts_f64_with_fpcr(bits: u64, intsize: u32, z: bool, fpcr: u32) -> u32 {
    let input_status = if fpcr & FPCR_AH != 0 {
        0
    } else {
        fp_fz_input_status(8, bits, fpcr)
    };
    fp_status_frint_ts_f64(fp64_flush_input_with_fpcr(bits, fpcr), intsize, z) | input_status
}

pub(crate) fn fp_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() { a } else { b }
    } else {
        a.max(b)
    }
}

#[inline]
pub(crate) fn fp_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() { a } else { b }
    } else {
        a.min(b)
    }
}

#[inline]
pub(crate) fn fp_max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() { a } else { b }
    } else {
        a.max(b)
    }
}

#[inline]
pub(crate) fn fp_min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() { a } else { b }
    } else {
        a.min(b)
    }
}

#[inline]
pub(crate) fn fp16_ah_nan_number(a: u16, b: u16) -> Option<u16> {
    if fp16_is_nan(a) || fp16_is_nan(b) {
        Some(b)
    } else {
        None
    }
}

#[inline]
pub(crate) fn fp32_ah_nan_number(a: u32, b: u32) -> Option<u32> {
    if is_nan32(a) || is_nan32(b) {
        Some(b)
    } else {
        None
    }
}

#[inline]
pub(crate) fn fp64_ah_nan_number(a: u64, b: u64) -> Option<u64> {
    if is_nan64(a) || is_nan64(b) {
        Some(b)
    } else {
        None
    }
}

/// Apply a two-reg-misc FP op to one f32 element (raw bits in/out).
pub(crate) fn fp_two_reg_f32(kind: TwoRegFp, bits: u32) -> u32 {
    use TwoRegFp::*;
    let x = f32::from_bits(bits);
    let mask = |c: bool| if c { u32::MAX } else { 0 };
    match kind {
        Fabs => x.abs().to_bits(),
        Fneg => (-x).to_bits(),
        Fsqrt => {
            if x.is_sign_negative() && x != 0.0 && !x.is_nan() {
                0x7FC0_0000 // sqrt of negative/-Inf -> default NaN (positive)
            } else {
                x.sqrt().to_bits()
            }
        }
        RintN | RintX | RintI => x.round_ties_even().to_bits(),
        RintP => x.ceil().to_bits(),
        RintM => x.floor().to_bits(),
        RintZ => x.trunc().to_bits(),
        RintA => x.round().to_bits(),
        CmGt => mask(x > 0.0),
        CmGe => mask(x >= 0.0),
        CmEq => mask(x == 0.0),
        CmLe => mask(x <= 0.0),
        CmLt => mask(x < 0.0),
        CvtNS | CvtMS | CvtPS | CvtZS | CvtAS => {
            let r = match kind {
                CvtNS => x.round_ties_even(),
                CvtMS => x.floor(),
                CvtPS => x.ceil(),
                CvtZS => x.trunc(),
                _ => x.round(),
            };
            (r as i32) as u32
        }
        CvtNU | CvtMU | CvtPU | CvtZU | CvtAU => {
            let r = match kind {
                CvtNU => x.round_ties_even(),
                CvtMU => x.floor(),
                CvtPU => x.ceil(),
                CvtZU => x.trunc(),
                _ => x.round(),
            };
            r as u32
        }
    }
}

pub(crate) fn fp_two_reg_f32_with_fpcr(kind: TwoRegFp, bits: u32, fpcr: u32) -> u32 {
    use TwoRegFp::*;
    let flush_input = fpcr & FPCR_FIZ != 0
        || fpcr & FPCR_FZ != 0
            && matches!(
                kind,
                CvtNS
                    | CvtMS
                    | CvtPS
                    | CvtZS
                    | CvtAS
                    | CvtNU
                    | CvtMU
                    | CvtPU
                    | CvtZU
                    | CvtAU
                    | Fsqrt
                    | RintN
                    | RintP
                    | RintM
                    | RintZ
                    | RintA
                    | RintX
                    | RintI
                    | CmGt
                    | CmGe
                    | CmEq
                    | CmLe
                    | CmLt
            );
    let flush_input = flush_input
        && matches!(
            kind,
            RintN
                | RintP
                | RintM
                | RintZ
                | RintA
                | RintX
                | RintI
                | CvtNS
                | CvtMS
                | CvtPS
                | CvtZS
                | CvtAS
                | CvtNU
                | CvtMU
                | CvtPU
                | CvtZU
                | CvtAU
                | CmGt
                | CmGe
                | CmEq
                | CmLe
                | CmLt
        );
    let bits = if flush_input {
        fp32_flush_input_with_fpcr(bits, fpcr)
    } else {
        bits
    };
    match kind {
        Fabs => fp_abs_bits_with_fpcr(bits as u64, 32, fpcr) as u32,
        Fsqrt => fp32_sqrt_with_fpcr(bits, fpcr),
        Fneg => fp_neg_bits_with_fpcr(bits as u64, 32, fpcr) as u32,
        RintX | RintI => {
            let x = f32::from_bits(bits);
            match (fpcr >> 22) & 0x3 {
                0 => x.round_ties_even(),
                1 => x.ceil(),
                2 => x.floor(),
                _ => x.trunc(),
            }
            .to_bits()
        }
        _ => fp_two_reg_f32(kind, bits),
    }
}

pub(crate) fn fp32_sqrt_with_fpcr(bits: u32, fpcr: u32) -> u32 {
    let bits = fp32_flush_input_with_fpcr(bits, fpcr);
    let nearest = fp_two_reg_f32(TwoRegFp::Fsqrt, bits);
    if (bits >> 31) != 0 && !fp32_is_zero(bits) && !is_nan32(bits) {
        return fp32_ah_invalid_default_nan(nearest, fpcr);
    }
    if (fpcr >> 22) & 0x3 == 0 || fp32_abs(bits) == 0 || fp32_abs(bits) >= 0x7f80_0000 {
        return nearest;
    }
    if (bits >> 31) != 0 || fp32_abs(nearest) >= 0x7f80_0000 {
        return nearest;
    }

    let rounded_sq = {
        let r = f32::from_bits(nearest) as f64;
        r * r
    };
    let x = f32::from_bits(bits) as f64;
    match (fpcr >> 22) & 0x3 {
        1 if rounded_sq < x => fp32_next_up_bits(nearest),
        2 | 3 if rounded_sq > x => fp32_next_down_bits(nearest),
        _ => nearest,
    }
}

/// Apply a two-reg-misc FP op to one f64 element (raw bits in/out).
pub(crate) fn fp_two_reg_f64(kind: TwoRegFp, bits: u64) -> u64 {
    use TwoRegFp::*;
    let x = f64::from_bits(bits);
    let mask = |c: bool| if c { u64::MAX } else { 0 };
    match kind {
        Fabs => x.abs().to_bits(),
        Fneg => (-x).to_bits(),
        Fsqrt => {
            if x.is_sign_negative() && x != 0.0 && !x.is_nan() {
                0x7FF8_0000_0000_0000 // sqrt of negative/-Inf -> default NaN
            } else {
                x.sqrt().to_bits()
            }
        }
        RintN | RintX | RintI => x.round_ties_even().to_bits(),
        RintP => x.ceil().to_bits(),
        RintM => x.floor().to_bits(),
        RintZ => x.trunc().to_bits(),
        RintA => x.round().to_bits(),
        CmGt => mask(x > 0.0),
        CmGe => mask(x >= 0.0),
        CmEq => mask(x == 0.0),
        CmLe => mask(x <= 0.0),
        CmLt => mask(x < 0.0),
        CvtNS | CvtMS | CvtPS | CvtZS | CvtAS => {
            let r = match kind {
                CvtNS => x.round_ties_even(),
                CvtMS => x.floor(),
                CvtPS => x.ceil(),
                CvtZS => x.trunc(),
                _ => x.round(),
            };
            (r as i64) as u64
        }
        CvtNU | CvtMU | CvtPU | CvtZU | CvtAU => {
            let r = match kind {
                CvtNU => x.round_ties_even(),
                CvtMU => x.floor(),
                CvtPU => x.ceil(),
                CvtZU => x.trunc(),
                _ => x.round(),
            };
            r as u64
        }
    }
}

pub(crate) fn fp_two_reg_f64_with_fpcr(kind: TwoRegFp, bits: u64, fpcr: u32) -> u64 {
    use TwoRegFp::*;
    let flush_input = fpcr & FPCR_FIZ != 0
        || fpcr & FPCR_FZ != 0
            && matches!(
                kind,
                CvtNS
                    | CvtMS
                    | CvtPS
                    | CvtZS
                    | CvtAS
                    | CvtNU
                    | CvtMU
                    | CvtPU
                    | CvtZU
                    | CvtAU
                    | Fsqrt
                    | RintN
                    | RintP
                    | RintM
                    | RintZ
                    | RintA
                    | RintX
                    | RintI
                    | CmGt
                    | CmGe
                    | CmEq
                    | CmLe
                    | CmLt
            );
    let flush_input = flush_input
        && matches!(
            kind,
            RintN
                | RintP
                | RintM
                | RintZ
                | RintA
                | RintX
                | RintI
                | CvtNS
                | CvtMS
                | CvtPS
                | CvtZS
                | CvtAS
                | CvtNU
                | CvtMU
                | CvtPU
                | CvtZU
                | CvtAU
                | CmGt
                | CmGe
                | CmEq
                | CmLe
                | CmLt
        );
    let bits = if flush_input {
        fp64_flush_input_with_fpcr(bits, fpcr)
    } else {
        bits
    };
    match kind {
        Fabs => fp_abs_bits_with_fpcr(bits, 64, fpcr),
        Fsqrt => fp64_sqrt_with_fpcr(bits, fpcr),
        Fneg => fp_neg_bits_with_fpcr(bits, 64, fpcr),
        RintX | RintI => {
            let x = f64::from_bits(bits);
            match (fpcr >> 22) & 0x3 {
                0 => x.round_ties_even(),
                1 => x.ceil(),
                2 => x.floor(),
                _ => x.trunc(),
            }
            .to_bits()
        }
        _ => fp_two_reg_f64(kind, bits),
    }
}

pub(crate) fn fp64_sqrt_with_fpcr(bits: u64, fpcr: u32) -> u64 {
    let bits = fp64_flush_input_with_fpcr(bits, fpcr);
    let nearest = fp_two_reg_f64(TwoRegFp::Fsqrt, bits);
    if (bits >> 63) != 0 && !fp64_is_zero(bits) && !is_nan64(bits) {
        return fp_ah_invalid_default_nan(8, nearest, fpcr);
    }
    if (fpcr >> 22) & 0x3 == 0 || fp64_abs(bits) == 0 || fp64_abs(bits) >= 0x7ff0_0000_0000_0000 {
        return nearest;
    }
    if (bits >> 63) != 0 || fp64_abs(nearest) >= 0x7ff0_0000_0000_0000 {
        return nearest;
    }

    let Some((mx, ex)) = fp64_mant_exp(bits) else {
        return nearest;
    };
    let Some((mr, er)) = fp64_mant_exp(nearest) else {
        return nearest;
    };
    let square = (mr as u128) * (mr as u128);
    let cmp_square_input = scaled_i128_terms_sign(&[(square as i128, er * 2), (-(mx as i128), ex)]);
    match (fpcr >> 22) & 0x3 {
        1 if cmp_square_input == std::cmp::Ordering::Less => fp64_next_up_bits(nearest),
        2 | 3 if cmp_square_input == std::cmp::Ordering::Greater => fp64_next_down_bits(nearest),
        _ => nearest,
    }
}
