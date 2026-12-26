use super::*;

/// ARM RecipEstimate integer core (input a in [256,512)).
pub(crate) fn recip_estimate(a: u32) -> u32 {
    let a = a * 2 + 1;
    let b = (1u32 << 19) / a;
    (b + 1) >> 1
}

/// The magnitude that FPRecipEstimate returns for a reciprocal that is too large
/// for the format, whose infinity is `infinity`: that one or the largest finite
/// number. FPCR.AH selects rounding to nearest.
pub(crate) fn recip_estimate_overflow(infinity: u64, negative: bool, fpcr: u32) -> u64 {
    let rounding_mode = if fpcr & FPCR_AH != 0 {
        0
    } else {
        (fpcr >> 22) & 0x3
    };
    let to_infinity = match rounding_mode {
        0 => true,
        1 => !negative,
        2 => negative,
        _ => false,
    };
    infinity - u64::from(!to_infinity)
}

/// FRECPE for f32.
pub(crate) fn fp_recip_estimate_f32(bits: u32, fpcr: u32) -> u32 {
    let sign = bits >> 31;
    let exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return if frac != 0 {
            fp_default_nan_with_fpcr(4, u64::from(bits | 0x40_0000), fpcr) as u32
        } else {
            sign << 31
        }; // NaN->qNaN, inf->0
    }
    if exp == 0 && frac == 0 {
        return (sign << 31) | (0xFF << 23); // zero -> infinity
    }
    // |value| < 2^-128 -> the reciprocal overflows.
    if exp == 0 && frac < 0x20_0000 {
        return (sign << 31) | recip_estimate_overflow(0xFF << 23, sign != 0, fpcr) as u32;
    }
    // Work with a 52-bit fraction (ASL maps the f32 significand to f64 width).
    let mut fraction: u64 = (frac as u64) << 29;
    let mut e = exp as i32;
    if e == 0 {
        // Normalise a denormal input (value >= 2^-128).
        if (fraction >> 51) & 1 == 0 {
            e = -1;
            fraction = (fraction << 2) & ((1u64 << 52) - 1);
        } else {
            fraction = (fraction << 1) & ((1u64 << 52) - 1);
        }
    }
    let scaled = 0x100 | ((fraction >> 44) & 0xFF) as u32;
    let estimate = recip_estimate(scaled);
    let mut result_exp = 253i32 - e;
    let mut out_frac: u64 = ((estimate & 0xFF) as u64) << 44;
    if result_exp == 0 {
        out_frac = (1u64 << 51) | (out_frac >> 1); // denormal output
    } else if result_exp == -1 {
        out_frac = (1u64 << 50) | (out_frac >> 2);
        result_exp = 0;
    }
    (sign << 31) | (((result_exp as u32) & 0xFF) << 23) | ((out_frac >> 29) as u32 & 0x7F_FFFF)
}

/// FRECPE for f64.
pub(crate) fn fp_recip_estimate_f64(bits: u64, fpcr: u32) -> u64 {
    let sign = bits >> 63;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & 0xF_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return if frac != 0 {
            fp_default_nan_with_fpcr(8, bits | 0x8_0000_0000_0000, fpcr)
        } else {
            sign << 63
        };
    }
    if exp == 0 && frac == 0 {
        return (sign << 63) | (0x7FFu64 << 52);
    }
    // |value| < 2^-1024 -> the reciprocal overflows.
    if exp == 0 && frac < (1u64 << 50) {
        return (sign << 63) | recip_estimate_overflow(0x7FF << 52, sign != 0, fpcr);
    }
    let mut fraction = frac;
    let mut e = exp;
    if e == 0 {
        if (fraction >> 51) & 1 == 0 {
            e = -1;
            fraction = (fraction << 2) & ((1u64 << 52) - 1);
        } else {
            fraction = (fraction << 1) & ((1u64 << 52) - 1);
        }
    }
    let scaled = 0x100 | ((fraction >> 44) & 0xFF) as u32;
    let estimate = recip_estimate(scaled);
    let mut result_exp = 2045i32 - e;
    let mut out_frac: u64 = ((estimate & 0xFF) as u64) << 44;
    if result_exp == 0 {
        out_frac = (1u64 << 51) | (out_frac >> 1);
    } else if result_exp == -1 {
        out_frac = (1u64 << 50) | (out_frac >> 2);
        result_exp = 0;
    }
    (sign << 63) | (((result_exp as u64) & 0x7FF) << 52) | (out_frac & 0xF_FFFF_FFFF_FFFF)
}

/// ARM RecipSqrtEstimate integer core (input a in [128,512)).
pub(crate) fn recip_sqrt_estimate(mut a: u32) -> u32 {
    if a < 256 {
        a = a * 2 + 1;
    } else {
        a = (a >> 1) << 1;
        a = (a + 1) * 2;
    }
    let a = a as u64;
    let mut b: u64 = 512;
    while a * (b + 1) * (b + 1) < (1u64 << 28) {
        b += 1;
    }
    ((b + 1) >> 1) as u32
}

/// FRSQRTE for f32.
pub(crate) fn fp_rsqrt_estimate_f32(bits: u32) -> u32 {
    let sign = bits >> 31;
    let exp = (bits >> 23) & 0xFF;
    let frac = bits & 0x7F_FFFF;
    if exp == 0xFF && frac != 0 {
        return bits | 0x40_0000;
    } // NaN -> qNaN
    if exp == 0 && frac == 0 {
        return (sign << 31) | (0xFF << 23);
    } // zero -> inf
    if sign == 1 {
        return 0x7FC0_0000;
    } // negative -> default NaN
    if exp == 0xFF {
        return 0;
    } // +inf -> +0
    let mut fraction: u64 = (frac as u64) << 29; // bits<51:29>
    let mut e = exp as i32;
    if e == 0 {
        while (fraction >> 51) & 1 == 0 {
            fraction = (fraction << 1) & 0xF_FFFF_FFFF_FFFF;
            e -= 1;
        }
        fraction = (fraction << 1) & 0xF_FFFF_FFFF_FFFF;
    }
    let scaled = if e & 1 == 0 {
        0x100 | ((fraction >> 44) & 0xFF) as u32
    } else {
        0x80 | ((fraction >> 45) & 0x7F) as u32
    };
    let result_exp = (((380 - e) / 2) as u32) & 0xFF;
    let est = recip_sqrt_estimate(scaled);
    (sign << 31) | (result_exp << 23) | ((est & 0xFF) << 15)
}

pub(crate) fn fp_rsqrt_estimate_f32_with_fpcr(bits: u32, fpcr: u32) -> u32 {
    let result = fp_rsqrt_estimate_f32(bits);
    if (bits >> 31) != 0 && !fp32_is_zero(bits) && !is_nan32(bits) {
        fp32_ah_invalid_default_nan(result, fpcr)
    } else {
        fp_default_nan_with_fpcr(4, result.into(), fpcr) as u32
    }
}

/// FRSQRTE for f64.
pub(crate) fn fp_rsqrt_estimate_f64(bits: u64) -> u64 {
    let sign = bits >> 63;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & 0xF_FFFF_FFFF_FFFF;
    if exp == 0x7FF && frac != 0 {
        return bits | 0x8_0000_0000_0000;
    }
    if exp == 0 && frac == 0 {
        return (sign << 63) | (0x7FFu64 << 52);
    }
    if sign == 1 {
        return 0x7FF8_0000_0000_0000;
    }
    if exp == 0x7FF {
        return 0;
    }
    let mut fraction: u64 = frac;
    let mut e = exp;
    if e == 0 {
        while (fraction >> 51) & 1 == 0 {
            fraction = (fraction << 1) & 0xF_FFFF_FFFF_FFFF;
            e -= 1;
        }
        fraction = (fraction << 1) & 0xF_FFFF_FFFF_FFFF;
    }
    let scaled = if e & 1 == 0 {
        0x100 | ((fraction >> 44) & 0xFF) as u32
    } else {
        0x80 | ((fraction >> 45) & 0x7F) as u32
    };
    let result_exp = (((3068 - e) / 2) as u64) & 0x7FF;
    let est = recip_sqrt_estimate(scaled);
    (sign << 63) | (result_exp << 52) | (((est & 0xFF) as u64) << 44)
}

pub(crate) fn fp_rsqrt_estimate_f64_with_fpcr(bits: u64, fpcr: u32) -> u64 {
    let result = fp_rsqrt_estimate_f64(bits);
    if (bits >> 63) != 0 && !fp64_is_zero(bits) && !is_nan64(bits) {
        fp_ah_invalid_default_nan(8, result, fpcr)
    } else {
        fp_default_nan_with_fpcr(8, result, fpcr)
    }
}
// ---- Precision-generic FP element helpers (esize in bits: 16/32/64) ----

/// Flip the sign bit of a floating-point element.
pub(crate) fn fp_neg_bits(b: u64, esize: u32) -> u64 {
    b ^ (1u64 << (esize - 1))
}

pub(crate) fn fp_neg_bits_with_fpcr(b: u64, esize: u32, fpcr: u32) -> u64 {
    if fpcr & FPCR_AH != 0 && fp_is_nan_bits((esize / 8) as usize, b) {
        b
    } else {
        fp_neg_bits(b, esize)
    }
}

pub(crate) fn fp_abs_bits_with_fpcr(b: u64, esize: u32, fpcr: u32) -> u64 {
    if fpcr & FPCR_AH != 0 && fp_is_nan_bits((esize / 8) as usize, b) {
        b
    } else {
        b & !(1u64 << (esize - 1))
    }
}

/// FPAdd over a binary16/32/64 element.
pub(crate) fn fp_add_bits(a: u64, b: u64, esize: u32) -> u64 {
    match esize {
        16 => fp16_add(a as u16, b as u16) as u64,
        32 => fp_three_same_f32(FpKind::Add, a as u32, b as u32, 0) as u64,
        _ => fp_three_same_f64(FpKind::Add, a, b, 0),
    }
}

pub(crate) fn fp_add_bits_with_fpcr(a: u64, b: u64, esize: u32, fpcr: u32) -> u64 {
    match esize {
        16 => sve_fp16_binop_with_fpcr(FpKind::Add, a as u16, b as u16, fpcr) as u64,
        32 => fp_three_same_f32_with_fpcr(FpKind::Add, a as u32, b as u32, 0, fpcr) as u64,
        _ => fp_three_same_f64_with_fpcr(FpKind::Add, a, b, 0, fpcr),
    }
}

/// FPMulAdd (fused): `acc + x*y` over a binary16/32/64 element.
pub(crate) fn fp_muladd_bits(acc: u64, x: u64, y: u64, esize: u32) -> u64 {
    match esize {
        16 => fp16_mla(acc as u16, x as u16, y as u16) as u64,
        32 => fp_three_same_f32(FpKind::Mla, x as u32, y as u32, acc as u32) as u64,
        _ => fp_three_same_f64(FpKind::Mla, x, y, acc),
    }
}

pub(crate) fn fp_fma_cancelled_zero_rounds_negative(
    acc: u64,
    x: u64,
    y: u64,
    esize: u32,
    fpcr: u32,
) -> bool {
    if (fpcr >> 22) & 0x3 != 2 {
        return false;
    }
    let bytes = (esize / 8) as usize;
    if fp_is_zero_bits(bytes, acc) || fp_is_zero_bits(bytes, x) || fp_is_zero_bits(bytes, y) {
        return false;
    }
    let sign_bit = 1u64 << (esize - 1);
    let acc_negative = (acc & sign_bit) != 0;
    let product_negative = ((x ^ y) & sign_bit) != 0;
    acc_negative != product_negative
}

pub(crate) fn fp_addsub_cancelled_zero_rounds_negative(
    a: u64,
    b: u64,
    sub: bool,
    esize: u32,
    fpcr: u32,
) -> bool {
    if (fpcr >> 22) & 0x3 != 2 {
        return false;
    }
    let sign_bit = 1u64 << (esize - 1);
    let a_negative = (a & sign_bit) != 0;
    let b_negative = ((b & sign_bit) != 0) ^ sub;
    a_negative != b_negative
}

pub(crate) fn fp_muladd_f32_with_fpcr(acc: u32, x: u32, y: u32, fpcr: u32) -> u32 {
    let (acc, x, y) = if fpcr & (FPCR_FIZ | FPCR_FZ) != 0 {
        (
            fp32_flush_input_with_fpcr(acc, fpcr),
            fp32_flush_input_with_fpcr(x, fpcr),
            fp32_flush_input_with_fpcr(y, fpcr),
        )
    } else {
        (acc, x, y)
    };
    let flush_output = |r| fp32_flush_output_with_fpcr(r, fpcr);
    if fpcr & FPCR_AH != 0 {
        if let Some(n) = fp32_ah_nan3(acc, x, y) {
            return flush_output(n);
        }
    }
    let nearest = fp_three_same_f32(FpKind::Mla, x, y, acc);
    let nearest =
        if fpcr & FPCR_AH != 0 && fp_invalid_fma_default_nan(4, acc as u64, x as u64, y as u64) {
            fp_ah_invalid_default_nan(4, nearest as u64, fpcr) as u32
        } else {
            nearest
        };
    if (fpcr >> 22) & 0x3 == 0 {
        return flush_output(nearest);
    }
    let xf = f32::from_bits(x);
    let yf = f32::from_bits(y);
    let af = f32::from_bits(acc);
    if !xf.is_finite() || !yf.is_finite() || !af.is_finite() {
        return flush_output(nearest);
    }
    let exact = xf as f64 * yf as f64 + af as f64;
    if exact == 0.0
        && fp_fma_cancelled_zero_rounds_negative(acc as u64, x as u64, y as u64, 32, fpcr)
    {
        return flush_output(0x8000_0000);
    }
    flush_output(f64_to_f32_bits_with_fpcr(exact, fpcr))
}

pub(crate) fn fp_muladd_f64_with_fpcr(acc: u64, x: u64, y: u64, fpcr: u32) -> u64 {
    let (acc, x, y) = if fpcr & (FPCR_FIZ | FPCR_FZ) != 0 {
        (
            fp64_flush_input_with_fpcr(acc, fpcr),
            fp64_flush_input_with_fpcr(x, fpcr),
            fp64_flush_input_with_fpcr(y, fpcr),
        )
    } else {
        (acc, x, y)
    };
    let flush_output = |r| fp64_flush_output_with_fpcr(r, fpcr);
    if fpcr & FPCR_AH != 0 {
        if let Some(n) = fp64_ah_nan3(acc, x, y) {
            return flush_output(n);
        }
    }
    let nearest = fp_three_same_f64(FpKind::Mla, x, y, acc);
    let nearest = if fpcr & FPCR_AH != 0 && fp_invalid_fma_default_nan(8, acc, x, y) {
        fp_ah_invalid_default_nan(8, nearest, fpcr)
    } else {
        nearest
    };
    if (fpcr >> 22) & 0x3 == 0 {
        return flush_output(nearest);
    }
    let Some((mx, ex)) = fp64_signed_mant_exp(x) else {
        return flush_output(nearest);
    };
    let Some((my, ey)) = fp64_signed_mant_exp(y) else {
        return flush_output(nearest);
    };
    let Some((ma, ea)) = fp64_signed_mant_exp(acc) else {
        return flush_output(nearest);
    };
    let Some(product) = mx.checked_mul(my) else {
        return flush_output(nearest);
    };
    let terms = [(product, ex + ey), (ma, ea)];
    let Some((cmp, exact_negative)) = fp64_exact_cmp_to_nearest(&terms, nearest) else {
        return flush_output(nearest);
    };
    if cmp == std::cmp::Ordering::Equal
        && fp64_is_zero(nearest)
        && fp_fma_cancelled_zero_rounds_negative(acc, x, y, 64, fpcr)
    {
        return flush_output(0x8000_0000_0000_0000);
    }
    flush_output(fp64_adjust_nearest_with_fpcr(
        nearest,
        cmp,
        exact_negative,
        fpcr,
    ))
}

pub(crate) fn fp_muladd_bits_with_fpcr(acc: u64, x: u64, y: u64, esize: u32, fpcr: u32) -> u64 {
    let bytes = esize as usize / 8;
    if let Some(result) = controlled_arithmetic(bytes, FpKind::Mla, [x, y, acc], fpcr) {
        return result;
    }
    let result = match esize {
        16 => fp16_mla_with_fpcr(acc as u16, x as u16, y as u16, fpcr) as u64,
        32 => fp_muladd_f32_with_fpcr(acc as u32, x as u32, y as u32, fpcr) as u64,
        _ => fp_muladd_f64_with_fpcr(acc, x, y, fpcr),
    };
    fp_default_nan_with_fpcr(bytes, result, fpcr)
}

pub(crate) fn fp_fcmla_muladd_bits_with_fpcr(
    acc: u64,
    x: u64,
    y: u64,
    esize: u32,
    fpcr: u32,
) -> u64 {
    if fpcr & FPCR_AH != 0 {
        let nan = match esize {
            16 => fp16_ah_nan3(x as u16, y as u16, acc as u16).map(|n| n as u64),
            32 => fp32_ah_nan3(x as u32, y as u32, acc as u32).map(|n| n as u64),
            _ => fp64_ah_nan3(x, y, acc),
        };
        if let Some(nan) = nan {
            return fp_default_nan_with_fpcr(esize as usize / 8, nan, fpcr);
        }
    }
    fp_muladd_bits_with_fpcr(acc, x, y, esize, fpcr)
}

pub(crate) fn fp_ah_maxnm_pairwise_nan(esize: usize, x: u64, y: u64) -> Option<u64> {
    let x_nan = fp_is_nan_bits(esize, x);
    let y_nan = fp_is_nan_bits(esize, y);
    match (x_nan, y_nan) {
        (true, false) => Some(y),
        (false, true) => Some(x),
        (true, true) => {
            if !fp_is_snan_bits(esize, x) {
                Some(x)
            } else if !fp_is_snan_bits(esize, y) {
                Some(y)
            } else {
                Some(x)
            }
        }
        _ => None,
    }
}

pub(crate) fn fp_pairwise_reduce_status_with_fpcr(
    esize: usize,
    kind: FpKind,
    a: u64,
    b: u64,
    result: u64,
    fpcr: u32,
) -> u32 {
    if fpcr & FPCR_AH != 0
        && matches!(
            kind,
            FpKind::Max | FpKind::Maxp | FpKind::Min | FpKind::Minp
        )
        && (fp_is_nan_bits(esize, a) || fp_is_nan_bits(esize, b))
    {
        return FPSR_IOC;
    }
    if fpcr & FPCR_AH != 0
        && matches!(
            kind,
            FpKind::MaxNm | FpKind::MaxNmp | FpKind::MinNm | FpKind::MinNmp
        )
        && (fp_is_nan_bits(esize, a) || fp_is_nan_bits(esize, b))
    {
        let status = fp_status_binop(esize, kind, a, b, result);
        let input_status = fp_fz_input_status(esize, a, fpcr) | fp_fz_input_status(esize, b, fpcr);
        return fp_status_merge_input_status(status, input_status, fpcr);
    }
    fp_status_binop_with_fpcr(esize, kind, a, b, result, fpcr)
}
