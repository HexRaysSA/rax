use super::*;

#[inline]
pub(crate) fn is_nan32(x: u32) -> bool {
    x & 0x7F80_0000 == 0x7F80_0000 && x & 0x007F_FFFF != 0
}

#[inline]
pub(crate) fn is_snan32(x: u32) -> bool {
    is_nan32(x) && x & 0x0040_0000 == 0
}

#[inline]
pub(crate) fn is_nan64(x: u64) -> bool {
    x & 0x7FF0_0000_0000_0000 == 0x7FF0_0000_0000_0000 && x & 0x000F_FFFF_FFFF_FFFF != 0
}

#[inline]
pub(crate) fn is_snan64(x: u64) -> bool {
    is_nan64(x) && x & 0x0008_0000_0000_0000 == 0
}

#[inline]
pub(crate) fn fp32_abs(x: u32) -> u32 {
    x & 0x7fff_ffff
}

#[inline]
pub(crate) fn fp64_abs(x: u64) -> u64 {
    x & 0x7fff_ffff_ffff_ffff
}

#[inline]
pub(crate) fn fp32_is_zero(x: u32) -> bool {
    fp32_abs(x) == 0
}

#[inline]
pub(crate) fn fp64_is_zero(x: u64) -> bool {
    fp64_abs(x) == 0
}

#[inline]
pub(crate) fn fp32_is_inf(x: u32) -> bool {
    fp32_abs(x) == 0x7f80_0000
}

#[inline]
pub(crate) fn fp64_is_inf(x: u64) -> bool {
    fp64_abs(x) == 0x7ff0_0000_0000_0000
}

#[inline]
pub(crate) fn fp32_is_finite(x: u32) -> bool {
    fp32_abs(x) < 0x7f80_0000
}

#[inline]
pub(crate) fn fp64_is_finite(x: u64) -> bool {
    fp64_abs(x) < 0x7ff0_0000_0000_0000
}

#[inline]
pub(crate) fn fp32_is_tiny(x: u32) -> bool {
    let a = fp32_abs(x);
    a != 0 && a < 0x0080_0000
}

#[inline]
pub(crate) fn fp64_is_tiny(x: u64) -> bool {
    let a = fp64_abs(x);
    a != 0 && a < 0x0010_0000_0000_0000
}

#[inline]
pub(crate) fn fp16_flush_input_with_fpcr(x: u16, fpcr: u32) -> u16 {
    if fpcr & FPCR_FZ16 != 0 && fp16_is_tiny(x) {
        x & 0x8000
    } else {
        x
    }
}

#[inline]
pub(crate) fn fp16_flush_output_with_fpcr(x: u16, fpcr: u32) -> u16 {
    if fpcr & FPCR_FZ16 != 0 && fp16_is_tiny(x) {
        x & 0x8000
    } else {
        x
    }
}

#[inline]
pub(crate) fn fp16_flush_output_status_with_fpcr(raw: u16, status: u32, fpcr: u32) -> (u16, u32) {
    let flushed = fp16_flush_output_with_fpcr(raw, fpcr);
    if flushed != raw {
        (flushed, (status & !FPSR_IXC) | FPSR_UFC)
    } else {
        (raw, status)
    }
}

/// Whether denormal operands of single and double precision are zeros. With AH, FZ
/// flushes only results.
#[inline]
fn fp_flushes_operands(fpcr: u32) -> bool {
    fpcr & FPCR_FIZ != 0 || fpcr & (FPCR_FZ | FPCR_AH) == FPCR_FZ
}

#[inline]
pub(crate) fn fp32_flush_input_with_fpcr(x: u32, fpcr: u32) -> u32 {
    if fp_flushes_operands(fpcr) && fp32_is_tiny(x) {
        x & 0x8000_0000
    } else {
        x
    }
}

#[inline]
pub(crate) fn fp64_flush_input_with_fpcr(x: u64, fpcr: u32) -> u64 {
    if fp_flushes_operands(fpcr) && fp64_is_tiny(x) {
        x & 0x8000_0000_0000_0000
    } else {
        x
    }
}

#[inline]
pub(crate) fn fp32_flush_output_with_fpcr(x: u32, fpcr: u32) -> u32 {
    if fpcr & FPCR_FZ != 0 && fp32_is_tiny(x) {
        x & 0x8000_0000
    } else {
        x
    }
}

#[inline]
pub(crate) fn fp64_flush_output_with_fpcr(x: u64, fpcr: u32) -> u64 {
    if fpcr & FPCR_FZ != 0 && fp64_is_tiny(x) {
        x & 0x8000_0000_0000_0000
    } else {
        x
    }
}

#[inline]
pub(crate) fn fp_flush_input_bits_with_fpcr(x: u64, esize: u32, fpcr: u32) -> u64 {
    match esize {
        16 => fp16_flush_input_with_fpcr(x as u16, fpcr) as u64,
        32 => fp32_flush_input_with_fpcr(x as u32, fpcr) as u64,
        64 => fp64_flush_input_with_fpcr(x, fpcr),
        _ => x,
    }
}

#[inline]
pub(crate) fn fp_estimate_input_with_fpcr(x: u64, esize: u32, fpcr: u32) -> u64 {
    let x = fp_flush_input_bits_with_fpcr(x, esize, fpcr);
    if fpcr & FPCR_AH == 0 {
        return x;
    }
    match esize {
        32 if fp32_is_tiny(x as u32) => (x as u32 & 0x8000_0000) as u64,
        64 if fp64_is_tiny(x) => x & 0x8000_0000_0000_0000,
        _ => x,
    }
}

/// The reciprocal estimate `x`, or zero if it is denormal and FPRecipEstimate()
/// flushes it. With AH the function works as if FZ was set.
#[inline]
pub(crate) fn fp_flush_estimate_with_fpcr(x: u64, esize: u32, fpcr: u32) -> u64 {
    let fpcr = if fpcr & FPCR_AH != 0 {
        fpcr | FPCR_FZ
    } else {
        fpcr
    };
    match esize {
        32 => fp32_flush_output_with_fpcr(x as u32, fpcr) as u64,
        64 => fp64_flush_output_with_fpcr(x, fpcr),
        _ => x,
    }
}

#[inline]
pub(crate) fn fp_input_flush_enabled(esize: usize, fpcr: u32) -> bool {
    match esize {
        2 => fpcr & FPCR_FZ16 != 0,
        4 | 8 => fp_flushes_operands(fpcr),
        _ => false,
    }
}

#[inline]
pub(crate) fn fp_fz_input_status(esize: usize, x: u64, fpcr: u32) -> u32 {
    // FIZ flushes without a status. An operand that AH does not flush raises the
    // exception too.
    let reports = if fpcr & FPCR_AH != 0 {
        fpcr & FPCR_FIZ == 0
    } else {
        fpcr & FPCR_FZ != 0
    };
    if !reports {
        return 0;
    }
    match esize {
        4 if fp32_is_tiny(x as u32) => FPSR_IDC,
        8 if fp64_is_tiny(x) => FPSR_IDC,
        _ => 0,
    }
}

/// The exceptions of FPRecpX for the operand `raw`. The function has none with AH.
pub(crate) fn fp_recpx_status(esize: usize, raw: u64, fpcr: u32) -> u32 {
    if fpcr & FPCR_AH != 0 {
        0
    } else if fp_is_snan_bits(esize, raw) {
        FPSR_IOC
    } else {
        fp_fz_input_status(esize, raw, fpcr)
    }
}

/// The exceptions of denormal operands of a comparison. With AH a NaN has priority.
pub(crate) fn fp_compare_input_status(esize: usize, a: u64, b: u64, fpcr: u32) -> u32 {
    if fpcr & FPCR_AH != 0 && (fp_is_nan_bits(esize, a) || fp_is_nan_bits(esize, b)) {
        return 0;
    }
    fp_fz_input_status(esize, a, fpcr) | fp_fz_input_status(esize, b, fpcr)
}

#[inline]
pub(crate) fn fp_status_merge_input_status(status: u32, input_status: u32, fpcr: u32) -> u32 {
    if fpcr & FPCR_AH != 0 && status != 0 {
        status
    } else {
        status | input_status
    }
}

#[inline]
pub(crate) fn fp_is_tiny_bits(esize: usize, x: u64) -> bool {
    match esize {
        2 => fp16_is_tiny(x as u16),
        4 => fp32_is_tiny(x as u32),
        _ => fp64_is_tiny(x),
    }
}

pub(crate) fn fp32_top_exp(x: u32) -> Option<i32> {
    let abs = fp32_abs(x);
    if abs == 0 || abs >= 0x7f80_0000 {
        return None;
    }
    let exp = ((abs >> 23) & 0xff) as i32;
    let frac = abs & 0x007f_ffff;
    if exp == 0 {
        Some(frac.ilog2() as i32 - 149)
    } else {
        Some(exp - 127)
    }
}

pub(crate) fn fp32_operand_lost(anchor: u32, lost: u32) -> bool {
    let Some(anchor_exp) = fp32_top_exp(anchor) else {
        return false;
    };
    let Some(lost_exp) = fp32_top_exp(lost) else {
        return false;
    };
    anchor_exp - lost_exp > 24
}

pub(crate) fn fp64_top_exp(x: u64) -> Option<i32> {
    let abs = fp64_abs(x);
    if abs == 0 || abs >= 0x7ff0_0000_0000_0000 {
        return None;
    }
    let exp = ((abs >> 52) & 0x7ff) as i32;
    let frac = abs & 0x000f_ffff_ffff_ffff;
    if exp == 0 {
        Some(frac.ilog2() as i32 - 1074)
    } else {
        Some(exp - 1023)
    }
}

pub(crate) fn fp64_operand_lost(anchor: u64, lost: u64) -> bool {
    let Some(anchor_exp) = fp64_top_exp(anchor) else {
        return false;
    };
    let Some(lost_exp) = fp64_top_exp(lost) else {
        return false;
    };
    anchor_exp - lost_exp > 53
}

pub(crate) fn fp64_mant_exp(bits: u64) -> Option<(u64, i32)> {
    let abs = fp64_abs(bits);
    if abs == 0 || abs >= 0x7ff0_0000_0000_0000 {
        return None;
    }
    let exp = ((abs >> 52) & 0x7ff) as i32;
    let frac = abs & 0x000f_ffff_ffff_ffff;
    if exp == 0 {
        Some((frac, -1074))
    } else {
        Some(((1u64 << 52) | frac, exp - 1075))
    }
}

pub(crate) fn fp64_sqrt_exact(bits: u64) -> bool {
    let Some((mut mant, mut exp)) = fp64_mant_exp(bits) else {
        return true;
    };
    while mant & 1 == 0 {
        mant >>= 1;
        exp += 1;
    }
    if exp & 1 != 0 {
        mant <<= 1;
    }
    is_square_u64(mant)
}

pub(crate) fn fp64_mul_exact_result(a: u64, b: u64, result: u64) -> bool {
    if fp64_is_zero(a) || fp64_is_zero(b) {
        return fp64_is_zero(result);
    }
    let Some((ma, ea)) = fp64_signed_mant_exp(a) else {
        return true;
    };
    let Some((mb, eb)) = fp64_signed_mant_exp(b) else {
        return true;
    };
    let Some((mr, er)) = fp64_signed_mant_exp(result) else {
        return false;
    };
    let Some(product) = ma.checked_mul(mb) else {
        return false;
    };
    let ep = ea + eb;
    let common = ep.min(er);
    let Some(lhs) = shift_i128_checked(product, ep - common) else {
        return false;
    };
    let Some(rhs) = shift_i128_checked(mr, er - common) else {
        return false;
    };
    lhs == rhs
}

pub(crate) fn fp64_signed_mant_exp(bits: u64) -> Option<(i128, i32)> {
    let (mant, exp) = fp64_mant_exp(bits)?;
    let signed = if bits >> 63 != 0 {
        -(mant as i128)
    } else {
        mant as i128
    };
    Some((signed, exp))
}

pub(crate) fn fp64_addsub_exact(a: u64, b: u64, sub: bool) -> bool {
    let Some((ma, ea)) = fp64_signed_mant_exp(a) else {
        return true;
    };
    let Some((mut mb, eb)) = fp64_signed_mant_exp(b) else {
        return true;
    };
    if sub {
        mb = -mb;
    }
    if ma == 0 || mb == 0 {
        return true;
    }
    let common = ea.min(eb);
    let sa = (ea - common) as u32;
    let sb = (eb - common) as u32;
    if sa >= 120 || sb >= 120 {
        return false;
    }
    let sum = (ma << sa) + (mb << sb);
    if sum == 0 {
        return true;
    }
    let mut mag = sum.unsigned_abs();
    let tz = mag.trailing_zeros();
    mag >>= tz;
    let exp = common + tz as i32;
    let sig_bits = 128 - mag.leading_zeros() as i32;
    sig_bits <= 53 || exp + sig_bits <= -1021
}

pub(crate) fn fp64_fma_exact(addend: u64, op1: u64, op2: u64, result: u64) -> bool {
    let Some((ma, ea)) = fp64_signed_mant_exp(addend) else {
        return true;
    };
    let Some((m1, e1)) = fp64_signed_mant_exp(op1) else {
        return true;
    };
    let Some((m2, e2)) = fp64_signed_mant_exp(op2) else {
        return true;
    };
    let Some(mp) = m1.checked_mul(m2) else {
        return false;
    };
    let ep = e1 + e2;
    if fp64_is_zero(result) {
        let common = ea.min(ep);
        let Some(lhs_a) = shift_i128_checked(ma, ea - common) else {
            return false;
        };
        let Some(lhs_p) = shift_i128_checked(mp, ep - common) else {
            return false;
        };
        return lhs_a.checked_add(lhs_p) == Some(0);
    }
    let Some((mr, er)) = fp64_signed_mant_exp(result) else {
        return false;
    };
    let common = ea.min(ep).min(er);
    let Some(lhs_a) = shift_i128_checked(ma, ea - common) else {
        return false;
    };
    let Some(lhs_p) = shift_i128_checked(mp, ep - common) else {
        return false;
    };
    let Some(rhs) = shift_i128_checked(mr, er - common) else {
        return false;
    };
    lhs_a.checked_add(lhs_p) == Some(rhs)
}

pub(crate) fn fp16_abs_bits(x: u16) -> u16 {
    x & 0x7fff
}

pub(crate) fn fp16_is_tiny(x: u16) -> bool {
    let a = fp16_abs_bits(x);
    a != 0 && a < 0x0400
}

pub(crate) fn fp_status_assume_inexact(esize: usize, result: u64) -> u32 {
    let underflow = match esize {
        2 => fp16_is_tiny(result as u16) || fp16_is_zero(result as u16),
        4 => fp32_is_tiny(result as u32) || fp32_is_zero(result as u32),
        _ => fp64_is_tiny(result) || fp64_is_zero(result),
    };
    let overflow = match esize {
        2 => fp16_is_inf(result as u16),
        4 => fp32_is_inf(result as u32),
        _ => fp64_is_inf(result),
    };
    if overflow {
        FPSR_OFC | FPSR_IXC
    } else if underflow {
        FPSR_UFC | FPSR_IXC
    } else {
        FPSR_IXC
    }
}

pub(crate) fn fp_value_eq_bits(esize: usize, a: u64, b: u64) -> bool {
    match esize {
        2 => fp16_to_f64(a as u16) == fp16_to_f64(b as u16),
        4 => f32::from_bits(a as u32) == f32::from_bits(b as u32),
        _ => f64::from_bits(a) == f64::from_bits(b),
    }
}

pub(crate) fn fp_mul_bits_for_status(esize: usize, op1: u64, op2: u64) -> u64 {
    match esize {
        2 => fp16_mul(op1 as u16, op2 as u16) as u64,
        4 => fp_three_same_f32(FpKind::Mul, op1 as u32, op2 as u32, 0) as u64,
        _ => fp_three_same_f64(FpKind::Mul, op1, op2, 0),
    }
}

pub(crate) fn fp_is_snan_bits(esize: usize, x: u64) -> bool {
    match esize {
        2 => fp16_is_snan(x as u16),
        4 => is_snan32(x as u32),
        _ => is_snan64(x),
    }
}

pub(crate) fn fp_is_nan_bits(esize: usize, x: u64) -> bool {
    match esize {
        2 => fp16_is_nan(x as u16),
        4 => is_nan32(x as u32),
        _ => is_nan64(x),
    }
}

pub(crate) fn fp_is_zero_bits(esize: usize, x: u64) -> bool {
    match esize {
        2 => fp16_is_zero(x as u16),
        4 => fp32_is_zero(x as u32),
        _ => fp64_is_zero(x),
    }
}

pub(crate) fn fp_is_inf_bits(esize: usize, x: u64) -> bool {
    match esize {
        2 => fp16_is_inf(x as u16),
        4 => fp32_is_inf(x as u32),
        _ => fp64_is_inf(x),
    }
}

pub(crate) fn fp_is_finite_bits(esize: usize, x: u64) -> bool {
    match esize {
        2 => fp16_abs_bits(x as u16) < 0x7c00,
        4 => fp32_is_finite(x as u32),
        _ => fp64_is_finite(x),
    }
}

pub(crate) fn fp_sign_bit(esize: usize, x: u64) -> u64 {
    x >> (esize * 8 - 1)
}
