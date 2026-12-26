use super::*;
use crate::aarch64::cpu::AArch64Cpu;

pub(crate) fn fp16_to_f64(h: u16) -> f64 {
    AArch64Cpu::fp16_to_f32(h) as f64
}

#[inline]
pub(crate) fn fp16_is_nan(h: u16) -> bool {
    (h & 0x7C00) == 0x7C00 && (h & 0x03FF) != 0
}

#[inline]
pub(crate) fn fp16_is_snan(h: u16) -> bool {
    fp16_is_nan(h) && (h & 0x0200) == 0
}

#[inline]
pub(crate) fn fp16_is_inf(h: u16) -> bool {
    (h & 0x7FFF) == 0x7C00
}

#[inline]
pub(crate) fn fp16_is_zero(h: u16) -> bool {
    (h & 0x7FFF) == 0
}

/// FPProcessNaNs over two operands (DN=0): propagate a NaN if present,
/// quieting signaling NaNs and giving them priority. Returns None if neither
/// operand is a NaN.
pub(crate) fn fp16_nan2(a: u16, b: u16) -> Option<u16> {
    let a_nan = fp16_is_nan(a);
    let b_nan = fp16_is_nan(b);
    if a_nan && (a & 0x0200) == 0 {
        Some(a | 0x0200)
    } else if b_nan && (b & 0x0200) == 0 {
        Some(b | 0x0200)
    } else if a_nan {
        Some(a)
    } else if b_nan {
        Some(b)
    } else {
        None
    }
}

pub(crate) fn fp16_ah_nan2(a: u16, b: u16) -> Option<u16> {
    if fp16_is_nan(a) {
        Some(if (a & 0x0200) == 0 { a | 0x0200 } else { a })
    } else if fp16_is_nan(b) {
        Some(if (b & 0x0200) == 0 { b | 0x0200 } else { b })
    } else {
        None
    }
}

/// FPProcessNaNs over three operands (for the fused multiply-add forms).
pub(crate) fn fp16_nan3(a: u16, b: u16, c: u16) -> Option<u16> {
    for &x in &[a, b, c] {
        if fp16_is_nan(x) && (x & 0x0200) == 0 {
            return Some(x | 0x0200);
        }
    }
    for &x in &[a, b, c] {
        if fp16_is_nan(x) {
            return Some(x);
        }
    }
    None
}

pub(crate) fn fp16_ah_nan3(a: u16, b: u16, c: u16) -> Option<u16> {
    for &x in &[a, b, c] {
        if fp16_is_nan(x) {
            return Some(if (x & 0x0200) == 0 { x | 0x0200 } else { x });
        }
    }
    None
}

/// Round `v / 2^shift` to nearest, ties to even.
pub(crate) fn round_shift_u64(v: u64, shift: u32) -> u64 {
    if shift == 0 {
        return v;
    }
    if shift >= 64 {
        return 0;
    }
    let result = v >> shift;
    let rem = v & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    if rem > half || (rem == half && (result & 1) == 1) {
        result + 1
    } else {
        result
    }
}

/// Round an f64 to IEEE binary16 (round-to-nearest even, no flush-to-zero).
/// A NaN input maps to the default binary16 NaN; callers that must preserve an
/// operand NaN handle propagation before calling this.
pub(crate) fn fp16_round(x: f64) -> u16 {
    if x.is_nan() {
        return 0x7E00;
    }
    let sign: u16 = if x.is_sign_negative() { 0x8000 } else { 0 };
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    if a.is_infinite() || a >= 65520.0 {
        // 65520 is the round-to-nearest overflow threshold (halfway to 2^16).
        return sign | 0x7C00;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023; // `a` is a normal f64 here
    let mant52 = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp < -14 {
        // Subnormal binary16 (or rounding up into the smallest normal).
        let sig = (1u64 << 52) | mant52; // 1.mant52 scaled by 2^52
        let shift = (28 - exp) as u32; // value * 2^24 == sig >> (28 - exp)
        let m = round_shift_u64(sig, shift);
        if m >= 1024 {
            return sign | (1 << 10) | ((m as u16) & 0x3FF);
        }
        return sign | (m as u16 & 0x3FF);
    }
    let e16 = (exp + 15) as u16; // biased binary16 exponent in [1, 30]
    let m = round_shift_u64(mant52, 42); // round the 52-bit fraction to 10 bits
    if m >= 1024 {
        let e2 = e16 + 1;
        if e2 >= 0x1F {
            return sign | 0x7C00;
        }
        return sign | (e2 << 10);
    }
    sign | (e16 << 10) | (m as u16 & 0x3FF)
}

pub(crate) fn fp16_add(a: u16, b: u16) -> u16 {
    if let Some(n) = fp16_nan2(a, b) {
        return n;
    }
    fp16_round(fp16_to_f64(a) + fp16_to_f64(b))
}

pub(crate) fn fp16_sub(a: u16, b: u16) -> u16 {
    if let Some(n) = fp16_nan2(a, b) {
        return n;
    }
    fp16_round(fp16_to_f64(a) - fp16_to_f64(b))
}

pub(crate) fn fp16_mul(a: u16, b: u16) -> u16 {
    if let Some(n) = fp16_nan2(a, b) {
        return n;
    }
    fp16_round(fp16_to_f64(a) * fp16_to_f64(b))
}

pub(crate) fn fp16_div(a: u16, b: u16) -> u16 {
    if let Some(n) = fp16_nan2(a, b) {
        return n;
    }
    fp16_round(fp16_to_f64(a) / fp16_to_f64(b))
}

pub(crate) fn fp16_mulx(a: u16, b: u16) -> u16 {
    if let Some(n) = fp16_nan2(a, b) {
        return n;
    }
    if (fp16_is_zero(a) && fp16_is_inf(b)) || (fp16_is_inf(a) && fp16_is_zero(b)) {
        let sign = ((a >> 15) ^ (b >> 15)) & 1;
        return (sign << 15) | 0x4000; // ±2.0
    }
    fp16_round(fp16_to_f64(a) * fp16_to_f64(b))
}

pub(crate) fn fp16_max_min(a: u16, b: u16, is_min: bool) -> u16 {
    if let Some(n) = fp16_nan2(a, b) {
        return n;
    }
    let x = fp16_to_f64(a);
    let y = fp16_to_f64(b);
    if x == 0.0 && y == 0.0 {
        // Both zero: FMAX prefers +0, FMIN prefers -0.
        let s = if is_min {
            ((a | b) >> 15) & 1
        } else {
            ((a & b) >> 15) & 1
        };
        return s << 15;
    }
    let pick_a = if is_min { x < y } else { x > y };
    let pick_b = if is_min { y < x } else { y > x };
    if pick_a {
        a
    } else if pick_b {
        b
    } else {
        a
    }
}

pub(crate) fn fp16_max(a: u16, b: u16) -> u16 {
    fp16_max_min(a, b, false)
}

pub(crate) fn fp16_min(a: u16, b: u16) -> u16 {
    fp16_max_min(a, b, true)
}

pub(crate) fn fp16_maxnum_minnum(a: u16, b: u16, is_min: bool) -> u16 {
    // ARM FPMaxNum/FPMinNum (mirrors the verified fp_three_same_f32 path): a
    // signalling NaN propagates quieted; otherwise a lone quiet NaN loses to the
    // numeric operand, and two quiet NaNs return the first.
    let snan = |v: u16| (v & 0x7C00) == 0x7C00 && (v & 0x3FF) != 0 && (v & 0x0200) == 0;
    if snan(a) {
        return a | 0x0200;
    }
    if snan(b) {
        return b | 0x0200;
    }
    let aq = fp16_is_nan(a);
    let bq = fp16_is_nan(b);
    if aq && bq {
        return a;
    }
    if aq {
        return b;
    }
    if bq {
        return a;
    }
    fp16_max_min(a, b, is_min)
}

pub(crate) fn fp16_maxnm(a: u16, b: u16) -> u16 {
    fp16_maxnum_minnum(a, b, false)
}

pub(crate) fn fp16_minnm(a: u16, b: u16) -> u16 {
    fp16_maxnum_minnum(a, b, true)
}

pub(crate) fn fp16_abd(a: u16, b: u16) -> u16 {
    fp16_sub(a, b) & 0x7FFF
}

pub(crate) fn fp16_recps(a: u16, b: u16) -> u16 {
    // FPRecipStepFused negates op1 first, flipping the propagated NaN sign.
    if let Some(n) = fp16_nan2(a ^ 0x8000, b) {
        return n;
    }
    if (fp16_is_zero(a) && fp16_is_inf(b)) || (fp16_is_inf(a) && fp16_is_zero(b)) {
        return 0x4000; // 2.0
    }
    fp16_round(2.0 - fp16_to_f64(a) * fp16_to_f64(b))
}

pub(crate) fn fp16_recps_with_fpcr(a: u16, b: u16, fpcr: u32) -> u16 {
    fp16_step_with_fpcr(false, a, b, fpcr)
}

/// `FRECPS`, or `FRSQRTS` with `rsqrt`, under the controls of `fpcr`.
fn fp16_step_with_fpcr(rsqrt: bool, a: u16, b: u16, fpcr: u32) -> u16 {
    let a = fp16_flush_input_with_fpcr(a, fpcr);
    let b = fp16_flush_input_with_fpcr(b, fpcr);
    let operand_nan = if fpcr & FPCR_AH != 0 {
        fp16_ah_nan2(a, b)
    } else {
        fp16_nan2(a ^ 0x8000, b)
    };
    if let Some(nan) = operand_nan {
        return fp_default_nan_with_fpcr(2, nan.into(), fpcr) as u16;
    }
    if (fpcr >> 22) & 0x3 == 0 || fp16_is_inf(a) || fp16_is_inf(b) {
        return if rsqrt {
            fp16_rsqrts(a, b)
        } else {
            fp16_recps(a, b)
        };
    }
    fp_narrow_step(2, rsqrt, a.into(), b.into(), fpcr) as u16
}

pub(crate) fn fp16_rsqrts(a: u16, b: u16) -> u16 {
    if let Some(n) = fp16_nan2(a ^ 0x8000, b) {
        return n;
    }
    if (fp16_is_zero(a) && fp16_is_inf(b)) || (fp16_is_inf(a) && fp16_is_zero(b)) {
        return 0x3E00; // 1.5
    }
    fp16_round((3.0 - fp16_to_f64(a) * fp16_to_f64(b)) / 2.0)
}

pub(crate) fn fp16_rsqrts_with_fpcr(a: u16, b: u16, fpcr: u32) -> u16 {
    fp16_step_with_fpcr(true, a, b, fpcr)
}

pub(crate) fn fp16_mla(acc: u16, a: u16, b: u16) -> u16 {
    if !fp16_is_snan(acc) && fp_is_invalid_product(2, a.into(), b.into()) {
        return 0x7e00;
    }
    // ARM FPMulAdd processes NaNs in (addend, op1, op2) order.
    if let Some(n) = fp16_nan3(acc, a, b) {
        return n;
    }
    fp16_round(fp16_to_f64(acc) + fp16_to_f64(a) * fp16_to_f64(b))
}

pub(crate) fn fp16_mls(acc: u16, a: u16, b: u16) -> u16 {
    // FMLS = FPMulAdd(acc, FPNeg(a), b): the multiplicand is negated BEFORE NaN
    // processing, so a propagated NaN from `a` carries the flipped sign.
    fp16_mla(acc, a ^ 0x8000, b)
}

/// FP16 comparisons returning an all-ones (true) / all-zeros (false) lane.
/// `kind`: 0=EQ, 1=GE, 2=GT, 3=ACGE (abs), 4=ACGT (abs).
pub(crate) fn fp16_cmp(a: u16, b: u16, kind: u8) -> u16 {
    if fp16_is_nan(a) || fp16_is_nan(b) {
        return 0; // unordered compares are false
    }
    let x = fp16_to_f64(a);
    let y = fp16_to_f64(b);
    let r = match kind {
        0 => x == y,
        1 => x >= y,
        2 => x > y,
        3 => x.abs() >= y.abs(),
        _ => x.abs() > y.abs(),
    };
    if r { 0xFFFF } else { 0 }
}

pub(crate) fn fp16_cmp_with_fpcr(a: u16, b: u16, kind: u8, fpcr: u32) -> u16 {
    fp16_cmp(
        fp16_flush_input_with_fpcr(a, fpcr),
        fp16_flush_input_with_fpcr(b, fpcr),
        kind,
    )
}

/// FP16 comparison against zero (two-reg-misc forms).
/// `kind`: 0=GT, 1=GE, 2=EQ, 3=LE, 4=LT.
pub(crate) fn fp16_cmp0(a: u16, kind: u8) -> u16 {
    if fp16_is_nan(a) {
        return 0;
    }
    let x = fp16_to_f64(a);
    let r = match kind {
        0 => x > 0.0,
        1 => x >= 0.0,
        2 => x == 0.0,
        3 => x <= 0.0,
        _ => x < 0.0,
    };
    if r { 0xFFFF } else { 0 }
}

pub(crate) fn fp16_cmp0_with_fpcr(a: u16, kind: u8, fpcr: u32) -> u16 {
    fp16_cmp0(fp16_flush_input_with_fpcr(a, fpcr), kind)
}

/// FP16 square root (provably correctly rounded via f64: 53 >= 2*11+2).
pub(crate) fn fp16_sqrt(a: u16) -> u16 {
    if fp16_is_nan(a) {
        return a | 0x0200;
    }
    fp16_round(fp16_to_f64(a).sqrt())
}

pub(crate) fn fp16_sqrt_with_fpcr(a: u16, fpcr: u32) -> u16 {
    let a = fp16_flush_input_with_fpcr(a, fpcr);
    let nearest = fp16_sqrt(a);
    if (a & 0x8000) != 0 && !fp16_is_zero(a) && !fp16_is_nan(a) {
        return fp_ah_invalid_default_nan(2, nearest as u64, fpcr) as u16;
    }
    if fp16_is_nan(a) {
        return fp_default_nan_with_fpcr(2, nearest.into(), fpcr) as u16;
    }
    if (fpcr >> 22) & 0x3 == 0 {
        return nearest;
    }
    f64_to_fp16_bits_with_fpcr(fp16_to_f64(a).sqrt(), fpcr)
}

/// FP16 round-to-integral. `mode`: 0=TIEEVEN, 1=NEGINF, 2=POSINF, 3=ZERO,
/// 4=TIEAWAY. The result is an integral binary16 value.
pub(crate) fn fp16_frint(a: u16, mode: u8) -> u16 {
    if fp16_is_nan(a) {
        return a | 0x0200;
    }
    let x = fp16_to_f64(a);
    if x == 0.0 || x.is_infinite() {
        return a; // ±0 and ±inf are returned unchanged
    }
    let r = match mode {
        0 => x.round_ties_even(),
        1 => x.floor(),
        2 => x.ceil(),
        3 => x.trunc(),
        _ => x.round(), // ties away from zero
    };
    // Preserve the sign of a zero result (e.g. round(-0.3) == -0.0).
    if r == 0.0 {
        return (a & 0x8000) | 0;
    }
    fp16_round(r)
}

pub(crate) fn fp16_frint_with_fpcr(a: u16, fpcr: u32) -> u16 {
    let mode = match (fpcr >> 22) & 0x3 {
        0 => 0, // ties to even
        1 => 2, // +inf
        2 => 1, // -inf
        _ => 3, // zero
    };
    fp16_frint_fixed_with_fpcr(a, mode, fpcr)
}

pub(crate) fn fp16_frint_fixed_with_fpcr(a: u16, mode: u8, fpcr: u32) -> u16 {
    let result = fp16_frint(fp16_flush_input_with_fpcr(a, fpcr), mode);
    fp_default_nan_with_fpcr(2, result.into(), fpcr) as u16
}

/// FPRecipEstimate for binary16 without flushing to zero. Ported from the Arm
/// ASL using the shared `recip_estimate` 8-bit core.
pub(crate) fn fp16_recpe(op: u16, fpcr: u32) -> u16 {
    let sign = (op >> 15) as u64 & 1;
    let exp = ((op >> 10) & 0x1F) as i32;
    let frac = (op & 0x3FF) as u64;
    if exp == 0x1F {
        return if frac != 0 {
            fp_default_nan_with_fpcr(2, u64::from(op | 0x0200), fpcr) as u16
        } else {
            (sign << 15) as u16
        };
    }
    if exp == 0 && frac == 0 {
        return ((sign << 15) as u16) | 0x7C00; // zero -> infinity
    }
    if exp == 0 && frac < 256 {
        // |value| < 2^-16: the reciprocal overflows.
        return (sign << 15 | recip_estimate_overflow(0x7C00, sign != 0, fpcr)) as u16;
    }
    let mut fraction: u64 = frac << 42; // operand<9:0> : Zeros(42)
    let mut e = exp;
    if exp == 0 {
        if (fraction >> 51) & 1 == 0 {
            e = -1;
            fraction = (fraction & ((1u64 << 50) - 1)) << 2;
        } else {
            fraction = (fraction & ((1u64 << 51) - 1)) << 1;
        }
    }
    let scaled = 0x100u32 | ((fraction >> 44) & 0xFF) as u32;
    let mut result_exp = 29 - e;
    let estimate = (recip_estimate(scaled) & 0xFF) as u64;
    let mut frac2: u64 = estimate << 44; // estimate<7:0> : Zeros(44)
    if result_exp == 0 {
        frac2 = (1u64 << 51) | (frac2 >> 1);
    } else if result_exp == -1 {
        frac2 = (1u64 << 50) | (frac2 >> 2);
        result_exp = 0;
    }
    ((sign as u16) << 15) | (((result_exp as u16) & 0x1F) << 10) | ((frac2 >> 42) & 0x3FF) as u16
}

/// FPRSqrtEstimate for binary16. Ported from the Arm ASL.
pub(crate) fn fp16_rsqrte(op: u16) -> u16 {
    let sign = (op >> 15) as u64 & 1;
    let exp = ((op >> 10) & 0x1F) as i32;
    let frac = (op & 0x3FF) as u64;
    if exp == 0x1F && frac != 0 {
        return op | 0x0200; // NaN -> quiet
    }
    if exp == 0 && frac == 0 {
        return ((sign << 15) as u16) | 0x7C00; // zero -> +/-inf
    }
    if sign == 1 {
        return 0x7E00; // negative -> default NaN
    }
    if exp == 0x1F {
        return 0; // +inf -> +0
    }
    let mut fraction: u64 = frac << 42;
    let mut e = exp;
    if exp == 0 {
        while (fraction >> 51) & 1 == 0 {
            fraction = (fraction & ((1u64 << 51) - 1)) << 1;
            e -= 1;
        }
        fraction = (fraction & ((1u64 << 51) - 1)) << 1;
    }
    let scaled = if e & 1 == 0 {
        0x100u32 | ((fraction >> 44) & 0xFF) as u32 // '1':fraction<51:44>
    } else {
        0x080u32 | ((fraction >> 45) & 0x7F) as u32 // '01':fraction<51:45>
    };
    let result_exp = (44 - e).div_euclid(2);
    let estimate = (recip_sqrt_estimate(scaled) & 0xFF) as u16;
    (((result_exp as u16) & 0x1F) << 10) | (estimate << 2)
}

pub(crate) fn fp16_rsqrte_with_fpcr(op: u16, fpcr: u32) -> u16 {
    let result = fp16_rsqrte(op);
    if (op & 0x8000) != 0 && !fp16_is_zero(op) && !fp16_is_nan(op) {
        fp_ah_invalid_default_nan(2, result as u64, fpcr) as u16
    } else {
        fp_default_nan_with_fpcr(2, result.into(), fpcr) as u16
    }
}

/// FPRecpX (reciprocal exponent) for binary16, with the NaN handling of `fpcr`.
pub(crate) fn fp16_recpx(op: u16, fpcr: u32) -> u16 {
    if fp16_is_nan(op) {
        return fp_default_nan_with_fpcr(2, u64::from(op | 0x0200), fpcr) as u16;
    }
    let sign = op & 0x8000;
    let exp = (op >> 10) & 0x1F;
    if exp == 0 {
        sign | (30 << 10) // max_exp = Ones(5) - 1
    } else {
        sign | ((!exp & 0x1F) << 10)
    }
}

/// Convert binary16 to a 16-bit integer lane with saturation.
/// `mode`: 0=TIEEVEN, 1=NEGINF, 2=POSINF, 3=ZERO, 4=TIEAWAY.
pub(crate) fn fp16_to_int16(a: u16, signed: bool, mode: u8) -> u16 {
    if fp16_is_nan(a) {
        return 0;
    }
    let x = fp16_to_f64(a);
    let r = match mode {
        0 => x.round_ties_even(),
        1 => x.floor(),
        2 => x.ceil(),
        3 => x.trunc(),
        _ => x.round(),
    };
    if signed {
        if r >= 32767.0 {
            return 32767i16 as u16;
        }
        if r <= -32768.0 {
            return -32768i16 as u16;
        }
        (r as i64 as i16) as u16
    } else {
        if r >= 65535.0 {
            return 0xFFFF;
        }
        if r <= 0.0 {
            return 0;
        }
        r as i64 as u16
    }
}
