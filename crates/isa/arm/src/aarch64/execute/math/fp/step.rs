//! `FRECPS` and `FRSQRTS`: `2 - a * b` and `(3 - a * b) / 2` with one rounding.
//!
//! The functions follow FPRecipStepFused and FPRSqrtStepFused of the Arm ASL for
//! finite operands. The caller handles NaNs and infinities, which do not raise
//! an exception apart from Invalid Operation for a signaling NaN.

use super::*;

/// FPCR.RMode for rounding towards minus infinity.
const ROUND_DOWN: u32 = 2;

fn constant(rsqrt: bool) -> f64 {
    if rsqrt { 3.0 } else { 2.0 }
}

/// The result for operands with at most 24 significant bits, before the
/// rounding to their format. If it has more than 53 significant bits, it is
/// rounded to odd, so that the second rounding sees on which side of a boundary
/// the exact value is.
fn narrow_step(rsqrt: bool, a: f64, b: f64) -> f64 {
    let constant = constant(rsqrt);
    // Exact: 48 significant bits, and an exponent within the range of f64.
    let product = a * b;
    let difference = constant - product;
    // What the subtraction lost, as in Knuth's TwoSum.
    let subtracted = difference - constant;
    let lost = (constant - (difference - subtracted)) - (product + subtracted);
    let bits = difference.to_bits();
    let rounded = if lost == 0.0 || bits & 1 != 0 {
        difference
    } else if (lost > 0.0) == (difference > 0.0) {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    };
    if rsqrt { rounded * 0.5 } else { rounded }
}

/// The result for finite operands of `esize` bytes, 2 or 4, with the rounding
/// mode of `fpcr`.
pub(crate) fn fp_narrow_step(esize: usize, rsqrt: bool, a: u64, b: u64, fpcr: u32) -> u64 {
    let exact = narrow_step(rsqrt, sve_fp_to_f64(esize, a), sve_fp_to_f64(esize, b));
    let exact = if exact == 0.0 {
        exact_zero(fpcr)
    } else {
        exact
    };
    if esize == 2 {
        f64_to_fp16_bits_with_fpcr(exact, fpcr).into()
    } else {
        f64_to_f32_bits_with_fpcr(exact, fpcr).into()
    }
}

/// The zero that a difference of equal numbers gives.
fn exact_zero(fpcr: u32) -> f64 {
    if fpcr >> 22 & 3 == ROUND_DOWN {
        -0.0
    } else {
        0.0
    }
}

/// The result for finite f64 operands, rounded to nearest.
pub(crate) fn fp64_step(rsqrt: bool, a: f64, b: f64) -> f64 {
    const FAR_FROM_OVERFLOW: f64 = f64::from_bits(0x7e70_0000_0000_0000); // 2^1000
    if !rsqrt {
        return (-a).mul_add(b, 2.0);
    }
    if (a * b).abs() < FAR_FROM_OVERFLOW {
        // Halving is exact, because the difference is zero or at least 2^-105.
        return (-a).mul_add(b, 3.0) * 0.5;
    }
    // The product may be too large where its half is not. Its larger factor is at
    // least 2^500, so halving that is exact.
    let (large, other) = if a.abs() > b.abs() { (a, b) } else { (b, a) };
    (-(large * 0.5)).mul_add(other, 1.5)
}

/// The result for finite f64 operands with the rounding mode of `fpcr`.
pub(crate) fn fp64_step_with_fpcr(rsqrt: bool, a: u64, b: u64, fpcr: u32) -> u64 {
    let nearest = fp64_step(rsqrt, f64::from_bits(a), f64::from_bits(b)).to_bits();
    let Some((comparison, negative)) = fp64_exact_cmp_to_nearest(&wide_terms(rsqrt, a, b), nearest)
    else {
        return nearest;
    };
    if fp64_is_zero(nearest) {
        return exact_zero(fpcr).to_bits();
    }
    fp64_adjust_nearest_with_fpcr(nearest, comparison, negative, fpcr)
}

/// The exact result for finite f64 operands as a sum of `mantissa * 2^exponent`.
fn wide_terms(rsqrt: bool, a: u64, b: u64) -> [(i128, i32); 2] {
    let parts = |bits| fp64_signed_mant_exp(bits).unwrap_or((0, 0));
    let halved = i32::from(rsqrt);
    let ((ma, ea), (mb, eb)) = (parts(a), parts(b));
    let constant = constant(rsqrt) as i128;
    // Two factors of 53 bits.
    [(constant, -halved), (-(ma * mb), ea + eb - halved)]
}

/// The cumulative exceptions of the operation with these operands and `result`.
pub(crate) fn fp_status_recps_rsqrts(
    esize: usize,
    rsqrt: bool,
    a: u64,
    b: u64,
    result: u64,
) -> u32 {
    if fp_is_snan_bits(esize, a) || fp_is_snan_bits(esize, b) {
        return FPSR_IOC;
    }
    if !fp_is_finite_bits(esize, a) || !fp_is_finite_bits(esize, b) {
        return 0;
    }
    if esize != 8 {
        let exact = narrow_step(rsqrt, sve_fp_to_f64(esize, a), sve_fp_to_f64(esize, b));
        return fp_status_from_exact_f64(esize, exact, result);
    }
    // The result cannot be tiny.
    let terms = wide_terms(rsqrt, a, b);
    let compare_with = |mantissa: i128| {
        // The exact result against mantissa * 2^1024.
        scaled_i128_terms_sign(&[terms[0], terms[1], (-mantissa, 1024)])
    };
    if fp64_is_inf(result) || compare_with(1).is_ge() || compare_with(-1).is_le() {
        return FPSR_OFC | FPSR_IXC;
    }
    match fp64_exact_cmp_to_nearest(&terms, result) {
        Some((std::cmp::Ordering::Equal, _)) => 0,
        _ => FPSR_IXC,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROUND_UP: u32 = 1 << 22;
    const ROUND_MINUS: u32 = 2 << 22;
    const ROUND_ZERO: u32 = 3 << 22;

    fn single(rsqrt: bool, a: f32, b: f32, fpcr: u32) -> (f32, u32) {
        let (a, b) = (a.to_bits().into(), b.to_bits().into());
        let result = fp_narrow_step(4, rsqrt, a, b, fpcr);
        let status = fp_status_recps_rsqrts(4, rsqrt, a, b, result);
        (f32::from_bits(result as u32), status)
    }

    fn double(rsqrt: bool, a: f64, b: f64, fpcr: u32) -> (f64, u32) {
        let (a, b) = (a.to_bits(), b.to_bits());
        let result = fp64_step_with_fpcr(rsqrt, a, b, fpcr);
        let status = fp_status_recps_rsqrts(8, rsqrt, a, b, result);
        (f64::from_bits(result), status)
    }

    #[test]
    fn a_product_that_does_not_reach_the_result_is_inexact() {
        let tiny = f32::from_bits(1);
        let below = f32::from_bits(1.5f32.to_bits() - 1);
        for (fpcr, expected) in [(0, 1.5), (ROUND_UP, 1.5), (ROUND_MINUS, below)] {
            assert_eq!(single(true, tiny, tiny, fpcr), (expected, FPSR_IXC));
        }
        let below = f64::from_bits(2.0f64.to_bits() - 1);
        let tiny = f64::from_bits(1);
        for (fpcr, expected) in [(0, 2.0), (ROUND_UP, 2.0), (ROUND_ZERO, below)] {
            assert_eq!(double(false, tiny, tiny, fpcr), (expected, FPSR_IXC));
        }
    }

    #[test]
    fn exact_results_raise_nothing_and_zero_has_the_sign_of_the_rounding_mode() {
        for (fpcr, negative) in [(0, false), (ROUND_UP, false), (ROUND_MINUS, true)] {
            for (value, status) in [single(false, 1.0, 2.0, fpcr), single(true, 1.5, 2.0, fpcr)] {
                assert_eq!((value, status), (0.0, 0));
                assert_eq!(value.is_sign_negative(), negative);
            }
            for (value, status) in [double(false, 1.0, 2.0, fpcr), double(true, 1.5, 2.0, fpcr)] {
                assert_eq!((value, status), (0.0, 0));
                assert_eq!(value.is_sign_negative(), negative);
            }
        }
        assert_eq!(single(true, 1.0, 1.0, 0), (1.0, 0));
        assert_eq!(double(true, 1.0, 1.0, 0), (1.0, 0));
    }

    #[test]
    fn the_halved_result_overflows_later_than_the_product() {
        let overflow = FPSR_OFC | FPSR_IXC;
        // 1.5 * 2^128 and its half.
        let (a, b) = (2.0f32.powi(100), 1.5 * 2.0f32.powi(28));
        let half = -(1.5 * 2.0f32.powi(127));
        assert_eq!(single(true, a, b, 0), (half, FPSR_IXC));
        assert_eq!(single(false, a, b, 0), (f32::NEG_INFINITY, overflow));
        assert_eq!(single(false, a, b, ROUND_ZERO), (f32::MIN, overflow));

        let (a, b) = (2.0f64.powi(1000), 1.5 * 2.0f64.powi(24));
        let half = -(1.5 * 2.0f64.powi(1023));
        assert_eq!(double(true, a, b, 0), (half, FPSR_IXC));
        assert_eq!(double(false, a, b, 0), (f64::NEG_INFINITY, overflow));
        assert_eq!(double(false, a, b, ROUND_ZERO), (f64::MIN, overflow));
        assert_eq!(double(false, -a, b, ROUND_MINUS), (f64::MAX, overflow));
    }
}
