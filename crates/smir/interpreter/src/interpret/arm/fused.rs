//! Arm FPMulAdd: unpack three operands, process NaNs, then round exactly once.
//! FPDotAdd rounds a sum of two products in the same way before it adds that.
use super::arithmetic::rounding;
use super::format::ALTERNATE_HANDLING;
use super::{
    ArmFpOperation, FpRoundMode, SmirInterpreter, X86_SIMD_F32, X86_SIMD_F64, X86SimdFinite,
    hr_add_scaled,
};

impl SmirInterpreter {
    pub fn arm_eval_fused(
        accumulator: u64,
        first: u64,
        second: u64,
        double: bool,
        control: u32,
    ) -> (u64, u32) {
        Self::arm_eval_fused_format(
            accumulator,
            first,
            second,
            if double { X86_SIMD_F64 } else { X86_SIMD_F32 },
            control,
        )
    }
    pub fn arm_eval_half_fused(
        accumulator: u16,
        first: u16,
        second: u16,
        control: u32,
    ) -> (u16, u32) {
        let (bits, status) = Self::arm_eval_fused_format(
            u64::from(accumulator),
            u64::from(first),
            u64::from(second),
            super::X86_SIMD_F16,
            super::format::half_control(control),
        );
        (bits as u16, status)
    }
    /// FPDotAdd: `accumulator` plus the sum of two products of numbers in half
    /// precision. `first` and `second` have a factor of each product in their
    /// halves. The sum of the products is rounded once.
    pub fn arm_eval_half_dot(
        accumulator: u32,
        first: u32,
        second: u32,
        control: u32,
    ) -> (u32, u32) {
        let (sum, raised) = Self::arm_eval_half_products(first, second, control);
        let (bits, status) = Self::arm_eval_arithmetic(
            ArmFpOperation::Add,
            u64::from(accumulator),
            sum,
            false,
            control,
        );
        (bits as u32, raised | status)
    }

    /// FPDot in half precision.
    fn arm_eval_half_products(first: u32, second: u32, control: u32) -> (u64, u32) {
        use super::X86_SIMD_F16 as HALF;

        let (half_sign, half_exponent, ..) = Self::x86_simd_fp_masks(HALF);
        let (sign, exponent, ..) = Self::x86_simd_fp_masks(X86_SIMD_F32);
        let halves = |pair: u32| [pair & 0xffff, pair >> 16].map(u64::from);
        let [[mut a1, mut b1], [mut a2, mut b2]] = [first, second].map(halves);
        let half_control = super::format::half_control(control);
        Self::arm_flush_operands([&mut a1, &mut b1, &mut a2, &mut b2], HALF, half_control);

        // FPProcessNaNs4, which AH does not change
        let operands = [a1, b1, a2, b2];
        let signaling = |raw: &&u64| Self::x86_simd_fp_is_snan(**raw, HALF);
        let is_nan = |raw: &&u64| Self::x86_simd_fp_is_nan(**raw, HALF);
        let nan = operands.iter().find(signaling);
        if let Some(&nan) = nan.or_else(|| operands.iter().find(is_nan)) {
            return Self::arm_eval_precision_conversion_formats(
                nan,
                HALF,
                X86_SIMD_F32,
                half_control,
            );
        }

        let mode = rounding(control);
        let is_infinite = |raw: u64| raw & !half_sign == half_exponent;
        let is_zero = |raw: u64| raw & !half_sign == 0;
        let is_invalid = |x, y| is_infinite(x) && is_zero(y) || is_zero(x) && is_infinite(y);
        let [a_infinite, b_infinite] =
            [(a1, a2), (b1, b2)].map(|(x, y)| is_infinite(x) || is_infinite(y));
        let [a, b] = [(a1, a2), (b1, b2)].map(|(x, y)| {
            let [x, y] = [x, y].map(|raw| Self::x86_simd_fp_decode(raw, HALF));
            X86SimdFinite {
                negative: x.negative != y.negative,
                significand: x.significand * y.significand,
                exponent: x.exponent + y.exponent,
            }
        });
        let opposite = a.negative != b.negative;
        if is_invalid(a1, a2) || is_invalid(b1, b2) || a_infinite && b_infinite && opposite {
            return (Self::arm_default_nan(X86_SIMD_F32, control), 1);
        }
        let signed = |negative: bool| if negative { sign } else { 0 };
        if a_infinite || b_infinite {
            let negative = if a_infinite { a.negative } else { b.negative };
            return (signed(negative) | exponent, 0);
        }
        if a.significand == 0 && b.significand == 0 && !opposite {
            return (signed(a.negative), 0);
        }
        // A product has at most 22 bits, and the exponents of two differ by at
        // most 58, so the sum is exact.
        let (negative, magnitude, sum_exponent, sticky) = hr_add_scaled(
            a.negative,
            a.significand,
            a.exponent,
            b.negative,
            b.significand,
            b.exponent,
            64,
        );
        if magnitude == 0 {
            return (signed(mode == FpRoundMode::RoundDown), 0);
        }
        Self::arm_round_arithmetic(
            negative,
            magnitude,
            sum_exponent,
            sticky,
            X86_SIMD_F32,
            mode,
            control,
        )
    }

    pub(super) fn arm_eval_fused_format(
        mut accumulator: u64,
        mut first: u64,
        mut second: u64,
        format: super::X86SimdFpFormat,
        control: u32,
    ) -> (u64, u32) {
        let double = format.total_bits == 64;
        let (sign, exponent, _, _) = Self::x86_simd_fp_masks(format);
        let mut status =
            Self::arm_flush_operands([&mut accumulator, &mut first, &mut second], format, control);
        let inf1 = first & !sign == exponent;
        let inf2 = second & !sign == exponent;
        let zero1 = first & !sign == 0;
        let zero2 = second & !sign == 0;
        let invalid_product = (inf1 && zero2) || (zero1 && inf2);
        let inputs = [accumulator, first, second];
        if let Some((nan, raised)) = Self::arm_select_nan(&inputs, format, control) {
            // A quiet addend cannot suppress invalid 0*infinity (FPMulAdd), except
            // with FPCR.AH.
            let invalid_override = control & ALTERNATE_HANDLING == 0
                && Self::x86_simd_fp_is_nan(accumulator, format)
                && !Self::x86_simd_fp_is_snan(accumulator, format)
                && invalid_product;
            return if invalid_override {
                (Self::arm_default_nan(format, control), status | 1)
            } else {
                (nan, status | raised)
            };
        }
        let negative_product = (first ^ second) & sign != 0;
        let negative_accumulator = accumulator & sign != 0;
        let infinite_accumulator = accumulator & !sign == exponent;
        if invalid_product
            || (infinite_accumulator && (inf1 || inf2) && negative_accumulator != negative_product)
        {
            return (Self::arm_default_nan(format, control), status | 1);
        }
        status |= Self::arm_denormal_status(&inputs, format, control);
        if infinite_accumulator {
            return (accumulator, status);
        }
        if inf1 || inf2 {
            return ((if negative_product { sign } else { 0 }) | exponent, status);
        }
        let mode = rounding(control);
        let a = Self::x86_simd_fp_decode(first, format);
        let b = Self::x86_simd_fp_decode(second, format);
        let c = Self::x86_simd_fp_decode(accumulator, format);
        let product = a.significand * b.significand;
        if product == 0 && c.significand == 0 {
            let negative = if negative_accumulator == negative_product {
                negative_product
            } else {
                mode == FpRoundMode::RoundDown
            };
            return (if negative { sign } else { 0 }, status);
        }
        let product_exponent = a.exponent + b.exponent;
        let (negative, magnitude, exponent, sticky) = if product == 0 {
            (negative_accumulator, c.significand, c.exponent, false)
        } else if c.significand == 0 {
            (negative_product, product, product_exponent, false)
        } else if double {
            Self::x86_f64_fma_add_scaled(
                negative_product,
                product,
                product_exponent,
                negative_accumulator,
                c.significand,
                c.exponent,
            )
        } else {
            // A binary32 product has at most 48 bits; 78 guard bits retain
            // every cancellation-relevant bit within a signed 128-bit sum.
            hr_add_scaled(
                negative_product,
                product,
                product_exponent,
                negative_accumulator,
                c.significand,
                c.exponent,
                78,
            )
        };
        if magnitude == 0 && !sticky {
            return (
                if mode == FpRoundMode::RoundDown {
                    sign
                } else {
                    0
                },
                status,
            );
        }
        let (bits, raised) = Self::arm_round_arithmetic(
            negative, magnitude, exponent, sticky, format, mode, control,
        );
        (bits, status | raised)
    }
}

#[cfg(test)]
mod tests {
    use super::super::aarch64_fp_control;
    use super::*;

    const INVALID: u32 = 1 << 0;
    const INEXACT: u32 = 1 << 4;
    const INPUT_DENORMAL: u32 = 1 << 7;

    // FPCR.{FIZ, AH, FZ16, RMode, FZ, DN}
    const FIZ: u32 = 1 << 0;
    const AH: u32 = 1 << 1;
    const FZ16: u32 = 1 << 19;
    const UP: u32 = 1 << 22;
    const DOWN: u32 = 2 << 22;
    const FZ: u32 = 1 << 24;
    const DN: u32 = 1 << 25;

    const ONE: u16 = 0x3c00;
    const TWO: u16 = 0x4000;
    const LARGEST: u16 = 0x7bff;
    const DENORMAL: u16 = 0x0001;
    const INFINITY: u16 = 0x7c00;
    const SIGNALING: u16 = 0x7c01;
    const QUIET: u16 = 0xfe02;
    const MINUS: u16 = 0x8000;
    const ONES: [u16; 2] = [ONE, ONE];
    const OPPOSITE: [u16; 2] = [ONE, MINUS | ONE];
    const EXTREMES: [u16; 2] = [LARGEST, DENORMAL];
    const MINUS_ZERO: u32 = 0x8000_0000;

    /// The expectations follow `FPDotAdd`, `FPDot` and `FPProcessNaNs4` in
    /// `docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`.
    #[test]
    fn dot_products_of_half_precision_round_before_the_sum() {
        for (accumulator, first, second, fpcr, result, status) in [
            (0, ONES, [ONE, TWO], 0, 0x4040_0000, 0),
            (0x3f80_0000, ONES, OPPOSITE, 0, 0x3f80_0000, 0),
            // 65504^2 has 22 bits, and 2^-48 is far below them.
            (0, EXTREMES, EXTREMES, 0, 0x4f7f_c004, INEXACT),
            (0, EXTREMES, EXTREMES, UP, 0x4f7f_c005, INEXACT),
            // The products had a rounding of their own, so 2^8 is left.
            (0xcf7f_c004, EXTREMES, EXTREMES, UP, 0x4380_0000, INEXACT),
            // Zeros
            (MINUS_ZERO, [MINUS, MINUS], ONES, 0, MINUS_ZERO, 0),
            (MINUS_ZERO, ONES, OPPOSITE, 0, 0, 0),
            (MINUS_ZERO, ONES, OPPOSITE, DOWN, MINUS_ZERO, 0),
            // Infinities
            (0, [INFINITY, ONE], [MINUS | ONE, ONE], 0, 0xff80_0000, 0),
            (0, [ONE, INFINITY], [ONE, 0], 0, 0x7fc0_0000, INVALID),
            (0, [ONE, 0], [ONE, INFINITY], AH, 0xffc0_0000, INVALID),
            (0, [INFINITY, INFINITY], OPPOSITE, 0, 0x7fc0_0000, INVALID),
            // The first signaling NaN, or the first NaN, also with AH
            (0, [QUIET, ONE], [ONE, SIGNALING], 0, 0x7fc0_2000, INVALID),
            (0, [QUIET, ONE], [ONE, SIGNALING], AH, 0x7fc0_2000, INVALID),
            (0, ONES, [QUIET, INFINITY], 0, 0xffc0_4000, 0),
            (0, ONES, [QUIET, INFINITY], DN, 0x7fc0_0000, 0),
            (0x7f80_0001, ONES, [QUIET, ONE], 0, 0x7fc0_0001, INVALID),
            // Only FZ16 flushes the products, without an exception.
            (0, [DENORMAL, 0], [ONE, 0], 0, 0x3380_0000, 0),
            (0, [DENORMAL, 0], [ONE, 0], FZ | FIZ, 0x3380_0000, 0),
            (0, [DENORMAL, 0], [ONE, 0], FZ16, 0, 0),
            (1, [ONE, 0], [ONE, 0], FZ, 0x3f80_0000, INPUT_DENORMAL),
        ] {
            let pair = |[low, high]: [u16; 2]| u32::from(low) | u32::from(high) << 16;
            let control = aarch64_fp_control(fpcr);
            let actual =
                SmirInterpreter::arm_eval_half_dot(accumulator, pair(first), pair(second), control);
            let context = format!("{accumulator:#x} + {first:x?} * {second:x?}, FPCR {fpcr:#x}");
            assert_eq!(actual, (result, status), "{context}");
        }
    }
}
