//! BFAdd, BFSub, BFMul, BFMulAdd, BFMax and BFMin, the arithmetic of
//! FEAT_SVE_B16B16.
//!
//! The pseudocode unpacks a BF16 number as the upper half of a single-precision
//! number and rounds the exact result to a fraction of 7 bits. The controls and
//! the exceptions are those of single precision, so FZ16 and AHP have no effect.

use super::{ArmFpOperation, SmirInterpreter, X86SimdFpFormat};

const BF16: X86SimdFpFormat = X86SimdFpFormat {
    total_bits: 16,
    exponent_bits: 8,
    fraction_bits: 7,
    bias: 127,
};

impl SmirInterpreter {
    pub fn arm_eval_bf16_arithmetic(
        operation: ArmFpOperation,
        first: u16,
        second: u16,
        control: u32,
    ) -> (u16, u32) {
        let (bits, status) = Self::arm_eval_arithmetic_format(
            operation,
            u64::from(first),
            u64::from(second),
            BF16,
            control,
        );
        (bits as u16, status)
    }

    /// `accumulator + first * second`, rounded once.
    pub fn arm_eval_bf16_fused(
        accumulator: u16,
        first: u16,
        second: u16,
        control: u32,
    ) -> (u16, u32) {
        let (bits, status) = Self::arm_eval_fused_format(
            u64::from(accumulator),
            u64::from(first),
            u64::from(second),
            BF16,
            control,
        );
        (bits as u16, status)
    }

    /// BFMax and BFMin, or BFMaxNum and BFMinNum with `number`.
    pub fn arm_eval_bf16_minmax(
        first: u16,
        second: u16,
        maximum: bool,
        number: bool,
        control: u32,
    ) -> (u16, u32) {
        let (bits, status) = Self::arm_eval_minmax_format(
            u64::from(first),
            u64::from(second),
            BF16,
            maximum,
            number,
            control,
        );
        (bits as u16, status)
    }
}

#[cfg(test)]
mod tests {
    use super::super::aarch64_fp_control;
    use super::*;

    // FPSR. A result that FZ replaces with zero is not inexact.
    const INVALID: u32 = 1 << 0;
    const FLUSHED: u32 = 1 << 3;
    const INEXACT: u32 = 1 << 4;
    const OVERFLOW: u32 = 1 << 2 | INEXACT;
    const UNDERFLOW: u32 = 1 << 3 | INEXACT;
    const INPUT_DENORMAL: u32 = 1 << 7;

    // FPCR.{FIZ, AH, FZ16, RMode, FZ, DN}
    const FIZ: u32 = 1 << 0;
    const AH: u32 = 1 << 1;
    const FZ16: u32 = 1 << 19;
    const UP: u32 = 1 << 22;
    const DOWN: u32 = 2 << 22;
    const TO_ZERO: u32 = 3 << 22;
    const FZ: u32 = 1 << 24;
    const DN: u32 = 1 << 25;

    const ONE: u16 = 0x3f80;
    const LARGEST: u16 = 0x7f7f;
    const INFINITY: u16 = 0x7f80;
    const LEAST_NORMAL: u16 = 0x0080;
    const DENORMAL: u16 = 0x0001;
    const SIGNALING: u16 = 0x7f81;
    const QUIET: u16 = 0xffc2;
    const MINUS: u16 = 0x8000;

    /// The expectations follow `FPUnpackBase`, `FPProcessNaNs` and `FPRoundBase`
    /// in `docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`.
    #[test]
    fn sums_and_products_follow_the_controls_of_single_precision() {
        use ArmFpOperation::{Add, Multiply, Subtract};

        for (operation, first, second, fpcr, result, status) in [
            (Add, ONE, ONE, 0, 0x4000, 0),
            // 1 + 2^-8 is half way between two numbers.
            (Add, ONE, 0x3b80, 0, ONE, INEXACT),
            (Add, ONE, 0x3b80, UP, ONE + 1, INEXACT),
            (Add, ONE, 0x3b80, TO_ZERO, ONE, INEXACT),
            (Subtract, ONE, ONE, 0, 0, 0),
            (Subtract, ONE, ONE, DOWN, MINUS, 0),
            (Subtract, INFINITY, INFINITY, 0, 0x7fc0, INVALID),
            (Subtract, INFINITY, INFINITY, AH, 0xffc0, INVALID),
            (Multiply, LARGEST, LARGEST, 0, INFINITY, OVERFLOW),
            (Multiply, LARGEST, LARGEST, TO_ZERO, LARGEST, OVERFLOW),
            // Half of the least normal number is exact, half of 1.5 units is not.
            (Multiply, LEAST_NORMAL, 0x3f00, 0, 0x0040, 0),
            (Multiply, LEAST_NORMAL, 0x3f00, FZ, 0, FLUSHED),
            (Multiply, LEAST_NORMAL, 0x3f00, FZ16, 0x0040, 0),
            (Multiply, DENORMAL, 0x3f00, 0, 0, UNDERFLOW),
            (Multiply, DENORMAL, 0x3f00, UP, DENORMAL, UNDERFLOW),
            (Multiply, DENORMAL, 0x4000, FZ, 0, INPUT_DENORMAL),
            (Multiply, DENORMAL, 0x4000, FIZ, 0, 0),
            (Multiply, DENORMAL, 0x4000, FZ16, 0x0002, 0),
            (Multiply, DENORMAL, 0x4000, AH, 0x0002, INPUT_DENORMAL),
            // The first signaling NaN, or the first NaN with AH
            (Add, QUIET, SIGNALING, 0, SIGNALING | 0x40, INVALID),
            (Add, QUIET, SIGNALING, AH, QUIET, INVALID),
            (Add, QUIET, ONE, 0, QUIET, 0),
            (Add, QUIET, ONE, DN, 0x7fc0, 0),
        ] {
            let control = aarch64_fp_control(fpcr);
            let actual =
                SmirInterpreter::arm_eval_bf16_arithmetic(operation, first, second, control);
            let context = format!("{first:#x}, {second:#x}, FPCR {fpcr:#x}");
            assert_eq!(actual, (result, status), "{context}");
        }
    }

    #[test]
    fn fused_sums_round_once() {
        for (accumulator, first, second, fpcr, result, status) in [
            (ONE, ONE, ONE, 0, 0x4000, 0),
            // 2^-24 + (1 + 2^-7)^2 = 1 + 2^-6 + 2^-14 + 2^-24
            (0x3380, ONE + 1, ONE + 1, 0, ONE + 2, INEXACT),
            (0x3380, ONE + 1, ONE + 1, UP, ONE + 3, INEXACT),
            // 2^-126 + 2^-8
            (0x0080, ONE, 0x3b80, TO_ZERO, 0x3b80, INEXACT),
            (0x0080, ONE, 0x3b80, UP, 0x3b81, INEXACT),
            // 1 + 2^-8 * (1 + 2^-7) is above the middle of two numbers, although
            // the product rounded to 2^-8 would be a tie.
            (ONE, 0x3b80, ONE + 1, 0, ONE + 1, INEXACT),
            (QUIET, INFINITY, 0, 0, 0x7fc0, INVALID),
            (QUIET, INFINITY, 0, AH, QUIET, 0),
            (MINUS, DENORMAL, ONE, FZ, 0, INPUT_DENORMAL),
            (0, LEAST_NORMAL, 0x3f00, FZ, 0, FLUSHED),
        ] {
            let control = aarch64_fp_control(fpcr);
            let actual = SmirInterpreter::arm_eval_bf16_fused(accumulator, first, second, control);
            let context = format!("{accumulator:#x} + {first:#x} * {second:#x}, FPCR {fpcr:#x}");
            assert_eq!(actual, (result, status), "{context}");
        }
    }

    #[test]
    fn selections_have_the_nans_and_zeros_of_the_mode() {
        for (first, second, number, fpcr, result, status) in [
            (ONE, MINUS | ONE, false, 0, ONE, 0),
            (ONE, QUIET, false, 0, QUIET, 0),
            (ONE, QUIET, true, 0, ONE, 0),
            (ONE, SIGNALING, true, 0, SIGNALING | 0x40, INVALID),
            (QUIET, ONE, false, AH, ONE, INVALID),
            (0, MINUS, false, 0, 0, 0),
            (0, MINUS, false, AH, MINUS, 0),
            (DENORMAL, 0, false, 0, DENORMAL, 0),
            (DENORMAL, 0, false, FZ, 0, INPUT_DENORMAL),
        ] {
            let control = aarch64_fp_control(fpcr);
            let actual =
                SmirInterpreter::arm_eval_bf16_minmax(first, second, true, number, control);
            let context = format!("{first:#x}, {second:#x}, {number}, FPCR {fpcr:#x}");
            assert_eq!(actual, (result, status), "{context}");
        }
    }
}
