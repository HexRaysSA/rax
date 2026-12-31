//! Arithmetic while FPCR sets FIZ or AH (FEAT_AFP).
//!
//! FIZ flushes denormal operands without a status flag. AH takes the sign and the
//! choice of NaNs, the zeros and NaNs of FMAX and FMIN and the detection of
//! tininess from other architectures, and reports denormal operands. The integer
//! kernels of the SMIR interpreter know these rules (`arm::format`), so the
//! functions here give a result together with its status.

use super::*;
use crate::aarch64::cpu::AArch64Cpu;
use rax_smir::ir::types::{FpPrecision, FpRoundMode};
use rax_smir_interpreter::interpret::{ArmFpOperation, SmirInterpreter, aarch64_fp_control};

/// Whether this module computes the arithmetic of a CPU with `fpcr`.
pub(crate) fn is_alternate(fpcr: u32) -> bool {
    fpcr & (FPCR_AH | FPCR_FIZ) != 0
}

/// The controls of a function that raises no exceptions with AH: FPRecipEstimate,
/// FPRSqrtEstimate, FPRecpX, the steps of both and the sums of BF16 products. It
/// flushes denormal operands and results, and rounds to nearest.
pub(crate) fn quiet_controls(fpcr: u32) -> u32 {
    const ROUNDING_MODE: u32 = 3 << 22;

    if fpcr & FPCR_AH == 0 {
        fpcr
    } else {
        fpcr & !ROUNDING_MODE | FPCR_FZ | FPCR_FIZ
    }
}

/// The element of `esize` bytes at the bottom of `x`.
fn element(esize: usize, x: u64) -> u64 {
    x & (u64::MAX >> (64 - 8 * esize))
}

fn bits(esize: usize) -> u32 {
    8 * esize as u32
}

fn precision(esize: usize) -> FpPrecision {
    match esize {
        2 => FpPrecision::F16,
        4 => FpPrecision::F32,
        _ => FpPrecision::F64,
    }
}

fn arithmetic(esize: usize, operation: ArmFpOperation, a: u64, b: u64, fpcr: u32) -> (u64, u32) {
    let control = aarch64_fp_control(fpcr);
    if esize != 2 {
        return SmirInterpreter::arm_eval_arithmetic(operation, a, b, esize == 8, control);
    }
    let (result, status) =
        SmirInterpreter::arm_eval_half_arithmetic(operation, a as u16, b as u16, control);
    (result.into(), status)
}

/// FPMulAdd: `addend + a * b`. It does not need FIZ or AH.
pub(crate) fn fused(esize: usize, addend: u64, a: u64, b: u64, fpcr: u32) -> (u64, u32) {
    let [addend, a, b] = [addend, a, b].map(|x| element(esize, x));
    let control = aarch64_fp_control(fpcr);
    if esize != 2 {
        return SmirInterpreter::arm_eval_fused(addend, a, b, esize == 8, control);
    }
    let (result, status) =
        SmirInterpreter::arm_eval_half_fused(addend as u16, a as u16, b as u16, control);
    (result.into(), status)
}

/// FPMulAddH: `addend + a * b` for factors of half precision.
pub(crate) fn fused_half_factors(addend: u32, a: u16, b: u16, fpcr: u32) -> (u32, u32) {
    let [a, b] = [a, b].map(|x| {
        let x = fp16_flush_input_with_fpcr(x, fpcr);
        u64::from(AArch64Cpu::fp16_to_f32(x).to_bits())
    });
    let (result, status) = fused(4, addend.into(), a, b, fpcr);
    (result as u32, status)
}

/// BFMulAddH: `addend + a * b` for BF16 factors. It raises no exceptions with AH.
pub(crate) fn fused_bf16_factors(addend: u32, a: u16, b: u16, fpcr: u32) -> (u32, u32) {
    let [a, b] = [a, b].map(|x| u64::from(x) << 16);
    let (result, status) = fused(4, addend.into(), a, b, quiet_controls(fpcr));
    let status = if fpcr & FPCR_AH != 0 { 0 } else { status };
    (result as u32, status)
}

fn selection(esize: usize, kind: FpKind, a: u64, b: u64, fpcr: u32) -> (u64, u32) {
    use FpKind::*;
    let maximum = matches!(kind, Max | Maxp | MaxNm | MaxNmp);
    let number = matches!(kind, MaxNm | MaxNmp | MinNm | MinNmp);
    let control = aarch64_fp_control(fpcr);
    if esize != 2 {
        return SmirInterpreter::arm_eval_minmax(a, b, esize == 8, maximum, number, control);
    }
    let (result, status) =
        SmirInterpreter::arm_eval_half_minmax(a as u16, b as u16, maximum, number, control);
    (result.into(), status)
}

/// The condition flags of FPCompare as (less, equal, greater) and the status.
fn compare(esize: usize, a: u64, b: u64, signals: bool, fpcr: u32) -> ([bool; 3], u32) {
    let control = aarch64_fp_control(fpcr);
    let (flags, status) = if esize == 2 {
        SmirInterpreter::arm_eval_half_compare(a as u16, b as u16, signals, control)
    } else {
        SmirInterpreter::arm_eval_compare(a, b, esize == 8, signals, control)
    };
    let order = match flags >> 28 {
        8 => [true, false, false],
        6 => [false, true, false],
        2 => [false, false, true],
        _ => [false; 3],
    };
    (order, status)
}

fn mask(esize: usize, condition: bool) -> u64 {
    if condition {
        element(esize, u64::MAX)
    } else {
        0
    }
}

/// FPRecipStepFused and FPRSqrtStepFused.
fn step(esize: usize, kind: FpKind, a: u64, b: u64, fpcr: u32) -> (u64, u32) {
    let quiet = fpcr & FPCR_AH != 0;
    let fpcr = quiet_controls(fpcr);
    if quiet && (fp_is_nan_bits(esize, a) || fp_is_nan_bits(esize, b)) {
        // The NaN of the product. FPNeg does not change the first operand.
        return (arithmetic(esize, ArmFpOperation::Multiply, a, b, fpcr).0, 0);
    }
    let [a, b] = if fpcr & FPCR_FIZ != 0 && fpcr & FPCR_FZ == 0 {
        [a, b].map(|x| fp_flush_input_bits_with_fpcr(x, bits(esize), fpcr))
    } else {
        [a, b]
    };
    let ordinary = fpcr & !(FPCR_AH | FPCR_FIZ);
    let rsqrt = matches!(kind, FpKind::Rsqrts);
    let result = match esize {
        2 if rsqrt => fp16_rsqrts_with_fpcr(a as u16, b as u16, ordinary).into(),
        2 => fp16_recps_with_fpcr(a as u16, b as u16, ordinary).into(),
        4 => fp_three_same_f32_with_fpcr(kind, a as u32, b as u32, 0, ordinary).into(),
        _ => fp_three_same_f64_with_fpcr(kind, a, b, 0, ordinary),
    };
    if quiet {
        return (result, 0);
    }
    let status = fp_status_recps_rsqrts_with_fpcr(esize, rsqrt, a, b, result, ordinary);
    (result, status)
}

/// The result of `kind` for elements of `esize` bytes and its status.
pub(crate) fn three_same(esize: usize, kind: FpKind, [a, b, d]: [u64; 3], fpcr: u32) -> (u64, u32) {
    use FpKind::*;
    let [a, b] = [a, b].map(|x| element(esize, x));
    let width = bits(esize);
    match kind {
        Add | Addp => arithmetic(esize, ArmFpOperation::Add, a, b, fpcr),
        Sub => arithmetic(esize, ArmFpOperation::Subtract, a, b, fpcr),
        Mul => arithmetic(esize, ArmFpOperation::Multiply, a, b, fpcr),
        Div => arithmetic(esize, ArmFpOperation::Divide, a, b, fpcr),
        Abd => {
            let (result, status) = arithmetic(esize, ArmFpOperation::Subtract, a, b, fpcr);
            (fp_abs_bits_with_fpcr(result, width, fpcr), status)
        }
        Mulx => {
            let operand = |x| fp_flush_input_bits_with_fpcr(x, width, fpcr);
            if fp_is_invalid_product(esize, operand(a), operand(b)) {
                let (_, status) = compare(esize, a, b, false, fpcr);
                let two = match esize {
                    2 => 0x4000,
                    4 => 0x4000_0000,
                    _ => 0x4000_0000_0000_0000,
                };
                return (two | (a ^ b) & 1 << (width - 1), status);
            }
            arithmetic(esize, ArmFpOperation::Multiply, a, b, fpcr)
        }
        Mla => fused(esize, d, a, b, fpcr),
        Mls => fused(esize, d, fp_neg_bits_with_fpcr(a, width, fpcr), b, fpcr),
        Max | Maxp | Min | Minp | MaxNm | MaxNmp | MinNm | MinNmp => {
            selection(esize, kind, a, b, fpcr)
        }
        Recps | Rsqrts => step(esize, kind, a, b, fpcr),
        CmEq => {
            let ([_, equal, _], status) = compare(esize, a, b, false, fpcr);
            (mask(esize, equal), status)
        }
        CmGe | CmGt | AcGe | AcGt => {
            let [a, b] = if matches!(kind, AcGe | AcGt) {
                [a, b].map(|x| fp_abs_bits_with_fpcr(x, width, fpcr))
            } else {
                [a, b]
            };
            let ([_, equal, greater], status) = compare(esize, a, b, true, fpcr);
            let condition = greater || equal && matches!(kind, CmGe | AcGe);
            (mask(esize, condition), status)
        }
    }
}

/// The result of `kind` for an element of `esize` bytes and its status.
pub(crate) fn two_reg(esize: usize, kind: TwoRegFp, a: u64, fpcr: u32) -> (u64, u32) {
    use TwoRegFp::*;
    let a = element(esize, a);
    let control = aarch64_fp_control(fpcr);
    let guest_mode = rax_smir_interpreter::interpret::arm_fp_rounding(fpcr);
    match kind {
        Fabs => (fp_abs_bits_with_fpcr(a, bits(esize), fpcr), 0),
        Fneg => (fp_neg_bits_with_fpcr(a, bits(esize), fpcr), 0),
        Fsqrt => arithmetic(esize, ArmFpOperation::SquareRoot, a, 0, fpcr),
        RintN | RintP | RintM | RintZ | RintA | RintX | RintI => {
            let mode = match kind {
                RintN => FpRoundMode::RoundNearest,
                RintP => FpRoundMode::RoundUp,
                RintM => FpRoundMode::RoundDown,
                RintZ => FpRoundMode::RoundTowardZero,
                RintA => FpRoundMode::RoundNearestTiesAway,
                _ => guest_mode,
            };
            let exact = matches!(kind, RintX);
            if esize != 2 {
                return SmirInterpreter::arm_eval_round_integral(
                    a,
                    esize == 8,
                    mode,
                    exact,
                    control,
                );
            }
            let (result, status) =
                SmirInterpreter::arm_eval_half_round_integral(a as u16, mode, exact, control);
            (result.into(), status)
        }
        CvtNS | CvtMS | CvtPS | CvtZS | CvtAS | CvtNU | CvtMU | CvtPU | CvtZU | CvtAU => {
            let mode = match kind {
                CvtNS | CvtNU => FpRoundMode::RoundNearest,
                CvtPS | CvtPU => FpRoundMode::RoundUp,
                CvtMS | CvtMU => FpRoundMode::RoundDown,
                CvtZS | CvtZU => FpRoundMode::RoundTowardZero,
                _ => FpRoundMode::RoundNearestTiesAway,
            };
            let signed = matches!(kind, CvtNS | CvtMS | CvtPS | CvtZS | CvtAS);
            SmirInterpreter::arm_eval_scalar_fp_to_int(
                a,
                precision(esize),
                bits(esize),
                signed,
                mode,
                control,
            )
        }
        CmEq => {
            let ([_, equal, _], status) = compare(esize, a, 0, false, fpcr);
            (mask(esize, equal), status)
        }
        CmGt | CmGe | CmLe | CmLt => {
            let ([less, equal, greater], status) = compare(esize, a, 0, true, fpcr);
            let condition = match kind {
                CmGt => greater,
                CmGe => greater || equal,
                CmLe => less || equal,
                _ => less,
            };
            (mask(esize, condition), status)
        }
    }
}

/// FPToFixed with rounding towards zero, for a number of the same size with
/// `fraction` bits below the point.
pub(crate) fn to_fixed(esize: usize, fraction: u32, signed: bool, a: u64, fpcr: u32) -> (u64, u32) {
    SmirInterpreter::arm_eval_scalar_fp_to_fixed(
        a,
        precision(esize),
        bits(esize),
        fraction,
        signed,
        FpRoundMode::RoundTowardZero,
        aarch64_fp_control(fpcr),
    )
}

/// FixedToFP for `magnitude` with `fraction` bits below the point. It does not need
/// FIZ or AH.
pub(crate) fn from_fixed(
    esize: usize,
    negative: bool,
    magnitude: u128,
    fraction: u32,
    fpcr: u32,
) -> (u64, u32) {
    let control = aarch64_fp_control(fpcr);
    let precision = precision(esize);
    SmirInterpreter::arm_eval_scalar_fixed_to_fp(negative, magnitude, fraction, precision, control)
}

/// FRECPE, or FRSQRTE with `rsqrt`.
pub(crate) fn estimate(esize: usize, rsqrt: bool, a: u64, fpcr: u32) -> (u64, u32) {
    SmirInterpreter::arm_eval_scalar_recip_estimate(
        element(esize, a),
        bits(esize),
        rsqrt,
        aarch64_fp_control(fpcr),
    )
}

/// FPConvert between two formats, given in bytes. `round_odd` selects the rounding
/// of FCVTXN. It does not need FIZ or AH.
pub(crate) fn conversion(
    source: usize,
    destination: usize,
    round_odd: bool,
    a: u64,
    fpcr: u32,
) -> (u64, u32) {
    const ROUND_TO_ZERO: u32 = 3 << 22;

    if !round_odd {
        return shared_conversion(a, source, destination, aarch64_fp_control(fpcr));
    }
    let control = aarch64_fp_control(fpcr | ROUND_TO_ZERO);
    let (result, status) = shared_conversion(a, source, destination, control);
    let flushed = fpcr & FPCR_FZ != 0 && status & FPSR_UFC != 0;
    let odd = status & FPSR_IXC != 0 && !flushed;
    (result | u64::from(odd), status)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `FPRoundBase()` in
    /// `docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml`. With AH, it
    /// flushes a number that is tiny after rounding, and the result is inexact.
    #[test]
    fn small_fixed_point_numbers_become_denormal_or_zero() {
        const BOTH: u32 = FPSR_UFC | FPSR_IXC;
        const TINY: u16 = 0x18; // 3 << 3 units of 2^-24
        const LEAST_NORMAL: u16 = 0x0400;
        for (magnitude, fraction, fpcr, result, status) in [
            (3_u128, 21, 0, TINY, 0),
            (3, 21, FPCR_AH, TINY, 0),
            (3, 21, FPCR_FZ16, 0, FPSR_UFC),
            (3, 21, FPCR_FZ16 | FPCR_FIZ, 0, FPSR_UFC),
            (3, 21, FPCR_FZ16 | FPCR_AH, 0, BOTH),
            // It rounds up to the least normal number, 2^-14.
            (0xffff, 30, 0, LEAST_NORMAL, BOTH),
            (0xffff, 30, FPCR_AH, LEAST_NORMAL, FPSR_IXC),
            (0xffff, 30, FPCR_FZ16, 0, FPSR_UFC),
            (0xffff, 30, FPCR_FZ16 | FPCR_AH, LEAST_NORMAL, FPSR_IXC),
        ] {
            for (negative, sign) in [(false, 0), (true, 0x8000)] {
                let context = format!("{magnitude} / 2^{fraction}, FPCR {fpcr:#x}, {negative}");
                let actual = scaled_int_to_fp16_with_status(magnitude, negative, fraction, fpcr);
                assert_eq!(actual, (sign | result, status), "{context}");
            }
        }
    }
}
