//! What the floating-point controls of an Arm guest do with operands: the
//! controls of each format, flushing of denormal operands and the choice of a NaN.
//!
//! The functions take the bits of FPSCR or FPCR that both registers share. Bits 0
//! to 2 of FPSCR are status flags, but bits 0 to 2 of FPCR are the controls of
//! FEAT_AFP, so [`aarch64_control`] moves two of them to bits that are free in
//! both registers.

use super::{SmirInterpreter, X86SimdFpFormat};

/// FPCR.AH, the alternate handling of NaNs, denormal numbers and tininess.
pub(super) const ALTERNATE_HANDLING: u32 = 1 << 5;
/// FPCR.FIZ, which flushes denormal operands without a status flag.
const FLUSH_INPUTS: u32 = 1 << 6;
/// FPCR.FZ16.
const FLUSH_HALF: u32 = 1 << 19;
/// FPCR.FZ.
pub(super) const FLUSH: u32 = 1 << 24;
/// FPCR.DN.
const DEFAULT_NAN: u32 = 1 << 25;
/// FPCR.AHP.
const ALTERNATIVE_HALF: u32 = 1 << 26;

const INVALID: u32 = 1 << 0;
const INPUT_DENORMAL: u32 = 1 << 7;

/// The controls of `fpcr` as the functions of this module take them. The third
/// control of FEAT_AFP, NEP, does not change what an element gives.
pub fn aarch64_control(fpcr: u32) -> u32 {
    const FIZ: u32 = 1 << 0;
    const AH: u32 = 1 << 1;

    let alternate = if fpcr & AH != 0 {
        ALTERNATE_HANDLING
    } else {
        0
    };
    let flush_inputs = if fpcr & FIZ != 0 { FLUSH_INPUTS } else { 0 };
    fpcr & !(ALTERNATE_HANDLING | FLUSH_INPUTS) | alternate | flush_inputs
}

/// Data-processing binary16 observes FZ16, ignores AHP, and never raises IDC
/// merely because a half-precision input was flushed (FPUnpackBase).
pub(super) fn half_control(control: u32) -> u32 {
    let flush = if control & FLUSH_HALF != 0 { FLUSH } else { 0 };
    control & !(FLUSH | ALTERNATIVE_HALF | FLUSH_INPUTS) | flush
}

/// The controls of a function that raises no exceptions with FPCR.AH: it then
/// flushes denormal operands and results, and rounds to nearest.
pub(super) fn quiet_control(control: u32) -> u32 {
    const ROUNDING_MODE: u32 = 3 << 22;

    if control & ALTERNATE_HANDLING == 0 {
        control
    } else {
        control & !ROUNDING_MODE | FLUSH | FLUSH_INPUTS
    }
}

/// The status of a function that raises no exceptions with FPCR.AH.
pub(super) fn quiet_status(status: u32, control: u32) -> u32 {
    if control & ALTERNATE_HANDLING == 0 {
        status
    } else {
        0
    }
}

impl X86SimdFpFormat {
    /// Whether this is half precision, which FZ16 and AHP control. BF16 has as
    /// many bits.
    pub(super) fn is_half(self) -> bool {
        self.exponent_bits == 5
    }
}

impl SmirInterpreter {
    fn arm_is_denormal(raw: u64, format: X86SimdFpFormat) -> bool {
        let (_, exponent, fraction, _) = Self::x86_simd_fp_masks(format);
        raw & exponent == 0 && raw & fraction != 0
    }

    /// FPUnpackBase: replaces denormal operands by zeros and gives the status.
    pub(super) fn arm_flush_operands<const COUNT: usize>(
        operands: [&mut u64; COUNT],
        format: X86SimdFpFormat,
        control: u32,
    ) -> u32 {
        let (sign, ..) = Self::x86_simd_fp_masks(format);
        let half = format.is_half();
        // With AH, FZ does not flush the operands of single and double precision.
        let flushes = control & FLUSH != 0 && (half || control & ALTERNATE_HANDLING == 0);
        if !flushes && control & FLUSH_INPUTS == 0 {
            return 0;
        }
        let mut status = 0;
        for operand in operands {
            if Self::arm_is_denormal(*operand, format) {
                *operand &= sign;
                if flushes && !half {
                    status = INPUT_DENORMAL;
                }
            }
        }
        status
    }

    /// FPProcessDenorms: the status of operands that kept a denormal number.
    pub(super) fn arm_denormal_status(
        operands: &[u64],
        format: X86SimdFpFormat,
        control: u32,
    ) -> u32 {
        let reports = control & ALTERNATE_HANDLING != 0 && !format.is_half();
        let is_denormal = |raw: &u64| Self::arm_is_denormal(*raw, format);
        if reports && operands.iter().any(is_denormal) {
            INPUT_DENORMAL
        } else {
            0
        }
    }

    /// FPDefaultNaN.
    pub(super) fn arm_default_nan(format: X86SimdFpFormat, control: u32) -> u64 {
        let (sign, exponent, _, quiet) = Self::x86_simd_fp_masks(format);
        let negative = control & ALTERNATE_HANDLING != 0;
        exponent | quiet | if negative { sign } else { 0 }
    }

    /// FPProcessNaNs and FPProcessNaNs3: the result and the status if an operand
    /// is a NaN. Three operands begin with the addend.
    pub(super) fn arm_select_nan(
        operands: &[u64],
        format: X86SimdFpFormat,
        control: u32,
    ) -> Option<(u64, u32)> {
        let (.., quiet) = Self::x86_simd_fp_masks(format);
        let is_nan = |raw: &u64| Self::x86_simd_fp_is_nan(*raw, format);
        let signaling = operands
            .iter()
            .copied()
            .find(|raw| Self::x86_simd_fp_is_snan(*raw, format));
        let nan = if control & ALTERNATE_HANDLING == 0 {
            signaling.or_else(|| operands.iter().copied().find(is_nan))
        } else {
            // The factors come before the addend, whether they signal or not.
            let (addend, factors) = operands.split_at(operands.len().saturating_sub(2));
            factors.iter().chain(addend).copied().find(is_nan)
        }?;
        let result = if control & DEFAULT_NAN != 0 {
            Self::arm_default_nan(format, control)
        } else {
            nan | quiet
        };
        Some((result, if signaling.is_some() { INVALID } else { 0 }))
    }
}
