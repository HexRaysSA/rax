//! Minimum, maximum, comparisons and rounding to integral values of binary16.
//!
//! They widen exactly to binary32 for the order, and detect signaling NaNs in
//! the 16-bit operands.

use super::{Dec, F16, F32, RoundingMode, Sf, decompose, fcvt_round, fflags};

/// Widen a half to f32 exactly.
pub fn h_widen(bits: u16) -> f32 {
    f32::from_bits(fcvt_round(F16, F32, bits as u64, RoundingMode::Rne, &mut 0u32) as u32)
}
fn h_snan(bits: u16) -> bool {
    matches!(decompose(F16, bits as u64), Dec::Nan(true))
}
fn h_nan(bits: u16) -> bool {
    matches!(decompose(F16, bits as u64), Dec::Nan(_))
}
const H_CANON: u16 = 0x7e00;

/// `fmin.h` / `fminm.h` (NaN-propagating when `propagate`).
fn hmin(a: u16, b: u16, propagate: bool, flags: &mut u32) -> u16 {
    if h_snan(a) || h_snan(b) {
        *flags |= fflags::NV;
    }
    let (an, bn) = (h_nan(a), h_nan(b));
    if propagate && (an || bn) {
        return H_CANON;
    }
    if an && bn {
        return H_CANON;
    }
    if an {
        return b;
    }
    if bn {
        return a;
    }
    let (af, bf) = (h_widen(a), h_widen(b));
    if af == 0.0 && bf == 0.0 {
        return if (a >> 15) & 1 == 1 { a } else { b };
    }
    if af < bf { a } else { b }
}
/// `fmax.h` / `fmaxm.h`.
fn hmax(a: u16, b: u16, propagate: bool, flags: &mut u32) -> u16 {
    if h_snan(a) || h_snan(b) {
        *flags |= fflags::NV;
    }
    let (an, bn) = (h_nan(a), h_nan(b));
    if propagate && (an || bn) {
        return H_CANON;
    }
    if an && bn {
        return H_CANON;
    }
    if an {
        return b;
    }
    if bn {
        return a;
    }
    let (af, bf) = (h_widen(a), h_widen(b));
    if af == 0.0 && bf == 0.0 {
        return if (a >> 15) & 1 == 1 { b } else { a };
    }
    if af > bf { a } else { b }
}
pub fn fmin_h(a: u16, b: u16, flags: &mut u32) -> u16 {
    hmin(a, b, false, flags)
}
pub fn fmax_h(a: u16, b: u16, flags: &mut u32) -> u16 {
    hmax(a, b, false, flags)
}
pub fn fminm_h(a: u16, b: u16, flags: &mut u32) -> u16 {
    hmin(a, b, true, flags)
}
pub fn fmaxm_h(a: u16, b: u16, flags: &mut u32) -> u16 {
    hmax(a, b, true, flags)
}

/// Half compares. `signaling` raises NV on any NaN; otherwise only on sNaN.
fn hcmp_eq(a: u16, b: u16, signaling: bool, flags: &mut u32) -> bool {
    if h_snan(a) || h_snan(b) || (signaling && (h_nan(a) || h_nan(b))) {
        *flags |= fflags::NV;
    }
    if h_nan(a) || h_nan(b) {
        return false;
    }
    h_widen(a) == h_widen(b)
}
fn hcmp_lt(a: u16, b: u16, signaling: bool, flags: &mut u32) -> bool {
    if h_snan(a) || h_snan(b) || (signaling && (h_nan(a) || h_nan(b))) {
        *flags |= fflags::NV;
    }
    if h_nan(a) || h_nan(b) {
        return false;
    }
    h_widen(a) < h_widen(b)
}
fn hcmp_le(a: u16, b: u16, signaling: bool, flags: &mut u32) -> bool {
    if h_snan(a) || h_snan(b) || (signaling && (h_nan(a) || h_nan(b))) {
        *flags |= fflags::NV;
    }
    if h_nan(a) || h_nan(b) {
        return false;
    }
    h_widen(a) <= h_widen(b)
}
pub fn feq_h(a: u16, b: u16, flags: &mut u32) -> bool {
    hcmp_eq(a, b, false, flags)
}
pub fn flt_h(a: u16, b: u16, flags: &mut u32) -> bool {
    hcmp_lt(a, b, true, flags)
}
pub fn fle_h(a: u16, b: u16, flags: &mut u32) -> bool {
    hcmp_le(a, b, true, flags)
}
pub fn fleq_h(a: u16, b: u16, flags: &mut u32) -> bool {
    hcmp_le(a, b, false, flags)
}
pub fn fltq_h(a: u16, b: u16, flags: &mut u32) -> bool {
    hcmp_lt(a, b, false, flags)
}

/// `fround.h` / `froundnx.h`.
pub fn fround_h(bits: u16, mode: RoundingMode, set_nx: bool, flags: &mut u32) -> u16 {
    match decompose(F16, bits as u64) {
        Dec::Nan(sig) => {
            if sig {
                *flags |= fflags::NV;
            }
            H_CANON
        }
        Dec::Inf(_) | Dec::Zero(_) => bits,
        Dec::Finite { .. } => {
            let r = h_widen(bits).round_integral(mode);
            let rbits = fcvt_round(F32, F16, r.to_bits() as u64, mode, &mut 0u32) as u16;
            if set_nx && rbits != bits {
                *flags |= fflags::NX;
            }
            rbits
        }
    }
}
