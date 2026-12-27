//! IEEE-754 floating-point support for the F and D extensions.
//!
//! `+` and `-` use the host FPU for the correctly-rounded round-to-nearest
//! result and then, for the directed rounding modes, correct it using the
//! *exact residual* `delta = true_result - rne_result`, which Fast2Sum recovers.
//! The other operations, and sums that overflow when they are rounded to
//! nearest, use integer significands. Both give correctly-rounded results in
//! every RISC-V rounding mode without depending on the host rounding mode.
//! Accrued exception flags (`fflags`) are computed alongside each operation.
//!
//! All results follow RISC-V conventions: any NaN result is the canonical quiet
//! NaN, signaling-NaN inputs and invalid operations raise NV, and single-
//! precision values are NaN-boxed by the caller in the CPU.

mod estimates;
mod half;
mod metadata;
mod scalar;
mod significand;
#[cfg(test)]
mod tests;

use significand::{Dec, decompose};

pub use estimates::{REC7_TABLE, RSQRT7_TABLE, vfrec7, vfrsqrt7};
pub use half::{
    feq_h, fle_h, fleq_h, flt_h, fltq_h, fmax_h, fmaxm_h, fmin_h, fminm_h, fround_h, h_widen,
};
pub use metadata::{fp_operand_count, fp_requires_rv64, fp_uses_int_src1, fp_writes_int_dst};
pub use scalar::eval_scalar_fp;
pub use significand::{
    F16, F32, F64, Fmt, fclass_bits, fcvt_round, itof_fmt, sf_add, sf_div, sf_fma, sf_mul, sf_sqrt,
    sf_sub,
};

/// RISC-V floating-point rounding modes (`frm` field, also the instruction
/// `rm` field; `Dyn` selects the CSR `frm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundingMode {
    /// Round to nearest, ties to even.
    Rne,
    /// Round towards zero.
    Rtz,
    /// Round down (towards -inf).
    Rdn,
    /// Round up (towards +inf).
    Rup,
    /// Round to nearest, ties to max magnitude.
    Rmm,
    /// Use the dynamic rounding mode from `fcsr.frm`.
    Dyn,
}

impl RoundingMode {
    /// Decode a 3-bit rounding-mode field.
    pub fn from_bits(bits: u8) -> Option<RoundingMode> {
        Some(match bits & 0x7 {
            0 => RoundingMode::Rne,
            1 => RoundingMode::Rtz,
            2 => RoundingMode::Rdn,
            3 => RoundingMode::Rup,
            4 => RoundingMode::Rmm,
            7 => RoundingMode::Dyn,
            _ => return None, // 5,6 reserved
        })
    }
}

/// Accrued floating-point exception flag bits (`fcsr.fflags`).
pub mod fflags {
    /// Inexact.
    pub const NX: u32 = 0x01;
    /// Underflow.
    pub const UF: u32 = 0x02;
    /// Overflow.
    pub const OF: u32 = 0x04;
    /// Divide by zero.
    pub const DZ: u32 = 0x08;
    /// Invalid operation.
    pub const NV: u32 = 0x10;
}

/// Canonical quiet NaN bit pattern for single precision.
pub const CANONICAL_NAN_F32: u32 = 0x7fc0_0000;
/// Canonical quiet NaN for double precision.
pub const CANONICAL_NAN_F64: u64 = 0x7ff8_0000_0000_0000;

// ===========================================================================
// Float abstraction shared by f32 and f64.
// ===========================================================================

/// Private supertrait that seals `Sf`: only types in this crate (`f32`/`f64`)
/// can implement it, so the `Bits`/`WIDTH` invariants the unsafe byte-copy
/// helpers rely on cannot be violated by a downstream implementation.
mod sealed {
    pub trait Sealed {}
}

/// Operations needed by the generic arithmetic core, implemented for `f32`
/// and `f64`. Sealed (see [`sealed::Sealed`]); not implementable downstream.
pub trait Sf: Copy + PartialOrd + sealed::Sealed {
    /// Underlying bit representation (`u32` / `u64`).
    type Bits: Copy + Eq;

    const CANON_NAN: Self::Bits;
    const ZERO: Self;
    const PINF: Self;
    const NINF: Self;
    /// Mantissa width (including the implicit bit): 24 / 53.
    const MANT_BITS: u32;
    /// Width in bits: 32 / 64.
    const WIDTH: u32;

    fn from_bits(b: Self::Bits) -> Self;
    fn to_bits(self) -> Self::Bits;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn sqrt(self) -> Self;
    fn mul_add(self, b: Self, c: Self) -> Self;
    fn is_nan(self) -> bool;
    fn is_infinite(self) -> bool;
    fn is_finite(self) -> bool;
    fn is_sign_negative(self) -> bool;
    fn abs(self) -> Self;
    fn neg(self) -> Self;
    fn is_zero(self) -> bool;
    /// Largest finite magnitude.
    fn max_finite() -> Self;
    /// Smallest positive normal.
    fn min_normal() -> Self;
    fn signaling_nan(self) -> bool;
    /// Convert an integer to this float, rounding to nearest-even.
    fn from_i128(v: i128) -> Self;
    /// Truncate an integral float to an integer (saturating).
    fn to_i128(self) -> i128;
    /// Round to an integral value per `mode` (the value stays in this format).
    fn round_integral(self, mode: RoundingMode) -> Self;
    fn canon() -> Self {
        Self::from_bits(Self::CANON_NAN)
    }
}

macro_rules! impl_sf {
    ($t:ty, $b:ty, $canon:expr, $mant:expr, $width:expr, $maxf:expr, $minn:expr) => {
        impl sealed::Sealed for $t {}
        impl Sf for $t {
            type Bits = $b;
            const CANON_NAN: $b = $canon;
            const ZERO: $t = 0.0;
            const PINF: $t = <$t>::INFINITY;
            const NINF: $t = <$t>::NEG_INFINITY;
            const MANT_BITS: u32 = $mant;
            const WIDTH: u32 = $width;
            #[inline]
            fn from_bits(b: $b) -> $t {
                <$t>::from_bits(b)
            }
            #[inline]
            fn to_bits(self) -> $b {
                <$t>::to_bits(self)
            }
            #[inline]
            fn add(self, o: $t) -> $t {
                self + o
            }
            #[inline]
            fn sub(self, o: $t) -> $t {
                self - o
            }
            #[inline]
            fn mul(self, o: $t) -> $t {
                self * o
            }
            #[inline]
            fn div(self, o: $t) -> $t {
                self / o
            }
            #[inline]
            fn sqrt(self) -> $t {
                <$t>::sqrt(self)
            }
            #[inline]
            fn mul_add(self, b: $t, c: $t) -> $t {
                <$t>::mul_add(self, b, c)
            }
            #[inline]
            fn is_nan(self) -> bool {
                <$t>::is_nan(self)
            }
            #[inline]
            fn is_infinite(self) -> bool {
                <$t>::is_infinite(self)
            }
            #[inline]
            fn is_finite(self) -> bool {
                <$t>::is_finite(self)
            }
            #[inline]
            fn is_sign_negative(self) -> bool {
                <$t>::is_sign_negative(self)
            }
            #[inline]
            fn abs(self) -> $t {
                <$t>::abs(self)
            }
            #[inline]
            fn neg(self) -> $t {
                -self
            }
            #[inline]
            fn is_zero(self) -> bool {
                self == 0.0
            }
            #[inline]
            fn max_finite() -> $t {
                $maxf
            }
            #[inline]
            fn min_normal() -> $t {
                $minn
            }
            #[inline]
            fn signaling_nan(self) -> bool {
                // NaN with the quiet bit (MSB of mantissa) clear.
                if !self.is_nan() {
                    return false;
                }
                let qbit: $b = 1 << ($mant - 2);
                (self.to_bits() & qbit) == 0
            }
            #[inline]
            fn from_i128(v: i128) -> $t {
                v as $t
            }
            #[inline]
            fn to_i128(self) -> i128 {
                self as i128
            }
            #[inline]
            fn round_integral(self, mode: RoundingMode) -> $t {
                match mode {
                    RoundingMode::Rtz => self.trunc(),
                    RoundingMode::Rdn => self.floor(),
                    RoundingMode::Rup => self.ceil(),
                    RoundingMode::Rmm => self.round(),
                    _ => self.round_ties_even(),
                }
            }
        }
    };
}

impl_sf!(f32, u32, 0x7fc0_0000, 24, 32, f32::MAX, f32::MIN_POSITIVE);
impl_sf!(
    f64,
    u64,
    0x7ff8_0000_0000_0000,
    53,
    64,
    f64::MAX,
    f64::MIN_POSITIVE
);

// ---------------------------------------------------------------------------
// ULP neighbours (bit-level next-representable).
// ---------------------------------------------------------------------------

fn next_up<F: Sf>(x: F) -> F {
    if x.is_nan() || (x.is_infinite() && !x.is_sign_negative()) {
        return x;
    }
    if x.is_zero() {
        // smallest positive subnormal
        let mut b = F::ZERO.to_bits();
        b = inc_bits::<F>(b);
        return F::from_bits(b);
    }
    let b = x.to_bits();
    let nb = if x.is_sign_negative() {
        dec_bits::<F>(b)
    } else {
        inc_bits::<F>(b)
    };
    F::from_bits(nb)
}

fn next_down<F: Sf>(x: F) -> F {
    next_up(x.neg()).neg()
}

#[inline]
fn inc_bits<F: Sf>(b: F::Bits) -> F::Bits {
    // Generic +1 on the bit pattern via u64 round-trip is not possible without
    // numeric ops on the associated type; specialize through the width.
    add_bits::<F>(b, 1)
}
#[inline]
fn dec_bits<F: Sf>(b: F::Bits) -> F::Bits {
    add_bits::<F>(b, u64::MAX) // -1
}

/// Add `delta` (mod 2^WIDTH) to a raw bit pattern.
fn add_bits<F: Sf>(b: F::Bits, delta: u64) -> F::Bits {
    // Round-trip through u64 using the float to recover an integer is awkward;
    // instead reinterpret via to/from on the concrete widths.
    if F::WIDTH == 32 {
        let v = bits_to_u64::<F>(b) as u32;
        u64_to_bits::<F>(v.wrapping_add(delta as u32) as u64)
    } else {
        let v = bits_to_u64::<F>(b);
        u64_to_bits::<F>(v.wrapping_add(delta))
    }
}

// Helpers to move between the associated Bits type and u64 generically.
fn bits_to_u64<F: Sf>(b: F::Bits) -> u64 {
    // SAFETY: Bits is u32 or u64 (Copy, no padding, sealed trait); copy exactly
    // its byte size (never more than the 8-byte `out`) so a mismatched WIDTH
    // cannot drive an out-of-bounds read/write.
    let mut out: u64 = 0;
    let n = core::mem::size_of::<F::Bits>().min(core::mem::size_of::<u64>());
    unsafe {
        std::ptr::copy_nonoverlapping(
            &b as *const F::Bits as *const u8,
            &mut out as *mut u64 as *mut u8,
            n,
        );
    }
    out
}
fn u64_to_bits<F: Sf>(v: u64) -> F::Bits {
    let mut out: F::Bits = F::CANON_NAN;
    // Copy exactly the destination's byte size (capped at the 8-byte source).
    let n = core::mem::size_of::<F::Bits>().min(core::mem::size_of::<u64>());
    unsafe {
        std::ptr::copy_nonoverlapping(
            &v as *const u64 as *const u8,
            &mut out as *mut F::Bits as *mut u8,
            n,
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Directed-rounding corrector.
// ---------------------------------------------------------------------------

/// Given the finite round-to-nearest result `rne` of a sum and the exact
/// residual `delta = true - rne`, produce the value for `mode`, setting NX/OF.
/// An inexact sum is never tiny.
fn correct<F: Sf>(rne: F, delta: F, mode: RoundingMode, flags: &mut u32) -> F {
    if delta.is_zero() {
        return rne; // exact
    }
    *flags |= fflags::NX;

    let up = delta > F::ZERO; // true result above rne
    let (lo, hi) = if up {
        (rne, next_up(rne))
    } else {
        (next_down(rne), rne)
    };

    let result = match mode {
        RoundingMode::Rne | RoundingMode::Dyn => rne,
        RoundingMode::Rtz => min_mag(lo, hi),
        RoundingMode::Rdn => lo,
        RoundingMode::Rup => hi,
        RoundingMode::Rmm => {
            // Tie iff 2*|delta| == (hi - lo).
            let two_d = delta.abs().add(delta.abs());
            let ulp = hi.sub(lo);
            if two_d == ulp { max_mag(lo, hi) } else { rne }
        }
    };

    // Overflow produced by pushing to infinity in a directed mode.
    if result.is_infinite() {
        *flags |= fflags::OF;
    }
    result
}

fn min_mag<F: Sf>(a: F, b: F) -> F {
    if a.abs() <= b.abs() { a } else { b }
}
fn max_mag<F: Sf>(a: F, b: F) -> F {
    if a.abs() >= b.abs() { a } else { b }
}

// ---------------------------------------------------------------------------
// Arithmetic operations (return canonical-NaN bits on NaN results).
// ---------------------------------------------------------------------------

fn nan_result<F: Sf>(flags: &mut u32, sig: bool) -> F {
    if sig {
        *flags |= fflags::NV;
    }
    F::canon()
}

/// Was any operand a signaling NaN?
fn any_snan<F: Sf>(ops: &[F]) -> bool {
    ops.iter().any(|o| o.signaling_nan())
}

/// `a + b`.
pub fn add<F: Sf>(a: F, b: F, mode: RoundingMode, flags: &mut u32) -> F {
    if a.is_nan() || b.is_nan() {
        return nan_result::<F>(flags, any_snan(&[a, b]));
    }
    // inf + (-inf) is invalid.
    if a.is_infinite() && b.is_infinite() && (a.is_sign_negative() != b.is_sign_negative()) {
        *flags |= fflags::NV;
        return F::canon();
    }
    if a.is_infinite() || b.is_infinite() {
        return a.add(b);
    }
    let r = a.add(b);
    if r.is_infinite() {
        // A sum that overflows when it is rounded to nearest may still round to
        // the largest number in another mode, which is no overflow.
        let fmt = if F::WIDTH == 32 { F32 } else { F64 };
        let [a, b] = [a, b].map(|value| bits_to_u64::<F>(value.to_bits()));
        return F::from_bits(u64_to_bits::<F>(sf_add(fmt, a, b, mode, flags)));
    }
    // Sign of an exact-zero sum: +0 in every mode except round-down, where it is
    // -0 -- unless both addends are +0 (a zero with that same sign is retained).
    if r.is_zero() && !r.is_sign_negative() && mode == RoundingMode::Rdn {
        let both_pos_zero =
            a.is_zero() && !a.is_sign_negative() && b.is_zero() && !b.is_sign_negative();
        if !both_pos_zero {
            return F::ZERO.neg();
        }
    }
    // Fast2Sum with the exact residual: a + b == r + e. Both differences are
    // exact when the operand with the larger magnitude comes first. Subtracting
    // the other one from `r` could overflow.
    let (large, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    let e = small.sub(r.sub(large));
    correct(r, e, mode, flags)
}

/// `a - b`.
pub fn sub<F: Sf>(a: F, b: F, mode: RoundingMode, flags: &mut u32) -> F {
    add(a, b.neg(), mode, flags)
}

// Multiply, divide, square-root and fused-multiply-add are provided by the
// functions with integer significands in `significand`, which round correctly in
// every mode including for subnormal results.

// ---------------------------------------------------------------------------
// Min / Max, comparisons, classify, sign-injection.
// ---------------------------------------------------------------------------

/// RISC-V `fmin` (returns the smaller; NaN handling: quiet NaN ignored, sNaN
/// raises NV; both NaN -> canonical; -0 < +0).
pub fn fmin<F: Sf>(a: F, b: F, flags: &mut u32) -> F {
    if a.signaling_nan() || b.signaling_nan() {
        *flags |= fflags::NV;
    }
    if a.is_nan() && b.is_nan() {
        return F::canon();
    }
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a.is_zero() && b.is_zero() {
        // -0 is less than +0
        return if a.is_sign_negative() { a } else { b };
    }
    if a < b { a } else { b }
}

/// RISC-V `fmax`.
pub fn fmax<F: Sf>(a: F, b: F, flags: &mut u32) -> F {
    if a.signaling_nan() || b.signaling_nan() {
        *flags |= fflags::NV;
    }
    if a.is_nan() && b.is_nan() {
        return F::canon();
    }
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a.is_zero() && b.is_zero() {
        return if a.is_sign_negative() { b } else { a };
    }
    if a > b { a } else { b }
}

/// `feq` (quiet: only sNaN raises NV).
pub fn feq<F: Sf>(a: F, b: F, flags: &mut u32) -> bool {
    if a.signaling_nan() || b.signaling_nan() {
        *flags |= fflags::NV;
    }
    if a.is_nan() || b.is_nan() {
        return false;
    }
    a == b
}

/// `flt` (signaling: any NaN raises NV).
pub fn flt<F: Sf>(a: F, b: F, flags: &mut u32) -> bool {
    if a.is_nan() || b.is_nan() {
        *flags |= fflags::NV;
        return false;
    }
    a < b
}

/// `fle` (signaling: any NaN raises NV).
pub fn fle<F: Sf>(a: F, b: F, flags: &mut u32) -> bool {
    if a.is_nan() || b.is_nan() {
        *flags |= fflags::NV;
        return false;
    }
    a <= b
}

/// `fclass` 10-bit classification mask.
pub fn fclass<F: Sf>(x: F) -> u64 {
    let neg = x.is_sign_negative();
    if x.is_nan() {
        return if x.signaling_nan() { 1 << 8 } else { 1 << 9 };
    }
    if x.is_infinite() {
        return if neg { 1 << 0 } else { 1 << 7 };
    }
    if x.is_zero() {
        return if neg { 1 << 3 } else { 1 << 4 };
    }
    let subnormal = x.abs() < F::min_normal();
    if subnormal {
        if neg { 1 << 2 } else { 1 << 5 }
    } else if neg {
        1 << 1
    } else {
        1 << 6
    }
}

// ---------------------------------------------------------------------------
// Zfa: NaN-propagating min/max, round-to-integral, quiet compares, fli, fcvtmod.
// ---------------------------------------------------------------------------

/// Zfa `fminm`: like `fmin` but a NaN operand yields the canonical NaN.
pub fn fminm<F: Sf>(a: F, b: F, flags: &mut u32) -> F {
    if a.signaling_nan() || b.signaling_nan() {
        *flags |= fflags::NV;
    }
    if a.is_nan() || b.is_nan() {
        return F::canon();
    }
    if a.is_zero() && b.is_zero() {
        return if a.is_sign_negative() { a } else { b };
    }
    if a < b { a } else { b }
}

/// Zfa `fmaxm`: like `fmax` but a NaN operand yields the canonical NaN.
pub fn fmaxm<F: Sf>(a: F, b: F, flags: &mut u32) -> F {
    if a.signaling_nan() || b.signaling_nan() {
        *flags |= fflags::NV;
    }
    if a.is_nan() || b.is_nan() {
        return F::canon();
    }
    if a.is_zero() && b.is_zero() {
        return if a.is_sign_negative() { b } else { a };
    }
    if a > b { a } else { b }
}

/// Zfa `fleq` — quiet `<=` (only a signaling NaN raises NV).
pub fn fleq<F: Sf>(a: F, b: F, flags: &mut u32) -> bool {
    if a.signaling_nan() || b.signaling_nan() {
        *flags |= fflags::NV;
    }
    if a.is_nan() || b.is_nan() {
        return false;
    }
    a <= b
}

/// Zfa `fltq` — quiet `<` (only a signaling NaN raises NV).
pub fn fltq<F: Sf>(a: F, b: F, flags: &mut u32) -> bool {
    if a.signaling_nan() || b.signaling_nan() {
        *flags |= fflags::NV;
    }
    if a.is_nan() || b.is_nan() {
        return false;
    }
    a < b
}

/// Zfa `fround`/`froundnx` — round to an integral value in the given mode.
/// `set_nx` (froundnx) raises NX when the result differs from the input.
pub fn fround<F: Sf>(x: F, mode: RoundingMode, set_nx: bool, flags: &mut u32) -> F {
    if x.is_nan() {
        if x.signaling_nan() {
            *flags |= fflags::NV;
        }
        return F::canon();
    }
    if x.is_infinite() || x.is_zero() {
        return x;
    }
    let r = x.round_integral(mode);
    if set_nx && r.to_bits() != x.to_bits() {
        *flags |= fflags::NX;
    }
    r
}

/// Zfa `fli` constant for table index `idx` (0..31) in format `fmt`.
pub fn fli(fmt: Fmt, idx: u8) -> u64 {
    // f64 values for indices 2..29; 0/1/30/31 are handled specially.
    const TBL: [f64; 32] = [
        -1.0,
        0.0, // 0: -1.0, 1: min normal (special)
        0.0000152587890625,
        0.000030517578125,
        0.00390625,
        0.0078125,
        0.0625,
        0.125, // 2^-16..2^-3
        0.25,
        0.3125,
        0.375,
        0.4375,
        0.5,
        0.625,
        0.75,
        0.875, // 8..15
        1.0,
        1.25,
        1.5,
        1.75,
        2.0,
        2.5,
        3.0,
        4.0, // 16..23
        8.0,
        16.0,
        128.0,
        256.0,
        32768.0,
        65536.0, // 24..29 (incl 2^15, 2^16)
        0.0,
        0.0, // 30: +inf, 31: qNaN (special)
    ];
    match idx & 31 {
        1 => fmt.pack(false, 1, 0), // minimum positive normal
        30 => fmt.pack_inf(false),  // +inf
        31 => fmt.canon(),          // canonical qNaN
        i => {
            let v = TBL[i as usize];
            match fmt.p {
                p if p == F64.p => v.to_bits(),
                p if p == F32.p => (v as f32).to_bits() as u64,
                _ => fcvt_round(F64, fmt, v.to_bits(), RoundingMode::Rne, &mut 0u32),
            }
        }
    }
}

/// Zfa `fcvtmod.w.d` — truncate a double toward zero, take the result modulo
/// 2^32 as a signed 32-bit value, sign-extended. NaN/inf -> 0 with NV; a dropped
/// fraction raises NX.
pub fn fcvtmod_w_d(x: f64, flags: &mut u32) -> u64 {
    if x.is_nan() || x.is_infinite() {
        *flags |= fflags::NV;
        return 0;
    }
    match decompose(F64, x.to_bits()) {
        Dec::Zero(_) => 0,
        Dec::Finite { sign, mant, exp } => {
            // Integer value V = mant * 2^exp; report V mod 2^32 sign-extended.
            // The fraction is inexact when any bit below 2^0 is dropped.
            let inexact = exp < 0 && (mant & ((1u64 << (-exp).min(63)) - 1)) != 0;
            // Invalid when the truncated value does not fit a signed 32-bit int.
            let msb_exp = (63 - (mant as u64).leading_zeros()) as i32 + exp;
            let out_of_range = if msb_exp >= 32 {
                true
            } else {
                let m = mant as i128;
                let v = if exp >= 0 {
                    m << exp
                } else {
                    m >> ((-exp) as u32).min(127)
                };
                let v = if sign { -v } else { v };
                !(v >= -(1i128 << 31) && v < (1i128 << 31))
            };
            // Invalid suppresses inexact (as with the saturating FCVT forms).
            if out_of_range {
                *flags |= fflags::NV;
            } else if inexact {
                *flags |= fflags::NX;
            }
            let m = mant as u128;
            let vmod: u32 = if exp >= 32 {
                0
            } else if exp >= 0 {
                ((m << exp) & 0xffff_ffff) as u32
            } else {
                let s = (-exp) as u32;
                if s >= 128 {
                    0
                } else {
                    ((m >> s) & 0xffff_ffff) as u32
                }
            };
            let r32 = if sign { vmod.wrapping_neg() } else { vmod };
            r32 as i32 as i64 as u64
        }
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// Conversions: float -> integer, integer -> float, and f64 <-> f32.
// ---------------------------------------------------------------------------

/// Convert a float to an integer. `signed`/`width` (8, 16, 32, or 64) select
/// the destination type; 32-bit scalar results are sign-extended to 64 bits per
/// the RISC-V convention (including unsigned forms). Out-of-range and NaN
/// inputs saturate and raise NV; in-range inexact results raise NX.
pub fn ftoi<F: Sf>(x: F, signed: bool, width: u32, mode: RoundingMode, flags: &mut u32) -> u64 {
    // NaN saturates to the maximum of the destination type.
    if x.is_nan() {
        *flags |= fflags::NV;
        return match (signed, width) {
            (true, 8) => i8::MAX as u64,
            (false, 8) => u8::MAX as u64,
            (true, 16) => i16::MAX as u64,
            (false, 16) => u16::MAX as u64,
            (true, 32) => i32::MAX as i64 as u64,
            (false, 32) => u32::MAX as i32 as i64 as u64, // sign-extend 0xffffffff
            (true, 64) => i64::MAX as u64,
            (false, 64) => u64::MAX,
            _ => 0,
        };
    }
    let intg = x.round_integral(mode);
    let inexact = (intg.to_bits() != x.to_bits()) && !(intg.is_zero() && x.is_zero());
    let v = intg.to_i128(); // saturates at i128 bounds for huge magnitudes

    macro_rules! finish {
        ($ok:expr) => {{
            if inexact {
                *flags |= fflags::NX;
            }
            $ok
        }};
    }

    match (signed, width) {
        (true, 8) => {
            if v < i8::MIN as i128 {
                *flags |= fflags::NV;
                i8::MIN as u64
            } else if v > i8::MAX as i128 {
                *flags |= fflags::NV;
                i8::MAX as u64
            } else {
                finish!(v as i8 as u64)
            }
        }
        (false, 8) => {
            if v < 0 {
                *flags |= fflags::NV;
                0
            } else if v > u8::MAX as i128 {
                *flags |= fflags::NV;
                u8::MAX as u64
            } else {
                finish!(v as u8 as u64)
            }
        }
        (true, 16) => {
            if v < i16::MIN as i128 {
                *flags |= fflags::NV;
                i16::MIN as u64
            } else if v > i16::MAX as i128 {
                *flags |= fflags::NV;
                i16::MAX as u64
            } else {
                finish!(v as i16 as u64)
            }
        }
        (false, 16) => {
            if v < 0 {
                *flags |= fflags::NV;
                0
            } else if v > u16::MAX as i128 {
                *flags |= fflags::NV;
                u16::MAX as u64
            } else {
                finish!(v as u16 as u64)
            }
        }
        (true, 32) => {
            if v < i32::MIN as i128 {
                *flags |= fflags::NV;
                i32::MIN as i64 as u64
            } else if v > i32::MAX as i128 {
                *flags |= fflags::NV;
                i32::MAX as i64 as u64
            } else {
                finish!(v as i32 as i64 as u64)
            }
        }
        (false, 32) => {
            if v < 0 {
                *flags |= fflags::NV;
                0
            } else if v > u32::MAX as i128 {
                *flags |= fflags::NV;
                u32::MAX as i32 as i64 as u64
            } else {
                finish!((v as u32) as i32 as i64 as u64)
            }
        }
        (true, 64) => {
            if v < i64::MIN as i128 {
                *flags |= fflags::NV;
                i64::MIN as u64
            } else if v > i64::MAX as i128 {
                *flags |= fflags::NV;
                i64::MAX as u64
            } else {
                finish!(v as i64 as u64)
            }
        }
        (false, 64) => {
            if v < 0 {
                *flags |= fflags::NV;
                0
            } else if v > u64::MAX as i128 {
                *flags |= fflags::NV;
                u64::MAX
            } else {
                finish!(v as u64)
            }
        }
        _ => 0,
    }
}

/// Convert an integer (already sign/zero-extended into `i128`) to a float,
/// rounding per `mode`. Integer-to-float never overflows the F/D exponent
/// range, so only NX can be raised.
pub fn itof<F: Sf>(v: i128, mode: RoundingMode, flags: &mut u32) -> F {
    if v == 0 {
        return F::ZERO; // +0.0
    }
    let r = F::from_i128(v); // round-to-nearest-even
    let r_int = r.to_i128();
    let delta = v - r_int; // exact integer residual
    if delta == 0 {
        return r;
    }
    *flags |= fflags::NX;
    let up = delta > 0;
    let (lo, hi) = if up {
        (r, next_up(r))
    } else {
        (next_down(r), r)
    };
    match mode {
        RoundingMode::Rtz => min_mag(lo, hi),
        RoundingMode::Rdn => lo,
        RoundingMode::Rup => hi,
        RoundingMode::Rmm => {
            let ulp = hi.to_i128() - lo.to_i128();
            if 2 * delta.unsigned_abs() as i128 == ulp {
                max_mag(lo, hi)
            } else {
                r
            }
        }
        _ => r,
    }
}

/// Narrow an `f64` to `f32` with rounding and flags.
pub fn f64_to_f32(x: f64, mode: RoundingMode, flags: &mut u32) -> u32 {
    if x.is_nan() {
        if x.signaling_nan() {
            *flags |= fflags::NV;
        }
        return CANONICAL_NAN_F32;
    }
    let nearest = x as f32;
    if f64::from(nearest) == x {
        return nearest.to_bits();
    }
    fcvt_round(F64, F32, x.to_bits(), mode, flags) as u32
}

/// Widen an `f32` to `f64` (always exact; only NV on sNaN).
pub fn f32_to_f64(x: f32, flags: &mut u32) -> u64 {
    if x.is_nan() {
        if x.signaling_nan() {
            *flags |= fflags::NV;
        }
        return CANONICAL_NAN_F64;
    }
    (x as f64).to_bits()
}
