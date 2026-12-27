//! Arithmetic with integer significands for every format.
//!
//! These operations need exact intermediate significands (up to twice the
//! precision for products) to round correctly in every mode and to detect
//! inexactness and underflow for subnormal results, which the round-to-nearest
//! arithmetic of the host cannot provide.

use super::{RoundingMode, fflags};

/// IEEE binary format parameters.
#[derive(Clone, Copy)]
pub struct Fmt {
    /// Precision in bits (significand including the implicit bit): 24 / 53.
    pub(super) p: u32,
    /// Exponent field width: 8 / 11.
    pub(super) exp_bits: u32,
}

/// Half precision (binary16).
pub const F16: Fmt = Fmt { p: 11, exp_bits: 5 };
/// Single precision (binary32).
pub const F32: Fmt = Fmt { p: 24, exp_bits: 8 };
/// Double precision (binary64).
pub const F64: Fmt = Fmt {
    p: 53,
    exp_bits: 11,
};

impl Fmt {
    #[inline]
    fn width(&self) -> u32 {
        self.p + self.exp_bits
    }
    #[inline]
    pub(super) fn bias(&self) -> i32 {
        (1 << (self.exp_bits - 1)) - 1
    }
    #[inline]
    fn mant_bits(&self) -> u32 {
        self.p - 1
    }
    #[inline]
    fn max_field(&self) -> u32 {
        (1 << self.exp_bits) - 1
    }
    #[inline]
    fn frac_mask(&self) -> u64 {
        (1u64 << self.mant_bits()) - 1
    }
    #[inline]
    fn sign_bit(&self) -> u64 {
        1u64 << (self.width() - 1)
    }
    /// Canonical quiet NaN.
    pub(super) fn canon(&self) -> u64 {
        ((self.max_field() as u64) << self.mant_bits()) | (1u64 << (self.mant_bits() - 1))
    }
    fn pack_zero(&self, sign: bool) -> u64 {
        if sign { self.sign_bit() } else { 0 }
    }
    pub(super) fn pack_inf(&self, sign: bool) -> u64 {
        self.pack_zero(sign) | ((self.max_field() as u64) << self.mant_bits())
    }
    fn pack_max(&self, sign: bool) -> u64 {
        self.pack_zero(sign)
            | (((self.max_field() - 1) as u64) << self.mant_bits())
            | self.frac_mask()
    }
    pub(super) fn pack(&self, sign: bool, field: u64, frac: u64) -> u64 {
        self.pack_zero(sign) | (field << self.mant_bits()) | (frac & self.frac_mask())
    }
}

/// A decomposed float operand.
pub(super) enum Dec {
    Zero(bool),
    Inf(bool),
    /// `signaling` true for an sNaN.
    Nan(bool),
    /// Finite nonzero: value = (-1)^sign * mant * 2^exp.
    Finite {
        sign: bool,
        mant: u64,
        exp: i32,
    },
}

pub(super) fn decompose(fmt: Fmt, bits: u64) -> Dec {
    let sign = (bits >> (fmt.width() - 1)) & 1 != 0;
    let field = ((bits >> fmt.mant_bits()) & (fmt.max_field() as u64)) as u32;
    let frac = bits & fmt.frac_mask();
    if field == fmt.max_field() {
        if frac == 0 {
            Dec::Inf(sign)
        } else {
            // signaling if the top fraction bit is clear
            Dec::Nan((frac >> (fmt.mant_bits() - 1)) & 1 == 0)
        }
    } else if field == 0 {
        if frac == 0 {
            Dec::Zero(sign)
        } else {
            Dec::Finite {
                sign,
                mant: frac,
                exp: 1 - fmt.bias() - fmt.mant_bits() as i32,
            }
        }
    } else {
        Dec::Finite {
            sign,
            mant: frac | (1u64 << fmt.mant_bits()),
            exp: field as i32 - fmt.bias() - fmt.mant_bits() as i32,
        }
    }
}

fn dec_sign(d: &Dec) -> bool {
    match d {
        Dec::Zero(s) | Dec::Inf(s) | Dec::Nan(s) => *s,
        Dec::Finite { sign, .. } => *sign,
    }
}

fn overflow_value(fmt: Fmt, sign: bool, mode: RoundingMode) -> u64 {
    match mode {
        RoundingMode::Rtz => fmt.pack_max(sign),
        RoundingMode::Rdn => {
            if sign {
                fmt.pack_inf(sign)
            } else {
                fmt.pack_max(sign)
            }
        }
        RoundingMode::Rup => {
            if sign {
                fmt.pack_max(sign)
            } else {
                fmt.pack_inf(sign)
            }
        }
        _ => fmt.pack_inf(sign),
    }
}

/// Whether rounding increments the significand of a magnitude. `guard` is the
/// first discarded bit and `sticky` the disjunction of the others.
fn rounds_up(mode: RoundingMode, sign: bool, is_odd: bool, guard: bool, sticky: bool) -> bool {
    match mode {
        RoundingMode::Rtz => false,
        RoundingMode::Rdn => sign && (guard || sticky),
        RoundingMode::Rup => !sign && (guard || sticky),
        RoundingMode::Rmm => guard,
        _ => guard && (sticky || is_odd),
    }
}

/// Round the value `(-1)^sign * mag * 2^exp` (plus extra `sticky_in` bits below
/// the LSB of `mag`) to `fmt`, setting NX/UF/OF.
fn round_pack(
    fmt: Fmt,
    sign: bool,
    mut mag: u128,
    mut exp: i32,
    sticky_in: bool,
    mode: RoundingMode,
    flags: &mut u32,
) -> u64 {
    if mag == 0 {
        if sticky_in {
            // an exact cancellation already produced zero with a tiny residual;
            // treat as inexact underflow to signed zero.
            *flags |= fflags::NX;
        }
        return fmt.pack_zero(sign);
    }
    let p = fmt.p as i32;
    let bias = fmt.bias();
    // Normalize the MSB of mag to bit 127.
    let lz = mag.leading_zeros();
    mag <<= lz;
    exp -= lz as i32;
    let e = 127 + exp; // unbiased exponent of the leading 1
    let mut biased = e + bias;
    let mut rshift = 128 - p;
    if biased < 1 {
        rshift += 1 - biased;
        biased = 0;
    }
    let (sig, guard, sticky) = if rshift > 128 {
        (0u128, 0u128, sticky_in || mag != 0)
    } else if rshift == 128 {
        // The guard bit is the MSB; everything below is sticky.
        let g = (mag >> 127) & 1;
        let low = (mag & ((1u128 << 127) - 1)) != 0;
        (0u128, g, sticky_in || low)
    } else {
        let g = (mag >> (rshift - 1)) & 1;
        let low = (mag & ((1u128 << (rshift - 1)) - 1)) != 0;
        (mag >> rshift, g, sticky_in || low)
    };
    let mut sigm = sig as u64;
    let inexact = guard != 0 || sticky;
    if rounds_up(mode, sign, sigm & 1 != 0, guard != 0, sticky) {
        sigm += 1;
    }
    if inexact {
        *flags |= fflags::NX;
    }

    if biased == 0 {
        // Subnormal candidate. RISC-V detects tininess after rounding with an
        // unbounded exponent, so the value is not tiny when the precision of
        // normal numbers rounds it up to the smallest one.
        let reaches_normal = e + bias == 0
            && mag >> (128 - p) == (1 << p) - 1
            && rounds_up(
                mode,
                sign,
                true,
                mag >> (127 - p) & 1 != 0,
                sticky_in || mag << (p + 1) != 0,
            );
        if inexact && !reaches_normal {
            *flags |= fflags::UF;
        }
        if sigm >> fmt.mant_bits() != 0 {
            return fmt.pack(sign, 1, 0);
        }
        return fmt.pack(sign, 0, sigm);
    }
    // Normal; a rounding carry can bump the significand to 2^p.
    if sigm >> fmt.p != 0 {
        sigm >>= 1;
        biased += 1;
    }
    if biased >= fmt.max_field() as i32 {
        *flags |= fflags::OF | fflags::NX;
        return overflow_value(fmt, sign, mode);
    }
    fmt.pack(sign, biased as u64, sigm & fmt.frac_mask())
}

/// Generic add: `a + b` in `fmt`.
pub fn sf_add(fmt: Fmt, a: u64, b: u64, mode: RoundingMode, flags: &mut u32) -> u64 {
    let (da, db) = (decompose(fmt, a), decompose(fmt, b));
    if matches!(da, Dec::Nan(_)) || matches!(db, Dec::Nan(_)) {
        if matches!(da, Dec::Nan(true)) || matches!(db, Dec::Nan(true)) {
            *flags |= fflags::NV;
        }
        return fmt.canon();
    }
    match (da, db) {
        (Dec::Inf(s1), Dec::Inf(s2)) => {
            if s1 != s2 {
                *flags |= fflags::NV;
                fmt.canon()
            } else {
                fmt.pack_inf(s1)
            }
        }
        (Dec::Inf(s), _) | (_, Dec::Inf(s)) => fmt.pack_inf(s),
        (Dec::Zero(s1), Dec::Zero(s2)) => {
            if s1 == s2 {
                fmt.pack_zero(s1)
            } else {
                fmt.pack_zero(mode == RoundingMode::Rdn)
            }
        }
        (Dec::Zero(_), _) => b,
        (_, Dec::Zero(_)) => a,
        (
            Dec::Finite {
                sign: s1,
                mant: m1,
                exp: e1,
            },
            Dec::Finite {
                sign: s2,
                mant: m2,
                exp: e2,
            },
        ) => add_wide(fmt, s1, m1 as u128, e1, s2, m2 as u128, e2, mode, flags),
        _ => unreachable!(),
    }
}

/// Generic subtract: `a - b` in `fmt`.
pub fn sf_sub(fmt: Fmt, a: u64, b: u64, mode: RoundingMode, flags: &mut u32) -> u64 {
    sf_add(fmt, a, b ^ fmt.sign_bit(), mode, flags)
}

/// Integer square root of a u128, returning `(floor(sqrt(n)), remainder != 0)`.
fn isqrt_u128(n: u128) -> (u128, bool) {
    if n == 0 {
        return (0, false);
    }
    let mut bit: u128 = 1u128 << (((127 - n.leading_zeros()) & !1) as u32);
    let mut res: u128 = 0;
    let mut rem = n;
    while bit != 0 {
        if rem >= res + bit {
            rem -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    (res, rem != 0)
}

/// `a * b` (soft-float).
pub fn sf_mul(fmt: Fmt, a: u64, b: u64, mode: RoundingMode, flags: &mut u32) -> u64 {
    let (da, db) = (decompose(fmt, a), decompose(fmt, b));
    if matches!(da, Dec::Nan(_)) || matches!(db, Dec::Nan(_)) {
        if matches!(da, Dec::Nan(true)) || matches!(db, Dec::Nan(true)) {
            *flags |= fflags::NV;
        }
        return fmt.canon();
    }
    let sign = dec_sign(&da) ^ dec_sign(&db);
    match (da, db) {
        (Dec::Inf(_), Dec::Zero(_)) | (Dec::Zero(_), Dec::Inf(_)) => {
            *flags |= fflags::NV;
            fmt.canon()
        }
        (Dec::Inf(_), _) | (_, Dec::Inf(_)) => fmt.pack_inf(sign),
        (Dec::Zero(_), _) | (_, Dec::Zero(_)) => fmt.pack_zero(sign),
        (
            Dec::Finite {
                mant: ma, exp: ea, ..
            },
            Dec::Finite {
                mant: mb, exp: eb, ..
            },
        ) => {
            let mag = (ma as u128) * (mb as u128);
            round_pack(fmt, sign, mag, ea + eb, false, mode, flags)
        }
        (Dec::Nan(_), _) | (_, Dec::Nan(_)) => unreachable!(),
    }
}

/// `a / b` (soft-float).
pub fn sf_div(fmt: Fmt, a: u64, b: u64, mode: RoundingMode, flags: &mut u32) -> u64 {
    let (da, db) = (decompose(fmt, a), decompose(fmt, b));
    if let Dec::Nan(s) = da {
        if s {
            *flags |= fflags::NV;
        }
        if let Dec::Nan(true) = db {
            *flags |= fflags::NV;
        }
        return fmt.canon();
    }
    if let Dec::Nan(s) = db {
        if s {
            *flags |= fflags::NV;
        }
        return fmt.canon();
    }
    let sign = dec_sign(&da) ^ dec_sign(&db);
    match (da, db) {
        (Dec::Inf(_), Dec::Inf(_)) | (Dec::Zero(_), Dec::Zero(_)) => {
            *flags |= fflags::NV;
            fmt.canon()
        }
        (Dec::Inf(_), _) => fmt.pack_inf(sign),
        (_, Dec::Inf(_)) => fmt.pack_zero(sign),
        (Dec::Zero(_), _) => fmt.pack_zero(sign),
        (_, Dec::Zero(_)) => {
            *flags |= fflags::DZ;
            fmt.pack_inf(sign)
        }
        (
            Dec::Finite {
                mant: ma,
                exp: mut ea,
                ..
            },
            Dec::Finite {
                mant: mb,
                exp: mut eb,
                ..
            },
        ) => {
            // Normalize both significands so their MSBs sit at bit 63; otherwise
            // a small (e.g. subnormal) dividend over a wide divisor yields a
            // quotient with too few significant bits to round correctly.
            let na = ma.leading_zeros();
            let nb = mb.leading_zeros();
            let ma = (ma as u128) << na;
            let mb = (mb as u128) << nb;
            ea -= na as i32;
            eb -= nb as i32;
            let num = ma << 64; // ma MSB at 63 -> num MSB at 127
            let q = num / mb;
            let sticky = (num % mb) != 0;
            round_pack(fmt, sign, q, ea - eb - 64, sticky, mode, flags)
        }
        _ => unreachable!(),
    }
}

/// `sqrt(a)` (soft-float).
pub fn sf_sqrt(fmt: Fmt, a: u64, mode: RoundingMode, flags: &mut u32) -> u64 {
    match decompose(fmt, a) {
        Dec::Nan(s) => {
            if s {
                *flags |= fflags::NV;
            }
            fmt.canon()
        }
        Dec::Zero(s) => fmt.pack_zero(s),
        Dec::Inf(false) => fmt.pack_inf(false),
        Dec::Inf(true) => {
            *flags |= fflags::NV;
            fmt.canon()
        }
        Dec::Finite { sign: true, .. } => {
            *flags |= fflags::NV;
            fmt.canon()
        }
        Dec::Finite {
            mant, exp: mut e, ..
        } => {
            let mut m = mant as u128;
            if e & 1 != 0 {
                m <<= 1;
                e -= 1;
            }
            // Scale up so the radicand has >= 2p+4 bits (so the root has >= p+2).
            let want = 2 * fmt.p + 4;
            let cur = 128 - m.leading_zeros();
            if cur < want {
                let mut s = want - cur;
                if s & 1 != 0 {
                    s += 1;
                }
                m <<= s;
                e -= s as i32;
            }
            let (root, rem) = isqrt_u128(m);
            round_pack(fmt, false, root, e / 2, rem, mode, flags)
        }
    }
}

/// `a * b + c` fused (soft-float, single rounding).
pub fn sf_fma(fmt: Fmt, a: u64, b: u64, c: u64, mode: RoundingMode, flags: &mut u32) -> u64 {
    let (da, db, dc) = (decompose(fmt, a), decompose(fmt, b), decompose(fmt, c));
    let a_zero = matches!(da, Dec::Zero(_));
    let b_zero = matches!(db, Dec::Zero(_));
    let a_inf = matches!(da, Dec::Inf(_));
    let b_inf = matches!(db, Dec::Inf(_));
    // A signaling NaN operand, or a 0*inf product, signals invalid -- the latter
    // even when the addend is a quiet NaN (IEEE 754-2008 7.2).
    let snan = matches!(da, Dec::Nan(true))
        || matches!(db, Dec::Nan(true))
        || matches!(dc, Dec::Nan(true));
    if snan || (a_zero && b_inf) || (b_zero && a_inf) {
        *flags |= fflags::NV;
    }
    if matches!(da, Dec::Nan(_)) || matches!(db, Dec::Nan(_)) || matches!(dc, Dec::Nan(_)) {
        return fmt.canon();
    }
    let psign = dec_sign(&da) ^ dec_sign(&db);
    // 0 * inf is invalid (NV already set above).
    if (a_zero && b_inf) || (b_zero && a_inf) {
        return fmt.canon();
    }
    if a_inf || b_inf {
        // product is +/-inf
        if let Dec::Inf(sc) = dc {
            if sc != psign {
                *flags |= fflags::NV;
                return fmt.canon();
            }
        }
        return fmt.pack_inf(psign);
    }
    if let Dec::Inf(sc) = dc {
        return fmt.pack_inf(sc);
    }
    // product is finite (possibly zero).
    if a_zero || b_zero {
        // product is +/-0; result is c (+ signed zero).
        return match dc {
            Dec::Zero(sc) => {
                // zero + zero
                if sc == psign {
                    fmt.pack_zero(sc)
                } else if mode == RoundingMode::Rdn {
                    fmt.pack_zero(true)
                } else {
                    fmt.pack_zero(false)
                }
            }
            _ => c,
        };
    }
    // Finite nonzero product + c.
    let (ma, ea) = fin(&da);
    let (mb, eb) = fin(&db);
    let pmant = (ma as u128) * (mb as u128);
    let pexp = ea + eb;
    match dc {
        Dec::Zero(_) => round_pack(fmt, psign, pmant, pexp, false, mode, flags),
        Dec::Finite {
            sign: sc,
            mant: mc,
            exp: ec,
        } => add_wide(fmt, psign, pmant, pexp, sc, mc as u128, ec, mode, flags),
        _ => unreachable!(),
    }
}

fn fin(d: &Dec) -> (u64, i32) {
    match d {
        Dec::Finite { mant, exp, .. } => (*mant, *exp),
        _ => (0, 0),
    }
}

/// Add two scaled magnitudes `(s1, m1*2^e1)` and `(s2, m2*2^e2)` exactly, then
/// round to `fmt`. `m1`/`m2` may be up to ~106-bit (product) significands.
#[allow(clippy::too_many_arguments)]
fn add_wide(
    fmt: Fmt,
    s1: bool,
    m1: u128,
    e1: i32,
    s2: bool,
    m2: u128,
    e2: i32,
    mode: RoundingMode,
    flags: &mut u32,
) -> u64 {
    // Order by value-exponent of the MSB so `hi` is the larger magnitude term.
    let v1 = e1 + (127 - m1.leading_zeros()) as i32;
    let v2 = e2 + (127 - m2.leading_zeros()) as i32;
    let ((sh, mh, eh), (sl, ml, el)) = if (v1, m1) >= (v2, m2) {
        ((s1, m1, e1), (s2, m2, e2))
    } else {
        ((s2, m2, e2), (s1, m1, e1))
    };
    // Normalize hi so its MSB sits at bit 120 (headroom for carry + guard bits).
    const TP: i32 = 120;
    let mh_msb = (127 - mh.leading_zeros()) as i32;
    let up = TP - mh_msb;
    let hm = if up >= 0 { mh << up } else { mh >> (-up) };
    let h_lsb = eh - up;
    // Align lo to hi's LSB exponent.
    let shift = el - h_lsb;
    let mut sticky = false;
    let lm = if shift >= 0 {
        if shift >= 128 {
            sticky = ml != 0;
            0
        } else {
            ml << shift
        }
    } else {
        let rs = (-shift) as u32;
        if rs >= 128 {
            sticky = ml != 0;
            0
        } else {
            sticky = (ml & ((1u128 << rs) - 1)) != 0;
            ml >> rs
        }
    };

    if sh == sl {
        round_pack(fmt, sh, hm + lm, h_lsb, sticky, mode, flags)
    } else {
        // Subtraction: embed the sticky as a borrow using two guard bits so the
        // result's low bits reflect "just below" the integer difference.
        let hm2 = hm << 2;
        let lm2 = (lm << 2) | (sticky as u128);
        if hm2 >= lm2 {
            let mag = hm2 - lm2;
            if mag == 0 {
                let neg = mode == RoundingMode::Rdn;
                return fmt.pack_zero(neg);
            }
            round_pack(fmt, sh, mag, h_lsb - 2, false, mode, flags)
        } else {
            round_pack(fmt, sl, lm2 - hm2, h_lsb - 2, false, mode, flags)
        }
    }
}

/// Generic float-to-float conversion (rounds when narrowing, exact when
/// widening).
pub fn fcvt_round(src: Fmt, dst: Fmt, bits: u64, mode: RoundingMode, flags: &mut u32) -> u64 {
    match decompose(src, bits) {
        Dec::Nan(sig) => {
            if sig {
                *flags |= fflags::NV;
            }
            dst.canon()
        }
        Dec::Inf(s) => dst.pack_inf(s),
        Dec::Zero(s) => dst.pack_zero(s),
        Dec::Finite { sign, mant, exp } => {
            round_pack(dst, sign, mant as u128, exp, false, mode, flags)
        }
    }
}

/// Generic integer-to-float conversion into `fmt`.
pub fn itof_fmt(fmt: Fmt, v: i128, mode: RoundingMode, flags: &mut u32) -> u64 {
    if v == 0 {
        return 0;
    }
    round_pack(fmt, v < 0, v.unsigned_abs(), 0, false, mode, flags)
}

/// Format-generic 10-bit classification mask.
pub fn fclass_bits(fmt: Fmt, bits: u64) -> u64 {
    match decompose(fmt, bits) {
        Dec::Nan(sig) => {
            if sig {
                1 << 8
            } else {
                1 << 9
            }
        }
        Dec::Inf(s) => {
            if s {
                1 << 0
            } else {
                1 << 7
            }
        }
        Dec::Zero(s) => {
            if s {
                1 << 3
            } else {
                1 << 4
            }
        }
        Dec::Finite { sign, mant, .. } => {
            let subnormal = mant < (1u64 << (fmt.p - 1));
            match (sign, subnormal) {
                (true, true) => 1 << 2,
                (false, true) => 1 << 5,
                (true, false) => 1 << 1,
                (false, false) => 1 << 6,
            }
        }
    }
}
