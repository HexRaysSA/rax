//! Single-precision multiply / fused multiply-add and double-precision
//! partial products. All arithmetic here operates on integer significands.
use super::round::{self, Finite};
use super::*;

pub(super) enum Accumulate {
    None,
    Fused {
        acc: Value,
        subtract: bool,
        library: bool,
    },
    Scaled {
        acc: Value,
        scale: Value,
    },
}

pub(super) fn single(e: &Expr, a: Value, b: Value, kind: Accumulate) -> Outcome {
    let (acc, subtract, library, scale) = match kind {
        Accumulate::None => (None, false, false, None),
        Accumulate::Fused {
            acc,
            subtract,
            library,
        } => (Some(acc), subtract, library, None),
        Accumulate::Scaled { acc, scale } => (Some(acc), false, false, Some(scale)),
    };
    let f = SINGLE;
    let mode = if library { 0.into() } else { round::mode(e) };
    let x = Float::new(e, f, a);
    let y = Float::new(e, f, b);
    let z = Float::new(e, f, acc.unwrap_or_else(|| 0.into()));
    let left = x.finite(e);
    let right = y.finite(e);
    let negative = e.bin(Xor, e.bin(Xor, x.negative, y.negative), u64::from(subtract));
    let product = Finite {
        negative,
        significand: e.bin(Mul, left.significand, right.significand),
        exponent: e.bin(Add, left.exponent, right.exponent),
    };
    // Scaling acts on the exact sum. A multiply with no accumulator
    // preserves the sign of a zero product under every rounding mode.
    let mut result = if acc.is_some() {
        let adjustment = scale.map_or_else(|| 0.into(), |v| e.bin(Sar, e.bin(Shl, v, 56), 56));
        product.sum(e, z.finite(e), f, mode, adjustment)
    } else {
        product.round(e, f, mode, 0.into())
    };
    if library {
        // A finite-input library overflow returns signed max-finite.
        let overflow = e.cmp(Eq, e.bin(And, result.bits, f.sign - 1), f.inf);
        result.bits = e.bin(Sub, result.bits, overflow);
    }
    let zero_x = x.zero(e);
    let zero_y = y.zero(e);
    if library || scale.is_some() {
        // The signed accumulator wins only for a true zero product.
        // Infinity and NaN cases take precedence below.
        let both_zero = e.bin(And, z.zero(e), e.bin(Or, zero_x, zero_y));
        result = result.replace(e, both_zero, z.raw, 0);
    }
    let inf_x = x.infinite(e);
    let inf_y = y.infinite(e);
    let inf_z = z.infinite(e);
    let inf_product = e.bin(Or, inf_x, inf_y);
    let opposite = e.bin(
        And,
        e.bin(And, inf_product, inf_z),
        e.bin(Xor, negative, z.negative),
    );
    let inf = e.select(negative, f.sign | f.inf, f.inf);
    result = result
        .replace(e, inf_z, z.raw, 0)
        .replace(e, inf_product, inf, 0)
        .replace(
            e,
            opposite,
            if library { 0 } else { f.nan() },
            u64::from(USR_FPINVF),
        );

    let invalid = e.bin(Or, e.bin(And, inf_x, zero_y), e.bin(And, inf_y, zero_x));
    let nan = e.bin(Or, e.bin(Or, x.nan(e), y.nan(e)), z.nan(e));
    let signaling = e.bin(
        Or,
        e.bin(Or, x.signaling(e), y.signaling(e)),
        z.signaling(e),
    );
    result = result.replace(
        e,
        e.bin(Or, nan, invalid),
        f.nan(),
        flag(e, e.bin(Or, invalid, signaling), USR_FPINVF),
    );
    if library {
        result.flags = 0.into();
    }
    result
}

fn fixup(e: &Expr, x: Float, y: Float) -> Outcome {
    let large = |v: Float| {
        e.bin(
            And,
            e.cmp(Uge, v.abs, 512u64 << 52),
            e.cmp(Ult, v.abs, DOUBLE.inf),
        )
    };
    let grow = e.bin(And, x.subnormal(e), large(y));
    let shrink = e.bin(And, y.subnormal(e), large(x));
    let mut scaled = x.finite(e);
    scaled.exponent = e.bin(Add, scaled.exponent, e.select(grow, 52, (-52i64) as u64));
    let result = scaled.round(e, DOUBLE, 0.into(), 0.into());
    // A selected adjustment is exact and cannot overflow or underflow.
    Outcome {
        bits: e.select(e.bin(Or, grow, shrink), result.bits, x.raw),
        flags: 0.into(),
    }
}

pub(super) fn double(e: &Expr, op: HexDfOp, a: Value, b: Value, acc: Value) -> Outcome {
    let f = DOUBLE;
    let x = Float::new(e, f, a);
    let y = Float::new(e, f, b);
    if op == HexDfOp::DfMpyFix {
        return fixup(e, x, y);
    }
    let mode = round::mode(e);
    let negative = e.bin(Xor, x.negative, y.negative);
    let sign = e.select(negative, f.sign, 0);
    let left = x.finite(e);
    let right = y.finite(e);
    // The exact normal significand is (hi_x * hi_y << 64) + (Rxx << 31).
    // Remove 44 bits, keeping all 42 product bits and Rxx[63:13]. The
    // retained sum fits in 63 bits and has its leading bit at 60 or
    // above, leaving at least 8 extra bits for binary64 rounding.
    let product = e.bin(
        Mul,
        e.bin(Shr, left.significand, 32),
        e.bin(Shr, right.significand, 32),
    );
    let combined = Finite {
        negative,
        significand: e.bin(Add, e.bin(Shl, product, 20), e.bin(Shr, acc, 13)),
        exponent: e.bin(Add, e.bin(Add, left.exponent, right.exponent), 44),
    };
    let sticky = e.cmp(Ne, e.bin(And, acc, 0x1fff), 0);
    let result = combined.round(e, f, mode, sticky);
    let subnormal = e.bin(Or, x.subnormal(e), y.subnormal(e));
    let tiny = e.bin(Or, sign, round::outward(e, mode, negative));
    let zero = e.bin(Or, x.zero(e), y.zero(e));
    let inf = e.bin(Or, x.infinite(e), y.infinite(e));
    let nan = e.bin(Or, x.nan(e), y.nan(e));
    let invalid = e.bin(Or, x.signaling(e), y.signaling(e));
    result
        .replace(e, subnormal, tiny, u64::from(USR_FPUNFF | USR_FPINPF))
        .replace(e, zero, sign, 0)
        .replace(e, inf, e.bin(Or, sign, f.inf), 0)
        .replace(e, e.bin(And, zero, inf), f.nan(), u64::from(USR_FPINVF))
        .replace(e, nan, f.nan(), flag(e, invalid, USR_FPINVF))
}
