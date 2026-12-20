//! Exact alignment for scalar add/sub and fused single-precision products.
//! The larger term starts at bit 61, leaving one carry bit and one sign bit.
use super::round::{self, Finite};
use super::*;

impl Float {
    pub(super) fn zero(self, e: &Expr) -> Value {
        e.cmp(Eq, self.abs, 0)
    }
    pub(super) fn infinite(self, e: &Expr) -> Value {
        e.cmp(Eq, self.abs, self.format.inf)
    }
    pub(super) fn subnormal(self, e: &Expr) -> Value {
        e.bin(
            And,
            e.cmp(Ne, self.abs, 0),
            e.cmp(Ult, self.abs, 1u64 << self.format.fraction),
        )
    }
}

impl Outcome {
    /// Override both the result and all new flags for an exceptional path.
    pub(super) fn replace(
        self,
        e: &Expr,
        cond: Value,
        bits: impl Into<Value>,
        flags: impl Into<Value>,
    ) -> Self {
        Self {
            bits: e.select(cond, bits, self.bits),
            flags: e.select(cond, flags, self.flags),
        }
    }
}

impl Finite {
    // At most 53 significant bits, or 48 for a binary32 product. The
    // normalizing left shift is at least 9 and at most 62 (for zero).
    fn normalize(self, e: &Expr) -> Self {
        let shift = e.bin(Sub, e.clz(self.significand), 2);
        Self {
            negative: self.negative,
            significand: e.bin(Shl, self.significand, shift),
            exponent: e.bin(Sub, self.exponent, shift),
        }
    }

    fn align(self, e: &Expr, common: Value) -> (Value, Value) {
        let distance = e.bin(Sub, common, self.exponent);
        let kept = e.select(
            e.cmp(Ult, distance, 64),
            e.bin(Shr, self.significand, distance),
            0,
        );
        let lost = e.cmp(Ne, e.bin(Shl, kept, distance), self.significand);
        (e.select(self.negative, e.negate(kept), kept), lost)
    }

    /// The sum fits in a signed word. Cancellation of nearby operands is
    /// exact. If alignment discards any bit, the exponent gap is >= 10,
    /// so at most one leading bit can cancel. At least eight extra bits
    /// remain for a single correctly rounded binary64 result.
    pub(super) fn sum(
        self,
        e: &Expr,
        other: Self,
        f: Format,
        mode: Value,
        scale: Value,
    ) -> Outcome {
        let (mut value, sticky) = self.unrounded_sum(e, other, mode);
        value.exponent = e.bin(Add, value.exponent, scale);
        value.round(e, f, mode, sticky)
    }

    /// Align and add without applying the destination format. A caller
    /// that combines another term must account for the sticky tail.
    pub(super) fn unrounded_sum(self, e: &Expr, other: Self, mode: Value) -> (Self, Value) {
        let a = self.normalize(e);
        let b = other.normalize(e);
        let largest = e.select(e.cmp(Sgt, a.exponent, b.exponent), a.exponent, b.exponent);
        let common = e.select(
            a.significand,
            e.select(b.significand, largest, a.exponent),
            b.exponent,
        );
        let (left, tail_a) = a.align(e, common);
        let (right, tail_b) = b.align(e, common);
        let signed = e.bin(Add, left, right);
        let negative = e.bit(signed, 63);
        let magnitude = e.select(negative, e.negate(signed), signed);
        // Only the smaller operand can have lost bits. For a negative
        // residual relative to the magnitude, borrow one low unit so
        // the remaining sticky tail always increases the magnitude.
        let sticky = e.bin(Or, tail_a, tail_b);
        let opposite = e.bin(Xor, negative, e.select(tail_a, a.negative, b.negative));
        let significand = e.bin(Sub, magnitude, e.bin(And, sticky, opposite));
        let zero = e.cmp(Eq, e.bin(Or, significand, sticky), 0);
        let zero_sign = e.select(
            e.cmp(Eq, a.negative, b.negative),
            a.negative,
            e.cmp(Eq, mode, 2),
        );
        (
            Self {
                negative: e.select(zero, zero_sign, negative),
                significand,
                exponent: common,
            },
            sticky,
        )
    }
}

pub(super) fn add(e: &Expr, f: Format, a: Value, b: Value, subtract: bool) -> Outcome {
    let x = Float::new(e, f, a);
    let y = Float::new(e, f, if subtract { e.bin(Xor, b, f.sign) } else { b });
    let sum = x.finite(e).sum(e, y.finite(e), f, round::mode(e), 0.into());
    let inf_x = x.infinite(e);
    let inf_y = y.infinite(e);
    let opposite = e.bin(
        And,
        e.bin(And, inf_x, inf_y),
        e.cmp(Ne, x.negative, y.negative),
    );
    let invalid = e.bin(Or, opposite, e.bin(Or, x.signaling(e), y.signaling(e)));
    let nan = e.bin(Or, opposite, e.bin(Or, x.nan(e), y.nan(e)));
    sum.replace(e, e.bin(Or, inf_x, inf_y), e.select(inf_x, x.raw, y.raw), 0)
        .replace(e, nan, f.nan(), flag(e, invalid, USR_FPINVF))
}
