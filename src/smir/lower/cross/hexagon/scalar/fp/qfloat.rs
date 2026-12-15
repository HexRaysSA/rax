//! Decode the signed stored fraction, restore the odd bit and retain
//! the full exponent range of an HVX QFloat conversion (V69 HVX §4.6).
use super::*;
use crate::isa::hexagon::fp::qfloat::QFormat;

fn decode(e: &Expr, raw: Value, q: QFormat) -> (Value, Value) {
    let sign_shift = 64 - q.bits();
    let signed = e.bin(
        Sar,
        e.bin(Shl, raw, u64::from(sign_shift)),
        u64::from(sign_shift + q.exponent_bits - 1),
    );
    let significand = e.bin(Or, signed, 1);
    let exponent = e.bin(
        Sub,
        e.bin(And, raw, u64::from(q.exponent_mask())),
        q.bias as u64,
    );
    (significand, exponent)
}

pub(in super::super) fn to_ieee(e: &Expr, raw: Value, q: QFormat, dst: Format) -> Value {
    let (signed, exp) = decode(e, raw, q);
    let negative = e.bit(signed, 63);
    let magnitude = e.select(negative, e.negate(signed), signed);
    let bottom = e.bin(Sub, exp, u64::from(q.fraction));
    let top = e.bin(Add, bottom, e.bin(Sub, 63, e.clz(magnitude)));
    let minimum = (1 - dst.bias) as u64;
    let top = e.select(e.cmp(Slt, top, minimum), minimum, top);
    let distance = e.bin(Sub, e.bin(Sub, top, u64::from(dst.fraction)), bottom);
    let (rounded, _) = round::shift(e, magnitude, distance, negative, 0.into(), 0.into());
    // Add back the hidden bit as part of the rounded significand.
    // The highest exponent field remains usable up to sign-1.
    let base = e.bin(
        Shl,
        e.bin(Add, top, (dst.bias - 1) as u64),
        u64::from(dst.fraction),
    );
    let packed = e.bin(Add, base, rounded);
    e.bin(
        Or,
        e.select(negative, dst.sign, 0),
        e.select(e.cmp(Uge, packed, dst.sign), dst.sign - 1, packed),
    )
}

use crate::isa::hexagon::fp::qfloat::GUARD;
use crate::smir::ir::ops::{HvxBinary, HvxQInputs};

#[derive(Clone, Copy)]
struct Operand {
    sig: Value,
    exp: Value,
    negative: Value,
}

impl Operand {
    fn new(e: &Expr, raw: Value, q: QFormat, ieee: bool) -> Self {
        if ieee {
            // The all-ones exponent is numeric in this operand format.
            let f = if q.bits() == 16 { HALF } else { SINGLE };
            let v = Float::new(e, f, raw).finite(e);
            Self {
                sig: v.significand,
                exp: e.bin(Add, v.exponent, u64::from(q.fraction)),
                negative: v.negative,
            }
        } else {
            let (sig, exp) = decode(e, raw, q);
            Self {
                sig,
                exp,
                negative: 0.into(),
            }
        }
    }

    fn common(self, e: &Expr, other: Self, q: QFormat) -> Value {
        let first = e.cmp(Sgt, self.exp, other.exp);
        let larger = e.select(first, self.exp, other.exp);
        let smaller = e.select(first, other.exp, self.exp);
        let sig = e.select(first, self.sig, other.sig);
        let magnitude = e.select(e.bit(sig, 63), e.negate(sig), sig);
        let top = e.bin(Sub, 63 - u64::from(q.fraction), e.clz(magnitude));
        let adjusted = e.bin(Add, larger, top);
        e.select(e.cmp(Sgt, adjusted, smaller), adjusted, smaller)
    }

    fn align(self, e: &Expr, exp: Value, negate: Value) -> Value {
        let v = e.select(negate, e.negate(self.sig), self.sig);
        let distance = e.bin(Sub, e.bin(Sub, exp, self.exp), u64::from(GUARD));
        // A right shift beyond the word leaves the sign and one odd
        // residual bit. Never let a host's six-bit count wrap to zero.
        let small = e.cmp(Ult, distance, 64);
        let kept = e.bin(Sar, v, e.select(small, distance, 63));
        let restored = e.select(small, e.bin(Shl, kept, distance), 0);
        let right = e.bin(Or, kept, e.cmp(Ne, restored, v));
        e.select(
            e.cmp(Sgt, distance, 0),
            right,
            e.bin(Shl, v, e.negate(distance)),
        )
    }
}

pub(in super::super) fn binary(
    e: &Expr,
    kind: HvxBinary,
    inputs: HvxQInputs,
    from: QFormat,
    to: QFormat,
    a: Value,
    b: Value,
) -> Value {
    let x = Operand::new(e, a, from, inputs == HvxQInputs::Ieee);
    let y = Operand::new(e, b, from, inputs != HvxQInputs::QFloat);
    let (value, exp, flip) = if kind == HvxBinary::Multiply {
        let extra = GUARD + to.fraction - 2 * from.fraction;
        let product = e.bin(Shl, e.bin(Mul, x.sig, y.sig), u64::from(extra));
        (
            product,
            e.bin(Add, x.exp, y.exp),
            e.bin(Xor, x.negative, y.negative),
        )
    } else {
        let exp = x.common(e, y, from);
        let negative = e.bin(Xor, y.negative, u64::from(kind == HvxBinary::Subtract));
        let flip = e.bin(And, x.negative, negative);
        let left = x.align(e, exp, e.bin(Xor, x.negative, flip));
        let right = y.align(e, exp, e.bin(Xor, negative, flip));
        (e.bin(Add, left, right), exp, flip)
    };
    let packed = round_odd(e, value, exp, to);
    e.bin(
        Xor,
        packed,
        e.select(flip, u64::from(to.fraction_mask()), 0),
    )
}

fn round_odd(e: &Expr, value: Value, exp: Value, q: QFormat) -> Value {
    const UNIT: u64 = 1 << GUARD;
    let maximum = (q.bias + 1) as u64;
    let min_minus_one = (-q.bias - 1) as u64;
    let limit = (2 * UNIT) << q.fraction;
    let carry = e.bin(
        Or,
        e.cmp(Slt, value, limit.wrapping_neg()),
        e.cmp(Sge, value, limit),
    );
    let high = e.cmp(Eq, exp, maximum);
    let scale = e.bin(Or, carry, e.cmp(Eq, exp, min_minus_one));
    let sig = e.bin(Sar, value, scale);
    let group = e.bin(Sar, sig, u64::from(GUARD + 2));
    let rem = e.bin(And, sig, 4 * UNIT - 1);
    // Compare scaled integers, preserving which side of a threshold a
    // negative or very small residual lies on. No host FP mode is consulted.
    let fixed = e.bin(Or, scale, high);
    let middle = e.bin(
        And,
        e.cmp(Ugt, rem, 3 * UNIT / 2),
        e.cmp(Ule, rem, 5 * UNIT / 2),
    );
    let next = e.bin(And, e.cmp(Eq, fixed, 0), middle);
    let above = e.cmp(Ugt, rem, e.select(fixed, 2 * UNIT, 5 * UNIT / 2));
    let stored = e.select(next, group, e.bin(Or, e.bin(Shl, group, 1), above));
    let exponent = e.bin(Add, e.bin(Add, exp, q.bias as u64), e.bin(Or, scale, next));
    let fraction = e.bin(
        And,
        e.bin(Shl, stored, u64::from(q.exponent_bits)),
        u64::from(q.fraction_mask()),
    );
    let packed = e.bin(Or, fraction, exponent);
    let negative = e.bit(value, 63);
    let overflow = e.bin(Or, e.cmp(Sgt, exp, maximum), e.bin(And, high, carry));
    let sign = 1u64 << (q.bits() - 1);
    let saturated = e.select(negative, sign | u64::from(q.exponent_mask()), sign - 1);
    let tiny = e.select(negative, u64::from(q.fraction_mask()), 0);
    let bounded = e.select(
        e.cmp(Slt, exp, min_minus_one),
        tiny,
        e.select(overflow, saturated, packed),
    );
    e.select(e.cmp(Eq, value, 0), 0, bounded)
}
