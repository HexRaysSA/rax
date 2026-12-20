//! Round an unsigned significand times a signed power of two. A sticky
//! bit records a discarded nonzero tail below the least significant bit.
use super::*;

pub(super) fn mode(e: &Expr) -> Value {
    let usr = VReg::Arch(ArchReg::Hexagon(HexagonReg::Usr));
    e.bin(And, e.bin(Shr, usr, 22), 3)
}

pub(super) fn outward(e: &Expr, mode: Value, negative: Value) -> Value {
    // Round down increases a negative magnitude, round up a positive one.
    e.cmp(Eq, mode, e.select(negative, 2, 3))
}

/// A positive distance divides by 2^distance, a negative one shifts left.
/// The caller either bounds the left shift or rejects the overflow.
/// Return the rounded magnitude and a one-bit inexact indication.
pub(super) fn shift(
    e: &Expr,
    value: Value,
    distance: Value,
    negative: Value,
    mode: Value,
    sticky: Value,
) -> (Value, Value) {
    let kept = e.select(e.cmp(Ult, distance, 64), e.bin(Shr, value, distance), 0);
    // For exactly 64 the guard is bit 63. Beyond 64 the guard is
    // zero and every nonzero input bit contributes to the sticky tail.
    let below_guard = e.bin(Sub, distance, 1);
    let half = e.select(e.cmp(Ult, below_guard, 64), e.bin(Shl, 1, below_guard), 0);
    let guard = e.cmp(Ne, e.bin(And, value, half), 0);
    let tail = e.bin(And, value, e.bin(Sub, half, 1));
    let below = e.bin(
        Or,
        sticky,
        e.bin(And, e.cmp(Ne, distance, 0), e.cmp(Ne, tail, 0)),
    );
    let inexact = e.bin(Or, guard, below);
    let nearest = e.bin(And, guard, e.bin(Or, below, e.bin(And, kept, 1)));
    let directed = e.bin(And, inexact, outward(e, mode, negative));
    let increment = e.select(e.cmp(Eq, mode, 0), nearest, directed);
    let right = e.bin(Add, kept, increment);
    let left = e.bin(Shl, value, e.negate(distance));
    let grow = e.cmp(Slt, distance, 0);
    (e.select(grow, left, right), e.select(grow, sticky, inexact))
}

#[derive(Clone, Copy)]
pub(super) struct Finite {
    pub(super) negative: Value,
    pub(super) significand: Value,
    pub(super) exponent: Value,
}

impl Float {
    pub(super) fn finite(self, e: &Expr) -> Finite {
        let f = self.format;
        let hidden = 1u64 << f.fraction;
        let field = e.bin(Shr, self.abs, u64::from(f.fraction));
        let fraction = e.bin(And, self.abs, hidden - 1);
        let significand = e.bin(Or, fraction, e.select(field, hidden, 0));
        let exponent = e.bin(
            Sub,
            e.select(field, field, 1),
            f.bias as u64 + u64::from(f.fraction),
        );
        Finite {
            negative: self.negative,
            significand,
            exponent,
        }
    }
}

impl Finite {
    pub(super) fn round(self, e: &Expr, f: Format, mode: Value, sticky: Value) -> Outcome {
        let Self {
            negative,
            significand,
            exponent,
        } = self;
        let sign = e.select(negative, f.sign, 0);
        let zero = e.cmp(Eq, e.bin(Or, significand, sticky), 0);
        let top = e.bin(Add, e.bin(Sub, 63, e.clz(significand)), exponent);
        let minimum = (1 - f.bias) as u64;
        let tiny = e.cmp(Slt, top, minimum);
        // Combine the precision and gradual-underflow shifts. Tininess
        // is detected before rounding, including a carry to min-normal.
        let low = e.bin(Sub, e.select(tiny, minimum, top), u64::from(f.fraction));
        let (rounded, inexact) = shift(
            e,
            significand,
            e.bin(Sub, low, exponent),
            negative,
            mode,
            sticky,
        );
        let carry = e.cmp(Uge, rounded, 2u64 << f.fraction);
        let overflow = e.cmp(Sgt, e.bin(Add, top, carry), f.bias as u64);
        let infinite = e.bin(Or, e.cmp(Eq, mode, 0), outward(e, mode, negative));
        let limit = e.select(infinite, f.inf, f.inf - 1);

        // Add the hidden bit back into (biased_exponent - 1). A rounding
        // carry then increments the exponent without a second rounding.
        let biased = e.bin(Add, top, (f.bias - 1) as u64);
        let normal = e.bin(Add, e.bin(Shl, biased, u64::from(f.fraction)), rounded);
        let magnitude = e.select(overflow, limit, e.select(tiny, rounded, normal));
        let bits = e.bin(Or, sign, e.select(zero, 0, magnitude));
        let lost = e.bin(
            Or,
            flag(e, inexact, USR_FPINPF),
            flag(e, e.bin(And, tiny, inexact), USR_FPUNFF),
        );
        let flags = e.select(overflow, u64::from(USR_FPOVFF | USR_FPINPF), lost);
        Outcome {
            bits,
            flags: e.select(zero, 0, flags),
        }
    }
}
