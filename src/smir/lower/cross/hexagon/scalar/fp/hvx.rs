//! Inline IEEE HVX expressions. Products and additions operate on integer
//! significands until the single nearest-even rounding at the output.
use super::round::Finite;
use super::*;
use crate::smir::ir::ops::HvxBinary;

#[derive(Clone, Copy)]
struct Term {
    finite: Finite,
    infinite: Value,
    nan: Value,
}

impl Term {
    fn operand(e: &Expr, f: Format, bits: Value) -> Self {
        let v = Float::new(e, f, bits);
        Self {
            finite: v.finite(e),
            infinite: v.infinite(e),
            nan: v.nan(e),
        }
    }

    fn times(self, e: &Expr, other: Self) -> Self {
        let (x, y) = (self.finite, other.finite);
        let invalid = e.bin(
            Or,
            e.bin(And, self.infinite, e.cmp(Eq, y.significand, 0)),
            e.bin(And, other.infinite, e.cmp(Eq, x.significand, 0)),
        );
        Self {
            finite: Finite {
                negative: e.bin(Xor, x.negative, y.negative),
                significand: e.bin(Mul, x.significand, y.significand),
                exponent: e.bin(Add, x.exponent, y.exponent),
            },
            infinite: e.bin(Or, self.infinite, other.infinite),
            nan: e.bin(Or, invalid, e.bin(Or, self.nan, other.nan)),
        }
    }

    fn finish(self, e: &Expr, f: Format, second: Option<Self>, third: Option<Self>) -> Value {
        let mode = 0.into();
        let finite = match (second, third) {
            (Some(y), Some(z)) => sum3(e, self.finite, y.finite, z.finite),
            (Some(y), None) => self.finite.sum(e, y.finite, f, mode, 0.into()).bits,
            (None, _) => self.finite.round(e, f, mode, 0.into()).bits,
        };
        let mut sign = self.finite.negative;
        let mut inf = self.infinite;
        let mut nan = self.nan;
        for term in second.into_iter().chain(third) {
            let opposite = e.bin(
                And,
                e.bin(And, inf, term.infinite),
                e.bin(Xor, sign, term.finite.negative),
            );
            nan = e.bin(Or, nan, e.bin(Or, opposite, term.nan));
            sign = e.select(term.infinite, term.finite.negative, sign);
            inf = e.bin(Or, inf, term.infinite);
        }
        let infinity = e.select(sign, f.sign | f.inf, f.inf);
        e.select(nan, f.sign - 1, e.select(inf, infinity, finite))
    }
}

fn choose(e: &Expr, cond: Value, a: Finite, b: Finite) -> Finite {
    Finite {
        negative: e.select(cond, a.negative, b.negative),
        significand: e.select(cond, a.significand, b.significand),
        exponent: e.select(cond, a.exponent, b.exponent),
    }
}

// Order by the position of the leading bit. Use a sentinel below the
// smallest possible nonzero rank for a zero significand of either sign.
fn rank(e: &Expr, x: Finite) -> Value {
    e.select(
        x.significand,
        e.bin(Sub, x.exponent, e.clz(x.significand)),
        (-1024i64) as u64,
    )
}

fn order(e: &Expr, a: Finite, b: Finite) -> (Finite, Finite) {
    let greater = e.cmp(Sgt, rank(e, a), rank(e, b));
    (choose(e, greater, a, b), choose(e, greater, b, a))
}

fn sum3(e: &Expr, x: Finite, y: Finite, z: Finite) -> Value {
    let (a, b) = order(e, x, y);
    let (b, c) = order(e, b, z);
    let (a, b) = order(e, a, b);
    // If the gap is >= 27, |b| + |c| < 2^(leading_bit(a) - 25),
    // strictly below half an ulp even on the short side of a power
    // of two. Otherwise the leading sum needs at most 24+26+1 bits.
    let dominant = e.cmp(Sge, e.bin(Sub, rank(e, a), rank(e, b)), 27);
    let (mut pair, _) = a.unrounded_sum(e, b, 0.into());
    // Each aligned term starts at bit 61. The lowest occupied bit is
    // at least 61-23-26 = 12. Remove exact padding, leaving <=51 bits
    // ready for the final alignment, including catastrophic cancellation.
    pair.significand = e.bin(Shr, pair.significand, 12);
    pair.exponent = e.bin(Add, pair.exponent, 12);
    let sum = pair.sum(e, c, SINGLE, 0.into(), 0.into()).bits;
    e.select(dominant, a.round(e, SINGLE, 0.into(), 0.into()).bits, sum)
}

pub(in super::super) fn binary(
    e: &Expr,
    kind: HvxBinary,
    input: Format,
    output: Format,
    a: Value,
    b: Value,
    acc: Option<Value>,
) -> Value {
    let x = Term::operand(e, input, a);
    let mut y = Term::operand(e, input, b);
    if kind == HvxBinary::Multiply {
        let z = acc.map(|bits| Term::operand(e, output, bits));
        x.times(e, y).finish(e, output, z, None)
    } else {
        if kind == HvxBinary::Subtract {
            y.finite.negative = e.bin(Xor, y.finite.negative, 1);
        }
        x.finish(e, output, Some(y), None)
    }
}

pub(in super::super) fn dot(e: &Expr, a: [Value; 2], b: [Value; 2], acc: Option<Value>) -> Value {
    let product = |i: usize| Term::operand(e, HALF, a[i]).times(e, Term::operand(e, HALF, b[i]));
    let z = acc.map(|bits| Term::operand(e, SINGLE, bits));
    product(0).finish(e, SINGLE, Some(product(1)), z)
}
