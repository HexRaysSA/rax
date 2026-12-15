//! V69 pp. 494, 497 and 504. Seed results and fixups share the same
//! extreme-operand decisions and produce a full-byte adjustment predicate.
use super::*;
use crate::isa::hexagon::fp::{INVSQRT_LOOKUP, RECIP_LOOKUP};
use HexFpRecipKind::*;

const ONE: u64 = 0x3f80_0000;

/// Pack eight bytes per immediate. Index bits 3..6 select a word in four
/// stages. Bits 0..2 select a byte. No input is used as a host address.
fn lookup(e: &Expr, table: &[u8; 128], index: Value) -> Value {
    let mut words: [Value; 16] = std::array::from_fn(|i| {
        u64::from_le_bytes(std::array::from_fn(|j| table[i * 8 + j])).into()
    });
    let mut count = 16;
    for bit in 3..7 {
        let choice = e.bit(index, bit);
        count /= 2;
        for i in 0..count {
            words[i] = e.select(choice, words[2 * i + 1], words[2 * i]);
        }
    }
    let shift = e.bin(Shl, e.bin(And, index, 7), 3);
    e.bin(And, e.bin(Shr, words[0], shift), 0xff)
}

fn exponent(e: &Expr, bits: Value) -> Value {
    e.bin(And, e.bin(Shr, bits, 23), 0xff)
}

fn scale(e: &Expr, x: Float, adjustment: Value) -> Outcome {
    let mut value = x.finite(e);
    value.exponent = e.bin(Add, value.exponent, adjustment);
    value.round(e, SINGLE, round::mode(e), 0.into())
}

fn seed(e: &Expr, bits: Value, inverse_sqrt: bool) -> Value {
    let raw = exponent(e, bits);
    let (mantissa, field) = if inverse_sqrt {
        let index = e.bin(Shr, bits, 17);
        let half = e.bin(Sar, e.bin(Sub, raw, 127), 1);
        let mant = e.bin(Shl, lookup(e, &INVSQRT_LOOKUP, index), 15);
        (mant, e.bin(Sub, 126, half))
    } else {
        let index = e.bin(Shr, bits, 16);
        let mant = e.bin(Shl, lookup(e, &RECIP_LOOKUP, index), 15);
        (e.bin(Or, mant, 1), e.bin(Sub, 253, raw))
    };
    let sign = e.bin(And, bits, SINGLE.sign);
    let encoded = e.bin(Shl, e.bin(And, field, 0xff), 23);
    e.bin(Or, sign, e.bin(Or, encoded, mantissa))
}

fn inverse_sqrt(e: &Expr, x: Float, want_seed: bool) -> (Outcome, Option<Value>) {
    let small = e.cmp(Ule, exponent(e, x.raw), 24);
    let adjusted = scale(e, x, e.select(small, 64, 0));
    let bits = if want_seed {
        seed(e, adjusted.bits, true)
    } else {
        adjusted.bits
    };
    let zero = x.zero(e);
    let inf = x.infinite(e);
    let nan = x.nan(e);
    let negative = e.bin(And, x.negative, e.cmp(Ne, x.abs, 0));
    let result = Outcome {
        bits,
        flags: adjusted.flags,
    }
    .replace(e, inf, SINGLE.inf | SINGLE.sign, 0)
    .replace(e, negative, SINGLE.nan(), u64::from(USR_FPINVF))
    .replace(e, nan, SINGLE.nan(), flag(e, x.signaling(e), USR_FPINVF))
    .replace(e, zero, if want_seed { ONE.into() } else { x.raw }, 0);
    let pred = want_seed.then(|| {
        let positive_finite = e.bin(And, e.cmp(Ugt, x.raw, 0), e.cmp(Ult, x.raw, SINGLE.inf));
        e.select(e.bin(And, positive_finite, small), 0xe0, 0)
    });
    (result, pred)
}

fn reciprocal(e: &Expr, x: Float, y: Float, kind: HexFpRecipKind) -> (Outcome, Option<Value>) {
    let n = exponent(e, x.raw);
    let d = exponent(e, y.raw);
    let delta = e.bin(Add, e.bin(Sub, n, d), 127);
    let tiny = e.cmp(Sle, delta, 23);
    let large = e.cmp(Sgt, delta, 230);
    // Extreme quotient takes precedence over either operand's range.
    let common = e.select(
        e.cmp(Ule, n, 25),
        64,
        e.select(
            e.cmp(Ule, d, 1),
            32,
            e.select(e.cmp(Ugt, d, 252), (-32i64) as u64, 0),
        ),
    );
    let numerator = scale(
        e,
        x,
        e.select(tiny, 64, e.select(large, (-32i64) as u64, common)),
    );
    let denominator = scale(
        e,
        y,
        e.select(tiny, (-64i64) as u64, e.select(large, 32, common)),
    );
    let bits = match kind {
        SfFixupN => numerator.bits,
        SfFixupD => denominator.bits,
        _ => seed(e, denominator.bits, false),
    };
    let zero_x = x.zero(e);
    let zero_y = y.zero(e);
    let inf_x = x.infinite(e);
    let inf_y = y.infinite(e);
    let nan = e.bin(Or, x.nan(e), y.nan(e));
    let invalid = e.bin(Or, e.bin(And, inf_x, inf_y), e.bin(And, zero_x, zero_y));
    let special = e.bin(Or, e.bin(Or, zero_x, zero_y), e.bin(Or, inf_x, inf_y));
    let substitute = if kind == SfFixupN {
        let sign = e.bin(And, e.bin(Xor, x.raw, y.raw), SINGLE.sign);
        e.bin(Or, sign, e.select(e.bin(Or, zero_y, inf_x), SINGLE.inf, 0))
    } else {
        ONE.into()
    };
    let divide_by_zero = e.bin(And, zero_y, e.cmp(Eq, inf_x, 0));
    let signaling = e.bin(Or, x.signaling(e), y.signaling(e));
    let result = Outcome {
        bits,
        flags: e.bin(Or, numerator.flags, denominator.flags),
    }
    .replace(e, special, substitute, flag(e, divide_by_zero, USR_FPDBZF))
    .replace(e, invalid, SINGLE.nan(), u64::from(USR_FPINVF))
    .replace(e, nan, SINGLE.nan(), flag(e, signaling, USR_FPINVF));
    let pred = (kind == SfRecipa).then(|| {
        let adjust = e.select(tiny, 0x80, e.select(large, 0x40, 0));
        e.select(e.bin(Or, nan, special), 0, adjust)
    });
    (result, pred)
}

pub(super) fn lower(
    e: &Expr,
    kind: HexFpRecipKind,
    a: Value,
    b: Value,
) -> (Outcome, Option<Value>) {
    let x = Float::new(e, SINGLE, a);
    match kind {
        SfInvSqrtA | SfFixupR => inverse_sqrt(e, x, kind == SfInvSqrtA),
        SfRecipa | SfFixupN | SfFixupD => reciprocal(e, x, Float::new(e, SINGLE, b), kind),
    }
}
