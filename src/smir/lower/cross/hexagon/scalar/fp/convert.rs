//! V69 pp. 489–493. Float/integer conversion bounds are exact integers.
//! Invalid conversion saturates without raising a fresh inexact flag.
use super::round::{self, Finite};
use super::*;

fn resize(e: &Expr, x: Float, dest: Format) -> Outcome {
    let finite = x.finite(e).round(e, dest, round::mode(e), 0.into());
    let special = e.cmp(Uge, x.abs, x.format.inf);
    let infinity = e.select(x.negative, dest.sign | dest.inf, dest.inf);
    let bits = e.select(
        special,
        e.select(x.nan(e), dest.nan(), infinity),
        finite.bits,
    );
    let flags = e.select(special, flag(e, x.signaling(e), USR_FPINVF), finite.flags);
    Outcome { bits, flags }
}

fn from_integer(e: &Expr, src: Value, bits: u32, signed: bool, dest: Format) -> Outcome {
    encode_integer(e, src, bits, signed, dest, round::mode(e))
}

fn encode_integer(
    e: &Expr,
    src: Value,
    bits: u32,
    signed: bool,
    dest: Format,
    mode: Value,
) -> Outcome {
    let mask = u64::MAX >> (64 - bits);
    let raw = e.bin(And, src, mask);
    let negative = if signed {
        e.bit(raw, bits - 1)
    } else {
        0.into()
    };
    let absolute = e.bin(And, e.negate(raw), mask);
    let significand = e.select(negative, absolute, raw);
    Finite {
        negative,
        significand,
        exponent: 0.into(),
    }
    .round(e, dest, mode, 0.into())
}

fn to_integer(e: &Expr, x: Float, bits: u32, signed: bool, chop: bool) -> Outcome {
    let mode = if chop { 1.into() } else { round::mode(e) };
    decode_integer(e, x, bits, signed, mode)
}

fn decode_integer(e: &Expr, x: Float, bits: u32, signed: bool, mode: Value) -> Outcome {
    let mask = u64::MAX >> (64 - bits);
    let high = 1u64 << (bits - 1);
    let limit = if signed {
        e.select(x.negative, high, high - 1)
    } else {
        mask.into()
    };
    let finite = x.finite(e);
    let (magnitude, inexact) = round::shift(
        e,
        finite.significand,
        e.negate(finite.exponent),
        x.negative,
        mode,
        0.into(),
    );
    // If the hidden bit would land above bit 63, reject the shifted
    // value even when the host masks the count to a small number.
    // Infinity and NaN have an even larger biased exponent.
    let too_wide = e.cmp(Sge, finite.exponent, u64::from(64 - x.format.fraction));
    let out_of_range = e.bin(Or, too_wide, e.cmp(Ugt, magnitude, limit));
    let below_zero = if signed {
        0.into()
    } else {
        e.bin(And, x.negative, e.cmp(Ne, x.abs, 0))
    };
    let invalid = e.bin(Or, below_zero, out_of_range);
    let clamped = e.select(out_of_range, limit, magnitude);
    let value = e.select(x.negative, e.negate(clamped), clamped);
    let integer = e.select(below_zero, 0, e.bin(And, value, mask));
    let bits = e.select(x.nan(e), mask, integer);
    let flags = e.select(invalid, u64::from(USR_FPINVF), flag(e, inexact, USR_FPINPF));
    Outcome { bits, flags }
}

// HVX discards scalar flags, always rounds nearest-even and chooses a
// positive canonical NaN. Retain the scalar conversion's exact finite path.
pub(in super::super) fn vector_resize(e: &Expr, src: Value, widen: bool) -> Value {
    let (from, to) = if widen {
        (HALF, SINGLE)
    } else {
        (SINGLE, HALF)
    };
    let x = Float::new(e, from, src);
    let finite = x.finite(e).round(e, to, 0.into(), 0.into());
    let infinity = e.select(x.negative, to.sign | to.inf, to.inf);
    let special = e.select(x.nan(e), to.sign - 1, infinity);
    e.select(e.cmp(Uge, x.abs, from.inf), special, finite.bits)
}

pub(in super::super) fn vector_from_integer(
    e: &Expr,
    src: Value,
    bits: u32,
    signed: bool,
) -> Value {
    encode_integer(e, src, bits, signed, HALF, 0.into()).bits
}

pub(in super::super) fn vector_to_integer(e: &Expr, src: Value, bits: u32, signed: bool) -> Value {
    let x = Float::new(e, HALF, src);
    let value = decode_integer(e, x, bits, signed, 0.into());
    let max = (1u64 << (bits - u32::from(signed))) - 1;
    e.select(x.nan(e), max, value.bits)
}

pub(super) fn lower(e: &Expr, op: HexFpOp, src: Value) -> Option<Outcome> {
    let sf = || Float::new(e, SINGLE, src);
    let df = || Float::new(e, DOUBLE, src);
    Some(match op {
        ConvSf2Df => resize(e, sf(), DOUBLE),
        ConvDf2Sf => resize(e, df(), SINGLE),
        ConvW2Sf => from_integer(e, src, 32, true, SINGLE),
        ConvUw2Sf => from_integer(e, src, 32, false, SINGLE),
        ConvD2Sf => from_integer(e, src, 64, true, SINGLE),
        ConvUd2Sf => from_integer(e, src, 64, false, SINGLE),
        ConvW2Df => from_integer(e, src, 32, true, DOUBLE),
        ConvUw2Df => from_integer(e, src, 32, false, DOUBLE),
        ConvD2Df => from_integer(e, src, 64, true, DOUBLE),
        ConvUd2Df => from_integer(e, src, 64, false, DOUBLE),
        ConvSf2W | ConvSf2WChop => to_integer(e, sf(), 32, true, op == ConvSf2WChop),
        ConvSf2Uw | ConvSf2UwChop => to_integer(e, sf(), 32, false, op == ConvSf2UwChop),
        ConvSf2D | ConvSf2DChop => to_integer(e, sf(), 64, true, op == ConvSf2DChop),
        ConvSf2Ud | ConvSf2UdChop => to_integer(e, sf(), 64, false, op == ConvSf2UdChop),
        ConvDf2W | ConvDf2WChop => to_integer(e, df(), 32, true, op == ConvDf2WChop),
        ConvDf2Uw | ConvDf2UwChop => to_integer(e, df(), 32, false, op == ConvDf2UwChop),
        ConvDf2D | ConvDf2DChop => to_integer(e, df(), 64, true, op == ConvDf2DChop),
        ConvDf2Ud | ConvDf2UdChop => to_integer(e, df(), 64, false, op == ConvDf2UdChop),
        _ => return None,
    })
}
