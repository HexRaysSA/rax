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
