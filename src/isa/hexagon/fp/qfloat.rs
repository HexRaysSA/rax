//! QFloat stores a signed, non-normalized fraction above the exponent.
//! The low bit of the significand is implicit and always one. V69 HVX
//! PRM §4.6, Table 4-6 and the conversion instructions on p. 261.
use super::{Format, Rounding};

#[derive(Clone, Copy)]
pub(crate) struct QFormat {
    pub exponent_bits: u32,
    pub fraction: u32,
    pub bias: i32,
}

pub(crate) const QF16: QFormat = QFormat {
    exponent_bits: 5,
    fraction: 10,
    bias: 15,
};
pub(crate) const QF32: QFormat = QFormat {
    exponent_bits: 8,
    fraction: 23,
    bias: 127,
};

impl QFormat {
    pub fn bits(self) -> u32 {
        1 + self.fraction + self.exponent_bits
    }

    pub fn exponent_mask(self) -> u32 {
        (1 << self.exponent_bits) - 1
    }

    /// The value is signed_significand * 2^(unbiased_exponent - fraction).
    pub fn decode(self, raw: u32) -> (i64, i32) {
        let signed = ((raw << (32 - self.bits())) as i32) >> (32 - self.bits());
        let significand = (signed >> (self.exponent_bits - 1)) | 1;
        let exponent = (raw & self.exponent_mask()) as i32 - self.bias;
        (significand.into(), exponent)
    }

    pub fn to_ieee(self, raw: u32, dst: Format) -> u32 {
        let (signed, exp) = self.decode(raw);
        let magnitude = signed.unsigned_abs();
        let bottom = exp - self.fraction as i32;
        // The odd integer is never zero. A subnormal uses the same
        // quantum as the minimum normal, including ties at zero.
        let top = (magnitude.ilog2() as i32 + bottom).max(1 - dst.bias);
        let distance = top - dst.fraction as i32 - bottom;
        let rounded = if distance < 0 {
            magnitude << (-distance)
        } else {
            Rounding::NearestEven
                .shift(signed < 0, magnitude.into(), distance as u32, false)
                .0 as u64
        };
        // This conversion also uses the all-ones exponent as a numeric
        // field. Carry from rounding may enter it. Saturate only when
        // the complete magnitude exhausts the destination bit pattern.
        let base = ((top + dst.bias - 1) as u64) << dst.fraction;
        (dst.sign_bit(signed < 0) | (base + rounded).min(dst.sign - 1)) as u32
    }
}
