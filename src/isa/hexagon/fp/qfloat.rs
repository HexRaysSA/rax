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

use super::{HvxArithmeticOp, HvxBinary};
use crate::isa::hexagon::opcode::{DecodedOp, Opcode};

/// For mixed inputs, the first operand is QFloat and the second IEEE.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HvxQInputs {
    QFloat,
    Ieee,
    Mixed,
}

/// Single-result QFloat operations. V68 has no mixed binary32 multiply.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HvxQFloat {
    Half { kind: HvxBinary, inputs: HvxQInputs },
    Single { kind: HvxBinary, ieee: bool },
    MixedSingle { subtract: bool },
}

impl HvxQFloat {
    pub(crate) fn details(self) -> (HvxBinary, HvxQInputs, QFormat) {
        use HvxBinary::*;
        use HvxQInputs::*;
        match self {
            Self::Half { kind, inputs } => (kind, inputs, QF16),
            Self::Single { kind, ieee } => (kind, if ieee { Ieee } else { QFloat }, QF32),
            Self::MixedSingle { subtract } => (if subtract { Subtract } else { Add }, Mixed, QF32),
        }
    }

    pub(super) fn word(self, a: u32, b: u32) -> u32 {
        let (kind, inputs, format) = self.details();
        let lane = |x, y| binary(kind, inputs, format, format, x, y);
        if format.bits() == 16 {
            lane(a & 0xffff, b & 0xffff) | (lane(a >> 16, b >> 16) << 16)
        } else {
            lane(a, b)
        }
    }
}

pub(super) fn decode<R: Copy>(d: &DecodedOp, reg: impl Fn(u8) -> R) -> Option<HvxArithmeticOp<R>> {
    use HvxBinary::*;
    use HvxQFloat::*;
    use HvxQInputs::*;
    use Opcode::*;
    let kind = match d.opcode {
        V6_vadd_qf16 | V6_vadd_hf | V6_vadd_qf16_mix | V6_vadd_qf32 | V6_vadd_sf
        | V6_vadd_qf32_mix => Add,
        V6_vsub_qf16 | V6_vsub_hf | V6_vsub_qf16_mix | V6_vsub_qf32 | V6_vsub_sf
        | V6_vsub_qf32_mix => Subtract,
        V6_vmpy_qf16 | V6_vmpy_qf16_hf | V6_vmpy_qf16_mix_hf | V6_vmpy_qf32 | V6_vmpy_qf32_sf
        | V6_vmpy_qf32_qf16 | V6_vmpy_qf32_hf | V6_vmpy_qf32_mix_hf => Multiply,
        _ => return None,
    };
    let field = |key| d.field(key).map(|f| f.value as u8);
    let src = [reg(field(b'u')?), reg(field(b'v')?)];
    let index = field(b'd')?;
    let dst = reg(index);
    let op = match d.opcode {
        V6_vadd_qf16 | V6_vsub_qf16 | V6_vmpy_qf16 => Half {
            kind,
            inputs: QFloat,
        },
        V6_vadd_hf | V6_vsub_hf | V6_vmpy_qf16_hf => Half { kind, inputs: Ieee },
        V6_vadd_qf16_mix | V6_vsub_qf16_mix | V6_vmpy_qf16_mix_hf => Half {
            kind,
            inputs: Mixed,
        },
        V6_vadd_qf32 | V6_vsub_qf32 | V6_vmpy_qf32 => Single { kind, ieee: false },
        V6_vadd_sf | V6_vsub_sf | V6_vmpy_qf32_sf => Single { kind, ieee: true },
        V6_vadd_qf32_mix | V6_vsub_qf32_mix => MixedSingle {
            subtract: kind == Subtract,
        },
        V6_vmpy_qf32_qf16 | V6_vmpy_qf32_hf | V6_vmpy_qf32_mix_hf => {
            let inputs = match d.opcode {
                V6_vmpy_qf32_hf => Ieee,
                V6_vmpy_qf32_mix_hf => Mixed,
                _ => QFloat,
            };
            return Some(HvxArithmeticOp::QFloatWiden {
                dst: [dst, reg(index ^ 1)],
                src,
                inputs,
            });
        }
        _ => return None,
    };
    Some(HvxArithmeticOp::QFloat { dst, src, op })
}

struct Operand {
    sig: i64,
    exp: i32,
    // IEEE signs are applied separately. A QFloat fraction already has
    // its sign, including for the multiply and mixed add/subtract cases.
    negative: bool,
}

impl QFormat {
    fn operand(self, raw: u32, ieee: bool) -> Operand {
        if !ieee {
            let (sig, exp) = self.decode(raw);
            return Operand {
                sig,
                exp,
                negative: false,
            };
        }
        // QFloat treats even the all-ones IEEE exponent as numeric.
        let field = (raw >> self.fraction) & self.exponent_mask();
        let hidden = 1 << self.fraction;
        Operand {
            sig: i64::from((raw & (hidden - 1)) | if field != 0 { hidden } else { 0 }),
            exp: field.max(1) as i32 - self.bias,
            negative: raw & (1 << (self.bits() - 1)) != 0,
        }
    }
}

// Scaled in destination significand units. 26 low bits hold every
// binary32 product bit and reserve space for odd rounding after a carry.
// Two significands below 2.0 yield a signed result strictly below 2^51.
pub(crate) const GUARD: u32 = 26;

impl Operand {
    fn sum_exponent(&self, other: &Self, format: QFormat) -> i32 {
        // Only the larger-exponent input may be normalized. Shift it left
        // no farther than the smaller input's exponent. This also handles
        // a non-normal input with a large exponent and a tiny fraction.
        let (large, small) = if self.exp > other.exp {
            (self, other)
        } else {
            (other, self)
        };
        let top = 63 - large.sig.unsigned_abs().leading_zeros() as i32;
        (large.exp + top - format.fraction as i32).max(small.exp)
    }

    fn align(&self, exp: i32, negate: bool) -> i64 {
        let v = if negate { -self.sig } else { self.sig };
        let distance = exp - self.exp - GUARD as i32;
        if distance <= 0 {
            return v << (-distance);
        }
        // At most one operand loses bits. Preserve which side of a
        // rounding threshold it lies on, including a negative residual.
        let kept = v >> (distance.min(63));
        let lost = distance >= 64 && v != 0 || (distance < 64 && kept << distance != v);
        kept | i64::from(lost)
    }
}

pub(super) fn binary(
    kind: HvxBinary,
    inputs: HvxQInputs,
    from: QFormat,
    to: QFormat,
    a: u32,
    b: u32,
) -> u32 {
    let x = from.operand(a, inputs == HvxQInputs::Ieee);
    let y = from.operand(b, inputs != HvxQInputs::QFloat);
    let (value, exp, flip) = if kind == HvxBinary::Multiply {
        let extra = GUARD + to.fraction - 2 * from.fraction;
        (
            (x.sig * y.sig) << extra,
            x.exp + y.exp,
            x.negative ^ y.negative,
        )
    } else {
        let exp = x.sum_exponent(&y, from);
        let neg_b = y.negative ^ (kind == HvxBinary::Subtract);
        let flip = x.negative && neg_b;
        (
            x.align(exp, x.negative ^ flip) + y.align(exp, neg_b ^ flip),
            exp,
            flip,
        )
    };
    let packed = to.round_odd(value, exp);
    if flip {
        packed ^ to.fraction_mask()
    } else {
        packed
    }
}

impl QFormat {
    pub fn fraction_mask(self) -> u32 {
        (u32::MAX >> (32 - self.bits())) ^ self.exponent_mask()
    }

    fn round_odd(self, value: i64, exp: i32) -> u32 {
        const UNIT: i64 = 1 << GUARD;
        if value == 0 {
            return 0;
        }
        let maximum = self.bias + 1;
        let minimum = -self.bias;
        let limit = 2 * UNIT << self.fraction;
        // The signed fraction interval is [-2, 2).
        let carry = value < -limit || value >= limit;
        if exp > maximum || (exp == maximum && carry) {
            let sign = 1 << (self.bits() - 1);
            return if value < 0 {
                sign | self.exponent_mask()
            } else {
                sign - 1
            };
        }
        if exp < minimum - 1 {
            return if value < 0 { self.fraction_mask() } else { 0 };
        }
        let scaled = carry || exp == minimum - 1;
        let sig = value >> u32::from(scaled);
        // Within each group of four units the two odd candidates are
        // 4k+1 and 4k+3. If another exponent is available, 4k+2 can
        // instead be represented as (2k+1) * 2. Ties choose the lower.
        let group = sig >> (GUARD + 2);
        let remainder = sig & (4 * UNIT - 1);
        let fixed = scaled || exp == maximum;
        let next = !fixed && remainder > 3 * UNIT / 2 && remainder <= 5 * UNIT / 2;
        let stored = if next {
            group
        } else {
            2 * group + i64::from(remainder > if fixed { 2 * UNIT } else { 5 * UNIT / 2 })
        };
        let biased = (exp + self.bias + i32::from(scaled || next)) as u32;
        ((stored as u32) << self.exponent_bits & self.fraction_mask()) | biased
    }
}
