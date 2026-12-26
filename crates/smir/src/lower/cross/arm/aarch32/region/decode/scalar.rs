//! Scalar VFP data processing.

use super::super::scalar::{Binary, Precision, Rounding, Scalar, Unary};
use super::super::simd::SimdOp;
use super::Decoder;
use rax_model_arm::decoder::{Aarch32Decoder, Condition};

/// The first word of the register that the split field `number:extra` names
/// for S registers and `extra:number` for D registers.
fn first_word(precision: Precision, number: u32, extra: u32) -> u8 {
    match precision {
        Precision::Double => ((extra << 4 | number) * 2) as u8,
        Precision::Half | Precision::Single => (number << 1 | extra) as u8,
    }
}

/// The value that an 8-bit floating-point immediate stands for (Arm
/// VFPExpandImm).
fn expand_immediate(precision: Precision, immediate: u32) -> u64 {
    let (exponent_bits, fraction_bits) = match precision {
        Precision::Half => (5, 10),
        Precision::Single => (8, 23),
        Precision::Double => (11, 52),
    };
    let sign = u64::from(immediate >> 7 & 1);
    let high = u64::from(immediate >> 6 & 1);
    let replicated = high * ((1 << (exponent_bits - 3)) - 1);
    let exponent =
        (high ^ 1) << (exponent_bits - 1) | replicated << 2 | u64::from(immediate >> 4 & 3);
    let fraction = u64::from(immediate & 15) << (fraction_bits - 4);
    sign << (exponent_bits + fraction_bits) | exponent << fraction_bits | fraction
}

impl Decoder<'_> {
    /// Scalar data processing. The caller has turned a T32 instruction into
    /// its A32 equivalent.
    pub(super) fn scalar_operation(&self) -> Option<SimdOp> {
        if self.raw & 0x0f00_0c10 != 0x0e00_0800 || !self.config.fp.scalar {
            return None;
        }
        let precision = match self.field(8, 2) {
            1 => Precision::Half,
            2 => Precision::Single,
            3 => Precision::Double,
            _ => return None,
        };
        let is_unconditional = self.raw >> 28 == 15;
        if precision == Precision::Half && !(self.raw >> 28 >= 14 && !self.in_it) {
            // The architecture does not define a conditional form.
            return None;
        }
        let operation = if is_unconditional {
            self.scalar_unconditional(precision)
        } else {
            self.scalar_conditional(precision)
        };
        operation.map(SimdOp::Scalar)
    }

    fn scalar_d(&self, precision: Precision) -> u8 {
        first_word(precision, self.field(12, 4), self.field(22, 1))
    }

    fn scalar_n(&self, precision: Precision) -> u8 {
        first_word(precision, self.field(16, 4), self.field(7, 1))
    }

    fn scalar_m(&self, precision: Precision) -> u8 {
        first_word(precision, self.field(0, 4), self.field(5, 1))
    }

    fn scalar_conditional(&self, precision: Precision) -> Option<Scalar> {
        let (d, n, m) = (
            self.scalar_d(precision),
            self.scalar_n(precision),
            self.scalar_m(precision),
        );
        let second = self.bit(6);
        let binary = |op: Binary| Scalar::Binary {
            op,
            precision,
            d,
            n,
            m,
        };
        let accumulate =
            |negates_addend: bool, negates_product: bool, fused: bool| Scalar::MultiplyAccumulate {
                negates_product,
                negates_addend,
                fused,
                precision,
                d,
                n,
                m,
            };
        Some(match (self.bit(23), self.field(20, 2), second) {
            (false, 0, _) => accumulate(false, second, false),
            // VNMLS and VNMLA.
            (false, 1, _) => accumulate(true, second, false),
            (false, 2, false) => binary(Binary::Multiply),
            (false, 2, true) => binary(Binary::MultiplyNegate),
            (false, _, false) => binary(Binary::Add),
            (false, _, true) => binary(Binary::Subtract),
            (true, 0, false) => binary(Binary::Divide),
            // VFNMS and VFNMA.
            (true, 1, _) => accumulate(true, second, true),
            (true, 2, _) => accumulate(false, second, true),
            (true, 3, false) if self.field(4, 4) == 0 => Scalar::Constant {
                value: expand_immediate(precision, self.field(16, 4) << 4 | self.field(0, 4)),
                words: precision.words(),
                d,
            },
            (true, 3, true) => return self.scalar_unary(precision),
            _ => return None,
        })
    }

    /// The operations with one register operand.
    fn scalar_unary(&self, precision: Precision) -> Option<Scalar> {
        let (d, m) = (self.scalar_d(precision), self.scalar_m(precision));
        let second = self.bit(7);
        let unary = |op: Unary| Scalar::Unary {
            op,
            precision,
            d,
            m,
        };
        let round = |rounding: Rounding, exact: bool| Scalar::Round {
            rounding,
            exact,
            precision,
            d,
            m,
        };
        let current = Rounding::from_fpscr(self.config.fp.control);
        Some(match (self.field(16, 4), second) {
            (0b0000, true) => unary(Unary::Absolute),
            (0b0001, false) => unary(Unary::Negate),
            (0b0001, true) => unary(Unary::SquareRoot),
            (0b0010 | 0b0011, _) => return self.half_resize(precision),
            (0b0100, _) => Scalar::Compare {
                signals: second,
                precision,
                n: d,
                m: Some(m),
            },
            (0b0101, _) if self.field(0, 6) == 0 => Scalar::Compare {
                signals: second,
                precision,
                n: d,
                m: None,
            },
            (0b0110, false) => round(current, false),
            (0b0110, true) => round(Rounding::Zero, false),
            (0b0111, false) => round(current, true),
            (0b0111, true) => return self.resize(precision),
            (0b1000, _) => Scalar::FromInteger {
                signed: second,
                bits: 32,
                fraction: 0,
                precision,
                d,
                m: self.scalar_m(Precision::Single),
            },
            (0b1010 | 0b1011 | 0b1110 | 0b1111, _) => return self.scalar_fixed(precision),
            (0b1100 | 0b1101, _) => Scalar::ToInteger {
                signed: self.bit(16),
                bits: 32,
                fraction: 0,
                words: 1,
                rounding: if second { Rounding::Zero } else { current },
                precision,
                d: self.scalar_d(Precision::Single),
                m,
            },
            _ => return None,
        })
    }

    /// VCVTB and VCVTT. The class of half-precision instructions has the
    /// conversions to BF16.
    fn half_resize(&self, precision: Precision) -> Option<Scalar> {
        let top = if self.bit(7) { 2 } else { 0 };
        let to_half = self.bit(16);
        if precision == Precision::Half {
            return to_half.then_some(Scalar::ToBrain {
                d: self.scalar_d(Precision::Single) * 4 + top,
                m: self.scalar_m(Precision::Single) * 4,
            });
        }
        let (from, to) = if to_half {
            (precision, Precision::Half)
        } else {
            (Precision::Half, precision)
        };
        let offset = |format: Precision| if format == Precision::Half { top } else { 0 };
        Some(Scalar::Resize {
            from,
            to,
            d: self.scalar_d(to) * 4 + offset(to),
            m: self.scalar_m(from) * 4 + offset(from),
        })
    }

    /// VCVT between single and double precision.
    fn resize(&self, from: Precision) -> Option<Scalar> {
        let to = match from {
            Precision::Half => return None,
            Precision::Single => Precision::Double,
            Precision::Double => Precision::Single,
        };
        Some(Scalar::Resize {
            from,
            to,
            d: self.scalar_d(to) * 4,
            m: self.scalar_m(from) * 4,
        })
    }

    /// VCVT between fixed point and floating point.
    fn scalar_fixed(&self, precision: Precision) -> Option<Scalar> {
        let fields = Aarch32Decoder::scalar_fixed_fields(self.raw)?;
        let bits = fields.integer_bits as u8;
        let fraction = fields.fractional_bits as u8;
        if self.field(0, 4) << 1 | self.field(5, 1) > u32::from(bits) {
            return None;
        }
        let d = self.scalar_d(precision);
        if fields.to_fixed {
            return Some(Scalar::ToInteger {
                signed: fields.signed,
                bits,
                fraction,
                words: precision.words(),
                rounding: Rounding::Zero,
                precision,
                d,
                m: d,
            });
        }
        // The conversion rounds to nearest whatever the FPSCR selects.
        let is_exact = match precision {
            Precision::Half => false,
            Precision::Single => bits == 16,
            Precision::Double => true,
        };
        if !is_exact && Rounding::from_fpscr(self.config.fp.control) != Rounding::Nearest {
            return None;
        }
        Some(Scalar::FromInteger {
            signed: fields.signed,
            bits,
            fraction,
            precision,
            d,
            m: d,
        })
    }

    /// The instructions with a condition field of 0b1111.
    fn scalar_unconditional(&self, precision: Precision) -> Option<Scalar> {
        let (d, n, m) = (
            self.scalar_d(precision),
            self.scalar_n(precision),
            self.scalar_m(precision),
        );
        if !self.bit(23) {
            if self.bit(6) {
                return None;
            }
            let condition = match self.field(20, 2) {
                0 => Condition::EQ,
                1 => Condition::VS,
                2 => Condition::GE,
                _ => Condition::GT,
            };
            return Some(Scalar::Select {
                condition,
                precision,
                d,
                n,
                m,
            });
        }
        if self.field(20, 2) == 0 {
            return Some(Scalar::Binary {
                op: if self.bit(6) {
                    Binary::MinNumber
                } else {
                    Binary::MaxNumber
                },
                precision,
                d,
                n,
                m,
            });
        }
        if self.field(20, 2) != 3 || !self.bit(6) {
            return None;
        }
        if self.field(16, 4) == 0 && precision == Precision::Single {
            // VMOVX reads the upper halfword and VINS writes it.
            let inserts = self.bit(7);
            return Some(Scalar::MoveHalf {
                clears: !inserts,
                d: d * 4 + if inserts { 2 } else { 0 },
                m: m * 4 + if inserts { 0 } else { 2 },
            });
        }
        if !self.bit(19) {
            return None;
        }
        let rounding = match self.field(16, 2) {
            0 => Rounding::TiesAway,
            1 => Rounding::Nearest,
            2 => Rounding::PlusInfinity,
            _ => Rounding::MinusInfinity,
        };
        if self.bit(18) {
            return Some(Scalar::ToInteger {
                signed: self.bit(7),
                bits: 32,
                fraction: 0,
                words: 1,
                rounding,
                precision,
                d: self.scalar_d(Precision::Single),
                m,
            });
        }
        (!self.bit(7)).then_some(Scalar::Round {
            rounding,
            exact: false,
            precision,
            d,
            m,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn immediates_expand_in_each_precision() {
        for (immediate, value) in [(0x70, 1.0), (0x00, 2.0), (0xf8, -1.5), (0x3f, 31.0)] {
            let single = expand_immediate(Precision::Single, immediate);
            let double = expand_immediate(Precision::Double, immediate);
            assert_eq!(f32::from_bits(single as u32), value as f32);
            assert_eq!(f64::from_bits(double), value);
        }
        assert_eq!(expand_immediate(Precision::Half, 0x70), 0x3c00);
        assert_eq!(expand_immediate(Precision::Half, 0xf8), 0xbe00);
    }
}
