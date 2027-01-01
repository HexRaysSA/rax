//! Complex arithmetic (FEAT_FCMA) as additions and fused operations on exchanged
//! elements. An even element has the real part of a number and the next one its
//! imaginary part.

use super::halves::Shape;
use super::{EOR, Expansion, Q, RD, RM, RN};

/// Instructions with the element size in bits [23:22].
const TRN1: u32 = 0x4e00_2800;
const TRN2: u32 = 0x4e00_6800;

/// The parts of the numbers in a vector whose sign changes.
#[derive(Clone, Copy)]
struct Negated {
    real: bool,
    imaginary: bool,
}

impl Expansion {
    /// `FCADD` and `FCMLA`.
    pub(super) fn complex(&mut self) -> Option<()> {
        let word = self.word;
        let [rd, rn, rm] = [RD, RN, RM].map(|low| self.register(low));
        let size = self.field(22, 2);
        let bits = 8 << size;
        if word & 0xbf20_ec00 == 0x2e00_e400 {
            // The second operand times i, or times -i.
            let is_negative = self.field(12, 1) != 0;
            let exchanged = self.exchanged(size, rm)?;
            let negated = Negated {
                real: !is_negative,
                imaginary: is_negative,
            };
            let second = self.with_signs(bits, exchanged, negated)?;
            return self.add(size, rd, rn, second);
        }

        let (rotation, second) = if word & 0xbf20_e400 == 0x2e00_c400 {
            (self.field(11, 2), rm)
        } else {
            let (high, low) = (self.field(11, 1), self.field(21, 1));
            // The index is that of a number, not of an element.
            let index = if bits == 16 { high << 1 | low } else { high };
            (self.field(13, 2), self.duplicate(2 * bits, rm, index)?)
        };
        // A rotation by 90 or 270 degrees takes the imaginary parts of `Vn` and the
        // parts of the other factor in exchanged places.
        let is_exchanged = rotation & 1 != 0;
        let transpose = if is_exchanged { TRN2 } else { TRN1 };
        let first = self.binary(transpose | size << 22, rn, rn)?;
        let second = if is_exchanged {
            self.exchanged(size, second)?
        } else {
            second
        };
        let negated = Negated {
            real: matches!(rotation, 1 | 2),
            imaginary: matches!(rotation, 2 | 3),
        };
        let second = if rotation == 0 {
            second
        } else {
            self.with_signs(bits, second, negated)?
        };
        if bits == 16 {
            return self.fused(self.complex_shape(), first, second, false);
        }
        const FMLA: u32 = 0x0e20_cc00;
        let form = word & Q | (size & 1) << 22;
        self.binary_in(FMLA | form, rd, first, second);
        Some(())
    }

    fn complex_shape(&self) -> Shape {
        if self.word & Q != 0 {
            Shape::All
        } else {
            Shape::Low
        }
    }

    fn add(&mut self, size: u32, rd: u32, rn: u32, rm: u32) -> Option<()> {
        const FADD: u32 = 0x0e20_d400;
        if size == 1 {
            return self.add_halves(self.complex_shape(), rn, rm);
        }
        let form = self.word & Q | (size & 1) << 22;
        self.binary_in(FADD | form, rd, rn, rm);
        Some(())
    }

    /// The elements of each number in `rn` in exchanged places.
    fn exchanged(&mut self, size: u32, rn: u32) -> Option<u32> {
        const REV32_HALVES: u32 = 0x6e60_0800;
        const REV64_WORDS: u32 = 0x4ea0_0800;
        match size {
            1 => self.unary(REV32_HALVES, rn),
            2 => self.unary(REV64_WORDS, rn),
            _ => self.extract(rn, rn, 8),
        }
    }

    /// `rn` with the opposite sign in the `negated` elements, also of NaNs.
    fn with_signs(&mut self, bits: u32, rn: u32, negated: Negated) -> Option<u32> {
        let sign = 1u128 << (bits - 1);
        let number = u128::from(negated.real) * sign | u128::from(negated.imaginary) * sign << bits;
        let numbers = 128 / (2 * bits);
        let signs = (0..numbers).fold(0, |all, index| all | number << (index * 2 * bits));
        let result = self.constant(signs)?;
        self.binary_in(EOR, result, result, rn);
        Some(result)
    }
}
