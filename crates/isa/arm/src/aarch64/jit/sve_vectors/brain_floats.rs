//! The arithmetic of FEAT_SVE_B16B16.
//!
//! A BFloat16 number is the upper half of a single with the same value, and both
//! formats have the same exponents. The host computes a single and rounds it to
//! BFloat16 with `BFCVTN`. A single has more than twice the 8 bits of precision, so
//! the first rounding does not change the result of the second one for a sum. A
//! product has at most 16 bits and is exact, or it is so small that no pair of factors
//! has a product close to the middle between two results.
//!
//! The sum of a product and an addend can have more bits than a single, and then the
//! first rounding may end at the middle between two results. That needs an addend much
//! smaller than the product: see [`Builder::sticky_addend`].

use super::builder::*;
use super::float::FMLA;
use super::*;
use crate::aarch64::execute::math::{FPCR_AH, FPCR_FIZ};

const HALFWORDS: u32 = 1;
const SHLL: u32 = 0x2e61_3800;
const SHLL2: u32 = 0x6e61_3800;
const BFCVTN: u32 = 0x0ea1_6800;
const BFCVTN2: u32 = 0x4ea1_6800;

// Instructions for singles.
const FADD: u32 = 0x4e20_d400;
const FSUB: u32 = 0x4ea0_d400;
const FMUL: u32 = 0x6e20_dc00;
const FMAXNM: u32 = 0x4e20_c400;
const FMINNM: u32 = 0x4ea0_c400;
const FMAX: u32 = 0x4e20_f400;
const FMIN: u32 = 0x4ea0_f400;
const FMLS: u32 = 0x4ea0_cc00;
const FCMEQ_ZERO: u32 = 0x4ea0_d800;

/// The bits of the exponent.
const EXPONENT: u64 = 0x7f80;
/// The bit after the fraction, which is one unit of the exponent.
const IMPLICIT: u64 = 0x80;
const MAGNITUDE: u64 = 0x7fff;

// Biased exponents from which on no product is less than 2^-126, the smallest normal
// number, and from which on every sum with a product is a multiple of that number.
const LEAST_FACTOR: u64 = 127 - 63;
const LEAST_FUSED_FACTOR: u64 = 127 - 56;
const LEAST_ADDEND: u64 = 1 + 7;

/// The singles with the numbers of the lower and of the upper half of a vector.
type Singles = [u32; 2];

/// An instruction without its registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arithmetic {
    /// A sum, a difference or a product with this opcode.
    Rounded(u32),
    /// A minimum or a maximum, which is one of the operands.
    Extremum(u32),
    /// Add the product to the destination, or subtract it.
    Fused { subtracts: bool },
    /// `BFCLAMP`.
    Clamp,
}

impl Arithmetic {
    /// The operation of `word`, and the element of Zm that all products have.
    fn decode(word: u32) -> Option<(Self, Option<u32>)> {
        if word & 0xffe0_f000 == 0x6500_0000 {
            let opcode = *[FADD, FSUB, FMUL].get(word as usize >> 10 & 3)?;
            return Some((Self::Rounded(opcode), None));
        }
        if word & 0xffe0_e000 == 0x6500_8000 {
            let operation = match word >> 16 & 31 {
                0b00000 => Self::Rounded(FADD),
                0b00001 => Self::Rounded(FSUB),
                0b00010 => Self::Rounded(FMUL),
                0b00100 => Self::Extremum(FMAXNM),
                0b00101 => Self::Extremum(FMINNM),
                0b00110 => Self::Extremum(FMAX),
                0b00111 => Self::Extremum(FMIN),
                _ => return None,
            };
            return Some((operation, None));
        }
        let fused = |subtracts| Self::Fused { subtracts };
        if word & 0xffe0_c000 == 0x6520_0000 {
            return Some((fused(word >> 13 & 1 != 0), None));
        }
        if word & 0xffe0_fc00 == 0x6420_2400 {
            return Some((Self::Clamp, None));
        }
        let index = word >> 20 & 4 | word >> 19 & 3;
        let operation = match word & 0xffa0_fc00 {
            0x6420_2800 => Self::Rounded(FMUL),
            0x6420_0800 => fused(false),
            0x6420_0c00 => fused(true),
            _ => return None,
        };
        Some((operation, Some(index)))
    }
}

/// Whether `word` has a predicate, whose inactive elements keep their old value.
fn is_predicated(word: u32) -> bool {
    word & 0xffe0_e000 == 0x6500_8000 || word & 0xffe0_c000 == 0x6520_0000
}

impl Builder {
    /// `BFADD`, `BFSUB`, `BFMUL`, `BFMLA`, `BFMLS`, `BFMAX`, `BFMIN`, `BFMAXNM`,
    /// `BFMINNM` and `BFCLAMP`. `None` has no steps.
    pub(super) fn brain_float_arithmetic(&mut self) -> Option<()> {
        let (operation, element) = Arithmetic::decode(self.word)?;
        let (zd, mut zn, mut zm) = (self.zd(), self.zn(), self.zm());
        if let Some(index) = element {
            zm = self.duplicate(HALFWORDS, zm & 7, index);
        }
        let mut addend = zd;
        let mask = is_predicated(self.word).then(|| self.mask(HALFWORDS));
        if let Some(mask) = mask {
            // The instructions with two operands have the first one in Zdn.
            if !matches!(operation, Arithmetic::Fused { .. }) {
                [zn, zm] = [zd, zn];
            } else {
                addend = self.active(addend, mask);
            }
            zn = self.active(zn, mask);
            zm = self.active(zm, mask);
        }
        let result = match operation {
            Arithmetic::Rounded(opcode) => {
                if opcode == FMUL {
                    self.require_exponents(&[(zn, LEAST_FACTOR), (zm, LEAST_FACTOR)]);
                }
                let result = self.combined(opcode, zn, zm);
                self.round_to_brain_floats(result)
            }
            Arithmetic::Extremum(opcode) => {
                let result = self.combined(opcode, zn, zm);
                self.upper_halves(result)
            }
            Arithmetic::Fused { subtracts } => {
                self.require_exponents(&[
                    (addend, LEAST_ADDEND),
                    (zn, LEAST_FUSED_FACTOR),
                    (zm, LEAST_FUSED_FACTOR),
                ]);
                let result = self.fused_products(subtracts, addend, zn, zm);
                self.round_to_brain_floats(result)
            }
            Arithmetic::Clamp => {
                let lower = self.combined(FMAXNM, zn, zd);
                let other = self.widened_brain_floats(zm);
                for (lower, other) in lower.into_iter().zip(other) {
                    self.three(FMINNM, lower, lower, other);
                }
                self.upper_halves(lower)
            }
        };
        match mask {
            Some(mask) => self.merge_with(result, mask),
            None => self.copy(zd, result),
        }
        Some(())
    }

    fn widened_brain_floats(&mut self, rn: u32) -> Singles {
        [SHLL, SHLL2].map(|opcode| self.unary(opcode, rn))
    }

    /// `opcode` for all pairs of numbers.
    fn combined(&mut self, opcode: u32, rn: u32, rm: u32) -> Singles {
        let first = self.widened_brain_floats(rn);
        let second = self.widened_brain_floats(rm);
        for (first, second) in first.into_iter().zip(second) {
            self.three(opcode, first, first, second);
        }
        first
    }

    /// Whether FPCR has a control that `BFCVTN` does not follow as the arithmetic does.
    /// With AH it rounds to nearest and raises no exceptions. FIZ makes its denormal
    /// operand zero, which is a result here.
    fn has_other_conversion(&self) -> bool {
        self.alternates(FPCR_AH | FPCR_FIZ)
    }

    /// Let the runtime execute the instruction if a number other than zero in one of
    /// the registers has a smaller exponent than the one with it, if FPCR has a control
    /// with which denormal results differ.
    fn require_exponents(&mut self, operands: &[(u32, u64)]) {
        if !self.has_other_conversion() {
            return;
        }
        let magnitude = self.constant(splat(HALFWORDS, MAGNITUDE));
        let minus_one = self.constant(splat(HALFWORDS, 0xffff));
        let smaller = self.constant(0);
        for &(register, exponent) in operands {
            // The number before zero is the largest one.
            let value = self.binary(AND, register, magnitude);
            self.three(ADD | HALFWORDS << 22, value, value, minus_one);
            let least = self.constant(splat(HALFWORDS, exponent * IMPLICIT - 1));
            self.three(CMHI | HALFWORDS << 22, value, least, value);
            self.three(ORR, smaller, smaller, value);
            self.release(&[value, least]);
        }
        self.require_none(smaller);
        self.release(&[magnitude, minus_one, smaller]);
    }

    /// The numbers rounded as FPCR says. No result is denormal, unless it is exact.
    fn round_to_brain_floats(&mut self, [low, high]: Singles) -> u32 {
        if self.has_other_conversion() {
            return self.round_as_integers([low, high]);
        }
        self.two(BFCVTN, low, low);
        self.reads(low);
        self.two(BFCVTN2, low, high);
        low
    }

    /// [`Self::round_to_brain_floats`] without a conversion. With another exponent, the
    /// 8 bits that a result has are those of an integer from 128 to 256, to which
    /// `FRINTX` rounds in the mode of FPCR and reports an inexact result.
    fn round_as_integers(&mut self, singles: Singles) -> u32 {
        const WORDS: u32 = 2;
        const SIZED: u32 = WORDS << 22;
        const FRINTX: u32 = 0x6e21_9800;
        const SINGLE_EXPONENT: u64 = EXPONENT << 16;
        const LARGEST: u64 = 0x7f7f_0000;

        let exponents = self.constant(splat(WORDS, SINGLE_EXPONENT));
        let magnitude = self.constant(splat(WORDS, MAGNITUDE << 16 | 0xffff));
        let largest = self.constant(splat(WORDS, LARGEST));
        let lower_half = self.constant(splat(WORDS, 0xffff));
        // Only the CPU knows whether rounding ends in an overflow.
        let [low, high] = singles.map(|single| {
            let large = self.binary(AND, single, magnitude);
            self.three(CMHI | SIZED, large, large, largest);
            let inexact = self.binary(CMTST | SIZED, single, lower_half);
            self.three(AND, large, large, inexact);
            large
        });
        self.three(ORR, low, low, high);
        self.require_none(low);
        self.release(&[magnitude, largest, lower_half, low, high]);

        let bias = self.constant(splat(WORDS, 128f32.to_bits().into()));
        for single in singles {
            let exponent = self.binary(AND, single, exponents);
            let integer = self.binary(BIC, single, exponents);
            self.three(ORR, integer, integer, bias);
            self.two(FRINTX, integer, integer);
            self.three(SUB | SIZED, integer, integer, bias);
            self.three(ADD | SIZED, single, integer, exponent);
        }
        self.upper_halves(singles)
    }

    /// The BFloat16 numbers that `low` and `high` have as singles.
    fn upper_halves(&mut self, [low, high]: Singles) -> u32 {
        self.three(UZP2 | HALFWORDS << 22, low, low, high);
        low
    }

    fn fused_products(&mut self, subtracts: bool, addend: u32, rn: u32, rm: u32) -> Singles {
        let first = self.widened_brain_floats(rn);
        let second = self.widened_brain_floats(rm);
        let addend = self.sticky_addend(addend, [rn, rm], [first, second]);
        let sums = self.widened_brain_floats(addend);
        let opcode = if subtracts { FMLS } else { FMLA.single() };
        for ((sum, first), second) in sums.into_iter().zip(first).zip(second) {
            self.accumulate(opcode, sum, first, second);
        }
        self.release(&[addend]);
        self.release(&first);
        self.release(&second);
        sums
    }

    /// `addend` with other values where it is much smaller than the product of
    /// `factors`, which `singles` has as singles. The sum with the product is then
    /// exact, or its first rounding does not change the second one.
    ///
    /// A product with its first bit at 2^e is a multiple of 2^(e-15), since its factors
    /// have 8 bits each. Results of the precision of BFloat16 and the middles between
    /// them are multiples of 2^(e-9), as long as the sum has about the size of the
    /// product. No addend of a smaller magnitude than 2^(e-15) moves the product to or
    /// across such a number, so all of them give the same result as 2^(e-17) with their
    /// sign. That one has an exact sum. A larger addend can only give a sum that is not
    /// exact and close to the middle between two results if it, or the product, had
    /// more bits: 0xffff is the only number of 16 bits that would do, and it is not the
    /// product of two numbers of 8 bits.
    ///
    /// An addend or a product of zero stays as it is. FPCR decides about denormal
    /// numbers, so a floating-point comparison finds the zeros.
    fn sticky_addend(&mut self, addend: u32, factors: [u32; 2], singles: [Singles; 2]) -> u32 {
        const MUL: u32 = 0x4e60_9c00;
        const CLZ: u32 = 0x6e60_4800;
        const UMAX: u32 = 0x6e60_6400;
        const UMIN: u32 = 0x6e60_6c00;
        const SIZED: u32 = HALFWORDS << 22;
        // The product of two significands with 7 fraction bits each is a multiple of
        // 2^(-14), and its first bit has the number 15 - CLZ. The exponents have the
        // bias 127 twice, and that of the limit has it once.
        const SMALLER: u64 = 17;
        const OFFSET: u64 = 127 + 14 - 15 + SMALLER;
        const LARGEST: u64 = EXPONENT - IMPLICIT;

        let exponent_mask = self.constant(splat(HALFWORDS, EXPONENT));
        let implicit = self.constant(splat(HALFWORDS, IMPLICIT));
        let magnitude_mask = self.constant(splat(HALFWORDS, MAGNITUDE));
        // Denormal numbers have the exponent of the smallest normal number.
        let [first, second] = factors.map(|factor| {
            let exponent = self.binary(AND, factor, exponent_mask);
            self.three(UMAX, exponent, exponent, implicit);
            let significand = self.binary(AND, factor, magnitude_mask);
            self.three(SUB | SIZED, significand, significand, exponent);
            self.three(ADD | SIZED, significand, significand, implicit);
            (exponent, significand)
        });
        let (limit, product) = (first.0, first.1);
        self.three(ADD | SIZED, limit, limit, second.0);
        self.three(MUL, product, product, second.1);

        // Subtract without a result below zero.
        self.two(CLZ, product, product);
        self.shift_left(SHL, HALFWORDS, product, product, 7);
        let offset = self.constant(splat(HALFWORDS, OFFSET << 7));
        self.three(ADD | SIZED, product, product, offset);
        self.three(UMAX, limit, limit, product);
        self.three(SUB | SIZED, limit, limit, product);
        let largest = self.constant(splat(HALFWORDS, LARGEST));
        self.three(UMIN, limit, limit, largest);

        let widened = self.widened_brain_floats(addend);
        let [low, high] = [0, 1].map(|half| {
            let zeros = widened[half];
            self.two(FCMEQ_ZERO, zeros, zeros);
            for factor in singles {
                let other = self.unary(FCMEQ_ZERO, factor[half]);
                self.three(ORR, zeros, zeros, other);
                self.release(&[other]);
            }
            zeros
        });
        self.three(UZP1 | SIZED, low, low, high);
        self.three(BIC, limit, limit, low);

        // The larger magnitude with the sign of the addend.
        let magnitude = self.binary(AND, addend, magnitude_mask);
        self.three(UMAX, magnitude, magnitude, limit);
        self.three(BSL, magnitude_mask, magnitude, addend);
        self.release(&[exponent_mask, implicit, limit, product, second.0, second.1]);
        self.release(&[offset, largest, low, high, magnitude]);
        magnitude_mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_select_their_operation() {
        let fused = |subtracts| Arithmetic::Fused { subtracts };
        for (word, operation, element) in [
            (0x6503_0041, Arithmetic::Rounded(FADD), None), // bfadd z1.h, z2.h, z3.h
            (0x6503_0841, Arithmetic::Rounded(FMUL), None), // bfmul z1.h, z2.h, z3.h
            (0x6501_8441, Arithmetic::Rounded(FSUB), None), // bfsub z1.h, p1/m, z1.h, z2.h
            (0x6505_8441, Arithmetic::Extremum(FMINNM), None), // bfminnm z1.h, p1/m, z1.h, z2.h
            (0x6523_2441, fused(true), None),               // bfmls z1.h, p1/m, z2.h, z3.h
            (0x6423_2441, Arithmetic::Clamp, None),         // bfclamp z1.h, z2.h, z3.h
            (0x647b_2841, Arithmetic::Rounded(FMUL), Some(7)), // bfmul z1.h, z2.h, z3.h[7]
            (0x642b_0841, fused(false), Some(1)),           // bfmla z1.h, z2.h, z3.h[1]
        ] {
            let decoded = Arithmetic::decode(word);
            assert_eq!(decoded, Some((operation, element)), "{word:#010x}");
        }
        for word in [
            0x6503_0c41, // ftsmul with the reserved size
            0x6503_8441, // no operation of two operands
            0x6543_0041, // fadd z1.h, z2.h, z3.h
            0x6523_4441, // fnmla with the reserved size
        ] {
            assert_eq!(Arithmetic::decode(word), None, "{word:#010x}");
        }
    }
}
