//! Instructions that accelerate elementary functions: `FEXPA`, `FSCALE`,
//! `FLOGB`, `FTMAD`, `FTSMUL` and `FTSSEL`.

use super::builder::*;
use super::float::{FMLA, FMUL, number, sign_bit};
use super::*;
use crate::aarch64::execute::math::{
    FEXPA_D, FEXPA_H, FEXPA_S, FPCR_AH, FPCR_FIZ, FTMAD_COEFF_D, FTMAD_COEFF_H, FTMAD_COEFF_S,
};

/// Bits of the fraction of an element of `1 << size` bytes.
const FRACTION_BITS: [u32; 4] = [0, 10, 23, 52];
/// The bias of its exponent, which is the largest exponent, too.
const BIASES: [i64; 4] = [0, 15, 127, 1023];

/// The bits of infinity.
fn infinity(size: u32) -> u64 {
    (2 * BIASES[size as usize] as u64 + 1) << FRACTION_BITS[size as usize]
}

impl Builder {
    /// Copy `rn` without the signs. `FABS` keeps those of NaNs if FPCR.AH is set.
    fn clear_sign(&mut self, size: u32, rd: u32, rn: u32) {
        self.shift_left(SHL, size, rd, rn, 1);
        self.shift_right(USHR, size, rd, rd, 1);
    }

    /// Replace signed elements of the temporary `rd` that are outside of `limits`
    /// by the closer one.
    fn clamp(&mut self, size: u32, rd: u32, limits: [u32; 2], scratch: u32) {
        const SMAX: u32 = 0x4e20_6400;
        const SMIN: u32 = 0x4e20_6c00;
        let sized = size << 22;
        let [smallest, largest] = limits;
        if size == 3 {
            self.three(CMGT | sized, scratch, smallest, rd);
            self.three(BIT, rd, smallest, scratch);
            self.three(CMGT | sized, scratch, rd, largest);
            self.three(BIT, rd, largest, scratch);
        } else {
            self.three(SMAX | sized, rd, rd, smallest);
            self.three(SMIN | sized, rd, rd, largest);
        }
    }

    /// `FSCALE`: the product with a power of two, which is rounded once.
    ///
    /// The factors are normal numbers, so there are three of them. For the
    /// exponents of normal numbers, the first two are 1.0. For smaller ones, the
    /// last factor is the smallest normal number. A product before it can only be
    /// inexact if it is no normal number. Then the result is below the square of
    /// the smallest normal number, and is rounded to the same one of zero and the
    /// smallest number. Larger ones only round a result that is too large.
    pub(super) fn scale(&mut self) -> Option<()> {
        if self.alternates(FPCR_FIZ | FPCR_AH) {
            return self.scale_normal();
        }
        let size = self.size();
        let multiply = FMUL.sized(size)?;
        let sized = size << 22;
        let bias = BIASES[size as usize];
        let mask = self.mask(size);
        let product = self.active(self.zd(), mask);

        let scratch = self.temporary();
        let limits = [1 - bias, bias];
        let [smallest, largest] = limits.map(|limit| {
            // All products have the same result beyond these exponents.
            self.constant(splat(size, (3 * limit) as u64))
        });
        let first = self.copied(self.zn());
        self.clamp(size, first, [smallest, largest], scratch);
        self.constant_in(smallest, splat(size, limits[0] as u64));
        self.constant_in(largest, splat(size, limits[1] as u64));
        let last = self.copied(first);
        self.clamp(size, last, [smallest, largest], scratch);
        self.three(SUB | sized, first, first, last);
        let second = self.copied(first);
        self.clamp(size, first, [smallest, largest], scratch);
        self.three(SUB | sized, second, second, first);
        for exponent in [first, second, last] {
            self.three(ADD | sized, exponent, exponent, largest);
            self.shift_left(SHL, size, exponent, exponent, FRACTION_BITS[size as usize]);
            self.three(multiply, product, product, exponent);
        }
        self.merge_with(product, mask);
        Some(())
    }

    /// `FSCALE` while FIZ flushes denormal operands or AH reports them. Only the
    /// first multiplication may have one, that of the instruction.
    ///
    /// That multiplication makes the operand a normal number. The last one rounds.
    /// Its factors have the significand of the operand and 1.0, and each has half
    /// of the exponent of the result. So both are normal numbers for every result
    /// that is neither rounded to zero or the smallest number nor too large.
    fn scale_normal(&mut self) -> Option<()> {
        let size = self.size();
        let multiply = FMUL.sized(size)?;
        let sized = size << 22;
        let bias = BIASES[size as usize];
        let fraction_bits = FRACTION_BITS[size as usize];
        // A denormal number is normal after this many doublings.
        let doublings = fraction_bits + 1;
        let splat_signed = |value: i64| splat(size, value as u64);

        let mask = self.mask(size);
        let value = self.active(self.zd(), mask);
        // Without the sign, and with a bit for the end of its fraction.
        let magnitude = self.temporary();
        self.shift_left(SHL, size, magnitude, value, 1);
        let least_normal = self.constant(splat(size, 1 << doublings));
        let denormal = self.binary(CMHI | sized, least_normal, magnitude);
        let one = self.constant(splat(size, number(size, 1.0)));
        let factor = self.constant(splat(size, number(size, 2f64.powi(doublings as i32))));
        self.three(BIF, factor, one, denormal);
        self.three(multiply, value, value, factor);

        // The exponent of the result, without a limit to that of its format.
        let (scratch, lower, upper) = (one, factor, self.temporary());
        let mut clamp = |builder: &mut Self, exponent: u32, limits: [i64; 2]| {
            builder.constant_in(lower, splat_signed(limits[0]));
            builder.constant_in(upper, splat_signed(limits[1]));
            builder.clamp(size, exponent, [lower, upper], scratch);
        };
        let exponent = self.copied(self.zn());
        clamp(self, exponent, [-4 * bias, 4 * bias]);
        self.constant_in(scratch, splat(size, doublings.into()));
        self.three(AND, denormal, denormal, scratch);
        self.three(SUB | sized, exponent, exponent, denormal);
        self.shift_left(SHL, size, magnitude, value, 1);
        let own = denormal;
        self.shift_right(USHR, size, own, magnitude, doublings);
        self.three(ADD | sized, exponent, exponent, own);
        self.constant_in(scratch, splat_signed(bias));
        self.three(SUB | sized, exponent, exponent, scratch);
        clamp(self, exponent, [2 - 2 * bias, 2 * bias]);
        let half = own;
        self.shift_right(SSHR, size, half, exponent, 1);
        self.three(SUB | sized, exponent, exponent, half);
        self.constant_in(scratch, splat_signed(bias));
        for part in [half, exponent] {
            self.three(ADD | sized, part, part, scratch);
            self.shift_left(SHL, size, part, part, fraction_bits);
        }

        // Zeros, infinities and NaNs keep their exponent.
        self.three(ADD | sized, magnitude, magnitude, least_normal);
        self.three(ADD | sized, least_normal, least_normal, least_normal);
        self.three(CMHS | sized, magnitude, magnitude, least_normal);
        self.constant_in(scratch, splat(size, infinity(size)));
        self.three(AND, magnitude, magnitude, scratch);
        self.three(BIT, value, half, magnitude);
        self.three(multiply, value, value, exponent);
        self.merge_with(value, mask);
        Some(())
    }

    /// `FLOGB`: the exponent as an integer.
    pub(super) fn binary_exponent(&mut self) -> Option<()> {
        // A doubleword of all ones is a NaN in each of its words, too.
        const FCVTZS: [u32; 4] = [0, 0x4ef9_b800, 0x4ea1_b800, 0x4ea1_b800];
        const CMEQ_ZERO: u32 = 0x4e20_9800;
        let size = self.field(17, 2);
        let multiply = FMUL.sized(size)?;
        let sized = size << 22;
        let fraction_bits = FRACTION_BITS[size as usize];
        // A subnormal number is normal after this many doublings.
        let doublings = fraction_bits + 1;

        let mask = self.mask(size);
        let one = self.constant(splat(size, number(size, 1.0)));
        let magnitude = self.copied(mask);
        self.three(BSL, magnitude, self.zn(), one);
        self.clear_sign(size, magnitude, magnitude);

        // Only small operands take part in the multiplication, which flushes them
        // and records that as FPCR says.
        let operand = self.constant(splat(size, 1 << fraction_bits));
        let small = self.binary(CMGT | sized, operand, magnitude);
        let scaled = self.copied(small);
        self.three(BSL, scaled, magnitude, one);
        let factor = number(size, 2f64.powi(doublings as i32));
        self.constant_in(operand, splat(size, factor));
        self.three(multiply, scaled, scaled, operand);
        let result = self.copied(small);
        self.three(BSL, result, scaled, magnitude);
        // Zeros and NaNs are invalid.
        let invalid = scaled;
        self.two(CMEQ_ZERO | sized, invalid, result);
        self.shift_right(USHR, size, result, result, fraction_bits);
        self.constant_in(operand, splat(size, u64::from(doublings)));
        self.three(AND, small, small, operand);
        self.three(SUB | sized, result, result, small);
        self.constant_in(operand, splat(size, BIASES[size as usize] as u64));
        self.three(SUB | sized, result, result, operand);

        let special = small;
        self.constant_in(operand, splat(size, infinity(size)));
        self.three(CMGT | sized, special, magnitude, operand);
        self.three(ORR, invalid, invalid, special);
        self.three(CMEQ | sized, special, magnitude, operand);
        self.constant_in(operand, splat(size, sign_bit(size) - 1));
        self.three(BIT, result, operand, special);
        self.constant_in(operand, splat(size, sign_bit(size)));
        self.three(BIT, result, operand, invalid);
        // The conversion of a NaN, here all ones, is invalid. That of zero is not.
        self.two(FCVTZS[size as usize], invalid, invalid);
        self.merge_with(result, mask);
        Some(())
    }

    /// `FTSSEL`: Zn or 1.0, negated if bit 1 of Zm is set.
    pub(super) fn trigonometric_select(&mut self) -> Option<()> {
        let size = self.size();
        if size == 0 {
            return None;
        }
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        let operand = self.constant(splat(size, 1));
        let result = self.binary(CMTST | size << 22, zm, operand);
        self.constant_in(operand, splat(size, number(size, 1.0)));
        self.three(BSL, result, operand, zn);
        let sign = self.temporary();
        self.shift_left(SHL, size, sign, zm, (8 << size) - 2);
        self.constant_in(operand, splat(size, sign_bit(size)));
        self.three(AND, sign, sign, operand);
        self.three(EOR, zd, result, sign);
        Some(())
    }

    /// `FTSMUL`: the square of Zn with the sign in bit 0 of Zm, unless it is a
    /// NaN.
    pub(super) fn trigonometric_square(&mut self) -> Option<()> {
        let size = self.size();
        let multiply = FMUL.sized(size)?;
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        let square = self.binary(multiply, zn, zn);
        let sign = self.temporary();
        self.clear_sign(size, sign, square);
        let is_number = self.constant(splat(size, infinity(size)));
        self.three(CMGE | size << 22, is_number, is_number, sign);
        self.shift_left(SHL, size, sign, zm, (8 << size) - 1);
        self.three(AND, sign, sign, is_number);
        self.three(EOR, zd, square, sign);
        Some(())
    }

    /// `FTMAD`: a coefficient plus the product of Zdn and the absolute value of
    /// Zm, whose sign selects the coefficient.
    pub(super) fn trigonometric_accumulate(&mut self) -> Option<()> {
        let size = self.size();
        let accumulate = FMLA.sized(size)?;
        let index = self.field(16, 3) as usize;
        let [positive, negative] = [index, index + 8].map(|index| match size {
            1 => u64::from(FTMAD_COEFF_H[index]),
            2 => u64::from(FTMAD_COEFF_S[index]),
            _ => FTMAD_COEFF_D[index],
        });
        let (zdn, zm) = (self.zd(), self.zn());
        let result = self.temporary();
        self.shift_right(SSHR, size, result, zm, (8 << size) - 1);
        let operand = self.constant(splat(size, negative));
        let other = self.constant(splat(size, positive));
        self.three(BSL, result, operand, other);
        self.clear_sign(size, operand, zm);
        self.accumulate(accumulate, result, zdn, operand);
        self.copy(zdn, result);
        Some(())
    }

    /// `FEXPA`: a fraction from a table of 32 or 64 numbers, selected by the
    /// lowest bits of the element, and the exponent in the bits above them. One
    /// table of bytes for each byte of the fractions fits into four registers.
    pub(super) fn exponential_accelerator(&mut self) -> Option<()> {
        const TBL_FOUR: u32 = 0x4e00_6000;
        let size = self.size();
        let index_bits = match size {
            0 => return None,
            1 => 5,
            _ => 6,
        };
        let fraction = |index: u32| match size {
            1 => u64::from(FEXPA_H[index as usize & 31]),
            2 => u64::from(FEXPA_S[index as usize]),
            _ => FEXPA_D[index as usize],
        };
        let fraction_bits = FRACTION_BITS[size as usize];
        let zn = self.zn();

        let result = self.temporary();
        self.shift_left(SHL, size, result, zn, fraction_bits - index_bits);
        let operand = self.constant(splat(size, infinity(size)));
        self.three(AND, result, result, operand);
        self.constant_in(operand, splat(size, (1 << index_bits) - 1));
        let indexes = self.binary(AND, zn, operand);
        let tables = self.consecutive_temporaries(4)?;
        let bytes = self.temporary();
        for byte in 0..fraction_bits.div_ceil(8) {
            for part in 0..4 {
                let entry = |index| fraction(16 * part + index) >> (8 * byte) & 0xff;
                self.constant_in(tables + part, elements(0, entry));
            }
            // An index beyond the tables selects zero.
            self.constant_in(operand, splat(size, !(0xff << (8 * byte))));
            self.shift_left(SHL, size, bytes, indexes, 8 * byte);
            self.three(ORR, bytes, bytes, operand);
            self.three(TBL_FOUR, bytes, tables, bytes);
            self.three(ORR, result, result, bytes);
        }
        self.copy(self.zd(), result);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_of_two_have_the_fields_of_their_formats() {
        for (size, exponent) in [(1, 11), (2, 24), (3, 53)] {
            let field = (exponent + BIASES[size as usize]) as u64;
            let expected = field << FRACTION_BITS[size as usize];
            assert_eq!(number(size, 2f64.powi(exponent as i32)), expected);
        }
        assert_eq!(
            [1, 2, 3].map(infinity),
            [0x7c00, 0x7f80_0000, 0x7ff0_0000_0000_0000]
        );
    }
}
