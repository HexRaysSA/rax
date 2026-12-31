//! Sums of integer products and of absolute differences.

use super::emit::{
    Operand, Split, VPAND, VPANDN, VPOR, VPSHUFB, VPXOR, Vex, compare_equal, constant, dwords,
    qwords, vex,
};
use super::encoding::Evex;
use super::integer::VBLENDVPS;
use super::lanes::byte_order;
use crate::LowerError;

const VPBLENDW: Vex = vex(3, 1, 0x0E);
const VPADDD: Vex = vex(1, 1, 0xFE);
const VPADDQ: Vex = vex(1, 1, 0xD4);
const VPSUBW: Vex = vex(1, 1, 0xF9);
const VPSUBUSB: Vex = vex(1, 1, 0xD8);
const VPMAXUD: Vex = vex(2, 1, 0x3F);
const VPMADDWD: Vex = vex(1, 1, 0xF5);
const VPMADDUBSW: Vex = vex(2, 1, 0x04);
const VPMULLW: Vex = vex(1, 1, 0xD5);
const VPMULHUW: Vex = vex(1, 1, 0xE4);
const VPMULUDQ: Vex = vex(1, 1, 0xF4);
const VPACKUSDW: Vex = vex(2, 1, 0x2B);
const VPSHUFD: Vex = vex(1, 1, 0x70);
/// Shifts of words, doublewords and quadwords by an immediate. `ModRM.reg`
/// selects the direction.
const SHIFT_WORDS: Vex = vex(1, 1, 0x71);
const SHIFT_DWORDS: Vex = vex(1, 1, 0x72);
const SHIFT_QWORDS: Vex = vex(1, 1, 0x73);
const RIGHT: u8 = 2;
const ARITHMETIC: u8 = 4;
const LEFT: u8 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Product {
    /// Products of four bytes or two words, added to the old doubleword.
    Dot {
        words: bool,
        /// Whether the elements of the first and of the second source have a
        /// sign.
        signed: [bool; 2],
        saturate: bool,
    },
    /// `VPMADD52LUQ` and `VPMADD52HUQ`: 52 bits of a product, added to the old
    /// quadword.
    Fraction { high: bool },
    /// `VDBPSADBW`.
    AbsoluteDifferences,
}

pub(super) fn product(insn: &Evex) -> Option<Product> {
    let saturate = insn.opcode & 1 != 0;
    Some(match (insn.map, insn.pp, insn.opcode) {
        // VPDPBUUD, VPDPBUSD, VPDPBSUD, VPDPBSSD.
        (2, pp, 0x50 | 0x51) if !insn.w => Product::Dot {
            words: false,
            signed: [pp >= 2, pp & 1 != 0],
            saturate,
        },
        // VPDPWSSD.
        (2, 1, 0x52 | 0x53) if !insn.w => Product::Dot {
            words: true,
            signed: [true; 2],
            saturate,
        },
        // VPDPWUUD, VPDPWUSD, VPDPWSUD.
        (2, pp @ 0..=2, 0xD2 | 0xD3) if !insn.w => Product::Dot {
            words: true,
            signed: [pp == 2, pp == 1],
            saturate,
        },
        (2, 1, 0xB4 | 0xB5) if insn.w => Product::Fraction { high: saturate },
        (3, 1, 0x42) if !insn.w => Product::AbsoluteDifferences,
        _ => return None,
    })
}

impl Product {
    /// Bytes per element of the writemask.
    fn element(self) -> u32 {
        match self {
            Self::Dot { .. } => 4,
            Self::Fraction { .. } => 8,
            Self::AbsoluteDifferences => 2,
        }
    }

    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if insn.b {
            self.element()
        } else {
            insn.vector_bytes()
        }
    }
}

impl Split<'_> {
    pub(super) fn sum_products(&mut self, product: Product) -> Result<(), LowerError> {
        let element = product.element();
        let second = self.second(element)?;
        self.each_half(element, |split, half| {
            let first = split.first(half);
            let first = split.load(first)?;
            let old = split.half(split.insn.reg, half);
            match product {
                Product::Dot {
                    words,
                    signed,
                    saturate,
                } => {
                    let second = split.load(second[half])?;
                    split.dot_product(words, signed, saturate, [first, second], old)
                }
                Product::Fraction { high } => {
                    let second = split.load(second[half])?;
                    split.fraction_product(high, first, second, old)
                }
                Product::AbsoluteDifferences => split.absolute_differences(first, second[half]),
            }
        })
    }

    /// Products of the four bytes or two words of every doubleword, added to
    /// `old`. The result is in a temporary.
    pub(super) fn dot_product(
        &mut self,
        words: bool,
        signed: [bool; 2],
        saturate: bool,
        [first, second]: [u8; 2],
        old: Operand,
    ) -> Result<u8, LowerError> {
        let unsigned = signed == [false; 2];
        if !words {
            let sum = self.byte_products(first, second, signed)?;
            return if saturate && unsigned {
                self.add_unsigned(sum, old)
            } else {
                self.accumulate(sum, sum, old, saturate)
            };
        }
        if signed == [true; 2] {
            let sum = self.temporary()?;
            self.half_op(VPMADDWD, sum, first, Operand::Register(second));
            if !saturate {
                return self.accumulate(sum, sum, old, false);
            }
            // 0x8000_0000 is the sum of the squares of two minima, which is
            // positive.
            let sign = self.temporary()?;
            self.half_op(compare_equal(4), sign, sum, dwords(0x8000_0000));
            self.half_op(VPANDN, sign, sign, Operand::Register(sum));
            return self.accumulate(sum, sign, old, true);
        }
        let [even, odd] = self.word_products(first, second, signed)?;
        if !saturate {
            self.half_op(VPADDD, even, even, Operand::Register(odd));
            return self.accumulate(even, even, old, false);
        }
        if unsigned {
            let sum = self.add_unsigned(even, old)?;
            return self.add_unsigned(sum, Operand::Register(odd));
        }
        // Two additions, with the number of carries out of the 32 bits. The
        // carries can cancel each other.
        let sum = self.temporary()?;
        self.half_op(VPADDD, sum, even, Operand::Register(odd));
        let carries = self.signed_carry(sum, even, Operand::Register(odd))?;
        let value = self.temporary()?;
        self.half_op(VPADDD, value, sum, old);
        let carry = self.signed_carry(value, sum, old)?;
        self.half_op(VPADDD, carries, carries, Operand::Register(carry));
        let limit = carry;
        self.half_op_imm(
            SHIFT_DWORDS,
            ARITHMETIC,
            limit,
            Operand::Register(carries),
            31,
        );
        self.half_op(VPXOR, limit, limit, dwords(0x7FFF_FFFF));
        self.half_op(compare_equal(4), carries, carries, dwords(0));
        let (value_operand, exact) = (Operand::Register(value), Self::field(carries));
        self.half_op_imm(VBLENDVPS, value, limit, value_operand, exact);
        Ok(value)
    }

    /// Sum of the four products of bytes per doubleword.
    fn byte_products(
        &mut self,
        first: u8,
        second: u8,
        signed: [bool; 2],
    ) -> Result<u8, LowerError> {
        // Words hold the even and the odd bytes.
        let sum = self.temporary()?;
        let other = self.temporary()?;
        let odd = self.temporary()?;
        for (target, source, signed) in [(sum, first, signed[0]), (other, second, signed[1])] {
            if signed {
                let source = Operand::Register(source);
                self.half_op_imm(SHIFT_WORDS, LEFT, target, source, 8);
                let moved = Operand::Register(target);
                self.half_op_imm(SHIFT_WORDS, ARITHMETIC, target, moved, 8);
            } else {
                self.half_op(VPAND, target, source, constant(2, |_| 0x00FF));
            }
        }
        self.half_op(VPMADDWD, sum, sum, Operand::Register(other));
        for (target, source, signed) in [(odd, first, signed[0]), (other, second, signed[1])] {
            let direction = if signed { ARITHMETIC } else { RIGHT };
            let source = Operand::Register(source);
            self.half_op_imm(SHIFT_WORDS, direction, target, source, 8);
        }
        self.half_op(VPMADDWD, odd, odd, Operand::Register(other));
        self.half_op(VPADDD, sum, sum, Operand::Register(odd));
        Ok(sum)
    }

    /// Products of the even and of the odd words as doublewords.
    fn word_products(
        &mut self,
        first: u8,
        second: u8,
        signed: [bool; 2],
    ) -> Result<[u8; 2], LowerError> {
        let low = self.temporary()?;
        let high = self.temporary()?;
        self.half_op(VPMULLW, low, first, Operand::Register(second));
        self.half_op(VPMULHUW, high, first, Operand::Register(second));
        for (signed, value, other) in [(signed[0], first, second), (signed[1], second, first)] {
            if !signed {
                continue;
            }
            // The unsigned value of a negative word is too large by 2^16.
            self.scoped(|split| {
                let excess = split.temporary()?;
                let value = Operand::Register(value);
                split.half_op_imm(SHIFT_WORDS, ARITHMETIC, excess, value, 15);
                split.half_op(VPAND, excess, excess, Operand::Register(other));
                split.half_op(VPSUBW, high, high, Operand::Register(excess));
                Ok(())
            })?;
        }
        let even = self.temporary()?;
        self.half_op_imm(SHIFT_DWORDS, LEFT, even, Operand::Register(high), 16);
        self.half_op_imm(VPBLENDW, even, low, Operand::Register(even), 0xAA);
        self.half_op_imm(SHIFT_DWORDS, RIGHT, low, Operand::Register(low), 16);
        self.half_op_imm(VPBLENDW, low, low, Operand::Register(high), 0xAA);
        Ok([even, low])
    }

    /// Add the old doublewords, with signed saturation if requested. `sign`
    /// has the sign of the exact sum.
    fn accumulate(
        &mut self,
        sum: u8,
        sign: u8,
        old: Operand,
        saturate: bool,
    ) -> Result<u8, LowerError> {
        let value = self.temporary()?;
        self.half_op(VPADDD, value, sum, old);
        if !saturate {
            return Ok(value);
        }
        let old = self.load(old)?;
        // An overflow gives a result whose sign differs from both operands.
        let overflow = self.temporary()?;
        let other = self.temporary()?;
        self.half_op(VPXOR, overflow, value, Operand::Register(sign));
        self.half_op(VPXOR, other, value, Operand::Register(old));
        self.half_op(VPAND, overflow, overflow, Operand::Register(other));
        // The limit has the sign of the operands.
        let old = Operand::Register(old);
        self.half_op_imm(SHIFT_DWORDS, ARITHMETIC, other, old, 31);
        self.half_op(VPXOR, other, other, dwords(0x7FFF_FFFF));
        let limit = Operand::Register(other);
        self.half_op_imm(VBLENDVPS, value, value, limit, Self::field(overflow));
        Ok(value)
    }

    /// Sum of unsigned doublewords with saturation, in a temporary.
    fn add_unsigned(&mut self, first: u8, second: Operand) -> Result<u8, LowerError> {
        let value = self.temporary()?;
        self.scoped(|split| {
            let carry = split.temporary()?;
            split.half_op(VPADDD, value, first, second);
            // Without a carry, the sum is not below an operand.
            split.half_op(VPMAXUD, carry, first, Operand::Register(value));
            split.half_op(compare_equal(4), carry, carry, Operand::Register(value));
            split.half_op(VPXOR, carry, carry, dwords(u32::MAX));
            split.half_op(VPOR, value, value, Operand::Register(carry));
            Ok(())
        })?;
        Ok(value)
    }

    /// Multiples of 2^32 that are missing in `value`, the sum of `first` and
    /// `second`: 1, 0 or -1.
    fn signed_carry(&mut self, value: u8, first: u8, second: Operand) -> Result<u8, LowerError> {
        let overflow = self.temporary()?;
        self.scoped(|split| {
            let other = split.temporary()?;
            split.half_op(VPXOR, overflow, value, Operand::Register(first));
            split.half_op(VPXOR, other, value, second);
            split.half_op(VPAND, overflow, overflow, Operand::Register(other));
            let sign = Operand::Register(overflow);
            split.half_op_imm(SHIFT_DWORDS, ARITHMETIC, overflow, sign, 31);
            let first = Operand::Register(first);
            split.half_op_imm(SHIFT_DWORDS, ARITHMETIC, other, first, 31);
            split.half_op(VPOR, other, other, dwords(1));
            split.half_op(VPAND, overflow, overflow, Operand::Register(other));
            Ok(())
        })?;
        Ok(overflow)
    }

    /// 52 bits of the product of 52-bit integers, added to `old`. The factors
    /// consist of digits with 26 bits.
    fn fraction_product(
        &mut self,
        high: bool,
        first: u8,
        second: u8,
        old: Operand,
    ) -> Result<u8, LowerError> {
        let digit = qwords((1 << 26) - 1);
        let register = Operand::Register;
        let [low, middle] = [self.temporary()?, self.temporary()?];
        let upper = self.temporary()?;
        let [first_high, second_high] = [self.temporary()?, self.temporary()?];
        let second_low = self.temporary()?;
        self.half_op(VPAND, low, first, digit);
        self.half_op(VPAND, second_low, second, digit);
        self.half_op_imm(SHIFT_QWORDS, RIGHT, first_high, register(first), 26);
        self.half_op(VPAND, first_high, first_high, digit);
        self.half_op_imm(SHIFT_QWORDS, RIGHT, second_high, register(second), 26);
        self.half_op(VPAND, second_high, second_high, digit);

        self.half_op(VPMULUDQ, middle, low, register(second_high));
        self.half_op(VPMULUDQ, upper, first_high, register(second_low));
        self.half_op(VPADDQ, middle, middle, register(upper));
        self.half_op(VPMULUDQ, low, low, register(second_low));
        // low += (middle % 2^26) << 26, which stays below 2^53.
        self.half_op(VPAND, upper, middle, digit);
        self.half_op_imm(SHIFT_QWORDS, LEFT, upper, register(upper), 26);
        self.half_op(VPADDQ, low, low, register(upper));
        if high {
            self.half_op(VPMULUDQ, upper, first_high, register(second_high));
            self.half_op_imm(SHIFT_QWORDS, RIGHT, middle, register(middle), 26);
            self.half_op(VPADDQ, upper, upper, register(middle));
            self.half_op_imm(SHIFT_QWORDS, RIGHT, low, register(low), 52);
            self.half_op(VPADDQ, low, low, register(upper));
        } else {
            self.half_op(VPAND, low, low, qwords((1 << 52) - 1));
        }
        self.half_op(VPADDQ, low, low, old);
        Ok(low)
    }

    /// Sums of four absolute differences. The immediate shuffles the
    /// doublewords of the second source, and each quadword compares two groups
    /// of the first source with four groups that start at the bytes 0 to 3.
    fn absolute_differences(&mut self, first: u8, second: Operand) -> Result<u8, LowerError> {
        let register = Operand::Register;
        let shuffled = self.temporary()?;
        let order = self.insn.immediate;
        self.half_op_imm(VPSHUFD, shuffled, 0, second, order);
        let sums = [self.temporary()?, self.temporary()?];
        for (quadword, sum) in sums.into_iter().enumerate() {
            let start = 8 * quadword as u8;
            // Doubleword n of a lane belongs to word n of the quadword.
            let group = byte_order(|byte| start + (byte as u8 / 8) * 4 + byte as u8 % 4);
            let window = byte_order(|byte| start + byte as u8 / 4 + byte as u8 % 4);
            self.scoped(|split| {
                let [other, difference] = [split.temporary()?, split.temporary()?];
                split.half_op(VPSHUFB, sum, first, group);
                split.half_op(VPSHUFB, other, shuffled, window);
                split.half_op(VPSUBUSB, difference, sum, register(other));
                split.half_op(VPSUBUSB, other, other, register(sum));
                split.half_op(VPOR, sum, other, register(difference));
                split.half_op(VPMADDUBSW, sum, sum, constant(1, |_| 1));
                split.half_op(VPMADDWD, sum, sum, constant(2, |_| 1));
                Ok(())
            })?;
        }
        self.half_op(VPACKUSDW, sums[0], sums[0], register(sums[1]));
        Ok(sums[0])
    }
}
