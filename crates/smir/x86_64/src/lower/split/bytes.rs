//! Instructions that select bits or bytes of an element, GF(2^8) arithmetic and
//! the cipher instructions on more than one 128-bit lane.

use super::emit::{
    HALF, Operand, Split, VMOVDQU_LOAD, VMOVDQU_STORE, VPAND, VPOR, VPSHUFB, VPXOR, Vex, broadcast,
    compare_equal, constant, memory_operand, qwords, vex,
};
use super::encoding::Evex;
use super::integer::compare_greater;
use super::lanes::byte_order;
use crate::LowerError;

const VPADDB: Vex = vex(1, 1, 0xFC);
const VPADDUSB: Vex = vex(1, 1, 0xDC);
const VPMULLW: Vex = vex(1, 1, 0xD5);
const VEXTRACTI128: Vex = vex(3, 1, 0x39);
const VINSERTI128: Vex = vex(3, 1, 0x38);
/// Shifts of words and quadwords by an immediate. `ModRM.reg` selects the
/// direction.
const SHIFT_WORDS: Vex = vex(1, 1, 0x71);
const SHIFT_QWORDS: Vex = vex(1, 1, 0x73);
const RIGHT: u8 = 2;
const LEFT: u8 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Bytes {
    /// `VPMULTISHIFTQB`.
    MultiShift,
    /// `VPSHUFBITQMB`.
    BitShuffle,
    /// `VGF2P8MULB`.
    FieldProduct,
    /// `VGF2P8AFFINEQB`, `VGF2P8AFFINEINVQB`.
    Affine { inverse: bool },
    /// `VPCONFLICTD`, `VPCONFLICTQ`.
    Conflict,
    /// `VAESENC`, `VAESENCLAST`, `VAESDEC`, `VAESDECLAST`, `VPCLMULQDQ`.
    Cipher { immediate: bool },
}

pub(super) fn bytes(insn: &Evex) -> Option<Bytes> {
    Some(match (insn.map, insn.pp, insn.opcode) {
        (2, 1, 0x83) if insn.w => Bytes::MultiShift,
        (2, 1, 0x8F) if !insn.w => Bytes::BitShuffle,
        (2, 1, 0xCF) if !insn.w => Bytes::FieldProduct,
        (3, 1, 0xCE | 0xCF) if insn.w => Bytes::Affine {
            inverse: insn.opcode == 0xCF,
        },
        (2, 1, 0xC4) => Bytes::Conflict,
        (2, 1, 0xDC..=0xDF) if insn.mask == 0 && has_ciphers() => {
            Bytes::Cipher { immediate: false }
        }
        (3, 1, 0x44) if insn.mask == 0 && has_ciphers() => Bytes::Cipher { immediate: true },
        _ => return None,
    })
}

/// Whether this host has the 128-bit cipher instructions.
fn has_ciphers() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::host_feature_detected!("aes") && crate::host_feature_detected!("pclmulqdq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl Bytes {
    /// Bytes per element of the writemask.
    fn element(self, insn: &Evex) -> u32 {
        match self {
            Self::Conflict => insn.wide_element(),
            _ => 1,
        }
    }

    /// Bytes of a repeated memory element.
    fn repeated(self, insn: &Evex) -> u32 {
        match self {
            Self::Conflict => insn.wide_element(),
            _ => 8,
        }
    }

    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if insn.b {
            self.repeated(insn)
        } else {
            insn.vector_bytes()
        }
    }
}

/// Product in GF(2^8) with the polynomial of AES, `x^8 + x^4 + x^3 + x + 1`.
fn field_product(first: u8, second: u8) -> u8 {
    let mut product = 0;
    for bit in (0..8).rev() {
        product = (product << 1) ^ if product & 0x80 != 0 { 0x1B } else { 0 };
        if second >> bit & 1 != 0 {
            product ^= first;
        }
    }
    product
}

/// Inverse in GF(2^8), and zero for zero: the power 254.
fn field_inverse(value: u8) -> u8 {
    (0..254).fold(1, |power, _| field_product(power, value))
}

impl Split<'_> {
    pub(super) fn byte_operation(&mut self, operation: Bytes) -> Result<(), LowerError> {
        let element = operation.element(&self.insn);
        let second = self.second(operation.repeated(&self.insn))?;
        match operation {
            Bytes::BitShuffle => {
                let mut lanes = Vec::with_capacity(2);
                for half in 0..self.halves() {
                    let value = self.temporary()?;
                    self.scoped(|split| split.test_bits(value, half, second[half]))?;
                    lanes.push(value);
                }
                self.collect(1, &lanes)
            }
            Bytes::Conflict => self.conflicts(element, second),
            _ => self.each_half(element, |split, half| {
                let first = split.load(split.first(half))?;
                match operation {
                    Bytes::MultiShift => split.multi_shift(first, second[half]),
                    Bytes::FieldProduct => split.multiply_fields(first, second[half]),
                    Bytes::Affine { inverse } => {
                        let value = if inverse {
                            split.invert_fields(first)?
                        } else {
                            first
                        };
                        split.affine(value, second[half])
                    }
                    Bytes::Cipher { immediate } => split.cipher(immediate, first, second[half]),
                    Bytes::BitShuffle | Bytes::Conflict => unreachable!("handled above"),
                }
            }),
        }
    }

    /// Bytes of the quadwords in `data` at `positions`, bits 3 to 5 of
    /// `control`. Returns the bytes and the positions.
    fn quadword_bytes(&mut self, data: u8, control: u8) -> Result<(u8, u8), LowerError> {
        let [value, positions] = [self.temporary()?, self.temporary()?];
        let source = Operand::Register(control);
        self.half_op_imm(SHIFT_WORDS, RIGHT, positions, source, 3);
        self.half_op(VPAND, positions, positions, constant(1, |_| 7));
        let quadword = byte_order(|byte| byte as u8 & 8);
        self.half_op(VPOR, positions, positions, quadword);
        self.half_op(VPSHUFB, value, data, Operand::Register(positions));
        Ok((value, positions))
    }

    /// One byte of `table` per byte, selected by the lowest three bits of
    /// `control`.
    fn select_by_bit(&mut self, control: u8, table: impl Fn(u32) -> u8) -> Result<u8, LowerError> {
        let value = self.temporary()?;
        self.scoped(|split| {
            let index = split.temporary()?;
            split.half_op(VPAND, index, control, constant(1, |_| 7));
            split.half_op(VMOVDQU_LOAD, value, 0, byte_order(|byte| table(byte & 7)));
            split.half_op(VPSHUFB, value, value, Operand::Register(index));
            Ok(())
        })?;
        Ok(value)
    }

    /// Eight bits of a quadword from the position in every byte of `control`
    /// on. The quadword continues with its lowest bits.
    fn multi_shift(&mut self, control: u8, data: Operand) -> Result<u8, LowerError> {
        let register = Operand::Register;
        let data = self.load(data)?;
        let (low, positions) = self.quadword_bytes(data, control)?;
        let high = positions;
        self.half_op(VPADDB, high, positions, constant(1, |_| 1));
        // Position 7 continues at 0 of the same quadword.
        self.half_op(VPAND, high, high, constant(1, |_| 7));
        self.half_op(VPOR, high, high, byte_order(|byte| byte as u8 & 8));
        self.half_op(VPSHUFB, high, data, register(high));
        // A shift by n to the right is a multiplication by 2^(7 - n) with a
        // shift by 7.
        let factors = self.select_by_bit(control, |count| 0x80 >> count)?;
        let [even, odd] = [self.temporary()?, self.temporary()?];
        let factor = self.temporary()?;
        let low_bytes = constant(2, |_| 0x00FF);
        self.half_op(VPAND, even, low, low_bytes);
        self.half_op_imm(SHIFT_WORDS, LEFT, odd, register(high), 8);
        self.half_op(VPOR, even, even, register(odd));
        self.half_op(VPAND, factor, factors, low_bytes);
        self.half_op(VPMULLW, even, even, register(factor));
        self.half_op_imm(SHIFT_WORDS, RIGHT, even, register(even), 7);
        self.half_op(VPAND, even, even, low_bytes);

        let high_bytes = constant(2, |_| 0xFF00);
        self.half_op_imm(SHIFT_WORDS, RIGHT, low, register(low), 8);
        self.half_op(VPAND, odd, high, high_bytes);
        self.half_op(VPOR, odd, odd, register(low));
        self.half_op_imm(SHIFT_WORDS, RIGHT, factor, register(factors), 8);
        self.half_op(VPMULLW, odd, odd, register(factor));
        self.half_op_imm(SHIFT_WORDS, LEFT, odd, register(odd), 1);
        self.half_op(VPAND, odd, odd, high_bytes);
        self.half_op(VPOR, even, even, register(odd));
        Ok(even)
    }

    /// Selected bytes that are all ones where the bit of a quadword at the
    /// position in `control` is set.
    fn test_bits(&mut self, value: u8, half: usize, control: Operand) -> Result<(), LowerError> {
        let mask = self.writemask(half, 1)?;
        let data = self.load(self.first(half))?;
        let control = self.load(control)?;
        let (bytes, _) = self.quadword_bytes(data, control)?;
        let bits = self.select_by_bit(control, |bit| 1 << bit)?;
        self.half_op(VPAND, bytes, bytes, Operand::Register(bits));
        self.half_op(compare_equal(1), value, bytes, Operand::Register(bits));
        if let Some(mask) = mask {
            self.half_op(VPAND, value, value, Operand::Register(mask));
        }
        Ok(())
    }

    /// Double the bytes of `value` and return those that lost a set bit.
    fn double_bytes(&mut self, carry: u8, zero: u8, value: u8) {
        self.half_op(compare_greater(1), carry, zero, Operand::Register(value));
        self.half_op(VPADDB, value, value, Operand::Register(value));
    }

    pub(super) fn multiply_fields(&mut self, first: u8, second: Operand) -> Result<u8, LowerError> {
        let register = Operand::Register;
        let [product, factor] = [self.temporary()?, self.temporary()?];
        let [zero, carry] = [self.temporary()?, self.temporary()?];
        self.half_op(VMOVDQU_LOAD, factor, 0, second);
        self.half_op(VPXOR, zero, zero, register(zero));
        self.double_bytes(carry, zero, factor);
        self.half_op(VPAND, product, carry, register(first));
        for _ in 1..8 {
            self.double_bytes(carry, zero, product);
            self.half_op(VPAND, carry, carry, constant(1, |_| 0x1B));
            self.half_op(VPXOR, product, product, register(carry));
            self.double_bytes(carry, zero, factor);
            self.half_op(VPAND, carry, carry, register(first));
            self.half_op(VPXOR, product, product, register(carry));
        }
        Ok(product)
    }

    /// Inverse of every byte, from one table for each upper hexadecimal digit.
    pub(super) fn invert_fields(&mut self, value: u8) -> Result<u8, LowerError> {
        let result = self.temporary()?;
        self.half_op(VPXOR, result, result, Operand::Register(result));
        self.scoped(|split| {
            let [index, table] = [split.temporary()?, split.temporary()?];
            for digit in 0..16u8 {
                // Bytes of other tables get bit 7, which selects zero.
                split.half_op(VPXOR, index, value, constant(1, |_| u64::from(digit) << 4));
                split.half_op(VPADDUSB, index, index, constant(1, |_| 0x70));
                let inverses = byte_order(|byte| field_inverse(digit << 4 | byte as u8));
                split.half_op(VMOVDQU_LOAD, table, 0, inverses);
                split.half_op(VPSHUFB, table, table, Operand::Register(index));
                split.half_op(VPOR, result, result, Operand::Register(table));
            }
            Ok(())
        })?;
        Ok(result)
    }

    /// Product of the bit matrix in every quadword with its bytes in `value`,
    /// plus the immediate.
    pub(super) fn affine(&mut self, value: u8, matrix: Operand) -> Result<u8, LowerError> {
        let register = Operand::Register;
        let [columns, bits] = [self.temporary()?, self.temporary()?];
        let matrix = self.load(matrix)?;
        // Byte 7 is the row for bit 0. A transposition makes byte n the column
        // that bit n of the operand selects.
        let reversed = byte_order(|byte| byte as u8 ^ 7);
        self.half_op(VPSHUFB, columns, matrix, reversed);
        for (distance, selected) in [
            (7, 0x00AA_00AA_00AA_00AA),
            (14, 0x0000_CCCC_0000_CCCC),
            (28, 0x0000_0000_F0F0_F0F0),
        ] {
            self.half_op_imm(SHIFT_QWORDS, RIGHT, bits, register(columns), distance);
            self.half_op(VPXOR, bits, bits, register(columns));
            self.half_op(VPAND, bits, bits, qwords(selected));
            self.half_op(VPXOR, columns, columns, register(bits));
            self.half_op_imm(SHIFT_QWORDS, LEFT, bits, register(bits), distance);
            self.half_op(VPXOR, columns, columns, register(bits));
        }
        let [zero, selected] = [self.temporary()?, self.temporary()?];
        let [sum, column] = [self.temporary()?, self.temporary()?];
        self.half_op(VPXOR, zero, zero, register(zero));
        let added = u64::from(self.insn.immediate);
        self.half_op(VMOVDQU_LOAD, sum, 0, constant(1, |_| added));
        self.half_op(VMOVDQU_LOAD, bits, 0, register(value));
        for bit in (0..8u8).rev() {
            self.double_bytes(selected, zero, bits);
            let order = byte_order(|byte| byte as u8 & 8 | bit);
            self.half_op(VPSHUFB, column, columns, order);
            self.half_op(VPAND, column, column, register(selected));
            self.half_op(VPXOR, sum, sum, register(column));
        }
        Ok(sum)
    }

    /// For every element, one bit for each equal element below it.
    fn conflicts(&mut self, element: u32, source: [Operand; 2]) -> Result<(), LowerError> {
        let halves = self.halves();
        let lanes = HALF as u32 / element;
        if !self.insn.memory || self.insn.b {
            for (half, &source) in source.iter().enumerate().take(halves) {
                self.scoped(|split| {
                    let value = split.load(source)?;
                    let target = memory_operand(half as i32 * HALF);
                    split.half_op(VMOVDQU_STORE, value, 0, target);
                    Ok(())
                })?;
            }
        }
        let count = self.insn.vector_bytes() / element;
        self.each_half(element, |split, half| {
            let first = half as u32 * lanes;
            let value = split.temporary()?;
            split.half_op(VPXOR, value, value, Operand::Register(value));
            let equal = split.temporary()?;
            for other in 0..(first + lanes).min(count) - 1 {
                let repeated = memory_operand((other * element) as i32);
                split.half_op(broadcast(element), equal, 0, repeated);
                let elements = memory_operand(half as i32 * HALF);
                split.half_op(compare_equal(element), equal, equal, elements);
                let bit = |lane| u64::from(first + lane > other) << other;
                split.half_op(VPAND, equal, equal, constant(element, bit));
                split.half_op(VPOR, value, value, Operand::Register(equal));
            }
            Ok(value)
        })
    }

    /// The 128-bit instruction on both lanes of one half.
    fn cipher(&mut self, immediate: bool, first: u8, second: Operand) -> Result<u8, LowerError> {
        let insn = vex(self.insn.map, self.insn.pp, self.insn.opcode);
        let immediate = immediate.then_some(self.insn.immediate);
        let value = self.temporary()?;
        self.op(insn, false, value, first, second, immediate);
        if self.long() {
            let second = self.load(second)?;
            let [left, right] = [self.temporary()?, self.temporary()?];
            for (target, source) in [(left, first), (right, second)] {
                let target = Operand::Register(target);
                self.op(VEXTRACTI128, true, source, 0, target, Some(1));
            }
            self.op(insn, false, left, left, Operand::Register(right), immediate);
            let upper = Operand::Register(left);
            self.op(VINSERTI128, true, value, value, upper, Some(1));
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::{field_inverse, field_product};

    #[test]
    fn field_arithmetic_follows_the_polynomial_of_aes() {
        // FIPS 197, sections 4.2 and 4.2.1.
        assert_eq!(field_product(0x57, 0x83), 0xC1);
        assert_eq!(field_product(0x57, 0x13), 0xFE);
        assert_eq!(field_inverse(0), 0);
        assert_eq!(field_inverse(0x53), 0xCA);
        for value in 1..=255 {
            assert_eq!(field_product(value, field_inverse(value)), 1);
        }
    }
}
