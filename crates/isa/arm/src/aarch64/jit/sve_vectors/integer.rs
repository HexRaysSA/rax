//! Integer arithmetic, logical operations and shifts within elements.

use super::builder::*;
use super::*;
use crate::aarch64::execute::math::sve_pattern_count;
use rax_smir::ir::types::VReg;

const SQADD: u32 = 0x4e20_0c00;
const UQADD: u32 = 0x6e20_0c00;
const SQSUB: u32 = 0x4e20_2c00;
const UQSUB: u32 = 0x6e20_2c00;
const SSHL: u32 = 0x4e20_4400;
const USHL: u32 = 0x6e20_4400;
/// The bit that makes many instructions unsigned.
const UNSIGNED: u32 = 1 << 29;

/// What happens to the low half of a product whose high half is the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rounding {
    None,
    /// To the closest number, and to the larger one of two.
    Up,
    /// To the closest number, and to the smaller one of two.
    Down,
}

impl Builder {
    /// Major opcode 0x04.
    pub(super) fn integer(&mut self) -> Option<()> {
        if self.field(21, 1) != 0 {
            return self.unpredicated_integer();
        }
        match self.field(13, 3) {
            0b000 => self.predicated_binary(),
            0b001 => self.reduction(),
            0b010 | 0b011 | 0b110 | 0b111 => {
                self.multiply_accumulate();
                Some(())
            }
            0b100 => self.predicated_shift(),
            _ => self.predicated_unary(),
        }
    }

    fn predicated_binary(&mut self) -> Option<()> {
        const SMULH_GENERAL: u32 = 0x9b40_7c00;
        const UMULH_GENERAL: u32 = 0x9bc0_7c00;
        let size = self.size();
        let sized = size << 22;
        let (a, b) = (self.zd(), self.zn());
        let operation = self.zm();
        let unsigned = operation & 1 != 0;
        let result = match operation {
            0b00000 => self.binary(ADD | sized, a, b),
            0b00001 => self.binary(SUB | sized, a, b),
            0b00011 => self.binary(SUB | sized, b, a),
            0b01000 | 0b01001 => self.extremum(size, unsigned, true, a, b),
            0b01010 | 0b01011 => self.extremum(size, unsigned, false, a, b),
            0b01100 | 0b01101 => self.absolute_difference(size, unsigned, a, b),
            0b10000 => self.multiply(size, a, b),
            0b10010 | 0b10011 if size == 3 => {
                let opcode = if unsigned {
                    UMULH_GENERAL
                } else {
                    SMULH_GENERAL
                };
                self.general_elements(size, opcode, a, b)
            }
            0b10010 | 0b10011 => self.multiply_high(size, unsigned, a, b),
            0b10100..=0b10111 => {
                // SDIV and UDIV, whose results for a divisor of zero and for an
                // overflow are the same.
                let opcode = 0x1ac0_0c00 & !(u32::from(unsigned) << 10) | (size & 1) << 31;
                let (n, m) = if operation & 2 == 0 { (a, b) } else { (b, a) };
                self.general_elements(size, opcode, n, m)
            }
            0b11000 => self.binary(ORR, a, b),
            0b11001 => self.binary(EOR, a, b),
            0b11010 => self.binary(AND, a, b),
            0b11011 => self.binary(BIC, a, b),
            _ => return None,
        };
        self.merge(size, result);
        Some(())
    }

    pub(super) fn absolute_difference(&mut self, size: u32, unsigned: bool, a: u32, b: u32) -> u32 {
        const SABD: u32 = 0x4e20_7400;
        let u = if unsigned { UNSIGNED } else { 0 };
        let sized = size << 22;
        if size < 3 {
            return self.binary(SABD | u | sized, a, b);
        }
        // Negate the difference where it is negative.
        let negative = self.binary(CMGT | u | sized, b, a);
        let result = self.binary(SUB | sized, a, b);
        self.three(EOR, result, result, negative);
        self.three(SUB | sized, result, result, negative);
        result
    }

    /// The high halves of products of elements of up to 32 bits.
    fn multiply_high(&mut self, size: u32, unsigned: bool, a: u32, b: u32) -> u32 {
        const SMULL: u32 = 0x0e20_c000;
        const UPPER: u32 = 1 << 30;
        let opcode = SMULL | if unsigned { UNSIGNED } else { 0 } | size << 22;
        let low = self.binary(opcode, a, b);
        let high = self.binary(opcode | UPPER, a, b);
        self.three(UZP2 | size << 22, low, low, high);
        low
    }

    fn multiply_accumulate(&mut self) {
        const MLA: u32 = 0x4e20_9400;
        let size = self.size();
        let sized = size << 22;
        let (zd, first, second) = (self.zd(), self.zn(), self.zm());
        // MLA and MLS accumulate in Zda, MAD and MSB multiply Zdn.
        let (addend, factor) = if self.field(15, 1) == 0 {
            (zd, first)
        } else {
            (first, zd)
        };
        let subtracts = self.field(13, 1) != 0;
        let result = if size == 3 {
            let product = self.multiply(size, factor, second);
            let opcode = if subtracts { SUB } else { ADD };
            self.three(opcode | sized, product, addend, product);
            product
        } else {
            let result = self.copied(addend);
            let opcode = MLA | if subtracts { UNSIGNED } else { 0 };
            self.three(opcode | sized, result, factor, second);
            result
        };
        self.merge(size, result);
    }

    fn reduction(&mut self) -> Option<()> {
        let size = self.size();
        let (zd, zn) = (self.zd(), self.zn());
        let operation = self.zm();
        match operation {
            0b00000 | 0b00001 => self.sum(size, operation == 0),
            0b01000..=0b01011 => {
                self.extreme_element(size, operation & 1 != 0, operation < 0b01010)
            }
            0b10000 => {
                // MOVPRFX (zeroing).
                let mask = self.mask(size);
                self.three(AND, zd, zn, mask);
            }
            0b10001 => self.merge(size, zn),
            0b11000 | 0b11001 | 0b11010 => {
                let (opcode, inactive) = match operation {
                    0b11000 => (ORR, AND),
                    0b11001 => (EOR, AND),
                    _ => (AND, ORN),
                };
                let result = self.mask(size);
                self.three(inactive, result, zn, result);
                let other = self.temporary();
                self.extract(other, result, result, 8);
                self.three(opcode, result, result, other);
                // Exchange halves of ever smaller parts, down to one element.
                for (bytes, reverse) in [(4, 0x4ea0_0800), (2, 0x6e60_0800), (1, 0x4e20_1800)] {
                    if bytes >= 1 << size {
                        self.two(reverse, other, result);
                        self.three(opcode, result, result, other);
                    }
                }
                self.element_to_scalar(size, zd, result, 0);
            }
            _ => return None,
        }
        Some(())
    }

    /// `SADDV` and `UADDV`, which have a sum of 64 bits.
    fn sum(&mut self, size: u32, signed: bool) {
        const UADDLP: u32 = 0x6e20_2800;
        const ADDP_SCALAR: u32 = 0x5ef1_b800;
        let (zd, zn) = (self.zd(), self.zn());
        let active = self.mask(size);
        self.three(AND, active, zn, active);
        let opcode = UADDLP & !(u32::from(signed) << 29);
        for size in size..3 {
            self.two(opcode | size << 22, active, active);
        }
        self.two(ADDP_SCALAR, zd, active);
    }

    /// `SMAXV`, `UMAXV`, `SMINV` and `UMINV`.
    fn extreme_element(&mut self, size: u32, unsigned: bool, largest: bool) {
        const SMAXV: u32 = 0x4e30_a800;
        const SMINV: u32 = 0x4e31_a800;
        const FMOV_DOUBLE: u32 = 0x1e60_4000;
        let (zd, zn) = (self.zd(), self.zn());
        let sign = 1 << ((8 << size) - 1);
        let identity = match (unsigned, largest) {
            (true, true) => 0,
            (true, false) => u64::MAX,
            (false, true) => sign,
            (false, false) => sign - 1,
        };
        let active = self.mask(size);
        let identity = self.constant(splat(size, identity));
        self.three(BSL, active, zn, identity);
        if size == 3 {
            let other = self.temporary();
            self.extract(other, active, active, 8);
            let result = self.extremum(size, unsigned, largest, active, other);
            self.two(FMOV_DOUBLE, zd, result);
        } else {
            let opcode = if largest { SMAXV } else { SMINV };
            let u = if unsigned { UNSIGNED } else { 0 };
            self.two(opcode | u | size << 22, zd, active);
        }
    }

    fn predicated_shift(&mut self) -> Option<()> {
        let operation = self.zm();
        if operation < 0b10000 {
            return self.predicated_shift_by_immediate(operation);
        }
        let size = self.size();
        let (a, b) = (self.zd(), self.zn());
        let wide = operation & 0b01000 != 0;
        // The reversed forms shift the second operand.
        let (value, amount) = if operation & 0b00100 != 0 {
            (b, a)
        } else {
            (a, b)
        };
        let result = self.shift(size, operation & 3, value, amount, wide)?;
        self.merge(size, result);
        Some(())
    }

    /// Shift right with sign (0) or without (1), or left (3), by unsigned
    /// amounts, which are doublewords if `wide`.
    fn shift(
        &mut self,
        size: u32,
        operation: u32,
        value: u32,
        amount: u32,
        wide: bool,
    ) -> Option<u32> {
        // All larger amounts have the effect of 64, which fits into the signed
        // byte that SSHL and USHL use.
        let amount_size = if wide { 3 } else { size };
        let most = self.constant(splat(amount_size, 64));
        let amount = self.extremum(amount_size, true, false, amount, most);
        if wide {
            for size in size..3 {
                self.three(TRN1 | size << 22, amount, amount, amount);
            }
        }
        let opcode = match operation {
            0 => SSHL,
            1 | 3 => USHL,
            _ => return None,
        };
        if operation != 3 {
            self.two(NEG | size << 22, amount, amount);
        }
        self.three(opcode | size << 22, amount, value, amount);
        Some(amount)
    }

    fn predicated_shift_by_immediate(&mut self, operation: u32) -> Option<()> {
        const SRSHR: u32 = 0x4f00_2400;
        const URSHR: u32 = 0x6f00_2400;
        const SQSHL: u32 = 0x4f00_7400;
        const UQSHL: u32 = 0x6f00_7400;
        const SQSHLU: u32 = 0x6f00_6400;
        let zd = self.zd();
        // The size and the amount have the encoding of Advanced SIMD.
        let immediate = self.size() << 5 | self.field(5, 5);
        let size = immediate.checked_ilog2()?.checked_sub(3)?;
        let opcode = match operation {
            0b00000 => SSHR,
            0b00001 => USHR,
            0b00011 => SHL,
            0b00100 => {
                self.divide_by_power(size, (16 << size) - immediate);
                return Some(());
            }
            0b00110 => SQSHL,
            0b00111 => UQSHL,
            0b01100 => SRSHR,
            0b01101 => URSHR,
            0b01111 => SQSHLU,
            _ => return None,
        };
        let shift = |builder: &mut Self| builder.unary(opcode | immediate << 16, zd);
        let result = if matches!(opcode, SQSHL | UQSHL | SQSHLU) {
            let mut result = 0;
            self.keeping_status(|builder| result = shift(builder));
            result
        } else {
            shift(self)
        };
        self.merge(size, result);
        Some(())
    }

    /// `ASRD`: a division by a power of 2 that rounds towards zero.
    fn divide_by_power(&mut self, size: u32, amount: u32) {
        let zd = self.zd();
        let bits = 8 << size;
        if amount == bits {
            let zero = self.constant(0);
            self.merge(size, zero);
            return;
        }
        // Add the divisor minus 1 to negative numbers.
        let result = self.temporary();
        self.shift_right(SSHR, size, result, zd, bits - 1);
        self.shift_right(USHR, size, result, result, bits - amount);
        self.three(ADD | size << 22, result, result, zd);
        self.shift_right(SSHR, size, result, result, amount);
        self.merge(size, result);
    }

    fn predicated_unary(&mut self) -> Option<()> {
        const ABS: u32 = 0x4e20_b800;
        const CLS: u32 = 0x4e20_4800;
        const CLZ: u32 = 0x6e20_4800;
        const CNT: u32 = 0x4e20_5800;
        const UADDLP: u32 = 0x6e20_2800;
        const CMEQ_ZERO: u32 = 0x4e20_9800;
        const FABS: u32 = 0x4ea0_f800;
        const FNEG: u32 = 0x6ea0_f800;
        let size = self.size();
        let sized = size << 22;
        let zn = self.zn();
        let operation = self.zm();
        let result = match operation {
            // SXTB to UXTW.
            0b10000..=0b10101 => {
                let bits = (8 << size) - (8 << (operation >> 1 & 3));
                let right = if operation & 1 == 0 { SSHR } else { USHR };
                let result = self.temporary();
                self.shift_left(SHL, size, result, zn, bits);
                self.shift_right(right, size, result, result, bits);
                result
            }
            0b10110 => self.unary(ABS | sized, zn),
            0b10111 => self.unary(NEG | sized, zn),
            0b11000 | 0b11001 if size == 3 => {
                const CLZ_GENERAL: u32 = 0xdac0_1000;
                let opcode = CLZ_GENERAL | (operation & 1 ^ 1) << 10;
                self.general_doublewords(opcode, zn)
            }
            0b11000 => self.unary(CLS | sized, zn),
            0b11001 => self.unary(CLZ | sized, zn),
            0b11010 => {
                let result = self.unary(CNT, zn);
                for size in 0..size {
                    self.two(UADDLP | size << 22, result, result);
                }
                result
            }
            // CNOT. The comparison gives -1 for true.
            0b11011 => {
                let result = self.unary(CMEQ_ZERO | sized, zn);
                self.two(NEG | sized, result, result);
                result
            }
            0b11100 | 0b11101 => {
                let opcode = if operation & 1 == 0 { FABS } else { FNEG };
                let precision = match size {
                    1 => 0x0058_0000,
                    2 => 0,
                    3 => 1 << 22,
                    _ => return None,
                };
                self.unary(opcode | precision, zn)
            }
            0b11110 => self.unary(NOT, zn),
            _ => return None,
        };
        self.merge(size, result);
        Some(())
    }

    /// Apply an instruction for one general-purpose register to both doublewords.
    fn general_doublewords(&mut self, opcode: u32, rn: u32) -> u32 {
        let result = self.temporary();
        for index in 0..2 {
            self.element_to_general(3, G0, rn, index);
            self.general(opcode | G0 << 5 | G0, RD | RN);
            if index == 0 {
                self.general_to_vector(true, result, G0);
            } else {
                self.general_to_element(3, result, index, G0);
            }
        }
        result
    }

    fn unpredicated_integer(&mut self) -> Option<()> {
        let size = self.size();
        let sized = size << 22;
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        match self.field(10, 6) {
            0b000100 => self.saturating(SQADD | sized, zd, zn, zm),
            0b000101 => self.saturating(UQADD | sized, zd, zn, zm),
            0b000110 => self.saturating(SQSUB | sized, zd, zn, zm),
            0b000111 => self.saturating(UQSUB | sized, zd, zn, zm),
            0b001101 => self.exclusive_or_and_rotate(),
            0b001111 => return self.bitwise_select(),
            0b010000..=0b010011 => self.index(),
            0b011000 => {
                let product = self.multiply(size, zn, zm);
                self.copy(zd, product);
            }
            0b011010 | 0b011011 => {
                let unsigned = self.field(10, 1) != 0;
                let result = if size == 3 {
                    let opcode = 0x9b40_7c00 | u32::from(unsigned) << 23;
                    self.general_elements(size, opcode, zn, zm)
                } else {
                    self.multiply_high(size, unsigned, zn, zm)
                };
                self.copy(zd, result);
            }
            0b011100 | 0b011101 => {
                let rounds = self.field(10, 1) != 0;
                let result = self.doubling_multiply_high(size, rounds, zn, zm);
                self.copy(zd, result);
            }
            0b100000 | 0b100001 | 0b100011 => {
                let result = self.shift(size, self.field(10, 2), zn, zm, true)?;
                self.copy(zd, result);
            }
            0b101000..=0b101011 => self.address(),
            0b101100 => return self.trigonometric_select(),
            0b101110 if zm == 0 => return self.exponential_accelerator(),
            0b110000..=0b110011 => return self.add_element_count(),
            _ => return None,
        }
        Some(())
    }

    fn saturating(&mut self, opcode: u32, rd: u32, rn: u32, rm: u32) {
        self.keeping_status(|builder| builder.three(opcode, rd, rn, rm));
    }

    /// `XAR`.
    fn exclusive_or_and_rotate(&mut self) {
        const SLI: u32 = 0x6f00_5400;
        let zd = self.zd();
        let immediate = self.size() << 5 | self.zm();
        let size = immediate.ilog2() - 3;
        let amount = (16 << size) - immediate;
        let value = self.binary(EOR, zd, self.zn());
        let bits = 8 << size;
        if amount == bits {
            self.copy(zd, value);
        } else {
            self.shift_right(USHR, size, zd, value, amount);
            self.shift_left(SLI, size, zd, value, bits - amount);
        }
    }

    /// `BSL1N`, `BSL2N` and `NBSL`. `BSL` has a form of its own.
    fn bitwise_select(&mut self) -> Option<()> {
        let (zd, zk, zm) = (self.zd(), self.zn(), self.zm());
        let operation = self.size();
        let selector = self.copied(zk);
        let (first, second) = match operation {
            0b01 => (self.unary(NOT, zd), zm),
            0b10 => (zd, self.unary(NOT, zm)),
            0b11 => (zd, zm),
            _ => return None,
        };
        self.three(BSL, selector, first, second);
        if operation == 0b11 {
            self.two(NOT, zd, selector);
        } else {
            self.copy(zd, selector);
        }
        Some(())
    }

    /// `INDEX`.
    fn index(&mut self) {
        let size = self.size();
        let sized = size << 22;
        let zd = self.zd();
        let signed = |field: u32| i64::from((field << 27) as i32 >> 27);
        let (start, step) = (self.zn(), self.zm());
        let (start_register, step_register) = (self.field(10, 1) != 0, self.field(11, 1) != 0);
        let series = |start: i64, step: i64| {
            elements(size, |index| (start + i64::from(index) * step) as u64)
        };
        let first = if start_register { 0 } else { signed(start) };
        if !step_register {
            let constant = series(first, signed(step));
            if start_register {
                self.fetch(G0, start, VReg::Imm(0));
                let base = self.duplicate_general(size, G0);
                let offsets = self.constant(constant);
                self.three(ADD | sized, zd, base, offsets);
            } else {
                self.constant_in(zd, constant);
            }
            return;
        }
        self.fetch(G0, step, VReg::Imm(0));
        let offsets = if size == 3 {
            let offsets = self.constant(0);
            self.general_to_element(3, offsets, 1, G0);
            offsets
        } else {
            let step = self.duplicate_general(size, G0);
            let numbers = self.constant(series(0, 1));
            self.multiply(size, step, numbers)
        };
        let base = if start_register {
            self.fetch(G0, start, VReg::Imm(0));
            self.duplicate_general(size, G0)
        } else {
            self.constant(splat(size, first as u64))
        };
        self.three(ADD | sized, zd, base, offsets);
    }

    /// `SQDMULH` and `SQRDMULH`.
    pub(super) fn doubling_multiply_high(
        &mut self,
        size: u32,
        rounds: bool,
        rn: u32,
        rm: u32,
    ) -> u32 {
        const SQDMULH: u32 = 0x4e20_b400;
        const SMULL: u32 = 0x0e20_c000;
        const SQSHRN: u32 = 0x0f00_9400;
        const ROUNDS: u32 = 1 << 11;
        const UPPER: u32 = 1 << 30;
        match size {
            0 => {
                // Bits [14:7] of the products.
                let opcode = SQSHRN | if rounds { ROUNDS } else { 0 } | (16 - 7) << 16;
                let low = self.binary(SMULL, rn, rm);
                let high = self.binary(SMULL | UPPER, rn, rm);
                self.keeping_status(|builder| {
                    builder.two(opcode, low, low);
                    builder.two(opcode | UPPER, low, high);
                });
                low
            }
            3 => self.doubling_multiply_high_doublewords(rounds, rn, rm),
            size => {
                let u = if rounds { UNSIGNED } else { 0 };
                let result = self.temporary();
                self.saturating(SQDMULH | u | size << 22, result, rn, rm);
                result
            }
        }
    }

    fn doubling_multiply_high_doublewords(&mut self, rounds: bool, rn: u32, rm: u32) -> u32 {
        let rounding = if rounds { Rounding::Up } else { Rounding::None };
        let (result, overflows) = self.high_doublewords(rounding, rn, rm);
        self.three(ADD | 3 << 22, result, result, overflows);
        result
    }

    /// The high halves of twice the products of doublewords, and minus one for
    /// those that are too large by one. They have the smallest number instead,
    /// which no other product gives.
    pub(super) fn high_doublewords(&mut self, rounding: Rounding, rn: u32, rm: u32) -> (u32, u32) {
        const SMULH: u32 = 0x9b40_7c00;
        const MUL: u32 = 0x9b00_7c00;
        const EXTR_63: u32 = 0x93c0_fc00;
        const UBFX_BIT_62: u32 = 0xd37e_f800;
        const AND_LOW_63: u32 = 0x9240_f800;
        const LSR_63: u32 = 0xd37f_fc00;
        const ADD_GENERAL: u32 = 0x8b00_0000;
        let result = self.temporary();
        for index in 0..2 {
            self.element_to_general(3, G0, rn, index);
            self.element_to_general(3, G1, rm, index);
            self.general_binary(SMULH, G2, G0, G1);
            self.general_binary(MUL, G0, G0, G1);
            // Bits [126:63] of the product.
            self.general_binary(EXTR_63, G1, G2, G0);
            match rounding {
                Rounding::None => {}
                Rounding::Up => {
                    self.general(UBFX_BIT_62 | G0 << 5 | G0, RD | RN);
                    self.general_binary(ADD_GENERAL, G1, G1, G0);
                }
                Rounding::Down => {
                    // One if bits [62:0] are more than half of their range.
                    self.general(AND_LOW_63 | G0 << 5 | G0, RD | RN);
                    self.immediate(G2, (1 << 62) - 1);
                    self.general_binary(ADD_GENERAL, G0, G0, G2);
                    self.general(LSR_63 | G0 << 5 | G0, RD | RN);
                    self.general_binary(ADD_GENERAL, G1, G1, G0);
                }
            }
            if index == 0 {
                self.general_to_vector(true, result, G1);
            } else {
                self.general_to_element(3, result, index, G1);
            }
        }
        // Only the square of the smallest number overflows, to that number.
        let smallest = self.constant(splat(3, 1 << 63));
        self.three(CMEQ | 3 << 22, smallest, smallest, result);
        (result, smallest)
    }

    /// `ADR`.
    fn address(&mut self) {
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        let shift = self.field(10, 2);
        let form = self.size();
        let size = if form == 0b10 { 2 } else { 3 };
        let offset = self.temporary();
        if form < 0b10 {
            // The low words, with or without sign.
            let right = if form == 0 { SSHR } else { USHR };
            self.shift_left(SHL, 3, offset, zm, 32);
            self.shift_right(right, 3, offset, offset, 32 - shift);
        } else {
            self.shift_left(SHL, size, offset, zm, shift);
        }
        self.three(ADD | size << 22, zd, zn, offset);
    }

    /// `INCH` to `UQDECD` of vectors.
    fn add_element_count(&mut self) -> Option<()> {
        let size = self.size();
        let sized = size << 22;
        let zd = self.zd();
        let elements = 16_usize >> size;
        let count = sve_pattern_count(self.field(5, 5), elements) as u64;
        let count = count * u64::from(self.field(16, 4) + 1);
        let saturates = self.field(20, 1) == 0;
        let opcode = match (saturates, self.field(10, 2)) {
            (true, 0b00) => SQADD,
            (true, 0b01) => UQADD,
            (true, 0b10) => SQSUB,
            (true, _) => UQSUB,
            (false, 0b00) => ADD,
            (false, 0b01) => SUB,
            _ => return None,
        };
        let count = self.constant(splat(size, count));
        if saturates {
            self.saturating(opcode | sized, zd, zd, count);
        } else {
            self.three(opcode | sized, zd, zd, count);
        }
        Some(())
    }

    /// The instructions of major opcode 0x25 that compute vectors.
    pub(super) fn integer_with_immediate(&mut self) -> Option<()> {
        let size = self.size();
        let sized = size << 22;
        let zd = self.zd();
        let operation = self.field(16, 6);
        if self.field(11, 5) == 0b10000 && matches!(operation, 0b101000..=0b101101) {
            return self.add_active_count(operation & 7);
        }
        if self.field(14, 2) != 0b11 {
            return None;
        }
        let immediate = u64::from(self.field(5, 8));
        let signed = immediate as u8 as i8 as i64 as u64;
        let shifted = immediate << (8 * self.field(13, 1));
        match operation {
            0b100000..=0b100111 => {
                // The immediate has no sign. The signed instructions of Advanced
                // SIMD would take its highest bit for one.
                let sign = 1_u64 << ((8 << size) - 1);
                if matches!(operation & 7, 0b100 | 0b110) && shifted >= sign {
                    let opcode = if operation & 2 == 0 { UQADD } else { UQSUB };
                    let bias = self.constant(splat(size, sign));
                    let constant = self.constant(splat(size, shifted));
                    let value = self.binary(EOR, zd, bias);
                    self.saturating(opcode | sized, value, value, constant);
                    self.three(EOR, zd, value, bias);
                    return Some(());
                }
                let constant = self.constant(splat(size, shifted));
                match operation & 7 {
                    0b000 => self.three(ADD | sized, zd, zd, constant),
                    0b001 => self.three(SUB | sized, zd, zd, constant),
                    0b011 => self.three(SUB | sized, zd, constant, zd),
                    0b100 => self.saturating(SQADD | sized, zd, zd, constant),
                    0b101 => self.saturating(UQADD | sized, zd, zd, constant),
                    0b110 => self.saturating(SQSUB | sized, zd, zd, constant),
                    0b111 => self.saturating(UQSUB | sized, zd, zd, constant),
                    _ => return None,
                }
            }
            0b101000..=0b101011 => {
                let unsigned = operation & 1 != 0;
                let immediate = if unsigned { immediate } else { signed };
                let constant = self.constant(splat(size, immediate));
                let result = self.extremum(size, unsigned, operation & 2 == 0, zd, constant);
                self.copy(zd, result);
            }
            0b110000 => {
                let constant = self.constant(splat(size, signed));
                let result = self.multiply(size, zd, constant);
                self.copy(zd, result);
            }
            // DUP.
            0b111000 => {
                let value = signed << (8 * self.field(13, 1));
                self.constant_in(zd, splat(size, value));
            }
            _ => return None,
        }
        Some(())
    }

    /// `INCP` to `UQDECP` of vectors: the predicate in bits [8:5] has the
    /// elements to count.
    fn add_active_count(&mut self, operation: u32) -> Option<()> {
        const CNT_BYTES: u32 = 0x0e20_5800;
        const ADDV_BYTES: u32 = 0x0e31_b800;
        let size = self.size();
        let sized = size << 22;
        let zd = self.zd();
        self.load_predicate(G0, self.field(5, 4));
        self.keep_element_bits(size, G0);
        let count = self.temporary();
        self.general_to_vector(false, count, G0);
        self.two(CNT_BYTES, count, count);
        self.two(ADDV_BYTES, count, count);
        let count = self.duplicate(size, count, 0);
        match operation {
            0b000 => self.saturating(SQADD | sized, zd, zd, count),
            0b001 => self.saturating(UQADD | sized, zd, zd, count),
            0b010 => self.saturating(SQSUB | sized, zd, zd, count),
            0b011 => self.saturating(UQSUB | sized, zd, zd, count),
            0b100 => self.three(ADD | sized, zd, zd, count),
            0b101 => self.three(SUB | sized, zd, zd, count),
            _ => return None,
        }
        Some(())
    }

    /// The predicated instructions of major opcode 0x44.
    pub(super) fn predicated_sve2(&mut self) -> Option<()> {
        if self.field(21, 1) != 0 {
            return None;
        }
        let size = self.size();
        let (a, b) = (self.zd(), self.zn());
        let operation = self.zm();
        let result = match self.field(13, 3) {
            0b100 => match operation >> 3 {
                0b00 | 0b01 => self.shift_by_signed(size, operation)?,
                0b10 => self.halving(size, operation & 7, a, b),
                _ => self.predicated_saturating(size, operation & 7, a, b),
            },
            0b101 => self.pairwise_or_unary(size, operation)?,
            _ => return None,
        };
        self.merge(size, result);
        Some(())
    }

    /// `SRSHL` to `UQRSHLR`. The amounts are signed elements.
    fn shift_by_signed(&mut self, size: u32, operation: u32) -> Option<u32> {
        const SHIFT: u32 = 0x4e20_4400;
        const SATURATES: u32 = 1 << 11;
        const ROUNDS: u32 = 1 << 12;
        let (a, b) = (self.zd(), self.zn());
        let u = u32::from(operation & 1 != 0) << 29;
        let form = operation >> 1;
        let (value, amount) = if form & 0b010 != 0 { (b, a) } else { (a, b) };
        let kind = match form & 0b101 {
            0b001 => ROUNDS,
            0b100 => SATURATES,
            0b101 => SATURATES | ROUNDS,
            _ => return None,
        };
        let amount = if size == 0 {
            self.copied(amount)
        } else {
            // Beyond 65, the effect of larger amounts stays the same.
            let most = self.constant(splat(size, 65));
            let least = self.constant(splat(size, -65_i64 as u64));
            let amount = self.extremum(size, false, false, amount, most);
            self.extremum(size, false, true, amount, least)
        };
        let opcode = SHIFT | u | kind | size << 22;
        if kind & SATURATES != 0 {
            self.saturating(opcode, amount, value, amount);
        } else {
            self.three(opcode, amount, value, amount);
        }
        Some(amount)
    }

    /// `SHADD` to `UHSUBR`.
    fn halving(&mut self, size: u32, operation: u32, a: u32, b: u32) -> u32 {
        const SHADD: u32 = 0x4e20_0400;
        const SHSUB: u32 = 0x4e20_2400;
        const SRHADD: u32 = 0x4e20_1400;
        const DOUBLEWORD: u32 = 3 << 22;
        let u = (operation & 1) << 29;
        let (first, second) = if operation >> 1 == 0b11 {
            (b, a)
        } else {
            (a, b)
        };
        if size < 3 {
            let opcode = match operation >> 1 {
                0b00 => SHADD,
                0b10 => SRHADD,
                _ => SHSUB,
            };
            return self.binary(opcode | u | size << 22, first, second);
        }
        let halve = SSHR | u;
        let odd = self.binary(EOR, first, second);
        match operation >> 1 {
            // Twice the common bits and the other ones, halved.
            0b00 => {
                self.shift_right(halve, 3, odd, odd, 1);
                let common = self.binary(AND, first, second);
                self.three(ADD | DOUBLEWORD, odd, odd, common);
                odd
            }
            0b10 => {
                self.shift_right(halve, 3, odd, odd, 1);
                let any = self.binary(ORR, first, second);
                self.three(SUB | DOUBLEWORD, odd, any, odd);
                odd
            }
            // The difference is the bits of the first number only, minus those
            // of the second one only. Halving both loses a borrow.
            _ => {
                let one = self.constant(splat(3, 1));
                let borrow = self.binary(BIC, second, first);
                self.three(AND, borrow, borrow, one);
                self.shift_right(halve, 3, odd, first, 1);
                let half = self.temporary();
                self.shift_right(halve, 3, half, second, 1);
                self.three(SUB | DOUBLEWORD, odd, odd, half);
                self.three(SUB | DOUBLEWORD, odd, odd, borrow);
                odd
            }
        }
    }

    /// `SQADD` to `UQSUBR`.
    fn predicated_saturating(&mut self, size: u32, operation: u32, a: u32, b: u32) -> u32 {
        const SUQADD: u32 = 0x4e20_3800;
        const USQADD: u32 = 0x6e20_3800;
        let sized = size << 22;
        let result = self.temporary();
        match operation {
            0b000 => self.saturating(SQADD | sized, result, a, b),
            0b001 => self.saturating(UQADD | sized, result, a, b),
            0b010 => self.saturating(SQSUB | sized, result, a, b),
            0b011 => self.saturating(UQSUB | sized, result, a, b),
            0b110 => self.saturating(SQSUB | sized, result, b, a),
            0b111 => self.saturating(UQSUB | sized, result, b, a),
            _ => {
                let opcode = if operation == 0b100 { SUQADD } else { USQADD };
                self.copy(result, a);
                self.keeping_status(|builder| builder.two(opcode | sized, result, b));
            }
        }
        result
    }

    fn pairwise_or_unary(&mut self, size: u32, operation: u32) -> Option<u32> {
        const SADALP: u32 = 0x4e20_6800;
        const URECPE: u32 = 0x4ea1_c800;
        const URSQRTE: u32 = 0x6ea1_c800;
        const SQABS: u32 = 0x4e20_7800;
        const SQNEG: u32 = 0x6e20_7800;
        let sized = size << 22;
        let (a, b) = (self.zd(), self.zn());
        let unsigned = operation & 1 != 0;
        Some(match operation {
            0b00000 => self.unary(URECPE, b),
            0b00001 => self.unary(URSQRTE, b),
            0b00100 | 0b00101 => {
                let result = self.copied(a);
                let u = if unsigned { UNSIGNED } else { 0 };
                self.two(SADALP | u | size.checked_sub(1)? << 22, result, b);
                result
            }
            0b01000 | 0b01001 => {
                let opcode = if unsigned { SQNEG } else { SQABS };
                let result = self.temporary();
                self.keeping_status(|builder| builder.two(opcode | sized, result, b));
                result
            }
            0b10001 | 0b10100..=0b10111 => {
                let first = self.binary(TRN1 | sized, a, b);
                let second = self.binary(TRN2 | sized, a, b);
                if operation == 0b10001 {
                    self.three(ADD | sized, first, first, second);
                    first
                } else {
                    self.extremum(size, unsigned, operation & 2 == 0, first, second)
                }
            }
            _ => return None,
        })
    }
}
