//! SVE2 instructions with elements of two sizes, and multiplications.
//!
//! The bottom and top forms read the even or the odd elements. Advanced SIMD has
//! the same operations for the lower halves of registers, so `UZP1` or `UZP2`
//! move the elements there first.

use super::builder::*;
use super::integer::Rounding;
use super::*;

/// The bit that makes many instructions unsigned.
const UNSIGNED: u32 = 1 << 29;
/// The bit that selects the upper halves of the sources.
const UPPER: u32 = 1 << 30;

// Instructions with narrow sources, whose size is in bits [23:22].
const SADDL: u32 = 0x0e20_0000;
const SADDW: u32 = 0x0e20_1000;
const SSUBL: u32 = 0x0e20_2000;
const SSUBW: u32 = 0x0e20_3000;
const SABAL: u32 = 0x0e20_5000;
const SABDL: u32 = 0x0e20_7000;
const SMLAL: u32 = 0x0e20_8000;
const SQDMLAL: u32 = 0x0e20_9000;
const SMLSL: u32 = 0x0e20_a000;
const SQDMLSL: u32 = 0x0e20_b000;
const SMULL: u32 = 0x0e20_c000;
const SQDMULL: u32 = 0x0e20_d000;
const PMULL: u32 = 0x0e20_e000;

const SQADD: u32 = 0x4e20_0c00;
const SQSUB: u32 = 0x4e20_2c00;
const SQRDMLAH: u32 = 0x6e00_8400;
const SQRDMLSH: u32 = 0x6e00_8c00;
const SADDLP: u32 = 0x4e20_2800;
const ADDP: u32 = 0x4e20_bc00;
const MLA: u32 = 0x4e20_9400;
const SSHLL: u32 = 0x0f00_a400;

fn unsigned_if(unsigned: bool) -> u32 {
    if unsigned { UNSIGNED } else { 0 }
}

impl Builder {
    /// The even or odd elements of `1 << size` bytes in the lower half.
    fn half(&mut self, size: u32, odd: bool, rn: u32) -> u32 {
        let select = if odd { UZP2 } else { UZP1 };
        self.binary(select | size << 22, rn, rn)
    }

    /// Both operands of an instruction with narrow sources.
    fn halves(&mut self, size: u32, odd: [bool; 2]) -> (u32, u32) {
        let first = self.half(size, odd[0], self.zn());
        let second = self.half(size, odd[1], self.zm());
        (first, second)
    }

    /// Major opcode 0x45.
    pub(super) fn widening(&mut self) -> Option<()> {
        if self.field(21, 1) != 0 {
            return match self.field(13, 3) {
                0b100 => self.character_match(),
                0b101 => self.segment_histogram(),
                0b110 => self.histogram(),
                _ => self.narrowing(),
            };
        }
        let size = self.size();
        let sized = size << 22;
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        let operation = self.field(10, 6);
        // Bits [23:22] have the size of the results.
        let narrow = size.wrapping_sub(1);
        let odd = operation & 1 != 0;
        let u = unsigned_if(operation & 2 != 0);
        let opcode = match operation >> 2 {
            0b0000 => SADDL,
            0b0001 => SSUBL,
            0b0011 => SABDL,
            0b0100 | 0b0101 => {
                let opcode = if operation >> 2 == 0b0100 {
                    SADDW
                } else {
                    SSUBW
                };
                let second = self.half(size.checked_sub(1)?, odd, zm);
                self.three(opcode | u | narrow << 22, zd, zn, second);
                return Some(());
            }
            0b0110 if u == 0 => {
                let (first, second) = self.halves(size.checked_sub(1)?, [odd, odd]);
                let product = self.doubled_product(size, first, second);
                self.copy(zd, product);
                return Some(());
            }
            0b0110 => return self.polynomial_product(size, odd),
            0b0111 => SMULL,
            0b1000 => {
                let (opcode, odd) = match operation & 3 {
                    0b00 => (SADDL, [false, true]),
                    0b10 => (SSUBL, [false, true]),
                    0b11 => (SSUBL, [true, false]),
                    _ => return None,
                };
                let (first, second) = self.halves(size.checked_sub(1)?, odd);
                self.three(opcode | narrow << 22, zd, first, second);
                return Some(());
            }
            0b1001 if u == 0 => {
                // EORBT and EORTB.
                let other = if odd { TRN1 } else { TRN2 };
                let result = self.binary(other | sized, zm, zm);
                self.three(EOR, result, zn, result);
                self.insert_alternate(size, odd, result);
                return Some(());
            }
            0b1010 => return self.shift_left_long(odd, u),
            0b1011 => return self.bit_permutation(size, operation & 3),
            0b1100 => {
                let (first, second) = self.halves(size.checked_sub(1)?, [odd, odd]);
                self.accumulate(SABAL | u | narrow << 22, zd, first, second);
                return Some(());
            }
            0b1101 if u == 0 => {
                self.add_with_carry(size, odd);
                return Some(());
            }
            0b1101 => return self.complex_add(size, odd),
            // SABA and UABA. `sve.rs` has the other sizes.
            0b1111 if size == 3 && operation & 2 != 0 => {
                let difference = self.absolute_difference(size, odd, zn, zm);
                self.three(ADD | sized, zd, zd, difference);
                return Some(());
            }
            _ => return None,
        };
        let (first, second) = self.halves(size.checked_sub(1)?, [odd, odd]);
        self.three(opcode | u | narrow << 22, zd, first, second);
        Some(())
    }

    /// Insert the even or odd elements of `result` into Zd.
    fn insert_alternate(&mut self, size: u32, odd: bool, result: u32) {
        let selected = |index| if (index & 1 != 0) == odd { u64::MAX } else { 0 };
        let mask = self.constant(elements(size, selected));
        self.merge_with(result, mask);
    }

    /// `SQDMULL` with results of `1 << size` bytes.
    fn doubled_product(&mut self, size: u32, first: u32, second: u32) -> u32 {
        let result = self.temporary();
        self.keeping_status(|builder| {
            if size == 1 {
                // Advanced SIMD has no form with bytes.
                builder.three(SMULL, result, first, second);
                builder.three(SQADD | 1 << 22, result, result, result);
            } else {
                builder.three(SQDMULL | (size - 1) << 22, result, first, second);
            }
        });
        result
    }

    /// `PMULLB` and `PMULLT`.
    fn polynomial_product(&mut self, size: u32, odd: bool) -> Option<()> {
        const PMULL_DOUBLEWORDS: u32 = PMULL | 3 << 22;
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        match size {
            0 => {
                let upper = if odd { UPPER } else { 0 };
                self.three(PMULL_DOUBLEWORDS | upper, zd, zn, zm);
            }
            1 => {
                let (first, second) = self.halves(0, [odd, odd]);
                self.three(PMULL, zd, first, second);
            }
            // The products of words fit into doublewords.
            3 => {
                let [first, second] = [zn, zm].map(|register| self.wide_words(odd, register));
                let low = self.binary(PMULL_DOUBLEWORDS, first, second);
                let high = self.binary(PMULL_DOUBLEWORDS | UPPER, first, second);
                self.three(ZIP1 | 3 << 22, zd, low, high);
            }
            _ => return None,
        }
        Some(())
    }

    /// The even or odd words, extended with zeros to doublewords.
    fn wide_words(&mut self, odd: bool, rn: u32) -> u32 {
        if odd {
            let result = self.temporary();
            self.shift_right(USHR, 3, result, rn, 32);
            result
        } else {
            let low = self.constant(splat(3, 0xffff_ffff));
            self.three(AND, low, low, rn);
            low
        }
    }

    /// The size of the narrow elements in bits [22] and [20:19], and these bits
    /// with the shift amount after them, which is the encoding of Advanced SIMD.
    fn narrow_size(&self) -> Option<(u32, u32)> {
        let immediate = self.field(22, 1) << 5 | self.field(16, 5);
        let size = immediate.checked_ilog2()?.checked_sub(3)?;
        (self.field(23, 1) == 0).then_some((size, immediate))
    }

    /// `SSHLLB` to `USHLLT`.
    fn shift_left_long(&mut self, odd: bool, u: u32) -> Option<()> {
        let (size, immediate) = self.narrow_size()?;
        let source = self.half(size, odd, self.zn());
        self.two(SSHLL | u | immediate << 16, self.zd(), source);
        Some(())
    }

    /// `ADCLB`, `ADCLT`, `SBCLB` and `SBCLT`: the even elements of Zda, the even
    /// or odd ones of Zn and the lowest bits of the odd ones of Zm. The results
    /// are a sum and its carry.
    fn add_with_carry(&mut self, form: u32, odd: bool) {
        let doublewords = form & 1 != 0;
        let subtracts = form & 2 != 0;
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        const WIDE: u32 = 3 << 22;
        if !doublewords {
            let low = self.constant(splat(3, 0xffff_ffff));
            let addend = self.wide_words(odd, zn);
            if subtracts {
                self.three(EOR, addend, addend, low);
            }
            let sum = self.binary(AND, zd, low);
            let carry = self.temporary();
            self.shift_left(SHL, 3, carry, zm, 31);
            self.shift_right(USHR, 3, carry, carry, 63);
            self.three(ADD | WIDE, sum, sum, addend);
            self.three(ADD | WIDE, zd, sum, carry);
            return;
        }
        // Only the lowest doublewords matter here.
        let mut addend = zn;
        if odd {
            addend = self.duplicate(3, zn, 1);
        }
        if subtracts {
            addend = self.unary(NOT, addend);
        }
        let carry = self.duplicate(3, zm, 1);
        self.shift_left(SHL, 3, carry, carry, 63);
        self.shift_right(USHR, 3, carry, carry, 63);
        let sum = self.binary(ADD | WIDE, zd, addend);
        // A sum that is lower than an operand has a carry.
        let first = self.binary(CMHI | WIDE, addend, sum);
        let total = self.binary(ADD | WIDE, sum, carry);
        let second = self.binary(CMHI | WIDE, sum, total);
        self.three(ORR, first, first, second);
        self.two(NEG | WIDE, first, first);
        self.three(ZIP1 | WIDE, zd, total, first);
    }

    /// `CADD` and `SQCADD`, which rotate the pairs of Zm by 90 or 270 degrees.
    fn complex_add(&mut self, size: u32, by_270: bool) -> Option<()> {
        let sized = size << 22;
        let (zd, zm) = (self.zd(), self.zn());
        let saturates = match self.zm() {
            0 => false,
            1 => true,
            _ => return None,
        };
        let sum = self.swap_pairs(size, zm);
        let difference = self.temporary();
        if saturates {
            self.keeping_status(|builder| {
                builder.three(SQSUB | sized, difference, zd, sum);
                builder.three(SQADD | sized, sum, zd, sum);
            });
        } else {
            self.three(SUB | sized, difference, zd, sum);
            self.three(ADD | sized, sum, zd, sum);
        }
        // Real parts are differences after a rotation by 90 degrees.
        self.insert_alternate(size, by_270, difference);
        self.insert_alternate(size, !by_270, sum);
        Some(())
    }

    /// The instructions of major opcode 0x45 with narrow results: bit 21 is set.
    fn narrowing(&mut self) -> Option<()> {
        const ADDHN: u32 = 0x0e20_4000;
        const SUBHN: u32 = 0x0e20_6000;
        const SQXTN: u32 = 0x0e21_4800;
        const SQXTUN: u32 = 0x2e21_2800;
        const SQSHRUN: u32 = 0x2f00_8400;
        const SHRN: u32 = 0x0f00_8400;
        const SQSHRN: u32 = 0x0f00_9400;
        const ROUNDS: u32 = 1 << 11;
        const ROUNDS_HIGH: u32 = UNSIGNED;
        let (zn, zm) = (self.zn(), self.zm());
        let operation = self.field(10, 6);
        let odd = operation & 1 != 0;
        let result = self.temporary();
        if operation >> 3 == 0b011 {
            let size = self.size().checked_sub(1)?;
            let opcode = if operation & 4 == 0 { ADDHN } else { SUBHN };
            let rounds = if operation & 2 != 0 { ROUNDS_HIGH } else { 0 };
            self.three(opcode | rounds | size << 22, result, zn, zm);
            self.place(size, odd, result);
            return Some(());
        }
        let (size, immediate) = self.narrow_size()?;
        if operation >> 4 == 0b00 {
            let opcode = match operation >> 2 {
                0b00 => SQSHRUN,
                0b01 => SHRN,
                0b10 => SQSHRN,
                _ => SQSHRN | UNSIGNED,
            };
            let rounds = if operation & 2 != 0 { ROUNDS } else { 0 };
            let word = opcode | rounds | immediate << 16;
            if opcode == SHRN {
                self.two(word, result, zn);
            } else {
                self.keeping_status(|builder| builder.two(word, result, zn));
            }
        } else {
            // One bit of the immediate gives the size.
            if immediate & 0b111 != 0 || !immediate.is_power_of_two() {
                return None;
            }
            let opcode = match operation >> 1 {
                0b01000 => SQXTN,
                0b01001 => SQXTN | UNSIGNED,
                0b01010 => SQXTUN,
                _ => return None,
            };
            self.keeping_status(|builder| builder.two(opcode | size << 22, result, zn));
        }
        self.place(size, odd, result);
        Some(())
    }

    /// Write the elements in the lower half of `result` to the even elements of
    /// Zd and clear the others, or to the odd elements only.
    fn place(&mut self, size: u32, odd: bool, result: u32) {
        const SHLL: u32 = 0x2e21_3800;
        if odd {
            self.two(SHLL | size << 22, result, result);
            self.insert_alternate(size, true, result);
        } else {
            self.shift_left(SSHLL | UNSIGNED, size, self.zd(), result, 0);
        }
    }

    /// The instructions of major opcode 0x44 without a governing predicate.
    pub(super) fn multiplication(&mut self) -> Option<()> {
        if self.field(21, 1) != 0 {
            return self.product_with_element();
        }
        let size = self.size();
        let (zd, zn, zm) = (self.zd(), self.zn(), self.zm());
        let operation = self.field(10, 6);
        let odd = operation & 1 != 0;
        match operation {
            0b000000 | 0b000001 if size == 3 => {
                let sum = self.sum_of_products(size, odd, zn, zm);
                self.three(ADD | size << 22, zd, zd, sum);
            }
            // SQDMLALBT and SQDMLSLBT.
            0b000010 | 0b000011 => {
                let (first, second) = self.halves(size.checked_sub(1)?, [false, true]);
                self.accumulate_doubled(size, odd, first, second);
            }
            0b000100..=0b000111 if size >= 2 => self.complex_dot_product(size, zm),
            0b001000..=0b001011 => self.complex_multiply_accumulate(size, zm),
            0b001100..=0b001111 => self.complex_rounding_accumulate(size, zm),
            0b010000..=0b010111 => {
                let narrow = size.checked_sub(1)?;
                let (first, second) = self.halves(narrow, [odd, odd]);
                let opcode = if operation & 4 == 0 { SMLAL } else { SMLSL };
                let u = unsigned_if(operation & 2 != 0);
                self.accumulate(opcode | u | narrow << 22, zd, first, second);
            }
            0b011000..=0b011011 => {
                let (first, second) = self.halves(size.checked_sub(1)?, [odd, odd]);
                self.accumulate_doubled(size, operation & 2 != 0, first, second);
            }
            0b011100 | 0b011101 => self.rounding_accumulate(size, odd, zm),
            // SCLAMP and UCLAMP.
            0b110000 | 0b110001 => {
                let result = self.extremum(size, odd, true, zn, zd);
                let result = self.extremum(size, odd, false, result, zm);
                self.copy(zd, result);
            }
            _ => return None,
        }
        Some(())
    }

    /// `SQDMLAL` and `SQDMLSL` with results of `1 << size` bytes in Zda.
    fn accumulate_doubled(&mut self, size: u32, subtracts: bool, first: u32, second: u32) {
        let zd = self.zd();
        if size == 1 {
            let product = self.doubled_product(size, first, second);
            let opcode = if subtracts { SQSUB } else { SQADD };
            self.keeping_status(|builder| builder.three(opcode | 1 << 22, zd, zd, product));
        } else {
            let opcode = if subtracts { SQDMLSL } else { SQDMLAL };
            let opcode = opcode | (size - 1) << 22;
            self.keeping_status(|builder| builder.accumulate(opcode, zd, first, second));
        }
    }

    /// The sums of four products of elements with a quarter of the size of the
    /// results, which are words or doublewords.
    fn sum_of_products(&mut self, size: u32, unsigned: bool, rn: u32, rm: u32) -> u32 {
        const SDOT: u32 = 0x4e80_9400;
        let u = unsigned_if(unsigned);
        if size == 2 {
            let sum = self.constant(0);
            self.accumulate(SDOT | u, sum, rn, rm);
            return sum;
        }
        let halfwords = SMULL | u | 1 << 22;
        let low = self.binary(halfwords, rn, rm);
        let high = self.binary(halfwords | UPPER, rn, rm);
        self.two(SADDLP | u | 2 << 22, low, low);
        self.two(SADDLP | u | 2 << 22, high, high);
        self.three(ADDP | 3 << 22, low, low, high);
        low
    }

    /// `CDOT`: `rm` has the pairs that the rotation is for.
    fn complex_dot_product(&mut self, size: u32, rm: u32) {
        let rotation = self.field(10, 2);
        let (zd, zn) = (self.zd(), self.zn());
        let narrow = size - 2;
        // The real parts of Zn are multiplied by the imaginary parts of `rm` for
        // rotations by 90 and 270 degrees.
        let factors = if rotation & 1 != 0 {
            self.swap_pairs(narrow, rm)
        } else {
            rm
        };
        let subtracts = rotation & 1 == rotation >> 1;
        if !subtracts {
            let sum = self.sum_of_products(size, false, zn, factors);
            self.three(ADD | size << 22, zd, zd, sum);
            return;
        }
        let real = elements(narrow, |index| if index & 1 == 0 { u64::MAX } else { 0 });
        let real = self.constant(real);
        let imaginary = self.binary(BIC, zn, real);
        self.three(AND, real, zn, real);
        let added = self.sum_of_products(size, false, real, factors);
        let subtracted = self.sum_of_products(size, false, imaginary, factors);
        self.three(SUB | size << 22, added, added, subtracted);
        self.three(ADD | size << 22, zd, zd, added);
    }

    /// The factors of a complex product for the rotation in bits [11:10], and
    /// whether the products for real and imaginary results are subtracted.
    fn complex_factors(&mut self, size: u32, rm: u32) -> (u32, u32, [bool; 2]) {
        let rotation = self.field(10, 2);
        let zn = self.zn();
        let (select, second) = if rotation & 1 != 0 {
            (TRN2, self.swap_pairs(size, rm))
        } else {
            (TRN1, rm)
        };
        let first = self.binary(select | size << 22, zn, zn);
        let subtracts = [matches!(rotation, 1 | 2), rotation >= 2];
        (first, second, subtracts)
    }

    /// `CMLA`.
    fn complex_multiply_accumulate(&mut self, size: u32, rm: u32) {
        let sized = size << 22;
        let zd = self.zd();
        let (first, second, subtracts) = self.complex_factors(size, rm);
        let product = self.multiply(size, first, second);
        if subtracts[0] == subtracts[1] {
            let opcode = if subtracts[0] { SUB } else { ADD };
            self.three(opcode | sized, zd, zd, product);
            return;
        }
        // Negate the products that are subtracted.
        let negative = elements(size, |index| {
            if subtracts[index as usize & 1] {
                u64::MAX
            } else {
                0
            }
        });
        let negative = self.constant(negative);
        self.three(EOR, product, product, negative);
        self.three(SUB | sized, product, product, negative);
        self.three(ADD | sized, zd, zd, product);
    }

    /// `SQRDCMLAH`.
    fn complex_rounding_accumulate(&mut self, size: u32, rm: u32) {
        let zd = self.zd();
        let (first, second, subtracts) = self.complex_factors(size, rm);
        if subtracts[0] == subtracts[1] {
            let [result] = self.rounded_sums(size, [subtracts[0]], first, second);
            self.copy(zd, result);
            return;
        }
        let [sum, difference] = self.rounded_sums(size, [false, true], first, second);
        self.insert_alternate(size, subtracts[1], difference);
        self.insert_alternate(size, !subtracts[1], sum);
    }

    /// `SQRDMLAH` and `SQRDMLSH`.
    fn rounding_accumulate(&mut self, size: u32, subtracts: bool, rm: u32) {
        let [result] = self.rounded_sums(size, [subtracts], self.zn(), rm);
        self.copy(self.zd(), result);
    }

    /// The high halves of Zda and twice the products, rounded and saturated: one
    /// result with the products added or subtracted for each of `subtracts`.
    ///
    /// All instructions that can saturate come before FPSR gets its old value.
    /// An x86-64 host may leave them to the CPU, which it can only do as long as
    /// nothing has changed.
    fn rounded_sums<const RESULTS: usize>(
        &mut self,
        size: u32,
        subtracts: [bool; RESULTS],
        rn: u32,
        rm: u32,
    ) -> [u32; RESULTS] {
        const SQRSHRN: u32 = 0x0f00_9c00;
        let zd = self.zd();
        match size {
            // Halfwords hold half of the sums.
            0 => {
                let halves = subtracts.map(|subtracts| {
                    let opcode = if subtracts { SMLSL } else { SMLAL };
                    [0, UPPER].map(|part| {
                        let sum = self.temporary();
                        self.shift_left(SSHLL | part, 0, sum, zd, 7);
                        self.accumulate(opcode | part, sum, rn, rm);
                        sum
                    })
                });
                self.keeping_status(|builder| {
                    for [low, high] in halves {
                        builder.shift_right(SQRSHRN, 0, low, low, 7);
                        builder.shift_right(SQRSHRN | UPPER, 0, low, high, 7);
                    }
                });
                halves.map(|[low, _]| low)
            }
            1 | 2 => {
                let results = subtracts.map(|_| self.copied(zd));
                self.keeping_status(|builder| {
                    for (result, subtracts) in results.into_iter().zip(subtracts) {
                        let opcode = if subtracts { SQRDMLSH } else { SQRDMLAH };
                        builder.accumulate(opcode | size << 22, result, rn, rm);
                    }
                });
                results
            }
            _ => {
                let products = subtracts.map(|subtracts| {
                    // The difference is rounded, not the product.
                    let rounding = if subtracts {
                        Rounding::Down
                    } else {
                        Rounding::Up
                    };
                    self.high_doublewords(rounding, rn, rm)
                });
                let sized = size << 22;
                self.keeping_status(|builder| {
                    for ((product, overflows), subtracts) in products.into_iter().zip(subtracts) {
                        let (opcode, opposite) = if subtracts {
                            (SQSUB, SQADD)
                        } else {
                            (SQADD, SQSUB)
                        };
                        // A product of 2^63 takes two steps, the largest number
                        // and one more. A sum that the first one saturates stays
                        // so.
                        builder.three(ADD | sized, product, product, overflows);
                        builder.three(opcode | sized, product, zd, product);
                        builder.three(opposite | sized, product, product, overflows);
                    }
                });
                products.map(|(product, _)| product)
            }
        }
    }

    /// The instructions of major opcode 0x44 with one element of Zm: bit 21 is
    /// set.
    fn product_with_element(&mut self) -> Option<()> {
        let form = self.size();
        let (zd, zn) = (self.zd(), self.zn());
        let operation = self.field(10, 6);
        let odd = operation & 1 != 0;
        match operation {
            // SDOT and UDOT with four halfwords.
            0b000000 | 0b000001 if form == 3 => {
                let group = self.duplicate(3, self.field(16, 4), self.field(20, 1));
                let sum = self.sum_of_products(3, odd, zn, group);
                self.three(ADD | 3 << 22, zd, zd, sum);
            }
            0b000010 | 0b000011 => {
                let (size, element) = self.element();
                if size == 3 {
                    let product = self.multiply(size, zn, element);
                    let opcode = if odd { SUB } else { ADD };
                    self.three(opcode | size << 22, zd, zd, product);
                } else {
                    let opcode = MLA | unsigned_if(odd) | size << 22;
                    self.accumulate(opcode, zd, zn, element);
                }
            }
            0b000100 | 0b000101 => {
                let (size, element) = self.element();
                self.rounding_accumulate(size, odd, element);
            }
            0b111100 | 0b111101 => {
                let (size, element) = self.element();
                let result = self.doubling_multiply_high(size, odd, zn, element);
                self.copy(zd, result);
            }
            0b111110 => {
                let (size, element) = self.element();
                let result = self.multiply(size, zn, element);
                self.copy(zd, result);
            }
            // The element is a pair or two pairs of numbers.
            0b010000..=0b010011 | 0b011000..=0b011111 if form >= 2 => {
                let group = if form == 2 {
                    self.duplicate(2, self.field(16, 3), self.field(19, 2))
                } else {
                    self.duplicate(3, self.field(16, 4), self.field(20, 1))
                };
                match operation >> 2 {
                    0b0100 => self.complex_dot_product(form, group),
                    0b0110 => self.complex_multiply_accumulate(form - 1, group),
                    _ => self.complex_rounding_accumulate(form - 1, group),
                }
            }
            _ if form >= 2 => return self.long_product_with_element(form, operation),
            _ => return None,
        }
        Some(())
    }

    /// The size of the elements, and a register with copies of the one of Zm,
    /// for results with the same size.
    fn element(&mut self) -> (u32, u32) {
        let (size, number, index) = match self.size() {
            0b10 => (2, self.field(16, 3), self.field(19, 2)),
            0b11 => (3, self.field(16, 4), self.field(20, 1)),
            form => (1, self.field(16, 3), form << 2 | self.field(19, 2)),
        };
        (size, self.duplicate(size, number, index))
    }

    /// Products of the even or odd elements and one element of Zm. The results
    /// have `1 << size` bytes.
    fn long_product_with_element(&mut self, size: u32, operation: u32) -> Option<()> {
        // Bit 11 is the lowest bit of the index.
        let low = operation >> 1 & 1;
        let odd = operation & 1 != 0;
        let narrow = size - 1;
        let (number, index) = if narrow == 1 {
            (self.field(16, 3), self.field(19, 2) << 1 | low)
        } else {
            (self.field(16, 4), self.field(20, 1) << 1 | low)
        };
        let zd = self.zd();
        let kind = operation >> 2;
        if !matches!(kind, 0b0010 | 0b0011 | 0b1000..=0b1110) {
            return None;
        }
        let element = self.duplicate(narrow, number, index);
        let source = self.half(narrow, odd, self.zn());
        let u = unsigned_if(kind & 1 != 0) | narrow << 22;
        match kind {
            0b0010 | 0b0011 => self.accumulate_doubled(size, kind & 1 != 0, source, element),
            0b1000 | 0b1001 => self.accumulate(SMLAL | u, zd, source, element),
            0b1010 | 0b1011 => self.accumulate(SMLSL | u, zd, source, element),
            0b1100 | 0b1101 => self.three(SMULL | u, zd, source, element),
            _ => {
                let product = self.doubled_product(size, source, element);
                self.copy(zd, product);
            }
        }
        Some(())
    }
}
