//! `BFDOT` and `BFMMLA`.
//!
//! Both add products of BFloat16 numbers to singles in a fixed order, whatever
//! FPCR says: each sum is rounded to odd, subnormal numbers count as zeros, and
//! there are no exceptions (Arm DDI 0487, `BFDotAdd` without FPCR.EBF). The host
//! rounds each sum to nearest and computes the error of that exactly, whose sign
//! tells on which side the odd neighbor lies.
//!
//! This needs errors that are normal numbers or zero. The CPU behind the guest
//! state computes with smaller terms, and the results that are infinite or NaNs.

use crate::ir::types::OpWidth;
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::*;
use super::encoded_instruction::Word;
use super::vector::splat;
use super::{ACC, Aarch64X86_64Lowerer};

/// Round to nearest, take subnormal operands and results as zeros, and mask every
/// exception.
const MXCSR: u32 = 0x9FC0;
/// 2^-102. All bits of a larger single stand for 2^-125 or more, so the same holds
/// for sums and errors of such numbers.
const LEAST_TERM: u64 = 25 << 23;
const INFINITY: u64 = 0x7F80_0000;

/// Offsets in the frame block.
const SUM: i32 = 0;
const SMALLEST: i32 = 16;
const OLD_MXCSR: i32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Product {
    /// `BFDOT`: a pair of numbers of both sources for each word.
    Pairs,
    /// `BFDOT` by element, with the same pair of the second source.
    Element,
    /// `BFMMLA`: the rows of the first source times those of the second one.
    Matrix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ProductInstruction {
    product: Product,
    /// Whether the result has four words, or two.
    full: bool,
}

impl ProductInstruction {
    pub(super) fn decode(word: Word) -> Option<Self> {
        let product = if word.matches(0xbfe0_fc00, 0x2e40_fc00) {
            Product::Pairs
        } else if word.matches(0xbfc0_f400, 0x0f40_f000) {
            Product::Element
        } else if word.matches(0xffe0_fc00, 0x6e40_ec00) {
            Product::Matrix
        } else {
            return None;
        };
        Some(Self {
            product,
            full: word.bit(30),
        })
    }
}

impl Aarch64X86_64Lowerer {
    /// Returns the jump for terms and results that need the CPU.
    pub(super) fn lower_encoded_product(
        &mut self,
        word: Word,
        instruction: ProductInstruction,
    ) -> Result<Vec<usize>, LowerError> {
        let block = self.call_block();
        self.emit_store_mxcsr(block + OLD_MXCSR);
        self.load_mxcsr_constant(MXCSR);

        let is_matrix = instruction.product == Product::Matrix;
        let steps = if is_matrix { 2 } else { 1 };
        for step in 0..steps {
            self.read_factors(word, instruction, step)?;
            self.emit_term_pair();
            if step == 0 {
                self.ones_vector(X1);
            } else {
                self.load_vector128(X1, Self::frame_mem(block + SMALLEST));
            }
            self.emit_note_smaller(X2);
            self.emit_note_smaller(X0);
            self.emit_sum_to_odd(X3, X2, X0);
            if step == 0 {
                let old = self.read_vector(word.vd(), X2)?;
                self.emit_low_or_full(X2, old, instruction.full);
                self.emit_note_smaller(X2);
            } else {
                self.load_vector128(X2, Self::frame_mem(block + SUM));
            }
            self.emit_sum_to_odd(X0, X2, X3);
            if step + 1 < steps {
                self.store_vector128(Self::frame_mem(block + SUM), X0);
                self.store_vector128(Self::frame_mem(block + SMALLEST), X1);
            }
        }

        self.emit_load_mxcsr(block + OLD_MXCSR);
        let slow = self.emit_product_checks();
        self.copy_vector(X2, X0);
        self.write_extent(word.vd(), X2, word.vector_bytes())?;
        Ok(vec![slow])
    }

    /// Copy the low half of `source` with zeros above it, or all of it.
    fn emit_low_or_full(&mut self, dst: PhysReg, source: PhysReg, full: bool) {
        if full {
            self.copy_vector(dst, source);
        } else {
            self.sse(MOVQ, dst, source);
        }
    }

    /// Set each word of `X0` and `X1` to the pairs of numbers whose products a step
    /// adds to the word of the result.
    fn read_factors(
        &mut self,
        word: Word,
        instruction: ProductInstruction,
        step: u8,
    ) -> Result<(), LowerError> {
        let ProductInstruction { product, full } = instruction;
        let second = self.read_vector(word.vm(), X1)?;
        match product {
            Product::Pairs => self.emit_low_or_full(X1, second, full),
            Product::Element => {
                let index = (word.field(11, 1) << 1 | word.field(21, 1)) as u8;
                self.sse_imm(PSHUFD, X1, second, index * 0b0101_0101);
            }
            // The first or the second pair of rows 0, 1, 0 and 1.
            Product::Matrix => self.sse_imm(PSHUFD, X1, second, 0b1000_1000 + step * 0b0101_0101),
        }
        let first = self.read_vector(word.vn(), X0)?;
        if product == Product::Matrix {
            // The same of rows 0, 0, 1 and 1.
            self.sse_imm(PSHUFD, X0, first, 0b1010_0000 + step * 0b0101_0101);
        } else {
            self.emit_low_or_full(X0, first, full);
        }
        Ok(())
    }

    /// Set `X2` and `X0` to the products of the lower and of the upper halves of the
    /// words of `X0` and `X1`, which are exact. Uses `X3`.
    fn emit_term_pair(&mut self) {
        // A BFloat16 number is the upper half of a single.
        self.copy_vector(X2, X0);
        self.copy_vector(X3, X1);
        for register in [X2, X3] {
            self.vector_shift_imm(PSLLD_IMM, register, 16);
        }
        self.sse(MUL, X2, X3);
        self.load_constant(X3, splat(0xFFFF_0000, 4));
        self.sse(PAND, X0, X3);
        self.sse(PAND, X1, X3);
        self.sse(MUL, X0, X1);
    }

    /// Lower the words of `X1` to the magnitude of those of `term` minus 1, which is
    /// the largest number for zero. Uses `X4` and `X5`.
    fn emit_note_smaller(&mut self, term: PhysReg) {
        self.load_constant(X4, splat(0x7FFF_FFFF, 4));
        self.sse(PAND, X4, term);
        self.ones_vector(X5);
        self.sse(PADDD, X4, X5);
        self.sse(PMINUD, X1, X4);
    }

    /// Set `sum` to the sum of `first` and `second` rounded to odd. A sum that is
    /// not finite gives a NaN. Changes both operands, `X4` and `X5`.
    fn emit_sum_to_odd(&mut self, sum: PhysReg, first: PhysReg, second: PhysReg) {
        self.vector_op(ADD, sum, first, second);
        // The error of the sum, from the parts of it that each operand gave.
        self.vector_op(SUB, X4, sum, first);
        self.vector_op(SUB, X5, sum, X4);
        self.sse(SUB, first, X5);
        self.sse(SUB, second, X4);
        self.sse(ADD, first, second);
        let error = first;

        self.copy_vector(X4, error);
        self.sse_imm(CMP, X4, error, CMP_UNORDERED);
        self.zero_vector(X5);
        self.sse_imm(CMP, X5, error, CMP_NOT_EQUAL);
        // With an error of the other sign, the number lies below the magnitude of
        // the sum, so the odd one of both neighbors is the sum minus 1 or itself.
        self.sse(PXOR, error, sum);
        self.vector_shift_imm(PSRAD_IMM, error, 31);
        self.sse(PAND, error, X5);
        self.sse(PADDD, sum, error);
        self.vector_shift_imm(PSRLD_IMM, X5, 31);
        self.sse(POR, sum, X5);
        self.sse(POR, sum, X4);
    }

    /// Jump if a term was too small, see `X1`, or if a word of `X0` is not finite.
    /// Uses `X3` to `X5` and `ACC`.
    fn emit_product_checks(&mut self) -> usize {
        self.load_constant(X3, splat(LEAST_TERM - 1, 4));
        self.sse(PMAXUD, X3, X1);
        self.sse(PCMPEQD, X3, X1);
        self.load_constant(X4, splat(INFINITY, 4));
        self.copy_vector(X5, X4);
        self.sse(PAND, X5, X0);
        self.sse(PCMPEQD, X5, X4);
        self.sse(PANDN, X5, X3);
        let mut e = self.asm();
        e.emit_sse_mov_mask_rr(None, 0x50, ACC, X5, false); // MOVMSKPS
        e.emit_cmp_ri(ACC, 0b1111, OpWidth::W32);
        self.emit_jcc_placeholder(X86Cond::Ne)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_select_the_product() {
        for (raw, product, full) in [
            (0x2e43_fc41, Product::Pairs, false), // bfdot v1.2s, v2.4h, v3.4h
            (0x6e43_fc41, Product::Pairs, true),  // bfdot v1.4s, v2.8h, v3.8h
            (0x0f63_f841, Product::Element, false), // bfdot v1.2s, v2.4h, v3.2h[3]
            (0x4f43_f041, Product::Element, true), // bfdot v1.4s, v2.8h, v3.2h[0]
            (0x6e43_ec41, Product::Matrix, true), // bfmmla v1.4s, v2.8h, v3.8h
        ] {
            let instruction = ProductInstruction { product, full };
            assert_eq!(
                ProductInstruction::decode(Word(raw)),
                Some(instruction),
                "{raw:#010x}"
            );
        }
        for raw in [
            0x2ec3_fc41, // bfmlalb v1.4s, v2.8h, v3.8h
            0x2e43_ec41, // unallocated
            0x4e80_a441, // smmla v1.4s, v2.16b, v0.16b
        ] {
            assert_eq!(ProductInstruction::decode(Word(raw)), None, "{raw:#010x}");
        }
    }
}
