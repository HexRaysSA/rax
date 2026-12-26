//! Integer vector arithmetic that keeps its A64 encoding: `SQRDMLAH` and
//! `SQRDMLSH`, and products of matrices and of polynomials over bytes.
//!
//! The CPU behind the guest state computes results that saturate.

use crate::ir::types::VecElementType;
use crate::lower::LowerError;

use super::asm::*;
use super::encoded_instruction::Word;
use super::encoded_vector::element;
use super::vector::splat;
use super::vector_integer::{add, sign_bits, subtract};
use super::{Aarch64X86_64Lowerer, HostFeatures};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    /// `SQRDMLAH` and `SQRDMLSH`.
    DoublingHigh {
        elem: VecElementType,
        subtract: bool,
        by_element: bool,
    },
    /// `PMUL` of bytes, and `PMULL` if `long`.
    Polynomial { long: bool },
    /// `SMMLA`, `UMMLA` and `USMMLA`: add the product of matrices of bytes, which
    /// are signed or not for each source.
    MatrixMultiply { signed: [bool; 2] },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ArithmeticInstruction {
    operation: Operation,
    /// Bytes of the result.
    bytes: usize,
}

impl ArithmeticInstruction {
    pub(super) fn decode(word: Word) -> Option<Self> {
        let polynomial = match word.0 & 0xbfe0_fc00 {
            0x2e20_9c00 => Some(false),
            0x0e20_e000 => Some(true),
            _ => None,
        };
        if let Some(long) = polynomial {
            return Some(Self {
                operation: Operation::Polynomial { long },
                bytes: if long { 16 } else { word.vector_bytes() },
            });
        }
        let signed = match word.0 & 0xffe0_fc00 {
            0x4e80_a400 => Some([true; 2]),
            0x6e80_a400 => Some([false; 2]),
            0x4e80_ac00 => Some([false, true]),
            _ => None,
        };
        if let Some(signed) = signed {
            return Some(Self {
                operation: Operation::MatrixMultiply { signed },
                bytes: 16,
            });
        }
        // By vector and by element.
        let [vectors, elements] = [(0x2f20_f400, 0x2e00_8400), (0x2f00_d400, 0x2f00_d000)]
            .map(|(mask, value)| word.class(mask, value));
        let scalar = vectors.or(elements)?;
        let size = word.field(22, 2);
        let elem = element(size);
        matches!(size, 1 | 2).then(|| Self {
            operation: Operation::DoublingHigh {
                elem,
                subtract: word.bit(if vectors.is_some() { 11 } else { 13 }),
                by_element: vectors.is_none(),
            },
            bytes: if scalar {
                elem.bytes() as usize
            } else {
                word.vector_bytes()
            },
        })
    }

    pub(super) fn is_inline(&self, host: &HostFeatures) -> bool {
        match self.operation {
            Operation::DoublingHigh { elem, .. } => host.sse42 || elem.bytes() == 2,
            Operation::Polynomial { .. } | Operation::MatrixMultiply { .. } => true,
        }
    }
}

impl Aarch64X86_64Lowerer {
    /// Returns the jumps for results that need the CPU.
    pub(super) fn lower_encoded_arithmetic(
        &mut self,
        word: Word,
        instruction: ArithmeticInstruction,
    ) -> Result<Vec<usize>, LowerError> {
        let ArithmeticInstruction { operation, bytes } = instruction;
        let slow = match operation {
            Operation::DoublingHigh {
                elem,
                subtract,
                by_element,
            } => {
                if by_element {
                    self.load_indexed_element(word, elem)?;
                } else {
                    self.load_vector(word.vm(), X1)?;
                }
                if elem.bytes() == 2 {
                    vec![self.emit_doubling_halfwords(word, subtract, bytes)?]
                } else {
                    self.emit_doubling_words(word, subtract, bytes)?
                }
            }
            Operation::Polynomial { long } => {
                self.emit_polynomial_product(word, long)?;
                Vec::new()
            }
            Operation::MatrixMultiply { signed } => {
                self.emit_matrix_product(word, signed)?;
                Vec::new()
            }
        };
        self.write_extent(word.vd(), X2, bytes)?;
        Ok(slow)
    }

    /// `SQRDMLAH` or `SQRDMLSH` of the source and the halfwords of `X1`. The
    /// result is in `X2`. Returns the jump for results that saturate.
    ///
    /// Without the doubling, the sum of `d << 15`, the product and `1 << 14` fits
    /// in a word, and its upper bits are the result.
    fn emit_doubling_halfwords(
        &mut self,
        word: Word,
        subtracts: bool,
        bytes: usize,
    ) -> Result<usize, LowerError> {
        let first = self.read_vector(word.vn(), X0)?;
        self.vector_op(PMULLW, X2, first, X1);
        self.vector_op(PMULHW, X3, first, X1);
        self.vector_op(PUNPCKLWD, X4, X2, X3);
        self.sse(PUNPCKHWD, X2, X3);
        // The products are in X4 and X2.
        let old = self.read_vector(word.vd(), X0)?;
        let elem = VecElementType::I32;
        let combine = if subtracts { subtract(elem) } else { add(elem) };
        for (sum, unpack, product) in [(X1, PUNPCKLWD, X4), (X3, PUNPCKHWD, X2)] {
            self.zero_vector(sum);
            self.sse(unpack, sum, old);
            self.vector_shift_imm(PSRAD_IMM, sum, 1);
            self.sse(combine, sum, product);
        }
        self.load_constant(X0, splat(1 << 14, 4));
        self.sse(PADDD, X1, X0);
        self.sse(PADDD, X3, X0);
        // The result has 16 bits if the upper two bits of the sum are equal.
        for (difference, sum) in [(X0, X1), (X4, X3)] {
            self.copy_vector(difference, sum);
            self.sse(PADDD, difference, sum);
            self.sse(PXOR, difference, sum);
        }
        self.sse(PACKSSDW, X0, X4);
        let saturates = self.emit_jump_if_sign(X0, VecElementType::I16, bytes);
        self.vector_shift_imm(PSRAD_IMM, X1, 15);
        self.vector_shift_imm(PSRAD_IMM, X3, 15);
        self.vector_op(PACKSSDW, X2, X1, X3);
        Ok(saturates)
    }

    /// [`Self::emit_doubling_halfwords`] for the words of `X1`.
    fn emit_doubling_words(
        &mut self,
        word: Word,
        subtracts: bool,
        bytes: usize,
    ) -> Result<Vec<usize>, LowerError> {
        // Products of the even words in X2 and of the odd words in X3.
        let first = self.read_vector(word.vn(), X0)?;
        self.vector_op(PMULDQ, X2, first, X1);
        self.copy_vector(X3, first);
        self.vector_shift_imm(PSRLQ_IMM, X3, 32);
        self.vector_shift_imm(PSRLQ_IMM, X1, 32);
        self.sse(PMULDQ, X3, X1);
        // The old elements times -2^31 in X1 and X0.
        self.load_vector(word.vd(), X0)?;
        self.load_constant(X4, sign_bits(VecElementType::I32));
        self.vector_op(PMULDQ, X1, X0, X4);
        self.vector_shift_imm(PSRLQ_IMM, X0, 32);
        self.sse(PMULDQ, X0, X4);
        self.load_constant(X4, splat(1 << 30, 8));
        for (product, old) in [(X2, X1), (X3, X0)] {
            if subtracts {
                self.sse(PADDQ, old, product);
                self.vector_op(PSUBQ, product, X4, old);
            } else {
                self.sse(PSUBQ, product, old);
                self.sse(PADDQ, product, X4);
            }
        }
        // Bits 31 to 62 are the result, if bit 63 equals bit 62.
        for (difference, sum) in [(X1, X2), (X0, X3)] {
            self.copy_vector(difference, sum);
            self.sse(PADDQ, difference, sum);
            self.sse(PXOR, difference, sum);
        }
        let mut saturates = vec![self.emit_jump_if_sign(X1, VecElementType::I64, bytes.max(8))];
        if bytes > 4 {
            saturates.push(self.emit_jump_if_sign(X0, VecElementType::I64, bytes));
        }
        self.vector_shift_imm(PSRLQ_IMM, X2, 31);
        self.vector_shift_imm(PSLLQ_IMM, X3, 1);
        self.load_constant(X4, splat(0xFFFF_FFFF, 8));
        self.sse(PAND, X2, X4);
        self.sse(PANDN, X4, X3);
        self.sse(POR, X2, X4);
        Ok(saturates)
    }

    /// Set `X2` to the products of polynomials with one coefficient in each bit
    /// of a byte. `PMUL` keeps the low bytes of the products. `PMULL` multiplies
    /// the lower or the upper halves of the sources.
    fn emit_polynomial_product(&mut self, word: Word, long: bool) -> Result<(), LowerError> {
        self.load_vector(word.vm(), X1)?;
        let mut first = self.read_vector(word.vn(), X0)?;
        let (double, greater) = if long {
            let unpack = if word.bit(30) { PUNPCKHBW } else { PUNPCKLBW };
            self.zero_vector(X3);
            self.vector_op(unpack, X0, first, X3);
            // The bits of the second factor go to the upper byte.
            self.sse(unpack, X3, X1);
            self.copy_vector(X1, X3);
            first = X0;
            (PADDW, PCMPGTW)
        } else {
            (PADDB, PCMPGTB)
        };
        self.zero_vector(X2);
        for bit in 0..8 {
            if bit != 0 {
                self.sse(double, X2, X2);
                self.sse(double, X1, X1);
            }
            // Add the first factor where the highest bit of the second is set.
            self.zero_vector(X3);
            self.sse(greater, X3, X1);
            self.sse(PAND, X3, first);
            self.sse(PXOR, X2, X3);
        }
        Ok(())
    }

    /// Set `X2` to the sum of the destination and the matrix product. Each source
    /// has two rows of eight bytes, and a word of the product is the dot product
    /// of a row of the first source and a row of the second one.
    fn emit_matrix_product(&mut self, word: Word, signed: [bool; 2]) -> Result<(), LowerError> {
        self.load_vector(word.vm(), X1)?;
        let source = self.read_vector(word.vn(), X0)?;
        self.vector_op(PUNPCKLQDQ, X5, source, source);
        self.sse_imm(PSHUFD, X0, source, 0b1110_1110);
        // Each dot product is the sum of two adjacent words. X5 has those of the
        // lower row and X2 has those of the upper row.
        self.emit_dot_product(X5, X1, signed);
        self.copy_vector(X5, X2);
        self.emit_dot_product(X0, X1, signed);
        self.vector_op_imm(SHUFPS, X3, X5, X2, 0b1000_1000);
        self.vector_op_imm(SHUFPS, X5, X5, X2, 0b1101_1101);
        self.sse(PADDD, X3, X5);
        let old = self.read_vector(word.vd(), X0)?;
        self.vector_op(PADDD, X2, X3, old);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instructions_follow_the_encoding() {
        use VecElementType::{I16, I32};
        let doubling = |elem, subtract, by_element| Operation::DoublingHigh {
            elem,
            subtract,
            by_element,
        };
        let matrix = |signed| Operation::MatrixMultiply { signed };
        for (word, expected) in [
            // sqrdmlah v13.2s, v20.2s, v31.2s and sqrdmlsh h25, h31, h31
            (0x2e9f_868d, Some((doubling(I32, false, false), 8))),
            (0x7e5f_8ff9, Some((doubling(I16, true, false), 2))),
            // sqrdmlsh v9.2s, v13.2s, v8.s[3] and with reserved bytes
            (0x2fa8_f9a9, Some((doubling(I32, true, true), 8))),
            (0x2f28_f9a9, None),
            // pmul v1.8b, v1.8b, v19.8b and pmull2 v3.8h, v27.16b, v27.16b
            (
                0x2e33_9c21,
                Some((Operation::Polynomial { long: false }, 8)),
            ),
            (
                0x4e3b_e363,
                Some((Operation::Polynomial { long: true }, 16)),
            ),
            // pmull v0.1q, v1.1d, v2.1d
            (0x0ee2_e020, None),
            // smmla v31.4s, v5.16b, v14.16b, ummla v0.4s, v1.16b, v2.16b and
            // usmmla v22.4s, v27.16b, v22.16b
            (0x4e8e_a4bf, Some((matrix([true, true]), 16))),
            (0x6e82_a420, Some((matrix([false, false]), 16))),
            (0x4e96_af76, Some((matrix([false, true]), 16))),
        ] {
            let decoded = ArithmeticInstruction::decode(Word(word));
            let decoded = decoded.map(|found| (found.operation, found.bytes));
            assert_eq!(decoded, expected, "{word:#010x}");
        }
    }
}
