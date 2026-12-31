//! `BFCVT`, `BFCVTN` and `FCVTXN`.
//!
//! The host has no conversion to BFloat16 that rounds as FPCR says, and none that
//! rounds to odd. Integer operations round the numbers here, which are zero or
//! normal and have a normal result. The CPU behind the guest state converts all
//! others. An instruction of the host whose result has no use then reports the
//! numbers that were not exact.

use crate::ir::ops::X86SsePrefix;
use crate::ir::types::VecElementType;
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::asm::*;
use super::encoded_float::{FOUR_SINGLES, SCALAR_DOUBLE};
use super::encoded_instruction::Word;
use super::float::{Extent, FloatShape};
use super::float_convert::{DOWN, NEAREST, UP};
use super::vector::splat;
use super::{ACC, Aarch64X86_64Lowerer};

/// The bits of a double that a single does not have.
const DROPPED: u64 = (1 << 29) - 1;
/// Bits of a single below those of a BFloat16 number.
const DROPPED_HALF: u64 = 0xFFFF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Conversion {
    /// From single precision to BFloat16.
    ToBrainFloat,
    /// From double to single precision: to the number itself, or else to the
    /// neighbor with an odd fraction.
    RoundToOdd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NarrowInstruction {
    conversion: Conversion,
    /// Where the destination gets the results.
    part: Extent,
}

impl NarrowInstruction {
    pub(super) fn decode(word: Word) -> Option<Self> {
        use Conversion::{RoundToOdd, ToBrainFloat};
        // The results of the vector forms with bit 30 follow those that the
        // destination has.
        let (conversion, part) = match word.0 & 0xffff_fc00 {
            0x1e63_4000 => (ToBrainFloat, Extent::Scalar), // BFCVT
            0x0ea1_6800 => (ToBrainFloat, Extent::Low),    // BFCVTN
            0x4ea1_6800 => (ToBrainFloat, Extent::Full),   // BFCVTN2
            0x7e61_6800 => (RoundToOdd, Extent::Scalar),   // FCVTXN of a scalar
            0x2e61_6800 => (RoundToOdd, Extent::Low),      // FCVTXN
            0x6e61_6800 => (RoundToOdd, Extent::Full),     // FCVTXN2
            _ => return None,
        };
        Some(Self { conversion, part })
    }

    fn is_scalar(self) -> bool {
        self.part == Extent::Scalar
    }
}

impl Aarch64X86_64Lowerer {
    /// Returns the jumps for numbers that need the CPU.
    pub(super) fn lower_encoded_narrow(
        &mut self,
        word: Word,
        instruction: NarrowInstruction,
    ) -> Result<Vec<usize>, LowerError> {
        let mut slow = self.begin_float();
        let mut source = self.read_vector(word.vn(), X0)?;
        let element_bytes = match instruction.conversion {
            Conversion::ToBrainFloat => {
                if instruction.is_scalar() {
                    self.vector_to_gpr32(ACC, source);
                    self.gpr32_to_vector(X0, ACC);
                    source = X0;
                }
                // The largest number has no neighbor above it.
                slow.push(self.emit_range_check(false, source, [0x0080_0000, 0x7F7F_0000]));
                self.emit_round_to_brain_float(source);
                2
            }
            Conversion::RoundToOdd => {
                if instruction.is_scalar() {
                    self.sse(MOVQ, X0, source);
                    source = X0;
                }
                // The conversion for the exceptions does not round to infinity.
                slow.push(self.emit_range_check(true, source, [0x3810_0000, 0x47EF_FFFE]));
                self.emit_round_double_to_odd(source);
                4
            }
        };
        match instruction.part {
            Extent::Scalar => self.write_encoded_result(word, element_bytes)?,
            Extent::Low => self.write_encoded_result(word, 8)?,
            Extent::Full => {
                let old = self.read_vector(word.vd(), X0)?;
                self.vector_op(PUNPCKLQDQ, X2, old, X2);
                self.write_encoded_result(word, 16)?;
            }
        }
        Ok(slow)
    }

    /// Jump if an element of `source` is not zero and the upper word of its
    /// magnitude is below `least` or above `largest`. Uses `X1` to `X4` and `ACC`.
    fn emit_range_check(
        &mut self,
        double: bool,
        source: PhysReg,
        [least, largest]: [u32; 2],
    ) -> usize {
        let shape = if double {
            FloatShape {
                extent: Extent::Full,
                ..SCALAR_DOUBLE
            }
        } else {
            FOUR_SINGLES
        };
        self.load_constant(X1, !shape.sign_mask());
        self.sse(PAND, X1, source);
        self.zero_vector(X2);
        self.sse(PCMPEQD, X2, X1);
        if double {
            // Both words are zero.
            self.sse_imm(PSHUFD, X3, X2, 0b1011_0001);
            self.sse(PAND, X2, X3);
        }
        self.load_constant(X3, splat(u64::from(least), 4));
        self.sse(PCMPGTD, X3, X1);
        self.sse(PANDN, X2, X3);
        self.load_constant(X4, splat(u64::from(largest), 4));
        self.sse(PCMPGTD, X1, X4);
        self.sse(POR, X1, X2);
        self.emit_jump_if_any(shape, X1)
    }

    /// Set the low four halfwords of `X2` to the BFloat16 numbers for the words of
    /// `source`. Uses `X1`.
    fn emit_round_to_brain_float(&mut self, source: PhysReg) {
        let is_alternate = self.controls.has_alternate_handling();
        // With AH, the conversion rounds to nearest and reports nothing.
        let mode = if is_alternate {
            NEAREST
        } else {
            self.controls.rounding()
        };
        // The sum with what the lower half needs to carry into the upper one.
        self.copy_vector(X2, source);
        match mode {
            NEAREST => {
                // More than a half, or a half above an odd number.
                self.copy_vector(X1, source);
                self.vector_shift_imm(PSLLD_IMM, X1, 15);
                self.vector_shift_imm(PSRLD_IMM, X1, 31);
                self.sse(PADDD, X2, X1);
                self.load_constant(X1, splat(DROPPED_HALF >> 1, 4));
                self.sse(PADDD, X2, X1);
            }
            UP | DOWN => {
                // Away from zero for one of the signs.
                self.copy_vector(X1, source);
                self.vector_shift_imm(PSRAD_IMM, X1, 31);
                self.load_constant(X3, splat(DROPPED_HALF, 4));
                self.sse(if mode == UP { PANDN } else { PAND }, X1, X3);
                self.sse(PADDD, X2, X1);
            }
            _ => {}
        }
        self.vector_shift_imm(PSRAD_IMM, X2, 16);
        self.sse(PACKSSDW, X2, X2);
        if is_alternate {
            return;
        }
        // The largest integer of 31 bits is not exact as a single.
        self.copy_vector(X1, source);
        self.vector_shift_imm(PSLLD_IMM, X1, 16);
        self.zero_vector(X3);
        self.sse(PCMPEQD, X1, X3);
        self.load_constant(X3, splat(0x7FFF_FFFF, 4));
        self.sse(PANDN, X1, X3);
        self.sse(CVT_WORDS, X1, X1); // CVTDQ2PS
    }

    /// Set the low two words of `X2` to the doublewords of `source`, rounded to
    /// odd. Uses `X1` and `X3`.
    fn emit_round_double_to_odd(&mut self, source: PhysReg) {
        let narrow = CVT_FLOAT.with_prefix(X86SsePrefix::OpSize); // CVTPD2PS
        self.sse(narrow, X1, source);
        self.load_constant(X3, splat(DROPPED, 8));
        self.copy_vector(X2, X3);
        self.sse(PAND, X2, source);
        // Carries into the last bit that stays, unless all of them are clear.
        self.sse(PADDQ, X2, X3);
        self.sse(POR, X2, source);
        self.sse(PANDN, X3, X2);
        self.sse(narrow, X2, X3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_select_the_conversion_and_the_place_of_its_results() {
        for (raw, conversion, part) in [
            (0x1e63_4041, Conversion::ToBrainFloat, Extent::Scalar), // bfcvt h1, s2
            (0x0ea1_6841, Conversion::ToBrainFloat, Extent::Low),    // bfcvtn v1.4h, v2.4s
            (0x4ea1_6841, Conversion::ToBrainFloat, Extent::Full),   // bfcvtn2 v1.8h, v2.4s
            (0x7e61_6841, Conversion::RoundToOdd, Extent::Scalar),   // fcvtxn s1, d2
            (0x2e61_6841, Conversion::RoundToOdd, Extent::Low),      // fcvtxn v1.2s, v2.2d
            (0x6e61_6841, Conversion::RoundToOdd, Extent::Full),     // fcvtxn2 v1.4s, v2.2d
        ] {
            let instruction = NarrowInstruction { conversion, part };
            assert_eq!(
                NarrowInstruction::decode(Word(raw)),
                Some(instruction),
                "{raw:#010x}"
            );
        }
        for raw in [
            0x0e21_6841, // fcvtn v1.4h, v2.4s
            0x0e61_6841, // fcvtn v1.2s, v2.2d
            0x1e62_4041, // fcvt s1, d2
            0x2ea1_6841, // unallocated
        ] {
            assert_eq!(NarrowInstruction::decode(Word(raw)), None, "{raw:#010x}");
        }
    }
}
