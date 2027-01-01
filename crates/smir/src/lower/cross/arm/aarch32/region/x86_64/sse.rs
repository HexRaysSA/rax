//! SSE, AES-NI, FMA, F16C and AVX2 instruction encoding for the region emitter.
//!
//! An instruction whose documentation names no extension needs SSE4.1 at most, or
//! has a [replacement](replace) for hosts without its extension.

use super::asm::{Assembler, RAX, Reg, Rm};
use crate::lower::x86_64::older_hosts::steps::{Insn, insn};
use crate::lower::x86_64::older_hosts::{
    Source, VexInstruction, replace, replace_cipher, replace_mix_columns,
};

/// Instructions on whole XMM registers: the opcode after 66 0F, or after
/// 66 0F 38 if the upper byte is 0x38.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub(super) enum Packed {
    CompareEqualBytes = 0x74,
    CompareEqualWords = 0x75,
    CompareEqualDwords = 0x76,
    CompareEqualQwords = 0x3829,
    CompareGreaterBytes = 0x64,
    CompareGreaterWords = 0x65,
    CompareGreaterDwords = 0x66,
    AddBytes = 0xfc,
    AddWords = 0xfd,
    AddDwords = 0xfe,
    AddQwords = 0xd4,
    SubBytes = 0xf8,
    SubWords = 0xf9,
    SubDwords = 0xfa,
    SubQwords = 0xfb,
    AddSignedSaturateBytes = 0xec,
    AddSignedSaturateWords = 0xed,
    SubSignedSaturateBytes = 0xe8,
    SubSignedSaturateWords = 0xe9,
    AddUnsignedSaturateBytes = 0xdc,
    AddUnsignedSaturateWords = 0xdd,
    SubUnsignedSaturateBytes = 0xd8,
    SubUnsignedSaturateWords = 0xd9,
    AverageBytes = 0xe0,
    AverageWords = 0xe3,
    MinSignedBytes = 0x3838,
    MinSignedWords = 0xea,
    MinSignedDwords = 0x3839,
    MaxSignedBytes = 0x383c,
    MaxSignedWords = 0xee,
    MaxSignedDwords = 0x383d,
    MinUnsignedBytes = 0xda,
    MinUnsignedWords = 0x383a,
    MinUnsignedDwords = 0x383b,
    MaxUnsignedBytes = 0xde,
    MaxUnsignedWords = 0x383e,
    MaxUnsignedDwords = 0x383f,
    AbsoluteBytes = 0x381c,
    AbsoluteWords = 0x381d,
    AbsoluteDwords = 0x381e,
    SumAbsoluteDifferences = 0xf6,
    MultiplyLowWords = 0xd5,
    MultiplyLowDwords = 0x3840,
    MultiplyHighSignedWords = 0xe5,
    MultiplyHighUnsignedWords = 0xe4,
    /// The rounded upper halves of the doubled products (PMULHRSW).
    MultiplyHighRoundedWords = 0x380b,
    /// The 64-bit products of the even doublewords.
    MultiplySignedDwords = 0x3828,
    MultiplyUnsignedDwords = 0xf4,
    /// Sums of the products of pairs of signed words (PMADDWD).
    MultiplyAddWords = 0xf5,
    And = 0xdb,
    /// The inverted destination and the source.
    AndNot = 0xdf,
    Or = 0xeb,
    Xor = 0xef,
    UnpackLowBytes = 0x60,
    UnpackLowWords = 0x61,
    UnpackLowDwords = 0x62,
    UnpackLowQwords = 0x6c,
    UnpackHighBytes = 0x68,
    UnpackHighWords = 0x69,
    UnpackHighDwords = 0x6a,
    UnpackHighQwords = 0x6d,
    /// Signed words to signed bytes with saturation.
    PackSignedWords = 0x63,
    PackSignedDwords = 0x6b,
    /// Signed words to unsigned bytes with saturation.
    PackUnsignedWords = 0x67,
    PackUnsignedDwords = 0x382b,
    ShuffleBytes = 0x3800,
    SignExtendBytes = 0x3820,
    SignExtendWords = 0x3823,
    SignExtendDwords = 0x3825,
    ZeroExtendBytes = 0x3830,
    ZeroExtendWords = 0x3833,
    ZeroExtendDwords = 0x3835,
    /// Sets ZF if the registers have no common bit (PTEST).
    Test = 0x3817,
}

/// Instructions of AES-NI: the opcode after 66 0F 38.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Aes {
    /// A round on the destination with the source as the key.
    Encrypt = 0xdc,
    /// The round without MixColumns.
    EncryptLast = 0xdd,
    /// The inverse of the round without InvMixColumns.
    DecryptLast = 0xdf,
    InverseMixColumns = 0xdb,
}

/// Shifts of whole registers or of their elements by a constant: the opcode
/// after 66 0F and its extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PackedShift {
    RightWords,
    RightSignedWords,
    LeftWords,
    RightDwords,
    RightSignedDwords,
    LeftDwords,
    RightQwords,
    LeftQwords,
    /// Moves the whole register right by a number of bytes.
    RightBytes,
    /// Moves the whole register left by a number of bytes.
    LeftBytes,
}

/// The format of floating-point operands: the mandatory prefix of the
/// arithmetic instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Format {
    /// One single in the lowest element.
    Single,
    /// One double in the lowest element.
    Double,
    /// Four singles.
    Singles,
}

impl Format {
    fn prefix(self) -> Option<u8> {
        match self {
            Format::Single => Some(0xf3),
            Format::Double => Some(0xf2),
            Format::Singles => None,
        }
    }
}

/// Floating-point arithmetic: the opcode after 0F.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum FloatOp {
    SquareRoot = 0x51,
    Add = 0x58,
    Multiply = 0x59,
    Subtract = 0x5c,
    Min = 0x5d,
    Divide = 0x5e,
    Max = 0x5f,
}

/// Predicates of CMPPS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum FloatCompare {
    Equal = 0,
    Less = 1,
    LessEqual = 2,
    Unordered = 3,
}

/// Fused operations that write `product + destination` with each term
/// negated or not: the opcode of the packed form of the order 231.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Fused {
    Add = 0xb8,
    SubtractAddend = 0xba,
    SubtractProduct = 0xbc,
    SubtractBoth = 0xbe,
}

impl Fused {
    pub(super) fn with_signs(negates_product: bool, negates_addend: bool) -> Self {
        match (negates_product, negates_addend) {
            (false, false) => Fused::Add,
            (false, true) => Fused::SubtractAddend,
            (true, false) => Fused::SubtractProduct,
            (true, true) => Fused::SubtractBoth,
        }
    }
}

/// Shifts of each element by the element of another register: the opcode
/// after VEX.66.0F38 and VEX.W. Counts beyond the element size give zero, or
/// the sign for the signed form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EachShift {
    LeftDwords,
    RightDwords,
    RightSignedDwords,
    LeftQwords,
    RightQwords,
}

impl Assembler {
    pub(super) fn packed(&mut self, op: Packed, xmm: Reg, source: Reg) {
        let [map, opcode] = (op as u16).to_be_bytes();
        let source = Rm::Reg(source);
        if map == 0 {
            self.encode(Some(0x66), false, &[0x0f, opcode], xmm, source, false);
        } else {
            self.encode(Some(0x66), false, &[0x0f, map, opcode], xmm, source, false);
        }
    }

    /// Shifts by up to 255 bits. Counts beyond the element size give zero, or
    /// the sign for the signed forms.
    pub(super) fn packed_shift(&mut self, op: PackedShift, xmm: Reg, distance: u8) {
        let (opcode, extension) = match op {
            PackedShift::RightWords => (0x71, 2),
            PackedShift::RightSignedWords => (0x71, 4),
            PackedShift::LeftWords => (0x71, 6),
            PackedShift::RightDwords => (0x72, 2),
            PackedShift::RightSignedDwords => (0x72, 4),
            PackedShift::LeftDwords => (0x72, 6),
            PackedShift::RightQwords => (0x73, 2),
            PackedShift::RightBytes => (0x73, 3),
            PackedShift::LeftQwords => (0x73, 6),
            PackedShift::LeftBytes => (0x73, 7),
        };
        let opcode = [0x0f, opcode];
        self.encode(Some(0x66), false, &opcode, extension, Rm::Reg(xmm), false);
        self.byte(distance);
    }

    /// The 16 bytes of `source` followed by `xmm`, from byte `offset` on.
    pub(super) fn align_right(&mut self, xmm: Reg, source: Reg, offset: u8) {
        let source = Rm::Reg(source);
        self.encode(Some(0x66), false, &[0x0f, 0x3a, 0x0f], xmm, source, false);
        self.byte(offset);
    }

    /// The product over GF(2) of the lower halves.
    pub(super) fn carryless_multiply(&mut self, xmm: Reg, source: Reg) {
        const LOWER_HALVES: u8 = 0;
        if self.lacks_pclmulqdq() {
            return self.cipher_steps(insn(3, 1, 0x44), xmm, source, Some(LOWER_HALVES));
        }
        let source = Rm::Reg(source);
        self.encode(Some(0x66), false, &[0x0f, 0x3a, 0x44], xmm, source, false);
        self.byte(LOWER_HALVES);
    }

    pub(super) fn aes(&mut self, op: Aes, xmm: Reg, source: Reg) {
        if self.lacks_aes() {
            return self.cipher_steps(insn(2, 1, op as u8), xmm, source, None);
        }
        let opcode = [0x0f, 0x38, op as u8];
        self.encode(Some(0x66), false, &opcode, xmm, Rm::Reg(source), false);
    }

    /// MixColumns of AES. `free` may change.
    pub(super) fn aes_mix_columns(&mut self, xmm: Reg, free: Reg) {
        if self.lacks_aes() {
            return self.repeat(&replace_mix_columns(xmm, xmm).before);
        }
        // The inverse of the other two steps of a round cancels them.
        self.packed(Packed::Xor, free, free);
        self.aes(Aes::DecryptLast, xmm, free);
        self.aes(Aes::Encrypt, xmm, free);
    }

    /// The effect of an instruction of AES-NI or PCLMULQDQ on a host without it.
    fn cipher_steps(&mut self, insn: Insn, xmm: Reg, source: Reg, immediate: Option<u8>) {
        let replacement = replace_cipher(VexInstruction {
            insn,
            register: xmm,
            first: xmm,
            source: Source::Register(source),
            immediate,
        });
        let replacement = replacement.expect("there are steps for both extensions");
        self.repeat(&replacement.before);
        self.repeat(&replacement.after);
    }

    /// Takes the two lower elements from `xmm` and the two upper ones from
    /// `source`.
    pub(super) fn shuffle_singles(&mut self, xmm: Reg, source: Reg, order: u8) {
        self.encode(None, false, &[0x0f, 0xc6], xmm, Rm::Reg(source), false);
        self.byte(order);
    }

    /// Reorders the lower four words and copies the upper ones.
    pub(super) fn shuffle_low_words(&mut self, xmm: Reg, source: Reg, order: u8) {
        self.encode(
            Some(0xf2),
            false,
            &[0x0f, 0x70],
            xmm,
            Rm::Reg(source),
            false,
        );
        self.byte(order);
    }

    /// Reorders the upper four words and copies the lower ones.
    pub(super) fn shuffle_high_words(&mut self, xmm: Reg, source: Reg, order: u8) {
        self.encode(
            Some(0xf3),
            false,
            &[0x0f, 0x70],
            xmm,
            Rm::Reg(source),
            false,
        );
        self.byte(order);
    }

    /// Copies the most significant bit of each byte to EAX.
    pub(super) fn byte_signs(&mut self, source: Reg) {
        let source = Rm::Reg(source);
        self.encode(Some(0x66), false, &[0x0f, 0xd7], RAX, source, false);
    }

    /// Loads 64 bits and clears the rest.
    pub(super) fn movq_load(&mut self, xmm: Reg, source: Rm) {
        self.encode(Some(0xf3), false, &[0x0f, 0x7e], xmm, source, false);
    }

    /// Moves a 64-bit general register to an XMM register and clears the
    /// rest.
    pub(super) fn movq_to_xmm(&mut self, xmm: Reg, source: Reg) {
        self.encode(Some(0x66), true, &[0x0f, 0x6e], xmm, Rm::Reg(source), false);
    }

    pub(super) fn movq_from_xmm(&mut self, destination: Reg, xmm: Reg) {
        let destination = Rm::Reg(destination);
        self.encode(Some(0x66), true, &[0x0f, 0x7e], xmm, destination, false);
    }

    pub(super) fn float(&mut self, op: FloatOp, format: Format, xmm: Reg, source: Rm) {
        let opcode = [0x0f, op as u8];
        self.encode(format.prefix(), false, &opcode, xmm, source, false);
    }

    /// Sets each single to all ones if `xmm` relates to `source` so.
    pub(super) fn compare_singles(&mut self, predicate: FloatCompare, xmm: Reg, source: Reg) {
        self.encode(None, false, &[0x0f, 0xc2], xmm, Rm::Reg(source), false);
        self.byte(predicate as u8);
    }

    /// Compares the lowest elements and sets ZF, PF and CF. A quiet NaN
    /// raises the invalid exception only if `signals`.
    pub(super) fn compare_scalar(&mut self, signals: bool, double: bool, xmm: Reg, source: Rm) {
        let opcode = if signals { 0x2f } else { 0x2e };
        let prefix = double.then_some(0x66);
        self.encode(prefix, false, &[0x0f, opcode], xmm, source, false);
    }

    /// Rounds to an integral value. `control` is the immediate of ROUNDSS.
    pub(super) fn round(&mut self, format: Format, xmm: Reg, source: Reg, control: u8) {
        let opcode = match format {
            Format::Singles => 0x08,
            Format::Single => 0x0a,
            Format::Double => 0x0b,
        };
        self.encode(
            Some(0x66),
            false,
            &[0x0f, 0x3a, opcode],
            xmm,
            Rm::Reg(source),
            false,
        );
        self.byte(control);
    }

    /// Converts a scalar to the other of the two scalar formats.
    pub(super) fn resize(&mut self, from: Format, xmm: Reg, source: Rm) {
        self.encode(from.prefix(), false, &[0x0f, 0x5a], xmm, source, false);
    }

    /// Converts a signed integer of 32 bits, or of 64 bits if `wide`.
    pub(super) fn integer_to_scalar(&mut self, format: Format, wide: bool, xmm: Reg, source: Rm) {
        self.encode(format.prefix(), wide, &[0x0f, 0x2a], xmm, source, false);
    }

    /// Converts to a signed integer of 32 bits, or of 64 bits if `wide`, with
    /// the current rounding mode or toward zero. The result for an operand
    /// out of range is the least integer.
    pub(super) fn scalar_to_integer(
        &mut self,
        format: Format,
        truncate: bool,
        wide: bool,
        rd: Reg,
        source: Rm,
    ) {
        let opcode = if truncate { 0x2c } else { 0x2d };
        self.encode(format.prefix(), wide, &[0x0f, opcode], rd, source, false);
    }

    /// Converts four signed doublewords to singles.
    pub(super) fn integers_to_singles(&mut self, xmm: Reg, source: Reg) {
        self.encode(None, false, &[0x0f, 0x5b], xmm, Rm::Reg(source), false);
    }

    /// Converts four singles to signed doublewords, toward zero.
    pub(super) fn singles_to_integers(&mut self, xmm: Reg, source: Reg) {
        let source = Rm::Reg(source);
        self.encode(Some(0xf3), false, &[0x0f, 0x5b], xmm, source, false);
    }

    /// Stores the floating-point control and status register.
    pub(super) fn store_mxcsr(&mut self, destination: Rm) {
        self.encode(None, false, &[0x0f, 0xae], 3, destination, false);
    }

    pub(super) fn load_mxcsr(&mut self, source: Rm) {
        self.encode(None, false, &[0x0f, 0xae], 2, source, false);
    }

    /// Copies the word at a position to a general register and clears the
    /// rest.
    pub(super) fn extract_word(&mut self, rd: Reg, xmm: Reg, position: u8) {
        self.encode(Some(0x66), false, &[0x0f, 0xc5], rd, Rm::Reg(xmm), false);
        self.byte(position);
    }

    /// Copies the byte at a position to a general register and clears the
    /// rest.
    pub(super) fn extract_byte(&mut self, rd: Reg, xmm: Reg, position: u8) {
        let destination = Rm::Reg(rd);
        self.encode(
            Some(0x66),
            false,
            &[0x0f, 0x3a, 0x14],
            xmm,
            destination,
            false,
        );
        self.byte(position);
    }

    /// Copies the doubleword at a position.
    pub(super) fn extract_doubleword(&mut self, destination: Rm, xmm: Reg, position: u8) {
        self.encode(
            Some(0x66),
            false,
            &[0x0f, 0x3a, 0x16],
            xmm,
            destination,
            false,
        );
        self.byte(position);
    }

    /// Copies the doubleword of `source` at a position to the lowest one and
    /// clears the others.
    pub(super) fn select_doubleword(&mut self, xmm: Reg, source: Reg, position: u8) {
        const CLEAR_UPPER: u8 = 0b1110;
        let source = Rm::Reg(source);
        self.encode(Some(0x66), false, &[0x0f, 0x3a, 0x21], xmm, source, false);
        self.byte(position << 6 | CLEAR_UPPER);
    }

    /// Replaces the byte at a position.
    pub(super) fn insert_byte(&mut self, xmm: Reg, source: Reg, position: u8) {
        let source = Rm::Reg(source);
        self.encode(Some(0x66), false, &[0x0f, 0x3a, 0x20], xmm, source, false);
        self.byte(position);
    }

    /// Replaces the doubleword at a position.
    pub(super) fn insert_doubleword(&mut self, xmm: Reg, source: Rm, position: u8) {
        self.encode(Some(0x66), false, &[0x0f, 0x3a, 0x22], xmm, source, false);
        self.byte(position);
    }

    /// Replaces the word at a position.
    pub(super) fn insert_word(&mut self, xmm: Reg, source: Reg, position: u8) {
        self.encode(
            Some(0x66),
            false,
            &[0x0f, 0xc4],
            xmm,
            Rm::Reg(source),
            false,
        );
        self.byte(position);
    }

    /// Converts the four lower halves to singles.
    pub(super) fn halves_to_singles(&mut self, xmm: Reg, source: Reg) {
        const NO_SECOND_SOURCE: Reg = 0;
        self.vex(insn(2, 1, 0x13), [xmm, NO_SECOND_SOURCE, source], None);
    }

    /// Converts four singles to halves and clears the upper half.
    pub(super) fn singles_to_halves(&mut self, xmm: Reg, source: Reg, control: u8) {
        const NO_SECOND_SOURCE: Reg = 0;
        // The ModRM fields have the operands the other way around.
        let operands = [source, NO_SECOND_SOURCE, xmm];
        self.vex(insn(3, 1, 0x1d), operands, Some(control));
    }

    /// An instruction of a map with the prefix 66, with a 128-bit VEX prefix. A host
    /// without it has legacy instructions with the same effect.
    fn vex(&mut self, insn: Insn, [reg, first, second]: [Reg; 3], immediate: Option<u8>) {
        if self.lacks_vex() {
            let replacement = replace(VexInstruction {
                insn,
                register: reg,
                first,
                source: Source::Register(second),
                immediate,
            });
            if let Some(replacement) = replacement {
                self.repeat(&replacement.before);
                self.repeat(&replacement.after);
                return;
            }
        }
        let Insn {
            map, opcode, wide, ..
        } = insn;
        // The extension bits and the first source are inverted. X extends an
        // index register, which there is none of.
        let extensions = u8::from(reg < 8) << 7 | 1 << 6 | u8::from(second < 8) << 5;
        self.byte(0xc4);
        self.byte(extensions | map);
        self.byte(u8::from(wide) << 7 | (first ^ 15) << 3 | 0b01);
        self.byte(opcode);
        self.byte(0xc0 | (reg & 7) << 3 | second & 7);
        if let Some(immediate) = immediate {
            self.byte(immediate);
        }
    }

    /// Adds the product of `first` and `second` to `xmm`.
    pub(super) fn fused(&mut self, op: Fused, format: Format, xmm: Reg, first: Reg, second: Reg) {
        let scalar = u8::from(format != Format::Singles);
        let insn = Insn {
            wide: format == Format::Double,
            ..insn(2, 1, op as u8 | scalar)
        };
        self.vex(insn, [xmm, first, second], None);
    }

    /// Shifts each element of `value` by the unsigned count in `counts`.
    pub(super) fn shift_each(&mut self, op: EachShift, xmm: Reg, value: Reg, counts: Reg) {
        let (wide, opcode) = match op {
            EachShift::RightDwords => (false, 0x45),
            EachShift::RightQwords => (true, 0x45),
            EachShift::RightSignedDwords => (false, 0x46),
            EachShift::LeftDwords => (false, 0x47),
            EachShift::LeftQwords => (true, 0x47),
        };
        let insn = Insn {
            wide,
            ..insn(2, 1, opcode)
        };
        self.vex(insn, [xmm, value, counts], None);
    }
}

#[cfg(test)]
mod tests {
    use super::super::asm::{RBP, RCX, RDX, mem};
    use super::*;

    fn bytes(emit: impl FnOnce(&mut Assembler)) -> Vec<u8> {
        let mut asm = Assembler::default();
        emit(&mut asm);
        asm.finish()
    }

    /// Expected bytes are the output of `llvm-mc -triple=x86_64
    /// -show-encoding` for the instruction in the comment.
    #[test]
    fn vector_encodings_match_the_assembler() {
        // paddusw xmm0, xmm1
        assert_eq!(
            bytes(|asm| asm.packed(Packed::AddUnsignedSaturateWords, 0, 1)),
            [0x66, 0x0f, 0xdd, 0xc1]
        );
        // pminud xmm9, xmm2
        assert_eq!(
            bytes(|asm| asm.packed(Packed::MinUnsignedDwords, 9, 2)),
            [0x66, 0x44, 0x0f, 0x38, 0x3b, 0xca]
        );
        // psrad xmm10, 31
        assert_eq!(
            bytes(|asm| asm.packed_shift(PackedShift::RightSignedDwords, 10, 31)),
            [0x66, 0x41, 0x0f, 0x72, 0xe2, 0x1f]
        );
        // psrldq xmm1, 3
        assert_eq!(
            bytes(|asm| asm.packed_shift(PackedShift::RightBytes, 1, 3)),
            [0x66, 0x0f, 0x73, 0xd9, 0x03]
        );
        // pslldq xmm9, 12
        assert_eq!(
            bytes(|asm| asm.packed_shift(PackedShift::LeftBytes, 9, 12)),
            [0x66, 0x41, 0x0f, 0x73, 0xf9, 0x0c]
        );
        // pblendw xmm1, xmm9, 3
        assert_eq!(
            bytes(|asm| asm.blend_words(1, 9, 3)),
            [0x66, 0x41, 0x0f, 0x3a, 0x0e, 0xc9, 0x03]
        );
        // palignr xmm2, xmm1, 5
        assert_eq!(
            bytes(|asm| asm.align_right(2, 1, 5)),
            [0x66, 0x0f, 0x3a, 0x0f, 0xd1, 0x05]
        );
        // aesdeclast xmm1, xmm2
        assert_eq!(
            bytes(|asm| asm.aes(Aes::DecryptLast, 1, 2)),
            [0x66, 0x0f, 0x38, 0xdf, 0xca]
        );
        // pclmulqdq xmm1, xmm2, 0
        assert_eq!(
            bytes(|asm| asm.carryless_multiply(1, 2)),
            [0x66, 0x0f, 0x3a, 0x44, 0xca, 0x00]
        );
        // shufps xmm1, xmm2, 136
        assert_eq!(
            bytes(|asm| asm.shuffle_singles(1, 2, 0x88)),
            [0x0f, 0xc6, 0xca, 0x88]
        );
        // pshuflw xmm1, xmm2, 27
        assert_eq!(
            bytes(|asm| asm.shuffle_low_words(1, 2, 0x1b)),
            [0xf2, 0x0f, 0x70, 0xca, 0x1b]
        );
        // pextrw eax, xmm1, 6
        assert_eq!(
            bytes(|asm| asm.extract_word(RAX, 1, 6)),
            [0x66, 0x0f, 0xc5, 0xc1, 0x06]
        );
        // pextrb edx, xmm9, 5
        assert_eq!(
            bytes(|asm| asm.extract_byte(RDX, 9, 5)),
            [0x66, 0x44, 0x0f, 0x3a, 0x14, 0xca, 0x05]
        );
        // pextrd eax, xmm9, 3
        assert_eq!(
            bytes(|asm| asm.extract_doubleword(Rm::Reg(RAX), 9, 3)),
            [0x66, 0x44, 0x0f, 0x3a, 0x16, 0xc8, 0x03]
        );
        // pinsrw xmm9, eax, 2
        assert_eq!(
            bytes(|asm| asm.insert_word(9, RAX, 2)),
            [0x66, 0x44, 0x0f, 0xc4, 0xc8, 0x02]
        );
        // insertps xmm9, xmm10, 78
        assert_eq!(
            bytes(|asm| asm.select_doubleword(9, 10, 1)),
            [0x66, 0x45, 0x0f, 0x3a, 0x21, 0xca, 0x4e]
        );
        // pinsrb xmm9, edx, 5
        assert_eq!(
            bytes(|asm| asm.insert_byte(9, RDX, 5)),
            [0x66, 0x44, 0x0f, 0x3a, 0x20, 0xca, 0x05]
        );
        // pinsrd xmm0, dword ptr [rbp + 8], 1
        assert_eq!(
            bytes(|asm| asm.insert_doubleword(0, mem(RBP, 8), 1)),
            [0x66, 0x0f, 0x3a, 0x22, 0x45, 0x08, 0x01]
        );
        // pmovmskb eax, xmm3
        assert_eq!(bytes(|asm| asm.byte_signs(3)), [0x66, 0x0f, 0xd7, 0xc3]);
        // movq xmm1, qword ptr [rcx + 8]
        assert_eq!(
            bytes(|asm| asm.movq_load(1, mem(RCX, 8))),
            [0xf3, 0x0f, 0x7e, 0x49, 0x08]
        );
        // movq xmm1, rax
        assert_eq!(
            bytes(|asm| asm.movq_to_xmm(1, RAX)),
            [0x66, 0x48, 0x0f, 0x6e, 0xc8]
        );
    }

    #[test]
    fn floating_point_encodings_match_the_assembler() {
        // mulsd xmm0, qword ptr [rcx + 16]
        assert_eq!(
            bytes(|asm| asm.float(FloatOp::Multiply, Format::Double, 0, mem(RCX, 16))),
            [0xf2, 0x0f, 0x59, 0x41, 0x10]
        );
        // cmpleps xmm0, xmm1
        assert_eq!(
            bytes(|asm| asm.compare_singles(FloatCompare::LessEqual, 0, 1)),
            [0x0f, 0xc2, 0xc1, 0x02]
        );
        // comisd xmm0, xmm1
        assert_eq!(
            bytes(|asm| asm.compare_scalar(true, true, 0, Rm::Reg(1))),
            [0x66, 0x0f, 0x2f, 0xc1]
        );
        // roundss xmm0, xmm1, 9
        assert_eq!(
            bytes(|asm| asm.round(Format::Single, 0, 1, 9)),
            [0x66, 0x0f, 0x3a, 0x0a, 0xc1, 0x09]
        );
        // cvtsd2ss xmm0, xmm0
        assert_eq!(
            bytes(|asm| asm.resize(Format::Double, 0, Rm::Reg(0))),
            [0xf2, 0x0f, 0x5a, 0xc0]
        );
        // cvtsi2ss xmm0, rax
        assert_eq!(
            bytes(|asm| asm.integer_to_scalar(Format::Single, true, 0, Rm::Reg(RAX))),
            [0xf3, 0x48, 0x0f, 0x2a, 0xc0]
        );
        // cvttsd2si rax, xmm0
        assert_eq!(
            bytes(|asm| asm.scalar_to_integer(Format::Double, true, true, RAX, Rm::Reg(0))),
            [0xf2, 0x48, 0x0f, 0x2c, 0xc0]
        );
        // ldmxcsr dword ptr [rbp + 104]
        assert_eq!(
            bytes(|asm| asm.load_mxcsr(mem(RBP, 104))),
            [0x0f, 0xae, 0x55, 0x68]
        );
        // vfmadd231ps xmm0, xmm1, xmm2
        assert_eq!(
            bytes(|asm| asm.fused(Fused::Add, Format::Singles, 0, 1, 2)),
            [0xc4, 0xe2, 0x71, 0xb8, 0xc2]
        );
        // vfnmsub231sd xmm9, xmm1, xmm10
        assert_eq!(
            bytes(|asm| asm.fused(Fused::SubtractBoth, Format::Double, 9, 1, 10)),
            [0xc4, 0x42, 0xf1, 0xbf, 0xca]
        );
        // vcvtph2ps xmm9, xmm1
        assert_eq!(
            bytes(|asm| asm.halves_to_singles(9, 1)),
            [0xc4, 0x62, 0x79, 0x13, 0xc9]
        );
        // vcvtps2ph xmm1, xmm9, 4
        assert_eq!(
            bytes(|asm| asm.singles_to_halves(1, 9, 4)),
            [0xc4, 0x63, 0x79, 0x1d, 0xc9, 0x04]
        );
        // vpsravd xmm3, xmm1, xmm2
        assert_eq!(
            bytes(|asm| asm.shift_each(EachShift::RightSignedDwords, 3, 1, 2)),
            [0xc4, 0xe2, 0x71, 0x46, 0xda]
        );
    }
}
