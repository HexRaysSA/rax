//! Legacy instructions for SHA-1, SHA-256 and GF(2^8) arithmetic on a host that
//! lacks them.
//!
//! Comments list the doublewords of a register from the lowest to the highest
//! one. The Intel SDM names the words of the state A to H, and the words of the
//! message schedule W0 to W19.

use super::bytes::Bytes;
use super::emit::{
    Operand, Split, VPAND, VPOR, VPSHUFB, VPXOR, Vex, constant, dwords, vex, vex_w1,
};
use super::encoding::Evex;
use super::lanes::byte_order;
use super::{memory_operand, unsupported};
use crate::LowerError;

const VPADDD: Vex = vex(1, 1, 0xFE);
const VPSHUFD: Vex = vex(1, 1, 0x70);
const VPUNPCKLDQ: Vex = vex(1, 1, 0x62);
const VPUNPCKHDQ: Vex = vex(1, 1, 0x6A);
const VPUNPCKLQDQ: Vex = vex(1, 1, 0x6C);
const VPBLENDW: Vex = vex(3, 1, 0x0E);
const VPALIGNR: Vex = vex(3, 1, 0x0F);
const VPSRLVQ: Vex = vex_w1(2, 1, 0x45);
/// Shifts by an immediate. `ModRM.reg` selects the direction.
const SHIFT_DWORDS: Vex = vex(1, 1, 0x72);
const SHIFT_QWORDS: Vex = vex(1, 1, 0x73);
const RIGHT: u8 = 2;
const LEFT: u8 = 6;
/// Shifts of the complete register by bytes, with the opcode of
/// [`SHIFT_QWORDS`].
const RIGHT_BYTES: u8 = 3;
const LEFT_BYTES: u8 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Software {
    /// `GF2P8MULB`, `GF2P8AFFINEQB`, `GF2P8AFFINEINVQB`.
    Fields(Bytes),
    /// `SHA1NEXTE`.
    Sha1Next,
    /// `SHA1MSG1`.
    Sha1FirstMessage,
    /// `SHA1MSG2`.
    Sha1SecondMessage,
    /// `SHA1RNDS4`.
    Sha1Rounds,
    /// `SHA256RNDS2`.
    Sha256Rounds,
    /// `SHA256MSG1`.
    Sha256FirstMessage,
    /// `SHA256MSG2`.
    Sha256SecondMessage,
}

/// Plan for an instruction without an EVEX or VEX prefix.
pub(super) fn software(insn: &Evex) -> Option<Software> {
    Some(match (insn.map, insn.pp, insn.opcode) {
        (2, 1, 0xCF) => Software::Fields(Bytes::FieldProduct),
        (3, 1, 0xCE | 0xCF) => Software::Fields(Bytes::Affine {
            inverse: insn.opcode == 0xCF,
        }),
        (2, 0, 0xC8) => Software::Sha1Next,
        (2, 0, 0xC9) => Software::Sha1FirstMessage,
        (2, 0, 0xCA) => Software::Sha1SecondMessage,
        (2, 0, 0xCB) => Software::Sha256Rounds,
        (2, 0, 0xCC) => Software::Sha256FirstMessage,
        (2, 0, 0xCD) => Software::Sha256SecondMessage,
        (3, 0, 0xCC) => Software::Sha1Rounds,
        _ => return None,
    })
}

impl Software {
    /// Bytes of the memory operand.
    pub(super) const MEMORY_BYTES: u32 = 16;
}

/// Function of three words in the rounds of SHA-1.
#[derive(Clone, Copy)]
enum Function {
    Choose,
    Parity,
    Majority,
}

/// Function and constant of `SHA1RNDS4` with `immediate`.
fn sha1_function(immediate: u8) -> (Function, u32) {
    match immediate & 3 {
        0 => (Function::Choose, 0x5A82_7999),
        1 => (Function::Parity, 0x6ED9_EBA1),
        2 => (Function::Majority, 0x8F1B_BCDC),
        _ => (Function::Parity, 0xCA62_C1D6),
    }
}

/// Immediate of `PSHUFD` that takes these doublewords, from the lowest one.
const fn order(lanes: [u8; 4]) -> u8 {
    lanes[0] | lanes[1] << 2 | lanes[2] << 4 | lanes[3] << 6
}

/// Immediate of `PBLENDW` that takes these doublewords from the second operand.
fn words_of(lanes: &[u8]) -> u8 {
    lanes.iter().fold(0, |words, lane| words | 3 << (2 * lane))
}

impl Split<'_> {
    pub(super) fn software_operation(&mut self, operation: Software) -> Result<(), LowerError> {
        if operation == Software::Sha256Rounds {
            // XMM0 is an implicit operand.
            self.reserve(0);
        }
        let first = self.insn.reg;
        let second = if self.insn.memory {
            memory_operand(0)
        } else {
            Operand::Register(self.insn.rm)
        };
        let result = match operation {
            Software::Fields(Bytes::FieldProduct) => self.multiply_fields(first, second)?,
            Software::Fields(Bytes::Affine { inverse }) => {
                let value = if inverse {
                    self.invert_fields(first)?
                } else {
                    first
                };
                self.affine(value, second)?
            }
            Software::Fields(_) => return Err(unsupported("legacy byte operation")),
            Software::Sha1Next => self.sha1_next(first, second)?,
            Software::Sha1FirstMessage => {
                let second = self.load(second)?;
                let words = self.temporary()?;
                // [W5, W4, W3, W2]
                self.xmm_imm(VPALIGNR, words, first, second, 8);
                self.xmm(VPXOR, words, words, Operand::Register(first));
                words
            }
            Software::Sha1SecondMessage => self.sha1_second_message(first, second)?,
            Software::Sha1Rounds => self.sha1_rounds(first, second)?,
            Software::Sha256Rounds => self.sha256_rounds(first, second)?,
            Software::Sha256FirstMessage => self.sha256_first_message(first, second)?,
            Software::Sha256SecondMessage => self.sha256_second_message(first, second)?,
        };
        self.legacy_move(first, result);
        Ok(())
    }

    fn xmm(&mut self, insn: Vex, target: u8, source: u8, operand: Operand) {
        self.op(insn, false, target, source, operand, None);
    }

    fn xmm_imm(&mut self, insn: Vex, target: u8, source: u8, second: u8, immediate: u8) {
        let second = Operand::Register(second);
        self.op(insn, false, target, source, second, Some(immediate));
    }

    fn shuffle(&mut self, target: u8, source: u8, lanes: [u8; 4]) {
        self.xmm_imm(VPSHUFD, target, 0, source, order(lanes));
    }

    /// Shift `source` into `target` by an immediate.
    fn shift_by(&mut self, insn: Vex, direction: u8, target: u8, source: u8, distance: u8) {
        self.xmm_imm(insn, direction, target, source, distance);
    }

    /// The highest word of `first`, rotated, plus the highest word of `second`.
    fn sha1_next(&mut self, first: u8, second: Operand) -> Result<u8, LowerError> {
        let second = self.load(second)?;
        let sum = self.temporary()?;
        // A word that fills a quadword rotates with a shift.
        self.shuffle(sum, first, [3; 4]);
        self.shift_by(SHIFT_QWORDS, LEFT, sum, sum, 30);
        let highest = constant(4, |lane| if lane % 4 == 3 { u64::MAX } else { 0 });
        self.xmm(VPAND, sum, sum, highest);
        self.xmm(VPADDD, sum, sum, Operand::Register(second));
        Ok(sum)
    }

    /// `source` with every doubleword rotated to the left by 1.
    fn rotate_words(&mut self, target: u8, source: u8) -> Result<(), LowerError> {
        self.scoped(|split| {
            let carry = split.temporary()?;
            split.shift_by(SHIFT_DWORDS, RIGHT, carry, source, 31);
            split.xmm(VPADDD, target, source, Operand::Register(source));
            split.xmm(VPOR, target, target, Operand::Register(carry));
            Ok(())
        })
    }

    fn sha1_second_message(&mut self, first: u8, second: Operand) -> Result<u8, LowerError> {
        let second = self.load(second)?;
        let [words, last] = [self.temporary()?, self.temporary()?];
        // [0, W15, W14, W13]
        self.shift_by(SHIFT_QWORDS, LEFT_BYTES, words, second, 4);
        self.xmm(VPXOR, words, words, Operand::Register(first));
        self.rotate_words(words, words)?;
        // W19 also depends on W16, the highest word of the result.
        self.shift_by(SHIFT_QWORDS, RIGHT_BYTES, last, words, 12);
        self.rotate_words(last, last)?;
        self.xmm(VPXOR, words, words, Operand::Register(last));
        Ok(words)
    }

    /// Four rounds of SHA-1. `state` is [D, C, B, A], and `message` has the
    /// words of the rounds from the highest one down, with E in the first.
    fn sha1_rounds(&mut self, state: u8, message: Operand) -> Result<u8, LowerError> {
        let register = Operand::Register;
        let (function, addend) = sha1_function(self.insn.immediate);
        let message = self.load(message)?;
        let words = self.temporary()?;
        self.xmm(VPADDD, words, message, dwords(addend));

        // The lowest doubleword of a register holds one word. A and B fill the
        // lowest quadword, where a shift rotates them.
        let [mut a, mut b, mut c] = [self.temporary()?, self.temporary()?, self.temporary()?];
        let [mut d, mut e] = [self.temporary()?, self.temporary()?];
        let [sum, other] = [self.temporary()?, self.temporary()?];
        self.shuffle(a, state, [3; 4]);
        self.shuffle(b, state, [2; 4]);
        self.shuffle(c, state, [1; 4]);
        self.legacy_move(d, state);
        for round in 0..4 {
            match function {
                Function::Choose => {
                    self.xmm(VPXOR, sum, c, register(d));
                    self.xmm(VPAND, sum, sum, register(b));
                    self.xmm(VPXOR, sum, sum, register(d));
                }
                Function::Parity => {
                    self.xmm(VPXOR, sum, b, register(c));
                    self.xmm(VPXOR, sum, sum, register(d));
                }
                Function::Majority => {
                    self.xmm(VPXOR, sum, b, register(c));
                    self.xmm(VPXOR, other, c, register(d));
                    self.xmm(VPAND, sum, sum, register(other));
                    self.xmm(VPXOR, sum, sum, register(c));
                }
            }
            if round != 0 {
                self.xmm(VPADDD, sum, sum, register(e));
            }
            self.shift_by(SHIFT_QWORDS, RIGHT, other, a, 27);
            self.xmm(VPADDD, sum, sum, register(other));
            self.shuffle(other, words, [3 - round; 4]);
            self.xmm(VPADDD, sum, sum, register(other));
            // The new A replaces E, and the old B rotates.
            self.shuffle(e, sum, [0; 4]);
            self.shift_by(SHIFT_QWORDS, RIGHT, b, b, 2);
            (a, b, c, d, e) = (e, a, b, c, d);
        }
        self.xmm(VPUNPCKLDQ, d, d, register(c));
        self.xmm(VPUNPCKLDQ, b, b, register(a));
        self.xmm(VPUNPCKLQDQ, d, d, register(b));
        Ok(d)
    }

    /// The exclusive or of `value` shifted to the right by `distances`. A
    /// quadword that holds a word twice rotates it in its lower half.
    fn combine_shifts(
        &mut self,
        target: u8,
        value: u8,
        distances: [[u8; 2]; 3],
    ) -> Result<(), LowerError> {
        self.scoped(|split| {
            let register = Operand::Register;
            let shifted = split.temporary()?;
            if split.sse.is_some() {
                // SSE shifts both quadwords by the same distance.
                let other = split.temporary()?;
                for (sum, quadword) in [(target, 0), (other, 1)] {
                    split.shift_by(SHIFT_QWORDS, RIGHT, sum, value, distances[0][quadword]);
                    for distance in &distances[1..] {
                        split.shift_by(SHIFT_QWORDS, RIGHT, shifted, value, distance[quadword]);
                        split.xmm(VPXOR, sum, sum, register(shifted));
                    }
                }
                split.xmm_imm(VPBLENDW, target, target, other, words_of(&[2, 3]));
                return Ok(());
            }
            for (index, distance) in distances.into_iter().enumerate() {
                let counts = constant(8, |lane| u64::from(distance[lane as usize & 1]));
                let result = if index == 0 { target } else { shifted };
                split.xmm(VPSRLVQ, result, value, counts);
                if index != 0 {
                    split.xmm(VPXOR, target, target, register(shifted));
                }
            }
            Ok(())
        })
    }

    /// Two rounds of SHA-256. `cdgh` is [H, G, D, C], and `abef` is
    /// [F, E, B, A]. XMM0 holds the sums of message words and constants.
    fn sha256_rounds(&mut self, cdgh: u8, abef: Operand) -> Result<u8, LowerError> {
        const EA_DISTANCES: [[u8; 2]; 3] = [[6, 2], [11, 13], [25, 22]];

        let register = Operand::Register;
        let abef = self.load(abef)?;
        let [state, other] = [self.temporary()?, self.temporary()?];
        let [ea, gc] = [self.temporary()?, self.temporary()?];
        let [sum, selected, words] = [self.temporary()?, self.temporary()?, self.temporary()?];
        let (mut fe, mut hg) = (abef, cdgh);
        for round in 0..2 {
            self.shuffle(ea, fe, [1, 1, 3, 3]);
            self.shuffle(gc, hg, [1, 1, 3, 3]);
            // The functions of E in doubleword 0 and of A in doubleword 2.
            self.combine_shifts(sum, ea, EA_DISTANCES)?;

            // Ch(E, F, G) is (E & (F ^ G)) ^ G, and Maj(A, B, C) is
            // ((A ^ B) & (B ^ C)) ^ B.
            let quadword = constant(8, |lane| if lane & 1 == 1 { u64::MAX } else { 0 });
            self.xmm(VPAND, selected, fe, quadword);
            self.xmm(VPXOR, selected, selected, register(ea));
            self.xmm(VPXOR, words, fe, register(gc));
            self.xmm(VPAND, selected, selected, register(words));
            self.xmm_imm(VPBLENDW, words, gc, fe, words_of(&[2]));
            self.xmm(VPXOR, selected, selected, register(words));
            self.xmm(VPADDD, sum, sum, register(selected));

            // The first temporary word in every doubleword of `words`.
            if round == 0 {
                self.xmm(VPADDD, words, hg, register(0));
            } else {
                self.shuffle(words, 0, [1; 4]);
                self.xmm(VPADDD, words, words, register(hg));
            }
            self.xmm(VPADDD, words, words, register(sum));
            self.shuffle(words, words, [0; 4]);

            // [.., .., E, A] after the round, from D and the second temporary
            // word in the doublewords 2.
            self.xmm(VPADDD, sum, sum, register(words));
            self.xmm(VPADDD, words, words, register(hg));
            self.xmm(VPUNPCKHDQ, words, words, register(sum));
            if round == 0 {
                // [H, G, D, C] becomes [G, F, C, B].
                self.shift_by(SHIFT_QWORDS, LEFT, other, fe, 32);
                self.xmm_imm(VPBLENDW, other, other, gc, words_of(&[0, 2]));
            }
            // [F, E, B, A] with E and A of both sides of the round.
            self.shuffle(state, ea, [0, 2, 0, 2]);
            self.xmm(VPUNPCKLDQ, state, state, register(words));
            (fe, hg) = (state, other);
        }
        Ok(state)
    }

    fn sha256_first_message(&mut self, first: u8, second: Operand) -> Result<u8, LowerError> {
        let register = Operand::Register;
        let second = self.load(second)?;
        let [words, sum, shifted] = [self.temporary()?, self.temporary()?, self.temporary()?];
        // [W1, W2, W3, W4]
        self.xmm_imm(VPALIGNR, words, second, first, 4);
        // Rotations to the right by 7 and 18, and a shift by 3.
        self.shift_by(SHIFT_DWORDS, RIGHT, sum, words, 3);
        for (direction, distance) in [(RIGHT, 7), (LEFT, 32 - 7), (RIGHT, 18), (LEFT, 32 - 18)] {
            self.shift_by(SHIFT_DWORDS, direction, shifted, words, distance);
            self.xmm(VPXOR, sum, sum, register(shifted));
        }
        self.xmm(VPADDD, sum, sum, register(first));
        Ok(sum)
    }

    fn sha256_second_message(&mut self, first: u8, second: Operand) -> Result<u8, LowerError> {
        let register = Operand::Register;
        let second = self.load(second)?;
        let [result, words] = [self.temporary()?, self.temporary()?];
        let [sum, shifted] = [self.temporary()?, self.temporary()?];
        // W16 and W17 depend on W14 and W15, and W18 and W19 on W16 and W17.
        for (source, lanes, position) in [(second, [2, 2, 3, 3], 0), (result, [0, 0, 1, 1], 8)] {
            self.shuffle(words, source, lanes);
            // Rotations to the right by 17 and 19, and a shift by 10.
            self.shift_by(SHIFT_DWORDS, RIGHT, sum, words, 10);
            for distance in [17, 19] {
                self.shift_by(SHIFT_QWORDS, RIGHT, shifted, words, distance);
                self.xmm(VPXOR, sum, sum, register(shifted));
            }
            // Doublewords 0 and 2 go to one quadword, and the other is zero.
            let selected = byte_order(|byte| match byte ^ position {
                byte @ 0..4 => byte as u8,
                byte @ 4..8 => byte as u8 + 4,
                _ => 0x80,
            });
            self.xmm(VPSHUFB, sum, sum, selected);
            let addend = if position == 0 { first } else { result };
            self.xmm(VPADDD, result, addend, register(sum));
        }
        Ok(result)
    }
}
