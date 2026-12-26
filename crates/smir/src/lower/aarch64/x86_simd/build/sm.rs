//! The SM3 hash and the SM4 cipher.
//!
//! Apple hosts have neither FEAT_SM3 nor FEAT_SM4. The code uses scalar and
//! AdvSIMD instructions, and the AES instructions for the S-box of SM4.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::VReg;

use super::super::encoding::{ADD, AESE, SHL, SRI, USHR};
use super::super::graph::{ANY_PIECE, Byte, Graph, Id, Inline, NoInline, Piece, ZERO_PIECE};
use super::Builder;
use super::crypto::{collect_lanes, lane_of};

/// Instructions with 32-bit registers.
const ADD_W: u32 = 0x0b00_0000;
const AND_W: u32 = 0x0a00_0000;
const ORR_W: u32 = 0x2a00_0000;
const EOR_W: u32 = 0x4a00_0000;
/// Rotate the second operand of a logical instruction right by the amount in
/// bits 15:10.
const ROTATE_RIGHT: u32 = 0b11 << 22;
/// `EXTR Wd, Wn, Wm, #amount`, a rotation if both sources are the same.
const EXTR_W: u32 = 0x1380_0000;

/// `S(x) = OUTPUT(AES(INPUT(x)))` for the S-boxes of SM4 and AES. Both invert an
/// element of a field with 256 elements between two affine maps, and the fields
/// are isomorphic, so the two maps here are affine too. Each is the exclusive OR
/// of an entry for the low and one for the high half of the byte.
const INPUT: [[u8; 16]; 2] = [
    [
        0x3e, 0xb2, 0x0e, 0x82, 0xbb, 0x37, 0x8b, 0x07, 0xa1, 0x2d, 0x91, 0x1d, 0x24, 0xa8, 0x14,
        0x98,
    ],
    [
        0x00, 0xdc, 0x2e, 0xf2, 0xc5, 0x19, 0xeb, 0x37, 0x08, 0xd4, 0x26, 0xfa, 0xcd, 0x11, 0xe3,
        0x3f,
    ],
];
const OUTPUT: [[u8; 16]; 2] = [
    [
        0x6c, 0xd4, 0xa6, 0x1e, 0x52, 0xea, 0x98, 0x20, 0x0b, 0xb3, 0xc1, 0x79, 0x35, 0x8d, 0xff,
        0x47,
    ],
    [
        0x00, 0xe0, 0x50, 0xb0, 0x9d, 0x7d, 0xcd, 0x2d, 0xc0, 0x20, 0x90, 0x70, 0x5d, 0xbd, 0x0d,
        0xed,
    ],
];
/// The row shift that AESE does before its substitution, reversed.
const UNSHIFTED_ROWS: [u8; 16] = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3];

impl Builder {
    pub(super) fn sm_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86Sm3Msg1 { dst, src1, src2 } => {
                let [old, first, second] = self.sm3_words([*dst, *src1, *src2])?;
                let graph = self.graph();
                // The last word has no part from the first operand.
                let mut first = graph.piece(first);
                first[12..].fill(Byte::Const(0));
                let first = graph.register(&first)?;
                let words = graph.eor(old, second);
                let words = graph.xor_rotated(words, first, 15);
                let result = graph.xor_rotated(words, words, 15);
                let result = graph.xor_rotated(result, words, 23);
                let result = graph.piece(result);
                self.write_piece(*dst, &result)?;
            }
            OpKind::X86Sm3Msg2 { dst, src1, src2 } => {
                let [old, first, second] = self.sm3_words([*dst, *src1, *src2])?;
                let graph = self.graph();
                let words = graph.eor(old, second);
                let words = graph.xor_rotated(words, first, 7);
                // The first new word is also a part of the last one.
                let mut new = ZERO_PIECE;
                new[12..].copy_from_slice(lane_of(&graph.piece(words), 0, 4));
                let new = graph.register(&new)?;
                let result = graph.xor_rotated(words, new, 6);
                let result = graph.xor_rotated(result, new, 15);
                let result = graph.xor_rotated(result, new, 30);
                let result = graph.piece(result);
                self.write_piece(*dst, &result)?;
            }
            OpKind::X86Sm3Rounds2 {
                dst,
                state,
                words,
                imm,
            } => {
                let [cdgh, abef, words] = self.sm3_words([*dst, *state, *words])?;
                let result = self.graph().sm3_rounds(cdgh, abef, words, imm & 0x3e);
                self.write_piece(*dst, &result)?;
            }
            OpKind::X86Sm4 {
                dst,
                src1,
                src2,
                width,
                key_schedule,
            } => {
                if !self.features.aes {
                    return Err(NoInline);
                }
                let groups = width.bytes() as usize / 16;
                let state = self.read_vector(*src1)?;
                let keys = self.read_vector(*src2)?;
                let result =
                    self.graph()
                        .sm4_rounds(&state[..groups], &keys[..groups], *key_schedule)?;
                let mut value = [ZERO_PIECE; 4];
                value[..groups].copy_from_slice(&result);
                self.write_vector(*dst, &value, false)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn sm3_words(&mut self, operands: [VReg; 3]) -> Inline<[Id; 3]> {
        let mut registers = [0; 3];
        for (register, operand) in registers.iter_mut().zip(operands) {
            let piece = self.read_vector(operand)?[0];
            *register = self.graph().register(&piece)?;
        }
        Ok(registers)
    }
}

impl Graph {
    /// `value ^ (words <<< amount)` in each 32-bit lane.
    fn xor_rotated(&mut self, value: Id, words: Id, amount: u32) -> Id {
        let rotated = self.shl(SHL, 4, words, amount);
        let low_bits = SRI | ((64 - (32 - amount)) << 16);
        let rotated = self.tied(low_bits, rotated, &[words]);
        self.eor(value, rotated)
    }

    fn w3(&mut self, word: u32, n: Id, m: Id) -> Id {
        self.scalar_insn(word, &[n, m], 4)
    }

    /// `value <<< amount` in a W register.
    fn rotated_word(&mut self, value: Id, amount: u32) -> Id {
        self.w3(EXTR_W | ((32 - amount) << 10), value, value)
    }

    /// `value ^ (word <<< amount)` in a W register.
    fn xor_rotated_word(&mut self, value: Id, word: Id, amount: u32) -> Id {
        self.w3(EOR_W | ROTATE_RIGHT | ((32 - amount) << 10), value, word)
    }

    /// Two rounds of SM3 from the even round `round` on.
    fn sm3_rounds(&mut self, cdgh: Id, abef: Id, words: Id, round: u8) -> Piece {
        let is_early = round < 16;
        let constant: u32 = if is_early { 0x79cc_4519 } else { 0x7a87_9d8a };
        let mut constant = constant.rotate_left(round.into());
        let [mut a, mut b, mut e, mut f] = [3, 2, 1, 0].map(|lane| self.umov(4, abef, lane));
        let [c, d, g, h] = [3, 2, 1, 0].map(|lane| self.umov(4, cdgh, lane));
        let [mut c, mut d] = [c, d].map(|word| self.rotated_word(word, 9));
        let [mut g, mut h] = [g, h].map(|word| self.rotated_word(word, 19));
        for index in 0..2 {
            let a12 = self.rotated_word(a, 12);
            let addend = self.imm(constant.into());
            let sum = self.w3(ADD_W, a12, e);
            let sum = self.w3(ADD_W, sum, addend);
            let first = self.rotated_word(sum, 7);
            let second = self.w3(EOR_W, first, a12);
            let (choice_abc, choice_efg) = if is_early {
                let ab = self.w3(EOR_W, a, b);
                let ef = self.w3(EOR_W, e, f);
                (self.w3(EOR_W, ab, c), self.w3(EOR_W, ef, g))
            } else {
                // The majority of A, B and C, and F or G as E selects.
                let both = self.w3(AND_W, a, b);
                let any = self.w3(ORR_W, a, b);
                let with_c = self.w3(AND_W, any, c);
                let fg = self.w3(EOR_W, f, g);
                let selected = self.w3(AND_W, e, fg);
                (self.w3(ORR_W, both, with_c), self.w3(EOR_W, g, selected))
            };
            let word = self.umov(4, words, index);
            let later_word = self.umov(4, words, index + 2);
            let mixed = self.w3(EOR_W, word, later_word);
            let new_a = [d, second, mixed]
                .into_iter()
                .fold(choice_abc, |sum, addend| self.w3(ADD_W, sum, addend));
            let sum = [h, first, word]
                .into_iter()
                .fold(choice_efg, |sum, addend| self.w3(ADD_W, sum, addend));
            let new_e = self.xor_rotated_word(sum, sum, 9);
            let new_e = self.xor_rotated_word(new_e, sum, 17);
            (d, c, b, a) = (c, self.rotated_word(b, 9), a, new_a);
            (h, g, f, e) = (g, self.rotated_word(f, 19), e, new_e);
            constant = constant.rotate_left(1);
        }
        let [f, e, b, a] = [f, e, b, a].map(|word| self.piece(word));
        collect_lanes([(&f, 0), (&e, 0), (&b, 0), (&a, 0)])
    }

    /// Four rounds of the cipher or of its key schedule in each of up to four
    /// groups of 16 bytes. Lane `n` of an intermediate register belongs to group
    /// `n`.
    fn sm4_rounds(
        &mut self,
        state: &[Piece],
        keys: &[Piece],
        key_schedule: bool,
    ) -> Inline<Vec<Piece>> {
        let mut words = self.words_of_groups(state)?;
        let keys = self.words_of_groups(keys)?;
        for round in 0..4 {
            let mixed = (1..4).fold(keys[round], |mixed, distance| {
                self.eor(mixed, words[(round + distance) % 4])
            });
            let value = self.sm4_substitution(mixed);
            let amounts: &[u32] = if key_schedule {
                &[13, 23]
            } else {
                &[2, 10, 18, 24]
            };
            let sum = self.eor(words[round], value);
            words[round] = amounts
                .iter()
                .fold(sum, |sum, amount| self.xor_rotated(sum, value, *amount));
        }
        let words = words.map(|word| self.piece(word));
        Ok((0..state.len())
            .map(|group| {
                collect_lanes([
                    (&words[0], group),
                    (&words[1], group),
                    (&words[2], group),
                    (&words[3], group),
                ])
            })
            .collect())
    }

    /// Register `n` has word `n` of each group.
    fn words_of_groups(&mut self, groups: &[Piece]) -> Inline<[Id; 4]> {
        let group = |index: usize| groups.get(index).unwrap_or(&ANY_PIECE);
        let mut words = [0; 4];
        for (lane, word) in words.iter_mut().enumerate() {
            let piece = collect_lanes([
                (group(0), lane),
                (group(1), lane),
                (group(2), lane),
                (group(3), lane),
            ]);
            *word = self.register(&piece)?;
        }
        Ok(words)
    }

    /// The S-box of SM4 for each byte.
    fn sm4_substitution(&mut self, value: Id) -> Id {
        let rows = self.constant(UNSHIFTED_ROWS);
        let value = self.table(&[value], rows);
        let value = self.nibble_map(&INPUT, value);
        let zero = self.zero();
        let value = self.tied(AESE, value, &[zero]);
        self.nibble_map(&OUTPUT, value)
    }

    fn nibble_map(&mut self, [low, high]: &[[u8; 16]; 2], value: Id) -> Id {
        let mask = self.splat(1, 0x0f);
        let low_index = self.and(value, mask);
        let high_index = self.shr(USHR, 1, value, 4);
        let low = self.constant(*low);
        let high = self.constant(*high);
        let low = self.table(&[low], low_index);
        let high = self.table(&[high], high_index);
        self.eor(low, high)
    }
}
