//! Rounds of SHA-1 and SHA-256 on a host without the SHA extensions.
//!
//! The state and the scheduled words are in the frame, and only the words that
//! nearly every step needs are in registers. A round does not move the other words.
//! It replaces the one that it no longer needs, and the next round has other names
//! for all of them, as in an unrolled loop.

use crate::ir::ops::X86AluEncoding;
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::asm::{Mem, PUNPCKLDQ, PUNPCKLQDQ, X0, X1, X2, X3, X4};
use super::encoded_crypto::Sha1Function;
use super::encoded_instruction::Word;
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

// Opcodes for `emit_alu_mem_disp`.
const ADD: u8 = 0x00;
const AND: u8 = 0x20;
pub(super) const XOR: u8 = 0x30;

// Words of the state at the begin of a round. SHA-1 has the first five.
const A: i32 = 0;
const B: i32 = 1;
const C: i32 = 2;
const D: i32 = 3;
const E: i32 = 4;
const F: i32 = 5;
const G: i32 = 6;
const H: i32 = 7;

/// Rounds of one instruction.
const ROUNDS: i32 = 4;
/// Offset of the scheduled words in the frame block, after the state.
const SCHEDULE: i32 = 32;

/// Vector registers for the four words of the result in the order in which the
/// rounds of a hash produce them, which is the reverse of their order in the result.
pub(super) const RESULTS: [PhysReg; 4] = [X1, X3, X4, X2];

/// The state of a hash in the frame.
#[derive(Clone, Copy)]
struct State {
    block: Mem,
    /// Words of the state.
    words: i32,
}

impl State {
    /// Where word `number` of the state is at the begin of `round`.
    fn word(self, number: i32, round: i32) -> Mem {
        self.block
            .offset(4 * (number - round).rem_euclid(self.words))
    }

    fn scheduled(self, round: i32) -> Mem {
        self.block.offset(SCHEDULE + 4 * round)
    }
}

impl Aarch64X86_64Lowerer {
    /// `register = register op [mem]` for words.
    pub(super) fn emit_word_operand(&mut self, opcode: u8, register: PhysReg, mem: Mem) {
        self.asm().emit_alu_mem_disp(
            opcode,
            register,
            mem.base,
            mem.disp,
            DispSize::Auto,
            OpWidth::W32,
            X86AluEncoding::RegRm,
        );
    }

    pub(super) fn load_word(&mut self, register: PhysReg, mem: Mem) {
        self.asm()
            .emit_mov_rm(register, mem.base, mem.disp, OpWidth::W32);
    }

    pub(super) fn store_word(&mut self, mem: Mem, register: PhysReg) {
        self.asm()
            .emit_mov_mr(mem.base, mem.disp, register, OpWidth::W32);
    }

    /// Set `dst` to the bits of `[f]` where `e` is set, and to those of `[g]`
    /// elsewhere.
    fn emit_choose_words(&mut self, dst: PhysReg, e: PhysReg, [f, g]: [Mem; 2]) {
        self.load_word(dst, f);
        self.emit_word_operand(XOR, dst, g);
        self.asm().emit_and_rr(dst, e, OpWidth::W32);
        self.emit_word_operand(XOR, dst, g);
    }

    /// Set `dst` to the bits that most of `[first]`, `[second]` and `b` have. Uses
    /// `scratch`.
    fn emit_majority_of_words(
        &mut self,
        dst: PhysReg,
        b: PhysReg,
        [first, second]: [Mem; 2],
        scratch: PhysReg,
    ) {
        self.asm().emit_mov_rr(dst, b, OpWidth::W32);
        self.emit_word_operand(AND, dst, first);
        self.asm().emit_mov_rr(scratch, b, OpWidth::W32);
        self.emit_word_operand(XOR, scratch, first);
        self.emit_word_operand(AND, scratch, second);
        // Both numbers have no bit in common.
        self.asm().emit_add_rr(dst, scratch, OpWidth::W32);
    }

    /// Set `X2` to the words in [`RESULTS`].
    pub(super) fn join_results(&mut self) {
        let [first, second, third, fourth] = RESULTS;
        self.sse(PUNPCKLDQ, second, first);
        self.sse(PUNPCKLDQ, fourth, third);
        self.sse(PUNPCKLQDQ, fourth, second);
        debug_assert_eq!(fourth, X2);
    }

    /// Set `X2` to the words A to D after four rounds, or to E to H if `second`.
    pub(super) fn emit_scalar_sha256_rounds(
        &mut self,
        word: Word,
        second: bool,
    ) -> Result<(), LowerError> {
        const UPPER_ROTATIONS: [u8; 3] = [22 - 13, 13 - 2, 2];
        const LOWER_ROTATIONS: [u8; 3] = [25 - 11, 11 - 6, 6];

        // `SHA256H2` names the two halves of the state in the other order.
        let [a_to_d, e_to_h] = if second {
            [word.vn(), word.vd()]
        } else {
            [word.vd(), word.vn()]
        };
        let block = Self::frame_mem(self.call_block());
        let state = State { block, words: 8 };
        for (vreg, offset) in [(a_to_d, 0), (e_to_h, 16), (word.vm(), SCHEDULE)] {
            let source = self.read_vector(vreg, X0)?;
            self.store_vector128(block.offset(offset), source);
        }

        let (mut a, mut sum) = (ADDR, ACC);
        let (e, term, scratch) = (HI, RHS, B0);
        if !second {
            self.load_word(a, state.word(A, 0));
        }
        self.load_word(e, state.word(E, 0));
        for round in 0..ROUNDS {
            let is_last = round == ROUNDS - 1;
            let at = |number| state.word(number, round);
            self.emit_rotation_sum(OpWidth::W32, sum, e, LOWER_ROTATIONS);
            self.emit_choose_words(term, e, [at(F), at(G)]);
            self.asm().emit_add_rr(sum, term, OpWidth::W32);
            self.emit_word_operand(ADD, sum, at(H));
            self.emit_word_operand(ADD, sum, state.scheduled(round));

            // The next E takes the place of D, and the next A that of H. The words E
            // to H of the result do not depend on A to D of these rounds.
            if second || !is_last {
                self.load_word(e, at(D));
                self.asm().emit_add_rr(e, sum, OpWidth::W32);
            }
            if !is_last {
                self.store_word(at(D), e);
            }
            if !second {
                self.emit_rotation_sum(OpWidth::W32, term, a, UPPER_ROTATIONS);
                self.asm().emit_add_rr(sum, term, OpWidth::W32);
                self.emit_majority_of_words(term, a, [at(B), at(C)], scratch);
                self.asm().emit_add_rr(sum, term, OpWidth::W32);
                if !is_last {
                    self.store_word(at(H), sum);
                }
                std::mem::swap(&mut a, &mut sum);
            }
            let result = if second { e } else { a };
            self.gpr32_to_vector(RESULTS[round as usize], result);
        }
        self.join_results();
        Ok(())
    }

    /// Set `X2` to the words A to D after four rounds.
    pub(super) fn emit_scalar_sha1_rounds(
        &mut self,
        word: Word,
        function: Sha1Function,
    ) -> Result<(), LowerError> {
        let block = Self::frame_mem(self.call_block());
        let state = State { block, words: 5 };
        // E is the first word of Vn. The scheduled words include the constant.
        for (vreg, offset) in [(word.vd(), 0), (word.vn(), 16), (word.vm(), SCHEDULE)] {
            let source = self.read_vector(vreg, X0)?;
            self.store_vector128(block.offset(offset), source);
        }

        let (mut a, mut b, mut sum) = (ADDR, HI, ACC);
        let (term, scratch) = (RHS, B0);
        self.load_word(a, state.word(A, 0));
        self.load_word(b, state.word(B, 0));
        for round in 0..ROUNDS {
            let at = |number| state.word(number, round);
            match function {
                Sha1Function::Choose => self.emit_choose_words(term, b, [at(C), at(D)]),
                Sha1Function::Parity => {
                    self.load_word(term, at(C));
                    self.emit_word_operand(XOR, term, at(D));
                    self.asm().emit_xor_rr(term, b, OpWidth::W32);
                }
                Sha1Function::Majority => {
                    self.emit_majority_of_words(term, b, [at(C), at(D)], scratch);
                }
            }
            let mut asm = self.asm();
            asm.emit_mov_rr(sum, a, OpWidth::W32);
            asm.emit_rol_ri(sum, 5, OpWidth::W32);
            asm.emit_add_rr(sum, term, OpWidth::W32);
            self.emit_word_operand(ADD, sum, at(E));
            self.emit_word_operand(ADD, sum, state.scheduled(round));

            // B becomes C, and is C or D of the result after the last two rounds.
            self.asm().emit_rol_ri(b, 30, OpWidth::W32);
            match round {
                2 => {
                    self.gpr32_to_vector(RESULTS[0], b);
                    self.store_word(at(B), b);
                }
                3 => self.gpr32_to_vector(RESULTS[1], b),
                _ => self.store_word(at(B), b),
            }
            (a, b, sum) = (sum, a, b);
        }
        self.gpr32_to_vector(RESULTS[2], b);
        self.gpr32_to_vector(RESULTS[3], a);
        self.join_results();
        Ok(())
    }
}
