//! Rounds of the block cipher SM4.
//!
//! Few x86-64 hosts have instructions for them, and the S-box of SM4 is not that of
//! AES. Each byte of a word selects an entry of a table that has the substitute after
//! the linear function, so a round takes four loads. The state is in the frame, where
//! each round replaces the oldest word.

use rax_model_arm::aarch64::block_cipher::Sm4Rounds;

use crate::ir::types::{OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::asm::X0;
use super::hash_rounds::{RESULTS, XOR};
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

/// Rounds of one instruction, and words of the state.
const ROUNDS: usize = 4;
/// Offset of the round keys in the frame block, after the state.
const KEYS: i32 = 16;

impl Aarch64X86_64Lowerer {
    /// Set `X2` to the words of `state` after four rounds with the words of `keys`.
    pub(super) fn emit_block_cipher_rounds(
        &mut self,
        rounds: Sm4Rounds,
        state: VReg,
        keys: VReg,
    ) -> Result<(), LowerError> {
        let block = Self::frame_mem(self.call_block());
        for (vreg, offset) in [(state, 0), (keys, KEYS)] {
            let source = self.read_vector(vreg, X0)?;
            self.store_vector128(block.offset(offset), source);
        }
        let table: Vec<u8> = (0..=u8::MAX)
            .flat_map(|byte| rounds.contribution(byte).to_le_bytes())
            .collect();
        self.load_table_address(ADDR, &table);

        let word_at = |number: usize| block.offset(4 * (number % ROUNDS) as i32);
        let newest = ACC;
        let sum = RHS;
        self.load_word(newest, word_at(ROUNDS - 1));
        for round in 0..ROUNDS {
            self.emit_word_operand(XOR, newest, word_at(round + 1));
            self.emit_word_operand(XOR, newest, word_at(round + 2));
            self.emit_word_operand(XOR, newest, block.offset(KEYS + 4 * round as i32));
            self.emit_contributions(sum, newest);
            self.emit_word_operand(XOR, sum, word_at(round));
            self.store_word(word_at(round), sum);
            self.asm().emit_mov_rr(newest, sum, OpWidth::W32);
            // The first round computes the lowest word of the result.
            self.gpr32_to_vector(RESULTS[ROUNDS - 1 - round], newest);
        }
        self.join_results();
        Ok(())
    }

    /// Set `sum` to what the four bytes of `word` contribute, with the table at `ADDR`.
    /// Changes `word`, `HI` and `B0`.
    fn emit_contributions(&mut self, sum: PhysReg, word: PhysReg) {
        let (index, entry) = (HI, B0);
        for position in 0..4 {
            let dst = if position == 0 { sum } else { entry };
            let mut asm = self.asm();
            asm.emit_movzx(index, word, OpWidth::W8, OpWidth::W32);
            asm.emit_mov_rm_sib(dst, Some(ADDR), index, 4, 0, OpWidth::W32);
            if position > 0 {
                asm.emit_rol_ri(entry, 8 * position, OpWidth::W32);
                asm.emit_xor_rr(sum, entry, OpWidth::W32);
            }
            if position < 3 {
                asm.emit_shr_ri(word, 8, OpWidth::W32);
            }
        }
    }
}
