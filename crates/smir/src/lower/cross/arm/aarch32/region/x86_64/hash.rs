//! Advanced SIMD instructions for SHA-1 and SHA-256.
//!
//! The rounds compute with the lowest words of XMM registers, and the other
//! words of the temporaries have no meaning. The state keeps the order of the
//! guest, so the code does without the SHA extension of the host, which
//! exchanges the words.

use super::super::vector::Crypto;
use super::Emitter;
use super::asm::{RAX, RCX, Reg, Rm, ShiftOp, mem};
use super::sse::{Packed, PackedShift};
use super::vector::{FIRST, OTHER, RESULT, SECOND, WORK};

/// The words a, b, c and d of the state, from the lowest one on.
const ABCD: Reg = 6;
/// The words e, f, g and h of SHA-256, or e of SHA-1 in the lowest word.
const EFGH: Reg = 7;
/// The scheduled words of four rounds with their constants.
const SCHEDULE: Reg = 8;
/// The word that a round adds up.
const SUM: Reg = 9;
const NEW_E: Reg = 10;
/// The operands of a function of three words.
const WORDS: [Reg; 3] = [11, 12, 13];

/// The selector of a shuffle that moves every word up by one place, and the
/// highest one to the lowest place.
const ROTATE_WORDS: u8 = 0b10_01_00_11;
/// Selectors of the halfwords of a blend.
const LOWEST_WORD: u8 = 0b0000_0011;
const SECOND_WORD: u8 = 0b0000_1100;

/// Combines three words bit by bit.
#[derive(Clone, Copy)]
enum Function {
    /// The bits of the second word where the first has ones, and of the third
    /// elsewhere.
    Choose,
    Parity,
    Majority,
}

/// The exclusive or of two rotations to the right and a third rotation or a
/// shift.
#[derive(Clone, Copy)]
struct Sigma {
    rotations: [u8; 2],
    last: u8,
    last_shifts: bool,
}

impl Sigma {
    const fn of_state(rotations: [u8; 3]) -> Self {
        let [first, second, last] = rotations;
        Sigma {
            rotations: [first, second],
            last,
            last_shifts: false,
        }
    }

    const fn of_schedule(rotations: [u8; 2], last: u8) -> Self {
        Sigma {
            rotations,
            last,
            last_shifts: true,
        }
    }
}

/// The functions of SHA-256 on words a and e, and on words of the schedule.
const SIGMA_A: Sigma = Sigma::of_state([2, 13, 22]);
const SIGMA_E: Sigma = Sigma::of_state([6, 11, 25]);
const SCHEDULE_SIGMA_0: Sigma = Sigma::of_schedule([7, 18], 3);
const SCHEDULE_SIGMA_1: Sigma = Sigma::of_schedule([17, 19], 10);

impl Emitter {
    /// Emits one of the instructions for hash functions.
    pub(super) fn hash(&mut self, op: Crypto, d: u8, n: u8, m: u8) {
        if op == Crypto::Sha1h {
            self.asm.mov(RAX, mem(RCX, u32::from(m) * 8));
            self.asm.shift_imm(ShiftOp::Rol, Rm::Reg(RAX), 30);
            // The move clears the other words.
            self.asm.movd_to_xmm(RESULT, Rm::Reg(RAX));
            self.store_vector(d, RESULT, true);
            return;
        }
        self.load_vector(SECOND, m, true);
        match op {
            Crypto::Sha1c => self.sha1_rounds(Function::Choose, d, n),
            Crypto::Sha1p => self.sha1_rounds(Function::Parity, d, n),
            Crypto::Sha1m => self.sha1_rounds(Function::Majority, d, n),
            Crypto::Sha256h => {
                self.sha256_rounds(d, n);
                self.asm.mov_xmm(RESULT, ABCD);
            }
            Crypto::Sha256h2 => {
                // The destination has the other half of the state.
                self.sha256_rounds(n, d);
                self.asm.mov_xmm(RESULT, EFGH);
            }
            Crypto::Sha1su0 => {
                self.load_vector(FIRST, d, true);
                self.load_vector(RESULT, n, true);
                self.asm.align_right(RESULT, FIRST, 8);
                self.asm.packed(Packed::Xor, RESULT, FIRST);
                self.asm.packed(Packed::Xor, RESULT, SECOND);
            }
            Crypto::Sha1su1 => {
                self.load_vector(FIRST, d, true);
                self.asm.packed_shift(PackedShift::RightBytes, SECOND, 4);
                self.asm.packed(Packed::Xor, FIRST, SECOND);
                self.rotate_words_left(RESULT, FIRST, 1);
                // The highest word also depends on the new lowest one.
                self.asm.mov_xmm(FIRST, RESULT);
                self.asm.packed_shift(PackedShift::LeftBytes, FIRST, 12);
                self.rotate_words_left(WORK, FIRST, 1);
                self.asm.packed(Packed::Xor, RESULT, WORK);
            }
            Crypto::Sha256su0 => {
                self.load_vector(FIRST, d, true);
                self.asm.align_right(SECOND, FIRST, 4);
                self.sigma(RESULT, SECOND, SCHEDULE_SIGMA_0);
                self.asm.packed(Packed::AddDwords, RESULT, FIRST);
            }
            Crypto::Sha256su1 => self.sha256_schedule(d, n),
            op => unreachable!("{op:?} does not belong to a hash function"),
        }
        self.store_vector(d, RESULT, true);
    }

    /// The second part of the schedule update, with the last operand in
    /// [`SECOND`].
    fn sha256_schedule(&mut self, d: u8, n: u8) {
        const UPPER_WORDS_TO_LOWER: u8 = 0b11_10_11_10;
        self.asm
            .shuffle_words_32(WORK, SECOND, UPPER_WORDS_TO_LOWER);
        self.sigma(RESULT, WORK, SCHEDULE_SIGMA_1);
        // Keep the lower two words.
        self.asm.movq_load(RESULT, Rm::Reg(RESULT));
        self.load_vector(FIRST, n, true);
        self.asm.align_right(SECOND, FIRST, 4);
        self.load_vector(FIRST, d, true);
        self.asm.packed(Packed::AddDwords, RESULT, FIRST);
        self.asm.packed(Packed::AddDwords, RESULT, SECOND);
        // The upper two depend on them.
        self.sigma(WORK, RESULT, SCHEDULE_SIGMA_1);
        self.asm.packed_shift(PackedShift::LeftBytes, WORK, 8);
        self.asm.packed(Packed::AddDwords, RESULT, WORK);
    }

    /// Four rounds of SHA-1 with the schedule in [`SECOND`].
    fn sha1_rounds(&mut self, function: Function, d: u8, n: u8) {
        self.load_vector(ABCD, d, true);
        self.load_vector(EFGH, n, false);
        self.lose_copies();
        self.asm.mov_xmm(SCHEDULE, SECOND);
        for round in 0..4 {
            self.function(SUM, function, ABCD, [1, 2, 3]);
            self.asm.packed(Packed::AddDwords, EFGH, SUM);
            self.rotate_words_left(SUM, ABCD, 5);
            self.asm.packed(Packed::AddDwords, EFGH, SUM);
            self.asm.shuffle_words_32(SUM, SCHEDULE, round);
            self.asm.packed(Packed::AddDwords, EFGH, SUM);

            self.rotate_words_left(SUM, ABCD, 30);
            self.asm.blend_words(ABCD, SUM, SECOND_WORD);
            self.asm.shuffle_words_32(SUM, ABCD, ROTATE_WORDS);
            self.asm.mov_xmm(ABCD, SUM);
            self.asm.blend_words(ABCD, EFGH, LOWEST_WORD);
            self.asm.mov_xmm(EFGH, SUM);
        }
        self.asm.mov_xmm(RESULT, ABCD);
    }

    /// Four rounds of SHA-256 with the schedule in [`SECOND`]. `abcd` and
    /// `efgh` are the registers with the halves of the state.
    fn sha256_rounds(&mut self, abcd: u8, efgh: u8) {
        const HIGHEST_WORD: u8 = 3;
        self.load_vector(ABCD, abcd, true);
        self.load_vector(EFGH, efgh, true);
        self.lose_copies();
        self.asm.mov_xmm(SCHEDULE, SECOND);
        for round in 0..4 {
            self.asm.shuffle_words_32(SUM, EFGH, HIGHEST_WORD);
            self.sigma(RESULT, EFGH, SIGMA_E);
            self.asm.packed(Packed::AddDwords, SUM, RESULT);
            self.function(RESULT, Function::Choose, EFGH, [0, 1, 2]);
            self.asm.packed(Packed::AddDwords, SUM, RESULT);
            self.asm.shuffle_words_32(RESULT, SCHEDULE, round);
            self.asm.packed(Packed::AddDwords, SUM, RESULT);
            self.asm.shuffle_words_32(NEW_E, ABCD, HIGHEST_WORD);
            self.asm.packed(Packed::AddDwords, NEW_E, SUM);
            self.sigma(RESULT, ABCD, SIGMA_A);
            self.asm.packed(Packed::AddDwords, SUM, RESULT);
            self.function(RESULT, Function::Majority, ABCD, [0, 1, 2]);
            self.asm.packed(Packed::AddDwords, SUM, RESULT);

            for (half, lowest) in [(ABCD, SUM), (EFGH, NEW_E)] {
                self.asm.shuffle_words_32(half, half, ROTATE_WORDS);
                self.asm.blend_words(half, lowest, LOWEST_WORD);
            }
        }
    }

    /// Combines three words of `state` in the lowest word of `target`.
    fn function(&mut self, target: Reg, function: Function, state: Reg, words: [u8; 3]) {
        for (register, word) in WORDS.into_iter().zip(words) {
            self.asm.shuffle_words_32(register, state, word);
        }
        let [x, y, z] = WORDS;
        match function {
            Function::Choose => {
                // ((y ^ z) & x) ^ z
                self.asm.packed(Packed::Xor, y, z);
                self.asm.packed(Packed::And, y, x);
                self.asm.packed(Packed::Xor, y, z);
            }
            Function::Parity => {
                self.asm.packed(Packed::Xor, y, z);
                self.asm.packed(Packed::Xor, y, x);
            }
            Function::Majority => {
                // ((x ^ y) & (z ^ y)) ^ y
                self.asm.packed(Packed::Xor, x, y);
                self.asm.packed(Packed::Xor, z, y);
                self.asm.packed(Packed::And, x, z);
                self.asm.packed(Packed::Xor, y, x);
            }
        }
        self.asm.mov_xmm(target, y);
    }

    /// Rotates each word of `source` left. Uses [`OTHER`].
    fn rotate_words_left(&mut self, target: Reg, source: Reg, distance: u8) {
        self.asm.mov_xmm(target, source);
        self.asm
            .packed_shift(PackedShift::LeftDwords, target, distance);
        self.asm.mov_xmm(OTHER, source);
        self.asm
            .packed_shift(PackedShift::RightDwords, OTHER, 32 - distance);
        self.asm.packed(Packed::Or, target, OTHER);
    }

    /// Applies `sigma` to each word of `source`. Uses [`OTHER`].
    fn sigma(&mut self, target: Reg, source: Reg, sigma: Sigma) {
        let Sigma {
            rotations: [first, second],
            last,
            last_shifts,
        } = sigma;
        self.asm.mov_xmm(target, source);
        self.asm
            .packed_shift(PackedShift::RightDwords, target, last);
        let shifts = [
            (PackedShift::RightDwords, first),
            (PackedShift::LeftDwords, 32 - first),
            (PackedShift::RightDwords, second),
            (PackedShift::LeftDwords, 32 - second),
            (PackedShift::LeftDwords, 32 - last),
        ];
        let count = if last_shifts { 4 } else { 5 };
        for &(shift, distance) in &shifts[..count] {
            self.asm.mov_xmm(OTHER, source);
            self.asm.packed_shift(shift, OTHER, distance);
            self.asm.packed(Packed::Xor, target, OTHER);
        }
    }
}
