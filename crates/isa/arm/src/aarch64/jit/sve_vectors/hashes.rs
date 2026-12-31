//! The instructions of SM3 and SM4, which most hosts lack. The S-box of SM4 is that
//! of AES between two affine maps.

use super::builder::*;
use super::*;

/// The size of the elements, words, as in the fields of the instructions.
const WORDS: u32 = 2;
const BYTES: u32 = 0;
const ADD_WORDS: u32 = ADD | WORDS << 22;

/// `SRI`, which keeps the bits above the shifted value.
const SRI: u32 = 0x6f00_4400;
/// `TBL` of 16 bytes with a table of one register.
const TBL: u32 = 0x4e00_0000;
/// `REV32` of halfwords, which rotates words by 16 bits.
const REV32_HALVES: u32 = 0x6e60_0800;
/// `AESE`. A register of four equal words does not depend on its rotation of rows.
const AESE: u32 = 0x4e28_4800;

/// The affine map before the S-box of AES, for the lower and the upper half of a
/// byte. The results are to be combined with XOR.
///
/// The S-box of SM4 is `A * inverse(A * x + C) + C` in the field of the polynomial
/// 0x1f5, and that of AES is `M * inverse(y) + 0x63` in the field of 0x11b. The
/// isomorphism of the fields that maps 2 to 0x23 is linear, so it is a part of the
/// affine maps.
const BEFORE_AES: [u128; 2] = [
    0x9814_a824_1d91_2da1_078b_37bb_820e_b23e,
    0x3fe3_11cd_fa26_d408_37eb_19c5_f22e_dc00,
];
/// The affine map after the S-box of AES.
const AFTER_AES: [u128; 2] = [
    0x47ff_8d35_79c1_b30b_2098_ea52_1ea6_d46c,
    0xed0d_bd5d_7090_20c0_2dcd_7d9d_b050_e000,
];
/// Rotates words by 8 bits to the left.
const ROTATED_BY_8: u128 = 0x0e0d_0c0f_0a09_080b_0605_0407_0201_0003;

/// The operation for the instruction `word` of SM3 or SM4 in the encoding of Advanced
/// SIMD.
pub(in super::super) fn hash_operation(word: u32) -> Option<OpKind> {
    let mut builder = Builder::new(word);
    let [vd, vn, vm] = [builder.zd(), builder.zn(), builder.zm()];
    match word & 0xffe0_fc00 {
        0xce60_c000 => builder.first_message_words(),
        0xce60_c400 => builder.last_message_words(),
        0xce60_c800 => builder.block_cipher_rounds(vn, vm, false),
        0xcec0_8400 if vm == 0 => builder.block_cipher_rounds(vd, vn, true),
        _ => match word & 0xffe0_c000 {
            0xce40_0000 | 0xce40_4000 => builder.hash_sum(),
            0xce40_8000 => builder.hash_round(),
            _ => return None,
        },
    }
    sequence_operation(builder)
}

impl Builder {
    /// The words of `rn`, rotated to the left.
    fn rotated(&mut self, rn: u32, amount: u32) -> u32 {
        let result = self.temporary();
        self.shift_left(SHL, WORDS, result, rn, amount);
        self.shift_right(SRI, WORDS, result, rn, 32 - amount);
        result
    }

    /// `rn ^ rol(rn, first) ^ rol(rn, second)` of each word.
    fn mixed(&mut self, rn: u32, [first, second]: [u32; 2]) -> u32 {
        let result = self.rotated(rn, first);
        let other = self.rotated(rn, second);
        self.three(EOR, result, result, rn);
        self.three(EOR, result, result, other);
        result
    }

    /// `P1(rol(rn[0], 15))` in the last word and zeros in the others. `P1` is the
    /// permutation of the message words.
    fn last_permuted(&mut self, rn: u32) -> u32 {
        let zero = self.constant(0);
        let last = self.temporary();
        self.extract(last, zero, rn, 4);
        let rotated = self.rotated(last, 15);
        self.mixed(rotated, [15, 23])
    }

    /// `SM3PARTW1`. The last of its words depends on the first.
    fn first_message_words(&mut self) {
        let [vd, vn, vm] = [self.zd(), self.zn(), self.zm()];
        let zero = self.constant(0);
        let next = self.temporary();
        self.extract(next, vm, zero, 4);
        let sum = self.rotated(next, 15);
        self.three(EOR, sum, sum, vd);
        self.three(EOR, sum, sum, vn);
        let result = self.mixed(sum, [15, 23]);
        // `P1` is linear, so the first word may enter the last one after it.
        let last = self.last_permuted(result);
        self.three(EOR, vd, result, last);
    }

    /// `SM3PARTW2`.
    fn last_message_words(&mut self) {
        let [vd, vn, vm] = [self.zd(), self.zn(), self.zm()];
        let sum = self.rotated(vm, 7);
        self.three(EOR, sum, sum, vn);
        let last = self.last_permuted(sum);
        self.three(EOR, sum, sum, vd);
        self.three(EOR, vd, sum, last);
    }

    /// `SM3SS1`: `rol(rol(Vn, 12) + Vm + Va, 7)` in the last word.
    fn hash_sum(&mut self) {
        let [vd, vn, vm, va] = [self.zd(), self.zn(), self.zm(), self.field(10, 5)];
        let sum = self.rotated(vn, 12);
        self.three(ADD_WORDS, sum, sum, vm);
        self.three(ADD_WORDS, sum, sum, va);
        let result = self.rotated(sum, 7);
        self.constant_in(vd, 0);
        self.insert(WORDS, vd, 3, result, 3);
    }

    /// `SM3TT1A`, `SM3TT1B`, `SM3TT2A` and `SM3TT2B`. The last word of each
    /// temporary is what counts.
    fn hash_round(&mut self) {
        let [vd, vn, vm] = [self.zd(), self.zn(), self.zm()];
        let is_second_half = self.field(11, 1) != 0;
        let is_parity = self.field(10, 1) == 0;
        // The first, the second and the third word.
        let [first, second, third] = [4, 8, 12].map(|offset| {
            let rotated = self.temporary();
            self.extract(rotated, vd, vd, offset);
            rotated
        });
        let function = self.binary(EOR, vd, third);
        if is_parity {
            self.three(EOR, function, function, second);
        } else if is_second_half {
            // The last word chooses between the third and the second one.
            self.copy(function, vd);
            self.three(BSL, function, third, second);
        } else {
            // The majority: the second word decides where the others differ.
            self.three(BSL, function, second, vd);
        }
        let sum = self.duplicate(WORDS, vm, self.field(12, 2));
        self.three(ADD_WORDS, sum, sum, first);
        self.three(ADD_WORDS, sum, sum, function);
        if is_second_half {
            self.three(ADD_WORDS, sum, sum, vn);
        } else {
            let rotated = self.rotated(vd, 12);
            self.three(EOR, rotated, rotated, vn);
            self.three(ADD_WORDS, sum, sum, rotated);
        }
        let (result, amount) = if is_second_half {
            (self.mixed(sum, [9, 17]), 19)
        } else {
            (sum, 9)
        };
        let rotated = self.rotated(vd, amount);
        self.insert(WORDS, first, 1, rotated, 2);
        self.insert(WORDS, first, 3, result, 3);
        self.copy(vd, first);
    }

    /// Four rounds of SM4 on the words of `state` with those of `keys`. All
    /// words are in all elements of their registers.
    fn block_cipher_rounds(&mut self, state: u32, keys: u32, encrypts: bool) {
        const ZIP1_DOUBLEWORDS: u32 = ZIP1 | 3 << 22;
        const ZIP1_WORDS: u32 = ZIP1 | WORDS << 22;

        let low_halves = self.constant(splat(BYTES, 0x0f));
        let before = BEFORE_AES.map(|table| self.constant(table));
        let after = AFTER_AES.map(|table| self.constant(table));
        let by_8 = encrypts.then(|| self.constant(ROTATED_BY_8));
        let scratch = [self.temporary(), self.temporary()];

        let mut words = [0, 1, 2, 3].map(|index| self.duplicate(WORDS, state, index));
        for round in 0..4 {
            // The word of the last round comes last, as everything waits for it.
            let [oldest, second, third, newest] =
                [0, 1, 2, 3].map(|index| words[(round + index) % 4]);
            let sum = self.duplicate(WORDS, keys, round as u32);
            for word in [second, third, newest] {
                self.three(EOR, sum, sum, word);
            }
            let [low, high] = scratch;
            self.look_up_halves([low, high], low_halves, before, sum);
            // AESE combines its operands with XOR.
            self.reads(low);
            self.two(AESE, low, high);
            self.look_up_halves([sum, high], low_halves, after, low);
            self.three(EOR, sum, sum, high);
            self.three(EOR, oldest, oldest, sum);
            if let Some(by_8) = by_8 {
                // sum ^ rol(sum, 2) ^ rol(sum, 10) ^ rol(sum, 18) ^ rol(sum, 24)
                self.three(TBL, high, sum, by_8);
                self.two(REV32_HALVES, low, high);
                self.three(EOR, oldest, oldest, low);
                self.two(REV32_HALVES, low, sum);
                self.three(EOR, sum, sum, high);
                self.three(EOR, sum, sum, low);
                self.exclusive_or_rotated(oldest, sum, 2, low);
            } else {
                self.exclusive_or_rotated(oldest, sum, 13, low);
                self.exclusive_or_rotated(oldest, sum, 23, low);
            }
        }
        let [first, second, third, last] = words;
        self.three(ZIP1_WORDS, first, first, second);
        self.three(ZIP1_WORDS, third, third, last);
        let zd = self.zd();
        self.three(ZIP1_DOUBLEWORDS, zd, first, third);
    }

    /// `rd ^= rol(rn, amount)` with a temporary `scratch`.
    fn exclusive_or_rotated(&mut self, rd: u32, rn: u32, amount: u32, scratch: u32) {
        self.shift_left(SHL, WORDS, scratch, rn, amount);
        self.shift_right(SRI, WORDS, scratch, rn, 32 - amount);
        self.three(EOR, rd, rd, scratch);
    }

    /// Look up the lower halves of the bytes of `rn` in the first of the `tables`, and
    /// the upper halves in the second one.
    fn look_up_halves(
        &mut self,
        [low, high]: [u32; 2],
        low_halves: u32,
        tables: [u32; 2],
        rn: u32,
    ) {
        self.shift_right(USHR, BYTES, high, rn, 4);
        self.three(AND, low, rn, low_halves);
        self.three(TBL, high, tables[1], high);
        self.three(TBL, low, tables[0], low);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::crypto::aes_sub_bytes;
    use rax_model_arm::aarch64::block_cipher::sm4_substitute;

    #[test]
    fn the_maps_around_the_box_of_aes_give_that_of_sm4() {
        let map = |[low, high]: [u128; 2], byte: u8| {
            let [low, high] = [low, high].map(u128::to_le_bytes);
            low[usize::from(byte & 15)] ^ high[usize::from(byte >> 4)]
        };
        for byte in 0..=255 {
            let substituted = aes_sub_bytes(map(BEFORE_AES, byte).into(), false) as u8;
            let result = map(AFTER_AES, substituted);
            assert_eq!(result, sm4_substitute(byte), "{byte:#04x}");
        }
    }

    #[test]
    fn other_instructions_have_no_sequence() {
        for word in [
            0xce43_c041, // unallocated
            0xce63_8c41, // rax1 v1.2d, v2.2d, v3.2d
            0xce63_cc41, // unallocated
            0xcec1_8441, // unallocated
            0xcec0_8041, // sha512su0 v1.2d, v2.2d
            0xce23_1041, // bcax v1.16b, v2.16b, v3.16b, v4.16b
            0x5e03_4041, // sha256h q1, q2, v3.4s
        ] {
            assert!(hash_operation(word).is_none(), "{word:#010x}");
        }
    }
}
