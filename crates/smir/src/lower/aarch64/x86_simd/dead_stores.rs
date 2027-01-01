//! Stores of vector registers that a later store replaces.
//!
//! Every instruction writes the parts of its results whose place is the state, for
//! example bits 255:128 of a YMM register. A program that computes in one register
//! replaces them right away. If straight code stores to the same word of the state
//! again and nothing reads it in between, the first store is not needed.
//!
//! This looks at the words of the finished code. A branch, an exception, or an access
//! through another base register could lead to a reader, so none may be between the two
//! stores. Code from elsewhere may join behind the first one, because it runs into the
//! second one as well.

use std::ops::Range;

use super::super::{A64_STATE_REG, Aarch64Lowerer};

/// What an instruction means for the stores in front of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Effect {
    /// `STR Qt, [X28, #offset]`, with the offset in units of 16 bytes.
    Store(u32),
    /// `LDR Qt, [X28, #offset]`.
    Load(u32),
    /// It could read any word of the state.
    Unknown,
    None,
}

fn effect(word: u32) -> Effect {
    const X28: u32 = A64_STATE_REG as u32;
    // STR and LDR with an unsigned offset and a register of 128 bits.
    let base_and_offset = (word >> 5 & 31, word >> 10 & 0xFFF);
    match (word >> 22, base_and_offset) {
        (0b00_1111_0110, (X28, offset)) => return Effect::Store(offset),
        (0b00_1111_0111, (X28, offset)) => return Effect::Load(offset),
        _ => {}
    }
    // The main groups of A64 instructions: those that compute, the others.
    match word >> 25 & 0xF {
        0b1000 | 0b1001 | 0b0101 | 0b1101 | 0b0111 | 0b1111 => Effect::None,
        _ => Effect::Unknown,
    }
}

impl Aarch64Lowerer {
    /// Replace the stores without a reader in `range` of the code by NOP. Branches
    /// there may still lack their distances. O(N * S) for `N` instructions and the
    /// `S` words of the state that straight code stores.
    pub(in super::super) fn drop_replaced_vector_stores(&mut self, range: Range<usize>) {
        const NOP: u32 = 0xD503_201F;
        let mut replaced: Vec<u32> = Vec::new();
        for position in range.step_by(4).rev() {
            let bytes = &self.code.as_slice()[position..position + 4];
            let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            match effect(word) {
                Effect::Store(offset) if replaced.contains(&offset) => {
                    self.code.patch_i32(position, NOP as i32);
                }
                Effect::Store(offset) => replaced.push(offset),
                Effect::Load(offset) => replaced.retain(|&other| other != offset),
                Effect::Unknown => replaced.clear(),
                Effect::None => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STORE: u32 = 0x3D81_8781; // str q1, [x28, #0x610]
    const NOP: u32 = 0xD503_201F;

    /// The code behind the pass.
    fn after(words: &[u32]) -> Vec<u32> {
        let mut lowerer = Aarch64Lowerer::new();
        for word in words {
            lowerer.emit(*word);
        }
        lowerer.drop_replaced_vector_stores(0..words.len() * 4);
        let words = lowerer.code.as_slice().chunks_exact(4);
        words
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn a_store_goes_if_straight_code_replaces_it() {
        for (between, is_dead, text) in [
            (0x4E21_D442, true, "fadd v2.4s, v2.4s, v1.4s"),
            (0x9100_4021, true, "add x1, x1, #0x10"),
            (0x3D81_8B82, true, "str q2, [x28, #0x620]"),
            (0x3DC1_8B82, true, "ldr q2, [x28, #0x620]"),
            (0x3DC1_8782, false, "ldr q2, [x28, #0x610]"),
            (0xAD70_0782, false, "ldp q2, q1, [x28, #-0x200]"),
            (0xFD43_0B82, false, "ldr d2, [x28, #0x610]"),
            (0xF943_0B82, false, "ldr x2, [x28, #0x610]"),
            (0x3DC0_03C2, false, "ldr q2, [x30]"),
            (0x3D80_03C2, false, "str q2, [x30]"),
            (0xB400_0083, false, "cbz x3"),
            (0x5400_0080, false, "b.eq"),
            (0x9400_0010, false, "bl"),
            (0xD63F_0220, false, "blr x17"),
            (0xD420_0000, false, "brk #0"),
            (0xD50B_4400, false, "msr fpcr, x0"),
        ] {
            let first = if is_dead { NOP } else { STORE };
            assert_eq!(
                after(&[STORE, between, STORE]),
                [first, between, STORE],
                "{text}"
            );
        }
    }

    #[test]
    fn only_the_last_store_of_a_word_stays() {
        let other = 0x3D81_8B82; // str q2, [x28, #0x620]
        let branch = 0x5400_0080; // b.eq
        assert_eq!(
            after(&[STORE, other, STORE, other, STORE, branch, STORE]),
            [NOP, NOP, NOP, other, STORE, branch, STORE]
        );
    }
}
