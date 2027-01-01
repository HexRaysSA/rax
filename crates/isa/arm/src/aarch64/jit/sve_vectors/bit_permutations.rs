//! `BEXT`, `BDEP` and `BGRP`, which move the bits that a mask selects.
//!
//! An AArch64 host moves the bits of each byte by 1, by 2 and by 4 places, as in
//! sections 7-4 and 7-5 of Hacker's Delight (Warren, second edition). A bit has as
//! many places to move as the mask has zeros below it. `PMUL` finds the parity of that
//! number for all bits of a byte at once. Shifts by the number of selected bits then
//! join the results of the bytes of larger elements. An x86-64 host without BMI2 does
//! the same.
//!
//! BMI2 has `PEXT` and `PDEP`, for doublewords. They serve for smaller elements with a
//! second mask, which has the low bits of each element that belong to the selected
//! ones.

use super::builder::*;
#[cfg(target_arch = "x86_64")]
use rax_core::extensions::x86_64::Extensions;

const BYTES: u32 = 0;
const CNT: u32 = 0x4e20_5800;
const UADDLP: u32 = 0x6e20_2800;

/// What an instruction does with the bits, in the encoding of its opcode.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Permutation {
    /// The selected bits go to the low end.
    Extract,
    /// The low bits go to the selected places.
    Deposit,
    /// The selected bits go to the low end, and the others above them.
    Group,
}

impl Permutation {
    fn decode(opcode: u32) -> Option<Self> {
        match opcode {
            0 => Some(Self::Extract),
            1 => Some(Self::Deposit),
            2 => Some(Self::Group),
            _ => None,
        }
    }
}

impl Builder {
    /// `BEXT`, `BDEP` and `BGRP` for elements of `1 << size` bytes.
    pub(super) fn bit_permutation(&mut self, size: u32, opcode: u32) -> Option<()> {
        let permutation = Permutation::decode(opcode)?;
        #[cfg(target_arch = "x86_64")]
        if rax_core::extensions::x86_64::host().contains(Extensions::BMI2) {
            self.permute_doublewords(size, permutation);
            return Some(());
        }
        self.permute_bytes(size, permutation);
        Some(())
    }

    /// The numbers of bits in the elements of `mask` in `counts`: in bytes in the first
    /// register, in halfwords in the second one, and so on.
    fn count_bits(&mut self, mask: u32, counts: &[u32]) {
        self.two(CNT, counts[0], mask);
        for (size, pair) in counts.windows(2).enumerate() {
            self.two(UADDLP | (size as u32) << 22, pair[1], pair[0]);
        }
    }
}

/// Permutations of the bits of each byte.
mod bytes {
    use super::*;

    const PMUL: u32 = 0x6e20_9c00;
    const USHL: u32 = 0x6e20_4400;

    /// Registers for the bits that move, and for what finds them.
    struct Moves {
        ones: u32,
        zero: u32,
        scratch: u32,
        /// The places of the selected bits after each step.
        selected: u32,
        /// The places above bits that are not selected.
        others: u32,
        /// The bits of each byte that move by 1, by 2 and by 4 places.
        steps: [u32; 3],
        /// See [`Builder::count_bits`].
        counts: Vec<u32>,
    }

    impl Builder {
        pub(super) fn permute_bytes(&mut self, size: u32, permutation: Permutation) {
            let [zd, zn, zm] = [self.zd(), self.zn(), self.zm()];
            let groups = permutation == Permutation::Group;
            let levels = if groups { size + 1 } else { size };
            let mut moves = Moves {
                ones: self.constant(u128::MAX),
                zero: self.constant(0),
                scratch: self.temporary(),
                selected: self.temporary(),
                others: self.temporary(),
                steps: [0; 3].map(|_| self.temporary()),
                counts: (0..levels).map(|_| self.temporary()).collect(),
            };
            self.find_moves(zm, &moves);
            if permutation == Permutation::Deposit {
                let result = self.copied(zn);
                self.split_elements(size, result, &moves);
                self.deposit_in_bytes(result, zm, &moves);
                self.copy(zd, result);
                return;
            }

            let result = self.temporary();
            self.extract_from_bytes(result, zn, zm, &moves);
            self.join_elements(size, result, &moves);
            if groups {
                let selected = moves.counts.pop().unwrap_or(moves.scratch);
                let unselected = self.unary(NOT, zm);
                self.find_moves(unselected, &moves);
                let above = self.temporary();
                self.extract_from_bytes(above, zn, unselected, &moves);
                self.join_elements(size, above, &moves);
                // A shift by all bits of the element leaves none.
                self.three(USHL | size << 22, above, above, selected);
                self.three(ORR, result, result, above);
            }
            self.copy(zd, result);
        }

        /// Set `steps` and `counts` of `moves` for `mask`.
        fn find_moves(&mut self, mask: u32, moves: &Moves) {
            let &Moves {
                scratch,
                selected,
                others,
                ..
            } = moves;
            self.copy(selected, mask);
            self.two(NOT, others, mask);
            self.three(ADD, others, others, others);
            for (step, moving) in moves.steps.into_iter().enumerate() {
                // The product with 0xff is the parity of the bits up to each one.
                self.three(PMUL, moving, others, moves.ones);
                self.three(BIC, others, others, moving);
                self.three(AND, moving, moving, selected);
                self.three(EOR, selected, selected, moving);
                self.shift_right(USHR, BYTES, scratch, moving, 1 << step);
                self.three(ORR, selected, selected, scratch);
            }
            if !moves.counts.is_empty() {
                self.count_bits(mask, &moves.counts);
            }
        }

        /// Move the bits of each byte of `rn` that `mask` selects to its low end.
        fn extract_from_bytes(&mut self, rd: u32, rn: u32, mask: u32, moves: &Moves) {
            let scratch = moves.scratch;
            self.three(AND, rd, rn, mask);
            for (step, moving) in moves.steps.into_iter().enumerate() {
                self.three(AND, scratch, rd, moving);
                self.three(EOR, rd, rd, scratch);
                self.shift_right(USHR, BYTES, scratch, scratch, 1 << step);
                self.three(ORR, rd, rd, scratch);
            }
        }

        /// Move the low bits of each byte of the temporary `rd` to the places that
        /// `mask` selects.
        fn deposit_in_bytes(&mut self, rd: u32, mask: u32, moves: &Moves) {
            let scratch = moves.scratch;
            for (step, moving) in moves.steps.into_iter().enumerate().rev() {
                self.shift_left(SHL, BYTES, scratch, rd, 1 << step);
                self.three(BIT, rd, scratch, moving);
            }
            self.three(AND, rd, rd, mask);
        }

        /// Join the bits at the low ends of the bytes of the temporary `rd` at the low
        /// ends of its elements.
        fn join_elements(&mut self, size: u32, rd: u32, moves: &Moves) {
            let scratch = moves.scratch;
            for (half, &count) in (0..size).zip(&moves.counts) {
                let whole = half + 1;
                self.shift_right(USHR, whole, scratch, rd, 8 << half);
                self.three(USHL | whole << 22, scratch, scratch, count);
                self.three(TRN1 | half << 22, rd, rd, moves.zero);
                self.three(ORR, rd, rd, scratch);
            }
        }

        /// The reverse of [`Self::join_elements`]. The bytes may also have bits above
        /// those that belong to them.
        fn split_elements(&mut self, size: u32, rd: u32, moves: &Moves) {
            let scratch = moves.scratch;
            for (half, &count) in (0..size).zip(&moves.counts).rev() {
                self.two(NEG, scratch, count);
                self.three(USHL | (half + 1) << 22, scratch, rd, scratch);
                self.three(TRN1 | half << 22, rd, rd, scratch);
            }
        }
    }
}

/// `PEXT` and `PDEP`.
#[cfg(target_arch = "x86_64")]
mod doublewords {
    use super::*;
    use rax_smir::ir::ops::ArmStep;

    /// The size of the elements of `PEXT` and `PDEP`.
    const DOUBLEWORDS: u32 = 3;
    const UMAX: u32 = 0x6e20_6400;
    const UMIN: u32 = 0x6e20_6c00;
    /// `TBL` with a table of one register.
    const TBL: u32 = 0x4e00_0000;

    impl Builder {
        pub(super) fn permute_doublewords(&mut self, size: u32, permutation: Permutation) {
            let [zd, zn, zm] = [self.zd(), self.zn(), self.zm()];
            if size == DOUBLEWORDS && permutation != Permutation::Group {
                let deposits = permutation == Permutation::Deposit;
                return self.select_bits(zd, zn, zm, deposits);
            }
            let low = self.low_bits(size, zm);
            let result = self.temporary();
            let [from, to] = if permutation == Permutation::Deposit {
                [low, zm]
            } else {
                [zm, low]
            };
            self.select_bits(result, zn, from, false);
            self.select_bits(result, result, to, true);
            if permutation == Permutation::Group {
                let [from, to] = [zm, low].map(|mask| self.unary(NOT, mask));
                self.select_bits(from, zn, from, false);
                self.select_bits(from, from, to, true);
                self.three(ORR, result, result, from);
            }
            self.copy(zd, result);
        }

        fn select_bits(&mut self, rd: u32, rn: u32, mask: u32, deposits: bool) {
            self.reads(rn);
            self.reads(mask);
            self.writes(rd);
            self.step(ArmStep::SelectBits {
                vector: rd as u8,
                source: rn as u8,
                mask: mask as u8,
                deposits,
            });
        }

        /// As many low bits of each element as `mask` has in it.
        fn low_bits(&mut self, size: u32, mask: u32) -> u32 {
            let counts: Vec<u32> = (0..=size).map(|_| self.temporary()).collect();
            self.count_bits(mask, &counts);
            let bits = counts[size as usize];
            let bytes = 1 << size;
            if size != BYTES {
                // Every byte gets the bits that the ones below it do not have.
                let first = self.constant(elements(BYTES, |byte| u64::from(byte & !(bytes - 1))));
                let below = self.constant(elements(BYTES, |byte| u64::from(8 * (byte % bytes))));
                let most = self.constant(splat(BYTES, 8));
                self.three(TBL, bits, bits, first);
                // UQSUB would set QC.
                self.three(UMAX, bits, bits, below);
                self.three(SUB, bits, bits, below);
                self.three(UMIN, bits, bits, most);
            }
            let low = self.constant(elements(BYTES, |bits| (1 << bits.min(8)) - 1));
            self.three(TBL, low, low, bits);
            low
        }
    }
}
