//! Saturation of 64-bit elements, for which the host has no instructions.

use super::Emitter;
use super::asm::Reg;
use super::sse::{Packed, PackedShift};
use super::vector::{
    ADD, EQUAL, FIRST, MASK, Narrowing, OTHER, RESULT, SECOND, SUB, WORK, repeat, sized,
};

const QUADWORD: u8 = 3;

impl Emitter {
    /// Sets each element of 32 bits, or of 64 bits for a `size` of 3, to
    /// copies of its sign.
    pub(super) fn sign_mask(&mut self, xmm: Reg, value: Reg, size: u8) {
        self.asm.mov_xmm(xmm, value);
        self.asm
            .packed_shift(PackedShift::RightSignedDwords, xmm, 31);
        if size == QUADWORD {
            self.asm.shuffle_words_32(xmm, xmm, 0b11_11_01_01);
        }
    }

    /// Replaces the elements of [`RESULT`] that are marked in [`WORK`] by
    /// those of [`OTHER`] and sets QC if there is one.
    pub(super) fn replace_saturated(&mut self) {
        self.saturated_if_any(WORK);
        self.asm.packed(Packed::And, OTHER, WORK);
        self.asm.packed(Packed::AndNot, WORK, RESULT);
        self.asm.packed(Packed::Or, WORK, OTHER);
        self.asm.mov_xmm(RESULT, WORK);
    }

    /// The saturated sums or differences of [`FIRST`] and [`SECOND`].
    pub(super) fn saturating_quadwords(&mut self, signed: bool, subtract: bool) {
        let table = if subtract { SUB } else { ADD };
        self.combine(sized(table, QUADWORD));
        // The most significant bit of WORK tells whether an element is out
        // of range.
        self.asm.mov_xmm(WORK, FIRST);
        match (signed, subtract) {
            (true, false) => {
                // The operands have one sign and the sum has the other.
                self.asm.packed(Packed::Xor, WORK, RESULT);
                self.asm.mov_xmm(OTHER, SECOND);
                self.asm.packed(Packed::Xor, OTHER, RESULT);
                self.asm.packed(Packed::And, WORK, OTHER);
            }
            (true, true) => {
                // The signs of the operands differ and the difference has
                // that of the second.
                self.asm.packed(Packed::Xor, WORK, RESULT);
                self.asm.mov_xmm(OTHER, FIRST);
                self.asm.packed(Packed::Xor, OTHER, SECOND);
                self.asm.packed(Packed::And, WORK, OTHER);
            }
            (false, false) => {
                // The carry: both operands have the bit, or one has it and
                // the sum has not.
                self.asm.packed(Packed::Or, WORK, SECOND);
                self.asm.mov_xmm(OTHER, RESULT);
                self.asm.packed(Packed::AndNot, OTHER, WORK);
                self.asm.mov_xmm(WORK, FIRST);
                self.asm.packed(Packed::And, WORK, SECOND);
                self.asm.packed(Packed::Or, WORK, OTHER);
            }
            (false, true) => {
                // The borrow: only the second operand has the bit, or both
                // agree and the difference has it.
                self.asm.packed(Packed::AndNot, WORK, SECOND);
                self.asm.mov_xmm(OTHER, FIRST);
                self.asm.packed(Packed::Xor, OTHER, SECOND);
                self.asm.packed(Packed::AndNot, OTHER, RESULT);
                self.asm.packed(Packed::Or, WORK, OTHER);
            }
        }
        self.sign_mask(WORK, WORK, QUADWORD);
        match (signed, subtract) {
            (true, _) => {
                // The limit with the sign of the first operand.
                self.sign_mask(OTHER, FIRST, QUADWORD);
                self.constant(MASK, i64::MAX as u64);
                self.asm.packed(Packed::Xor, OTHER, MASK);
            }
            (false, false) => self.asm.packed(Packed::CompareEqualDwords, OTHER, OTHER),
            (false, true) => self.asm.packed(Packed::Xor, OTHER, OTHER),
        }
        self.replace_saturated();
    }

    /// Packs the elements of [`RESULT`] to 32 bits.
    pub(super) fn narrow_saturating_quadwords(&mut self, kind: Narrowing) {
        const LOWER_HALVES: u8 = 0b10_00;
        let extend = if kind == Narrowing::Signed {
            Packed::SignExtendDwords
        } else {
            Packed::ZeroExtendDwords
        };
        // An element that is the extension of its lower half is in range.
        self.asm.shuffle_words_32(WORK, RESULT, LOWER_HALVES);
        self.asm.packed(extend, WORK, WORK);
        self.asm.packed(sized(EQUAL, QUADWORD), WORK, RESULT);
        self.invert_vector(WORK);
        match kind {
            Narrowing::Signed => {
                self.sign_mask(OTHER, RESULT, QUADWORD);
                self.constant(MASK, repeat(2, 0x7fff_ffff));
                self.asm.packed(Packed::Xor, OTHER, MASK);
            }
            Narrowing::Unsigned => self.asm.packed(Packed::CompareEqualDwords, OTHER, OTHER),
            Narrowing::SignedToUnsigned => {
                self.sign_mask(OTHER, RESULT, QUADWORD);
                self.invert_vector(OTHER);
            }
        }
        self.replace_saturated();
        self.asm.shuffle_words_32(RESULT, RESULT, LOWER_HALVES);
    }

    /// Shifts the unsigned elements of [`RESULT`] left by a constant.
    pub(super) fn shift_quadwords_left_saturating(&mut self, distance: u8) {
        self.asm.mov_xmm(OTHER, RESULT);
        self.shift_left(RESULT, QUADWORD, distance);
        // An element that does not shift back has lost a bit.
        self.asm.mov_xmm(WORK, RESULT);
        self.shift_right(WORK, QUADWORD, distance, false);
        self.asm.packed(sized(EQUAL, QUADWORD), WORK, OTHER);
        self.invert_vector(WORK);
        self.asm.packed(Packed::CompareEqualDwords, OTHER, OTHER);
        self.replace_saturated();
    }
}
