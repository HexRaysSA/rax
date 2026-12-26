//! Advanced SIMD bit counts and polynomial products.

use super::super::vector::Unary;
use super::Emitter;
use super::asm::{RAX, Reg};
use super::sse::{Packed, PackedShift};
use super::vector::{ADD, EQUAL, FIRST, GREATER, MASK, OTHER, RESULT, SECOND, WORK, repeat, sized};

impl Emitter {
    /// Loads a table of a byte for each nibble value, the first in the least
    /// significant byte of `lower`. Uses RAX and [`WORK`].
    fn nibble_table(&mut self, xmm: Reg, lower: u64, upper: u64) {
        self.asm.mov_imm_64(RAX, lower);
        self.asm.movq_to_xmm(xmm, RAX);
        self.asm.mov_imm_64(RAX, upper);
        self.asm.movq_to_xmm(WORK, RAX);
        self.asm.packed(Packed::UnpackLowQwords, xmm, WORK);
    }

    /// Replaces each byte of the table in [`RESULT`] by that for a lower
    /// nibble of [`FIRST`], and of the table in [`OTHER`] by that for an
    /// upper one.
    fn look_up_nibbles(&mut self) {
        self.constant(MASK, repeat(0, 0x0f));
        self.asm.mov_xmm(SECOND, FIRST);
        self.asm.packed_shift(PackedShift::RightWords, SECOND, 4);
        self.asm.packed(Packed::And, FIRST, MASK);
        self.asm.packed(Packed::And, SECOND, MASK);
        self.asm.packed(Packed::ShuffleBytes, RESULT, FIRST);
        self.asm.packed(Packed::ShuffleBytes, OTHER, SECOND);
    }

    /// The number of set bits in each byte of [`FIRST`].
    pub(super) fn count_bits(&mut self) {
        self.nibble_table(RESULT, 0x0302_0201_0201_0100, 0x0403_0302_0302_0201);
        self.asm.mov_xmm(OTHER, RESULT);
        self.look_up_nibbles();
        self.asm.packed(Packed::AddBytes, RESULT, OTHER);
    }

    /// VCLZ or VCLS of [`FIRST`].
    pub(super) fn count_leading(&mut self, op: Unary, size: u8) {
        let is_sign = op == Unary::Cls;
        if is_sign {
            // The bits that differ from the next more significant one. The
            // sign bit does not, and is not counted.
            self.asm.mov_xmm(RESULT, FIRST);
            self.shift_right(RESULT, size, 1, true);
            self.asm.packed(Packed::Xor, FIRST, RESULT);
        }
        // The count for a byte is the lesser of those for its nibbles alone.
        // A nibble of zero leaves the count to the other one.
        self.nibble_table(RESULT, 0x0505_0505_0606_0708, 0x0404_0404_0404_0404);
        self.nibble_table(OTHER, 0x0101_0101_0202_0308, 0);
        self.look_up_nibbles();
        self.asm.packed(Packed::MinUnsignedBytes, RESULT, OTHER);
        for half in 0..size {
            // An element whose upper half is zero adds the count of the
            // lower one.
            let bits = 8 << half;
            self.constant(WORK, repeat(half, u64::from(bits)));
            self.asm.packed(sized(EQUAL, half), WORK, RESULT);
            self.shift_right(WORK, half + 1, bits, false);
            self.asm.packed(Packed::And, WORK, RESULT);
            self.shift_right(RESULT, half + 1, bits, false);
            self.asm.packed(sized(ADD, half + 1), RESULT, WORK);
        }
        if is_sign {
            self.asm.packed(Packed::CompareEqualDwords, WORK, WORK);
            self.asm.packed(sized(ADD, size), RESULT, WORK);
        }
    }

    /// The products over GF(2) of the elements of [`FIRST`] and the upper
    /// bytes of those of [`SECOND`], without the bits that an element has no
    /// room for.
    pub(super) fn polynomial_products(&mut self, size: u8) {
        self.asm.packed(Packed::Xor, RESULT, RESULT);
        for _ in 0..8 {
            // Take the bits of the multiplier from the most significant on.
            self.asm.packed(sized(ADD, size), RESULT, RESULT);
            self.asm.packed(Packed::Xor, WORK, WORK);
            self.asm.packed(sized(GREATER, size), WORK, SECOND);
            self.asm.packed(Packed::And, WORK, FIRST);
            self.asm.packed(Packed::Xor, RESULT, WORK);
            self.asm.packed(sized(ADD, size), SECOND, SECOND);
        }
    }
}
