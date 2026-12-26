//! Advanced SIMD shifts by a signed amount from a register: VSHL, VRSHL,
//! VQSHL and VQRSHL.

use super::super::vector::Integer;
use super::Emitter;
use super::asm::Reg;
use super::sse::{EachShift, Packed, PackedShift};
use super::vector::{
    ADD, EQUAL, FIRST, MASK, OTHER, RESULT, SECOND, SPARE, SUB, WORK, ones, repeat, sized,
};

/// The elements that one step shifts, each at the top of a lane.
const VALUE: Reg = 8;
/// The amounts of these elements as signed numbers of the lane size.
const AMOUNT: Reg = 9;
/// The elements shifted left, then the result of the step.
const LEFT: Reg = 10;
const RIGHT: Reg = 11;
/// All ones in the lanes with a negative amount.
const NEGATIVE: Reg = 12;
/// Not zero if an element of any step saturated.
const SATURATED: Reg = 13;
/// The bits of a lane that an element occupies.
const ELEMENT: Reg = 14;
/// The least significant bit of an element in its lane.
const UNIT: Reg = 15;

/// What a shift by a register does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RegisterShift {
    signed: bool,
    /// Rounds a right shift to nearest, ties up.
    rounds: bool,
    saturates: bool,
}

impl RegisterShift {
    /// The properties of an operation of the VSHL family.
    pub(super) fn new(op: Integer) -> Self {
        RegisterShift {
            signed: matches!(
                op,
                Integer::Sshl | Integer::Srshl | Integer::Sqshl | Integer::Sqrshl
            ),
            rounds: matches!(
                op,
                Integer::Srshl | Integer::Urshl | Integer::Sqrshl | Integer::Uqrshl
            ),
            saturates: matches!(
                op,
                Integer::Sqshl | Integer::Uqshl | Integer::Sqrshl | Integer::Uqrshl
            ),
        }
    }
}

/// The logarithm of the lane size in bytes for an element size.
fn lane_size(size: u8) -> u8 {
    size.max(2)
}

impl Emitter {
    /// Shifts the elements of [`FIRST`] by the signed low bytes of those of
    /// [`SECOND`], to the right for a negative one. Needs AVX2.
    ///
    /// The host has these shifts for doublewords and quadwords. Of smaller
    /// elements, each step takes one from every doubleword and moves it to
    /// the top, where a shift drops the same bits as one of the element.
    pub(super) fn shift_elements(&mut self, shift: RegisterShift, size: u8) {
        self.lose_copies();
        let bits = 8 << size;
        let lane_bits = 8 << lane_size(size);
        let is_small = bits < lane_bits;
        if is_small {
            let element = u32::MAX << (lane_bits - bits);
            self.constant(ELEMENT, repeat(2, u64::from(element)));
        }
        if shift.rounds {
            let unit = 1 << (lane_bits - bits);
            self.constant(UNIT, repeat(lane_size(size), unit));
        }
        if shift.saturates {
            self.asm.packed(Packed::Xor, SATURATED, SATURATED);
        }
        self.asm.packed(Packed::Xor, RESULT, RESULT);
        for offset in (0..lane_bits).step_by(usize::from(bits)) {
            let distance = lane_bits - bits - offset;
            self.asm.mov_xmm(VALUE, FIRST);
            if is_small {
                self.asm
                    .packed_shift(PackedShift::LeftDwords, VALUE, distance);
                self.asm.packed(Packed::And, VALUE, ELEMENT);
            }
            self.extend_amounts(size, offset);
            self.shift_lanes(shift, size);
            if is_small {
                self.asm.packed(Packed::And, LEFT, ELEMENT);
                self.asm
                    .packed_shift(PackedShift::RightDwords, LEFT, distance);
            }
            self.asm.packed(Packed::Or, RESULT, LEFT);
        }
        if shift.saturates {
            self.saturated_if_any(SATURATED);
        }
    }

    /// Extends the bytes of [`SECOND`] at bit `offset` of each lane to
    /// [`AMOUNT`].
    fn extend_amounts(&mut self, size: u8, offset: u8) {
        self.asm.mov_xmm(AMOUNT, SECOND);
        self.asm
            .packed_shift(PackedShift::LeftDwords, AMOUNT, 24 - offset);
        self.asm
            .packed_shift(PackedShift::RightSignedDwords, AMOUNT, 24);
        if size == 3 {
            // The host uses all 64 bits of a count.
            self.asm.shuffle_words_32(AMOUNT, AMOUNT, 0b10_00);
            self.asm.packed(Packed::SignExtendDwords, AMOUNT, AMOUNT);
        }
    }

    /// Shifts [`VALUE`] by [`AMOUNT`] and writes [`LEFT`]. The bits below an
    /// element are undefined.
    fn shift_lanes(&mut self, shift: RegisterShift, size: u8) {
        let lane = lane_size(size);
        // The shift for the other direction has a count out of range. Its
        // result is not used.
        self.asm.mov_xmm(NEGATIVE, AMOUNT);
        self.asm
            .packed_shift(PackedShift::RightSignedDwords, NEGATIVE, 31);
        self.asm.packed(Packed::Xor, OTHER, OTHER);
        self.asm.packed(sized(SUB, lane), OTHER, AMOUNT);
        self.shift_lanes_right(lane, shift.signed, RIGHT, VALUE, OTHER);
        if shift.rounds {
            // Add the last bit that is shifted out. It arrives at the unit
            // after a shift by one bit less.
            self.asm.mov_xmm(OTHER, AMOUNT);
            self.invert_vector(OTHER);
            self.shift_lanes_right(lane, shift.signed, WORK, VALUE, OTHER);
            self.asm.packed(Packed::And, WORK, UNIT);
            self.asm.packed(sized(ADD, lane), RIGHT, WORK);
        }
        let left = if lane == 3 {
            EachShift::LeftQwords
        } else {
            EachShift::LeftDwords
        };
        self.asm.shift_each(left, LEFT, VALUE, AMOUNT);
        if shift.saturates {
            self.saturate_lanes(lane, shift.signed);
        }
        self.asm.packed(Packed::And, RIGHT, NEGATIVE);
        self.asm.packed(Packed::AndNot, NEGATIVE, LEFT);
        self.asm.packed(Packed::Or, NEGATIVE, RIGHT);
        self.asm.mov_xmm(LEFT, NEGATIVE);
    }

    /// Replaces the elements of [`LEFT`] that lost significant bits by the
    /// limit.
    fn saturate_lanes(&mut self, lane: u8, signed: bool) {
        // They do not shift back to their value.
        self.shift_lanes_right(lane, signed, WORK, LEFT, AMOUNT);
        self.asm.packed(sized(EQUAL, lane), WORK, VALUE);
        self.asm.packed(Packed::Or, WORK, NEGATIVE);
        self.invert_vector(WORK);
        self.asm.packed(Packed::Or, SATURATED, WORK);
        if signed {
            self.sign_mask(OTHER, VALUE, lane);
            self.constant(MASK, repeat(lane, ones(lane) >> 1));
            self.asm.packed(Packed::Xor, OTHER, MASK);
        } else {
            self.asm.packed(Packed::CompareEqualDwords, OTHER, OTHER);
        }
        self.asm.packed(Packed::And, OTHER, WORK);
        self.asm.packed(Packed::AndNot, WORK, LEFT);
        self.asm.packed(Packed::Or, WORK, OTHER);
        self.asm.mov_xmm(LEFT, WORK);
    }

    /// Writes the lanes of `value`, each shifted right by its count. Uses
    /// [`MASK`] and [`SPARE`].
    fn shift_lanes_right(&mut self, lane: u8, signed: bool, result: Reg, value: Reg, counts: Reg) {
        let shift = match (lane, signed) {
            (3, false) => EachShift::RightQwords,
            (3, true) => {
                // The host has no such shift. The complement of a negative
                // number has the zeros that a logical shift inserts.
                self.sign_mask(SPARE, value, lane);
                self.asm.mov_xmm(MASK, value);
                self.asm.packed(Packed::Xor, MASK, SPARE);
                self.asm
                    .shift_each(EachShift::RightQwords, result, MASK, counts);
                self.asm.packed(Packed::Xor, result, SPARE);
                return;
            }
            (_, false) => EachShift::RightDwords,
            (_, true) => EachShift::RightSignedDwords,
        };
        self.asm.shift_each(shift, result, value, counts);
    }
}

#[cfg(test)]
mod tests {
    use super::super::HostEmitter;
    use super::*;
    use crate::lower::cross::arm::aarch32::region::tests::config;
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

    /// VPSLLVQ and VPSRLVQ use all 64 bits of a count, but Rosetta only the
    /// lower ones. So a comparison of results there would miss an extension
    /// to 32 bits. The bytes are the output of `llvm-mc -triple=x86_64
    /// -show-encoding`.
    #[test]
    fn a_quadword_shift_has_a_count_of_64_bits() {
        let mut emitter = Emitter::new(&config(Aarch32CoreProfile::cortex_a32_v8a32()));
        emitter.extend_amounts(3, 0);
        let expected = [
            &[0x66, 0x44, 0x0f, 0x6f, 0xca][..],      // movdqa xmm9, xmm2
            &[0x66, 0x41, 0x0f, 0x72, 0xf1, 24],      // pslld xmm9, 24
            &[0x66, 0x41, 0x0f, 0x72, 0xe1, 24],      // psrad xmm9, 24
            &[0x66, 0x45, 0x0f, 0x70, 0xc9, 0b10_00], // pshufd xmm9, xmm9, 8
            &[0x66, 0x45, 0x0f, 0x38, 0x25, 0xc9],    // pmovsxdq xmm9, xmm9
        ]
        .concat();
        assert_eq!(emitter.asm.finish(), expected);
    }
}
