//! `VRCP14` and `VRSQRT14`.
//!
//! Both instructions evaluate one of 64 linear functions of the significand, see
//! [`reciprocal_lines`] and [`reciprocal_square_root_lines`]. Neither raises an
//! exception or depends on the rounding mode.

use super::elements::Elements;
use super::emit::{Operand, Split, Vex, constant, vex, vex_w1};
use super::special::{DAZ_BIT, FTZ_BIT};
use crate::LowerError;
use rax_model_x86_64::simd::reciprocal::{reciprocal_lines, reciprocal_square_root_lines};

const VPERMD: Vex = vex(2, 1, 0x36);
const VBLENDVPS: Vex = vex(3, 1, 0x4A);
const VPMADDWD: Vex = vex(1, 1, 0xF5);
const VPMAXSD: Vex = vex(2, 1, 0x3D);
const VPSRLVD: Vex = vex(2, 1, 0x45);
const VPSRLVQ: Vex = vex_w1(2, 1, 0x45);
const SUBTRACT: u8 = 0x5C;

/// The significand two, as an integer with 16 fraction bits.
const TWO: u64 = 2 << 16;

impl Elements<'_, '_> {
    /// Sum of integers that are as large as the elements.
    pub(super) fn sum(&mut self, target: u8, first: u8, second: Operand) {
        let opcode = if self.format.bytes == 8 { 0xD4 } else { 0xFE };
        self.op(vex(1, 1, opcode), target, first, second);
    }

    /// Difference of integers that are as large as the elements.
    pub(super) fn difference(&mut self, target: u8, first: u8, second: Operand) {
        let opcode = if self.format.bytes == 8 { 0xFB } else { 0xFA };
        self.op(vex(1, 1, opcode), target, first, second);
    }

    /// Shift the elements of 32 bits so that bit `bit` becomes the sign.
    fn sign_from_bit(&mut self, target: u8, value: u8, bit: u32) {
        const VPSLLD: Vex = vex(1, 1, 0x72);
        let count = 31 - bit as u8;
        self.op_imm(VPSLLD, 6, target, Operand::Register(value), count);
    }

    /// The entries of `lines` that the low bits of `index` select. `bit_3` has bit
    /// 3 of the index as its sign.
    fn look_up(
        &mut self,
        target: u8,
        index: u8,
        bit_3: u8,
        lines: &[u32],
    ) -> Result<(), LowerError> {
        if lines.len() == 8 {
            let entries = constant(4, |lane| lines[lane as usize].into());
            self.split.op(VPERMD, true, target, index, entries, None);
            return Ok(());
        }
        let (low, high) = lines.split_at(lines.len() / 2);
        self.look_up(target, index, bit_3, low)?;
        self.scoped(|elements| {
            let other = elements.temporary()?;
            elements.look_up(other, index, bit_3, high)?;
            let selector = if high.len() == 8 {
                bit_3
            } else {
                let selector = elements.temporary()?;
                elements.sign_from_bit(selector, index, high.len().trailing_zeros());
                selector
            };
            let other = Operand::Register(other);
            elements.op_imm(VBLENDVPS, target, target, other, Split::field(selector));
            Ok(())
        })
    }

    /// The significands of the results as integers with 16 fraction bits. The
    /// index of the line ends with the highest `segment_bits` bits of the fraction
    /// of `number`.
    fn estimated_significand(
        &mut self,
        target: u8,
        number: u8,
        segment_bits: u32,
        lines: &[u32; 64],
    ) -> Result<(), LowerError> {
        const SLOPE: u64 = 0x3FF;
        const OFFSET: u64 = !SLOPE & 0xFFFF_FFFF;
        self.scoped(|elements| {
            let register = Operand::Register;
            let line = elements.temporary()?;
            let index_position = elements.format.fraction_bits() - segment_bits;
            elements.scoped(|elements| {
                let (index, bit_3) = (elements.temporary()?, elements.temporary()?);
                elements.shift_right(index, number, index_position);
                elements.sign_from_bit(bit_3, index, 3);
                elements.look_up(line, index, bit_3, lines)
            })?;
            // The distance from the center of the segment fits in 16 bits, and so
            // does the slope.
            let distance = elements.temporary()?;
            elements.shift_right(distance, number, index_position - 10);
            elements.and(distance, distance, elements.repeated(0x3FF));
            elements.subtract(distance, distance, elements.repeated(512));
            elements.and(target, line, elements.repeated(SLOPE));
            elements.op(VPMADDWD, target, target, register(distance));
            // The offset starts at bit 10 and has a factor of 128.
            elements.and(line, line, elements.repeated(OFFSET));
            elements.shift_right(line, line, 3);
            elements.subtract(target, line, register(target));
            elements.shift_right(target, target, 9);
            Ok(())
        })
    }

    /// Replace `target` by the significand two where `number` has `exact` in the
    /// bits `relevant`. The estimate of a power of two is exact.
    fn select_exact(
        &mut self,
        target: u8,
        number: u8,
        relevant: u64,
        exact: u64,
    ) -> Result<(), LowerError> {
        self.scoped(|elements| {
            let is_exact = elements.temporary()?;
            elements.and(is_exact, number, elements.repeated(relevant));
            elements.equal(is_exact, is_exact, elements.repeated(exact));
            elements.select(target, is_exact, elements.repeated(TWO), target);
            Ok(())
        })
    }

    /// Replace `target` by the quiet form of the NaNs in `value`.
    pub(super) fn keep_nans(&mut self, target: u8, value: u8) -> Result<(), LowerError> {
        self.scoped(|elements| {
            let (nan, quiet) = (elements.temporary()?, elements.temporary()?);
            elements.nan(nan, value);
            elements.or(quiet, value, elements.repeated(elements.format.quiet()));
            elements.select(target, nan, Operand::Register(quiet), target);
            Ok(())
        })
    }

    /// `VRCP14`.
    pub(super) fn reciprocal(&mut self, target: u8, value: u8) -> Result<(), LowerError> {
        let register = Operand::Register;
        let format = self.format;
        let position = format.fraction_bits();
        let hidden = 1u64 << position;
        let twice_bias = 2 * format.bias() as u64;

        // The operand as a normal number, and the exponent of its reciprocal
        // minus one. The shifts by two positions are sufficient, because the
        // reciprocal of a smaller denormal overflows.
        let number = self.temporary()?;
        let exponent = self.temporary()?;
        self.scoped(|elements| {
            let (denormal, other) = (elements.temporary()?, elements.temporary()?);
            elements.and(number, value, elements.repeated(format.magnitude()));
            elements.set(denormal, elements.repeated(hidden));
            elements.greater(denormal, denormal, register(number));
            elements.control_bit(other, DAZ_BIT);
            elements.and(other, other, register(denormal));
            elements.clear(number, other, register(number));
            elements.set(exponent, elements.repeated(twice_bias - 2));
            for _ in 0..2 {
                // The mask is the integer -1.
                elements.set(denormal, elements.repeated(hidden));
                elements.greater(denormal, denormal, register(number));
                elements.difference(exponent, exponent, register(denormal));
                elements.and(other, number, register(denormal));
                elements.sum(number, number, register(other));
            }
            elements.shift_right(other, number, position);
            elements.difference(exponent, exponent, register(other));
            Ok(())
        })?;

        self.estimated_significand(target, number, 6, &reciprocal_lines())?;
        self.select_exact(target, number, format.fraction(), 0)?;
        self.shift_left(target, target, position - 16);

        // The implicit bit adds one to the exponent. A result that is denormal
        // loses its last bits instead.
        let other = self.temporary()?;
        let zero = self.repeated(0);
        self.set(other, zero);
        self.difference(other, other, register(exponent));
        self.op(VPMAXSD, other, other, zero);
        let shift = if format.bytes == 8 { VPSRLVQ } else { VPSRLVD };
        self.op(shift, target, target, register(other));
        self.op(VPMAXSD, other, exponent, zero);
        self.shift_left(other, other, position);
        self.sum(target, target, register(other));
        self.greater(other, exponent, self.repeated(twice_bias - 1));
        let infinity = self.repeated(format.infinity());
        self.select(target, other, infinity, target);

        let flushed = number;
        self.control_bit(flushed, FTZ_BIT);
        self.set(other, self.repeated(hidden));
        self.greater(other, other, register(target));
        self.and(flushed, flushed, register(other));
        self.clear(target, flushed, register(target));

        self.and(other, value, infinity);
        self.equal(other, other, infinity);
        self.clear(target, other, register(target));
        self.and(other, value, self.repeated(format.sign()));
        self.or(target, target, register(other));
        self.keep_nans(target, value)
    }

    /// Change the FP32 estimate in `target` so that a conversion to FP16, which
    /// rounds ties to even, rounds them away from zero. An estimate has 17
    /// significant bits, and one more bit behind them only decides ties. An
    /// infinity stays. `free` changes.
    pub(super) fn round_ties_away(&mut self, target: u8, free: u8) {
        let register = Operand::Register;
        self.and(free, target, self.repeated(self.format.magnitude()));
        self.equal(free, free, self.repeated(self.format.infinity()));
        self.clear(free, free, self.repeated(1));
        self.or(target, target, register(free));
    }

    /// `VRSQRT14`.
    pub(super) fn reciprocal_root(&mut self, target: u8, value: u8) -> Result<(), LowerError> {
        // Added to the exponent, so that it stays positive for a denormal.
        const DISTANCE: u64 = 128;
        let register = Operand::Register;
        let format = self.format;
        let position = format.fraction_bits();
        let hidden = 1u64 << position;
        let bias = format.bias() as u64;

        // The operand with an exponent that can be negative, and the lanes that
        // count as zero.
        let number = self.temporary()?;
        let zero = self.temporary()?;
        self.scoped(|elements| {
            let (denormal, other) = (elements.temporary()?, elements.temporary()?);
            elements.and(number, value, elements.repeated(format.magnitude()));
            elements.set(denormal, elements.repeated(hidden));
            elements.greater(denormal, denormal, register(number));
            elements.control_bit(zero, DAZ_BIT);
            elements.and(zero, zero, register(denormal));
            elements.equal(other, number, elements.repeated(0));
            elements.or(zero, zero, register(other));
            // The fraction becomes a number. Both operands of the subtraction are
            // normal, and its result is exact.
            let unit = elements.repeated((bias + u64::from(position)) << position);
            elements.and(other, number, register(denormal));
            elements.or(other, other, unit);
            elements.float(SUBTRACT, other, other, unit);
            let scale = (bias + u64::from(position) - 1) << position;
            elements.difference(other, other, elements.repeated(scale));
            elements.select(number, denormal, register(other), number);
            Ok(())
        })?;

        // The lowest bit of the exponent belongs to the index and to the test for
        // a power of four.
        self.estimated_significand(target, number, 5, &reciprocal_square_root_lines())?;
        self.select_exact(target, number, 2 * hidden - 1, hidden)?;
        self.shift_left(target, target, position - 16);

        // The bias is odd, so the exponent of the result is
        // bias - 1 + (bias + 1) / 2 - floor((exponent + 1) / 2). The implicit bit
        // adds one.
        let infinity = self.repeated(format.infinity());
        let half = number;
        self.sum(half, number, self.repeated((DISTANCE + 1) << position));
        self.shift_right(half, half, 1);
        self.and(half, half, infinity);
        let largest = bias - 2 + bias.div_ceil(2) + DISTANCE / 2;
        self.sum(target, target, self.repeated(largest << position));
        self.difference(target, target, register(half));

        let other = number;
        self.equal(other, value, infinity);
        self.clear(target, other, register(target));
        self.negative(other, value);
        let default_nan = self.repeated(format.sign() | format.infinity() | format.quiet());
        self.select(target, other, default_nan, target);
        self.and(other, value, self.repeated(format.sign()));
        self.or(other, other, infinity);
        self.select(target, zero, register(other), target);
        self.keep_nans(target, value)
    }
}
