//! `VRANGE`, `VMINMAX`, `VFIXUPIMM` and `VFPCLASS`. They compare the encodings of
//! the numbers as integers.

use super::elements::{Elements, Format, HALF_PRECISION};
use super::emit::{Operand, Split, VPAND, Vex, constant, vex};
use super::special::{DAZ_BIT, INVALID, ZERO_DIVIDE, low_element};
use crate::LowerError;

const VPERMD: Vex = vex(2, 1, 0x36);
const VPSHUFD: Vex = vex(1, 1, 0x70);
const VPSLLD: Vex = vex(1, 1, 0x72);
const VBLENDVPS: Vex = vex(3, 1, 0x4A);
const VPBLENDD: Vex = vex(3, 1, 0x02);

/// Encodings of the numbers that `VFIXUPIMM` can return, by the low three bits
/// of the response. Zero stands for a result that depends on the operands, and
/// the sign of an infinity can still change.
fn responses(format: Format, upper: bool) -> [u64; 8] {
    let sign = format.sign();
    let infinity = format.infinity();
    if !upper {
        let negative = sign | infinity;
        let indefinite = negative | format.quiet();
        return [0, 0, 0, indefinite, negative, infinity, infinity, sign];
    }
    let one = format.one();
    let largest = infinity - 1;
    let (ninety, half_pi) = if format.bytes == 4 {
        (0x42B4_0000, 0x3FC9_0FDB)
    } else {
        (0x4056_8000_0000_0000, 0x3FF9_21FB_5444_2D18)
    };
    let half = format.power(-1);
    [
        0,
        sign | one,
        one,
        half,
        ninety,
        half_pi,
        largest,
        sign | largest,
    ]
}

impl Split<'_> {
    /// `VFPCLASS`: the classes that the immediate selects as an opmask.
    pub(super) fn classify(&mut self, format: Format, scalar: bool) -> Result<(), LowerError> {
        let immediate = self.insn.immediate;
        if scalar {
            self.insn.length = 0;
        }
        self.scoped(|split| {
            let mut lanes = Vec::with_capacity(2);
            for half in 0..split.halves() {
                let value = split.temporary()?;
                split.scoped(|split| {
                    let mask = split.writemask(half, format.bytes)?;
                    let operand = if scalar {
                        split.scalar_source()
                    } else {
                        split.second(format.bytes)?[half]
                    };
                    let operand = split.load(operand)?;
                    let long = split.long();
                    let mut elements = split.elements(format, long);
                    elements.class(value, operand, immediate)?;
                    if let Some(mask) = mask {
                        elements.and(value, value, Operand::Register(mask));
                    }
                    if scalar {
                        elements.and(value, value, low_element(format));
                    }
                    Ok(())
                })?;
                lanes.push(value);
            }
            split.collect(format.bytes, &lanes)
        })
    }
}

impl Elements<'_, '_> {
    /// Pairs of a target and a number: write the number, or a zero with its sign
    /// if MXCSR.DAZ replaces it.
    fn apply_daz(&mut self, numbers: &[(u8, u8)]) -> Result<(), LowerError> {
        self.scoped(|elements| {
            let format = elements.format;
            let enabled = elements.temporary()?;
            elements.control_bit(enabled, DAZ_BIT);
            for &(target, value) in numbers {
                elements.and(target, value, elements.repeated(format.infinity()));
                elements.equal(target, target, elements.repeated(0));
                elements.and(target, target, Operand::Register(enabled));
                elements.and(target, target, elements.repeated(format.magnitude()));
                elements.clear(target, target, Operand::Register(value));
            }
            Ok(())
        })
    }

    /// Integers in the order of the numbers `value`, or of their magnitudes. A
    /// negative number comes before a positive one of the same magnitude.
    fn order(&mut self, target: u8, value: u8, by_magnitude: bool) -> Result<(), LowerError> {
        let format = self.format;
        let register = Operand::Register;
        if !by_magnitude {
            self.negative(target, value);
            self.and(target, target, self.repeated(format.magnitude()));
            self.xor(target, target, register(value));
            return Ok(());
        }
        self.scoped(|elements| {
            // The sign becomes the lowest bit. The comparison is a signed one.
            let sign = elements.temporary()?;
            elements.shift_left(target, value, 1);
            elements.shift_right(sign, value, 8 * format.bytes - 1);
            elements.or(target, target, register(sign));
            elements.xor(target, target, elements.repeated(format.sign() | 1));
            Ok(())
        })
    }

    /// `VRANGE` and `VMINMAX`. FP16 operands have raised their exceptions.
    pub(super) fn select_ordered(
        &mut self,
        target: u8,
        first: u8,
        second: u8,
        immediate: u8,
        is_range: bool,
    ) -> Result<(), LowerError> {
        const QUIET_EQUAL: u8 = 0;
        let format = self.format;
        let register = Operand::Register;
        let (mut left, mut right) = (first, second);
        if format != HALF_PRECISION {
            // A comparison raises the exceptions of these operations.
            let insn = vex(1, u8::from(format.bytes == 8), 0xC2);
            self.op_imm(insn, target, first, register(second), QUIET_EQUAL);
            (left, right) = (self.temporary()?, self.temporary()?);
            self.apply_daz(&[(left, first), (right, second)])?;
        }
        let by_magnitude = immediate & 2 != 0;
        let selects_maximum = immediate & 1 != 0;
        self.scoped(|elements| {
            let (greater, other) = (elements.temporary()?, elements.temporary()?);
            elements.order(greater, left, by_magnitude)?;
            elements.order(other, right, by_magnitude)?;
            elements.greater(greater, greater, register(other));
            if selects_maximum {
                elements.select(target, greater, register(left), right);
            } else {
                elements.select(target, greater, register(right), left);
            }
            Ok(())
        })?;

        // The number beside a NaN.
        let left_nan = self.temporary()?;
        let right_nan = self.temporary()?;
        self.nan(left_nan, left);
        self.nan(right_nan, right);
        self.select(target, left_nan, register(right), target);
        self.select(target, right_nan, register(left), target);
        let magnitude = self.repeated(format.magnitude());
        match immediate >> 2 & 3 {
            0 => self.scoped(|elements| {
                let sign = elements.temporary()?;
                let mut source = left;
                if !is_range {
                    // The sign of a NaN has no effect.
                    elements.select(sign, left_nan, register(target), left);
                    source = sign;
                }
                elements.and(sign, source, elements.repeated(format.sign()));
                elements.and(target, target, magnitude);
                elements.or(target, target, register(sign));
                Ok(())
            })?,
            1 => {}
            2 => self.and(target, target, magnitude),
            _ => self.or(target, target, self.repeated(format.sign())),
        }

        // NaN results. A signaling one comes before a quiet one.
        let quiet = self.repeated(format.quiet());
        let (chosen, other) = (self.temporary()?, self.temporary()?);
        if is_range {
            for (value, nan) in [(right, right_nan), (left, left_nan)] {
                self.signaling(chosen, value, nan);
                self.or(other, value, quiet);
                self.select(target, chosen, register(other), target);
            }
            return Ok(());
        }
        let prefers_number = immediate & 0x10 != 0;
        if prefers_number {
            self.and(left_nan, left_nan, register(right_nan));
            self.set(right_nan, register(left_nan));
        }
        self.or(other, right, quiet);
        self.select(target, right_nan, register(other), target);
        self.signaling(chosen, right, right_nan);
        self.signaling(other, left, left_nan);
        self.clear(chosen, other, register(chosen));
        self.clear(chosen, chosen, register(left_nan));
        self.or(other, left, quiet);
        self.select(target, chosen, register(other), target);
        Ok(())
    }

    /// `VFIXUPIMM` for the operands `[old, value, table]`. `status` collects the
    /// exceptions of the `selected` elements.
    pub(super) fn fix_up(
        &mut self,
        target: u8,
        [old, value, table]: [u8; 3],
        immediate: u8,
        selected: [Option<Operand>; 2],
        status: Option<u8>,
    ) -> Result<(), LowerError> {
        let format = self.format;
        let register = Operand::Register;
        let number = self.temporary()?;
        // The manual replaces the number by 0.0 without a sign. Processors keep
        // the sign.
        self.apply_daz(&[(number, value)])?;

        // The token tells the class of the number.
        let token = self.temporary()?;
        let nan = self.temporary()?;
        let other = self.temporary()?;
        self.and(nan, number, self.repeated(format.magnitude()));
        self.negative(token, number);
        self.add(token, token, self.repeated(7));
        self.equal(other, nan, self.repeated(format.infinity()));
        self.add(token, token, register(other));
        self.add(token, token, register(other));
        self.equal(other, number, self.repeated(format.one()));
        self.select(token, other, self.repeated(3), token);
        self.equal(other, nan, self.repeated(0));
        self.select(token, other, self.repeated(2), token);
        self.greater(nan, nan, self.repeated(format.infinity()));
        self.and(other, number, self.repeated(format.quiet()));
        self.equal(other, other, self.repeated(0));
        self.select(token, nan, register(other), token);
        self.and(token, token, self.repeated(7));
        // A quiet NaN has the token 0 and a signaling one 1.
        self.and(other, nan, self.repeated(6));
        self.clear(token, other, register(token));

        if let Some(status) = status {
            let flags = |token: u32| {
                let bit = |bit: u32, flag: u32| {
                    if immediate >> bit & 1 != 0 { flag } else { 0 }
                };
                u64::from(match token {
                    1 => bit(4, INVALID),
                    2 => bit(0, ZERO_DIVIDE) | bit(1, INVALID),
                    3 => bit(2, ZERO_DIVIDE) | bit(3, INVALID),
                    4 => bit(5, INVALID),
                    5 => bit(7, INVALID),
                    6 => bit(6, INVALID),
                    _ => 0,
                })
            };
            // The upper half of a quadword selects the entry of token 0.
            let table = constant(4, flags);
            self.split.op(VPERMD, true, other, token, table, None);
            for selected in selected.into_iter().flatten() {
                self.and(other, other, selected);
            }
            self.or(status, status, register(other));
        }

        // The response to the token.
        self.shift_left(token, token, 2);
        let shift = Vex {
            w: format.bytes == 8,
            ..vex(2, 1, 0x45) // vpsrlvd, vpsrlvq
        };
        self.op(shift, token, table, register(token));
        self.and(token, token, self.repeated(15));
        let index = self.temporary()?;
        self.response_value(target, index, other, token);

        self.equal(other, token, self.repeated(1));
        self.and(other, other, register(number));
        self.or(target, target, register(other));
        self.equal(other, token, self.repeated(6));
        self.and(other, other, register(number));
        self.and(other, other, self.repeated(format.sign()));
        self.or(target, target, register(other));
        // A quiet NaN with the sign and the fraction of the number.
        let quiet = self.repeated(format.infinity() | format.quiet());
        self.or(nan, number, quiet);
        self.equal(other, token, self.repeated(2));
        self.and(other, other, register(nan));
        self.or(target, target, register(other));
        self.equal(other, token, self.repeated(0));
        self.select(target, other, register(old), target);
        Ok(())
    }

    /// Look up the constants for the responses `token`.
    fn response_value(&mut self, target: u8, index: u8, other: u8, token: u8) {
        let register = Operand::Register;
        let format = self.format;
        let lower = responses(format, false);
        let upper = responses(format, true);
        let high_shift = if format.bytes == 8 { 32 } else { 0 };
        let table = |values: [u64; 8], shift: u32| {
            constant(4, move |lane| values[lane as usize] >> shift & 0xFFFF_FFFF)
        };
        // Repeat the response in both halves of a quadword.
        let order = if format.bytes == 8 { 0xA0 } else { 0xE4 };
        let split = &mut *self.split;
        split.op(VPSHUFD, true, index, 0, register(token), Some(order));
        let low_table = table(lower, high_shift);
        split.op(VPERMD, true, target, index, low_table, None);
        split.op(VPERMD, true, other, index, table(upper, high_shift), None);
        // The sign bit becomes bit 3 of the response.
        split.op(VPSLLD, true, 6, token, register(index), Some(28));
        let select = Some(Split::field(token));
        split.op(VBLENDVPS, true, target, target, register(other), select);
        if format.bytes == 8 {
            // Only responses from 8 on have bits in the lower half.
            split.op(VPERMD, true, other, index, table(upper, 0), None);
            split.op(VPSLLD, true, 4, token, register(token), Some(31)); // vpsrad
            split.op(VPAND, true, other, other, register(token), None);
            split.op(VPBLENDD, true, target, other, register(target), Some(0xAA));
        }
        self.and(token, index, self.repeated(15));
    }

    /// All ones for the elements of `value` in one of the classes in the bits of
    /// `classes`.
    fn class(&mut self, target: u8, value: u8, classes: u8) -> Result<(), LowerError> {
        let format = self.format;
        let register = Operand::Register;
        let has = |bit: u8| classes >> bit & 1 != 0;
        let magnitude = self.temporary()?;
        let negative = self.temporary()?;
        let other = self.temporary()?;
        self.and(magnitude, value, self.repeated(format.magnitude()));
        self.negative(negative, value);
        self.xor(target, target, register(target));
        if classes & 0b0110_0110 != 0 {
            let zero = self.temporary()?;
            let tiny = self.temporary()?;
            self.and(tiny, value, self.repeated(format.infinity()));
            self.equal(tiny, tiny, self.repeated(0));
            self.equal(zero, magnitude, self.repeated(0));
            if format != HALF_PRECISION {
                self.control_bit(other, DAZ_BIT);
                self.and(other, other, register(tiny));
                self.or(zero, zero, register(other));
            }
            self.add_signed_class(target, zero, negative, (has(1), has(2)), other);
            if has(5) {
                self.clear(other, zero, register(tiny));
                self.or(target, target, register(other));
            }
            if has(6) {
                // Negative numbers without zeros, infinities and NaNs.
                let largest = self.repeated(format.infinity() - 1);
                self.greater(other, magnitude, largest);
                self.or(other, other, register(zero));
                self.clear(other, other, register(negative));
                self.or(target, target, register(other));
            }
        }
        if has(3) || has(4) {
            let infinite = self.temporary()?;
            self.equal(infinite, magnitude, self.repeated(format.infinity()));
            self.add_signed_class(target, infinite, negative, (has(3), has(4)), other);
        }
        if has(0) || has(7) {
            self.greater(magnitude, magnitude, self.repeated(format.infinity()));
            if !(has(0) && has(7)) {
                let quiet = self.repeated(format.quiet());
                let expected = if has(0) { quiet } else { self.repeated(0) };
                self.and(other, value, quiet);
                self.equal(other, other, expected);
                self.and(magnitude, magnitude, register(other));
            }
            self.or(target, target, register(magnitude));
        }
        Ok(())
    }

    /// Add the positive and the negative elements of `class` to `target`.
    fn add_signed_class(
        &mut self,
        target: u8,
        class: u8,
        negative: u8,
        (has_positive, has_negative): (bool, bool),
        free: u8,
    ) {
        let register = Operand::Register;
        match (has_positive, has_negative) {
            (false, false) => {}
            (true, true) => self.or(target, target, register(class)),
            (true, false) => {
                self.clear(free, negative, register(class));
                self.or(target, target, register(free));
            }
            (false, true) => {
                self.and(free, negative, register(class));
                self.or(target, target, register(free));
            }
        }
    }
}
