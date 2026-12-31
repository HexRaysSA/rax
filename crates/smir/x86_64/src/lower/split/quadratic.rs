//! `VEXP2`, `VRCP28` and `VRSQRT28`.
//!
//! The instructions divide the argument into segments and evaluate a quadratic
//! function with 53 fraction bits in each, see [`X86A64EstimateTable`]. Rounded
//! powers are at least one, and reciprocals are at least 1/2 and less than one. So
//! an integer addition combines the significand with the exponent.
//!
//! No result depends on the control bits of MXCSR, and the floating-point
//! instructions of these sequences are exact.
//!
//! [`X86A64EstimateTable`]: rax_smir::abi::aarch64::x86_guest::X86A64EstimateTable

use super::elements::Elements;
use super::emit::{Operand, Split, VPAND, VPOR, Vex, compare_equal, qwords, vex};
use super::special::{ADD, INVALID, MULTIPLY, OVERFLOW, ZERO_DIVIDE};
use crate::LowerError;
use rax_smir::abi::aarch64::x86_guest::X86A64ExtState;
use rax_smir_interpreter::runtime::X86_ESTIMATE_TABLE;

const VPADDQ: Vex = vex(1, 1, 0xD4);
const VPMULUDQ: Vex = vex(1, 1, 0xF4);
const VPMULDQ: Vex = vex(2, 1, 0x28);
const VCVTPS2DQ: Vex = vex(1, 1, 0x5B);
/// Shift by an immediate. The opcode extension selects the direction.
const VPSHIFTD: Vex = vex(1, 1, 0x72);
const VPSHIFTQ: Vex = vex(1, 1, 0x73);
const RIGHT: u8 = 2;
const RIGHT_ARITHMETIC: u8 = 4;
const LEFT: u8 = 6;

/// Bits of the argument that are the position in a segment.
const POSITION_BITS: u32 = 22;
/// Fraction bits of the fixed-point form of the operand of `VEXP2`.
const POWER_FRACTION_BITS: u32 = 24;
/// Rounding operand of `VROUNDPS`: to the nearest, without the inexact exception.
const NEAREST: u8 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Quadratic {
    /// `VEXP2`: 2^x.
    Power,
    /// `VRCP28`: 1 / x.
    Reciprocal,
    /// `VRSQRT28`: 1 / sqrt(x).
    ReciprocalRoot,
}

impl Quadratic {
    /// Address of the first entry of the table.
    fn entries(self) -> u64 {
        let first = match self {
            Self::Power => X86A64ExtState::ESTIMATE_POWER_ENTRY,
            Self::Reciprocal => X86A64ExtState::ESTIMATE_RECIPROCAL28_ENTRY,
            Self::ReciprocalRoot => X86A64ExtState::ESTIMATE_ROOT28_ENTRY,
        };
        X86_ESTIMATE_TABLE[first..].as_ptr() as u64
    }

    /// Bits of the argument that select an entry.
    fn index_bits(self) -> u32 {
        match self {
            Self::Power => 6,
            Self::Reciprocal => 8,
            // The lowest bit of the exponent is above the fraction bits.
            Self::ReciprocalRoot => 9,
        }
    }

    /// Bits of a function value below the 24 bits of an FP32 significand.
    fn excess_bits(self) -> u32 {
        match self {
            Self::Power => 30,
            Self::Reciprocal | Self::ReciprocalRoot => 29,
        }
    }

    /// Exception for a finite operand with an infinite result.
    fn infinite_exception(self) -> u32 {
        match self {
            Self::Power => OVERFLOW,
            Self::Reciprocal | Self::ReciprocalRoot => ZERO_DIVIDE,
        }
    }
}

/// Where a sequence records its exceptions.
#[derive(Clone, Copy)]
pub(super) struct Report {
    /// Register that collects the flags of MXCSR in its elements.
    pub(super) status: u8,
    /// Masks of the elements that can raise an exception.
    pub(super) selected: [Option<Operand>; 2],
}

impl Split<'_> {
    /// Load the quadword at `[rax + 8 * index + offset]` for every quadword of
    /// `index`. `mask` changes.
    fn gather(&mut self, long: bool, target: u8, mask: u8, index: u8, offset: u8) {
        let all = Operand::Register(mask);
        self.op(compare_equal(8), long, mask, mask, all, None);
        let inverted = |register: u8| u8::from(register < 8);
        self.lowerer.code.emit_bytes(&[
            0xC4,
            (inverted(target) << 7) | (inverted(index) << 6) | 0x20 | 2,
            0x80 | ((!mask & 15) << 3) | (u8::from(long) << 2) | 1,
            0x91,                       // vpgatherqq
            0x44 | ((target & 7) << 3), // [sib + disp8]
            0xC0 | ((index & 7) << 3),  // rax + 8 * index
            offset,
        ]);
    }

    /// Replace the arguments in the quadwords of `argument` by the values of their
    /// functions.
    fn evaluate_quadratic(
        &mut self,
        function: Quadratic,
        argument: u8,
        long: bool,
    ) -> Result<(), LowerError> {
        let register = Operand::Register;
        self.scoped(|split| {
            let index = split.temporary()?;
            let mask = split.temporary()?;
            let constant = split.temporary()?;
            let factors = split.temporary()?;
            // An entry has 16 bytes, and the index a factor of eight.
            let bits = Some(POSITION_BITS as u8);
            split.op(VPSHIFTQ, long, RIGHT, index, register(argument), bits);
            split.op(VPADDQ, long, index, index, register(index), None);
            if split.sse.is_some() {
                split.load_from_table(function.entries(), long, constant, index, 0);
                split.load_from_table(function.entries(), long, factors, index, 8);
            } else {
                split.lowerer.emit_movabs(0, function.entries()); // rax
                split.gather(long, constant, mask, index, 0);
                split.gather(long, factors, mask, index, 8);
                split.lowerer.emit_load_state_ptr_rax();
            }

            let (position, square) = (index, mask);
            let positions = qwords((1 << POSITION_BITS) - 1);
            split.op(VPAND, long, position, argument, positions, None);
            split.op(VPMULUDQ, long, square, position, register(position), None);
            split.op(VPSHIFTQ, long, RIGHT, square, register(square), Some(24));
            split.op(VPMULDQ, long, argument, factors, register(position), None);
            split.op(VPSHIFTQ, long, RIGHT, factors, register(factors), Some(32));
            split.op(VPMULDQ, long, factors, factors, register(square), None);
            split.op(VPADDQ, long, argument, argument, register(constant), None);
            split.op(VPADDQ, long, argument, argument, register(factors), None);
            Ok(())
        })
    }

    /// Shift the quadwords of `value` to the right and round to the nearest
    /// integer, or to the even one of two.
    fn round_quadwords(&mut self, value: u8, bits: u32, long: bool) -> Result<(), LowerError> {
        let register = Operand::Register;
        self.scoped(|split| {
            let odd = split.temporary()?;
            let less_than_half = qwords((1 << (bits - 1)) - 1);
            let bits = Some(bits as u8);
            split.op(VPSHIFTQ, long, RIGHT, odd, register(value), bits);
            split.op(VPAND, long, odd, odd, qwords(1), None);
            split.op(VPADDQ, long, value, value, less_than_half, None);
            split.op(VPADDQ, long, value, value, register(odd), None);
            split.op(VPSHIFTQ, long, RIGHT, value, register(value), bits);
            Ok(())
        })
    }
}

impl Elements<'_, '_> {
    /// The results of `function` for `value`. Only the lowest one is defined if
    /// `single` is set.
    pub(super) fn quadratic(
        &mut self,
        target: u8,
        value: u8,
        function: Quadratic,
        single: bool,
        report: Option<Report>,
    ) -> Result<(), LowerError> {
        if function == Quadratic::Power {
            self.power_of_two(target, value, single)?;
        } else {
            self.reciprocal_of(target, value, function, single)?;
        }
        self.keep_nans(target, value)?;
        match report {
            Some(report) => self.report_exceptions(target, value, function, report),
            None => Ok(()),
        }
    }

    /// Numbers that are not denormal have this magnitude at least.
    fn smallest_normal(&self) -> u64 {
        1 << self.format.fraction_bits()
    }

    fn power_of_two(&mut self, target: u8, value: u8, single: bool) -> Result<(), LowerError> {
        let register = Operand::Register;
        let format = self.format;
        let fraction_bits = format.fraction_bits();
        // The lowest magnitude for which there is no function.
        let limit = format.power(if format.bytes == 4 { 7 } else { 10 });
        self.scoped(|elements| {
            let fixed = elements.temporary()?;
            elements.fixed_point(fixed, value, limit)?;
            elements.shift_left(target, fixed, 4);
            elements.significand(target, Quadratic::Power, single)?;

            // The integer part of the operand is the exponent of the result. The
            // implicit bit of the significand adds one to it.
            if format.bytes == 4 {
                let distance = (POWER_FRACTION_BITS - fraction_bits) as u8;
                let shift = RIGHT_ARITHMETIC;
                elements.op_imm(VPSHIFTD, shift, fixed, register(fixed), distance);
            } else {
                elements.shift_left(fixed, fixed, fraction_bits - POWER_FRACTION_BITS);
            }
            let exponents = elements.repeated(format.sign() | format.infinity());
            elements.and(fixed, fixed, exponents);
            elements.sum(target, target, register(fixed));
            elements.sum(target, target, elements.repeated(format.power(-1)));
            elements.flush(target)?;

            let (large, other) = (fixed, elements.temporary()?);
            elements.and(large, value, elements.repeated(format.magnitude()));
            elements.greater(large, large, elements.repeated(limit - 1));
            elements.negative(other, value);
            elements.clear(other, other, elements.repeated(format.infinity()));
            elements.select(target, large, register(other), target);
            Ok(())
        })
    }

    /// `value` as an integer with [`POWER_FRACTION_BITS`] fraction bits. Denormals
    /// and numbers with the magnitude `limit` or more become zero.
    fn fixed_point(&mut self, target: u8, value: u8, limit: u64) -> Result<(), LowerError> {
        // 1.5 * 2^52. In a sum with it, an integer is in the low bits.
        const BIAS: u64 = 0x4338_0000_0000_0000;
        let register = Operand::Register;
        let format = self.format;
        self.scoped(|elements| {
            let (magnitude, small) = (elements.temporary()?, elements.temporary()?);
            elements.and(magnitude, value, elements.repeated(format.magnitude()));
            elements.set(small, elements.repeated(limit));
            elements.greater(small, small, register(magnitude));
            let largest_denormal = elements.repeated(elements.smallest_normal() - 1);
            elements.greater(magnitude, magnitude, largest_denormal);
            elements.and(target, value, register(small));
            elements.and(target, target, register(magnitude));
            Ok(())
        })?;
        let scale = self.repeated(format.power(POWER_FRACTION_BITS as i32));
        self.float(MULTIPLY, target, target, scale);
        self.round(target, register(target), NEAREST);
        if format.bytes == 4 {
            self.op(VCVTPS2DQ, target, 0, register(target));
        } else {
            let bias = self.repeated(BIAS);
            self.float(ADD, target, target, bias);
            self.difference(target, target, bias);
        }
        Ok(())
    }

    fn reciprocal_of(
        &mut self,
        target: u8,
        value: u8,
        function: Quadratic,
        single: bool,
    ) -> Result<(), LowerError> {
        /// Fraction bits of the argument.
        const FRACTION_BITS: u32 = 30;
        let register = Operand::Register;
        let format = self.format;
        let fraction_bits = format.fraction_bits();
        let bias = format.bias() as u64;
        let infinity = self.repeated(format.infinity());
        let smallest_normal = self.repeated(self.smallest_normal());
        if format.bytes == 4 {
            self.shift_left(target, value, FRACTION_BITS - fraction_bits);
        } else {
            self.shift_right(target, value, fraction_bits - FRACTION_BITS);
        }
        self.significand(target, function, single)?;
        self.scoped(|elements| {
            let (exponent, other) = (elements.temporary()?, elements.temporary()?);
            if format.bytes == 8 {
                // The function of an exact power of two, or of four for the square
                // root, is slightly less than one. The rounding of the FP32 forms
                // corrects that.
                let one = elements.smallest_normal();
                let (relevant, exact) = if function == Quadratic::Reciprocal {
                    (one - 1, 0)
                } else {
                    // The bias is odd.
                    (2 * one - 1, one)
                };
                elements.and(other, value, elements.repeated(relevant));
                elements.equal(other, other, elements.repeated(exact));
                elements.select(target, other, elements.repeated(2 * one), target);
            }

            // The implicit bit of the significand adds one to the exponent.
            let largest = if function == Quadratic::Reciprocal {
                elements.and(exponent, value, infinity);
                2 * bias - 2
            } else {
                elements.sum(exponent, value, smallest_normal);
                elements.shift_right(exponent, exponent, 1);
                elements.and(exponent, exponent, infinity);
                bias - 2 + bias.div_ceil(2)
            };
            elements.sum(target, target, elements.repeated(largest << fraction_bits));
            elements.difference(target, target, register(exponent));

            let (zero, signed_infinity) = (exponent, other);
            if function == Quadratic::Reciprocal {
                // This includes the reciprocals of infinities.
                elements.flush(target)?;
                elements.and(other, value, elements.repeated(format.sign()));
                elements.or(target, target, register(other));
            } else {
                elements.equal(other, value, infinity);
                elements.clear(target, other, register(target));
                elements.negative(other, value);
                let default_nan = format.sign() | format.infinity() | format.quiet();
                elements.select(target, other, elements.repeated(default_nan), target);
                elements.and(other, value, elements.repeated(format.sign()));
            }
            elements.or(signed_infinity, other, infinity);
            elements.scoped(|elements| {
                let magnitude = elements.temporary()?;
                elements.and(magnitude, value, elements.repeated(format.magnitude()));
                elements.set(zero, smallest_normal);
                elements.greater(zero, zero, register(magnitude));
                Ok(())
            })?;
            elements.select(target, zero, register(signed_infinity), target);
            Ok(())
        })
    }

    /// Clear the lanes below the smallest normal number. Their integers can be
    /// negative.
    fn flush(&mut self, target: u8) -> Result<(), LowerError> {
        self.scoped(|elements| {
            let normal = elements.temporary()?;
            let largest_denormal = elements.repeated(elements.smallest_normal() - 1);
            elements.greater(normal, target, largest_denormal);
            elements.and(target, target, Operand::Register(normal));
            Ok(())
        })
    }

    /// Replace the arguments in `target`, which can have other bits above them, by
    /// the significands of the results. The implicit bit is at its position in the
    /// format of the results.
    fn significand(
        &mut self,
        target: u8,
        function: Quadratic,
        single: bool,
    ) -> Result<(), LowerError> {
        let register = Operand::Register;
        let low_doublewords = qwords(0xFFFF_FFFF);
        let long = self.long;
        let excess_bits = function.excess_bits();
        let argument_bits = POSITION_BITS + function.index_bits();
        self.and(target, target, self.repeated((1 << argument_bits) - 1));
        if self.format.bytes == 8 {
            self.split.evaluate_quadratic(function, target, long)?;
            if function == Quadratic::Power {
                // The results only have the precision of FP32.
                self.split.round_quadwords(target, excess_bits, long)?;
                self.shift_left(target, target, excess_bits - 1);
            }
            return Ok(());
        }

        self.split.scoped(|split| {
            let odd = split.temporary()?;
            if !single {
                split.op(VPSHIFTQ, long, RIGHT, odd, register(target), Some(32));
            }
            split.op(VPAND, long, target, target, low_doublewords, None);
            split.evaluate_quadratic(function, target, long)?;
            split.round_quadwords(target, excess_bits, long)?;
            if !single {
                split.evaluate_quadratic(function, odd, long)?;
                split.round_quadwords(odd, excess_bits, long)?;
                split.op(VPSHIFTQ, long, LEFT, odd, register(odd), Some(32));
                split.op(VPOR, long, target, target, register(odd), None);
            }
            Ok(())
        })
    }

    /// Record the exceptions of the results in `target`. A result that is not a
    /// number or infinite without being the operand comes with an exception.
    fn report_exceptions(
        &mut self,
        target: u8,
        value: u8,
        function: Quadratic,
        report: Report,
    ) -> Result<(), LowerError> {
        let register = Operand::Register;
        let format = self.format;
        self.scoped(|elements| {
            let (flags, other) = (elements.temporary()?, elements.temporary()?);
            let infinity = elements.repeated(format.infinity());
            elements.and(other, target, elements.repeated(format.magnitude()));
            elements.equal(flags, other, infinity);
            let infinite = elements.repeated(function.infinite_exception().into());
            elements.and(flags, flags, infinite);
            elements.greater(other, other, infinity);
            elements.and(other, other, elements.repeated(INVALID.into()));
            elements.or(flags, flags, register(other));
            elements.equal(other, target, register(value));
            elements.clear(flags, other, register(flags));
            for selected in report.selected.into_iter().flatten() {
                elements.and(flags, flags, selected);
            }
            elements.or(report.status, report.status, register(flags));
            Ok(())
        })
    }
}
