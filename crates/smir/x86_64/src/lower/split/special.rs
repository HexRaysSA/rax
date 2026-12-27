//! Instructions that take a number apart, scale it or classify it, minimum and
//! maximum operations with a defined result for NaNs and signed zeros, and the
//! operands of the estimates in `estimate.rs`.
//!
//! The FP16 forms compute in FP32, where every operand is a normal number and
//! every step before the last one is exact.

use super::elements::{Elements, Format, HALF_PRECISION, SINGLE_PRECISION};
use super::emit::{Operand, Split, VPAND, Vex, constant, dwords, vex};
use super::encoding::Evex;
use super::fp16::Denormals;
use crate::LowerError;

pub(super) const ADD: u8 = 0x58;
pub(super) const MULTIPLY: u8 = 0x59;
const SUBTRACT: u8 = 0x5C;
const MINIMUM: u8 = 0x5D;
const MAXIMUM: u8 = 0x5F;
const SQUARE_ROOT: u8 = 0x51;

const VPMAXSD: Vex = vex(2, 1, 0x3D);
const VPMINSD: Vex = vex(2, 1, 0x39);

/// Status flags of MXCSR.
pub(super) const INVALID: u32 = 1 << 0;
pub(super) const ZERO_DIVIDE: u32 = 1 << 2;
const UNDERFLOW: u32 = 1 << 4;
const PRECISION: u32 = 1 << 5;

/// Bits of MXCSR.
pub(super) const DAZ_BIT: u32 = 6;
pub(super) const FTZ_BIT: u32 = 15;
const FLUSH_TO_ZERO: u32 = 1 << FTZ_BIT;
const ROUNDING: u32 = 3 << 13;

/// Rounding operand of `VROUNDPS`: down, without the inexact exception.
const DOWN: u8 = 1 | EXACT;
const EXACT: u8 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Function {
    /// `VGETEXP`.
    Exponent,
    /// `VGETMANT`.
    Mantissa,
    /// `VRNDSCALE`.
    RoundScale,
    /// `VREDUCE`.
    Reduce,
    /// `VSCALEF`.
    Scale,
    /// `VRANGE`.
    Range,
    /// `VMINMAX`.
    MinMax,
    /// `VFIXUPIMM`.
    FixUp,
    /// `VFPCLASS`.
    Class,
    /// `VRCP14`.
    Reciprocal,
    /// `VRSQRT14`.
    ReciprocalRoot,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Special {
    function: Function,
    format: Format,
    scalar: bool,
}

impl Special {
    pub(super) fn raises_exceptions(self) -> bool {
        !matches!(
            self.function,
            Function::Class | Function::Reciprocal | Function::ReciprocalRoot
        )
    }

    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if self.scalar || insn.b {
            self.format.bytes
        } else {
            insn.vector_bytes()
        }
    }
}

/// Special function that `insn` computes.
pub(super) fn special(insn: &Evex) -> Option<Special> {
    let coded = Format {
        bytes: insn.wide_element(),
    };
    let format = |half: bool| if half { HALF_PRECISION } else { coded };
    let (function, format) = match (insn.map, insn.pp, insn.opcode) {
        (2 | 6, 1, 0x42 | 0x43) => (Function::Exponent, format(insn.map == 6)),
        (2 | 6, 1, 0x2C | 0x2D) => (Function::Scale, format(insn.map == 6)),
        (2, 1, 0x4C | 0x4D) => (Function::Reciprocal, coded),
        (2, 1, 0x4E | 0x4F) => (Function::ReciprocalRoot, coded),
        (3, 0, 0x08 | 0x0A) => (Function::RoundScale, HALF_PRECISION),
        (3, 1, 0x08..=0x0B) => (Function::RoundScale, coded),
        (3, 0 | 1, 0x26 | 0x27) => (Function::Mantissa, format(insn.pp == 0)),
        (3, 1, 0x50 | 0x51) => (Function::Range, coded),
        (3, 0 | 1, 0x52 | 0x53) => (Function::MinMax, format(insn.pp == 0)),
        (3, 1, 0x54 | 0x55) => (Function::FixUp, coded),
        (3, 0 | 1, 0x56 | 0x57) => (Function::Reduce, format(insn.pp == 0)),
        (3, 0 | 1, 0x66 | 0x67) => (Function::Class, format(insn.pp == 0)),
        _ => return None,
    };
    let scalar = match function {
        Function::RoundScale => insn.opcode >= 0x0A,
        _ => insn.opcode & 1 != 0,
    };
    Some(Special {
        function,
        format,
        scalar,
    })
}

impl Split<'_> {
    pub(super) fn special_function(&mut self, special: Special) -> Result<(), LowerError> {
        let Special {
            function,
            format,
            scalar,
        } = special;
        if function == Function::Class {
            return self.classify(format, scalar);
        }
        let overrides = self.insn.overrides_mxcsr();
        let rounding = self.insn.length;
        if scalar {
            // The vector length is ignored, or holds the rounding mode.
            self.insn.b = false;
            self.insn.length = 0;
        }
        if overrides {
            self.override_mxcsr((function == Function::Scale).then_some(rounding))?;
        }
        self.scoped(|split| {
            // Only FP16 operands need a check of their own for the denormal
            // exception.
            let reports_denormals = matches!(
                function,
                Function::Exponent | Function::Mantissa | Function::Scale | Function::MinMax
            );
            let ignores = overrides || format != HALF_PRECISION || !reports_denormals;
            let denormals = split.start_denormals(ignores)?;
            let state = State {
                denormals,
                status: split.start_status(overrides, special)?,
            };
            if scalar {
                let mask = split.low_mask(format.bytes)?;
                let value = split.special_result(special, 0, mask, state)?;
                split.record_denormals(denormals)?;
                split.record_status(state.status)?;
                split.insert_low_element(format, value)?;
                return split.commit_scalar(value, mask);
            }
            split.each_half(format.bytes, |split, half| {
                let mask = split.writemask(half, format.bytes)?;
                split.special_result(special, half, mask, state)
            })?;
            split.record_denormals(denormals)?;
            split.record_status(state.status)
        })?;
        if overrides {
            self.restore_mxcsr();
        }
        Ok(())
    }

    /// Put the low element of `value` below the other ones of the first source.
    fn insert_low_element(&mut self, format: Format, value: u8) -> Result<(), LowerError> {
        let upper = self.first(0);
        if format == HALF_PRECISION {
            return self.insert_low_word(value, upper);
        }
        self.scoped(|split| {
            let upper = split.load(upper)?;
            let pp = if format.bytes == 4 { 2 } else { 3 };
            let low = Operand::Register(value);
            split.op(vex(1, pp, 0x10), false, value, upper, low, None); // vmovss, vmovsd
            Ok(())
        })
    }

    /// Start to collect status flags that no floating-point instruction raises.
    fn start_status(
        &mut self,
        suppressed: bool,
        special: Special,
    ) -> Result<Option<u8>, LowerError> {
        let immediate = self.insn.immediate;
        let needed = match special.function {
            Function::FixUp => immediate != 0,
            // Only an FP16 multiple of 2^-15 can be tiny.
            Function::RoundScale => special.format == HALF_PRECISION && immediate >> 4 == 15,
            _ => false,
        };
        if suppressed || !needed {
            return Ok(None);
        }
        let status = self.temporary()?;
        self.op(
            vex(1, 1, 0xEF),
            false,
            status,
            status,
            Operand::Register(status),
            None,
        );
        Ok(Some(status))
    }

    /// Set the status flags in the 32-bit elements of `status` in MXCSR.
    fn record_status(&mut self, status: Option<u8>) -> Result<(), LowerError> {
        const VEXTRACTI128: Vex = vex(3, 1, 0x39);
        const VPSHUFD: Vex = vex(1, 1, 0x70);
        const VPOR: Vex = vex(1, 1, 0xEB);
        const VMOVD_STORE: Vex = vex(1, 1, 0x7E);
        let Some(status) = status else {
            return Ok(());
        };
        self.scoped(|split| {
            let other = split.temporary()?;
            let (flags, folded) = (Operand::Register(status), Operand::Register(other));
            split.op(VEXTRACTI128, true, status, 0, folded, Some(1));
            split.op(VPOR, false, status, status, folded, None);
            for order in [0xEE, 0x55] {
                split.op(VPSHUFD, false, other, 0, flags, Some(order));
                split.op(VPOR, false, status, status, folded, None);
            }
            let slot = Operand::Stack(0);
            split.move_stack(-16);
            split.store_mxcsr(slot);
            split.op(VPOR, false, status, status, slot, None);
            split.op(VMOVD_STORE, false, status, 0, slot, None);
            split.load_mxcsr(slot);
            split.move_stack(16);
            Ok(())
        })
    }

    /// Elements of `operand` for one half. The ones that `mask` clears are zero,
    /// and so are those above the element of a scalar operation.
    fn special_operand(
        &mut self,
        special: Special,
        operand: Operand,
        is_temporary: bool,
        mask: Option<u8>,
    ) -> Result<u8, LowerError> {
        if !special.scalar {
            return self.load_selected(operand, is_temporary, mask);
        }
        let low = low_element(special.format);
        let value = self.temporary()?;
        self.op(vex(1, 2, 0x6F), false, value, 0, low, None); // vmovdqu
        self.op(VPAND, false, value, value, operand, None);
        self.load_selected(Operand::Register(value), true, mask)
    }

    /// Elements of the result for one half in a temporary.
    fn special_result(
        &mut self,
        special: Special,
        half: usize,
        mask: Option<u8>,
        state: State,
    ) -> Result<u8, LowerError> {
        let Special {
            function,
            format,
            scalar,
        } = special;
        let immediate = self.insn.immediate;
        let long = !scalar && self.long();
        // FP32 values of eight words fill 256 bits.
        let wide = !scalar;
        let result = self.temporary()?;
        self.scoped(|split| {
            let (second, repeated) = if scalar {
                (split.scalar_source(), false)
            } else {
                let repeated = split.insn.memory && split.insn.b;
                (split.second(format.bytes)?[half], repeated)
            };
            if function == Function::FixUp {
                // An unselected element can only change the status flags.
                let table = split.load(second)?;
                let first = split.first(half);
                let value = split.special_operand(special, first, false, None)?;
                let old = split.half(split.insn.reg, half);
                let old = split.load(old)?;
                let selected = [
                    mask.map(Operand::Register),
                    scalar.then(|| low_element(format)),
                ];
                let mut elements = split.elements(format, long);
                let operands = [old, value, table];
                return elements.fix_up(result, operands, immediate, selected, state.status);
            }
            let second = split.special_operand(special, second, repeated, mask)?;
            let is_binary = matches!(
                function,
                Function::Scale | Function::Range | Function::MinMax
            );
            let first = if is_binary {
                let first = split.first(half);
                Some(split.special_operand(special, first, false, mask)?)
            } else {
                None
            };

            if let (Function::Range | Function::MinMax, Some(first)) = (function, first) {
                if format == HALF_PRECISION {
                    split.raise_for_signaling_words(scalar, &[first, second])?;
                    split.note_denormals(state.denormals, &[first, second], &[first, second])?;
                }
                let mut elements = split.elements(format, long);
                let is_range = function == Function::Range;
                return elements.select_ordered(result, first, second, immediate, is_range);
            }
            if format != HALF_PRECISION {
                let mut elements = split.elements(format, long);
                return match (function, first) {
                    (Function::Exponent, _) => elements.exponent(result, second, true),
                    (Function::Mantissa, _) => elements.mantissa(result, second, immediate, true),
                    (Function::RoundScale, _) => {
                        // Scaling a denormal raises no exception, and its result
                        // is not flushed.
                        let reported = INVALID | PRECISION;
                        elements.reporting(reported, FLUSH_TO_ZERO, 0, |elements| {
                            elements.to_grid(result, second, immediate)
                        })
                    }
                    (Function::Scale, Some(first)) => elements.scale(result, first, second),
                    (Function::Reciprocal, _) => elements.reciprocal(result, second),
                    (Function::ReciprocalRoot, _) => elements.reciprocal_root(result, second),
                    _ => elements.reduce(result, second, immediate),
                };
            }

            match (function, first) {
                (Function::Reduce, _) => {
                    // The rounding mode applies to the conversion as well.
                    let (reported, changed, control) = reduction_control(immediate);
                    let mut elements = split.elements(SINGLE_PRECISION, wide);
                    elements.reporting(reported, changed, control, |elements| {
                        elements.split.each_part(scalar, result, |split, part| {
                            let value = split.widen_half(second, part, scalar)?;
                            let reduced = split.temporary()?;
                            split.elements(SINGLE_PRECISION, wide).scoped(|elements| {
                                elements.reduce_exactly(reduced, value, immediate)
                            })?;
                            Ok(reduced)
                        })
                    })
                }
                (Function::Scale, Some(first)) => {
                    split.each_part(scalar, result, |split, part| {
                        let value = split.widen_half(first, part, scalar)?;
                        let exponent = split.widen_half(second, part, scalar)?;
                        let scaled = split.temporary()?;
                        let mut elements = split.elements(SINGLE_PRECISION, wide);
                        elements
                            .scoped(|elements| elements.scale_exactly(scaled, value, exponent))?;
                        if scalar {
                            // Only the scalar form honors MXCSR.FTZ.
                            elements.flush_tiny_half(scaled)?;
                        }
                        Ok(scaled)
                    })?;
                    // In FP32, a signaling NaN looks like a quiet one, which an
                    // infinite exponent replaces.
                    split
                        .elements(HALF_PRECISION, long)
                        .keep_signaling(result, first)?;
                    split.note_denormals(state.denormals, &[first], &[result])
                }
                _ => {
                    split.each_part(scalar, result, |split, part| {
                        let value = split.widen_half(second, part, scalar)?;
                        let number = split.temporary()?;
                        let mut elements = split.elements(SINGLE_PRECISION, wide);
                        elements.scoped(|elements| match function {
                            Function::Exponent => elements.exponent(number, value, false),
                            Function::Mantissa => {
                                elements.mantissa(number, value, immediate, false)
                            }
                            _ => {
                                elements.to_grid(number, value, immediate)?;
                                match state.status {
                                    Some(status) => {
                                        elements.note_tiny_multiples(status, number, value)
                                    }
                                    None => Ok(()),
                                }
                            }
                        })?;
                        Ok(number)
                    })?;
                    split.note_denormals(state.denormals, &[second], &[result])
                }
            }
        })?;
        Ok(result)
    }

    /// Raise the invalid exception for signaling FP16 NaNs.
    fn raise_for_signaling_words(
        &mut self,
        scalar: bool,
        operands: &[u8],
    ) -> Result<(), LowerError> {
        let parts = if !scalar && self.long() { 2 } else { 1 };
        for &operand in operands {
            for part in 0..parts {
                self.scoped(|split| split.widen_half(operand, part, scalar))?;
            }
        }
        Ok(())
    }
}

impl<'a> Split<'a> {
    /// Vectors of 128 or 256 bits with elements of this format.
    pub(super) fn elements(&mut self, format: Format, long: bool) -> Elements<'_, 'a> {
        Elements {
            split: self,
            format,
            long,
        }
    }
}

/// Exceptions that no floating-point instruction records.
#[derive(Clone, Copy)]
struct State {
    denormals: Denormals,
    status: Option<u8>,
}

/// All ones in the lowest element.
pub(super) fn low_element(format: Format) -> Operand {
    constant(format.bytes, |lane| if lane == 0 { u64::MAX } else { 0 })
}

/// Exceptions that a reduction reports, and the bits of MXCSR that it changes
/// with their values.
fn reduction_control(immediate: u8) -> (u32, u32, u32) {
    let reported = if immediate & 8 == 0 {
        INVALID | PRECISION
    } else {
        INVALID
    };
    if immediate & 4 == 0 {
        (reported, ROUNDING, u32::from(immediate & 3) << 13)
    } else {
        (reported, 0, 0)
    }
}

impl Elements<'_, '_> {
    /// `value` with denormals scaled to normal numbers, and the integers by which
    /// this raises the exponents. Raises the denormal exception, except in the
    /// lanes `excluded`, which have no defined value if they are denormal.
    fn normalize(&mut self, value: u8, excluded: Option<u8>) -> Result<(u8, u8), LowerError> {
        let register = Operand::Register;
        let distance = 8 * self.format.bytes;
        let infinity = self.repeated(self.format.infinity());
        let small = self.temporary()?;
        self.and(small, value, infinity);
        self.equal(small, small, self.repeated(0));
        let normal = self.temporary()?;
        self.and(normal, small, register(value));
        if let Some(excluded) = excluded {
            self.clear(normal, excluded, register(normal));
        }
        let scale = self.repeated(self.format.power(distance as i32));
        self.float(MULTIPLY, normal, normal, scale);
        self.select(normal, small, register(normal), value);
        self.and(small, small, self.repeated(u64::from(distance)));
        Ok((normal, small))
    }

    /// The integral exponent of `value` as a number.
    fn exponent(&mut self, target: u8, value: u8, has_denormals: bool) -> Result<(), LowerError> {
        let format = self.format;
        let register = Operand::Register;
        let infinity = self.repeated(format.infinity());
        // Infinities become positive, and NaNs quiet.
        let special = self.temporary()?;
        self.and(special, value, infinity);
        self.equal(special, special, infinity);
        let (normal, distance) = if has_denormals {
            let (normal, distance) = self.normalize(value, None)?;
            (normal, Some(distance))
        } else {
            (value, None)
        };
        self.and(target, normal, self.repeated(format.magnitude()));
        let zero = self.temporary()?;
        self.equal(zero, target, self.repeated(0));
        self.shift_right(target, target, format.fraction_bits());
        if let Some(distance) = distance {
            self.subtract(target, target, register(distance));
        }
        self.subtract(target, target, self.repeated(format.bias() as u64));
        self.number_from_integer(target, target);
        let negative_infinity = self.repeated(format.sign() | format.infinity());
        self.select(target, zero, negative_infinity, target);
        self.clear(target, special, register(target));
        self.and(special, special, register(value));
        self.float(MULTIPLY, special, special, register(special));
        self.or(target, target, register(special));
        Ok(())
    }

    /// The significand of `value` in the interval that the immediate selects.
    fn mantissa(
        &mut self,
        target: u8,
        value: u8,
        immediate: u8,
        has_denormals: bool,
    ) -> Result<(), LowerError> {
        let format = self.format;
        let register = Operand::Register;
        let force_positive = immediate & 4 != 0;
        let rejects_negative = immediate & 8 != 0;
        let one = self.repeated(format.one());
        let half = self.repeated(format.power(-1));

        // Quiet NaNs, or the root of a negative number, which is the indefinite
        // value with the invalid exception unless the number counts as zero.
        let excluded = self.temporary()?;
        let quiet = self.temporary()?;
        self.nan(excluded, value);
        if rejects_negative {
            self.negative(quiet, value);
            self.or(excluded, excluded, register(quiet));
            self.and(quiet, excluded, register(value));
            self.float(SQUARE_ROOT, quiet, 0, register(quiet));
        } else {
            self.and(quiet, excluded, register(value));
            self.float(ADD, quiet, quiet, register(quiet));
        }
        let mut normal = self.temporary()?;
        self.clear(normal, excluded, register(value));
        if rejects_negative {
            self.nan(excluded, quiet);
        }
        if has_denormals {
            (normal, _) = self.normalize(normal, None)?;
        }

        let other = self.temporary()?;
        let fraction = self.repeated(format.fraction());
        let interval = immediate & 3;
        match interval {
            0 => {
                self.and(target, normal, fraction);
                self.or(target, target, one);
            }
            1 => {
                // An odd exponent is even with the bias.
                let last = format.fraction() | 1 << format.fraction_bits();
                self.and(target, normal, self.repeated(last));
                self.add(target, target, half);
            }
            2 => {
                self.and(target, normal, fraction);
                self.or(target, target, half);
            }
            _ => {
                // Halve a significand from 1.5 on.
                self.and(target, normal, fraction);
                self.and(other, normal, self.repeated(format.quiet()));
                self.shift_left(other, other, 1);
                self.or(target, target, one);
                self.subtract(target, target, register(other));
            }
        }
        if matches!(interval, 1 | 2) {
            // Zeros and infinities become one.
            let is_one = self.temporary()?;
            self.and(other, normal, self.repeated(format.magnitude()));
            self.equal(is_one, other, self.repeated(0));
            self.equal(other, other, self.repeated(format.infinity()));
            self.or(is_one, is_one, register(other));
            self.select(target, is_one, one, target);
        }
        if !force_positive {
            self.and(other, value, self.repeated(format.sign()));
            self.or(target, target, register(other));
        }
        self.select(target, excluded, register(quiet), target);
        Ok(())
    }

    /// Round to a multiple of 2^-M, where M is `immediate[7:4]`. The other bits
    /// are the rounding operand of `VROUNDPS`.
    fn to_grid(&mut self, target: u8, value: u8, immediate: u8) -> Result<(), LowerError> {
        let format = self.format;
        let register = Operand::Register;
        let scale = i32::from(immediate >> 4);
        // Integers without fraction bits, infinities and NaNs.
        let integral = self.temporary()?;
        let last = format.power(format.fraction_bits() as i32) - 1;
        self.and(integral, value, self.repeated(format.magnitude()));
        self.greater(integral, integral, self.repeated(last));
        self.clear(target, integral, register(value));
        if scale != 0 {
            let factor = self.repeated(format.power(scale));
            self.float(MULTIPLY, target, target, factor);
        }
        self.round(target, register(target), immediate & 0x0F);
        if scale != 0 {
            let factor = self.repeated(format.power(-scale));
            self.float(MULTIPLY, target, target, factor);
        }
        // The sum with zero makes a NaN quiet.
        self.and(integral, integral, register(value));
        self.float(ADD, integral, integral, self.repeated(0));
        self.or(target, target, register(integral));
        Ok(())
    }

    /// Record an underflow where the multiple `number` of 2^-15 is tiny in FP16
    /// and differs from `value`.
    fn note_tiny_multiples(&mut self, status: u8, number: u8, value: u8) -> Result<(), LowerError> {
        self.scoped(|elements| {
            let register = Operand::Register;
            let format = elements.format;
            let (tiny, exact) = (elements.temporary()?, elements.temporary()?);
            elements.and(tiny, number, elements.repeated(format.magnitude()));
            elements.equal(tiny, tiny, elements.repeated(format.power(-15)));
            elements.equal(exact, number, register(value));
            elements.clear(tiny, exact, register(tiny));
            elements.and(tiny, tiny, dwords(UNDERFLOW));
            // The other elements of the register stay zero.
            elements.or(status, status, register(tiny));
            Ok(())
        })
    }

    /// The difference between `value` and its rounded value.
    fn reduce(&mut self, target: u8, value: u8, immediate: u8) -> Result<(), LowerError> {
        let (reported, changed, control) = reduction_control(immediate);
        let grid = self.temporary()?;
        let infinite = self.temporary()?;
        let finite = self.temporary()?;
        self.separate_infinities(infinite, finite, value);
        self.reporting(0, FLUSH_TO_ZERO, 0, |elements| {
            elements.to_grid(grid, finite, immediate | EXACT)
        })?;
        self.reporting(reported, changed, control, |elements| {
            elements.float(SUBTRACT, target, finite, Operand::Register(grid));
            Ok(())
        })?;
        self.clear(target, infinite, Operand::Register(target));
        Ok(())
    }

    /// As [`Self::reduce`] for FP16 values, whose difference is exact in FP32.
    fn reduce_exactly(&mut self, target: u8, value: u8, immediate: u8) -> Result<(), LowerError> {
        let infinite = self.temporary()?;
        let finite = self.temporary()?;
        self.separate_infinities(infinite, finite, value);
        self.to_grid(target, finite, immediate | EXACT)?;
        self.float(SUBTRACT, target, finite, Operand::Register(target));
        self.clear(target, infinite, Operand::Register(target));
        Ok(())
    }

    /// The lanes with an infinity, and `value` with zeros in these lanes.
    fn separate_infinities(&mut self, infinite: u8, finite: u8, value: u8) {
        self.and(infinite, value, self.repeated(self.format.magnitude()));
        self.equal(infinite, infinite, self.repeated(self.format.infinity()));
        self.clear(finite, infinite, Operand::Register(value));
    }

    /// `value` * 2^floor(`exponent`). The product of the significand and two
    /// powers of two is inexact in its last step only.
    fn scale(&mut self, target: u8, value: u8, exponent: u8) -> Result<(), LowerError> {
        let format = self.format;
        let register = Operand::Register;
        let largest = 2 * format.bias() as u64;
        let one = self.repeated(format.one());
        let infinity = self.repeated(format.infinity());
        // The factors are `significand`, `target` and `power`.
        let special = self.temporary()?;
        let significand = self.temporary()?;
        let power = self.temporary()?;
        self.scoped(|elements| {
            let unusual = elements.temporary()?;
            let steps = elements.temporary()?;
            elements.integral_exponent(unusual, steps, exponent);
            // A NaN in `exponent` prevents the denormal exception.
            let nan = elements.temporary()?;
            elements.nan(nan, exponent);
            let (normal, distance) = elements.normalize(value, Some(nan))?;
            elements.and(power, normal, infinity);
            elements.equal(special, power, infinity);
            elements.or(special, special, register(unusual));
            elements.equal(nan, power, elements.repeated(0));
            elements.or(special, special, register(nan));
            elements.shift_right(power, power, format.fraction_bits());
            elements.subtract(power, power, register(distance));
            elements.add(power, power, register(steps));
            let kept = elements.repeated(format.sign() | format.fraction());
            elements.and(significand, normal, kept);
            elements.or(significand, significand, one);
            Ok(())
        })?;
        // Divide the exponent, which has a bias, into two that normal powers of
        // two can have. A larger or smaller sum gives the same result.
        let (lowest, highest) = (self.repeated(1), self.repeated(largest));
        self.op(VPMAXSD, target, power, lowest);
        self.op(VPMINSD, target, target, highest);
        self.subtract(power, power, register(target));
        self.add(power, power, self.repeated(format.bias() as u64));
        self.op(VPMAXSD, power, power, lowest);
        self.op(VPMINSD, power, power, highest);
        self.shift_left(target, target, format.fraction_bits());
        self.shift_left(power, power, format.fraction_bits());

        // The other lanes multiply the operand by zero, infinity, one or a NaN.
        self.scoped(|elements| {
            let unusual = elements.temporary()?;
            let factor = elements.temporary()?;
            let other = elements.temporary()?;
            elements.and(unusual, exponent, infinity);
            elements.equal(unusual, unusual, infinity);
            elements.set(factor, one);
            elements.select(factor, unusual, register(exponent), factor);
            let negative_infinity = elements.repeated(format.sign() | format.infinity());
            elements.equal(other, exponent, negative_infinity);
            elements.clear(factor, other, register(factor));
            elements.select(target, special, register(factor), target);
            elements.select(power, special, one, power);
            elements.select(significand, special, register(value), significand);
            // An infinite exponent replaces a quiet NaN.
            elements.nan(other, exponent);
            elements.clear(unusual, other, register(unusual));
            elements.quiet_nan(other, factor, value)?;
            elements.and(other, other, register(unusual));
            elements.select(significand, other, one, significand);
            Ok(())
        })?;
        self.float(MULTIPLY, target, significand, register(target));
        self.float(MULTIPLY, target, target, register(power));
        Ok(())
    }

    /// The lanes in which `exponent` is not finite, and the integers
    /// floor(`exponent`) for the other ones, limited in size.
    fn integral_exponent(&mut self, unusual: u8, steps: u8, exponent: u8) {
        let register = Operand::Register;
        let infinity = self.repeated(self.format.infinity());
        self.and(unusual, exponent, infinity);
        self.equal(unusual, unusual, infinity);
        self.round(steps, register(exponent), DOWN);
        self.clear(steps, unusual, register(steps));
        // Larger than the distance between any two exponents.
        let (highest, lowest) = if self.format.bytes == 4 {
            let limit = 512.0f32;
            (dwords(limit.to_bits()), dwords((-limit).to_bits()))
        } else {
            let limit = 4096.0f64;
            (
                self.repeated(limit.to_bits()),
                self.repeated((-limit).to_bits()),
            )
        };
        self.float(MINIMUM, steps, steps, highest);
        self.float(MAXIMUM, steps, steps, lowest);
        if self.format.bytes == 4 {
            self.op(vex(1, 1, 0x5B), steps, 0, register(steps)); // vcvtps2dq
        } else {
            // The low half of the sum with 1.5 * 2^52 is the integer.
            const BIAS: u64 = 0x4338_0000_0000_0000;
            self.float(ADD, steps, steps, self.repeated(BIAS));
        }
    }

    /// The lanes in which `value` is a quiet NaN. `free` changes.
    fn quiet_nan(&mut self, target: u8, free: u8, value: u8) -> Result<(), LowerError> {
        let quiet = self.repeated(self.format.quiet());
        self.nan(target, value);
        self.and(free, value, quiet);
        self.equal(free, free, quiet);
        self.and(target, target, Operand::Register(free));
        Ok(())
    }

    /// As [`Self::scale`] for FP16 values, whose product is exact in FP32.
    fn scale_exactly(&mut self, target: u8, value: u8, exponent: u8) -> Result<(), LowerError> {
        let format = self.format;
        let register = Operand::Register;
        let one = self.repeated(format.one());
        let unusual = self.temporary()?;
        let factor = self.temporary()?;
        let other = self.temporary()?;
        self.integral_exponent(unusual, factor, exponent);
        // Every larger or smaller power overflows or vanishes as well.
        self.op(VPMINSD, factor, factor, dwords(64));
        self.op(VPMAXSD, factor, factor, dwords(-64i32 as u32));
        self.add(factor, factor, self.repeated(format.bias() as u64));
        self.shift_left(factor, factor, format.fraction_bits());
        self.select(factor, unusual, register(exponent), factor);
        let negative_infinity = self.repeated(format.sign() | format.infinity());
        self.equal(other, exponent, negative_infinity);
        self.clear(factor, other, register(factor));
        // An infinite exponent replaces a NaN.
        self.nan(other, exponent);
        self.clear(unusual, other, register(unusual));
        self.nan(other, value);
        self.and(other, other, register(unusual));
        self.select(target, other, one, value);
        self.float(MULTIPLY, target, target, register(factor));
        Ok(())
    }

    /// Replace values that are denormal in FP16 by zero if MXCSR.FTZ is set.
    fn flush_tiny_half(&mut self, value: u8) -> Result<(), LowerError> {
        self.scoped(|elements| {
            let register = Operand::Register;
            let format = elements.format;
            let magnitude = elements.repeated(format.magnitude());
            let tiny = elements.temporary()?;
            let (size, other) = (elements.temporary()?, elements.temporary()?);
            elements.control_bit(tiny, FTZ_BIT);
            elements.and(size, value, magnitude);
            elements.set(other, elements.repeated(format.power(-14)));
            elements.greater(other, other, register(size));
            elements.and(tiny, tiny, register(other));
            elements.greater(size, size, elements.repeated(0));
            elements.and(tiny, tiny, register(size));
            // The host flushes this product and records it.
            elements.and(other, tiny, elements.repeated(format.power(-126)));
            let half = elements.repeated(format.power(-1));
            elements.float(MULTIPLY, other, other, half);
            elements.and(tiny, tiny, magnitude);
            elements.clear(value, tiny, register(value));
            Ok(())
        })
    }

    /// Put the quiet form of a signaling NaN in `operand` into `target`.
    fn keep_signaling(&mut self, target: u8, operand: u8) -> Result<(), LowerError> {
        self.scoped(|elements| {
            let (signaling, other) = (elements.temporary()?, elements.temporary()?);
            let nan = elements.temporary()?;
            elements.nan(nan, operand);
            elements.signaling(signaling, operand, nan);
            elements.or(other, operand, elements.repeated(elements.format.quiet()));
            elements.select(target, signaling, Operand::Register(other), target);
            Ok(())
        })
    }

    /// The lanes in which `value` is a signaling NaN. `nan` are those with a NaN.
    pub(super) fn signaling(&mut self, target: u8, value: u8, nan: u8) {
        self.and(target, value, self.repeated(self.format.quiet()));
        self.equal(target, target, self.repeated(0));
        self.and(target, target, Operand::Register(nan));
    }
}
