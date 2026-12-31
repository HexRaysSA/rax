//! FP16 arithmetic, which runs in single precision.
//!
//! Every FP16 value has an exact FP32 value. The FP32 result of a sum, product,
//! quotient or square root has more than twice the precision of FP16, so that
//! rounding it again to FP16 gives the result and the exceptions of a single
//! rounding. This does not hold for a fused operation. Its inexact sums become
//! odd: the last bit of the FP32 significand then tells the second rounding on
//! which side of a tie the exact sum lies.
//!
//! FP16 instructions ignore MXCSR.DAZ and MXCSR.FTZ. No FP32 value of an FP16
//! operand or result is a denormal, so that these bits have no effect here. The
//! operands therefore need a check of their own for the denormal exception.

use super::elements::SINGLE_PRECISION;
use super::emit::{
    Operand, Split, VMOVDQU_LOAD, VPAND, VPANDN, VPBLENDVB, VPOR, VPXOR, Vex, compare_equal,
    constant, dwords, memory_operand, vex, vex_w1,
};
use super::encoding::Evex;
use super::unsupported;
use crate::LowerError;

/// `VCVTPH2PS` and `VCVTPS2PH` with the rounding mode of MXCSR.
const WIDEN: Vex = vex(2, 1, 0x13);
const NARROW: Vex = vex(3, 1, 0x1D);
const ROUND_BY_MXCSR: u8 = 4;

const VEXTRACTI128: Vex = vex(3, 1, 0x39);
const VINSERTI128: Vex = vex(3, 1, 0x38);
const VCMPPS: Vex = vex(1, 0, 0xC2);
const VADDPS: Vex = vex(1, 0, 0x58);
const VMULPS: Vex = vex(1, 0, 0x59);
const VSUBPS: Vex = vex(1, 0, 0x5C);

/// Quiet predicate of `VCMPPS`.
const NOT_EQUAL: u8 = 0x0C;
/// Signaling predicates of `VCMPPS`.
const LESS: u8 = 0x01;
const GREATER: u8 = 0x0E;

/// Sign bit of an FP32 element.
pub(super) const SIGN: u64 = 0x8000_0000;

/// Bits that change the sign of every FP32 element, for its index.
pub(super) type Signs = Option<fn(u32) -> u64>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    /// Sum, difference, product or quotient with this opcode.
    Binary(u8),
    SquareRoot,
    /// Minimum or maximum: the first operand where the predicate holds. The
    /// predicate raises the invalid exception for quiet NaNs too.
    Select(u8),
    /// Comparison with an opmask destination.
    Compare,
    /// `VUCOMISH`, `VCOMISH`.
    Flags(u8),
    /// The opcode of the FP32 instruction is the same.
    Fused(u8),
    /// `VRCPPH`, `VRCPSH`, or the reciprocal of the square root. The result is
    /// the rounded estimate of `VRCP14` or `VRSQRT14`, and MXCSR has no part in
    /// it.
    Reciprocal {
        root: bool,
    },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Half {
    operation: Operation,
    scalar: bool,
}

impl Half {
    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if self.scalar || insn.b {
            2
        } else {
            insn.vector_bytes()
        }
    }

    pub(super) fn raises_exceptions(self) -> bool {
        !matches!(self.operation, Operation::Reciprocal { .. })
    }
}

/// FP16 arithmetic of `insn`.
pub(super) fn half(insn: &Evex) -> Option<Half> {
    let operation = match (insn.map, insn.pp, insn.opcode) {
        (5, 0 | 2, 0x58 | 0x59 | 0x5C | 0x5E) => Operation::Binary(insn.opcode),
        (5, 0 | 2, 0x51) => Operation::SquareRoot,
        (5, 0 | 2, 0x5D) => Operation::Select(LESS),
        (5, 0 | 2, 0x5F) => Operation::Select(GREATER),
        (5, 0, 0x2E | 0x2F) => Operation::Flags(insn.opcode),
        (3, 0 | 2, 0xC2) => Operation::Compare,
        (6, 1, 0x96..=0x9F | 0xA6..=0xAF | 0xB6..=0xBF) => Operation::Fused(insn.opcode),
        (6, 1, 0x4C..=0x4F) => Operation::Reciprocal {
            root: insn.opcode >= 0x4E,
        },
        _ => return None,
    };
    let scalar = match operation {
        Operation::Flags(_) => true,
        Operation::Reciprocal { .. } => insn.opcode & 1 != 0,
        Operation::Fused(opcode) => opcode & 0x0F >= 9 && opcode & 1 != 0,
        _ => insn.pp == 2,
    };
    Some(Half { operation, scalar })
}

/// Words that tell where an operand is a denormal and the denormal exception has
/// not given way to one of a higher priority. `None` while the instruction
/// suppresses all exceptions.
#[derive(Clone, Copy, Debug)]
pub(super) struct Denormals(Option<u8>);

impl Split<'_> {
    pub(super) fn half_arithmetic(&mut self, half: Half) -> Result<(), LowerError> {
        let Half { operation, scalar } = half;
        let overrides = self.insn.overrides_mxcsr();
        let rounding = self.insn.length;
        if scalar {
            // The vector length is ignored, or holds the rounding mode.
            self.insn.b = false;
            self.insn.length = 0;
        }
        if overrides {
            let rounds = matches!(
                operation,
                Operation::Binary(_) | Operation::SquareRoot | Operation::Fused(_)
            );
            self.override_mxcsr(rounds.then_some(rounding))?;
        }
        self.scoped(|split| {
            let denormals = split.start_denormals(overrides || !half.raises_exceptions())?;
            match operation {
                Operation::Compare => split.half_comparison(scalar, denormals)?,
                Operation::Flags(opcode) => {
                    let (first, second) = (split.insn.reg, split.half_operand(true, 0, None)?);
                    let first = split.half(first, 0);
                    let first = split.low_word(first)?;
                    split.note_denormals(denormals, &[first, second], &[first, second])?;
                    split.record_denormals(denormals)?;
                    let first = split.widen_half(first, 0, true)?;
                    let second = split.widen_half(second, 0, true)?;
                    let second = Operand::Register(second);
                    split.op(vex(1, 0, opcode), false, first, 0, second, None);
                }
                _ if scalar => {
                    let mask = split.low_mask(2)?;
                    let value = split.half_result(operation, true, 0, mask, denormals)?;
                    split.record_denormals(denormals)?;
                    let upper = match operation {
                        Operation::Fused(_) => split.half(split.insn.reg, 0),
                        _ => split.first(0),
                    };
                    split.insert_low_word(value, upper)?;
                    split.commit_scalar(value, mask)?;
                }
                _ => {
                    split.each_half(2, |split, half| {
                        let mask = split.writemask(half, 2)?;
                        split.half_result(operation, false, half, mask, denormals)
                    })?;
                    split.record_denormals(denormals)?;
                }
            }
            Ok(())
        })?;
        if overrides {
            self.restore_mxcsr();
        }
        Ok(())
    }

    /// Put the low word of `value` below the other words of `upper`.
    pub(super) fn insert_low_word(&mut self, value: u8, upper: Operand) -> Result<(), LowerError> {
        self.scoped(|split| {
            let upper = split.load(upper)?;
            let low = Operand::Register(value);
            split.op(vex(3, 1, 0x0E), false, value, upper, low, Some(1)); // vpblendw
            Ok(())
        })
    }

    /// Temporary with the lowest word of `operand` and zeros above it.
    pub(super) fn low_word(&mut self, operand: Operand) -> Result<u8, LowerError> {
        let word = self.temporary()?;
        let low = constant(2, |lane| if lane == 0 { 0xFFFF } else { 0 });
        self.op(VMOVDQU_LOAD, false, word, 0, low, None);
        self.op(VPAND, false, word, word, operand, None);
        Ok(word)
    }

    /// The words of the register or memory operand for one half. Unselected ones
    /// are zero.
    fn half_operand(
        &mut self,
        scalar: bool,
        half: usize,
        mask: Option<u8>,
    ) -> Result<u8, LowerError> {
        let (operand, is_temporary) = if scalar {
            let operand = if self.insn.memory {
                memory_operand(0)
            } else {
                self.half(self.insn.rm, 0)
            };
            (Operand::Register(self.low_word(operand)?), true)
        } else {
            let repeated = self.insn.memory && self.insn.b;
            (self.second(2)?[half], repeated)
        };
        self.load_selected(operand, is_temporary, mask)
    }

    /// Register with the elements of `operand` that `mask` selects, and zeros
    /// elsewhere. An operand in a temporary changes in place.
    pub(super) fn load_selected(
        &mut self,
        operand: Operand,
        is_temporary: bool,
        mask: Option<u8>,
    ) -> Result<u8, LowerError> {
        let Some(mask) = mask else {
            return self.load(operand);
        };
        let kept = match operand {
            Operand::Register(register) if is_temporary => register,
            _ => self.temporary()?,
        };
        self.half_op(VPAND, kept, mask, operand);
        Ok(kept)
    }

    /// The words of the register `register` for one half, as
    /// [`Self::half_operand`] returns them.
    fn half_register(
        &mut self,
        scalar: bool,
        register: u8,
        half: usize,
        mask: Option<u8>,
    ) -> Result<u8, LowerError> {
        let mut operand = self.half(register, half);
        if scalar {
            operand = Operand::Register(self.low_word(operand)?);
        }
        self.load_selected(operand, scalar, mask)
    }

    /// Words of the result for one half in a temporary.
    fn half_result(
        &mut self,
        operation: Operation,
        scalar: bool,
        half: usize,
        mask: Option<u8>,
        denormals: Denormals,
    ) -> Result<u8, LowerError> {
        let result = self.temporary()?;
        self.scoped(|split| {
            let second = split.half_operand(scalar, half, mask)?;
            if let Operation::Reciprocal { root } = operation {
                return split.rounding_to_nearest(|split| {
                    split.each_part(scalar, result, |split, part| {
                        let value = split.widen_half(second, part, scalar)?;
                        let estimate = split.temporary()?;
                        let mut elements = split.elements(SINGLE_PRECISION, !scalar);
                        elements.scoped(|elements| {
                            if root {
                                elements.reciprocal_root(estimate, value)
                            } else {
                                elements.reciprocal(estimate, value)
                            }
                        })?;
                        elements.round_ties_away(estimate, value);
                        Ok(estimate)
                    })
                });
            }
            if operation == Operation::SquareRoot {
                split.each_part(scalar, result, |split, part| {
                    let value = split.widen_half(second, part, scalar)?;
                    // The packed form has one source.
                    let (pp, first) = if scalar { (2, value) } else { (0, 0) };
                    let source = Operand::Register(value);
                    split.op(vex(1, pp, 0x51), !scalar, value, first, source, None);
                    Ok(value)
                })?;
                return split.note_denormals(denormals, &[second], &[result]);
            }
            let first = split.half_register(scalar, split.insn.source, half, mask)?;
            match operation {
                Operation::Fused(opcode) => {
                    let old = split.half_register(scalar, split.insn.reg, half, mask)?;
                    split.half_fused(opcode, scalar, result, [old, first, second])?;
                    split.note_denormals(denormals, &[old, first, second], &[result])
                }
                Operation::Select(predicate) => {
                    split.note_denormals(denormals, &[first, second], &[first, second])?;
                    let chosen = split.half_condition(scalar, first, second, predicate)?;
                    let first = Operand::Register(first);
                    split.half_op_imm(VPBLENDVB, result, second, first, Self::field(chosen));
                    Ok(())
                }
                Operation::Binary(opcode) => {
                    let mut divisor = second;
                    if let (0x5E, Some(mask)) = (opcode, mask) {
                        // An unselected quotient must not raise exceptions.
                        divisor = split.temporary()?;
                        let one = constant(2, |_| 0x3C00);
                        split.half_op(VMOVDQU_LOAD, divisor, 0, one);
                        let selected = Operand::Register(second);
                        let selection = Self::field(mask);
                        split.half_op_imm(VPBLENDVB, divisor, divisor, selected, selection);
                    }
                    split.each_part(scalar, result, |split, part| {
                        let value = split.widen_half(first, part, scalar)?;
                        let second = split.widen_half(divisor, part, scalar)?;
                        let insn = vex(1, if scalar { 2 } else { 0 }, opcode);
                        let second = Operand::Register(second);
                        split.op(insn, !scalar, value, value, second, None);
                        Ok(value)
                    })?;
                    let mut dividend = first;
                    if opcode == 0x5E && denormals.0.is_some() {
                        // The exception of a division by zero has priority.
                        dividend = split.temporary()?;
                        let digits = constant(2, |_| 0x7FFF);
                        split.half_op(VPAND, dividend, second, digits);
                        split.half_op(compare_equal(2), dividend, dividend, dwords(0));
                        split.half_op(VPANDN, dividend, dividend, Operand::Register(first));
                    }
                    split.note_denormals(denormals, &[dividend, second], &[result])
                }
                _ => Err(unsupported("FP16 operation without a vector result")),
            }
        })?;
        Ok(result)
    }

    /// Run `body` for the FP32 vectors of one half and convert them to the words
    /// of `result`.
    pub(super) fn each_part(
        &mut self,
        scalar: bool,
        result: u8,
        mut body: impl FnMut(&mut Self, usize) -> Result<u8, LowerError>,
    ) -> Result<(), LowerError> {
        let wide = !scalar;
        for part in 0..self.parts(scalar) {
            self.scoped(|split| {
                let value = body(split, part)?;
                // The destination is in ModRM.rm.
                let rounding = Some(ROUND_BY_MXCSR);
                if part == 0 {
                    let target = Operand::Register(result);
                    split.op(NARROW, wide, value, 0, target, rounding);
                } else {
                    let upper = split.temporary()?;
                    let target = Operand::Register(upper);
                    split.op(NARROW, wide, value, 0, target, rounding);
                    split.op(VINSERTI128, true, result, result, target, Some(1));
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Number of FP32 vectors with the elements of one half.
    fn parts(&self, scalar: bool) -> usize {
        if !scalar && self.long() { 2 } else { 1 }
    }

    /// Temporary with the FP32 values of one part of `words`: eight elements, or
    /// four for a scalar operation. A signaling NaN raises its exception here.
    pub(super) fn widen_half(
        &mut self,
        words: u8,
        part: usize,
        scalar: bool,
    ) -> Result<u8, LowerError> {
        let value = self.temporary()?;
        let mut source = words;
        if part != 0 {
            let upper = Operand::Register(value);
            self.op(VEXTRACTI128, true, words, 0, upper, Some(1));
            source = value;
        }
        self.op(WIDEN, !scalar, value, 0, Operand::Register(source), None);
        Ok(value)
    }

    /// Words that are all ones where the FP32 comparison holds.
    fn half_condition(
        &mut self,
        scalar: bool,
        first: u8,
        second: u8,
        predicate: u8,
    ) -> Result<u8, LowerError> {
        let mut parts = Vec::with_capacity(2);
        for part in 0..self.parts(scalar) {
            let value = self.widen_half(first, part, scalar)?;
            self.scoped(|split| {
                let second = split.widen_half(second, part, scalar)?;
                let insn = vex(1, if scalar { 2 } else { 0 }, 0xC2);
                let second = Operand::Register(second);
                split.op(insn, !scalar, value, value, second, Some(predicate));
                Ok(())
            })?;
            parts.push(value);
        }
        self.pack_conditions(&parts, scalar)
    }

    /// Pack the all-ones and zero elements of FP32 vectors to words. The first
    /// register of `parts` is the result.
    pub(super) fn pack_conditions(&mut self, parts: &[u8], scalar: bool) -> Result<u8, LowerError> {
        const VPACKSSDW: Vex = vex(1, 1, 0x6B);
        const VPERMQ: Vex = vex_w1(3, 1, 0x00);
        let low = parts[0];
        match parts {
            &[_, high] => {
                let high = Operand::Register(high);
                self.op(VPACKSSDW, true, low, low, high, None);
                let source = Operand::Register(low);
                self.op(VPERMQ, true, low, 0, source, Some(0xD8));
            }
            _ if scalar => {
                self.op(VPACKSSDW, false, low, low, Operand::Register(low), None);
                let word = constant(2, |lane| if lane == 0 { 0xFFFF } else { 0 });
                self.op(VPAND, false, low, low, word, None);
            }
            _ => self.scoped(|split| {
                let high = Operand::Register(split.temporary()?);
                split.op(VEXTRACTI128, true, low, 0, high, Some(1));
                split.op(VPACKSSDW, false, low, low, high, None);
                Ok(())
            })?,
        }
        Ok(low)
    }

    /// `VCMPPH` and `VCMPSH`.
    fn half_comparison(&mut self, scalar: bool, denormals: Denormals) -> Result<(), LowerError> {
        let predicate = self.insn.immediate & 0x1F;
        let mut lanes = Vec::with_capacity(2);
        for half in 0..self.halves() {
            let value = self.temporary()?;
            self.scoped(|split| {
                let mask = if scalar {
                    split.low_mask(2)?
                } else {
                    split.writemask(half, 2)?
                };
                let second = split.half_operand(scalar, half, mask)?;
                let first = split.half_register(scalar, split.insn.source, half, mask)?;
                split.note_denormals(denormals, &[first, second], &[first, second])?;
                let holds = split.half_condition(scalar, first, second, predicate)?;
                match mask {
                    Some(mask) => split.half_op(VPAND, value, holds, Operand::Register(mask)),
                    None => split.half_op(VMOVDQU_LOAD, value, 0, Operand::Register(holds)),
                }
                Ok(())
            })?;
            lanes.push(value);
        }
        self.record_denormals(denormals)?;
        self.collect(2, &lanes)
    }

    /// Fused operation on the words `[old, first, second]`.
    fn half_fused(
        &mut self,
        opcode: u8,
        scalar: bool,
        result: u8,
        words: [u8; 3],
    ) -> Result<(), LowerError> {
        self.each_part(scalar, result, |split, part| {
            let mut values = [0; 3];
            for (value, word) in values.iter_mut().zip(words) {
                *value = split.widen_half(word, part, scalar)?;
            }
            split.odd_fused(opcode, scalar, values)
        })
    }

    /// Fused operation on FP32 values that FP16 can represent. An inexact result
    /// is the one of its two neighbors that is odd.
    ///
    /// The host instruction selects NaNs, raises the exceptions of the operands
    /// and finds the sign of a zero. The product of two FP16 values is exact in
    /// FP32, so that the error of the sum tells everything else. It is computed
    /// as in Knuth's algorithm, which rounds to nearest.
    ///
    /// The operands are in temporaries, which change.
    pub(super) fn odd_fused(
        &mut self,
        opcode: u8,
        scalar: bool,
        [old, first, second]: [u8; 3],
    ) -> Result<u8, LowerError> {
        let wide = !scalar;
        let value = self.temporary()?;
        self.op(VMOVDQU_LOAD, wide, value, 0, Operand::Register(old), None);
        let source = Operand::Register(second);
        self.op(vex(2, 1, opcode), wide, value, first, source, None);

        let (factors, addend) = match opcode >> 4 {
            0x9 => ([old, second], first),
            0xA => ([first, old], second),
            _ => ([first, second], old),
        };
        let product_signs: Signs = (opcode & 0x0F >= 0xC).then_some(|_| SIGN);
        let addend_signs: Signs = match opcode & 0x0F {
            // The even elements of VFMADDSUB are differences, the odd ones of
            // VFMSUBADD.
            0x6 => Some(|lane| if lane % 2 == 0 { SIGN } else { 0 }),
            0x7 => Some(|lane| if lane % 2 == 0 { 0 } else { SIGN }),
            0xA | 0xB | 0xE | 0xF => Some(|_| SIGN),
            _ => None,
        };
        self.make_sum_odd(wide, value, factors, addend, [product_signs, addend_signs])?;
        Ok(value)
    }

    /// Replace `value`, the rounded sum of `addend` and of the product of
    /// `factors`, by its odd neighbor where it is inexact. `signs` change the
    /// product and the addend. The operands are in temporaries, which change.
    pub(super) fn make_sum_odd(
        &mut self,
        wide: bool,
        value: u8,
        factors: [u8; 2],
        addend: u8,
        [product_signs, addend_signs]: [Signs; 2],
    ) -> Result<(), LowerError> {
        self.rounding_to_nearest(|split| {
            let [product, factor] = factors;
            let factor = Operand::Register(factor);
            split.op(VMULPS, wide, product, product, factor, None);
            if let Some(signs) = product_signs {
                split.op(VPXOR, wide, product, product, constant(4, signs), None);
            }
            if let Some(signs) = addend_signs {
                split.op(VPXOR, wide, addend, addend, constant(4, signs), None);
            }
            let sum = split.temporary()?;
            let error = split.temporary()?;
            let part = split.temporary()?;
            let register = Operand::Register;
            split.op(VADDPS, wide, sum, product, register(addend), None);
            // error = (product - (sum - part)) + (addend - part)
            split.op(VSUBPS, wide, part, sum, register(product), None);
            split.op(VSUBPS, wide, error, sum, register(part), None);
            split.op(VSUBPS, wide, error, product, register(error), None);
            split.op(VSUBPS, wide, part, addend, register(part), None);
            split.op(VADDPS, wide, error, error, register(part), None);
            split.make_odd(wide, value, sum, error, part);
            Ok(())
        })
    }

    /// Run `body` in a scope with all exceptions masked, rounding to nearest and
    /// without DAZ and FTZ. The exceptions that it raises are lost.
    pub(super) fn rounding_to_nearest<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, LowerError>,
    ) -> Result<T, LowerError> {
        self.with_control(0x1F80, body)
    }

    /// As [`Self::rounding_to_nearest`], with `control` in MXCSR.
    pub(super) fn with_control<T>(
        &mut self,
        control: u32,
        body: impl FnOnce(&mut Self) -> Result<T, LowerError>,
    ) -> Result<T, LowerError> {
        self.move_stack(-16);
        self.store_mxcsr(Operand::Stack(0));
        self.load_mxcsr(dwords(control));
        let result = self.scoped(body)?;
        self.load_mxcsr(Operand::Stack(0));
        self.move_stack(16);
        Ok(result)
    }

    /// Replace `value` where `error` is not zero by the odd neighbor of `sum +
    /// error`. `sum` is the nearest one. `sum`, `error` and `free` change. A NaN
    /// in `error` changes nothing.
    pub(super) fn make_odd(&mut self, wide: bool, value: u8, sum: u8, error: u8, free: u8) {
        let register = Operand::Register;
        let inexact = free;
        self.op(VCMPPS, wide, inexact, error, dwords(0), Some(NOT_EQUAL));
        // The step is 1 away from zero if both have the same sign, or else -1.
        self.op(VPXOR, wide, error, error, register(sum), None);
        self.op(vex(1, 1, 0x72), wide, 4, error, register(error), Some(31)); // vpsrad
        self.op(VPOR, wide, error, error, dwords(1), None);
        self.op(VPAND, wide, error, error, register(inexact), None);
        // An odd sum stays. vpslld and vpsrad repeat its last bit.
        let odd = inexact;
        self.op(vex(1, 1, 0x72), wide, 6, odd, register(sum), Some(31));
        self.op(vex(1, 1, 0x72), wide, 4, odd, register(odd), Some(31));
        self.op(VPANDN, wide, odd, odd, register(error), None);
        self.op(vex(1, 1, 0xFE), wide, sum, sum, register(odd), None); // vpaddd
        // `error` is still not zero where the sum is inexact.
        self.op(compare_equal(4), wide, error, error, dwords(0), None);
        let kept = register(value);
        self.op(VPBLENDVB, wide, value, sum, kept, Some(Self::field(error)));
    }

    /// Start to collect denormal operands, unless the instruction suppresses
    /// exceptions.
    pub(super) fn start_denormals(&mut self, suppressed: bool) -> Result<Denormals, LowerError> {
        if suppressed {
            return Ok(Denormals(None));
        }
        let found = self.temporary()?;
        self.op(VPXOR, false, found, found, Operand::Register(found), None);
        Ok(Denormals(Some(found)))
    }

    /// Add the elements where one of `operands` is a denormal and none of
    /// `results` a NaN. Each half adds its own elements.
    pub(super) fn note_denormals(
        &mut self,
        denormals: Denormals,
        operands: &[u8],
        results: &[u8],
    ) -> Result<(), LowerError> {
        let Denormals(Some(found)) = denormals else {
            return Ok(());
        };
        self.scoped(|split| {
            let register = Operand::Register;
            let (sum, magnitude) = (split.temporary()?, split.temporary()?);
            let limited = split.temporary()?;
            for (index, &operand) in operands.iter().enumerate() {
                // Zero becomes 0xFFFF, and the denormals come before 0x3FF.
                split.half_op(VPAND, magnitude, operand, constant(2, |_| 0x7FFF));
                split.half_op(
                    vex(1, 1, 0xFD),
                    magnitude,
                    magnitude,
                    constant(2, |_| 0xFFFF),
                );
                let largest = constant(2, |_| 0x3FE);
                split.half_op(vex(2, 1, 0x3A), limited, magnitude, largest); // vpminuw
                split.half_op(compare_equal(2), limited, limited, register(magnitude));
                if index == 0 {
                    split.half_op(VMOVDQU_LOAD, sum, 0, register(limited));
                } else {
                    split.half_op(VPOR, sum, sum, register(limited));
                }
            }
            split.exclude_nans(sum, results)?;
            split.op(VPOR, true, found, found, register(sum), None);
            Ok(())
        })
    }

    /// Clear the elements of `words` where one of `results` is a NaN.
    fn exclude_nans(&mut self, words: u8, results: &[u8]) -> Result<(), LowerError> {
        self.scoped(|split| {
            let magnitude = split.temporary()?;
            for &result in results {
                split.half_op(VPAND, magnitude, result, constant(2, |_| 0x7FFF));
                let infinity = constant(2, |_| 0x7C00);
                split.half_op(vex(1, 1, 0x65), magnitude, magnitude, infinity); // vpcmpgtw
                split.half_op(VPANDN, words, magnitude, Operand::Register(words));
            }
            Ok(())
        })
    }

    /// Record the denormal exception in MXCSR if there is an element for it.
    pub(super) fn record_denormals(&mut self, denormals: Denormals) -> Result<(), LowerError> {
        const VPSHUFD: Vex = vex(1, 1, 0x70);
        const VMOVD_LOAD: Vex = vex(1, 1, 0x6E);
        const VMOVD_STORE: Vex = vex(1, 1, 0x7E);
        const DENORMAL: u32 = 2;
        let Denormals(Some(found)) = denormals else {
            return Ok(());
        };
        self.scoped(|split| {
            let other = split.temporary()?;
            let (found_words, folded) = (Operand::Register(found), Operand::Register(other));
            if split.long() {
                split.op(VEXTRACTI128, true, found, 0, folded, Some(1));
                split.op(VPOR, false, found, found, folded, None);
            }
            for order in [0xEE, 0x55] {
                split.op(VPSHUFD, false, other, 0, found_words, Some(order));
                split.op(VPOR, false, found, found, folded, None);
            }
            // Zero if there is an element, or else all ones.
            split.op(compare_equal(4), false, found, found, dwords(0), None);
            split.op(VPANDN, false, found, found, dwords(DENORMAL), None);
            split.move_stack(-16);
            let slot = Operand::Stack(0);
            split.store_mxcsr(slot);
            split.op(VMOVD_LOAD, false, other, 0, slot, None);
            split.op(VPOR, false, found, found, folded, None);
            split.op(VMOVD_STORE, false, found, 0, slot, None);
            split.load_mxcsr(slot);
            split.move_stack(16);
            Ok(())
        })
    }
}
