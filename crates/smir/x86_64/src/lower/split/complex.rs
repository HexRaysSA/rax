//! FP16 complex products.
//!
//! A pair of words is a complex number with its real part below. The
//! instructions consist of two steps, each with one rounding: the products with
//! the real part of the second factor, then those with its imaginary part. Both
//! run in FP32, see [`super::fp16`].

use super::emit::{Operand, Split, VMOVDQU_LOAD, VPAND, Vex, constant, memory_operand, vex};
use super::encoding::Evex;
use super::fp16::{Denormals, SIGN, Signs};
use crate::LowerError;

const VPSHUFLW: Vex = vex(1, 3, 0x70);
const VPSHUFHW: Vex = vex(1, 2, 0x70);
const VPBLENDW: Vex = vex(3, 1, 0x0E);
const VBLENDPS: Vex = vex(3, 1, 0x0C);
const VMULPS: Vex = vex(1, 0, 0x59);
const FMADD231: u8 = 0xB8;
const VFMADD231PS: Vex = vex(2, 1, FMADD231);
const VFNMADD231PS: Vex = vex(2, 1, 0xBC);

/// Orders of the words of two pairs.
const REAL_PARTS: u8 = 0xA0;
const IMAGINARY_PARTS: u8 = 0xF5;
const EXCHANGED: u8 = 0xB1;

#[derive(Clone, Copy, Debug)]
pub(super) struct Complex {
    /// The destination is an addend.
    accumulate: bool,
    /// The second factor is conjugated.
    conjugate: bool,
    scalar: bool,
}

/// `VFMULCPH`, `VFCMULCPH`, `VFMADDCPH`, `VFCMADDCPH` and their scalar forms.
pub(super) fn complex(insn: &Evex) -> Option<Complex> {
    if insn.map != 6 || insn.w || insn.pp < 2 {
        return None;
    }
    let (accumulate, scalar) = match insn.opcode {
        0x56 => (true, false),
        0x57 => (true, true),
        0xD6 => (false, false),
        0xD7 => (false, true),
        _ => return None,
    };
    Some(Complex {
        accumulate,
        conjugate: insn.pp == 3,
        scalar,
    })
}

impl Complex {
    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(self, insn: &Evex) -> u32 {
        if self.scalar || insn.b {
            4
        } else {
            insn.vector_bytes()
        }
    }
}

impl Split<'_> {
    pub(super) fn complex_product(&mut self, complex: Complex) -> Result<(), LowerError> {
        let overrides = self.insn.overrides_mxcsr();
        let rounding = self.insn.length;
        if complex.scalar {
            // The vector length is ignored, or holds the rounding mode.
            self.insn.b = false;
            self.insn.length = 0;
        }
        if overrides {
            self.override_mxcsr(Some(rounding))?;
        }
        self.scoped(|split| {
            let denormals = split.start_denormals(overrides)?;
            if !complex.scalar {
                split.each_half(4, |split, half| {
                    split.complex_result(complex, half, denormals)
                })?;
                return split.record_denormals(denormals);
            }
            let value = split.complex_result(complex, 0, denormals)?;
            split.record_denormals(denormals)?;
            split.scoped(|split| {
                let upper = split.load(split.first(0))?;
                let low = Operand::Register(value);
                split.op(VPBLENDW, false, value, upper, low, Some(3));
                Ok(())
            })?;
            let mask = split.low_mask(4)?;
            split.commit_scalar(value, mask)
        })?;
        if overrides {
            self.restore_mxcsr();
        }
        Ok(())
    }

    /// Words of the result for one half in a temporary. Unselected pairs are
    /// zero, so that they raise no exceptions.
    fn complex_result(
        &mut self,
        complex: Complex,
        half: usize,
        denormals: Denormals,
    ) -> Result<u8, LowerError> {
        let Complex {
            accumulate,
            conjugate,
            scalar,
        } = complex;
        let result = self.temporary()?;
        self.scoped(|split| {
            let is_repeated = split.insn.memory && split.insn.b;
            let second = if !scalar {
                split.second(4)?[half]
            } else if split.insn.memory {
                memory_operand(0)
            } else {
                split.half(split.insn.rm, 0)
            };
            let sources = [split.first(half), second, split.half(split.insn.reg, half)];
            let count = if accumulate { 3 } else { 2 };
            let selects = scalar || split.insn.mask != 0;
            // The second step replaces the old destination.
            let mut words = [result; 3];
            let mut in_guest_register = [false; 2];
            for (index, &source) in sources.iter().enumerate().take(2) {
                words[index] = match source {
                    Operand::Register(register) if index == 1 && is_repeated => register,
                    Operand::Register(register) if !selects => {
                        in_guest_register[index] = true;
                        register
                    }
                    _ if !selects => split.load(source)?,
                    _ => split.temporary()?,
                };
            }
            if accumulate && !selects {
                split.half_op(VMOVDQU_LOAD, result, 0, sources[2]);
            }
            if selects {
                split.scoped(|split| {
                    let mask = split.selected_pairs(scalar, half)?;
                    for (&target, &source) in words.iter().zip(&sources).take(count) {
                        split.half_op(VPAND, target, mask, source);
                    }
                    Ok(())
                })?;
            }
            let [left, right, old] = words;

            let sum = split.temporary()?;
            split.scoped(|split| {
                let real = split.temporary()?;
                split.order_words(real, right, REAL_PARTS);
                split.each_part(scalar, sum, |split, part| {
                    let left = split.widen_half(left, part, scalar)?;
                    let real = split.widen_half(real, part, scalar)?;
                    if accumulate {
                        let old = split.widen_half(old, part, scalar)?;
                        return split.odd_fused(FMADD231, scalar, [old, left, real]);
                    }
                    let real = Operand::Register(real);
                    split.op(VMULPS, !scalar, left, left, real, None);
                    Ok(left)
                })?;
                split.note_denormals(denormals, &[left, real, old][..count], &[sum])
            })?;

            let mut ordered = [left, right];
            for (ordered, in_guest_register) in ordered.iter_mut().zip(in_guest_register) {
                if in_guest_register {
                    *ordered = split.temporary()?;
                }
            }
            let [exchanged, imaginary] = ordered;
            split.order_words(exchanged, left, EXCHANGED);
            split.order_words(imaginary, right, IMAGINARY_PARTS);
            split.each_part(scalar, result, |split, part| {
                let mut values = [0; 3];
                for (value, words) in values.iter_mut().zip([exchanged, imaginary, sum]) {
                    *value = split.widen_half(words, part, scalar)?;
                }
                split.add_alternating(!scalar, conjugate, values)
            })?;
            split.note_denormals(denormals, &[exchanged, imaginary, sum], &[result])
        })?;
        Ok(result)
    }

    /// Mask of the pairs that the writemask selects in one half. A scalar
    /// operation has one pair.
    fn selected_pairs(&mut self, scalar: bool, half: usize) -> Result<u8, LowerError> {
        if !scalar {
            return self.expand_mask(self.insn.mask, half, 4);
        }
        let pair = self.temporary()?;
        let low = constant(4, |lane| if lane == 0 { 0xFFFF_FFFF } else { 0 });
        self.op(VMOVDQU_LOAD, false, pair, 0, low, None);
        if let Some(mask) = self.low_mask(4)? {
            self.op(VPAND, false, pair, pair, Operand::Register(mask), None);
        }
        Ok(pair)
    }

    /// Order the words in every quadword.
    fn order_words(&mut self, target: u8, source: u8, order: u8) {
        self.half_op_imm(VPSHUFLW, target, 0, Operand::Register(source), order);
        self.half_op_imm(VPSHUFHW, target, 0, Operand::Register(target), order);
    }

    /// `addend - first * second` in one half of the elements and
    /// `addend + first * second` in the others, with an odd inexact result. The
    /// differences are in the even elements unless `conjugate` is set.
    fn add_alternating(
        &mut self,
        wide: bool,
        conjugate: bool,
        [first, second, addend]: [u8; 3],
    ) -> Result<u8, LowerError> {
        const EVEN: fn(u32) -> bool = |lane| lane % 2 == 0;
        const ODD: fn(u32) -> bool = |lane| lane % 2 != 0;
        const NEGATED_EVEN: Signs = Some(|lane| if EVEN(lane) { SIGN } else { 0 });
        const NEGATED_ODD: Signs = Some(|lane| if ODD(lane) { SIGN } else { 0 });

        let difference = self.temporary()?;
        let (negated, others, signs) = if conjugate {
            (ODD, EVEN, NEGATED_ODD)
        } else {
            (EVEN, ODD, NEGATED_EVEN)
        };
        self.scoped(|split| {
            let sum = split.temporary()?;
            let [left, right] = [split.temporary()?, split.temporary()?];
            for (target, insn, elements) in [
                (difference, VFNMADD231PS, negated),
                (sum, VFMADD231PS, others),
            ] {
                // The zeros in the other elements raise no exceptions.
                let mask = constant(4, |lane| if elements(lane) { 0xFFFF_FFFF } else { 0 });
                split.op(VPAND, wide, target, addend, mask, None);
                split.op(VPAND, wide, left, first, mask, None);
                split.op(VPAND, wide, right, second, mask, None);
                split.op(insn, wide, target, left, Operand::Register(right), None);
            }
            let sums = if conjugate { 0x55 } else { 0xAA };
            let sum = Operand::Register(sum);
            split.op(VBLENDPS, wide, difference, difference, sum, Some(sums));
            Ok(())
        })?;
        self.make_sum_odd(wide, difference, [first, second], addend, [signs, None])?;
        Ok(difference)
    }
}
