//! Conversions between numbers and integers of instructions that keep their A64
//! encoding, which [`super::encoded_float`] and [`super::encoded_half`] decode.

use crate::ir::ops::X86SsePrefix;
use crate::ir::types::OpWidth;
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::*;
use super::encoded_float::{BELOW_2_31, BELOW_2_63, SCALAR_DOUBLE};
use super::encoded_instruction::Word;
use super::float::{Extent, FloatShape};
use super::float_convert::{DOWN, NEAREST, Rounding, TRUNCATE, ToInteger};
use super::vector::splat;
use super::{ACC, Aarch64X86_64Lowerer, B0};

impl Aarch64X86_64Lowerer {
    /// Convert the source to fixed-point numbers, a scalar in `ACC` and a vector
    /// in `X2`. Adds the jumps for numbers that need the CPU to `slow`.
    pub(super) fn emit_to_fixed_point(
        &mut self,
        word: Word,
        shape: FloatShape,
        conversion: ToInteger,
        fraction: u8,
        slow: &mut Vec<usize>,
    ) -> Result<(), LowerError> {
        let mut source = self.read_float(word.vn(), shape, X0)?;
        if fraction != 0 {
            // The product is exact, and finite for every number in range.
            slow.push(self.emit_magnitude_check(shape, source, BELOW_2_63));
            self.load_constant(X1, shape.power_of_two(fraction.into()));
            self.vector_op(MUL.with_prefix(shape.prefix()), X0, source, X1);
            source = X0;
        } else {
            self.emit_report_subnormal(shape, source);
        }
        match (shape.extent, shape.double) {
            (Extent::Scalar, _) => {
                slow.extend(self.emit_scalar_to_integer(shape, conversion, source));
            }
            (_, true) => {
                slow.extend(self.emit_scalar_to_integer(SCALAR_DOUBLE, conversion, source));
                self.asm().emit_mov_rr(B0, ACC, OpWidth::W64);
                self.vector_op(PUNPCKHQDQ, X0, source, source);
                slow.extend(self.emit_scalar_to_integer(SCALAR_DOUBLE, conversion, X0));
                self.gpr_to_vector(X2, B0);
                self.gpr_to_vector(X3, ACC);
                self.sse(PUNPCKLQDQ, X2, X3);
            }
            (_, false) => {
                let limited = !conversion.signed || conversion.rounding == Rounding::TiesAway;
                let limit = limited.then_some(BELOW_2_31);
                self.emit_words_from_singles(shape, conversion, source, limit, slow);
            }
        }
        Ok(())
    }

    /// Set `X2` to the elements of `source`, which are F32, as integers. The CPU
    /// converts numbers whose magnitude is larger than `limit`, which is required
    /// for unsigned integers and [`Rounding::TiesAway`].
    pub(super) fn emit_words_from_singles(
        &mut self,
        shape: FloatShape,
        conversion: ToInteger,
        source: PhysReg,
        limit: Option<u32>,
        slow: &mut Vec<usize>,
    ) {
        let ToInteger {
            signed, rounding, ..
        } = conversion;
        if let Some(limit) = limit {
            slow.push(self.emit_magnitude_check(shape, source, [limit, 0]));
        }
        if !signed {
            // The host converts to signed words only.
            slow.push(self.emit_jump_if_any(shape, source));
        }
        let truncate = CVT_WORDS.with_prefix(X86SsePrefix::Rep);
        match rounding.immediate(self.controls) {
            Some(TRUNCATE) => self.sse(truncate, X2, source),
            Some(mode) if mode == self.controls.rounding() => {
                self.sse(CVT_WORDS.with_prefix(X86SsePrefix::OpSize), X2, source);
            }
            _ => {
                self.emit_round(shape, rounding, X2, source);
                self.sse(truncate, X2, X2);
                // Records an inexact result if the source is not integral.
                self.sse(truncate, X1, source);
            }
        }
        if limit.is_none() {
            // The result is the smallest integer for every input out of range.
            self.load_constant(X3, splat(1 << 31, 4));
            self.sse(PCMPEQD, X3, X2);
            slow.push(self.emit_jump_if_any(shape, X3));
        }
    }

    /// Set `X2` to the scalar that is nearest to the integer in `ACC`. Returns
    /// the jump for unsigned integers that are too large.
    pub(super) fn emit_scalar_from_integer(
        &mut self,
        double: bool,
        width: OpWidth,
        signed: bool,
    ) -> Option<usize> {
        let mut large = None;
        let mut convert_width = width;
        if !signed && width == OpWidth::W32 {
            self.asm().emit_mov_rr(ACC, ACC, OpWidth::W32);
            convert_width = OpWidth::W64;
        } else if !signed {
            self.asm().emit_test_rr(ACC, ACC, OpWidth::W64);
            large = Some(self.emit_jcc_placeholder(X86Cond::S));
        }
        self.emit_convert_integer(double, X2, ACC, convert_width);
        large
    }

    /// Set `X2` to the numbers that are nearest to the integers in `source`,
    /// which have the width of the results. Uses `X3` and `X4`.
    pub(super) fn emit_vector_from_integer(&mut self, double: bool, signed: bool, source: PhysReg) {
        if !double && signed {
            return self.sse(CVT_WORDS, X2, source); // CVTDQ2PS
        }
        // Put each half of an integer into the fraction of a number, whose
        // exponent gives the half its place: `low = 2^p + l` and
        // `high = 2^q + h * 2^n`. The subtraction of `2^p + 2^q` from `high` is
        // exact, so the addition of `low` rounds once.
        let (halves, right, low, high) = if double {
            // p is 52 and q is 84. A signed upper half is moved by 2^63 first.
            let bias = if signed { 0x8000_0000 } else { 0 };
            let high = 0x4530_0000_0000_0000u64 | bias;
            let low = splat(0x4330_0000_0000_0000, 8);
            (splat(0xFFFF_FFFF, 8), PSRLQ_IMM, low, high)
        } else {
            // p is 23 and q is 39.
            let low = splat(0x4B00_0000, 4);
            (splat(0xFFFF, 4), PSRLD_IMM, low, 0x5300_0000)
        };
        let (bytes, half_bits, implicit) = if double {
            (8, 32, 1 << 20)
        } else {
            (4, 16, 1 << 7)
        };
        let prefix = if double {
            X86SsePrefix::OpSize
        } else {
            X86SsePrefix::None
        };
        self.load_constant(X2, halves);
        self.sse(PAND, X2, source);
        self.load_constant(X4, low);
        self.sse(POR, X2, X4);
        self.copy_vector(X3, source);
        self.vector_shift_imm(right, X3, half_bits);
        self.load_constant(X4, splat(high, bytes));
        self.sse(PXOR, X3, X4);
        self.load_constant(X4, splat(high | implicit, bytes));
        self.sse(SUB.with_prefix(prefix), X3, X4);
        self.sse(ADD.with_prefix(prefix), X2, X3);
        if self.controls.rounding() == DOWN {
            // The sum for the integer 0 is a negative zero.
            self.zero_vector(X3);
            self.sse_imm(CMP.with_prefix(prefix), X3, X2, CMP_NOT_EQUAL);
            self.sse(ANDPS, X2, X3);
        }
    }

    /// `ROUNDPS result, source`, which records an inexact result. `rounding` is
    /// not [`Rounding::TiesAway`].
    pub(super) fn emit_exact_round(
        &mut self,
        shape: FloatShape,
        rounding: Rounding,
        result: PhysReg,
        source: PhysReg,
    ) {
        let mode = rounding.immediate(self.controls);
        debug_assert!(mode.is_some());
        self.emit_host_round(shape, mode.unwrap_or(NEAREST), result, source);
    }
}
