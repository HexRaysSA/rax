//! Conversions between lanes of floating-point numbers and integers.
//!
//! AVX2 converts lanes only between binary32 numbers and signed 32-bit
//! integers. The other formats add a constant whose lowest significand bit
//! counts whole numbers, so that the significand of the sum is the integer.

use super::A;
use super::Assembler;
use super::encoding::{Op, RSP, Rm, op};
use super::simd::{
    MOVMSKPD, MOVMSKPS, NO_PRECISION_FLAG, PAND, PANDN, PBLENDW, POR, PXOR, TRUNCATED,
    compare_equal, direction, packed, packed_sub, repeat,
};
use crate::lower::cross::riscv::engine::masm::{
    Cc, Fsz, Label, Masm, Round, Shift, Simd, conversion_limit,
};

const CVTTPS2DQ: Op = op(0xf3, 1, 0x5b);
const CVTDQ2PS: Op = op(0, 1, 0x5b);

// Predicates of CMPPS and CMPPD that are false for NaNs.
pub(super) const LESS: u8 = 0x11;
const GREATER_OR_EQUAL: u8 = 0x1d;

/// 2^52, whose lowest significand bit is worth 1.
const UNITS: f64 = (1u64 << 52) as f64;
/// 2^52 + 2^51. Adding an integer below 2^51 in magnitude keeps the exponent.
const SIGNED_UNITS: f64 = 1.5 * UNITS;
/// 2^84, whose lowest significand bit is worth 2^32.
const UPPER_UNITS: f64 = UNITS * 4_294_967_296.0;

impl Assembler {
    /// Round lanes, which are not infinite for `Round::Away`, to integral values
    /// in `xmm4`. The precision flag reports changed values unless `flag` is
    /// `NO_PRECISION_FLAG` instead of 0. Changes `xmm5`.
    pub(super) fn round_lanes(&mut self, round: Round, flag: u8, size: Fsz, src: Simd) {
        let opcode = if size == Fsz::D { 0x09 } else { 0x08 };
        let code = op(0x66, 3, opcode);
        let arithmetic = |opcode| op(packed(size), 1, opcode);
        const ADD: u8 = 0x58;
        const SUB: u8 = 0x5c;
        if let Some(direction) = direction(round) {
            self.code.vex(code, 4, 0, Rm::Reg(src), &[direction | flag]);
            return;
        }
        // Twice the exact fraction truncates to the difference from the
        // truncated value.
        self.code.vex(code, 5, 0, Rm::Reg(src), &[TRUNCATED | flag]);
        self.three(arithmetic(SUB), 4, src, Rm::Reg(5));
        self.three(arithmetic(ADD), 4, 4, Rm::Reg(4));
        let quiet = TRUNCATED | NO_PRECISION_FLAG;
        self.code.vex(code, 4, 0, Rm::Reg(4), &[quiet]);
        self.three(arithmetic(ADD), 4, 4, Rm::Reg(5));
    }

    /// Branch unless every lane is a number that converts to an integer of
    /// `bits` bits.
    #[allow(clippy::too_many_arguments)]
    fn check_convertible(
        &mut self,
        signed: bool,
        bits: u32,
        size: Fsz,
        src: Simd,
        scratch: Simd,
        invalid: Label,
    ) {
        let compare = op(packed(size), 1, 0xc2);
        let (limit, gather, all) = if size == Fsz::D {
            // The conversion below covers a smaller range than the integers.
            let limit = conversion_limit(signed, bits, size).min(UNITS / 2.0);
            (limit.to_bits(), MOVMSKPD, 0b11)
        } else {
            let limit = conversion_limit(signed, bits, size) as f32;
            (repeat(32, limit.to_bits().into()), MOVMSKPS, 0b1111)
        };
        let limit = self.repeated(limit);
        if signed {
            let sign = repeat(size.bits(), 1 << (size.bits() - 1));
            let magnitude = self.repeated(!sign);
            self.three(PAND, scratch, src, magnitude);
            self.code.vex(compare, scratch, scratch, limit, &[LESS]);
        } else {
            self.vzero(4);
            self.code
                .vex(compare, scratch, src, Rm::Reg(4), &[GREATER_OR_EQUAL]);
            self.code.vex(compare, 4, src, limit, &[LESS]);
            self.three(PAND, scratch, scratch, Rm::Reg(4));
        }
        self.two(gather, A, Rm::Reg(scratch));
        self.cmp_imm(false, A, all);
        self.jump_if(Cc::Ne, invalid);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn lanes_to_integers(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        dst: Simd,
        src: Simd,
        scratch: Simd,
        invalid: Label,
    ) {
        self.check_convertible(signed, bits, size, src, scratch, invalid);
        self.lanes_in_range_to_integers(round, signed, bits, size, dst, src);
    }

    /// Convert lanes that [`Self::check_convertible`] accepts.
    pub(super) fn lanes_in_range_to_integers(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        dst: Simd,
        src: Simd,
    ) {
        self.round_lanes(round, 0, size, src);
        if size == Fsz::D {
            let units = self.repeated(SIGNED_UNITS.to_bits());
            self.three(op(0x66, 1, 0x58), 4, 4, units);
            self.three(packed_sub(64), dst, 4, units);
            return;
        }
        if signed || bits < 32 {
            self.two(CVTTPS2DQ, dst, Rm::Reg(4));
            return;
        }
        // Convert the distance from 2^31 and set the highest bit again.
        let half = self.repeated(repeat(32, 2_147_483_648f32.to_bits().into()));
        self.code
            .vex(op(0, 1, 0xc2), 5, 4, half, &[GREATER_OR_EQUAL]);
        self.three(PAND, dst, 5, half);
        self.three(op(0, 1, 0x5c), dst, 4, Rm::Reg(dst));
        self.two(CVTTPS2DQ, dst, Rm::Reg(dst));
        self.packed_shift(Shift::Shl, 32, 5, 5, 31);
        self.three(PXOR, dst, dst, Rm::Reg(5));
    }

    pub(super) fn lanes_from_integers(&mut self, signed: bool, size: Fsz, dst: Simd, src: Simd) {
        if size == Fsz::D {
            return self.doubles_from_integers(signed, dst, src);
        }
        if signed {
            self.two(CVTDQ2PS, dst, Rm::Reg(src));
            return;
        }
        // Both halves are exact, so only their sum rounds.
        let low = self.repeated(repeat(32, 0xffff));
        self.three(PAND, 4, src, low);
        self.packed_shift(Shift::Shr, 32, 5, src, 16);
        self.two(CVTDQ2PS, 4, Rm::Reg(4));
        self.two(CVTDQ2PS, 5, Rm::Reg(5));
        let weight = self.repeated(repeat(32, 65_536f32.to_bits().into()));
        self.three(op(0, 1, 0x59), 5, 5, weight);
        self.three(op(0, 1, 0x58), dst, 4, Rm::Reg(5));
    }

    /// Both halves of an integer become the lowest significand bits of a
    /// constant. Their sum without the constants rounds once.
    fn doubles_from_integers(&mut self, signed: bool, dst: Simd, src: Simd) {
        let units = self.repeated(UNITS.to_bits());
        const UPPER_WORDS: u8 = 0b1100_1100;
        self.code.vex(PBLENDW, 4, src, units, &[UPPER_WORDS]);
        self.packed_shift(Shift::Shr, 64, 5, src, 32);
        // Inverting the sign bit of a signed integer adds 2^63.
        let (upper, combine, bias) = if signed {
            let bias = 9_223_372_036_854_775_808.0;
            (UPPER_UNITS.to_bits() | 1 << 31, PXOR, bias)
        } else {
            (UPPER_UNITS.to_bits(), POR, 0.0)
        };
        let upper = self.repeated(upper);
        self.three(combine, 5, 5, upper);
        let constants = self.repeated((UPPER_UNITS + bias + UNITS).to_bits());
        self.three(op(0x66, 1, 0x5c), 5, 5, constants);
        self.three(op(0x66, 1, 0x58), 4, 5, Rm::Reg(4));
        // Rounding down makes the sum for 0 negative.
        if signed {
            self.vzero(5);
            self.three(compare_equal(64), 5, 5, Rm::Reg(src));
            self.three(PANDN, dst, 5, Rm::Reg(4));
        } else {
            let magnitude = self.repeated(!(1 << 63));
            self.three(PAND, dst, 4, magnitude);
        }
    }
}
