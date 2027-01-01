//! Scalar binary16 operations with the F16C conversions. Hosts without them
//! compute in integers.
//!
//! Operands are converted to binary32, which is exact, and results are
//! converted back in the rounding mode of MXCSR. Binary32 has at least twice
//! the precision of binary16 plus two bits, so a sum, product, quotient or
//! square root that is rounded to binary32 first equals the result of a single
//! rounding. It is inexact in either step exactly when it is inexact.
//!
//! The product of a fused operation is exact in binary32, and the sum runs in
//! binary64. It would be rounded twice if binary64 rounded it to a value halfway
//! between two binary16 numbers. Then one of the terms would have to be such a
//! value and the other one much smaller. An addend has too few bits for that,
//! and a product in this range plus an addend of at least 2^-24 fits the 53 bits
//! of binary64.
//!
//! The conversions work on four lanes and raise the flags of all of them. The
//! other lanes of a scalar register hold a NaN box or zeros, which are exact in
//! both directions. Sums of vector elements use a register with other elements,
//! so arithmetic clears those first.

use super::encoding::{Op, Rm, op};
use super::simd::{MXCSR_MODE, PAND, POR, PXOR, float_opcode, merge_zeros, repeat, scalar};
use super::{A, Assembler};
use crate::lower::cross::riscv::engine::masm::{Cc, Farith, Fsz, Gpr, Masm, Round, Shift, Simd};

pub(super) const VCVTPH2PS: Op = op(0x66, 2, 0x13);
/// The destination is the ModRM operand.
pub(super) const VCVTPS2PH: Op = op(0x66, 3, 0x1d);
/// Zero-extends the two lowest halfwords to 64 bits.
const VPMOVZXWQ: Op = op(0x66, 2, 0x34);
const VINSERTPS: Op = op(0x66, 3, 0x21);
/// Clears every lane but the lowest.
const LOWEST_LANE: u8 = 0b1110;

impl Assembler {
    /// Convert binary16 lanes to binary32.
    pub(super) fn widen_half(&mut self, dst: Simd, src: Simd) {
        self.two(VCVTPH2PS, dst, Rm::Reg(src));
    }

    /// Convert the lowest binary16 lane to binary32 and clear the other lanes.
    fn widen_lowest_half(&mut self, dst: Simd, src: Simd) {
        self.two(VPMOVZXWQ, dst, Rm::Reg(src));
        self.widen_half(dst, dst);
    }

    /// Convert binary32 lanes to binary16.
    pub(super) fn narrow_single(&mut self, dst: Simd, src: Simd) {
        self.code
            .vex(VCVTPS2PH, src, 0, Rm::Reg(dst), &[MXCSR_MODE]);
    }

    pub(super) fn half_arithmetic(&mut self, operation: Farith, dst: Simd, a: Simd, b: Simd) {
        let code = op(scalar(Fsz::S), 1, float_opcode(operation));
        self.widen_lowest_half(4, a);
        self.widen_lowest_half(5, b);
        self.three(code, dst, 4, Rm::Reg(5));
        if let Some(merge) = merge_zeros(operation) {
            self.three(code, 4, 5, Rm::Reg(4));
            self.three(merge, dst, dst, Rm::Reg(4));
        }
        self.narrow_single(dst, dst);
    }

    pub(super) fn half_square_root(&mut self, dst: Simd, a: Simd) {
        self.widen_half(4, a);
        self.fsqrt(Fsz::S, dst, 4);
        self.narrow_single(dst, dst);
    }

    /// `dst = ±a * b ± c`. `dst` is none of the operands.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn half_fused(
        &mut self,
        negate_product: bool,
        negate_addend: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
        c: Simd,
    ) {
        const MULSS: Op = op(0xf3, 1, 0x59);
        self.widen_half(4, a);
        self.widen_half(5, b);
        self.three(MULSS, 4, 4, Rm::Reg(5));
        if negate_product {
            let sign = self.repeated(repeat(32, 1 << 31));
            self.three(PXOR, 4, 4, sign);
        }
        self.fconvert(Fsz::D, 4, Fsz::S, 4);
        self.widen_half(dst, c);
        self.fconvert(Fsz::D, dst, Fsz::S, dst);
        let combine = if negate_addend { 0x5c } else { 0x58 };
        self.three(op(scalar(Fsz::D), 1, combine), dst, 4, Rm::Reg(dst));
        self.half_from_double(dst, dst);
    }

    /// Convert the lowest binary16 lane to binary64 without F16C. A number with a
    /// binary16 significand and exponent field in the place of the ones of binary32
    /// is too small by the difference of the biases, also if it is subnormal.
    fn widen_half_with_product(&mut self, dst: Simd, src: Simd) {
        const MULSS: Op = op(0xf3, 1, 0x59);
        const SPECIAL: i32 = 0x7c00;
        /// The sign and the places of the binary16 significand and exponent.
        const PLACES: u64 = 0x8fff_e000;
        let done = self.new_label();
        self.fmov_to_gpr(false, A, src);
        self.shift_by_immediate(Shift::Shl, false, A, A, 16);
        self.shift_by_immediate(Shift::Sar, false, A, A, 3);
        self.fmov_from_gpr(false, dst, A);
        let places = self.repeated(PLACES);
        self.three(PAND, dst, dst, places);
        let bias = self.repeated(2f32.powi(127 - 15).to_bits().into());
        self.three(MULSS, dst, dst, bias);
        self.group_one(4, false, Rm::Reg(A), SPECIAL << 13);
        self.group_one(7, false, Rm::Reg(A), SPECIAL << 13);
        self.jump_if(Cc::Ne, done);
        // An infinity or a NaN has the largest exponent field in both formats.
        let infinity = self.repeated(Fsz::S.infinity());
        self.three(POR, dst, dst, infinity);
        self.bind(done);
        self.fconvert(Fsz::D, dst, Fsz::S, dst);
    }

    /// Convert between binary16 and another format.
    pub(super) fn convert_half(&mut self, dst_size: Fsz, dst: Simd, src_size: Fsz, src: Simd) {
        // The elements of vectors also need the other direction, for which a host
        // without F16C has steps.
        if !self.features.f16c && src_size == Fsz::H {
            self.widen_half_with_product(dst, src);
            if dst_size == Fsz::S {
                self.fconvert(Fsz::S, dst, Fsz::D, dst);
            }
            return;
        }
        match (dst_size, src_size) {
            (Fsz::H, Fsz::D) => self.half_from_double(dst, src),
            (Fsz::H, _) => {
                self.lowest_lane(4, src);
                self.narrow_single(dst, 4);
            }
            (Fsz::D, _) => {
                self.widen_half(4, src);
                self.fconvert(Fsz::D, dst, Fsz::S, 4);
            }
            (Fsz::S, _) => self.widen_half(dst, src),
        }
    }

    /// Copy the lowest binary32 lane and clear the others.
    fn lowest_lane(&mut self, dst: Simd, src: Simd) {
        self.code
            .vex(VINSERTPS, dst, dst, Rm::Reg(src), &[LOWEST_LANE]);
    }

    /// The first conversion keeps in its lowest bit whether it dropped a bit.
    /// Binary16 has no room for that bit, so the second one rounds once and
    /// reports an inexact result.
    fn half_from_double(&mut self, dst: Simd, src: Simd) {
        self.odd_significand(4, src);
        self.fconvert(Fsz::S, 4, Fsz::D, 4);
        self.lowest_lane(4, 4);
        self.narrow_single(dst, 4);
    }

    /// Binary32 rounds only integers of at least 2^24, which exceed the range of
    /// binary16 before and after that, and raise the same flags.
    pub(super) fn half_from_integer(&mut self, signed: bool, wide: bool, dst: Simd, src: Gpr) {
        self.convert_from_integer(signed, wide, Fsz::S, dst, src);
        self.narrow_single(dst, dst);
    }

    pub(super) fn round_half(&mut self, round: Round, inexact: bool, dst: Simd, src: Simd) {
        self.widen_half(5, src);
        self.round_to_integral_scalar(round, inexact, Fsz::S, dst, 5);
        self.narrow_single(dst, dst);
    }
}
