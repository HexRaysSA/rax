//! NaNs, products of an infinity and zero, and conversions out of range.
//!
//! x86-64 returns another NaN than RISC-V and the smallest integer for every
//! invalid conversion. The sequences here run after an operation or a range
//! check has found such a lane, so they may be longer than the common case.

use super::conversions::LESS;
use super::encoding::*;
use super::simd::{
    MOVMSKPD, MOVMSKPS, NO_PRECISION_FLAG, PAND, PANDN, PBLENDVB, POR, PUNPCKLQDQ, PXOR,
    compare_equal, compare_greater, float_opcode, merge_zeros, packed, repeat, scalar,
};
use super::{A, Assembler};
use crate::lower::cross::riscv::engine::masm::{
    Cc, Farith, Fsz, Gpr, Label, Lane, Masm, Round, Shift, Simd,
};

/// Predicate of CMPPS and CMPPD that is true for a NaN.
const UNORDERED: u8 = 3;
/// 2^63
const HALF_OF_UNSIGNED: f64 = 9_223_372_036_854_775_808.0;

/// Smallest magnitude for which every number of the format is an integer.
fn integral_bound(size: Fsz) -> f64 {
    match size {
        Fsz::D => 2f64.powi(52),
        Fsz::S => 2f64.powi(23),
        Fsz::H => 2f64.powi(10),
    }
}

/// Bits of `value` as a binary32 or binary64 number.
fn encoded(size: Fsz, value: f64) -> u64 {
    if size == Fsz::D {
        value.to_bits()
    } else {
        u64::from((value as f32).to_bits())
    }
}

/// Smallest integer of `bits` bits and the first one above its range.
fn integer_range(signed: bool, bits: u32) -> (f64, f64) {
    if signed {
        let bound = 2f64.powi(bits as i32 - 1);
        (-bound, bound)
    } else {
        (0.0, 2f64.powi(bits as i32))
    }
}

/// Largest integer of `bits` bits.
fn largest_integer(signed: bool, bits: u32) -> u64 {
    u64::MAX >> (64 - bits + u32::from(signed))
}

impl Assembler {
    /// Operand with `value` in every lane.
    fn number(&mut self, size: Fsz, value: f64) -> Rm {
        self.repeated(repeat(size.bits(), encoded(size, value)))
    }

    /// Operand with all bits but the sign in every lane.
    fn magnitude_mask(&mut self, size: Fsz) -> Rm {
        let bits = size.bits();
        self.repeated(!repeat(bits, 1 << (bits - 1)))
    }

    /// `UCOMISS` or `UCOMISD`
    fn compare_quietly(&mut self, size: Fsz, a: Simd, b: Rm) {
        self.two(op(packed(size), 1, 0x2e), a, b);
    }

    /// `dst = mask ? set : clear` for bytes whose mask has the highest bit set.
    fn blend(&mut self, dst: Simd, mask: Simd, set: Rm, clear: Simd) {
        self.code.vex(PBLENDVB, dst, clear, set, &[mask << 4]);
    }

    /// `out` = all ones in the lanes of `value` that are NaNs. Only a signaling
    /// NaN of binary32 or binary64 raises invalid.
    fn nan_lanes(&mut self, size: Fsz, out: Simd, value: Simd) {
        if size != Fsz::H {
            return self.compare_lanes(size, UNORDERED, out, value, value);
        }
        let magnitude = self.magnitude_mask(size);
        let infinity = self.repeated(repeat(16, size.infinity()));
        self.three(PAND, out, value, magnitude);
        self.three(compare_greater(16), out, out, infinity);
    }

    /// Set the invalid flag. Changes `A`.
    fn raise_invalid(&mut self) {
        let nan = self.repeated(repeat(32, Fsz::S.canonical_nan()));
        self.two(op(scalar(Fsz::S), 1, 0x2c), A, nan);
    }

    pub(super) fn branch_if_nan_result(&mut self, size: Fsz, value: Simd, target: Label) {
        if size != Fsz::H {
            self.compare_quietly(size, value, Rm::Reg(value));
            self.code.jump_if(PARITY, target);
            return;
        }
        self.fmov_to_gpr(false, A, value);
        self.group_one(4, false, Rm::Reg(A), 0x7fff);
        self.group_one(7, false, Rm::Reg(A), size.infinity() as i32);
        self.jump_if(Cc::Ugt, target);
    }

    pub(super) fn branch_if_nan_results(&mut self, size: Fsz, values: &[Simd], target: Label) {
        let (Some(&first), Some(&last)) = (values.first(), values.last()) else {
            return;
        };
        let bits = size.bits();
        if size == Fsz::H {
            let magnitude = self.magnitude_mask(size);
            self.three(PAND, 4, first, magnitude);
            if last != first {
                self.three(PAND, 5, last, magnitude);
                self.lane_operation(Lane::MaxS, bits, 4, 4, 5);
            }
            let infinity = self.repeated(repeat(bits, size.infinity()));
            self.three(compare_greater(bits), 4, 4, infinity);
            self.gather_mask(8, A, 4);
        } else {
            self.compare_lanes(size, UNORDERED, 4, first, last);
            self.gather_mask(bits, A, 4);
        }
        self.cmp_imm(false, A, 0);
        self.jump_if(Cc::Ne, target);
    }

    pub(super) fn replace_nans(&mut self, size: Fsz, value: Simd) {
        self.nan_lanes(size, 4, value);
        let canonical = self.repeated(repeat(size.bits(), size.canonical_nan()));
        self.blend(value, 4, canonical, value);
    }

    /// Raise invalid if a lane multiplies an infinity by zero. Only the lowest
    /// lane counts for a scalar. Binary16 products are computed in a wider
    /// format, which raises the flag by itself.
    pub(super) fn check_invalid_products(
        &mut self,
        size: Fsz,
        is_scalar: bool,
        a: Simd,
        b: Simd,
        scratch: Simd,
    ) {
        if size == Fsz::H {
            return;
        }
        let bits = size.bits();
        let equal = compare_equal(bits);
        let magnitude = self.magnitude_mask(size);
        let infinity = self.repeated(repeat(bits, size.infinity()));
        let zero = self.repeated(0);
        self.three(PAND, 4, a, magnitude);
        self.three(PAND, 5, b, magnitude);
        // Where `a` is an infinity or zero, `xmm4` becomes the factor that is
        // invalid with it.
        self.three(equal, scratch, 4, infinity);
        self.three(equal, 4, 4, zero);
        self.three(POR, scratch, scratch, Rm::Reg(4));
        self.three(PAND, 4, 4, infinity);
        self.three(equal, 5, 5, Rm::Reg(4));
        self.three(PAND, 5, 5, Rm::Reg(scratch));
        let gather = if size == Fsz::D { MOVMSKPD } else { MOVMSKPS };
        self.two(gather, A, Rm::Reg(5));
        let lanes = if is_scalar {
            1
        } else {
            (1 << (128 / bits)) - 1
        };
        let valid = self.new_label();
        self.test_imm(A, lanes);
        self.jump_if(Cc::Eq, valid);
        self.raise_invalid();
        self.bind(valid);
    }

    /// Lanewise minimum or maximum where a NaN counts as the other operand. Two
    /// NaNs result in the canonical one.
    pub(super) fn number_lanes_extremum(
        &mut self,
        operation: Farith,
        size: Fsz,
        dst: Simd,
        a: Simd,
        b: Simd,
    ) {
        self.nan_lanes(size, 4, a);
        self.nan_lanes(size, 5, b);
        self.blend(4, 4, Rm::Reg(b), a);
        self.blend(5, 5, Rm::Reg(a), b);
        // A lane that still is a NaN had two of them. Zero raises no flag.
        self.nan_lanes(size, dst, 4);
        self.three(PANDN, 4, dst, Rm::Reg(4));
        self.three(PANDN, 5, dst, Rm::Reg(5));
        let canonical = self.repeated(repeat(size.bits(), size.canonical_nan()));
        self.three(PAND, dst, dst, canonical);
        let nans = Rm::At(RSP, self.private);
        self.store_simd(dst, nans, 16);
        if size == Fsz::H {
            self.half_lanes(operation, dst, 4, 5);
        } else {
            let code = op(packed(size), 1, float_opcode(operation));
            self.three(code, dst, 4, Rm::Reg(5));
            if let Some(merge) = merge_zeros(operation) {
                self.three(code, 4, 5, Rm::Reg(4));
                self.three(merge, dst, dst, Rm::Reg(4));
            }
        }
        self.three(POR, dst, dst, nans);
    }

    /// `xmm4` = `src` rounded to an integral value without an inexact flag. A
    /// NaN and an infinity remain. Changes `xmm5`.
    fn round_scalar_quietly(&mut self, round: Round, size: Fsz, src: Simd) {
        let Some(direction) = super::simd::direction(round) else {
            let done = self.new_label();
            let magnitude = self.magnitude_mask(size);
            let bound = self.number(size, integral_bound(size));
            self.vmov(4, src);
            self.three(PAND, 5, src, magnitude);
            self.compare_quietly(size, 5, bound);
            self.code.jump_if(PARITY, done);
            self.jump_if(Cc::Uge, done);
            self.round_scalar_away(size, src);
            self.bind(done);
            return;
        };
        self.round_scalar(size, 4, src, direction | NO_PRECISION_FLAG);
    }

    /// Convert a number or a NaN to an integer of `bits` bits. A number out of
    /// range becomes the nearest integer and a NaN the largest one. `dst` may be
    /// `A`. The result is sign-extended or zero-extended to at least 32 bits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn saturating_integer(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        dst: Gpr,
        size: Fsz,
        src: Simd,
    ) {
        const TRUNCATE: u8 = 0x2c;
        let wide = bits == 64 || (bits == 32 && !signed);
        let convert = op(scalar(size), 1, TRUNCATE).wide(wide);
        let (least, bound) = integer_range(signed, bits);
        let below = self.new_label();
        let above = self.new_label();
        let done = self.new_label();
        self.round_scalar_quietly(round, size, src);
        let bound = self.number(size, bound);
        self.compare_quietly(size, 4, bound);
        self.code.jump_if(PARITY, above);
        self.jump_if(Cc::Uge, above);
        let first = self.number(size, least);
        self.compare_quietly(size, 4, first);
        self.jump_if(Cc::Ult, below);
        if !signed && bits == 64 {
            // The instruction converts to signed integers only. Numbers with a
            // fraction are smaller.
            let small = self.new_label();
            let half = self.number(size, HALF_OF_UNSIGNED);
            self.compare_quietly(size, 4, half);
            self.jump_if(Cc::Ult, small);
            self.three(op(scalar(size), 1, 0x5c), 4, 4, half);
            self.two(convert, dst, Rm::Reg(4));
            // BTC sets the highest bit, which is clear.
            self.code
                .legacy(op(0, 1, 0xba).wide(true), 7, Rm::Reg(dst), &[63]);
            self.jump(done);
            self.bind(small);
        }
        // This conversion only reports whether the number has a fraction.
        self.two(convert, A, Rm::Reg(src));
        self.two(convert, dst, Rm::Reg(4));
        self.jump(done);

        let largest = largest_integer(signed, bits);
        let smallest = if signed { !largest } else { 0 };
        let register = if bits == 64 {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        };
        for (label, integer) in [(above, largest), (below, smallest)] {
            self.bind(label);
            self.raise_invalid();
            self.imm(dst, integer & register);
            self.jump(done);
        }
        self.bind(done);
    }

    /// Convert binary32 or binary64 lanes to integers of `bits` bits in lanes of
    /// the same size, with the rules of [`Self::saturating_integer`]. Changes
    /// `scratch`, which is neither `dst` nor `src`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn saturating_lanes_to_integers(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        dst: Simd,
        src: Simd,
        scratch: Simd,
    ) {
        if bits == 64 {
            for lane in 0..2 {
                let mut value = src;
                if lane == 1 {
                    self.upper_half(scratch, src);
                    value = scratch;
                }
                self.saturating_integer(round, signed, bits, A, size, value);
                self.store(A, RSP, self.private + 8 * lane, 8);
            }
            self.load_simd(dst, Rm::At(RSP, self.private), 16);
            return;
        }
        let compare = op(packed(size), 1, 0xc2);
        self.round_lanes_quietly(round, size, src, scratch);
        let (least, bound) = integer_range(signed, bits);
        let least = self.number(size, least);
        let bound = self.number(size, bound);
        self.code.vex(compare, 5, 4, least, &[LESS]);
        self.code.vex(compare, scratch, 4, bound, &[LESS]);
        // xmm4 = lanes in range, xmm5 = the limits for the others
        self.three(PANDN, 4, 5, Rm::Reg(scratch));
        let largest = self.repeated(repeat(size.bits(), largest_integer(signed, bits)));
        let limit = if signed { PXOR } else { PANDN };
        self.three(limit, 5, 5, largest);
        self.three(PANDN, scratch, 4, Rm::Reg(5));
        // The other lanes convert 0, which raises no flag.
        self.three(PAND, dst, src, Rm::Reg(4));
        let in_range = self.new_label();
        self.gather_mask(size.bits(), A, 4);
        self.cmp_imm(false, A, (1 << (128 / size.bits())) - 1);
        self.jump_if(Cc::Eq, in_range);
        self.raise_invalid();
        self.bind(in_range);
        self.lanes_in_range_to_integers(round, signed, bits, size, dst, dst);
        self.three(POR, dst, dst, Rm::Reg(scratch));
    }

    /// Round lanes to integral values in `xmm4` without an inexact flag. NaNs
    /// and infinities remain. Changes `xmm5` and `scratch`.
    fn round_lanes_quietly(&mut self, round: Round, size: Fsz, src: Simd, scratch: Simd) {
        if round != Round::Away {
            self.round_lanes(round, NO_PRECISION_FLAG, size, src);
            return;
        }
        // Numbers above the bound are integers, for which the fraction must not
        // be computed.
        let compare = op(packed(size), 1, 0xc2);
        let magnitude = self.magnitude_mask(size);
        let bound = self.number(size, integral_bound(size));
        self.three(PAND, scratch, src, magnitude);
        self.code.vex(compare, scratch, scratch, bound, &[LESS]);
        self.three(PAND, 4, src, Rm::Reg(scratch));
        self.round_lanes(round, NO_PRECISION_FLAG, size, 4);
        // A host that rounds down makes the zeros in the other lanes negative.
        self.three(PAND, 4, 4, Rm::Reg(scratch));
        self.three(PANDN, scratch, scratch, Rm::Reg(src));
        self.three(POR, 4, 4, Rm::Reg(scratch));
    }

    /// [`Self::saturating_lanes_to_integers`] for binary16 lanes and integers of
    /// up to 16 bits, one half after the other.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn saturating_half_lanes_to_integers(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        dst: Simd,
        src: Simd,
        scratch: Simd,
    ) {
        self.upper_half(4, src);
        self.fstore(4, RSP, self.private, 8);
        for high in [false, true] {
            let half = if high {
                Rm::At(RSP, self.private)
            } else {
                Rm::Reg(src)
            };
            self.two(super::half::VCVTPH2PS, dst, half);
            self.saturating_lanes_to_integers(round, signed, bits, Fsz::S, dst, dst, scratch);
            self.pack_words(signed, dst);
            if !high {
                self.fstore(dst, RSP, self.private + 8, 8);
            }
        }
        self.fload(4, RSP, self.private + 8, 8);
        self.three(PUNPCKLQDQ, dst, 4, Rm::Reg(dst));
    }

    /// `dst` = the low 32 bits of the integral part of a binary64 number, or 0
    /// for a NaN or an infinity. The flags are those of a conversion to a signed
    /// 32-bit integer. `dst` is neither `RCX` nor `RDX`, which change.
    pub(super) fn low_word_of_double(&mut self, dst: Gpr, src: Simd) {
        const FRACTION_BITS: i32 = 52;
        const EXPONENT_BIAS: i32 = 1023;
        let done = self.new_label();
        let zero = self.new_label();
        let right = self.new_label();
        let shifted = self.new_label();
        self.two(op(scalar(Fsz::D), 1, 0x2c), dst, Rm::Reg(src));
        // Only the smallest integer, which stands for numbers out of range,
        // overflows when 1 is subtracted.
        self.group_one(7, false, Rm::Reg(dst), 1);
        self.code.jump_if(OVERFLOW ^ 1, done);

        // Shift the significand, so that its lowest bit is worth 1.
        self.fmov_to_gpr(true, RDX, src);
        self.shift_by_immediate(Shift::Shr, true, RCX, RDX, FRACTION_BITS as u32);
        self.group_one(4, false, Rm::Reg(RCX), 0x7ff);
        self.group_one(5, false, Rm::Reg(RCX), EXPONENT_BIAS + FRACTION_BITS);
        self.shift_by_immediate(Shift::Shl, true, dst, RDX, 12);
        self.shift_by_immediate(Shift::Shr, true, dst, dst, 12);
        // BTS adds the implicit bit.
        let implicit = FRACTION_BITS as u8;
        self.code
            .legacy(op(0, 1, 0xba).wide(true), 5, Rm::Reg(dst), &[implicit]);
        // This includes NaNs and infinities.
        self.cmp_imm(false, RCX, 32);
        self.jump_if(Cc::Sge, zero);
        self.cmp_imm(false, RCX, 0);
        self.jump_if(Cc::Slt, right);
        self.shift_by_count(Shift::Shl, true, dst);
        self.jump(shifted);
        self.bind(right);
        // The magnitude is at least 2^31, so the distance is below 32.
        self.code.legacy(basic(0xf7), 3, Rm::Reg(RCX), &[]);
        self.shift_by_count(Shift::Shr, true, dst);
        self.bind(shifted);
        let positive = self.new_label();
        self.cmp_imm(true, RDX, 0);
        self.jump_if(Cc::Sge, positive);
        self.code.legacy(basic(0xf7), 3, Rm::Reg(dst), &[]);
        self.bind(positive);
        self.mov_w(false, dst, dst);
        self.jump(done);
        self.bind(zero);
        self.imm(dst, 0);
        self.bind(done);
    }

    /// Convert binary64 lanes to binary32 and set the lowest bit of inexact
    /// results. Truncation reports the overflows and underflows of that mode.
    pub(super) fn narrow_floats_to_odd(&mut self, dst: Simd, low: Simd, high: Simd) {
        /// True for a NaN too.
        const NOT_EQUAL: u8 = 4;
        self.truncating(|m| {
            for (half, source) in [(0, low), (1, high)] {
                m.two(op(0x66, 1, 0x5a), 4, Rm::Reg(source));
                m.two(op(0, 1, 0x5a), 5, Rm::Reg(4));
                m.compare_lanes(Fsz::D, NOT_EQUAL, 5, 5, source);
                m.shuffle_words(5, 5, 0b10_00_10_00);
                m.packed_shift(Shift::Shr, 32, 5, 5, 31);
                m.three(POR, 4, 4, Rm::Reg(5));
                if half == 0 {
                    m.fstore(4, RSP, m.private + 8, 8);
                }
            }
            m.fload(5, RSP, m.private + 8, 8);
            m.three(PUNPCKLQDQ, dst, 5, Rm::Reg(4));
        });
    }
}
