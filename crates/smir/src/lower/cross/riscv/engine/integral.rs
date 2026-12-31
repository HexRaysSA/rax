//! Conversions to integral values and binary16 extrema with integers.
//!
//! These sequences serve hosts without an instruction for the operation, and
//! operands for which the one of the host does not follow the rules of RISC-V.
//! They work in every rounding mode of the host and record the flags themselves.

use super::analysis::FCSR;
use super::directed::{AWAY, DOWN, TOWARD_ZERO, UP};
use super::environment::FRM_SHIFT;
use super::fp::{DYNAMIC, INEXACT, INVALID};
use super::masm::{Alu, Cc, Fsz, Gpr, Label, Masm, Shift, Simd};
use super::values::state_offset;
use super::{Engine, frame};

/// Position of the first digit of a significand.
const FIRST: u32 = 63;
/// The part of a number below its integral digits is a fraction of 2^64.
const HALF: u64 = 1 << 63;

/// Integer format of the result of a conversion.
#[derive(Clone, Copy)]
struct Target {
    is_signed: bool,
    bits: u32,
    /// The result of an invalid conversion has the low bits of the integral part
    /// instead of the nearest integer.
    is_modular: bool,
}

impl Target {
    /// Largest magnitude of a positive result and of a negative one.
    fn magnitudes(self) -> [u64; 2] {
        let all = u64::MAX >> (64 - self.bits);
        if self.is_signed {
            [all >> 1, (all >> 1) + 1]
        } else {
            [all, 0]
        }
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Branch to `directed` if `frm`, which is no mode above `rup`, is not `rne`.
    /// Changes `T2`.
    pub(super) fn jump_if_directed(&mut self, directed: Label) {
        const MODES: u64 = 3 << FRM_SHIFT;
        let fcsr = self.current_fcsr();
        self.m.test_imm(fcsr, MODES);
        self.m.jump_if(Cc::Ne, directed);
    }

    /// Branch to `other` unless an inexact result with the sign of `V3` moves away
    /// from zero in the directed rounding mode `mode`, which can be `DYNAMIC` for
    /// the one in `frm`. Changes `T2`.
    pub(super) fn jump_unless_away(&mut self, mode: u8, other: Label) {
        /// Bit of the encodings of `rdn` and `rup`, and the one that differs.
        const HAS_SIGN: u64 = 2 << FRM_SHIFT;
        const IS_UP: u64 = 1 << FRM_SHIFT;
        match mode {
            DOWN | UP => {
                self.m.fmov_to_gpr(true, M::T2, M::V3);
                self.m.cmp_imm(true, M::T2, 0);
                let cc = if mode == DOWN { Cc::Sge } else { Cc::Slt };
                self.m.jump_if(cc, other);
            }
            DYNAMIC => {
                let is_up = self.m.new_label();
                let ready = self.m.new_label();
                let fcsr = self.current_fcsr();
                self.m.test_imm(fcsr, HAS_SIGN);
                self.m.jump_if(Cc::Eq, other);
                self.m.test_imm(fcsr, IS_UP);
                self.m.fmov_to_gpr(true, M::T2, M::V3);
                self.m.jump_if(Cc::Ne, is_up);
                self.m.cmp_imm(true, M::T2, 0);
                self.m.jump_if(Cc::Sge, other);
                self.m.jump(ready);
                self.m.bind(is_up);
                self.m.cmp_imm(true, M::T2, 0);
                self.m.jump_if(Cc::Slt, other);
                self.m.bind(ready);
            }
            _ => self.m.jump(other),
        }
    }

    /// Register with `fcsr`, which is `T2` if it has none.
    pub(super) fn current_fcsr(&mut self) -> Gpr {
        match self.regions.int_pins[FCSR] {
            Some(host) => host,
            None => {
                self.m.load(M::T2, M::STATE, state_offset(FCSR), 8, false);
                M::T2
            }
        }
    }

    /// `T0` = the bits of the number `a` of size `size`, rounded to an integral
    /// value in the rounding mode `mode`. A changed value raises the inexact flag
    /// if `inexact` is set. Changes `T1`, `T2` and `V3`.
    pub(super) fn round_to_integral_from_bits(
        &mut self,
        mode: u8,
        inexact: bool,
        size: Fsz,
        a: Simd,
    ) {
        let explicit = size.digits() - 1;
        let bias = (1i64 << (size.bits() - size.digits() - 1)) - 1;
        let unused = 64 - size.bits();
        let done = self.m.new_label();
        let truncate = self.m.new_label();
        let rounded = self.m.new_label();
        let whole = self.cold(move |e| {
            e.replace_nan_bits(size, done);
            e.m.jump(done);
            Ok(())
        });
        let small = self.cold(move |e| {
            e.round_below_one(mode, size);
            e.m.jump(rounded);
            Ok(())
        });
        self.move_result(size, a);
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T0, unused);
        self.m.fmov_from_gpr(true, M::V3, M::T1);
        self.m.shift_imm(Shift::Shr, true, M::T2, M::T0, explicit);
        self.m.alu_imm(Alu::And, true, M::T2, M::T2, 2 * bias + 1);
        self.m.alu_imm(Alu::Sub, true, M::T2, M::T2, bias);
        self.m.cmp_imm(true, M::T2, i64::from(explicit));
        self.m.jump_if(Cc::Sge, whole);
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Slt, small);

        // T1 = the bits of the fraction
        self.m.imm(M::T1, (1 << explicit) - 1);
        self.m.shift(Shift::Shr, true, M::T1, M::T1, M::T2);
        match mode {
            TOWARD_ZERO => {}
            DOWN | UP => {
                self.jump_unless_away(mode, truncate);
                self.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
            }
            _ => {
                if mode == DYNAMIC {
                    let directed = self.cold(move |e| {
                        e.jump_unless_away(DYNAMIC, truncate);
                        e.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
                        e.m.jump(truncate);
                        Ok(())
                    });
                    self.jump_if_directed(directed);
                }
                self.m.shift_imm(Shift::Shr, true, M::T2, M::T1, 1);
                self.m.alu_imm(Alu::Add, true, M::T2, M::T2, 1);
                self.m.alu(Alu::Add, true, M::T0, M::T0, M::T2);
                if mode != AWAY {
                    // Nothing remains of a tie. Then the mask becomes the last
                    // integral digit, which has to be even.
                    self.m.alu(Alu::And, true, M::T2, M::T0, M::T1);
                    self.m.cmp_imm(true, M::T2, 0);
                    self.m.set(Cc::Eq, M::T2);
                    self.m.alu(Alu::Add, true, M::T1, M::T1, M::T2);
                }
            }
        }
        self.m.bind(truncate);
        self.m.alu(Alu::AndNot, true, M::T0, M::T0, M::T1);
        self.m.bind(rounded);
        if inexact {
            self.m.shift_imm(Shift::Shl, true, M::T1, M::T0, unused);
            self.m.fmov_to_gpr(true, M::T2, M::V3);
            self.m.cmp(true, M::T1, M::T2);
            self.m.jump_if(Cc::Eq, done);
            self.record_flags(INEXACT);
        }
        self.m.bind(done);
    }

    /// `T0` = the bits of the number `T0` below 1 of size `size`, rounded to an
    /// integral value. `V3` has its sign.
    fn round_below_one(&mut self, mode: u8, size: Fsz) {
        let explicit = size.digits() - 1;
        let unused = 64 - size.bits();
        let bias = (1u64 << (size.bits() - size.digits() - 1)) - 1;
        let zero = self.m.new_label();
        let one = self.m.new_label();
        let ready = self.m.new_label();
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T0, unused + 1);
        if matches!(mode, DOWN | UP | DYNAMIC) {
            let is_nearest = self.m.new_label();
            if mode == DYNAMIC {
                let directed = self.m.new_label();
                self.jump_if_directed(directed);
                self.m.jump(is_nearest);
                self.m.bind(directed);
            }
            self.m.cmp_imm(true, M::T1, 0);
            self.m.jump_if(Cc::Eq, zero);
            self.jump_unless_away(mode, zero);
            self.m.jump(one);
            self.m.bind(is_nearest);
        }
        if !matches!(mode, TOWARD_ZERO | DOWN | UP) {
            self.m.imm(M::T2, (bias - 1) << (explicit + unused + 1));
            self.m.cmp(true, M::T1, M::T2);
            let is_one = if mode == AWAY { Cc::Uge } else { Cc::Ugt };
            self.m.jump_if(is_one, one);
        }
        self.m.bind(zero);
        self.m.imm(M::T1, 0);
        self.m.jump(ready);
        self.m.bind(one);
        self.m.imm(M::T1, bias << explicit);
        self.m.bind(ready);
        self.m
            .shift_imm(Shift::Shr, true, M::T0, M::T0, size.bits() - 1);
        self.m
            .shift_imm(Shift::Shl, true, M::T0, M::T0, size.bits() - 1);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T1);
    }

    /// Replace the NaN of size `size` in `T0` by the canonical one, or continue at
    /// `done` with a number. Changes `T1` and `T2`.
    fn replace_nan_bits(&mut self, size: Fsz, done: Label) {
        let unused = 65 - size.bits();
        let quiet = size.least_normal() >> 1;
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T0, unused);
        self.m.imm(M::T2, size.infinity() << unused);
        self.m.cmp(true, M::T1, M::T2);
        self.m.jump_if(Cc::Ule, done);
        self.m.test_imm(M::T0, quiet);
        self.m.imm(M::T0, size.canonical_nan());
        self.m.jump_if(Cc::Ne, done);
        self.record_flags(INVALID);
    }

    /// `T0` = the number `a` of size `size` as an integer with the rules of the
    /// FCVT instructions, which leaves the upper half zero for one of 32 bits.
    /// Changes `T1`, `T2` and `V0` to `V3`, which can hold the operand.
    pub(super) fn convert_to_integer(
        &mut self,
        mode: u8,
        signed: bool,
        wide: bool,
        size: Fsz,
        mut a: Simd,
    ) {
        if size != Fsz::D {
            self.m.fconvert(Fsz::D, M::V2, size, a);
            a = M::V2;
        }
        let target = Target {
            is_signed: signed,
            bits: if wide { 64 } else { 32 },
            is_modular: false,
        };
        self.convert_double(mode, target, a);
    }

    /// `T0` = the result of FCVTMOD.W.D for the number `a`.
    pub(super) fn convert_to_low_word(&mut self, a: Simd) {
        let target = Target {
            is_signed: true,
            bits: 32,
            is_modular: true,
        };
        self.convert_double(TOWARD_ZERO, target, a);
    }

    fn convert_double(&mut self, mode: u8, target: Target, a: Simd) {
        /// The part of a number below 1 that it lacks if it is less than one half.
        const REST: i32 = frame::RESULT;
        let done = self.m.new_label();
        let small = self.m.new_label();
        let has_parts = self.m.new_label();
        let rounded = self.m.new_label();
        let negative = self.m.new_label();
        let in_range = self.m.new_label();
        let invalid = self.m.new_label();
        let too_large = self.m.new_label();
        self.m.fmov_to_gpr(true, M::T0, a);
        self.m.fmov_from_gpr(true, M::V3, M::T0);
        self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Eq, done);
        self.take_apart(a, M::V2);
        self.m.cmp_imm(true, M::T1, 64);
        self.m.jump_if(Cc::Sge, too_large);

        // T0 = the integral part, T1 = the rest
        self.m.imm(M::T2, FIRST.into());
        self.m.alu(Alu::Sub, true, M::T2, M::T2, M::T1);
        self.m.cmp_imm(true, M::T2, 64);
        self.m.jump_if(Cc::Sge, small);
        self.m.fmov_from_gpr(true, M::V0, M::T0);
        self.m.fmov_from_gpr(true, M::V1, M::T2);
        self.m.shift(Shift::Shr, true, M::T0, M::T0, M::T2);
        self.m.fmov_from_gpr(true, M::V2, M::T0);
        self.m.fmov_to_gpr(true, M::T0, M::V0);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        // The amount counts modulo 64, so its complement is 63 less this one.
        self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
        self.m.alu_imm(Alu::Xor, true, M::T2, M::T2, -1);
        self.m.shift(Shift::Shl, true, M::T0, M::T0, M::T2);
        self.m.mov(M::T1, M::T0);
        self.m.fmov_to_gpr(true, M::T0, M::V2);
        self.m.jump(has_parts);
        self.m.bind(small);
        self.m.imm(M::T1, 1);
        self.m.select(Cc::Eq, M::T1, M::T0, M::T1);
        self.m.imm(M::T0, 0);

        self.m.bind(has_parts);
        self.m.store(M::T1, M::FRAME, REST, 8);
        self.round_parts(mode, rounded);
        self.m.bind(rounded);
        let [largest, smallest] = target.magnitudes();
        self.m.fmov_to_gpr(true, M::T1, M::V3);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Slt, negative);
        self.m.imm(M::T1, largest);
        self.m.cmp(true, M::T0, M::T1);
        self.m.jump_if(Cc::Ugt, invalid);
        self.m.jump(in_range);
        self.m.bind(negative);
        self.m.imm(M::T1, smallest);
        self.m.cmp(true, M::T0, M::T1);
        self.m.jump_if(Cc::Ugt, invalid);
        self.negate_integer(target);
        self.m.bind(in_range);
        self.m.load(M::T1, M::FRAME, REST, 8, false);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, done);
        self.record_flags(INEXACT);
        self.m.jump(done);

        self.m.bind(too_large);
        if target.is_modular {
            // The lowest digit is worth 2^(exponent - 63).
            let has_bits = self.m.new_label();
            self.m.alu_imm(Alu::Sub, true, M::T2, M::T1, FIRST.into());
            self.m.cmp_imm(true, M::T2, 32);
            self.m.jump_if(Cc::Ult, has_bits);
            self.m.imm(M::T0, 0);
            self.m.bind(has_bits);
            self.m.shift(Shift::Shl, true, M::T0, M::T0, M::T2);
        }
        self.m.bind(invalid);
        self.record_flags(INVALID);
        if target.is_modular {
            let positive = self.m.new_label();
            self.m.fmov_to_gpr(true, M::T1, M::V3);
            self.m.cmp_imm(true, M::T1, 0);
            self.m.jump_if(Cc::Sge, positive);
            self.negate_integer(target);
            self.m.bind(positive);
            self.m.mov_w(false, M::T0, M::T0);
        } else {
            self.saturate_integer(target, done);
        }
        self.m.bind(done);
    }

    /// Round the magnitude in `T0`, below whose integral digits are the ones in
    /// `T1`. `V3` has the sign. Can continue at `rounded`. Changes `T1` and `T2`.
    fn round_parts(&mut self, mode: u8, rounded: Label) {
        match mode {
            TOWARD_ZERO => return,
            AWAY => {
                self.m.shift_imm(Shift::Shr, true, M::T1, M::T1, 63);
                self.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
                return;
            }
            _ => {}
        }
        let round_directed = move |e: &mut Self| {
            e.m.cmp_imm(true, M::T1, 0);
            e.m.jump_if(Cc::Eq, rounded);
            e.jump_unless_away(mode, rounded);
            e.m.alu_imm(Alu::Add, true, M::T0, M::T0, 1);
        };
        if matches!(mode, DOWN | UP) {
            return round_directed(self);
        }
        if mode == DYNAMIC {
            let directed = self.cold(move |e| {
                round_directed(e);
                e.m.jump(rounded);
                Ok(())
            });
            self.jump_if_directed(directed);
        }
        // A tie rounds like a larger rest if the integral part is odd.
        self.m.alu_imm(Alu::And, true, M::T2, M::T0, 1);
        self.m.alu(Alu::Or, true, M::T1, M::T1, M::T2);
        self.m.imm(M::T2, HALF);
        self.m.cmp(true, M::T1, M::T2);
        self.m.set(Cc::Ugt, M::T1);
        self.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
    }

    /// Negate the magnitude in `T0`. Changes `T1`.
    fn negate_integer(&mut self, target: Target) {
        self.m.mov(M::T1, M::T0);
        self.m.imm(M::T0, 0);
        self.m.alu(Alu::Sub, target.bits == 64, M::T0, M::T0, M::T1);
    }

    /// `T0` = the result for a NaN or a number out of range, which is in `V3`.
    /// Changes `T1`.
    fn saturate_integer(&mut self, target: Target, done: Label) {
        let [largest, smallest] = target.magnitudes();
        let smallest = smallest.wrapping_neg() & (u64::MAX >> (64 - target.bits));
        self.m.fmov_to_gpr(true, M::T1, M::V3);
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T1, 1);
        self.m.imm(M::T0, Fsz::D.infinity() << 1);
        self.m.cmp(true, M::T1, M::T0);
        self.m.imm(M::T0, largest);
        self.m.jump_if(Cc::Ugt, done);
        self.m.fmov_to_gpr(true, M::T1, M::V3);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Sge, done);
        self.m.imm(M::T0, smallest);
    }

    /// `T0` = the bits of the minimum or maximum of two binary16 numbers. A NaN
    /// makes the result a NaN if `keeps_nan` is set and counts as the other
    /// operand otherwise. Changes `T1` and `T2`.
    pub(super) fn find_half_extremum(
        &mut self,
        finds_maximum: bool,
        keeps_nan: bool,
        a: Simd,
        b: Simd,
    ) {
        const MAGNITUDE: i64 = 0x7fff;
        let infinity = Fsz::H.infinity() as i64;
        let done = self.m.new_label();
        let special = self.cold(move |e| {
            let quiet = Fsz::H.least_normal() >> 1;
            for number in [M::T0, M::T1] {
                let ready = e.m.new_label();
                e.m.alu_imm(Alu::And, true, M::T2, number, MAGNITUDE);
                e.m.cmp_imm(true, M::T2, infinity);
                e.m.jump_if(Cc::Ule, ready);
                e.m.test_imm(number, quiet);
                e.m.jump_if(Cc::Ne, ready);
                e.record_flags(INVALID);
                e.m.bind(ready);
            }
            if !keeps_nan {
                for number in [M::T0, M::T1] {
                    e.m.alu_imm(Alu::And, true, M::T2, number, MAGNITUDE);
                    e.m.cmp_imm(true, M::T2, infinity);
                    e.m.mov(M::T0, number);
                    e.m.jump_if(Cc::Ule, done);
                }
            }
            e.m.imm(M::T0, Fsz::H.canonical_nan());
            e.m.jump(done);
            Ok(())
        });
        for (register, number) in [(M::T0, a), (M::T1, b)] {
            self.m.fmov_to_gpr(false, register, number);
            self.m.extend(register, register, 16, true);
        }
        for register in [M::T0, M::T1] {
            self.m.alu_imm(Alu::And, true, M::T2, register, MAGNITUDE);
            self.m.cmp_imm(true, M::T2, infinity);
            self.m.jump_if(Cc::Ugt, special);
        }
        // Integers in the order of the numbers, with -0 below +0.
        for register in [M::T0, M::T1] {
            self.reverse_negative(register);
        }
        self.m.cmp(true, M::T0, M::T1);
        let is_first = if finds_maximum { Cc::Sge } else { Cc::Sle };
        self.m.select(is_first, M::T0, M::T0, M::T1);
        self.reverse_negative(M::T0);
        self.m.bind(done);
        self.m.extend(M::T0, M::T0, 16, false);
    }

    /// Invert the magnitude of the negative binary16 number in `number`, whose sign
    /// is extended. Changes `T2`.
    fn reverse_negative(&mut self, number: Gpr) {
        self.m.shift_imm(Shift::Sar, true, M::T2, number, 63);
        self.m.shift_imm(Shift::Shr, true, M::T2, M::T2, 49);
        self.m.alu(Alu::Xor, true, number, number, M::T2);
    }
}
