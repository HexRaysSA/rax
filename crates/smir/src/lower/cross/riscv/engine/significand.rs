//! Floating-point results from integers.
//!
//! These sequences compute a result as an integer and round it once. They serve
//! all numbers of a format and work in every rounding mode of the host, so they
//! compute what the shorter ones in the module `directed` leave out: results
//! next to the ends of a format, binary64 operands with large or small exponents,
//! operations in another mode than the one the host rounds in, and products and
//! quotients on a host without fused operations.
//!
//! An exact result is a significand in `T1` with its first digit in bit 62, an
//! exponent in `T0` and a number with its sign in `V3`. Bit 0 is set if the
//! significand lacks digits. Rounding needs no more than that, because every
//! format has at most 53 digits.
//!
//! Operands are finite binary64 numbers other than zero, unless a method says
//! otherwise. Smaller formats are converted first.

use super::directed::{AWAY, DOWN, Rounded, TOWARD_ZERO, Term, UP};
use super::fp::{DYNAMIC, INEXACT, OVERFLOW, UNDERFLOW};
use super::masm::{Alu, Cc, Farith, Fsz, Gpr, Label, Masm, Shift, Simd, Unary};
use super::{Engine, frame, unsupported};
use crate::lower::LowerError;

/// Exponent bias of binary64.
const BIAS: i64 = 1023;
/// Explicit bits of the significand of binary64.
const EXPLICIT: u32 = 52;
/// Exponent of the smallest binary64 number.
const LEAST_EXPONENT: i64 = -1074;
/// First digit of a significand.
const FIRST_DIGIT: i64 = 1 << 62;
/// Bits of a significand below the digits of binary64.
const REST: u32 = 62 - EXPLICIT;
/// The rest of a significand whose exact value lies in the middle of two
/// binary64 numbers.
const HALF: u64 = 1 << (REST - 1);
/// Exponent field of a binary64 number from 1 to 2.
const UNIT: i64 = BIAS << EXPLICIT;
const SIGN: i64 = i64::MIN;

// Frame slots of 4 bytes.
/// Part of the exponent of a result.
const EXPONENT: i32 = frame::RESULT + 4;
/// Number of digits to drop.
const DISTANCE: i32 = frame::RESULT;

// Frame slots of 8 bytes for the terms of a fused operation.
/// Significand of the term with the larger exponent.
const FIRST_HIGH: i32 = frame::OUTGOING;
const FIRST_LOW: i32 = frame::OUTGOING + 8;
/// Its sign, in the highest bit.
const FIRST_SIGN: i32 = frame::OUTGOING + 16;
/// The highest bit is set if the other term has another sign.
const SIGNS_DIFFER: i32 = frame::OUTGOING + 24;

impl<'a, M: Masm> Engine<'a, M> {
    /// `T0` = the bits of the result of an operation with operands of size
    /// `from` in the rounding mode `mode`. The host can round in another mode.
    /// The operands are any numbers. Changes `T1`, `T2` and `V0` to `V3`, which
    /// can hold the operands.
    pub(super) fn round_from_integers(
        &mut self,
        form: Rounded,
        [to, from]: [Fsz; 2],
        mode: u8,
        mut operands: [Simd; 3],
    ) -> Result<(), LowerError> {
        let done = self.m.new_label();
        if from != Fsz::D {
            for (operand, wide) in operands
                .iter_mut()
                .zip([M::V0, M::V1, M::V2])
                .take(form.operands())
            {
                self.m.fconvert(Fsz::D, wide, from, *operand);
                *operand = wide;
            }
        }
        let special = self.cold(move |e| {
            e.compute_special(form, to, mode, operands);
            e.m.jump(done);
            Ok(())
        });
        self.branch_if_special(form, operands, special);
        self.compute_and_round(form, [to, from], mode, operands, done)?;
        self.m.bind(done);
        Ok(())
    }

    /// [`Self::round_from_integers`] for operands that
    /// [`Self::branch_if_special`] does not find. Can continue at `done`.
    pub(super) fn compute_and_round(
        &mut self,
        form: Rounded,
        [to, from]: [Fsz; 2],
        mode: u8,
        operands: [Simd; 3],
        done: Label,
    ) -> Result<(), LowerError> {
        let [a, b, c] = operands;
        match form {
            Rounded::Sum | Rounded::Difference => {
                let Some(terms) = form.terms(true, operands) else {
                    return unsupported("sum without terms");
                };
                self.add_significands(terms, to, mode, done);
            }
            Rounded::Product => self.multiply_significands(a, b),
            Rounded::Quotient => self.divide_significands(a, b),
            Rounded::SquareRoot => self.find_root_significand(a),
            Rounded::Convert => self.copy_significand(a),
            Rounded::Fused(product, addend) if from == Fsz::D => {
                self.fuse_significands([product, addend], to, mode, operands, done);
            }
            Rounded::Fused(product, _) => {
                // Binary64 holds every product of two smaller numbers.
                self.m.farith(Farith::Mul, Fsz::D, M::V0, a, b);
                let ready = self.m.new_label();
                let zero = self.cold(move |e| {
                    e.copy_significand(M::V0);
                    if product {
                        e.m.fsign(Fsz::D, true, false, M::V3, M::V3, M::V3);
                    }
                    e.m.jump(ready);
                    Ok(())
                });
                self.jump_if_zero(c, zero);
                let Some(terms) = form.terms(false, [M::V0, c, c]) else {
                    return unsupported("fused operation without terms");
                };
                self.add_significands(terms, to, mode, done);
                self.m.bind(ready);
            }
        }
        self.round_significand(to, mode);
        Ok(())
    }

    /// Branch to `special` if an operand is an infinity or a NaN, if a zero makes
    /// the result exact, or if the root is no number. Changes `T0` and `T1`.
    pub(super) fn branch_if_special(&mut self, form: Rounded, operands: [Simd; 3], special: Label) {
        for (n, operand) in operands.into_iter().enumerate().take(form.operands()) {
            self.m.fmov_to_gpr(true, M::T0, operand);
            if form == Rounded::SquareRoot {
                // The root of a negative number is a NaN.
                self.m.cmp_imm(true, M::T0, 0);
                self.m.jump_if(Cc::Slt, special);
            }
            // The shift moves the sign out of the register.
            self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
            let mut least = Fsz::D.infinity() << 1;
            if n < 2 {
                // Zero becomes the largest number. A product to which it is added
                // can still be inexact.
                self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
                least -= 1;
            }
            self.m.imm(M::T1, least);
            self.m.cmp(true, M::T0, M::T1);
            self.m.jump_if(Cc::Uge, special);
        }
    }

    /// `T0` = the result for operands that [`Self::branch_if_special`] finds. The
    /// host computes it, because it is exact. Changes `T1`, `T2` and `V0` to `V3`.
    pub(super) fn compute_special(
        &mut self,
        form: Rounded,
        to: Fsz,
        mode: u8,
        operands: [Simd; 3],
    ) {
        let size = Fsz::D;
        let [mut a, mut b, c] = operands;
        let terms = form.terms(true, operands);
        match form {
            // Twice an infinity or a zero is the same number, and a signaling NaN
            // raises invalid.
            Rounded::Convert => self.m.farith(Farith::Add, size, M::V3, a, a),
            Rounded::Fused(product, addend) if to != size || !self.m.has_fma() => {
                if to == size {
                    // The product of two large numbers would be an infinity.
                    for (factor, unit) in [(&mut a, M::V0), (&mut b, M::V1)] {
                        self.replace_by_unit(*factor, unit);
                        *factor = unit;
                    }
                }
                self.m.farith(Farith::Mul, size, M::V3, a, b);
                if product {
                    self.m.fsign(size, true, false, M::V3, M::V3, M::V3);
                }
                let op = if addend { Farith::Sub } else { Farith::Add };
                self.m.farith(op, size, M::V3, M::V3, c);
                self.canonicalize(size, M::V3);
            }
            _ => {
                self.compute_in_host(form, [size; 2], M::V3, operands);
                self.canonicalize_result(form, size, M::V3, operands);
            }
        }
        if to == Fsz::H && !self.inline.half {
            self.narrow_special();
        } else {
            if to != size {
                self.m.fconvert(to, M::V3, size, M::V3);
                self.canonicalize(to, M::V3);
            }
            self.move_result(to, M::V3);
        }
        // The host rounds in the dynamic mode, so its zeros have the right sign.
        if let Some(terms) = terms
            && mode != DYNAMIC
        {
            self.sign_zero(to, mode, terms);
        }
    }

    /// `unit` = one with the sign of `factor`, or `factor` if that is a zero, an
    /// infinity or a NaN. Changes `T0` to `T2`.
    fn replace_by_unit(&mut self, factor: Simd, unit: Simd) {
        let ready = self.m.new_label();
        self.m.fmov_to_gpr(true, M::T0, factor);
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T0, 1);
        self.m.alu_imm(Alu::Sub, true, M::T1, M::T1, 1);
        self.m.imm(M::T2, (Fsz::D.infinity() << 1) - 1);
        self.m.cmp(true, M::T1, M::T2);
        self.m.jump_if(Cc::Uge, ready);
        self.m.alu_imm(Alu::And, true, M::T0, M::T0, SIGN);
        self.m.alu_imm(Alu::Or, true, M::T0, M::T0, UNIT);
        self.m.bind(ready);
        self.m.fmov_from_gpr(true, unit, M::T0);
    }

    /// `T0` = the bits of the binary16 number that has the value of the one in
    /// `V3`. Changes `T1`, `T2` and `V0`.
    fn narrow_special(&mut self) {
        let to = Fsz::H;
        let infinity = self.m.new_label();
        let finite = self.m.new_label();
        let ready = self.m.new_label();
        self.m.fmov_to_gpr(true, M::T0, M::V3);
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T0, 1);
        self.m
            .shift_imm(Shift::Shr, true, M::T0, M::T0, 64 - to.bits());
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, ready);
        self.m.imm(M::T2, Fsz::D.infinity() << 1);
        self.m.cmp(true, M::T1, M::T2);
        self.m.jump_if(Cc::Ult, finite);
        self.m.jump_if(Cc::Eq, infinity);
        self.m.imm(M::T0, to.canonical_nan());
        self.m.jump(ready);
        self.m.bind(finite);
        self.copy_significand(M::V3);
        self.round_significand(to, TOWARD_ZERO);
        self.m.jump(ready);
        self.m.bind(infinity);
        self.m
            .shift_imm(Shift::Shr, true, M::T0, M::T0, to.bits() - 1);
        self.m
            .shift_imm(Shift::Shl, true, M::T0, M::T0, to.bits() - 1);
        self.m
            .alu_imm(Alu::Or, true, M::T0, M::T0, to.infinity() as i64);
        self.m.bind(ready);
    }

    fn jump_if_zero(&mut self, number: Simd, target: Label) {
        self.m.fmov_to_gpr(true, M::T0, number);
        self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Eq, target);
    }

    /// `T0` = the significand of `number` with its first digit in bit 63, `T1` =
    /// its exponent. Changes `scratch`, which can be `number`.
    pub(super) fn take_apart(&mut self, number: Simd, scratch: Simd) {
        let normal = self.m.new_label();
        self.m.fmov_to_gpr(true, M::T0, number);
        self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 1);
        self.m.shift_imm(Shift::Shr, true, M::T1, M::T0, EXPLICIT);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Ne, normal);
        // A subnormal number counts the smallest one.
        self.m.int_to_float(true, true, Fsz::D, scratch, M::T0);
        self.m.fmov_to_gpr(true, M::T0, scratch);
        self.m.shift_imm(Shift::Shr, true, M::T1, M::T0, EXPLICIT);
        self.m.alu_imm(Alu::Add, true, M::T1, M::T1, LEAST_EXPONENT);
        self.m.bind(normal);
        self.m.alu_imm(Alu::Sub, true, M::T1, M::T1, BIAS);
        self.m
            .shift_imm(Shift::Shl, true, M::T0, M::T0, 63 - EXPLICIT);
        self.m.alu_imm(Alu::Or, true, M::T0, M::T0, SIGN);
    }

    /// The significand, the exponent and the sign of `number`. Changes `V3`.
    fn copy_significand(&mut self, number: Simd) {
        self.m.fmov_to_gpr(true, M::T2, number);
        self.take_apart(number, M::V3);
        self.m.fmov_from_gpr(true, M::V3, M::T2);
        self.m.shift_imm(Shift::Shr, true, M::T2, M::T0, 1);
        self.m.mov(M::T0, M::T1);
        self.m.mov(M::T1, M::T2);
    }

    /// `V3` = a number with the sign of the product of `a` and `b`. Changes `T0`
    /// and `T2`.
    fn multiply_signs(&mut self, a: Simd, b: Simd) {
        self.m.fmov_to_gpr(true, M::T0, a);
        self.m.fmov_to_gpr(true, M::T2, b);
        self.m.alu(Alu::Xor, true, M::T0, M::T0, M::T2);
        self.m.fmov_from_gpr(true, M::V3, M::T0);
    }

    /// Add `T1` to the exponent in the frame. Changes `V3`.
    fn add_exponent(&mut self) {
        self.m.fmov_from_gpr(true, M::V3, M::T0);
        self.m.load(M::T0, M::FRAME, EXPONENT, 4, true);
        self.m.alu(Alu::Add, true, M::T1, M::T1, M::T0);
        self.m.store(M::T1, M::FRAME, EXPONENT, 4);
        self.m.fmov_to_gpr(true, M::T0, M::V3);
    }

    /// Move the first digit of the significand in `T1` from bit 63 to bit 62 if
    /// it is there. `T0` = the exponent in the frame, which counts for a first
    /// digit in bit 62. Changes `T2`.
    fn absorb_carry(&mut self) {
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T1, 1);
        self.m.alu_imm(Alu::And, true, M::T2, M::T1, 1);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T2);
        self.m.shift_imm(Shift::Shr, true, M::T2, M::T1, 63);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.select(Cc::Slt, M::T1, M::T0, M::T1);
        self.m.load(M::T0, M::FRAME, EXPONENT, 4, true);
        self.m.alu(Alu::Add, true, M::T0, M::T0, M::T2);
    }

    fn multiply_significands(&mut self, a: Simd, b: Simd) {
        self.take_apart(a, M::V3);
        self.m.store(M::T1, M::FRAME, EXPONENT, 4);
        self.m.mov(M::T2, M::T0);
        self.take_apart(b, M::V3);
        self.add_exponent();
        // The product is at least 2^126.
        self.m.mul_high(false, M::T1, M::T0, M::T2);
        self.m.mul(true, M::T0, M::T0, M::T2);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.set(Cc::Ne, M::T0);
        self.m.alu(Alu::Or, true, M::T1, M::T1, M::T0);
        self.multiply_signs(a, b);
        self.absorb_carry();
    }

    /// Shift the significand in `T0`, whose bit 63 is clear, to the right by `T2`.
    /// Changes `T1`, `T2` and `V0`.
    fn drop_digits(&mut self) {
        self.m.imm(M::T1, 63);
        self.m.cmp(true, M::T2, M::T1);
        self.m.select(Cc::Ult, M::T2, M::T2, M::T1);
        self.m.store(M::T2, M::FRAME, DISTANCE, 4);
        self.m.fmov_from_gpr(true, M::V0, M::T0);
        self.m.shift(Shift::Shr, true, M::T0, M::T0, M::T2);
        self.m.load(M::T2, M::FRAME, DISTANCE, 4, false);
        self.m.shift(Shift::Shl, true, M::T1, M::T0, M::T2);
        self.m.fmov_to_gpr(true, M::T2, M::V0);
        self.m.cmp(true, M::T1, M::T2);
        self.m.set(Cc::Ne, M::T1);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T1);
    }

    /// Add two numbers. `T0` = the bits of the result of size `to` if it is zero,
    /// and the code continues at `done`.
    fn add_significands(&mut self, terms: [Term; 2], to: Fsz, mode: u8, done: Label) {
        for (term, register) in terms.into_iter().zip([M::T0, M::T1]) {
            self.m.fmov_to_gpr(true, register, term.number);
            if term.is_negated {
                self.m.alu_imm(Alu::Xor, true, register, register, SIGN);
            }
        }
        // V3 = the term with the larger magnitude, V2 = the other one
        self.m.fmov_from_gpr(true, M::V3, M::T0);
        self.m.fmov_from_gpr(true, M::V2, M::T1);
        self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T1, 1);
        self.m.cmp(true, M::T0, M::T1);
        self.m.fmov_to_gpr(true, M::T0, M::V3);
        self.m.fmov_to_gpr(true, M::T1, M::V2);
        self.m.select(Cc::Uge, M::T2, M::T0, M::T1);
        self.m.select(Cc::Uge, M::T1, M::T1, M::T0);
        self.m.fmov_from_gpr(true, M::V3, M::T2);
        self.m.fmov_from_gpr(true, M::V2, M::T1);

        self.take_apart(M::V3, M::V0);
        self.m.store(M::T1, M::FRAME, EXPONENT, 4);
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 1);
        self.m.fmov_from_gpr(true, M::V1, M::T0);
        self.take_apart(M::V2, M::V0);
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 1);
        self.m.load(M::T2, M::FRAME, EXPONENT, 4, true);
        self.m.alu(Alu::Sub, true, M::T2, M::T2, M::T1);
        self.drop_digits();

        let subtract = self.m.new_label();
        let zero = self.m.new_label();
        let ready = self.m.new_label();
        self.m.fmov_to_gpr(true, M::T1, M::V3);
        self.m.fmov_to_gpr(true, M::T2, M::V2);
        self.m.alu(Alu::Xor, true, M::T1, M::T1, M::T2);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Slt, subtract);
        self.m.alu(Alu::Add, true, M::T1, M::T2, M::T0);
        self.absorb_carry();
        self.m.jump(ready);

        self.m.bind(subtract);
        self.m.alu(Alu::Sub, true, M::T1, M::T2, M::T0);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, zero);
        // A difference that lacks digits has at most one leading zero more, so
        // the shift moves none of the missing ones into the result.
        self.m.unary(Unary::Clz, true, M::T2, M::T1);
        self.m.alu_imm(Alu::Sub, true, M::T2, M::T2, 1);
        self.m.load(M::T0, M::FRAME, EXPONENT, 4, true);
        self.m.alu(Alu::Sub, true, M::T0, M::T0, M::T2);
        self.m.shift(Shift::Shl, true, M::T1, M::T1, M::T2);
        self.m.jump(ready);

        self.m.bind(zero);
        self.load_zero_sum(to, mode);
        self.m.jump(done);
        self.m.bind(ready);
    }

    /// `T0` = the sum of two numbers that cancel. Changes `T2`.
    fn load_zero_sum(&mut self, to: Fsz, mode: u8) {
        let negative = 1 << (to.bits() - 1);
        match mode {
            DOWN => self.m.imm(M::T0, negative),
            DYNAMIC => {
                let ready = self.m.new_label();
                let fcsr = self.current_fcsr();
                self.extract_mode(M::T2, fcsr);
                self.m.cmp_imm(true, M::T2, DOWN.into());
                self.m.imm(M::T0, negative);
                self.m.jump_if(Cc::Eq, ready);
                self.m.imm(M::T0, 0);
                self.m.bind(ready);
            }
            _ => self.m.imm(M::T0, 0),
        }
    }

    /// `out` = the number from 1 to 2 with the significand in `significand`, whose
    /// first digit is in bit 63.
    fn move_to_unit(&mut self, out: Gpr, significand: Gpr) {
        self.m.shift_imm(Shift::Shl, true, out, significand, 1);
        self.m.shift_imm(Shift::Shr, true, out, out, 64 - EXPLICIT);
        self.m.alu_imm(Alu::Or, true, out, out, UNIT);
    }

    /// The host divides, which leaves an error of less than one digit. The sign of
    /// the remainder tells whether the quotient is too large.
    fn divide_significands(&mut self, a: Simd, b: Simd) {
        let size = Fsz::D;
        self.take_apart(a, M::V3);
        self.m.store(M::T1, M::FRAME, EXPONENT, 4);
        self.m.fmov_from_gpr(true, M::V2, M::T0);
        self.take_apart(b, M::V3);
        self.m.load(M::T2, M::FRAME, EXPONENT, 4, true);
        self.m.alu(Alu::Sub, true, M::T1, M::T2, M::T1);
        self.m.store(M::T1, M::FRAME, EXPONENT, 4);
        self.m.mov(M::T1, M::T0);
        self.multiply_signs(a, b);

        // T1 = the significand of the divisor, T2 = the one of the dividend
        self.move_to_unit(M::T0, M::T1);
        self.m.fmov_from_gpr(true, M::V1, M::T0);
        self.m.fmov_to_gpr(true, M::T2, M::V2);
        self.move_to_unit(M::T0, M::T2);
        self.m.fmov_from_gpr(true, M::V0, M::T0);
        self.m.farith(Farith::Div, size, M::V0, M::V0, M::V1);
        self.m
            .shift_imm(Shift::Shr, true, M::T0, M::T1, 63 - EXPLICIT);
        self.m.fmov_to_gpr(true, M::T1, M::V0);

        // The dividend, scaled like the product of the quotient and the divisor.
        // Only the lowest 64 bits are necessary for a remainder below 2^54.
        self.m
            .shift_imm(Shift::Shl, true, M::T2, M::T2, 2 * EXPLICIT - 63);
        let at_least_one = self.m.new_label();
        self.m.test_imm(M::T1, 1 << EXPLICIT);
        self.m.jump_if(Cc::Ne, at_least_one);
        self.m.shift_imm(Shift::Shl, true, M::T2, M::T2, 1);
        self.m.fmov_from_gpr(true, M::V0, M::T0);
        self.m.load(M::T0, M::FRAME, EXPONENT, 4, true);
        self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
        self.m.store(M::T0, M::FRAME, EXPONENT, 4);
        self.m.fmov_to_gpr(true, M::T0, M::V0);
        self.m.bind(at_least_one);

        self.m
            .shift_imm(Shift::Shl, true, M::T1, M::T1, 64 - EXPLICIT);
        self.m
            .shift_imm(Shift::Shr, true, M::T1, M::T1, 64 - EXPLICIT);
        self.m.alu_imm(Alu::Or, true, M::T1, M::T1, 1 << EXPLICIT);
        self.m.fmov_from_gpr(true, M::V0, M::T1);
        self.m.mul(true, M::T1, M::T1, M::T0);
        self.m.alu(Alu::Sub, true, M::T2, M::T2, M::T1);
        self.m.fmov_to_gpr(true, M::T1, M::V0);
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T1, REST);

        // T0 = the divisor, T1 = the quotient, T2 = the remainder
        let exact = self.m.new_label();
        let positive = self.m.new_label();
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Eq, exact);
        self.m.jump_if(Cc::Sgt, positive);
        self.m.alu_imm(Alu::Sub, true, M::T1, M::T1, 1 << REST);
        self.m.alu(Alu::Add, true, M::T2, M::T2, M::T0);
        self.m.bind(positive);
        self.m.shift_imm(Shift::Shl, true, M::T2, M::T2, 1);
        self.m.cmp(true, M::T2, M::T0);
        self.append_rest();
        self.m.bind(exact);
        self.m.load(M::T0, M::FRAME, EXPONENT, 4, true);
    }

    /// Add a rest to the significand in `T1` that is more than half of its last
    /// digit after a comparison with [`Cc::Ugt`], or less. It is never the half.
    /// Changes `T0` and `T2`.
    fn append_rest(&mut self) {
        self.m.imm(M::T0, HALF | 1);
        self.m.imm(M::T2, 1);
        self.m.select(Cc::Ugt, M::T0, M::T0, M::T2);
        self.m.alu(Alu::Or, true, M::T1, M::T1, M::T0);
    }

    /// [`Self::divide_significands`] for the square root of a positive number.
    fn find_root_significand(&mut self, a: Simd) {
        self.take_apart(a, M::V3);
        self.m.fmov_from_gpr(true, M::V0, M::T0);
        // Half of an even exponent. The rest belongs to the significand.
        self.m.shift_imm(Shift::Sar, true, M::T2, M::T1, 1);
        self.m.store(M::T2, M::FRAME, EXPONENT, 4);
        self.m.alu_imm(Alu::And, true, M::T1, M::T1, 1);

        // V1 = the number, scaled like the square of the root below. Only its
        // lowest 64 bits are necessary for a remainder below 2^55.
        self.m
            .shift_imm(Shift::Shl, true, M::T2, M::T0, 2 * EXPLICIT - 63);
        self.m
            .shift_imm(Shift::Shl, true, M::T0, M::T0, 2 * EXPLICIT - 62);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.select(Cc::Ne, M::T0, M::T0, M::T2);
        self.m.fmov_from_gpr(true, M::V1, M::T0);

        self.m.fmov_to_gpr(true, M::T2, M::V0);
        self.move_to_unit(M::T0, M::T2);
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T1, EXPLICIT);
        self.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
        self.m.fmov_from_gpr(true, M::V0, M::T0);
        self.m.fsqrt(Fsz::D, M::V0, M::V0);
        self.m.fmov_to_gpr(true, M::T0, M::V0);
        // A root of 2, which rounding up can produce, becomes 2^53.
        self.m
            .alu_imm(Alu::Sub, true, M::T0, M::T0, UNIT - (1 << EXPLICIT));
        self.m.mul(true, M::T1, M::T0, M::T0);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        self.m.alu(Alu::Sub, true, M::T2, M::T2, M::T1);
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T0, REST);

        // T0 = the root, T1 = its significand, T2 = the remainder
        let exact = self.m.new_label();
        let positive = self.m.new_label();
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Eq, exact);
        self.m.jump_if(Cc::Sgt, positive);
        self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
        self.m.alu_imm(Alu::Sub, true, M::T1, M::T1, 1 << REST);
        self.m.alu(Alu::Add, true, M::T2, M::T2, M::T0);
        self.m.alu(Alu::Add, true, M::T2, M::T2, M::T0);
        self.m.alu_imm(Alu::Add, true, M::T2, M::T2, 1);
        self.m.bind(positive);
        // The square of the root plus one half exceeds the one of the root by the
        // root and one quarter.
        self.m.cmp(true, M::T2, M::T0);
        self.append_rest();
        self.m.bind(exact);
        self.m.imm(M::T0, 0);
        self.m.fmov_from_gpr(true, M::V3, M::T0);
        self.m.load(M::T0, M::FRAME, EXPONENT, 4, true);
    }

    /// Compute a fused operation on binary64 numbers, the last of which can be
    /// zero, with a product of 128 bits. The first digits of that and of the
    /// addend are in bit 126.
    fn fuse_significands(
        &mut self,
        [negates_product, negates_addend]: [bool; 2],
        to: Fsz,
        mode: u8,
        [a, b, c]: [Simd; 3],
        done: Label,
    ) {
        let ready = self.m.new_label();
        let zero_addend = self.cold(move |e| {
            e.multiply_significands(a, b);
            if negates_product {
                e.m.fsign(Fsz::D, true, false, M::V3, M::V3, M::V3);
            }
            e.m.jump(ready);
            Ok(())
        });
        self.jump_if_zero(c, zero_addend);
        self.take_apart(a, M::V3);
        self.m.store(M::T1, M::FRAME, EXPONENT, 4);
        self.m.mov(M::T2, M::T0);
        self.take_apart(b, M::V3);
        self.add_exponent();
        self.m.mul_high(false, M::T1, M::T0, M::T2);
        self.m.mul(true, M::T0, M::T0, M::T2);
        let normal = self.m.new_label();
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Sge, normal);
        self.halve_wide();
        self.change_exponent(1);
        self.m.bind(normal);
        self.m.store(M::T1, M::FRAME, FIRST_HIGH, 8);
        self.m.store(M::T0, M::FRAME, FIRST_LOW, 8);
        self.m.fmov_to_gpr(true, M::T0, a);
        self.m.fmov_to_gpr(true, M::T1, b);
        self.m.alu(Alu::Xor, true, M::T0, M::T0, M::T1);
        if negates_product {
            self.m.alu_imm(Alu::Xor, true, M::T0, M::T0, SIGN);
        }
        self.m.store(M::T0, M::FRAME, FIRST_SIGN, 8);
        self.m.fmov_to_gpr(true, M::T1, c);
        self.m.alu(Alu::Xor, true, M::T1, M::T1, M::T0);
        if negates_addend {
            self.m.alu_imm(Alu::Xor, true, M::T1, M::T1, SIGN);
        }
        self.m.store(M::T1, M::FRAME, SIGNS_DIFFER, 8);

        // The term with the smaller exponent goes to T1 (high) and T0 (low).
        let addend_first = self.m.new_label();
        let far = self.m.new_label();
        let shifted = self.m.new_label();
        self.take_apart(c, M::V3);
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 1);
        self.m.load(M::T2, M::FRAME, EXPONENT, 4, true);
        self.m.alu(Alu::Sub, true, M::T2, M::T2, M::T1);
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Slt, addend_first);
        self.m.cmp_imm(true, M::T2, 64);
        self.m.jump_if(Cc::Uge, far);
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
        self.m.fmov_to_gpr(true, M::T1, M::V2);
        self.m.jump(shifted);

        self.m.bind(far);
        self.m.alu_imm(Alu::Sub, true, M::T2, M::T2, 64);
        self.drop_digits();
        self.m.imm(M::T1, 0);
        self.m.jump(shifted);

        self.m.bind(addend_first);
        self.shift_product();
        self.m.bind(shifted);
        self.add_wide(to, mode, done);
        self.m.bind(ready);
    }

    /// Halve the 128-bit number in `T1` (high) and `T0` (low), which is even.
    /// Changes `T2`.
    fn halve_wide(&mut self) {
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 1);
        self.m.shift_imm(Shift::Shl, true, M::T2, M::T1, 63);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T2);
        self.m.shift_imm(Shift::Shr, true, M::T1, M::T1, 1);
    }

    /// Add `difference` to the exponent in the frame. Changes `T2`.
    fn change_exponent(&mut self, difference: i64) {
        self.m.load(M::T2, M::FRAME, EXPONENT, 4, true);
        self.m.alu_imm(Alu::Add, true, M::T2, M::T2, difference);
        self.m.store(M::T2, M::FRAME, EXPONENT, 4);
    }

    /// Exchange the product with the addend, whose significand is in `T0` and
    /// whose exponent is in `T1`. `T2` = the difference of the exponents, which is
    /// negative. Leaves the product in `T1` (high) and `T0` (low).
    fn shift_product(&mut self) {
        let one = self.m.new_label();
        let ready = self.m.new_label();
        self.m.store(M::T1, M::FRAME, EXPONENT, 4);
        self.m.fmov_from_gpr(true, M::V1, M::T0);
        self.m.load(M::T0, M::FRAME, FIRST_SIGN, 8, false);
        self.m.load(M::T1, M::FRAME, SIGNS_DIFFER, 8, false);
        self.m.alu(Alu::Xor, true, M::T0, M::T0, M::T1);
        self.m.store(M::T0, M::FRAME, FIRST_SIGN, 8);
        self.m.load(M::T1, M::FRAME, FIRST_HIGH, 8, false);
        self.m.load(M::T0, M::FRAME, FIRST_LOW, 8, false);
        self.m.cmp_imm(true, M::T2, -1);
        self.m.jump_if(Cc::Eq, one);
        // The difference of the terms has the first digit in one of the first
        // three bits, so 64 bits are enough.
        self.m.fmov_from_gpr(true, M::V2, M::T2);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.set(Cc::Ne, M::T0);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T1);
        self.m.fmov_to_gpr(true, M::T1, M::V2);
        self.m.imm(M::T2, 0);
        self.m.alu(Alu::Sub, true, M::T2, M::T2, M::T1);
        self.drop_digits();
        self.m.mov(M::T1, M::T0);
        self.m.imm(M::T0, 0);
        self.m.jump(ready);
        self.m.bind(one);
        self.halve_wide();
        self.m.bind(ready);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        self.m.store(M::T2, M::FRAME, FIRST_HIGH, 8);
        self.m.imm(M::T2, 0);
        self.m.store(M::T2, M::FRAME, FIRST_LOW, 8);
    }

    /// Add the term in `T1` (high) and `T0` (low) to the one in the frame. Only
    /// that has a smaller magnitude if both have the same exponent. A sum of zero
    /// continues at `done`.
    fn add_wide(&mut self, to: Fsz, mode: u8, done: Label) {
        let subtract = self.m.new_label();
        let zero = self.m.new_label();
        let positive = self.m.new_label();
        let has_high_half = self.m.new_label();
        let shift_right = self.m.new_label();
        let ready = self.m.new_label();
        self.m.fmov_from_gpr(true, M::V0, M::T0);
        self.m.fmov_from_gpr(true, M::V1, M::T1);
        self.m.load(M::T2, M::FRAME, FIRST_SIGN, 8, false);
        self.m.fmov_from_gpr(true, M::V3, M::T2);
        self.m.load(M::T2, M::FRAME, SIGNS_DIFFER, 8, false);
        self.m.load(M::T0, M::FRAME, FIRST_LOW, 8, false);
        self.m.load(M::T1, M::FRAME, FIRST_HIGH, 8, false);
        self.m.cmp_imm(true, M::T2, 0);
        self.m.fmov_to_gpr(true, M::T2, M::V0);
        self.m.jump_if(Cc::Slt, subtract);
        self.m.alu(Alu::Add, true, M::T0, M::T0, M::T2);
        self.m.cmp(true, M::T0, M::T2);
        self.m.set(Cc::Ult, M::T2);
        self.m.alu(Alu::Add, true, M::T1, M::T1, M::T2);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        self.m.alu(Alu::Add, true, M::T1, M::T1, M::T2);
        self.m.jump(shift_right);

        self.m.bind(subtract);
        self.m.alu(Alu::Sub, true, M::T0, M::T0, M::T2);
        // The difference plus the subtrahend overflows if it borrows.
        self.m.alu_imm(Alu::Xor, true, M::T2, M::T2, -1);
        self.m.cmp(true, M::T0, M::T2);
        self.m.set(Cc::Ugt, M::T2);
        self.m.alu(Alu::Sub, true, M::T1, M::T1, M::T2);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        self.m.alu(Alu::Sub, true, M::T1, M::T1, M::T2);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Sge, positive);
        self.m.alu_imm(Alu::Xor, true, M::T1, M::T1, -1);
        self.m.alu_imm(Alu::Xor, true, M::T0, M::T0, -1);
        self.m.alu_imm(Alu::Add, true, M::T0, M::T0, 1);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.set(Cc::Eq, M::T2);
        self.m.alu(Alu::Add, true, M::T1, M::T1, M::T2);
        self.m.fsign(Fsz::D, true, false, M::V3, M::V3, M::V3);
        self.m.bind(positive);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Ne, has_high_half);
        self.m.mov(M::T1, M::T0);
        self.m.imm(M::T0, 0);
        self.change_exponent(-64);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, zero);
        self.m.jump_if(Cc::Slt, shift_right);
        self.m.bind(has_high_half);

        // Move the first digit to bit 62 of the high half.
        self.m.unary(Unary::Clz, true, M::T2, M::T1);
        self.m.alu_imm(Alu::Sub, true, M::T2, M::T2, 1);
        self.m.fmov_from_gpr(true, M::V0, M::T0);
        self.m.fmov_from_gpr(true, M::V1, M::T2);
        self.m.mov(M::T0, M::T1);
        self.m.shift(Shift::Shl, true, M::T0, M::T0, M::T2);
        self.m.fmov_from_gpr(true, M::V2, M::T0);
        self.m.fmov_to_gpr(true, M::T0, M::V0);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        self.m.shift(Shift::Shl, true, M::T0, M::T0, M::T2);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.set(Cc::Ne, M::T1);
        self.m.fmov_to_gpr(true, M::T0, M::V2);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T1);
        self.m.fmov_from_gpr(true, M::V2, M::T0);
        self.m.fmov_to_gpr(true, M::T0, M::V0);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 1);
        self.m.alu_imm(Alu::Xor, true, M::T2, M::T2, -1);
        self.m.shift(Shift::Shr, true, M::T0, M::T0, M::T2);
        self.m.fmov_to_gpr(true, M::T1, M::V2);
        self.m.alu(Alu::Or, true, M::T1, M::T1, M::T0);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        self.m.load(M::T0, M::FRAME, EXPONENT, 4, true);
        self.m.alu(Alu::Sub, true, M::T0, M::T0, M::T2);
        self.m.jump(ready);

        self.m.bind(zero);
        self.load_zero_sum(to, mode);
        self.m.jump(done);

        self.m.bind(shift_right);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.set(Cc::Ne, M::T0);
        self.m.alu(Alu::Or, true, M::T1, M::T1, M::T0);
        self.absorb_carry();
        self.m.bind(ready);
    }

    /// The significand and the exponent of the normal number in `V3`, whose error
    /// is in `V2` if `has_error` is set. The result has a smaller format, so the
    /// size of the error makes no difference.
    pub(super) fn find_significand(&mut self, has_error: bool) {
        let exact = self.m.new_label();
        let known = self.m.new_label();
        self.m.fmov_to_gpr(true, M::T0, M::V3);
        if has_error {
            let same_sign = self.m.new_label();
            self.m.fmov_to_gpr(true, M::T1, M::V2);
            self.m.shift_imm(Shift::Shl, true, M::T2, M::T1, 1);
            self.m.cmp_imm(true, M::T2, 0);
            self.m.jump_if(Cc::Eq, exact);
            self.m.alu(Alu::Xor, true, M::T1, M::T1, M::T0);
            self.m.cmp_imm(true, M::T1, 0);
            self.m.jump_if(Cc::Sge, same_sign);
            // The bits of a number less one are its neighbor towards zero.
            self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
            self.m.bind(same_sign);
            self.m.imm(M::T1, 1);
            self.m.jump(known);
        }
        self.m.bind(exact);
        self.m.imm(M::T1, 0);
        self.m.bind(known);
        // T1 = the rest of the significand of T0
        self.m
            .shift_imm(Shift::Shl, true, M::T2, M::T0, 64 - EXPLICIT);
        self.m.shift_imm(Shift::Shr, true, M::T2, M::T2, 2);
        self.m.alu(Alu::Or, true, M::T1, M::T1, M::T2);
        self.m.alu_imm(Alu::Or, true, M::T1, M::T1, FIRST_DIGIT);
        self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
        self.m
            .shift_imm(Shift::Shr, true, M::T0, M::T0, EXPLICIT + 1);
        self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, BIAS);
    }

    /// Convert the 64-bit integer in `T0` to a number of size `to` in the rounding
    /// mode `mode`. `T0` = its bits. The host can round in another mode. Changes
    /// `T1`, `T2` and `V0` to `V3`.
    pub(super) fn round_integer_in_any_mode(&mut self, signed: bool, to: Fsz, mode: u8) {
        let done = self.m.new_label();
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Eq, done);
        if signed {
            self.m.fmov_from_gpr(true, M::V3, M::T0);
            self.m.shift_imm(Shift::Sar, true, M::T1, M::T0, 63);
            self.m.alu(Alu::Xor, true, M::T0, M::T0, M::T1);
            self.m.alu(Alu::Sub, true, M::T0, M::T0, M::T1);
        } else {
            self.m.imm(M::T1, 0);
            self.m.fmov_from_gpr(true, M::V3, M::T1);
        }
        self.m.unary(Unary::Clz, true, M::T2, M::T0);
        self.m.imm(M::T1, 62);
        self.m.alu(Alu::Sub, true, M::T1, M::T1, M::T2);
        self.m.store(M::T1, M::FRAME, EXPONENT, 4);
        self.m.shift(Shift::Shl, true, M::T0, M::T0, M::T2);
        // The first digit is in bit 63, which adds one to the exponent.
        self.m.mov(M::T1, M::T0);
        self.absorb_carry();
        self.round_significand(to, mode);
        self.m.bind(done);
    }

    /// `T0` = the bits of the number of size `to` that the exact result rounds to
    /// in the rounding mode `mode`. Adds its flags to `fflags`. Changes `T1`, `T2`
    /// and `V0`.
    pub(super) fn round_significand(&mut self, to: Fsz, mode: u8) {
        let digits = to.digits();
        let dropped = 63 - digits;
        let mask = (1u64 << dropped) - 1;
        // The exponents of the normal numbers have fields from 1.
        let least = 2 - (1 << (to.bits() - digits - 1));
        let tiny = self.m.new_label();
        let small = self.m.new_label();
        let exact = self.m.new_label();
        let overflow = self.m.new_label();
        let signed = self.m.new_label();

        self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, least);
        self.m.cmp_imm(true, M::T0, 0);
        self.m.jump_if(Cc::Slt, small);
        self.m.test_imm(M::T1, mask);
        self.m.jump_if(Cc::Eq, exact);
        self.record_flags(INEXACT);
        self.m.bind(exact);
        self.round_digits(dropped, mode);
        // The first digit adds one to the exponent field, and so does a carry.
        self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, digits - 1);
        self.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
        self.m.imm(M::T1, to.infinity());
        self.m.cmp(true, M::T0, M::T1);
        self.m.jump_if(Cc::Uge, overflow);
        self.m.jump(signed);

        self.m.bind(small);
        // A result is not tiny if it becomes the smallest normal number when it
        // is rounded to as many digits as that one has.
        self.m.cmp_imm(true, M::T0, -1);
        self.m.jump_if(Cc::Ne, tiny);
        self.m.fmov_from_gpr(true, M::V0, M::T1);
        self.round_digits(dropped, mode);
        self.m.test_imm(M::T1, 1 << digits);
        self.m.fmov_to_gpr(true, M::T1, M::V0);
        self.m.jump_if(Cc::Eq, tiny);
        self.record_flags(INEXACT);
        self.m.imm(M::T0, to.least_normal());
        self.m.jump(signed);

        self.m.bind(tiny);
        self.m.imm(M::T2, 0);
        self.m.alu(Alu::Sub, true, M::T2, M::T2, M::T0);
        self.m.mov(M::T0, M::T1);
        self.drop_digits();
        self.m.mov(M::T1, M::T0);
        let exact = self.m.new_label();
        self.m.test_imm(M::T1, mask);
        self.m.jump_if(Cc::Eq, exact);
        self.record_flags(INEXACT | UNDERFLOW);
        self.m.bind(exact);
        self.round_digits(dropped, mode);
        self.m.mov(M::T0, M::T1);
        self.m.jump(signed);

        self.m.bind(overflow);
        self.record_flags(INEXACT | OVERFLOW);
        self.load_overflow(to, mode);

        self.m.bind(signed);
        self.m.fmov_to_gpr(true, M::T1, M::V3);
        self.m.shift_imm(Shift::Shr, true, M::T1, M::T1, 63);
        self.m
            .shift_imm(Shift::Shl, true, M::T1, M::T1, to.bits() - 1);
        self.m.alu(Alu::Or, true, M::T0, M::T0, M::T1);
    }

    /// Drop the lowest `dropped` digits of the significand in `T1` and round it in
    /// the rounding mode `mode`. Changes `T2`.
    fn round_digits(&mut self, dropped: u32, mode: u8) {
        let mask = (1i64 << dropped) - 1;
        let half = 1i64 << (dropped - 1);
        let rounded = self.m.new_label();
        match mode {
            TOWARD_ZERO => {}
            DOWN | UP => {
                // Only the results of one sign move away from zero.
                self.m.fmov_to_gpr(true, M::T2, M::V3);
                self.m.shift_imm(Shift::Sar, true, M::T2, M::T2, 63);
                if mode == UP {
                    self.m.alu_imm(Alu::Xor, true, M::T2, M::T2, -1);
                }
                self.m.alu_imm(Alu::And, true, M::T2, M::T2, mask);
                self.m.alu(Alu::Add, true, M::T1, M::T1, M::T2);
            }
            AWAY => self.m.alu_imm(Alu::Add, true, M::T1, M::T1, half),
            _ => {
                if mode == DYNAMIC {
                    let directed = self.cold(move |e| {
                        e.jump_unless_away(DYNAMIC, rounded);
                        e.m.alu_imm(Alu::Add, true, M::T1, M::T1, mask);
                        e.m.jump(rounded);
                        Ok(())
                    });
                    self.jump_if_directed(directed);
                }
                // The last digit becomes even if nothing remains.
                self.m.alu_imm(Alu::Add, true, M::T1, M::T1, half);
                self.m.alu_imm(Alu::And, true, M::T2, M::T1, mask);
                self.m.cmp_imm(true, M::T2, 0);
                self.m.set(Cc::Eq, M::T2);
                self.m.shift_imm(Shift::Shl, true, M::T2, M::T2, dropped);
                self.m.alu(Alu::AndNot, true, M::T1, M::T1, M::T2);
            }
        }
        self.m.bind(rounded);
        self.m.shift_imm(Shift::Shr, true, M::T1, M::T1, dropped);
    }

    /// `T0` = the magnitude of a result that is too large. Changes `T1` and `T2`.
    fn load_overflow(&mut self, to: Fsz, mode: u8) {
        let infinity = to.infinity();
        match mode {
            DYNAMIC => {
                let largest = self.m.new_label();
                let ready = self.m.new_label();
                let directed = self.cold(move |e| {
                    e.jump_unless_away(DYNAMIC, largest);
                    e.m.jump(ready);
                    e.m.bind(largest);
                    e.m.imm(M::T0, infinity - 1);
                    e.m.jump(ready);
                    Ok(())
                });
                self.m.imm(M::T0, infinity);
                self.jump_if_directed(directed);
                self.m.bind(ready);
            }
            TOWARD_ZERO => self.m.imm(M::T0, infinity - 1),
            DOWN | UP => {
                self.m.fmov_to_gpr(true, M::T1, M::V3);
                self.m.shift_imm(Shift::Sar, true, M::T1, M::T1, 63);
                if mode == DOWN {
                    self.m.alu_imm(Alu::Xor, true, M::T1, M::T1, -1);
                }
                // All ones for the sign that rounds towards zero.
                self.m.imm(M::T0, infinity);
                self.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
            }
            _ => self.m.imm(M::T0, infinity),
        }
    }
}
