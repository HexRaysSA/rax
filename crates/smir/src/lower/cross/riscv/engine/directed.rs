//! Arithmetic that rounds in another mode than the one of the host: the mode that
//! an instruction names, or ties away from zero in `frm`.
//!
//! The host rounds to nearest here, because selecting another mode takes longer
//! than two dozen operations. Its result is one of the two numbers next to the
//! exact one. The error of the result, which is the exact result less this one,
//! tells whether the instruction returns the other neighbor.
//!
//! The error of a binary64 operation is a number that the host computes exactly.
//! The error of a fused one consists of two numbers, whose rounded sum has its
//! sign. Operations on smaller numbers are computed in binary64, and the error
//! arises in the conversion of the result.
//!
//! An operation is inexact in every rounding mode or in none, so its flags are
//! correct as well. This holds while results and errors stay in the normal
//! range. A zero, an infinity or a NaN among the operands makes the result exact.
//! The runtime computes the others, before the host raises a flag that the
//! instruction does not raise.

use super::masm::{Alu, Cc, Farith, Fsz, Label, Masm, Shift, Simd};
use super::{Engine, frame, unsupported};
use crate::lower::LowerError;

/// Rounding modes in the encoding of an instruction.
const TOWARD_ZERO: u8 = 1;
const DOWN: u8 = 2;
const UP: u8 = 3;
/// To nearest, ties away from zero.
pub(super) const AWAY: u8 = 4;

/// Exponent bias of binary64.
const BIAS: i64 = 1023;
/// Explicit bits of the significand of binary64.
const SIGNIFICAND: u32 = 52;

/// Operation that can round in a mode that the host does not use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rounded {
    Sum,
    Difference,
    Product,
    Quotient,
    SquareRoot,
    /// Negated product and negated addend.
    Fused(bool, bool),
    Convert,
}

impl Rounded {
    /// Whether generated code computes the operation for operands of size `from`
    /// and results of size `to` in the rounding mode `mode`.
    pub fn is_supported(self, [to, from]: [Fsz; 2], mode: u8, has_fma: bool) -> bool {
        let has_form = match self {
            Self::Convert => to.bits() < from.bits(),
            Self::Sum | Self::Difference => true,
            _ => from != Fsz::D || has_fma,
        };
        has_form && matches!(mode, TOWARD_ZERO..=AWAY)
    }

    pub fn operands(self) -> usize {
        match self {
            Self::SquareRoot | Self::Convert => 1,
            Self::Fused(..) => 3,
            _ => 2,
        }
    }

    /// The two terms if the operation adds. The last operand is the second one,
    /// and `product` tells whether the first one is a product of two operands.
    fn terms(self, product: bool, [a, b, c]: [Simd; 3]) -> Option<[Term; 2]> {
        let term = |number, factor, is_negated| Term {
            number,
            factor,
            is_negated,
        };
        match self {
            Self::Sum => Some([term(a, None, false), term(b, None, false)]),
            Self::Difference => Some([term(a, None, false), term(b, None, true)]),
            Self::Fused(first, second) if product => {
                Some([term(a, Some(b), first), term(c, None, second)])
            }
            Self::Fused(first, second) => Some([term(a, None, first), term(b, None, second)]),
            _ => None,
        }
    }
}

/// Term of a sum: a number or the product of two.
#[derive(Clone, Copy)]
struct Term {
    number: Simd,
    factor: Option<Simd>,
    is_negated: bool,
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Compute an operation with operands of size `from` and a result of size
    /// `to` in the rounding mode `mode`. The host rounds to nearest, ties to
    /// even. Branches to `slow` if the runtime has to repeat the operation.
    /// Changes `T0` to `T2` and `V0` to `V3`, which can hold the operands.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn round_in_mode(
        &mut self,
        form: Rounded,
        [to, from]: [Fsz; 2],
        mode: u8,
        out: Simd,
        operands: [Simd; 3],
        slow: Label,
    ) -> Result<(), LowerError> {
        let ready = self.m.new_label();
        let keeps_format = from == Fsz::D && form != Rounded::Convert;
        let exact = self.cold(move |e| {
            if keeps_format {
                e.compute_exact(form, mode, operands, slow);
            } else {
                e.narrow_exact(form, to, mode, slow);
            }
            e.m.jump(ready);
            Ok(())
        });
        let result = if keeps_format {
            self.compute_with_error(form, mode, operands, exact)?;
            M::V3
        } else {
            self.compute_and_narrow(form, [to, from], mode, operands, exact);
            self.move_result(to, M::V1);
            M::V1
        };
        match (mode, form) {
            // These never lie in the middle of two numbers.
            (AWAY, Rounded::Quotient | Rounded::SquareRoot) => {}
            (AWAY, _) => self.break_tie(to, result),
            _ => {
                let divisor = (form == Rounded::Quotient && from == Fsz::D).then_some(operands[1]);
                // Only terms that cancel have an exact sum of zero here.
                let negative_zero =
                    mode == DOWN && keeps_format && form.terms(true, operands).is_some();
                self.step_to_neighbor(to, mode, divisor, negative_zero);
            }
        }
        self.m.bind(ready);
        if to == Fsz::H {
            // Binary16 values are kept with their NaN box.
            self.m.alu_imm(Alu::Or, true, M::T0, M::T0, !0xffff);
        }
        self.m.fmov_from_gpr(to != Fsz::S, out, M::T0);
        Ok(())
    }

    /// Convert the 64-bit integer in `T0` to a number of size `to` in the
    /// rounding mode `mode`, under the rules of [`Self::round_in_mode`].
    pub(super) fn round_integer(
        &mut self,
        signed: bool,
        to: Fsz,
        mode: u8,
        out: Simd,
        slow: Label,
    ) -> Result<(), LowerError> {
        /// The bits below the 53 highest ones.
        const LOW: i64 = 0x7ff;
        let size = Fsz::D;
        let operands = [M::V0, M::V1, M::V2];
        if to == size {
            // Binary64 holds both parts of the integer.
            self.m.alu_imm(Alu::And, true, M::T1, M::T0, LOW);
            self.m.alu_imm(Alu::And, true, M::T0, M::T0, !LOW);
            self.m.int_to_float(signed, true, size, M::V0, M::T0);
            self.m.int_to_float(true, true, size, M::V1, M::T1);
            return self.round_in_mode(Rounded::Sum, [to, size], mode, out, operands, slow);
        }
        self.fit_double(signed);
        self.m.int_to_float(signed, true, size, M::V0, M::T0);
        self.round_in_mode(Rounded::Convert, [to, size], mode, out, operands, slow)
    }

    /// Replace an integer in `T0` that binary64 cannot hold by another one that
    /// rounds to the same smaller number in every mode. It moves the 11 lowest
    /// bits into a sticky bit, which lies below the last place of the result.
    /// Changes `T1`.
    pub(super) fn fit_double(&mut self, signed: bool) {
        const DROPPED: i64 = 0x7ff;
        let exact = self.m.new_label();
        if signed {
            // Only the sign remains of a magnitude below 2^53.
            self.m.shift_imm(Shift::Sar, true, M::T1, M::T0, 53);
            self.m.alu_imm(Alu::Add, true, M::T1, M::T1, 1);
            self.m.cmp_imm(true, M::T1, 1);
        } else {
            self.m.shift_imm(Shift::Shr, true, M::T1, M::T0, 53);
            self.m.cmp_imm(true, M::T1, 0);
        }
        self.m.jump_if(Cc::Ule, exact);
        self.m.alu_imm(Alu::And, true, M::T1, M::T0, DROPPED);
        self.m.alu_imm(Alu::Add, true, M::T1, M::T1, DROPPED);
        self.m.alu(Alu::Or, true, M::T0, M::T1, M::T0);
        self.m.alu_imm(Alu::And, true, M::T0, M::T0, !DROPPED);
        self.m.bind(exact);
    }

    /// `T0` = the bits of the number in `result`.
    pub(super) fn move_result(&mut self, to: Fsz, result: Simd) {
        self.m.fmov_to_gpr(to == Fsz::D, M::T0, result);
        if to == Fsz::H {
            self.m.extend(M::T0, M::T0, 16, false);
        }
    }

    /// Compute a binary64 operation in `T0` if an operand makes it exact, and
    /// branch to `slow` otherwise. Changes `T1`, `T2`, `V0` and `V3`.
    fn compute_exact(&mut self, form: Rounded, mode: u8, operands: [Simd; 3], slow: Label) {
        let size = Fsz::D;
        let exact = self.m.new_label();
        for (n, operand) in operands.into_iter().enumerate().take(form.operands()) {
            self.m.fmov_to_gpr(true, M::T0, operand);
            if form == Rounded::SquareRoot {
                // The root of a negative number is a NaN.
                self.m.cmp_imm(true, M::T0, 0);
                self.m.jump_if(Cc::Slt, exact);
            }
            // The shift moves the sign out of the register.
            self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
            let mut least = size.infinity() << 1;
            if n < 2 {
                // Zero becomes the largest number. A product to which it is added
                // can still be inexact.
                self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
                least -= 1;
            }
            self.m.imm(M::T1, least);
            self.m.cmp(true, M::T0, M::T1);
            self.m.jump_if(Cc::Uge, exact);
        }
        self.m.jump(slow);

        self.m.bind(exact);
        self.compute_in_host(form, [size; 2], M::V3, operands);
        self.canonicalize_result(form, size, M::V3, operands);
        self.move_result(size, M::V3);
        if let Some(terms) = form.terms(true, operands) {
            self.sign_zero(size, mode, terms);
        }
    }

    /// `out` = the result in the rounding mode of the host.
    pub(super) fn compute_in_host(
        &mut self,
        form: Rounded,
        [to, from]: [Fsz; 2],
        out: Simd,
        [a, b, c]: [Simd; 3],
    ) {
        match form {
            Rounded::Sum => self.m.farith(Farith::Add, to, out, a, b),
            Rounded::Difference => self.m.farith(Farith::Sub, to, out, a, b),
            Rounded::Product => self.m.farith(Farith::Mul, to, out, a, b),
            Rounded::Quotient => self.m.farith(Farith::Div, to, out, a, b),
            Rounded::SquareRoot => self.m.fsqrt(to, out, a),
            Rounded::Fused(product, addend) => self.m.fma(to, product, addend, out, a, b, c),
            Rounded::Convert => self.m.fconvert(to, out, from, a),
        }
    }

    /// Replace a NaN that [`Self::compute_in_host`] returned by the canonical
    /// one. Changes `T0` and `V0`.
    pub(super) fn canonicalize_result(
        &mut self,
        form: Rounded,
        to: Fsz,
        result: Simd,
        [a, b, _]: [Simd; 3],
    ) {
        if matches!(form, Rounded::Fused(..)) {
            self.canonicalize_fused(to, result, a, b);
        } else {
            self.canonicalize(to, result);
        }
    }

    /// Convert the result of [`Self::compute_and_narrow`] in `V3` to `T0` if it
    /// is a zero, an infinity or a NaN, and branch to `slow` otherwise. The terms
    /// of a sum are in `V0` and `V1`. Changes `T1`, `T2`, `V2` and `V3`.
    fn narrow_exact(&mut self, form: Rounded, to: Fsz, mode: u8, slow: Label) {
        let size = Fsz::D;
        self.m.fmov_to_gpr(true, M::T0, M::V3);
        // The shift moves the sign out of the register, and the subtraction makes
        // zero the largest number.
        self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
        self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
        self.m.imm(M::T1, (size.infinity() << 1) - 1);
        self.m.cmp(true, M::T0, M::T1);
        self.m.jump_if(Cc::Ult, slow);
        if matches!(form, Rounded::Fused(true, _)) {
            self.m.fsign(size, true, false, M::V3, M::V3, M::V3);
        }
        self.m.fconvert(to, M::V2, size, M::V3);
        self.canonicalize(to, M::V2);
        self.move_result(to, M::V2);
        if let Some(terms) = form.terms(false, [M::V0, M::V1, M::V2]) {
            self.sign_zero(to, mode, terms);
        }
    }

    /// Give a sum in `T0` that is zero its sign. It is negative if both terms
    /// are, or if one of them is and `mode` rounds down. Changes `T1` and `T2`.
    fn sign_zero(&mut self, to: Fsz, mode: u8, terms: [Term; 2]) {
        let ready = self.m.new_label();
        self.m
            .shift_imm(Shift::Shl, true, M::T1, M::T0, 65 - to.bits());
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Ne, ready);
        for (term, sign) in terms.into_iter().zip([M::T1, M::T2]) {
            self.m.fmov_to_gpr(true, sign, term.number);
            if let Some(factor) = term.factor {
                self.m.fmov_to_gpr(true, M::T0, factor);
                self.m.alu(Alu::Xor, true, sign, sign, M::T0);
            }
            if term.is_negated {
                self.m.alu_imm(Alu::Xor, true, sign, sign, -1);
            }
        }
        let either = if mode == DOWN { Alu::Or } else { Alu::And };
        self.m.alu(either, true, M::T0, M::T1, M::T2);
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 63);
        self.m
            .shift_imm(Shift::Shl, true, M::T0, M::T0, to.bits() - 1);
        self.m.bind(ready);
    }

    /// Compute a binary64 operation in `T0` and `V3` and its error in `V2`. The
    /// error of a quotient is multiplied by the divisor. Branches to `other` for
    /// operands of which this is not known to be possible.
    fn compute_with_error(
        &mut self,
        form: Rounded,
        mode: u8,
        operands: [Simd; 3],
        other: Label,
    ) -> Result<(), LowerError> {
        let [a, b, _] = operands;
        // Products and quotients of these numbers stay in the normal range, and
        // so do the errors, which are multiples of the product of the last
        // places of two operands.
        for operand in [a, b].into_iter().take(form.operands()) {
            let is_root = form == Rounded::SquareRoot;
            self.require_exponent(operand, is_root, -400..501, other);
        }
        let size = Fsz::D;
        match form {
            Rounded::Sum | Rounded::Difference => {
                self.add(form == Rounded::Difference, a, b);
                self.find_sum_error(form == Rounded::Difference, a, b);
            }
            Rounded::Product => {
                self.m.farith(Farith::Mul, size, M::V3, a, b);
                self.m.fma(size, false, true, M::V2, a, b, M::V3);
            }
            Rounded::Quotient => {
                self.m.farith(Farith::Div, size, M::V3, a, b);
                self.m.fma(size, true, false, M::V2, M::V3, b, a);
            }
            Rounded::SquareRoot => {
                self.m.fsqrt(size, M::V3, a);
                self.m.fma(size, true, false, M::V2, M::V3, M::V3, a);
            }
            Rounded::Fused(product, addend) => {
                self.fuse_with_error([product, addend], mode, operands, other);
                return Ok(());
            }
            Rounded::Convert => return unsupported("error of a binary64 conversion"),
        }
        self.move_result(size, M::V3);
        Ok(())
    }

    /// [`Self::compute_with_error`] for a fused operation with a negated product
    /// or addend, whose factors have been checked. The error is the rounded sum
    /// of the two numbers of which it consists, so it is correct if it is a power
    /// of two. This is the algorithm of S. Boldo and J.-M. Muller, "Exact and
    /// approximated error of the FMA", IEEE Transactions on Computers 60(2), 2011.
    fn fuse_with_error(
        &mut self,
        [product, addend]: [bool; 2],
        mode: u8,
        [a, b, c]: [Simd; 3],
        other: Label,
    ) {
        let size = Fsz::D;
        let ready = self.m.new_label();
        let zero = self.cold(move |e| {
            e.m.fmov_to_gpr(true, M::T0, c);
            e.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
            e.m.cmp_imm(true, M::T0, 0);
            e.m.jump_if(Cc::Ne, other);
            e.m.jump(ready);
            Ok(())
        });
        // The last place of a number below these could be too small for an error,
        // and a sum with one above them could overflow.
        self.require_exponent(c, false, -900..1001, zero);
        self.m.bind(ready);

        self.m.fma(size, product, addend, M::V3, a, b, c);
        self.move_result(size, M::V3);
        // The other operations can be inexact when this one is not.
        self.m.float_save_flags(frame::RESULT);

        // The rounded product and its error, and the sum of the latter and `c`.
        self.m.farith(Farith::Mul, size, M::V3, a, b);
        if product {
            self.m.fsign(size, true, false, M::V3, M::V3, M::V3);
        }
        self.m.fmov_to_gpr(true, M::T1, M::V3);
        self.m.fma(size, product, true, M::V1, a, b, M::V3);
        if addend {
            self.m.fsign(size, true, false, M::V0, c, c);
        } else {
            self.m.fmov(M::V0, c);
        }
        self.add(false, M::V0, M::V1);
        self.find_sum_error(false, M::V0, M::V1);
        self.m.fmov_to_gpr(true, M::T2, M::V2);

        // The sum of both products, less the result.
        self.m.fmov(M::V1, M::V3);
        self.m.fmov_from_gpr(true, M::V0, M::T1);
        self.add(false, M::V0, M::V1);
        self.find_sum_error(false, M::V0, M::V1);
        self.m.fmov_from_gpr(true, M::V0, M::T0);
        self.m.farith(Farith::Sub, size, M::V3, M::V3, M::V0);
        self.m.farith(Farith::Add, size, M::V3, M::V3, M::V2);
        self.m.fmov_from_gpr(true, M::V1, M::T2);
        self.m.farith(Farith::Add, size, M::V2, M::V3, M::V1);

        self.m.fmov_to_gpr(true, M::T1, M::V2);
        let known = self.m.new_label();
        let exact = self.cold(move |e| {
            e.m.float_restore_flags(frame::RESULT);
            e.m.jump(known);
            Ok(())
        });
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, exact);
        self.m.bind(known);
        if mode != AWAY {
            return;
        }
        // An error that is no power of two is not half the distance of two
        // numbers. If its second part is not zero, the first one becomes one that
        // cannot be mistaken for that.
        let is_complete = self.m.new_label();
        let more = self.cold(move |e| {
            e.m.alu_imm(Alu::Or, true, M::T1, M::T1, 1);
            e.m.fmov_from_gpr(true, M::V2, M::T1);
            e.m.jump(is_complete);
            Ok(())
        });
        self.m.farith(Farith::Sub, size, M::V3, M::V2, M::V3);
        self.m.farith(Farith::Sub, size, M::V1, M::V1, M::V3);
        self.m.fmov_to_gpr(true, M::T2, M::V1);
        self.m.shift_imm(Shift::Shl, true, M::T2, M::T2, 1);
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Ne, more);
        self.m.bind(is_complete);
        self.m.fmov(M::V3, M::V0);
    }

    /// Compute an operation on smaller numbers, or a conversion, in `V1` and its
    /// error in `V2`. Branches to `other` when `V3` holds a number outside of the
    /// normal range of the result, with the terms of a sum in `V0` and `V1`.
    fn compute_and_narrow(
        &mut self,
        form: Rounded,
        [to, from]: [Fsz; 2],
        mode: u8,
        operands: [Simd; 3],
        other: Label,
    ) {
        let size = Fsz::D;
        let [mut a, mut b, mut c] = operands;
        if from != size {
            for (operand, wide) in [&mut a, &mut b, &mut c]
                .into_iter()
                .zip([M::V0, M::V1, M::V2])
                .take(form.operands())
            {
                self.m.fconvert(size, wide, from, *operand);
                *operand = wide;
            }
        }
        // Sums of two binary16 numbers and all products are exact. A quotient or
        // a root that is no number of the result's size differs from all of
        // them in binary64 as well.
        let mut sum = None;
        match form {
            Rounded::Sum | Rounded::Difference => {
                let subtract = form == Rounded::Difference;
                self.add(subtract, a, b);
                sum = (from == Fsz::S).then_some((subtract, b));
            }
            Rounded::Product => self.m.farith(Farith::Mul, size, M::V3, a, b),
            Rounded::Quotient => self.m.farith(Farith::Div, size, M::V3, a, b),
            Rounded::SquareRoot => self.m.fsqrt(size, M::V3, a),
            Rounded::Fused(product, addend) => {
                self.m.farith(Farith::Mul, size, M::V0, a, b);
                self.m.fmov(M::V1, c);
                self.add(product != addend, M::V0, M::V1);
                sum = Some((product != addend, M::V1));
            }
            Rounded::Convert => self.m.fmov(M::V3, a),
        }
        // The conversion of other numbers raises more flags than inexact, and an
        // infinity has no error.
        let exponents = match form {
            _ if to == Fsz::H => -14..15,
            // A fused result below the normal numbers can be so close to the
            // smallest one that binary64 shows that one.
            Rounded::Fused(..) => -125..127,
            _ => -126..127,
        };
        self.require_exponent(M::V3, false, exponents, other);
        if let Some((subtract, addend)) = sum {
            self.find_sum_error(subtract, M::V0, addend);
        }
        if matches!(form, Rounded::Fused(true, _)) {
            for value in [M::V3, M::V2] {
                self.m.fsign(size, true, false, value, value, value);
            }
        }
        if mode == AWAY && matches!(form, Rounded::Fused(..)) {
            // A result can be next to the middle of two numbers by less than
            // binary64 shows. The other sums have too few bits for that.
            self.round_to_odd();
            sum = None;
        }
        self.m.fconvert(to, M::V1, size, M::V3);
        self.m.fconvert(size, M::V0, to, M::V1);
        self.m.farith(Farith::Sub, size, M::V0, M::V3, M::V0);
        if sum.is_some() {
            // The error of the conversion is zero or larger than the one of the
            // sum, which then only decides in the first case.
            self.m.farith(Farith::Add, size, M::V2, M::V2, M::V0);
        } else {
            self.m.fmov(M::V2, M::V0);
        }
    }

    /// Replace the normal number in `V3` by the odd one of the two numbers next
    /// to its sum with the error in `V2`, unless that is zero. Changes `T0` to
    /// `T2`.
    fn round_to_odd(&mut self) {
        let ready = self.m.new_label();
        let inexact = self.cold(move |e| {
            e.m.fmov_to_gpr(true, M::T0, M::V3);
            // All ones if the numbers have different signs. The bits of a number
            // less one are its neighbor towards zero.
            e.m.alu(Alu::Xor, true, M::T1, M::T1, M::T0);
            e.m.shift_imm(Shift::Sar, true, M::T1, M::T1, 63);
            e.m.alu_imm(Alu::Or, true, M::T1, M::T1, 1);
            // An odd number stays.
            e.m.alu_imm(Alu::And, true, M::T2, M::T0, 1);
            e.m.alu_imm(Alu::Sub, true, M::T2, M::T2, 1);
            e.m.alu(Alu::And, true, M::T1, M::T1, M::T2);
            e.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
            e.m.fmov_from_gpr(true, M::V3, M::T0);
            e.m.jump(ready);
            Ok(())
        });
        self.m.fmov_to_gpr(true, M::T1, M::V2);
        self.m.shift_imm(Shift::Shl, true, M::T2, M::T1, 1);
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Ne, inexact);
        self.m.bind(ready);
    }

    /// `V3 = a + b`, or `a - b` if `subtract` is set, in binary64.
    fn add(&mut self, subtract: bool, a: Simd, b: Simd) {
        let op = if subtract { Farith::Sub } else { Farith::Add };
        self.m.farith(op, Fsz::D, M::V3, a, b);
    }

    /// `V2` = the error of the finite sum that [`Self::add`] computed. Changes
    /// `V1`, which can be `b`.
    fn find_sum_error(&mut self, subtract: bool, a: Simd, b: Simd) {
        let size = Fsz::D;
        let (op, inverse) = if subtract {
            (Farith::Sub, Farith::Add)
        } else {
            (Farith::Add, Farith::Sub)
        };
        // The part of `b` in the sum, with the other sign in a difference. All
        // these operations are exact if the sum is.
        self.m.farith(Farith::Sub, size, M::V2, M::V3, a);
        self.m.farith(inverse, size, M::V1, b, M::V2);
        self.m.farith(Farith::Sub, size, M::V2, M::V3, M::V2);
        self.m.farith(Farith::Sub, size, M::V2, a, M::V2);
        self.m.farith(op, size, M::V2, M::V2, M::V1);
    }

    /// Branch to `slow` unless the binary64 number `value` has an exponent in
    /// `range` and is positive if `positive` is set. Changes `T0`.
    fn require_exponent(
        &mut self,
        value: Simd,
        positive: bool,
        range: std::ops::Range<i64>,
        slow: Label,
    ) {
        self.m.fmov_to_gpr(true, M::T0, value);
        let mut below = SIGNIFICAND;
        if !positive {
            // The shift moves the sign out of the register.
            self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 1);
            below += 1;
        }
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, below);
        self.m
            .alu_imm(Alu::Sub, true, M::T0, M::T0, BIAS + range.start);
        self.m.cmp_imm(true, M::T0, range.end - range.start);
        self.m.jump_if(Cc::Uge, slow);
    }

    /// Replace the result in `T0` by its neighbor if the error in `V2` tells
    /// that the exact result lies on the other side of it. An exact result of
    /// zero becomes -0 with `negative_zero`. Changes `T1` and `T2`.
    fn step_to_neighbor(&mut self, to: Fsz, mode: u8, divisor: Option<Simd>, negative_zero: bool) {
        let wide = to == Fsz::D;
        let ready = self.m.new_label();
        self.m.fmov_to_gpr(true, M::T1, M::V2);
        let exact = if negative_zero {
            self.cold(move |e| {
                e.m.cmp_imm(true, M::T0, 0);
                e.m.jump_if(Cc::Ne, ready);
                e.m.imm(M::T0, 1 << (to.bits() - 1));
                e.m.jump(ready);
                Ok(())
            })
        } else {
            ready
        };
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, exact);
        if let Some(divisor) = divisor {
            self.m.fmov_to_gpr(true, M::T2, divisor);
            self.m.alu(Alu::Xor, true, M::T1, M::T1, M::T2);
        }

        // All ones for a negative error and for a negative result.
        self.m.shift_imm(Shift::Sar, true, M::T1, M::T1, 63);
        let mut sign = M::T0;
        if to == Fsz::H {
            self.m.shift_imm(Shift::Shl, false, M::T2, M::T0, 16);
            sign = M::T2;
        }
        let top = if wide { 63 } else { 31 };
        self.m.shift_imm(Shift::Sar, wide, M::T2, sign, top);
        // The bits of a number less one are its neighbor towards zero, and the
        // next number above it has one more if it is positive and one less if it
        // is negative.
        match mode {
            TOWARD_ZERO => self.m.alu(Alu::Xor, wide, M::T1, M::T1, M::T2),
            UP => {
                self.m.alu(Alu::XorNot, wide, M::T1, M::T1, M::T2);
                self.m.alu(Alu::Sub, wide, M::T1, M::T2, M::T1);
            }
            _ => {
                self.m.alu(Alu::Xor, wide, M::T1, M::T1, M::T2);
                self.m.alu(Alu::Sub, wide, M::T1, M::T1, M::T2);
            }
        }
        self.m.alu(Alu::Add, wide, M::T0, M::T0, M::T1);
        self.m.bind(ready);
    }

    /// Replace the result in `T0` and `result` by its neighbor with the larger
    /// magnitude if the exact result lies in the middle of both, according to
    /// the error in `V2`. Changes `T1`, `T2`, `V0` and `V2`.
    fn break_tie(&mut self, to: Fsz, result: Simd) {
        let size = Fsz::D;
        self.m.alu_imm(Alu::Add, true, M::T1, M::T0, 1);
        self.m.fmov_from_gpr(true, M::V0, M::T1);
        // Twice the error of a tie is the distance of the neighbors. The
        // difference is exact for an error of zero, so it raises no other flag.
        self.m.farith(Farith::Sub, to, M::V0, M::V0, result);
        if to != size {
            self.m.fconvert(size, M::V0, to, M::V0);
        }
        self.m.farith(Farith::Add, size, M::V2, M::V2, M::V2);
        self.m.farith(Farith::Sub, size, M::V0, M::V0, M::V2);
        self.m.fmov_to_gpr(true, M::T2, M::V0);
        self.m.cmp_imm(true, M::T2, 0);
        self.m.select(Cc::Eq, M::T0, M::T1, M::T0);
    }
}
