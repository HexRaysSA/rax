//! Arithmetic that names another rounding mode than the one of the host.
//!
//! The host rounds to nearest here, because selecting another mode takes longer
//! than two dozen operations. Its result is one of the two numbers next to the
//! exact one. The error of the result, which is the exact result less this one,
//! tells whether the instruction returns the other neighbor.
//!
//! The error of a binary64 operation is a number that the host computes exactly.
//! Operations on smaller numbers are computed in binary64, and the error arises
//! in the conversion of the result.
//!
//! An operation is inexact in every rounding mode or in none, so its flags are
//! correct as well. This holds while results and errors stay in the normal
//! range. The runtime computes the others, before the host raises a flag that
//! the instruction does not raise.

use super::masm::{Alu, Cc, Farith, Fsz, Label, Masm, Shift, Simd};
use super::{Engine, unsupported};
use crate::lower::LowerError;

/// Rounding modes in the encoding of an instruction.
const TOWARD_ZERO: u8 = 1;
const DOWN: u8 = 2;
const UP: u8 = 3;
/// To nearest, ties away from zero.
const AWAY: u8 = 4;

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
            // The error of a fused binary64 operation consists of two numbers,
            // and the operations that compute it raise other flags. A fused
            // binary32 result can be next to the middle of two numbers by less
            // than binary64 shows.
            Self::Fused(..) => from != Fsz::D && mode != AWAY,
            Self::Convert => to.bits() < from.bits(),
            Self::Product | Self::Quotient | Self::SquareRoot => from != Fsz::D || has_fma,
            Self::Sum | Self::Difference => true,
        };
        has_form && matches!(mode, TOWARD_ZERO..=AWAY)
    }

    fn is_sum(self) -> bool {
        matches!(self, Self::Sum | Self::Difference)
    }

    fn operands(self) -> usize {
        match self {
            Self::SquareRoot | Self::Convert => 1,
            Self::Fused(..) => 3,
            _ => 2,
        }
    }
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
        let result = if from == Fsz::D && form != Rounded::Convert {
            self.compute_with_error(form, operands, slow)?;
            M::V3
        } else {
            self.compute_and_narrow(form, [to, from], operands, slow);
            M::V1
        };
        self.m.fmov_to_gpr(to == Fsz::D, M::T0, result);
        if to == Fsz::H {
            self.m.extend(M::T0, M::T0, 16, false);
        }
        match (mode, form) {
            // These never lie in the middle of two numbers.
            (AWAY, Rounded::Quotient | Rounded::SquareRoot) => {}
            (AWAY, _) => self.break_tie(to, result),
            _ => {
                let divisor = (form == Rounded::Quotient && from == Fsz::D).then_some(operands[1]);
                let negative_zero = mode == DOWN && from == Fsz::D && form.is_sum();
                self.step_to_neighbor(to, mode, divisor, negative_zero);
            }
        }
        if to == Fsz::H {
            // Binary16 values are kept with their NaN box.
            self.m.alu_imm(Alu::Or, true, M::T0, M::T0, !0xffff);
        }
        self.m.fmov_from_gpr(to != Fsz::S, out, M::T0);
        Ok(())
    }

    /// Compute a binary64 operation in `V3` and its error in `V2`. The error of
    /// a quotient is multiplied by the divisor.
    fn compute_with_error(
        &mut self,
        form: Rounded,
        [a, b, _]: [Simd; 3],
        slow: Label,
    ) -> Result<(), LowerError> {
        // Products and quotients of these numbers stay in the normal range, and
        // so do the errors, which are multiples of the product of the last
        // places of two operands.
        for operand in [a, b].into_iter().take(form.operands()) {
            let is_root = form == Rounded::SquareRoot;
            self.require_exponent(operand, is_root, -400..501, slow);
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
            Rounded::Fused(..) | Rounded::Convert => {
                return unsupported(format_args!("error of a binary64 operation {form:?}"));
            }
        }
        Ok(())
    }

    /// Compute an operation on smaller numbers, or a conversion, in `V1` and its
    /// error in `V2`.
    fn compute_and_narrow(
        &mut self,
        form: Rounded,
        [to, from]: [Fsz; 2],
        operands: [Simd; 3],
        slow: Label,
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
        self.require_exponent(M::V3, false, exponents, slow);
        if let Some((subtract, addend)) = sum {
            self.find_sum_error(subtract, M::V0, addend);
        }
        if matches!(form, Rounded::Fused(true, _)) {
            for value in [M::V3, M::V2] {
                self.m.fsign(size, true, false, value, value, value);
            }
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
