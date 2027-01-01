//! Checks for scalar arithmetic with FPSCR.FZ set, and for that of a VFP11.
//!
//! With the bit set, the guest replaces a subnormal operand by zero and
//! raises IDC, and a subnormal result by zero and raises UFC without IXC
//! (FPUnpack and FPRound in the Arm ARM). The host code runs without a flush and leaves the
//! instructions where the difference shows to the runtime. It finds them
//! before the operation if the host could raise an exception that the guest
//! does not. A sum or difference of normal numbers that is subnormal is
//! exact, so its check comes after the operation.
//!
//! The checks treat the least normal number as a subnormal one.

use super::super::copies::view;
use super::super::scalar::{Binary, Precision, Scalar};
use super::asm::{Arith, Cond, RAX, RDX, Reg, Rm, ShiftOp};
use super::scalar::RESULT;
use super::{Emitter, Label};

/// FPSCR.FZ.
const FLUSH_TO_ZERO: u32 = 1 << 24;

/// The bits below the exponent in a single, or in the upper word of a
/// double.
fn fraction_bits(precision: Precision) -> u32 {
    match precision {
        Precision::Double => 20,
        Precision::Single | Precision::Half => 23,
    }
}

fn exponent_bias(precision: Precision) -> u32 {
    match precision {
        Precision::Double => 1023,
        Precision::Single | Precision::Half => 127,
    }
}

impl Emitter {
    /// Whether scalar operations flush subnormal numbers to zero.
    pub(super) fn flushes(&self) -> bool {
        self.config.fp.control & FLUSH_TO_ZERO != 0
    }

    /// Whether the operands of an operation need a check before it.
    ///
    /// Without a flush, that is the case for a VFP11 if the result can be
    /// inexact and close to the least normal number. The unit does not raise
    /// UFC for a result that becomes that number (DDI 0301H section 22.9),
    /// but the host raises its underflow exception if the result is less with
    /// the precision of a normal number.
    pub(super) fn checks_operands(&self, scalar: &Scalar) -> bool {
        let can_underflow = matches!(
            scalar,
            Scalar::Binary { .. } | Scalar::MultiplyAccumulate { .. } | Scalar::Resize { .. }
        );
        scalar.is_floating() && (self.flushes() || self.config.fp.vfp11 && can_underflow)
    }

    /// Goes to `special` if an operand is subnormal, or if the result might
    /// be subnormal and inexact. Uses RAX and RDX.
    pub(super) fn check_small_operands(&mut self, scalar: &Scalar, special: Label) {
        match *scalar {
            Scalar::Binary {
                op,
                precision,
                n,
                m,
                ..
            } => {
                self.check_operand(RDX, precision, n, special);
                self.check_operand(RAX, precision, m, special);
                match op {
                    Binary::Multiply | Binary::MultiplyNegate => {
                        self.check_product(precision, false, special);
                    }
                    Binary::Divide => self.check_quotient(precision, special),
                    Binary::Add | Binary::Subtract | Binary::MaxNumber | Binary::MinNumber => {}
                }
            }
            Scalar::MultiplyAccumulate {
                fused,
                precision,
                d,
                n,
                m,
                ..
            } => {
                self.check_operand(RAX, precision, d, special);
                self.check_operand(RDX, precision, n, special);
                self.check_operand(RAX, precision, m, special);
                self.check_product(precision, fused, special);
            }
            Scalar::Unary { precision, m, .. }
            | Scalar::Round { precision, m, .. }
            | Scalar::ToInteger { precision, m, .. } => {
                self.check_operand(RAX, precision, m, special);
            }
            Scalar::Compare {
                precision, n, m, ..
            } => {
                self.check_operand(RAX, precision, n, special);
                if let Some(m) = m {
                    self.check_operand(RAX, precision, m, special);
                }
            }
            Scalar::Resize { from, to, m, .. } => {
                // The registers are byte offsets of whole words.
                let m = m / 4;
                if from == Precision::Half {
                    // FPSCR.FZ does not concern half precision.
                    return;
                }
                if from == Precision::Double && to == Precision::Single {
                    // The exponent of the least normal single.
                    let least = exponent_bias(from) + 1 - exponent_bias(to);
                    self.load_magnitude(RAX, from, m);
                    self.check_magnitude(RAX, from, least, special);
                } else {
                    self.check_operand(RAX, from, m, special);
                }
            }
            Scalar::ToBrain { .. }
            | Scalar::FromInteger { .. }
            | Scalar::Select { .. }
            | Scalar::MoveHalf { .. }
            | Scalar::Constant { .. } => {}
        }
    }

    /// Goes to `special` if the sum in [`RESULT`] needs a flush. Uses RAX.
    pub(super) fn check_flushed_sum(&mut self, precision: Precision, special: Label) {
        if !self.flushes() {
            return;
        }
        match precision {
            Precision::Double => self.asm.movq_from_xmm(RAX, RESULT),
            Precision::Single | Precision::Half => {
                self.asm.movd_from_xmm(Rm::Reg(RAX), RESULT);
            }
        }
        self.double_magnitude(RAX, precision);
        self.check_magnitude(RAX, precision, 1, special);
    }

    fn check_operand(&mut self, rd: Reg, precision: Precision, first: u8, special: Label) {
        self.load_magnitude(rd, precision, first);
        self.check_magnitude(rd, precision, 1, special);
    }

    /// Loads a register and applies [`Self::double_magnitude`].
    fn load_magnitude(&mut self, rd: Reg, precision: Precision, first: u8) {
        let source = self.place(view(precision, first));
        match precision {
            Precision::Double => self.asm.mov_64(rd, source),
            Precision::Single | Precision::Half => self.asm.mov(rd, source),
        }
        self.double_magnitude(rd, precision);
    }

    /// Replaces a number by twice its magnitude less one, or by all ones if
    /// it is zero. Of a double, the upper word remains. The exponent is above
    /// the fraction, one position further up than in the number.
    fn double_magnitude(&mut self, rd: Reg, precision: Precision) {
        let value = Rm::Reg(rd);
        if precision == Precision::Double {
            self.asm.arith_64(Arith::Add, rd, value);
            self.asm.arith_imm_64(Arith::Sub, value, 1);
            self.asm.shift_imm_64(ShiftOp::Shr, value, 32);
        } else {
            self.asm.arith(Arith::Add, rd, value);
            self.asm.arith_imm(Arith::Sub, value, 1);
        }
    }

    /// Goes to `special` if a number other than zero is at most the least
    /// one with the biased exponent.
    fn check_magnitude(&mut self, rd: Reg, precision: Precision, exponent: u32, special: Label) {
        let limit = exponent << (fraction_bits(precision) + 1);
        self.asm.arith_imm(Arith::Cmp, Rm::Reg(rd), limit);
        self.leave_if(Cond::Below, special);
    }

    /// Goes to `special` if the product of the numbers with the magnitudes
    /// in RDX and RAX might be subnormal and not zero. With `exact`, a sum
    /// with the product must be exact if it is subnormal, so all bits of the
    /// product need the weight of the least subnormal number or more.
    ///
    /// The product of two numbers with the biased exponents a and b is at
    /// least 2^(a + b - 2 * bias), and its last bit has a weight of that
    /// less twice the fraction size.
    fn check_product(&mut self, precision: Precision, exact: bool, special: Label) {
        let fraction_bits = fraction_bits(precision);
        let bias = exponent_bias(precision);
        let fraction_size = match precision {
            Precision::Double => 52,
            Precision::Single | Precision::Half => 23,
        };
        // The fractions carry at most one into the sum of the exponents, and
        // a zero makes every sum large.
        let least = if exact {
            bias + fraction_size + 3
        } else {
            bias + 2
        };
        self.asm.shift_imm(ShiftOp::Shr, Rm::Reg(RAX), 1);
        self.asm.shift_imm(ShiftOp::Shr, Rm::Reg(RDX), 1);
        self.asm.arith(Arith::Add, RAX, Rm::Reg(RDX));
        self.asm
            .arith_imm(Arith::Cmp, Rm::Reg(RAX), least << fraction_bits);
        self.leave_if(Cond::Below, special);
    }

    /// Goes to `special` if the number with the magnitude in RDX divided by
    /// the one in RAX might be subnormal and not zero, or if the divisor is
    /// zero.
    ///
    /// The quotient of two numbers with the biased exponents a and b is
    /// greater than 2^(a - b - 1).
    fn check_quotient(&mut self, precision: Precision, special: Label) {
        // The fractions borrow at most one from the difference.
        let least = -((exponent_bias(precision) - 3) as i32);
        self.asm.shift_imm(ShiftOp::Shr, Rm::Reg(RAX), 1);
        self.asm.shift_imm(ShiftOp::Shr, Rm::Reg(RDX), 1);
        self.asm.arith(Arith::Sub, RDX, Rm::Reg(RAX));
        let limit = (least << fraction_bits(precision)) as u32;
        self.asm.arith_imm(Arith::Cmp, Rm::Reg(RDX), limit);
        self.leave_if(Cond::Less, special);
    }
}
