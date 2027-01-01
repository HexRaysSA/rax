//! Scalar arithmetic of the VFP11 and the VFP9-S.
//!
//! With FPSCR.FZ set, these units replace a subnormal operand or result by
//! positive zero (DDI 0301H sections 20.3 and 22.5). Without it, they find
//! an underflow after rounding (section 22.9), and the sign of a default NaN
//! does not follow a negation (section 22.6.2). AArch64 keeps the sign of a
//! zero, and looks at a result before rounding.
//!
//! None of this shows for normal numbers and zeros. So the host code runs
//! without a flush and leaves the instructions to the runtime that have a
//! subnormal operand, a NaN as the result, or a result that might be
//! subnormal. It finds a small product or quotient before the operation,
//! because the host could raise an exception that the guest does not. A sum
//! of normal numbers that is subnormal is exact, so its check comes after
//! the operation.
//!
//! The checks treat the least normal number as a subnormal one. They leave
//! the condition flags alone.

use super::asm::{Reg, Shift, Shifted};
use super::{AddImmediate, Emitter, T0, T2, T3};
use crate::lower::cross::arm::aarch32::region::copies::View;
use crate::lower::cross::arm::aarch32::region::emit::Label;
use crate::lower::cross::arm::aarch32::region::scalar::{Binary, Precision, Scalar, Unary};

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

/// Whether host code executes `scalar`. The units have no other arithmetic.
pub(super) fn is_supported(scalar: &Scalar) -> bool {
    let precision = match *scalar {
        Scalar::Binary {
            op: Binary::MaxNumber | Binary::MinNumber,
            ..
        }
        | Scalar::MultiplyAccumulate { fused: true, .. }
        | Scalar::ToBrain { .. }
        | Scalar::ToInteger { bits: 16, .. }
        | Scalar::Round { .. } => return false,
        Scalar::Resize { from, to, .. } => {
            return from != Precision::Half && to != Precision::Half;
        }
        Scalar::Binary { precision, .. }
        | Scalar::MultiplyAccumulate { precision, .. }
        | Scalar::Unary { precision, .. }
        | Scalar::Compare { precision, .. }
        | Scalar::FromInteger { precision, .. }
        | Scalar::ToInteger { precision, .. } => precision,
        Scalar::Select { .. } | Scalar::MoveHalf { .. } | Scalar::Constant { .. } => return true,
    };
    precision != Precision::Half
}

impl Emitter {
    /// Emits an operation that [`is_supported`] and has a service site.
    pub(super) fn vfp11_scalar(&mut self, scalar: &Scalar, site: u32, live: u8) {
        // The stub returns with the control bits of this point, so they must
        // already be those that the operation leaves.
        self.use_guest_fp();
        // The result is checked after it has replaced a copy.
        self.settle_all();
        let service = self.service_stub(site);
        let special = self.near_label(service.slow);
        self.bind_service(service.retry);
        self.check_operands(scalar, special);
        self.scalar(scalar, live, Some(special));
        self.bind_service(service.resume);
    }

    /// Goes to `special` if an operand is subnormal, or if the result might
    /// be subnormal and inexact. Uses [`T0`], [`T2`] and [`T3`].
    fn check_operands(&mut self, scalar: &Scalar, special: Label) {
        match *scalar {
            Scalar::Binary {
                op,
                precision,
                n,
                m,
                ..
            } => {
                self.check_operand(T2, precision, n, special);
                self.check_operand(T0, precision, m, special);
                match op {
                    Binary::Multiply | Binary::MultiplyNegate => {
                        self.check_product(precision, special);
                    }
                    Binary::Divide => self.check_quotient(precision, special),
                    Binary::Add | Binary::Subtract | Binary::MaxNumber | Binary::MinNumber => {}
                }
            }
            Scalar::MultiplyAccumulate {
                precision, d, n, m, ..
            } => {
                self.check_operand(T0, precision, d, special);
                self.check_operand(T2, precision, n, special);
                self.check_operand(T0, precision, m, special);
                self.check_product(precision, special);
            }
            Scalar::Unary {
                op: Unary::SquareRoot,
                precision,
                m,
                ..
            }
            | Scalar::ToInteger { precision, m, .. } => {
                self.check_operand(T0, precision, m, special);
            }
            Scalar::Compare {
                precision, n, m, ..
            } => {
                self.check_operand(T0, precision, n, special);
                if let Some(m) = m {
                    self.check_operand(T0, precision, m, special);
                }
            }
            Scalar::Resize { from, to, m, .. } => {
                // The registers are byte offsets of whole words.
                let m = m / 4;
                let least = if from == Precision::Double && to == Precision::Single {
                    // The exponent of the least normal single.
                    exponent_bias(from) + 1 - exponent_bias(to)
                } else {
                    1
                };
                self.load_magnitude(T0, from, m);
                self.check_magnitude(T0, from, least, special);
            }
            Scalar::Unary { .. }
            | Scalar::Round { .. }
            | Scalar::ToBrain { .. }
            | Scalar::FromInteger { .. }
            | Scalar::Select { .. }
            | Scalar::MoveHalf { .. }
            | Scalar::Constant { .. } => {}
        }
    }

    /// Goes to `special` if the result in `d` is a NaN, or a sum that needs a
    /// flush. Does nothing without `special`. Uses [`T0`], [`T3`] and V3.
    pub(super) fn check_result(
        &mut self,
        d: Reg,
        precision: Precision,
        is_sum: bool,
        special: Option<Label>,
    ) {
        let Some(special) = special else {
            return;
        };
        const EQUAL: u32 = 0x5e20_e400;
        const MOVE: u32 = 0x1e26_0000;
        const MOVE_X: u32 = 0x9e66_0000;
        const MASK: Reg = 3;
        let d = u32::from(d);
        let double = precision == Precision::Double;
        // Only a NaN differs from itself. The comparison leaves the
        // condition flags alone.
        self.asm
            .word(EQUAL | u32::from(double) << 22 | d << 16 | d << 5 | u32::from(MASK));
        self.asm.word(MOVE | u32::from(MASK) << 5 | u32::from(T0));
        self.asm.cbz(T0, special);
        if is_sum && self.config.fp.control & FLUSH_TO_ZERO != 0 {
            let to_core = if double { MOVE_X } else { MOVE };
            self.asm.word(to_core | d << 5 | u32::from(T0));
            self.double_magnitude(T0, precision);
            self.check_magnitude(T0, precision, 1, special);
        }
    }

    fn check_operand(&mut self, rd: Reg, precision: Precision, first: u8, special: Label) {
        self.load_magnitude(rd, precision, first);
        self.check_magnitude(rd, precision, 1, special);
    }

    /// Loads a register and applies [`Self::double_magnitude`].
    fn load_magnitude(&mut self, rd: Reg, precision: Precision, first: u8) {
        match precision {
            Precision::Double => self.doubleword_to_core(rd, View { first, words: 2 }),
            Precision::Single | Precision::Half => {
                self.element_to_core(rd, first * 4, 2, false);
            }
        }
        self.double_magnitude(rd, precision);
    }

    /// Replaces a number by twice its magnitude less one, or by all ones if
    /// it is zero. Of a double, the upper word remains. The exponent is above
    /// the fraction, one position further up than in the number.
    fn double_magnitude(&mut self, rd: Reg, precision: Precision) {
        if precision == Precision::Double {
            self.asm.shifted_x(Shifted::Add, rd, rd, rd, Shift::Lsl, 0);
            self.asm.add_immediate_x(AddImmediate::Sub, rd, rd, 1);
            self.asm.lsr_x(rd, rd, 32);
        } else {
            self.asm.rrr(Shifted::Add, rd, rd, rd);
            self.asm.add_immediate(AddImmediate::Sub, rd, rd, 1);
        }
    }

    /// Goes to `special` if a number other than zero is at most the least
    /// one with the biased exponent. Uses [`T3`].
    fn check_magnitude(&mut self, rd: Reg, precision: Precision, exponent: u32, special: Label) {
        let position = fraction_bits(precision) + 1;
        self.asm.ubfx(T3, rd, position, 32 - position);
        if exponent == 1 {
            self.asm.cbz(T3, special);
        } else {
            self.check_below(T3, exponent, special);
        }
    }

    /// Goes to `special` if the number in `rd` is less than a limit of up to
    /// 12 bits.
    fn check_below(&mut self, rd: Reg, limit: u32, special: Label) {
        self.asm.add_immediate(AddImmediate::Sub, rd, rd, limit);
        self.asm.tbnz(rd, 31, special);
    }

    /// Goes to `special` if the product of the numbers with the magnitudes
    /// in [`T2`] and [`T0`] might be subnormal and not zero.
    ///
    /// The product of two numbers with the biased exponents a and b is at
    /// least 2^(a + b - 2 * bias).
    fn check_product(&mut self, precision: Precision, special: Label) {
        let position = fraction_bits(precision);
        self.asm.ubfx(T0, T0, 1, 31);
        self.asm.ubfx(T2, T2, 1, 31);
        self.asm.rrr(Shifted::Add, T0, T0, T2);
        self.asm.ubfx(T0, T0, position, 32 - position);
        // The fractions carry at most one into the sum of the exponents, and
        // a zero makes every sum large.
        self.check_below(T0, exponent_bias(precision) + 2, special);
    }

    /// Goes to `special` if the number with the magnitude in [`T2`] divided
    /// by the one in [`T0`] might be subnormal and not zero, or if the
    /// divisor is zero.
    ///
    /// The quotient of two numbers with the biased exponents a and b is
    /// greater than 2^(a - b - 1).
    fn check_quotient(&mut self, precision: Precision, special: Label) {
        let position = fraction_bits(precision);
        self.asm.ubfx(T0, T0, 1, 31);
        self.asm.ubfx(T2, T2, 1, 31);
        self.asm.rrr(Shifted::Sub, T0, T2, T0);
        self.asm.sbfx(T0, T0, position, 32 - position);
        // The fractions borrow at most one from the difference.
        let margin = exponent_bias(precision) - 3;
        self.asm.add_immediate(AddImmediate::Add, T0, T0, margin);
        self.asm.tbnz(T0, 31, special);
    }
}
