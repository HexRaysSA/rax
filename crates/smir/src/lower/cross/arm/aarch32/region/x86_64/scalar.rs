//! Scalar VFP data processing.
//!
//! With FPSCR.FZ clear, the host's arithmetic gives the guest's result and
//! raises the guest's exceptions, except in two cases. The propagation rules
//! for NaNs differ. And an inexact result that rounds up to the least normal
//! number is an underflow for Arm, which looks at the value before rounding
//! (FPRound in the Arm ARM), but not for x86 (Intel SDM volume 1, 4.9.1.5).
//! The runtime runs an instruction with such a result.
//!
//! The module `flush` has the further checks for FPSCR.FZ and for a VFP11.

use super::super::copies::{View, view};
use super::super::scalar::{Binary, Precision, Rounding, Scalar, Unary};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp, mem};
use super::half_arithmetic::is_scalar_half;
use super::sse::{FloatOp, Format, Fused, Packed, PackedShift};
use super::{Emitter, Label, Strategy, state};
use crate::abi::aarch32::region::A32NativeState;

pub(super) const RESULT: Reg = 0;
const FIRST: Reg = 1;
const SECOND: Reg = 2;
const WORK: Reg = 3;

/// The logarithm of the size of a halfword.
const HALFWORD: u8 = 1;

/// The scalar format of a precision that has arithmetic instructions.
fn format(precision: Precision) -> Format {
    match precision {
        Precision::Double => Format::Double,
        Precision::Single | Precision::Half => Format::Single,
    }
}

/// The location of the register that starts at a word.
pub(super) fn word(first: u8) -> Rm {
    mem(RCX, u32::from(first) * 4)
}

/// The upper word of a double.
fn upper_word(first: u8) -> Rm {
    mem(RCX, u32::from(first) * 4 + 4)
}

/// The word of a register that has the exponent, and that word of a power of
/// two.
fn power_of_two(precision: Precision, first: u8, exponent: i32) -> (Rm, u32) {
    let (operand, bias, fraction_bits) = match precision {
        Precision::Double => (upper_word(first), 1023, 20),
        Precision::Single | Precision::Half => (word(first), 127, 23),
    };
    (operand, ((bias + exponent) as u32) << fraction_bits)
}

impl Emitter {
    pub(super) fn scalar_strategy(&self, scalar: &Scalar) -> Strategy {
        if !scalar.is_floating() {
            return Strategy::Inline;
        }
        let (precision, strategy) = match *scalar {
            Scalar::Binary { precision, .. } | Scalar::Unary { precision, .. } => {
                (precision, Strategy::Checked)
            }
            Scalar::MultiplyAccumulate {
                fused, precision, ..
            } => {
                if fused && !self.features.fma {
                    return Strategy::Helper;
                }
                (precision, Strategy::Checked)
            }
            Scalar::Round { precision, .. } | Scalar::ToInteger { precision, .. } => {
                (precision, Strategy::Checked)
            }
            Scalar::Compare { precision, .. } if self.flushes() => (precision, Strategy::Checked),
            Scalar::Compare { precision, .. } | Scalar::FromInteger { precision, .. } => {
                (precision, Strategy::Inline)
            }
            Scalar::Resize { from, to, .. } => {
                let has_half = [from, to].contains(&Precision::Half);
                return if has_half && !self.converts_halves() {
                    Strategy::Helper
                } else {
                    Strategy::Checked
                };
            }
            Scalar::ToBrain { .. } => return self.brain_strategy(),
            Scalar::Select { .. } | Scalar::MoveHalf { .. } | Scalar::Constant { .. } => {
                return Strategy::Inline;
            }
        };
        match precision {
            Precision::Single | Precision::Double => strategy,
            Precision::Half if self.computes_halves() => Strategy::Checked,
            Precision::Half => Strategy::Helper,
        }
    }

    /// Emits an operation that is not left to the runtime. `special` is the
    /// entry for the cases that are.
    pub(super) fn scalar(&mut self, scalar: &Scalar, special: Label) {
        if is_scalar_half(scalar) {
            // FPSCR.FZ does not concern these.
            self.scalar_half(scalar, special);
            return;
        }
        if self.checks_operands(scalar) {
            self.check_small_operands(scalar, special);
        }
        match *scalar {
            Scalar::Binary {
                op,
                precision,
                d,
                n,
                m,
            } => {
                self.binary(op, precision, n, m, special);
                self.store_scalar(precision, d);
            }
            Scalar::MultiplyAccumulate {
                negates_product,
                negates_addend,
                fused,
                precision,
                d,
                n,
                m,
            } => {
                let format = format(precision);
                if fused {
                    let op = Fused::with_signs(negates_product, negates_addend);
                    self.load_scalar(RESULT, precision, d);
                    self.load_scalar(FIRST, precision, n);
                    self.load_scalar(SECOND, precision, m);
                    self.asm.fused(op, format, RESULT, FIRST, SECOND);
                    self.check_least_normal(RESULT, precision, special);
                } else {
                    self.load_scalar(FIRST, precision, n);
                    let m = self.scalar_operand(view(precision, m));
                    self.asm.float(FloatOp::Multiply, format, FIRST, m);
                    self.check_least_normal(FIRST, precision, special);
                    self.load_scalar(RESULT, precision, d);
                    if negates_product {
                        self.negate(FIRST, precision);
                    }
                    if negates_addend {
                        self.negate(RESULT, precision);
                    }
                    self.asm.float(FloatOp::Add, format, RESULT, Rm::Reg(FIRST));
                }
                self.check_flushed_sum(precision, special);
                self.check_nan(precision, special);
                self.store_scalar(precision, d);
            }
            Scalar::Unary {
                op,
                precision,
                d,
                m,
            } => self.unary(op, precision, d, m, special),
            Scalar::Compare {
                signals,
                precision,
                n,
                m,
            } => {
                self.load_scalar(FIRST, precision, n);
                let second = match m {
                    Some(m) => self.scalar_operand(view(precision, m)),
                    None => {
                        self.asm.packed(Packed::Xor, SECOND, SECOND);
                        Rm::Reg(SECOND)
                    }
                };
                let double = precision == Precision::Double;
                self.asm.compare_scalar(signals, double, FIRST, second);
                self.store_comparison();
            }
            Scalar::Select {
                condition,
                precision,
                d,
                n,
                m,
            } => {
                let condition = self.test_condition(condition);
                match precision {
                    Precision::Double => {
                        self.asm.mov_64(RAX, word(m));
                        if let Some(condition) = condition {
                            self.asm.cmov_64(condition, RAX, word(n));
                        }
                    }
                    Precision::Single | Precision::Half => {
                        self.asm.mov(RAX, word(m));
                        if let Some(condition) = condition {
                            self.asm.cmov(condition, RAX, word(n));
                        }
                        if precision == Precision::Half {
                            self.asm.zero_extend_16(RAX, Rm::Reg(RAX));
                        }
                    }
                }
                self.store_view_from_core(view(precision, d), RAX);
            }
            Scalar::Round {
                rounding,
                exact,
                precision,
                d,
                m,
            } => {
                if rounding == Rounding::TiesAway {
                    // A number with larger exponents is an integer.
                    let fraction_bits = if precision == Precision::Double {
                        52
                    } else {
                        23
                    };
                    self.check_exponent(precision, m, fraction_bits, special);
                }
                self.load_scalar(FIRST, precision, m);
                self.round_to_integral(format(precision), RESULT, FIRST, rounding, exact);
                self.check_nan(precision, special);
                self.store_scalar(precision, d);
            }
            Scalar::Resize { from, to, d, m } if [from, to].contains(&Precision::Half) => {
                self.resize_half(from, to, d, m, special);
            }
            Scalar::Resize { from, to, d, m } => {
                // The registers are byte offsets of whole words.
                let (d, m) = (d / 4, m / 4);
                let m = self.scalar_operand(view(from, m));
                self.asm.resize(format(from), RESULT, m);
                if to == Precision::Single {
                    self.check_least_normal(RESULT, to, special);
                }
                self.check_nan(to, special);
                self.store_scalar(to, d);
            }
            Scalar::FromInteger {
                signed,
                bits,
                fraction,
                precision,
                d,
                m,
            } => {
                self.scalar_from_integer(signed, bits, precision, m);
                if fraction != 0 {
                    self.scale(precision, -i32::from(fraction));
                }
                self.store_scalar(precision, d);
            }
            Scalar::ToInteger {
                signed,
                bits,
                fraction,
                words,
                rounding,
                precision,
                d,
                m,
            } => {
                if bits == 16 {
                    self.check_halfword_range(signed, fraction, precision, m, special);
                }
                if fraction == 0 {
                    self.scalar_to_integer(signed, rounding, precision, m, special);
                } else {
                    self.scalar_to_fixed(signed, fraction, precision, m, special);
                }
                self.store_integer(signed, words, d);
            }
            Scalar::MoveHalf { clears, d, m } => {
                self.asm.zero_extend_16(RAX, mem(RCX, u32::from(m)));
                if clears {
                    self.store_view_from_core(View::word_at(d), RAX);
                } else {
                    self.store_element(d, HALFWORD, RAX);
                }
            }
            Scalar::Constant { value, words, d } => {
                if words == 1 {
                    self.asm.mov_imm(Rm::Reg(RAX), value as u32);
                } else {
                    self.asm.mov_imm_64(RAX, value);
                }
                self.store_view_from_core(View { first: d, words }, RAX);
            }
            Scalar::ToBrain { d, m } => self.scalar_to_brain(d, m, special),
        }
    }

    /// Stores the integer in EAX, extended to `words` words.
    pub(super) fn store_integer(&mut self, signed: bool, words: u8, d: u8) {
        if words == 2 && signed {
            self.asm.sign_extend_32(RAX, Rm::Reg(RAX));
        }
        self.store_view_from_core(View { first: d, words }, RAX);
    }

    /// Loads an operand of scalar instructions. The upper elements are
    /// undefined.
    pub(super) fn load_scalar(&mut self, xmm: Reg, precision: Precision, first: u8) {
        self.load_low(xmm, view(precision, first));
    }

    /// Stores [`RESULT`], whose upper elements are undefined.
    pub(super) fn store_scalar(&mut self, precision: Precision, first: u8) {
        self.store_view(view(precision, first), RESULT, false);
    }

    /// Goes to `special` if [`RESULT`] is a NaN.
    pub(super) fn check_nan(&mut self, precision: Precision, special: Label) {
        let double = precision == Precision::Double;
        // A quiet NaN raises nothing, and an operation does not return a
        // signaling one.
        self.asm
            .compare_scalar(false, double, RESULT, Rm::Reg(RESULT));
        self.asm.jcc(Cond::Parity, special);
    }

    /// Goes to `special` if the magnitude is that of the least normal
    /// number. Uses RAX.
    fn check_least_normal(&mut self, xmm: Reg, precision: Precision, special: Label) {
        const VALUE: Rm = Rm::Reg(RAX);
        if self.flushes() {
            // The checks of the operands rule such a result out.
            return;
        }
        if precision == Precision::Double {
            // Bring the sign and the exponent to the lower 12 bits.
            self.asm.movq_from_xmm(RAX, xmm);
            self.asm.shift_imm_64(ShiftOp::Rol, VALUE, 12);
            self.asm.arith_imm_64(Arith::And, VALUE, !0x800);
            self.asm.arith_imm_64(Arith::Cmp, VALUE, 1);
        } else {
            self.asm.movd_from_xmm(VALUE, xmm);
            self.asm.arith(Arith::Add, RAX, VALUE);
            self.asm.arith_imm(Arith::Cmp, VALUE, 0x0100_0000);
        }
        self.asm.jcc(Cond::Equal, special);
    }

    /// Changes the sign. Uses [`WORK`].
    pub(super) fn negate(&mut self, xmm: Reg, precision: Precision) {
        self.asm.packed(Packed::CompareEqualDwords, WORK, WORK);
        if precision == Precision::Double {
            self.asm.packed_shift(PackedShift::LeftQwords, WORK, 63);
        } else {
            self.asm.packed_shift(PackedShift::LeftDwords, WORK, 31);
        }
        self.asm.packed(Packed::Xor, xmm, WORK);
    }

    /// Multiplies [`RESULT`] by a power of two. Uses RAX and [`WORK`].
    pub(super) fn scale(&mut self, precision: Precision, exponent: i32) {
        if precision == Precision::Double {
            self.asm
                .mov_imm(Rm::Reg(RAX), ((1023 + exponent) as u32) << 20);
            self.asm.shift_imm_64(ShiftOp::Shl, Rm::Reg(RAX), 32);
            self.asm.movq_to_xmm(WORK, RAX);
        } else {
            self.asm
                .mov_imm(Rm::Reg(RAX), ((127 + exponent) as u32) << 23);
            self.asm.movd_to_xmm(WORK, Rm::Reg(RAX));
        }
        self.asm
            .float(FloatOp::Multiply, format(precision), RESULT, Rm::Reg(WORK));
    }

    /// Leaves the result in [`RESULT`].
    fn binary(&mut self, op: Binary, precision: Precision, n: u8, m: u8, special: Label) {
        let format = format(precision);
        let arithmetic = match op {
            Binary::Add => FloatOp::Add,
            Binary::Subtract => FloatOp::Subtract,
            Binary::Multiply | Binary::MultiplyNegate => FloatOp::Multiply,
            Binary::Divide => FloatOp::Divide,
            Binary::MaxNumber | Binary::MinNumber => {
                self.load_scalar(RESULT, precision, n);
                self.load_scalar(SECOND, precision, m);
                self.min_max_scalars(op == Binary::MaxNumber, precision, special);
                return;
            }
        };
        self.load_scalar(RESULT, precision, n);
        let m = self.scalar_operand(view(precision, m));
        self.asm.float(arithmetic, format, RESULT, m);
        if matches!(op, Binary::Add | Binary::Subtract) {
            // A sum near the least normal number is exact.
            self.check_flushed_sum(precision, special);
        } else {
            self.check_least_normal(RESULT, precision, special);
        }
        self.check_nan(precision, special);
        if op == Binary::MultiplyNegate {
            self.negate(RESULT, precision);
        }
    }

    /// VMAXNM and VMINNM of [`RESULT`] and [`SECOND`]. The host returns the
    /// second operand if both are zeros, so the two orders give both zeros.
    pub(super) fn min_max_scalars(&mut self, maximum: bool, precision: Precision, special: Label) {
        let format = format(precision);
        let double = precision == Precision::Double;
        self.asm
            .compare_scalar(false, double, RESULT, Rm::Reg(SECOND));
        self.asm.jcc(Cond::Parity, special);
        self.asm.mov_xmm(FIRST, RESULT);
        // A positive zero is the greater one.
        let (op, combine) = if maximum {
            (FloatOp::Max, Packed::And)
        } else {
            (FloatOp::Min, Packed::Or)
        };
        self.asm.float(op, format, RESULT, Rm::Reg(SECOND));
        self.asm.float(op, format, SECOND, Rm::Reg(FIRST));
        self.asm.packed(combine, RESULT, SECOND);
    }

    fn unary(&mut self, op: Unary, precision: Precision, d: u8, m: u8, special: Label) {
        const VALUE: Rm = Rm::Reg(RAX);
        match (op, precision) {
            (Unary::SquareRoot, _) => {
                let m = self.scalar_operand(view(precision, m));
                self.asm
                    .float(FloatOp::SquareRoot, format(precision), RESULT, m);
                self.check_nan(precision, special);
                self.store_scalar(precision, d);
            }
            (_, Precision::Half) => {
                const SIGN: u32 = 0x8000;
                self.asm.zero_extend_16(RAX, word(m));
                if op == Unary::Absolute {
                    self.asm.arith_imm(Arith::And, VALUE, !SIGN);
                } else {
                    self.asm.arith_imm(Arith::Xor, VALUE, SIGN);
                }
                self.store_view_from_core(view(precision, d), RAX);
            }
            (Unary::Absolute, _) => {
                self.load_scalar(RESULT, precision, m);
                self.asm.packed(Packed::CompareEqualDwords, WORK, WORK);
                let shift = if precision == Precision::Double {
                    PackedShift::RightQwords
                } else {
                    PackedShift::RightDwords
                };
                self.asm.packed_shift(shift, WORK, 1);
                self.asm.packed(Packed::And, RESULT, WORK);
                self.store_scalar(precision, d);
            }
            (Unary::Negate, _) => {
                self.load_scalar(RESULT, precision, m);
                self.negate(RESULT, precision);
                self.store_scalar(precision, d);
            }
        }
    }

    /// Writes FPSCR.NZCV from the flags of a scalar comparison.
    pub(super) fn store_comparison(&mut self) {
        const FPSCR: Rm = state(A32NativeState::FPSCR_OFFSET);
        const GREATER: u32 = 0x2000_0000;
        const LESS: u32 = 0x8000_0000;
        const EQUAL: u32 = 0x6000_0000;
        const UNORDERED: u32 = 0x3000_0000;
        // An unordered result sets CF, ZF and PF, so its test comes last.
        // The moves leave the flags alone.
        self.asm.mov_imm(Rm::Reg(RAX), GREATER);
        for (condition, flags) in [
            (Cond::Below, LESS),
            (Cond::Equal, EQUAL),
            (Cond::Parity, UNORDERED),
        ] {
            self.asm.mov_imm(Rm::Reg(RDX), flags);
            self.asm.cmov(condition, RAX, Rm::Reg(RDX));
        }
        self.asm.mov(RDX, FPSCR);
        self.asm.arith_imm(Arith::And, Rm::Reg(RDX), 0x0fff_ffff);
        self.asm.arith(Arith::Or, RAX, Rm::Reg(RDX));
        self.asm.store(FPSCR, RAX);
    }

    /// Converts an integer of 16 or 32 bits to [`RESULT`]. Uses RAX.
    pub(super) fn scalar_from_integer(
        &mut self,
        signed: bool,
        bits: u8,
        precision: Precision,
        m: u8,
    ) {
        match (bits, signed) {
            (16, true) => self.asm.sign_extend_16(RAX, word(m)),
            (16, false) => self.asm.zero_extend_16(RAX, word(m)),
            _ => self.asm.mov(RAX, word(m)),
        }
        // The conversion keeps the upper bits of the register. Clearing it
        // removes the dependency on its old value.
        self.asm.packed(Packed::Xor, RESULT, RESULT);
        self.asm
            .integer_to_scalar(format(precision), !signed, RESULT, Rm::Reg(RAX));
    }

    /// Goes to `special` if the fixed-point value of a register might not fit
    /// 16 bits. Uses RAX.
    fn check_halfword_range(
        &mut self,
        signed: bool,
        fraction: u8,
        precision: Precision,
        m: u8,
        special: Label,
    ) {
        let fraction = i32::from(fraction);
        if signed {
            self.check_exponent(precision, m, 15 - fraction, special);
        } else {
            // The sign makes a negative number large.
            let (operand, limit) = power_of_two(precision, m, 16 - fraction);
            self.asm.arith_imm(Arith::Cmp, operand, limit);
            self.asm.jcc(Cond::AboveEqual, special);
        }
    }

    /// Goes to `special` if the magnitude of a register is not below a power
    /// of two. Uses RAX.
    fn check_exponent(&mut self, precision: Precision, m: u8, exponent: i32, special: Label) {
        let (operand, limit) = power_of_two(precision, m, exponent);
        self.asm.mov(RAX, operand);
        self.asm.shift_imm(ShiftOp::Shl, Rm::Reg(RAX), 1);
        self.asm.arith_imm(Arith::Cmp, Rm::Reg(RAX), limit << 1);
        self.asm.jcc(Cond::AboveEqual, special);
    }

    /// Converts to a 32-bit integer in EAX. For an operand out of range, Arm
    /// saturates and raises the invalid exception alone.
    fn scalar_to_integer(
        &mut self,
        signed: bool,
        rounding: Rounding,
        precision: Precision,
        m: u8,
        special: Label,
    ) {
        const VALUE: Rm = Rm::Reg(RAX);
        let double = precision == Precision::Double;
        let truncates = rounding == Rounding::Zero;
        let current = Rounding::from_fpscr(self.config.fp.control);
        let rounds_first = !truncates && rounding != current;
        // A signed conversion out of range raises the invalid exception
        // alone. The other conversions need a check that no value out of
        // range raises the inexact exception. A directed rounding of a double
        // can cross the limit.
        if !signed {
            let (operand, limit) = if double {
                (upper_word(m), 0x41f0_0000 - u32::from(!truncates))
            } else {
                (word(m), 0x4f80_0000)
            };
            self.asm.arith_imm(Arith::Cmp, operand, limit);
            self.asm.jcc(Cond::AboveEqual, special);
        } else if double && rounds_first {
            self.asm.mov(RAX, upper_word(m));
            self.asm.arith(Arith::Add, RAX, VALUE);
            self.asm.arith_imm(Arith::Cmp, VALUE, 0x41df_ffff * 2);
            self.asm.jcc(Cond::AboveEqual, special);
        } else if rounding == Rounding::TiesAway {
            // This rounding needs a finite operand.
            self.check_exponent(precision, m, 31, special);
        }
        let source = if rounds_first {
            self.load_scalar(FIRST, precision, m);
            self.round_to_integral(format(precision), RESULT, FIRST, rounding, true);
            Rm::Reg(RESULT)
        } else {
            self.scalar_operand(view(precision, m))
        };
        self.asm.scalar_to_integer(
            format(precision),
            truncates || rounds_first,
            !signed,
            RAX,
            source,
        );
        if signed {
            // Only the least integer overflows.
            self.asm.arith_imm(Arith::Cmp, VALUE, 1);
            self.asm.jcc(Cond::Overflow, special);
        }
    }

    /// Converts to a 32-bit fixed-point number in EAX, toward zero. The
    /// product with the power of two is exact.
    fn scalar_to_fixed(
        &mut self,
        signed: bool,
        fraction: u8,
        precision: Precision,
        m: u8,
        special: Label,
    ) {
        const VALUE: Rm = Rm::Reg(RAX);
        /// The upper word of 2^32.
        const LIMIT: u32 = 0x41f0_0000;
        if precision == Precision::Double {
            // Keep the product finite.
            self.asm.mov(RAX, upper_word(m));
            self.asm.arith(Arith::Add, RAX, VALUE);
            self.asm.arith_imm(Arith::Cmp, VALUE, LIMIT * 2);
            self.asm.jcc(Cond::AboveEqual, special);
            self.load_scalar(RESULT, precision, m);
        } else {
            // A double holds the product with every single.
            let m = self.scalar_operand(view(precision, m));
            self.asm.resize(Format::Single, RESULT, m);
        }
        self.scale(Precision::Double, i32::from(fraction));
        if !signed {
            self.asm.movq_from_xmm(RAX, RESULT);
            self.asm.shift_imm_64(ShiftOp::Shr, VALUE, 32);
            self.asm.arith_imm(Arith::Cmp, VALUE, LIMIT);
            self.asm.jcc(Cond::AboveEqual, special);
        }
        let source = Rm::Reg(RESULT);
        self.asm
            .scalar_to_integer(Format::Double, true, !signed, RAX, source);
        if signed {
            self.asm.arith_imm(Arith::Cmp, VALUE, 1);
            self.asm.jcc(Cond::Overflow, special);
        }
    }
}
