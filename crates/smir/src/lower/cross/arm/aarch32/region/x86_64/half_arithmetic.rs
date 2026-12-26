//! Half-precision arithmetic, which the host computes in single precision.
//!
//! A single holds every half exactly, as a normal number or a zero, and the
//! sums, products, quotients and square roots of halves are normal singles
//! or zeros too. The host rounds such a result twice, to single and then to
//! half precision. That gives the result of one rounding, because the 24
//! digits of a single are twice the 11 of a half and two more.
//!
//! A fused sum has no such bound. Its second rounding to nearest can go wrong
//! if the single is halfway between two halves, so the runtime runs the
//! instruction then. It also does if the result is subnormal, where the
//! halves have fewer digits. The same applies to other numbers with more than
//! 24 digits. Directed roundings agree in any case.
//!
//! The runtime also takes NaNs, whose propagation differs.

use super::super::copies::view;
use super::super::scalar::{Binary, Precision, Rounding, Scalar, Unary};
use super::super::vector::{Float, FloatUnary, Shift, Vector};
use super::asm::{Arith, Cond, RAX, RDX, Reg, Rm};
use super::float::{LIMIT, SPECIAL, WORK};
use super::half::FLUSH_HALVES;
use super::product::multiplied_parts;
use super::scalar::word;
use super::sse::{FloatOp, Format, Fused, Packed, PackedShift};
use super::vector::{FIRST, RESULT, SECOND};
use super::{Emitter, Label};

/// The exponent bits, which are all set for an infinity and a NaN.
const INFINITY: u32 = 0x7c00;
const MAGNITUDE: u32 = 0x7fff;
const SIGN: u32 = 0x8000;
const EXPONENT_BIAS: u32 = 15;
const FRACTION_BITS: u32 = 10;

/// The bits of a single that a half does not have, for a normal number.
const REMOVED_BITS: u32 = 0x1fff;
const HALFWAY: u32 = 0x1000;
/// The least normal half, 2^-14, as a single.
const LEAST_NORMAL: u32 = 0x3880_0000;

const HALFWORD: u8 = 1;
const WORD: u8 = 2;
/// Holds the lower half of a quadword result. Free in the operations on
/// singles.
const LOWER_RESULT: Reg = 10;

/// Whether an operation computes with half-precision numbers and has a
/// strategy other than the helper.
pub(super) fn is_scalar_half(scalar: &Scalar) -> bool {
    let precision = match *scalar {
        Scalar::Binary { precision, .. }
        | Scalar::MultiplyAccumulate { precision, .. }
        | Scalar::Unary { precision, .. }
        | Scalar::Compare { precision, .. }
        | Scalar::Round { precision, .. }
        | Scalar::FromInteger { precision, .. }
        | Scalar::ToInteger { precision, .. } => precision,
        _ => return false,
    };
    precision == Precision::Half && scalar.is_floating()
}

/// The same for Advanced SIMD.
pub(super) fn is_vector_half(vector: &Vector) -> bool {
    match *vector {
        Vector::Float { size, .. }
        | Vector::MultiplyAccumulate { size, .. }
        | Vector::Step { size, .. }
        | Vector::Complex { size, .. }
        | Vector::FloatUnary { size, .. } => size == HALFWORD,
        Vector::Shift { immediate, .. } => immediate < 32,
        _ => false,
    }
}

fn is_comparison(op: Float) -> bool {
    matches!(
        op,
        Float::Fcmeq | Float::Fcmge | Float::Fcmgt | Float::Facge | Float::Facgt
    )
}

impl Emitter {
    /// Whether the host computes with half-precision numbers.
    pub(super) fn computes_halves(&self) -> bool {
        self.features.f16c && self.config.fp.control & FLUSH_HALVES == 0
    }

    /// Emits a scalar operation on halves. `special` is the entry for the
    /// cases that are left to the runtime.
    pub(super) fn scalar_half(&mut self, scalar: &Scalar, special: Label) {
        match *scalar {
            Scalar::Binary { op, d, n, m, .. } => {
                self.load_half(RESULT, n);
                self.load_half(SECOND, m);
                let arithmetic = match op {
                    Binary::Add => Some(FloatOp::Add),
                    Binary::Subtract => Some(FloatOp::Subtract),
                    Binary::Multiply | Binary::MultiplyNegate => Some(FloatOp::Multiply),
                    Binary::Divide => Some(FloatOp::Divide),
                    Binary::MaxNumber | Binary::MinNumber => None,
                };
                if let Some(arithmetic) = arithmetic {
                    self.single(arithmetic, SECOND);
                    self.check_nan(Precision::Single, special);
                } else {
                    self.min_max_scalars(op == Binary::MaxNumber, Precision::Single, special);
                }
                self.round_to_half(special);
                if op == Binary::MultiplyNegate {
                    self.asm.arith_imm(Arith::Xor, Rm::Reg(RAX), SIGN);
                }
                self.store_half(d);
            }
            Scalar::MultiplyAccumulate {
                negates_product,
                negates_addend,
                fused: true,
                d,
                n,
                m,
                ..
            } => {
                let op = Fused::with_signs(negates_product, negates_addend);
                self.load_half(RESULT, d);
                self.load_half(FIRST, n);
                self.load_half(SECOND, m);
                self.asm.fused(op, Format::Single, RESULT, FIRST, SECOND);
                self.check_nan(Precision::Single, special);
                self.check_second_rounding(special);
                self.round_to_half(special);
                self.store_half(d);
            }
            Scalar::MultiplyAccumulate {
                negates_product,
                negates_addend,
                d,
                n,
                m,
                ..
            } => {
                self.load_half(RESULT, n);
                self.load_half(SECOND, m);
                self.single(FloatOp::Multiply, SECOND);
                self.round_to_half(special);
                if negates_product {
                    self.asm.arith_imm(Arith::Xor, Rm::Reg(RAX), SIGN);
                }
                self.asm.movd_to_xmm(FIRST, Rm::Reg(RAX));
                self.asm.halves_to_singles(FIRST, FIRST);
                self.load_half(RESULT, d);
                if negates_addend {
                    self.negate(RESULT, Precision::Single);
                }
                self.single(FloatOp::Add, FIRST);
                self.check_nan(Precision::Single, special);
                self.round_to_half(special);
                self.store_half(d);
            }
            Scalar::Unary {
                op: Unary::SquareRoot,
                d,
                m,
                ..
            } => {
                self.load_half(RESULT, m);
                self.single(FloatOp::SquareRoot, RESULT);
                self.check_nan(Precision::Single, special);
                self.round_to_half(special);
                self.store_half(d);
            }
            Scalar::Compare { signals, n, m, .. } => {
                self.load_half(FIRST, n);
                match m {
                    Some(m) => self.load_half(SECOND, m),
                    None => self.asm.packed(Packed::Xor, SECOND, SECOND),
                }
                self.asm
                    .compare_scalar(signals, false, FIRST, Rm::Reg(SECOND));
                self.store_comparison();
            }
            Scalar::Round {
                rounding,
                exact,
                d,
                m,
                ..
            } => {
                self.load_half(FIRST, m);
                if rounding == Rounding::TiesAway {
                    // This rounding needs a finite operand.
                    self.check_half_below(true, INFINITY, special);
                }
                self.asm.packed(Packed::Xor, RESULT, RESULT);
                self.round_to_integral(Format::Single, RESULT, FIRST, rounding, exact);
                self.check_nan(Precision::Single, special);
                self.round_to_half(special);
                self.store_half(d);
            }
            Scalar::FromInteger {
                signed,
                bits,
                fraction,
                d,
                m,
                ..
            } => {
                self.scalar_from_integer(signed, bits, Precision::Single, m);
                if fraction != 0 {
                    self.scale(Precision::Single, -i32::from(fraction));
                    if bits == 32 {
                        // Without a fraction, such an integer overflows.
                        self.check_second_rounding(special);
                    }
                }
                self.round_to_half(special);
                self.store_half(d);
            }
            Scalar::ToInteger {
                signed,
                bits,
                fraction,
                words,
                rounding,
                d,
                m,
                ..
            } => {
                self.load_half(RESULT, m);
                // The exponent of the first power of two that does not fit.
                let exponent = u32::from(bits) - u32::from(signed);
                let limit = (EXPONENT_BIAS + exponent - u32::from(fraction)) << FRACTION_BITS;
                self.check_half_below(signed, limit.min(INFINITY), special);
                if fraction != 0 {
                    self.scale(Precision::Single, i32::from(fraction));
                }
                let current = Rounding::from_fpscr(self.config.fp.control);
                let mut truncates = rounding == Rounding::Zero;
                let mut source = RESULT;
                if !truncates && rounding != current {
                    self.round_to_integral(Format::Single, FIRST, RESULT, rounding, true);
                    source = FIRST;
                    truncates = true;
                }
                self.asm.scalar_to_integer(
                    Format::Single,
                    truncates,
                    !signed,
                    RAX,
                    Rm::Reg(source),
                );
                self.store_integer(signed, words, d);
            }
            ref scalar => unreachable!("{scalar:?} does not compute with halves"),
        }
    }

    /// Operates on [`RESULT`].
    fn single(&mut self, op: FloatOp, source: Reg) {
        self.asm.float(op, Format::Single, RESULT, Rm::Reg(source));
    }

    /// Loads the half of a register to EAX and widens it. The other elements
    /// become zeros.
    fn load_half(&mut self, xmm: Reg, first: u8) {
        self.asm.zero_extend_16(RAX, word(first));
        self.asm.movd_to_xmm(xmm, Rm::Reg(RAX));
        self.asm.halves_to_singles(xmm, xmm);
    }

    /// Stores the half in EAX, whose upper halfword is zero.
    fn store_half(&mut self, first: u8) {
        self.store_view_from_core(view(Precision::Half, first), RAX);
    }

    /// Goes to `special` if the half in EAX is not below a limit. Without
    /// `signed`, all negative numbers and the negative zero do too. Uses RDX.
    fn check_half_below(&mut self, signed: bool, limit: u32, special: Label) {
        const VALUE: Rm = Rm::Reg(RDX);
        self.asm.mov(RDX, Rm::Reg(RAX));
        if signed {
            self.asm.arith_imm(Arith::And, VALUE, MAGNITUDE);
        }
        self.asm.arith_imm(Arith::Cmp, VALUE, limit);
        self.asm.jcc(Cond::AboveEqual, special);
    }

    /// Goes to `special` if rounding the single in [`RESULT`] to a half might
    /// not give the result of a single rounding. Uses RAX and RDX.
    pub(super) fn check_second_rounding(&mut self, special: Label) {
        const VALUE: Rm = Rm::Reg(RAX);
        const REMOVED: Rm = Rm::Reg(RDX);
        self.asm.movd_from_xmm(VALUE, RESULT);
        if Rounding::from_fpscr(self.config.fp.control) == Rounding::Nearest {
            self.asm.mov(RDX, VALUE);
            self.asm.arith_imm(Arith::And, REMOVED, REMOVED_BITS);
            self.asm.arith_imm(Arith::Cmp, REMOVED, HALFWAY);
            self.asm.jcc(Cond::Equal, special);
        }
        // Twice the number has no sign, and zero wraps around.
        self.asm.arith(Arith::Add, RAX, VALUE);
        self.asm.arith_imm(Arith::Sub, VALUE, 1);
        self.asm.arith_imm(Arith::Cmp, VALUE, LEAST_NORMAL * 2 - 1);
        self.asm.jcc(Cond::Below, special);
    }

    /// Emits an Advanced SIMD operation on halves. `special` is the entry for
    /// the cases that are left to the runtime.
    pub(super) fn vector_half(&mut self, vector: &Vector, special: Label) {
        let (quad, d) = match *vector {
            Vector::Float { quad, d, .. }
            | Vector::MultiplyAccumulate { quad, d, .. }
            | Vector::Step { quad, d, .. }
            | Vector::Complex { quad, d, .. }
            | Vector::FloatUnary { quad, d, .. }
            | Vector::Shift { quad, d, .. } => (quad, d),
            ref vector => unreachable!("{vector:?} does not compute with halves"),
        };
        self.widened = true;
        self.four_halves(vector, 0, special);
        if quad {
            self.lose_copies();
            self.asm.mov_xmm(LOWER_RESULT, RESULT);
            self.four_halves(vector, 1, special);
            self.asm
                .packed(Packed::UnpackLowQwords, LOWER_RESULT, RESULT);
            self.asm.mov_xmm(RESULT, LOWER_RESULT);
        }
        self.widened = false;
        self.store_vector(d, RESULT, quad);
    }

    /// Computes the four elements of a doubleword of the result, and leaves
    /// them in the lower half of [`RESULT`].
    fn four_halves(&mut self, vector: &Vector, doubleword: u8, special: Label) {
        match *vector {
            Vector::Float {
                op, d, n, m, lane, ..
            } => {
                let element = match op {
                    Float::Faddp => Float::Fadd,
                    Float::Fmaxp => Float::Fmax,
                    Float::Fminp => Float::Fmin,
                    op => op,
                };
                if element == op {
                    self.load_halves(FIRST, n + doubleword);
                    self.load_second(m, doubleword, lane, HALFWORD);
                } else {
                    self.load_pairs(n, m);
                }
                if op.accumulates() {
                    self.load_halves(RESULT, d + doubleword);
                }
                self.float_binary(element, special);
                if is_comparison(op) {
                    self.asm.packed(Packed::PackSignedDwords, RESULT, RESULT);
                    return;
                }
                if op.accumulates() {
                    self.check_second_roundings(special);
                }
            }
            Vector::MultiplyAccumulate {
                subtract,
                d,
                n,
                m,
                lane,
                ..
            } => {
                self.load_halves(FIRST, n + doubleword);
                self.load_second(m, doubleword, lane, HALFWORD);
                self.rounded_products(special);
                self.load_halves(RESULT, d + doubleword);
                let op = if subtract {
                    FloatOp::Subtract
                } else {
                    FloatOp::Add
                };
                self.singles(op, RESULT, FIRST);
                self.find_nan(RESULT);
                self.leave_if_special(special);
            }
            Vector::Step {
                square_root, n, m, ..
            } => {
                self.load_halves(FIRST, n + doubleword);
                self.load_halves(SECOND, m + doubleword);
                self.begin_checks();
                self.find_infinite();
                self.leave_if_special(special);
                self.rounded_products(special);
                self.subtract_step(square_root);
            }
            Vector::Complex {
                op, d, n, m, lane, ..
            } => {
                self.load_vector(FIRST, n + doubleword, false);
                if op.accumulates() {
                    // A part that is not multiplied must not raise an
                    // exception.
                    self.asm
                        .shuffle_low_words(FIRST, FIRST, multiplied_parts(op));
                }
                self.asm.halves_to_singles(FIRST, FIRST);
                self.load_second(m, doubleword, lane, WORD);
                let element = self.arrange_complex(op);
                if op.accumulates() {
                    self.load_halves(RESULT, d + doubleword);
                }
                self.float_binary(element, special);
                if op.accumulates() {
                    self.check_second_roundings(special);
                }
            }
            Vector::FloatUnary { op, m, .. } => {
                let m = m + doubleword;
                match op {
                    FloatUnary::Scvtf | FloatUnary::Ucvtf => {
                        self.load_integers(op == FloatUnary::Scvtf, m);
                        self.asm.integers_to_singles(RESULT, FIRST);
                    }
                    FloatUnary::Frecpe | FloatUnary::Frsqrte => {
                        self.load_halves(FIRST, m);
                        self.estimate_singles(op, true, special);
                    }
                    _ => {
                        self.load_halves(FIRST, m);
                        self.float_unary(op, special);
                        if let Some(pack) = integer_result(op) {
                            self.asm.packed(pack, RESULT, RESULT);
                            return;
                        }
                    }
                }
            }
            Vector::Shift {
                op, immediate, m, ..
            } => {
                let m = m + doubleword;
                let fraction = i32::from(32 - immediate);
                match op {
                    Shift::Scvtf | Shift::Ucvtf => {
                        self.load_integers(op == Shift::Scvtf, m);
                        // The integers have a positive sign or their own.
                        self.fixed_point(Shift::Scvtf, fraction, special);
                    }
                    _ => {
                        self.load_halves(FIRST, m);
                        self.fixed_point(op, fraction, special);
                        let pack = if op == Shift::Fcvtzs {
                            Packed::PackSignedDwords
                        } else {
                            Packed::PackUnsignedDwords
                        };
                        self.asm.packed(pack, RESULT, RESULT);
                        return;
                    }
                }
            }
            ref vector => unreachable!("{vector:?} does not compute with halves"),
        }
        self.round_to_halves(special);
    }

    /// Loads and widens a doubleword.
    fn load_halves(&mut self, xmm: Reg, register: u8) {
        self.load_vector(xmm, register, false);
        self.asm.halves_to_singles(xmm, xmm);
    }

    /// Loads a doubleword of the second operand, or fills it with one of the
    /// elements of `1 << size` bytes of `m`.
    fn load_second(&mut self, m: u8, doubleword: u8, lane: Option<u8>, size: u8) {
        let register = if lane.is_some() { m } else { m + doubleword };
        self.load_operand(SECOND, register, size, false, lane);
        self.asm.halves_to_singles(SECOND, SECOND);
    }

    /// Loads the even elements of `n` and then `m` to [`FIRST`], and the odd
    /// ones to [`SECOND`].
    fn load_pairs(&mut self, n: u8, m: u8) {
        self.load_vector(FIRST, n, false);
        self.load_vector(SECOND, m, false);
        self.asm.packed(Packed::UnpackLowQwords, FIRST, SECOND);
        self.asm.mov_xmm(SECOND, FIRST);
        self.asm.packed_shift(PackedShift::RightDwords, SECOND, 16);
        self.asm.packed_shift(PackedShift::LeftDwords, FIRST, 16);
        self.asm.packed_shift(PackedShift::RightDwords, FIRST, 16);
        for operand in [FIRST, SECOND] {
            self.asm
                .packed(Packed::PackUnsignedDwords, operand, operand);
            self.asm.halves_to_singles(operand, operand);
        }
    }

    /// Loads four integers to the doublewords of [`FIRST`].
    fn load_integers(&mut self, signed: bool, register: u8) {
        let extend = if signed {
            Packed::SignExtendWords
        } else {
            Packed::ZeroExtendWords
        };
        self.load_vector(FIRST, register, false);
        self.asm.packed(extend, FIRST, FIRST);
    }

    /// Replaces [`FIRST`] by its products with [`SECOND`], rounded to half
    /// precision.
    fn rounded_products(&mut self, special: Label) {
        self.asm.mov_xmm(RESULT, FIRST);
        self.singles(FloatOp::Multiply, RESULT, SECOND);
        self.round_to_halves(special);
        self.asm.halves_to_singles(FIRST, RESULT);
    }

    /// Goes to `special` if rounding one of the singles in [`RESULT`] to a
    /// half might not give the result of a single rounding to nearest.
    fn check_second_roundings(&mut self, special: Label) {
        self.begin_checks();
        self.asm.mov_xmm(WORK, RESULT);
        self.broadcast(LIMIT, REMOVED_BITS);
        self.asm.packed(Packed::And, WORK, LIMIT);
        self.broadcast(LIMIT, HALFWAY);
        self.asm.packed(Packed::CompareEqualDwords, WORK, LIMIT);
        self.asm.packed(Packed::Or, SPECIAL, WORK);
        self.find_below(LEAST_NORMAL);
        self.leave_if_special(special);
    }
}

/// The instruction that narrows the integers that a conversion or a
/// comparison gives, or `None` for a floating-point result.
fn integer_result(op: FloatUnary) -> Option<Packed> {
    match op {
        FloatUnary::FcmgtZero
        | FloatUnary::FcmgeZero
        | FloatUnary::FcmeqZero
        | FloatUnary::FcmleZero
        | FloatUnary::FcmltZero
        | FloatUnary::Fcvtns
        | FloatUnary::Fcvtps
        | FloatUnary::Fcvtms
        | FloatUnary::Fcvtas
        | FloatUnary::Fcvtzs => Some(Packed::PackSignedDwords),
        FloatUnary::Fcvtnu
        | FloatUnary::Fcvtpu
        | FloatUnary::Fcvtmu
        | FloatUnary::Fcvtau
        | FloatUnary::Fcvtzu => Some(Packed::PackUnsignedDwords),
        _ => None,
    }
}
