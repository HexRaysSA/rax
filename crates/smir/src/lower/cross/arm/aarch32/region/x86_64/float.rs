//! Single-precision Advanced SIMD arithmetic.
//!
//! Advanced SIMD rounds to nearest, flushes subnormal numbers to zero and
//! returns the default NaN, whatever the FPSCR selects. The flush raises
//! exceptions of its own: a subnormal operand raises IDC, and a subnormal
//! result UFC without IXC. The host code runs without a flush, and compares
//! operands and results so that the runtime runs the instruction where the
//! difference shows: for subnormal numbers, the least normal number and
//! NaNs.
//!
//! An inexact host result that is subnormal would raise the inexact
//! exception, which the guest must not see. A sum or difference of normal
//! numbers that is subnormal is exact. Products are only computed if their
//! exponents rule a subnormal result out.
//!
//! The upper half of a doubleword operand is zero. No operation here raises
//! an exception for operands of zero.

use super::super::scalar::Rounding;
use super::super::vector::{Float, FloatUnary, Shift, Vector};
use super::asm::{Cond, RAX, Reg, Rm};
use super::half_arithmetic::is_vector_half;
use super::sse::{FloatCompare, FloatOp, Format, Fused, Packed, PackedShift};
use super::{Emitter, Label, Strategy};

const RESULT: Reg = 0;
const FIRST: Reg = 1;
const SECOND: Reg = 2;
/// The elements that need the runtime are not zero.
pub(super) const SPECIAL: Reg = 3;
/// All bits set.
pub(super) const ONES: Reg = 4;
pub(super) const WORK: Reg = 5;
pub(super) const OTHER: Reg = 6;
pub(super) const LIMIT: Reg = 7;

/// The sum of the magnitudes of two operands, as integers, from which on the
/// exponent of the product is that of a normal number: 129 in the exponent
/// field, less one for the bias and one for a carry from the fractions.
const NORMAL_PRODUCT: u32 = 129 << 23;
/// The same for a product whose bits all have the weight of the least
/// subnormal number or more. A sum with it is exact if it is subnormal.
const EXACT_PRODUCT: u32 = 153 << 23;

const ONE_HALF: u32 = 0x3f00_0000;
const TWO: u32 = 0x4000_0000;
const THREE: u32 = 0x4040_0000;

/// A power of two.
fn power_of_two(exponent: i32) -> u32 {
    ((127 + exponent) as u32) << 23
}

impl Emitter {
    pub(super) fn float_strategy(&self, vector: &Vector) -> Strategy {
        // MXCSR has the rounding mode of the FPSCR.
        if Rounding::from_fpscr(self.config.fp.control) != Rounding::Nearest {
            return Strategy::Helper;
        }
        let by_size = |size: u8, strategy: Strategy| match size {
            2 => strategy,
            1 if self.computes_halves() => Strategy::Checked,
            _ => Strategy::Helper,
        };
        match *vector {
            Vector::Float { op, size, .. } => {
                let fused = matches!(op, Float::Fmla | Float::Fmls);
                if fused && !self.features.fma {
                    return Strategy::Helper;
                }
                by_size(size, Strategy::Checked)
            }
            Vector::MultiplyAccumulate { size, .. } | Vector::Step { size, .. } => {
                by_size(size, Strategy::Checked)
            }
            Vector::Complex { op, .. } if op.accumulates() && !self.features.fma => {
                Strategy::Helper
            }
            Vector::Complex { size, .. } => by_size(size, Strategy::Checked),
            Vector::Product { op, .. } if self.features.fma || !op.is_fused() => Strategy::Checked,
            Vector::FloatUnary { op, size, .. } => match op {
                FloatUnary::Scvtf | FloatUnary::Ucvtf => by_size(size, Strategy::Inline),
                FloatUnary::FcmgtZero
                | FloatUnary::FcmgeZero
                | FloatUnary::FcmeqZero
                | FloatUnary::FcmleZero
                | FloatUnary::FcmltZero
                | FloatUnary::Frintn
                | FloatUnary::Frintp
                | FloatUnary::Frintm
                | FloatUnary::Frintx
                | FloatUnary::Frintz
                | FloatUnary::Frinta
                | FloatUnary::Fcvtas
                | FloatUnary::Fcvtau
                | FloatUnary::Frecpe
                | FloatUnary::Frsqrte
                | FloatUnary::Fcvtns
                | FloatUnary::Fcvtnu
                | FloatUnary::Fcvtps
                | FloatUnary::Fcvtpu
                | FloatUnary::Fcvtms
                | FloatUnary::Fcvtmu
                | FloatUnary::Fcvtzs
                | FloatUnary::Fcvtzu => by_size(size, Strategy::Checked),
                FloatUnary::Fcvtl | FloatUnary::Fcvtn if self.converts_halves() => {
                    Strategy::Checked
                }
                FloatUnary::Bfcvtn => Strategy::Checked,
                _ => Strategy::Helper,
            },
            Vector::MultiplyAccumulateLong { .. } if self.multiplies_halves() => Strategy::Checked,
            Vector::Shift { op, immediate, .. } => {
                let size = immediate.ilog2() as u8 - 3;
                match op {
                    Shift::Scvtf | Shift::Ucvtf => by_size(size, Strategy::Inline),
                    Shift::Fcvtzs | Shift::Fcvtzu => by_size(size, Strategy::Checked),
                    _ => Strategy::Helper,
                }
            }
            _ => Strategy::Helper,
        }
    }

    /// Emits an operation that is not left to the runtime. `special` is the
    /// entry for the cases that are.
    pub(super) fn vector_float(&mut self, vector: &Vector, special: Label) {
        if is_vector_half(vector) {
            self.vector_half(vector, special);
            return;
        }
        match *vector {
            Vector::Float {
                op,
                quad,
                d,
                n,
                m,
                lane,
                ..
            } => {
                self.load_vector(FIRST, n, quad);
                self.load_operand(SECOND, m, 2, quad, lane);
                if op.accumulates() {
                    self.load_vector(RESULT, d, quad);
                }
                self.float_binary(op, special);
                self.store_vector(d, RESULT, quad);
            }
            Vector::MultiplyAccumulate {
                subtract,
                quad,
                d,
                n,
                m,
                lane,
                ..
            } => {
                self.load_vector(FIRST, n, quad);
                self.load_operand(SECOND, m, 2, quad, lane);
                self.load_vector(RESULT, d, quad);
                self.begin_checks();
                self.check_operands(&[RESULT, FIRST, SECOND], Some(NORMAL_PRODUCT), special);
                self.singles(FloatOp::Multiply, FIRST, SECOND);
                let op = if subtract {
                    FloatOp::Subtract
                } else {
                    FloatOp::Add
                };
                self.singles(op, RESULT, FIRST);
                self.find_subnormal(&[RESULT]);
                self.find_nan(RESULT);
                self.leave_if_special(special);
                self.store_vector(d, RESULT, quad);
            }
            Vector::Step {
                square_root,
                quad,
                d,
                n,
                m,
                ..
            } => {
                self.load_vector(FIRST, n, quad);
                self.load_vector(SECOND, m, quad);
                self.begin_checks();
                self.find_subnormal(&[FIRST, SECOND]);
                self.find_small_product(NORMAL_PRODUCT);
                self.find_infinite();
                self.leave_if_special(special);
                self.singles(FloatOp::Multiply, FIRST, SECOND);
                self.subtract_step(square_root);
                self.store_vector(d, RESULT, quad);
            }
            Vector::FloatUnary { op, quad, d, m, .. } => match op {
                FloatUnary::Fcvtl => self.widen_halves(d, m, special),
                FloatUnary::Fcvtn => self.narrow_singles(d, m, special),
                FloatUnary::Bfcvtn => self.singles_to_brain(d, m, special),
                _ => {
                    self.load_vector(FIRST, m, quad);
                    if matches!(op, FloatUnary::Frecpe | FloatUnary::Frsqrte) {
                        self.estimate_singles(op, quad, special);
                    } else {
                        self.float_unary(op, special);
                    }
                    self.store_vector(d, RESULT, quad);
                }
            },
            ref vector @ Vector::MultiplyAccumulateLong { .. } => {
                self.accumulate_halves(vector, special);
            }
            Vector::Shift {
                op,
                immediate,
                quad,
                d,
                m,
            } => {
                self.load_vector(FIRST, m, quad);
                self.fixed_point(op, i32::from(64 - immediate), special);
                self.store_vector(d, RESULT, quad);
            }
            ref vector @ Vector::Complex { .. } => self.complex(vector, special),
            ref vector @ Vector::Product { op, .. } if op.is_fused() => {
                self.brain_accumulate(vector, special);
            }
            ref vector @ Vector::Product { .. } => self.brain_products(vector, special),
            ref vector => unreachable!("{vector:?} has the strategy of a helper"),
        }
    }

    /// Subtracts the products in [`FIRST`] from 2, or halves their difference
    /// from 3.
    pub(super) fn subtract_step(&mut self, square_root: bool) {
        self.broadcast(RESULT, if square_root { THREE } else { TWO });
        self.singles(FloatOp::Subtract, RESULT, FIRST);
        if square_root {
            self.broadcast(WORK, ONE_HALF);
            self.singles(FloatOp::Multiply, RESULT, WORK);
        }
    }

    pub(super) fn singles(&mut self, op: FloatOp, xmm: Reg, source: Reg) {
        self.asm.float(op, Format::Singles, xmm, Rm::Reg(source));
    }

    pub(super) fn begin_checks(&mut self) {
        self.asm.packed(Packed::Xor, SPECIAL, SPECIAL);
        self.asm.packed(Packed::CompareEqualDwords, ONES, ONES);
    }

    /// Goes to `special` if one of the operands is subnormal or the least
    /// normal number, or if the product of [`FIRST`] and [`SECOND`] might be
    /// less than `least_product`.
    fn check_operands(&mut self, operands: &[Reg], least_product: Option<u32>, special: Label) {
        if self.widened {
            return;
        }
        self.find_subnormal(operands);
        if let Some(least) = least_product {
            self.find_small_product(least);
        }
        self.leave_if_special(special);
    }

    /// Marks the elements of [`RESULT`] with a magnitude below that of a
    /// normal number, except for zeros.
    pub(super) fn find_below(&mut self, limit: u32) {
        // Twice the value has no sign, and zero wraps around.
        self.asm.mov_xmm(WORK, RESULT);
        self.asm.packed(Packed::AddDwords, WORK, WORK);
        self.asm.packed(Packed::AddDwords, WORK, ONES);
        self.broadcast(LIMIT, limit * 2 - 2);
        self.find_at_most(WORK);
    }

    /// Marks the elements that are subnormal or the least normal number in
    /// one of `values`. Widened halves are neither.
    pub(super) fn find_subnormal(&mut self, values: &[Reg]) {
        if self.widened {
            return;
        }
        // Twice the value less one is at most 0x00ff_ffff for those: the
        // sign disappears and zero wraps around.
        for (index, &value) in values.iter().enumerate() {
            let target = if index == 0 { WORK } else { OTHER };
            self.asm.mov_xmm(target, value);
            self.asm.packed(Packed::AddDwords, target, target);
            self.asm.packed(Packed::AddDwords, target, ONES);
            if index != 0 {
                self.asm.packed(Packed::MinUnsignedDwords, WORK, OTHER);
            }
        }
        self.asm.mov_xmm(LIMIT, ONES);
        self.asm.packed_shift(PackedShift::RightDwords, LIMIT, 8);
        self.find_at_most(WORK);
    }

    /// Marks the elements of `value` that are at most [`LIMIT`] as unsigned
    /// integers, and changes [`LIMIT`].
    pub(super) fn find_at_most(&mut self, value: Reg) {
        self.asm.packed(Packed::MinUnsignedDwords, LIMIT, value);
        self.asm.packed(Packed::CompareEqualDwords, LIMIT, value);
        self.asm.packed(Packed::Or, SPECIAL, LIMIT);
    }

    /// Marks the elements of `value` that are at least [`LIMIT`].
    pub(super) fn find_at_least(&mut self, value: Reg) {
        self.asm.packed(Packed::MaxUnsignedDwords, LIMIT, value);
        self.asm.packed(Packed::CompareEqualDwords, LIMIT, value);
        self.asm.packed(Packed::Or, SPECIAL, LIMIT);
    }

    /// Marks the elements where the sum of the magnitudes of [`FIRST`] and
    /// [`SECOND`] is below `least`, unless one of them is zero.
    fn find_small_product(&mut self, least: u32) {
        // The magnitude less one, or 0x7fff_ffff for zero, which makes every
        // sum large.
        for (target, value) in [(WORK, FIRST), (OTHER, SECOND)] {
            self.asm.mov_xmm(target, value);
            self.asm.packed(Packed::AddDwords, target, target);
            self.asm.packed(Packed::AddDwords, target, ONES);
            self.asm.packed_shift(PackedShift::RightDwords, target, 1);
        }
        self.asm.packed(Packed::AddDwords, WORK, OTHER);
        self.broadcast(LIMIT, least);
        self.find_at_most(WORK);
    }

    /// Marks the elements that are infinite or a NaN in [`FIRST`] or
    /// [`SECOND`].
    pub(super) fn find_infinite(&mut self) {
        self.asm.mov_xmm(WORK, FIRST);
        self.asm.packed(Packed::AddDwords, WORK, WORK);
        self.asm.mov_xmm(OTHER, SECOND);
        self.asm.packed(Packed::AddDwords, OTHER, OTHER);
        self.asm.packed(Packed::MaxUnsignedDwords, WORK, OTHER);
        self.asm.mov_xmm(LIMIT, ONES);
        self.asm.packed_shift(PackedShift::LeftDwords, LIMIT, 24);
        self.find_at_least(WORK);
    }

    /// Marks the elements that are NaNs. A signaling one raises the invalid
    /// exception.
    pub(super) fn find_nan(&mut self, value: Reg) {
        self.asm.mov_xmm(WORK, value);
        self.asm
            .compare_singles(FloatCompare::Unordered, WORK, value);
        self.asm.packed(Packed::Or, SPECIAL, WORK);
    }

    pub(super) fn leave_if_special(&mut self, special: Label) {
        self.asm.packed(Packed::Test, SPECIAL, SPECIAL);
        self.asm.jcc(Cond::NotEqual, special);
    }

    /// Operates on [`FIRST`] and [`SECOND`].
    pub(super) fn float_binary(&mut self, op: Float, special: Label) {
        self.begin_checks();
        match op {
            Float::Fadd | Float::Fsub | Float::Faddp | Float::Fabd => {
                if op == Float::Faddp {
                    self.pair_singles();
                }
                let arithmetic = match op {
                    Float::Fadd | Float::Faddp => FloatOp::Add,
                    _ => FloatOp::Subtract,
                };
                // The host's sum with a subnormal number can be inexact.
                self.check_operands(&[FIRST, SECOND], None, special);
                self.asm.mov_xmm(RESULT, FIRST);
                self.singles(arithmetic, RESULT, SECOND);
                self.find_subnormal(&[RESULT]);
                self.find_nan(RESULT);
                self.leave_if_special(special);
                if op == Float::Fabd {
                    self.clear_signs(RESULT);
                }
            }
            Float::Fmul => {
                self.check_operands(&[FIRST, SECOND], Some(NORMAL_PRODUCT), special);
                self.asm.mov_xmm(RESULT, FIRST);
                self.singles(FloatOp::Multiply, RESULT, SECOND);
                self.find_nan(RESULT);
                self.leave_if_special(special);
            }
            Float::Fmla | Float::Fmls => {
                self.check_operands(&[RESULT, FIRST, SECOND], Some(EXACT_PRODUCT), special);
                let fused = if op == Float::Fmla {
                    Fused::Add
                } else {
                    Fused::SubtractProduct
                };
                self.asm
                    .fused(fused, Format::Singles, RESULT, FIRST, SECOND);
                self.find_subnormal(&[RESULT]);
                self.find_nan(RESULT);
                self.leave_if_special(special);
            }
            Float::Fcmeq | Float::Fcmge | Float::Fcmgt | Float::Facge | Float::Facgt => {
                self.check_operands(&[FIRST, SECOND], None, special);
                if matches!(op, Float::Facge | Float::Facgt) {
                    self.clear_signs(FIRST);
                    self.clear_signs(SECOND);
                }
                let predicate = match op {
                    Float::Fcmeq => FloatCompare::Equal,
                    Float::Fcmge | Float::Facge => FloatCompare::LessEqual,
                    _ => FloatCompare::Less,
                };
                self.asm.mov_xmm(RESULT, SECOND);
                self.asm.compare_singles(predicate, RESULT, FIRST);
            }
            Float::Fmax
            | Float::Fmin
            | Float::Fmaxp
            | Float::Fminp
            | Float::Fmaxnm
            | Float::Fminnm => {
                if matches!(op, Float::Fmaxp | Float::Fminp) {
                    self.pair_singles();
                }
                self.find_subnormal(&[FIRST, SECOND]);
                self.asm.mov_xmm(WORK, FIRST);
                self.asm
                    .compare_singles(FloatCompare::Unordered, WORK, SECOND);
                self.asm.packed(Packed::Or, SPECIAL, WORK);
                self.leave_if_special(special);
                // The host returns the second operand if both are zeros. The
                // positive zero is the greater one.
                let (arithmetic, combine) =
                    if matches!(op, Float::Fmax | Float::Fmaxp | Float::Fmaxnm) {
                        (FloatOp::Max, Packed::And)
                    } else {
                        (FloatOp::Min, Packed::Or)
                    };
                self.asm.mov_xmm(RESULT, FIRST);
                self.singles(arithmetic, RESULT, SECOND);
                self.singles(arithmetic, SECOND, FIRST);
                self.asm.packed(combine, RESULT, SECOND);
            }
        }
    }

    /// Replaces the doublewords [`FIRST`] and [`SECOND`] by the even and the
    /// odd elements of both.
    fn pair_singles(&mut self) {
        self.asm.packed(Packed::UnpackLowQwords, FIRST, SECOND);
        self.asm.shuffle_words_32(SECOND, FIRST, 0b11_01);
        self.asm.shuffle_words_32(FIRST, FIRST, 0b10_00);
        for xmm in [FIRST, SECOND] {
            self.asm.movq_load(xmm, Rm::Reg(xmm));
        }
    }

    /// Clears the signs of singles.
    fn clear_signs(&mut self, xmm: Reg) {
        self.asm.packed_shift(PackedShift::LeftDwords, xmm, 1);
        self.asm.packed_shift(PackedShift::RightDwords, xmm, 1);
    }

    /// Operates on [`FIRST`].
    pub(super) fn float_unary(&mut self, op: FloatUnary, special: Label) {
        match op {
            FloatUnary::Scvtf => {
                self.asm.integers_to_singles(RESULT, FIRST);
                return;
            }
            FloatUnary::Ucvtf => {
                self.unsigned_to_singles();
                return;
            }
            _ => {}
        }
        self.begin_checks();
        self.find_subnormal(&[FIRST]);
        let compare = match op {
            FloatUnary::FcmgtZero => Some((FloatCompare::Less, true)),
            FloatUnary::FcmgeZero => Some((FloatCompare::LessEqual, true)),
            FloatUnary::FcmeqZero => Some((FloatCompare::Equal, true)),
            FloatUnary::FcmleZero => Some((FloatCompare::LessEqual, false)),
            FloatUnary::FcmltZero => Some((FloatCompare::Less, false)),
            _ => None,
        };
        if let Some((predicate, zero_first)) = compare {
            self.leave_if_special(special);
            self.asm.packed(Packed::Xor, SECOND, SECOND);
            let (first, second) = if zero_first {
                (SECOND, FIRST)
            } else {
                (FIRST, SECOND)
            };
            self.asm.compare_singles(predicate, first, second);
            self.asm.mov_xmm(RESULT, first);
            return;
        }
        let integral = match op {
            FloatUnary::Frintn => Some((Rounding::Nearest, false)),
            FloatUnary::Frintp => Some((Rounding::PlusInfinity, false)),
            FloatUnary::Frintm => Some((Rounding::MinusInfinity, false)),
            FloatUnary::Frintx => Some((Rounding::Nearest, true)),
            FloatUnary::Frintz => Some((Rounding::Zero, false)),
            FloatUnary::Frinta => Some((Rounding::TiesAway, false)),
            _ => None,
        };
        if let Some((rounding, exact)) = integral {
            if rounding == Rounding::TiesAway {
                // This rounding needs a finite operand. Numbers from 2^23 on
                // are integers.
                self.find_out_of_range(true, 31 - 23);
            }
            self.leave_if_special(special);
            self.round_to_integral(Format::Singles, RESULT, FIRST, rounding, exact);
            self.find_nan(RESULT);
            self.leave_if_special(special);
            return;
        }
        let (rounding, signed) = match op {
            FloatUnary::Fcvtns => (Rounding::Nearest, true),
            FloatUnary::Fcvtnu => (Rounding::Nearest, false),
            FloatUnary::Fcvtps => (Rounding::PlusInfinity, true),
            FloatUnary::Fcvtpu => (Rounding::PlusInfinity, false),
            FloatUnary::Fcvtms => (Rounding::MinusInfinity, true),
            FloatUnary::Fcvtmu => (Rounding::MinusInfinity, false),
            FloatUnary::Fcvtas => (Rounding::TiesAway, true),
            FloatUnary::Fcvtau => (Rounding::TiesAway, false),
            FloatUnary::Fcvtzs => (Rounding::Zero, true),
            FloatUnary::Fcvtzu => (Rounding::Zero, false),
            op => unreachable!("{op:?} has the strategy of a helper"),
        };
        self.find_out_of_range(signed, self.narrowing(signed));
        self.leave_if_special(special);
        let integral = if rounding == Rounding::Zero {
            FIRST
        } else {
            // A value that rounds has a magnitude below 2^23, so the result
            // stays in range.
            self.round_to_integral(Format::Singles, SECOND, FIRST, rounding, true);
            SECOND
        };
        self.asm.singles_to_integers(RESULT, integral);
    }

    /// How many bits of a non-negative integer of 32 bits with a sign the
    /// result of a conversion lacks.
    fn narrowing(&self, signed: bool) -> i32 {
        match (self.widened, signed) {
            (false, _) => 0,
            (true, true) => 16,
            (true, false) => 15,
        }
    }

    /// Marks the elements of [`FIRST`] whose product with the power of two
    /// does not fit 32 bits with a sign, and the negative ones unless
    /// `signed`. Both limits are conservative.
    fn find_out_of_range(&mut self, signed: bool, fraction: i32) {
        let limit = power_of_two(31 - fraction);
        self.asm.mov_xmm(WORK, FIRST);
        if signed {
            self.asm.packed(Packed::AddDwords, WORK, WORK);
            self.broadcast(LIMIT, limit * 2);
        } else {
            self.broadcast(LIMIT, limit);
        }
        self.find_at_least(WORK);
    }

    /// Converts [`FIRST`] with a single rounding.
    fn unsigned_to_singles(&mut self) {
        // Both halfwords convert exactly, and so does the product.
        self.asm.mov_xmm(RESULT, FIRST);
        self.asm.packed_shift(PackedShift::RightDwords, RESULT, 16);
        self.asm.packed_shift(PackedShift::LeftDwords, FIRST, 16);
        self.asm.packed_shift(PackedShift::RightDwords, FIRST, 16);
        self.asm.integers_to_singles(RESULT, RESULT);
        self.asm.integers_to_singles(FIRST, FIRST);
        self.broadcast(WORK, power_of_two(16));
        self.singles(FloatOp::Multiply, RESULT, WORK);
        self.singles(FloatOp::Add, RESULT, FIRST);
    }

    /// Converts [`FIRST`] between single precision and fixed point with
    /// `fraction` bits after the point. The scaling is exact.
    pub(super) fn fixed_point(&mut self, op: Shift, fraction: i32, special: Label) {
        match op {
            Shift::Scvtf | Shift::Ucvtf => {
                if op == Shift::Scvtf {
                    self.asm.integers_to_singles(RESULT, FIRST);
                } else {
                    self.unsigned_to_singles();
                }
                self.broadcast(WORK, power_of_two(-fraction));
                self.singles(FloatOp::Multiply, RESULT, WORK);
            }
            Shift::Fcvtzs | Shift::Fcvtzu => {
                self.begin_checks();
                self.find_subnormal(&[FIRST]);
                let signed = op == Shift::Fcvtzs;
                self.find_out_of_range(signed, fraction + self.narrowing(signed));
                self.leave_if_special(special);
                self.broadcast(WORK, power_of_two(fraction));
                self.singles(FloatOp::Multiply, FIRST, WORK);
                self.asm.singles_to_integers(RESULT, FIRST);
            }
            op => unreachable!("{op:?} has the strategy of a helper"),
        }
    }

    /// Copies a doubleword constant to all elements. Uses EAX.
    pub(super) fn broadcast(&mut self, xmm: Reg, value: u32) {
        self.asm.mov_imm(Rm::Reg(RAX), value);
        self.asm.movd_to_xmm(xmm, Rm::Reg(RAX));
        self.asm.shuffle_words_32(xmm, xmm, 0);
    }
}
