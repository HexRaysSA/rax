//! Conversions from single precision to BF16, whose numbers are the upper
//! halves of singles, and sums of products of BF16 numbers.
//!
//! In a conversion, integer arithmetic rounds the bits of a single to
//! nearest, with ties to even. The inexact exception comes from an addition
//! whose result nobody uses. The runtime takes the subnormal numbers, NaNs,
//! and the numbers that round to infinity.
//!
//! The sums round to odd and raise no exceptions. The host computes them with
//! rounding to nearest together with their exact errors, which tell where the
//! odd neighbor is. The runtime takes the subnormal numbers, NaNs and
//! infinities.

use super::super::scalar::Rounding;
use super::super::vector::{Product, Vector};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp, mem};
use super::float::{LIMIT, ONES, OTHER, WORK};
use super::sse::{FloatCompare, FloatOp, Format, Packed, PackedShift};
use super::vector::{FIRST, RESULT, SECOND};
use super::{A32NativeState, Emitter, Label, Strategy, state};

/// Twice the least normal single.
const LEAST_NORMAL: u32 = 0x0100_0000;
/// Twice the least single that rounds to infinity.
const OVERFLOW: u32 = 0xfeff_0000;
/// What the rounding adds to the bits of a single, in addition to the least
/// bit of the result.
const ROUNDING: u32 = 0x7fff;
const REMOVED_BITS: u32 = 0xffff;
/// 2^60 as a single. A sum with an integer of 16 bits is inexact unless the
/// integer is zero.
const LARGE: u32 = 0x5d80_0000;

/// Twice infinity.
const INFINITE: u32 = 0xff00_0000;
/// Twice the least normal single less one.
const SUBNORMAL: u32 = 0x00ff_ffff;
/// The least of the values seen, each doubled and less one. A zero becomes
/// the largest integer.
const LEAST: Reg = 8;
/// The products of the lower BF16 numbers, and then the sums.
const PRODUCT: Reg = 9;
/// The products of the upper BF16 numbers.
const UPPER_PRODUCT: Reg = 10;
/// The operands of a step of a matrix product.
const ROWS: Reg = 11;
const COLUMNS: Reg = 12;
/// Temporaries of the addition.
const ROUNDED_ADDEND: Reg = 13;
const ERROR: Reg = 14;
const STEP: Reg = 15;

/// Selectors of a shuffle that arrange the words of the operands of a matrix
/// product, for the first and the second product of each result.
const MATRIX_STEPS: [(u8, u8); 2] = [
    (0b10_10_00_00, 0b10_00_10_00),
    (0b11_11_01_01, 0b11_01_11_01),
];

impl Emitter {
    /// The strategy of the scalar conversion, which uses the rounding mode of
    /// the FPSCR.
    pub(super) fn brain_strategy(&self) -> Strategy {
        if Rounding::from_fpscr(self.config.fp.control) == Rounding::Nearest {
            Strategy::Checked
        } else {
            Strategy::Helper
        }
    }

    /// Emits VCVTB and VCVTT to BF16. The registers are byte offsets.
    pub(super) fn scalar_to_brain(&mut self, d: u8, m: u8, special: Label) {
        const VALUE: Rm = Rm::Reg(RAX);
        const SCRATCH: Rm = Rm::Reg(RDX);
        let rounds = self.asm.new_label();
        self.asm.mov(RAX, mem(RCX, u32::from(m)));
        self.asm.mov(RDX, VALUE);
        self.asm.arith(Arith::Add, RDX, SCRATCH);
        self.asm.jcc(Cond::Equal, rounds);
        self.asm.arith_imm(Arith::Sub, SCRATCH, LEAST_NORMAL);
        self.asm
            .arith_imm(Arith::Cmp, SCRATCH, OVERFLOW - LEAST_NORMAL);
        self.asm.jcc(Cond::AboveEqual, special);
        self.asm.bind(rounds);

        self.asm.zero_extend_16(RDX, VALUE);
        self.asm.packed(Packed::Xor, FIRST, FIRST);
        self.asm
            .integer_to_scalar(Format::Single, false, FIRST, SCRATCH);
        self.asm.mov_imm(SCRATCH, LARGE);
        self.asm.movd_to_xmm(SECOND, SCRATCH);
        self.asm
            .float(FloatOp::Add, Format::Single, SECOND, Rm::Reg(FIRST));

        self.asm.mov(RDX, VALUE);
        self.asm.shift_imm(ShiftOp::Shr, SCRATCH, 16);
        self.asm.arith_imm(Arith::And, SCRATCH, 1);
        self.asm.arith(Arith::Add, RAX, SCRATCH);
        self.asm.arith_imm(Arith::Add, VALUE, ROUNDING);
        self.asm.shift_imm(ShiftOp::Shr, VALUE, 16);
        self.store_element(d, 1, RAX);
    }

    /// Emits VCVT from a quadword of singles to a doubleword of BF16 numbers.
    pub(super) fn singles_to_brain(&mut self, d: u8, m: u8, special: Label) {
        self.load_vector(FIRST, m, true);
        self.begin_checks();
        self.find_subnormal(&[FIRST]);
        self.asm.mov_xmm(WORK, FIRST);
        self.asm.packed(Packed::AddDwords, WORK, WORK);
        self.broadcast(LIMIT, OVERFLOW);
        self.find_at_least(WORK);
        self.leave_if_special(special);

        self.asm.mov_xmm(SECOND, FIRST);
        self.broadcast(LIMIT, REMOVED_BITS);
        self.asm.packed(Packed::And, SECOND, LIMIT);
        self.asm.integers_to_singles(SECOND, SECOND);
        self.broadcast(WORK, LARGE);
        self.singles(FloatOp::Add, WORK, SECOND);

        self.asm.mov_xmm(RESULT, FIRST);
        self.asm.packed_shift(PackedShift::LeftDwords, RESULT, 15);
        self.asm.packed_shift(PackedShift::RightDwords, RESULT, 31);
        self.asm.packed(Packed::AddDwords, RESULT, FIRST);
        self.broadcast(LIMIT, ROUNDING);
        self.asm.packed(Packed::AddDwords, RESULT, LIMIT);
        self.asm.packed_shift(PackedShift::RightDwords, RESULT, 16);
        self.asm.packed(Packed::PackUnsignedDwords, RESULT, RESULT);
        self.store_vector(d, RESULT, false);
    }

    /// Emits VDOT and VMMLA of BF16 numbers.
    pub(super) fn brain_products(&mut self, vector: &Vector, special: Label) {
        const SAVED_MXCSR: Rm = state(A32NativeState::THUNK_RETURN_OFFSET);
        const WORD: u8 = 2;
        let Vector::Product {
            op,
            quad,
            d,
            n,
            m,
            lane,
        } = *vector
        else {
            unreachable!("{vector:?} is not a sum of products");
        };
        self.load_vector(FIRST, n, quad);
        self.load_operand(SECOND, m, WORD, quad, lane);
        self.load_vector(RESULT, d, quad);
        self.begin_checks();
        self.lose_copies();
        self.asm.mov_xmm(LEAST, ONES);
        // The guest must not see the exceptions of the host.
        self.asm.store_mxcsr(SAVED_MXCSR);
        self.note_least(RESULT);
        if op == Product::Bfmmla {
            for (rows, columns) in MATRIX_STEPS {
                self.asm.shuffle_words_32(ROWS, FIRST, rows);
                self.asm.shuffle_words_32(COLUMNS, SECOND, columns);
                self.add_brain_products(ROWS, COLUMNS);
            }
        } else {
            self.add_brain_products(FIRST, SECOND);
        }
        self.asm.load_mxcsr(SAVED_MXCSR);
        self.broadcast(LIMIT, SUBNORMAL);
        self.find_at_most(LEAST);
        // Infinities and NaNs stay in the sums.
        self.asm.mov_xmm(WORK, RESULT);
        self.asm.packed(Packed::AddDwords, WORK, WORK);
        self.broadcast(LIMIT, INFINITE);
        self.find_at_least(WORK);
        self.leave_if_special(special);
        self.store_vector(d, RESULT, quad);
    }

    /// Adds the two products of BF16 numbers in each word to [`RESULT`].
    fn add_brain_products(&mut self, first: Reg, second: Reg) {
        for (product, is_upper) in [(PRODUCT, false), (UPPER_PRODUCT, true)] {
            for (operand, source) in [(product, first), (WORK, second)] {
                self.asm.mov_xmm(operand, source);
                if is_upper {
                    self.asm.packed_shift(PackedShift::RightDwords, operand, 16);
                }
                self.asm.packed_shift(PackedShift::LeftDwords, operand, 16);
                self.note_least(operand);
            }
            // The product has at most 16 significant bits. It is exact
            // unless it is so small that both ways of rounding give zero.
            self.singles(FloatOp::Multiply, product, WORK);
            self.note_least(product);
        }
        self.add_to_odd(PRODUCT, UPPER_PRODUCT);
        self.add_to_odd(RESULT, PRODUCT);
    }

    /// Adds `addend` to `sum` and rounds to odd: an inexact sum becomes the
    /// one of its two neighbors with an odd significand. Uses [`WORK`],
    /// [`OTHER`] and [`LIMIT`].
    fn add_to_odd(&mut self, sum: Reg, addend: Reg) {
        // The error of a sum rounded to nearest is itself a single, and these
        // subtractions give it exactly (Knuth's 2Sum).
        self.asm.mov_xmm(WORK, sum);
        self.singles(FloatOp::Add, WORK, addend);
        self.asm.mov_xmm(ROUNDED_ADDEND, WORK);
        self.singles(FloatOp::Subtract, ROUNDED_ADDEND, sum);
        self.asm.mov_xmm(OTHER, WORK);
        self.singles(FloatOp::Subtract, OTHER, ROUNDED_ADDEND);
        self.asm.mov_xmm(ERROR, sum);
        self.singles(FloatOp::Subtract, ERROR, OTHER);
        self.asm.mov_xmm(OTHER, addend);
        self.singles(FloatOp::Subtract, OTHER, ROUNDED_ADDEND);
        self.singles(FloatOp::Add, ERROR, OTHER);
        self.asm.mov_xmm(sum, WORK);
        self.note_least(sum);

        // The step is 1 for a positive error, -1 for a negative one, and 0
        // for none or a NaN.
        self.asm.packed(Packed::Xor, LIMIT, LIMIT);
        self.asm.mov_xmm(STEP, ERROR);
        self.asm.compare_singles(FloatCompare::Less, STEP, LIMIT);
        self.asm.compare_singles(FloatCompare::Less, LIMIT, ERROR);
        self.asm.packed(Packed::SubDwords, STEP, LIMIT);
        // The bits of a negative sum grow with its magnitude.
        self.asm.mov_xmm(OTHER, sum);
        self.asm
            .packed_shift(PackedShift::RightSignedDwords, OTHER, 31);
        self.asm.packed(Packed::Xor, STEP, OTHER);
        self.asm.packed(Packed::SubDwords, STEP, OTHER);
        // An odd sum stays.
        self.asm.mov_xmm(OTHER, sum);
        self.asm.packed_shift(PackedShift::LeftDwords, OTHER, 31);
        self.asm
            .packed_shift(PackedShift::RightSignedDwords, OTHER, 31);
        self.asm.packed(Packed::AndNot, OTHER, STEP);
        self.asm.packed(Packed::AddDwords, sum, OTHER);
    }

    /// Keeps the least magnitude other than zero in [`LEAST`]. Uses
    /// [`OTHER`].
    fn note_least(&mut self, value: Reg) {
        self.asm.mov_xmm(OTHER, value);
        self.asm.packed(Packed::AddDwords, OTHER, OTHER);
        self.asm.packed(Packed::AddDwords, OTHER, ONES);
        self.asm.packed(Packed::MinUnsignedDwords, LEAST, OTHER);
    }
}
