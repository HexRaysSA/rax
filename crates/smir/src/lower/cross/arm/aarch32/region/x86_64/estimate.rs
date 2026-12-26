//! Reciprocal estimates: VRECPE and VRSQRTE.
//!
//! An estimate has eight fraction bits, which depend on the leading bits of
//! the operand alone. The functions RecipEstimate and RecipSqrtEstimate of
//! the Arm ARM define them, and the tables here hold their values.

use super::super::vector::FloatUnary;
use super::asm::{Arith, RAX, RDX, Reg, Rm, mem};
use super::float::{LIMIT, OTHER, WORK};
use super::sse::{Packed, PackedShift};
use super::vector::{FIRST, RESULT, SECOND};
use super::{Emitter, Label};

/// Estimates of the reciprocals of 1.0 to 2.0, by the eight fraction bits.
/// The entries are the fraction bits of the estimates.
static RECIPROCALS: [u8; 256] = reciprocals();
/// Estimates of the reciprocal square roots of the fractions 0.25 to 1.0, by
/// the nine leading bits. The first 128 entries have no meaning.
static ROOTS: [u8; 512] = roots();
/// The same for floating-point numbers, by the least significant bit of the
/// exponent and eight fraction bits.
static FLOAT_ROOTS: [u8; 512] = float_roots();

/// RecipEstimate for 256 to 511.
const fn reciprocal(operand: u32) -> u8 {
    let quotient = (1 << 19) / (operand * 2 + 1);
    ((quotient + 1) / 2) as u8
}

/// RecipSqrtEstimate for 128 to 511.
const fn root(operand: u32) -> u8 {
    let center = if operand < 256 {
        operand * 2 + 1
    } else {
        ((operand & !1) + 1) * 2
    };
    let mut estimate = 512;
    while center * (estimate + 1) * (estimate + 1) < 1 << 28 {
        estimate += 1;
    }
    ((estimate + 1) / 2) as u8
}

const fn reciprocals() -> [u8; 256] {
    let mut table = [0; 256];
    let mut index = 0;
    while index < 256 {
        table[index] = reciprocal(256 + index as u32);
        index += 1;
    }
    table
}

const fn roots() -> [u8; 512] {
    let mut table = [0; 512];
    let mut index = 128;
    while index < 512 {
        table[index] = root(index as u32);
        index += 1;
    }
    table
}

const fn float_roots() -> [u8; 512] {
    let mut table = [0; 512];
    let mut fraction = 0;
    while fraction < 256 {
        table[fraction] = root(256 + fraction as u32);
        table[256 + fraction] = root(128 + fraction as u32 / 2);
        fraction += 1;
    }
    table
}

impl Emitter {
    /// Replaces the doublewords of `xmm`, which are indices, by the bytes of
    /// `table`. Uses RAX and RDX.
    fn look_up(&mut self, xmm: Reg, table: &'static [u8], quad: bool) {
        self.asm.mov_imm_64(RDX, table.as_ptr() as u64);
        let elements = if quad { 4 } else { 2 };
        for element in 0..elements {
            // An index and a byte leave the upper word zero.
            self.asm.extract_word(RAX, xmm, element * 2);
            self.asm.arith_64(Arith::Add, RAX, Rm::Reg(RDX));
            self.asm.zero_extend_8(RAX, mem(RAX, 0));
            self.asm.insert_word(xmm, RAX, element * 2);
        }
    }

    /// Estimates of the fixed-point fractions in [`FIRST`]. An operand whose
    /// result would be 2.0 or more gives all ones.
    pub(super) fn estimate_fractions(&mut self, op: FloatUnary, quad: bool) {
        self.asm.mov_xmm(RESULT, FIRST);
        self.asm.mov_xmm(WORK, FIRST);
        if op == FloatUnary::Urecpe {
            self.asm.packed_shift(PackedShift::LeftDwords, RESULT, 1);
            self.asm.packed_shift(PackedShift::RightDwords, RESULT, 24);
            self.look_up(RESULT, &RECIPROCALS, quad);
            self.asm.packed_shift(PackedShift::RightDwords, WORK, 31);
        } else {
            self.asm.packed_shift(PackedShift::RightDwords, RESULT, 23);
            self.look_up(RESULT, &ROOTS, quad);
            self.asm.packed_shift(PackedShift::RightDwords, WORK, 30);
        }
        // WORK is zero for an operand below the domain.
        self.asm.packed(Packed::Xor, OTHER, OTHER);
        self.asm.packed(Packed::CompareEqualDwords, WORK, OTHER);
        self.asm.packed_shift(PackedShift::LeftDwords, RESULT, 23);
        self.asm.packed(Packed::Or, RESULT, WORK);
        self.broadcast(WORK, 1 << 31);
        self.asm.packed(Packed::Or, RESULT, WORK);
    }

    /// Estimates for the singles in [`FIRST`]. The runtime takes the numbers
    /// that are not normal, or whose estimate is not.
    pub(super) fn estimate_singles(&mut self, op: FloatUnary, quad: bool, special: Label) {
        /// The biased exponents of an operand and its reciprocal add up to
        /// this.
        const RECIPROCAL_EXPONENTS: u32 = 253;
        /// The same for the exponent of an operand and twice that of the
        /// reciprocal root.
        const ROOT_EXPONENTS: u32 = 380;
        let is_reciprocal = op == FloatUnary::Frecpe;
        if !quad {
            // The zeros of the upper half are not normal numbers.
            self.asm.packed(Packed::UnpackLowQwords, FIRST, FIRST);
        }
        self.begin_checks();
        self.asm.mov_xmm(WORK, FIRST);
        let (least, count) = if is_reciprocal {
            self.asm.packed(Packed::AddDwords, WORK, WORK);
            (1 << 24, (RECIPROCAL_EXPONENTS - 1) << 24)
        } else {
            // The sign makes a negative number large.
            (1 << 23, 254 << 23)
        };
        self.broadcast(LIMIT, least);
        self.asm.packed(Packed::SubDwords, WORK, LIMIT);
        self.broadcast(LIMIT, count);
        self.find_at_least(WORK);
        self.leave_if_special(special);

        self.asm.mov_xmm(RESULT, FIRST);
        self.asm.mov_xmm(SECOND, FIRST);
        if is_reciprocal {
            self.asm.packed_shift(PackedShift::LeftDwords, RESULT, 9);
            self.asm.packed_shift(PackedShift::RightDwords, RESULT, 24);
            self.look_up(RESULT, &RECIPROCALS, quad);
            self.asm.packed_shift(PackedShift::LeftDwords, RESULT, 15);
            self.asm.packed_shift(PackedShift::LeftDwords, SECOND, 1);
            self.asm.packed_shift(PackedShift::RightDwords, SECOND, 24);
            self.broadcast(WORK, RECIPROCAL_EXPONENTS);
            self.asm.packed(Packed::SubDwords, WORK, SECOND);
            self.asm.packed_shift(PackedShift::RightDwords, FIRST, 31);
            self.asm.packed_shift(PackedShift::LeftDwords, FIRST, 31);
            self.asm.packed(Packed::Or, RESULT, FIRST);
        } else {
            self.asm.packed_shift(PackedShift::LeftDwords, RESULT, 8);
            self.asm.packed_shift(PackedShift::RightDwords, RESULT, 23);
            self.look_up(RESULT, &FLOAT_ROOTS, quad);
            self.asm.packed_shift(PackedShift::LeftDwords, RESULT, 15);
            self.asm.packed_shift(PackedShift::RightDwords, SECOND, 23);
            self.broadcast(WORK, ROOT_EXPONENTS);
            self.asm.packed(Packed::SubDwords, WORK, SECOND);
            self.asm.packed_shift(PackedShift::RightDwords, WORK, 1);
        }
        self.asm.packed_shift(PackedShift::LeftDwords, WORK, 23);
        self.asm.packed(Packed::Or, RESULT, WORK);
    }
}
