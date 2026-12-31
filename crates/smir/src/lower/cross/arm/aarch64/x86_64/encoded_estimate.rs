//! `FRECPE`, `FRSQRTE` and `FRECPX` of single and double precision, `URECPE` and
//! `URSQRTE`.
//!
//! The estimates have eight fraction bits, which the architecture defines for
//! every operand (Arm DDI 0487, `RecipEstimate` and `RecipSqrtEstimate`). The
//! upper fraction bits of the operand select them from a table. The CPU behind
//! the guest state handles operands and results that are not normal numbers.

use std::sync::OnceLock;

use crate::ir::types::{DispSize, OpWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::*;
use super::encoded_instruction::Word;
use super::float::{Extent, FloatShape};
use super::vector::splat;
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Estimate {
    /// `FRECPE`.
    Reciprocal,
    /// `FRSQRTE`.
    ReciprocalRoot,
    /// `FRECPX`: the complement of the exponent, with a fraction of zero.
    ReciprocalExponent,
}

/// `URECPE` or, if `root`, `URSQRTE`: the estimate for an unsigned number with 32
/// fraction bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct UnsignedEstimate {
    root: bool,
    /// Whether the vector has four words, or two.
    full: bool,
}

impl UnsignedEstimate {
    pub(super) fn decode(word: Word) -> Option<Self> {
        word.matches(0x9fff_fc00, 0x0ea1_c800).then(|| Self {
            root: word.bit(29),
            full: word.bit(30),
        })
    }
}

/// `RecipEstimate(256 + index)` without its highest bit.
fn reciprocal_table() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..256u32)
            .map(|index| {
                let quotient = (1 << 19) / (2 * (256 + index) + 1);
                ((quotient + 1) >> 1) as u8
            })
            .collect()
    })
}

/// `RecipSqrtEstimate` without its highest bit. Bit 8 of the index is the lowest
/// bit of the exponent and the other ones are the upper bits of the fraction.
fn reciprocal_root_table() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..512u64)
            .map(|index| {
                let fraction = index & 0xff;
                let scaled = if index < 256 {
                    2 * (256 + (fraction & !1) + 1)
                } else {
                    2 * (128 + (fraction >> 1)) + 1
                };
                let mut root = 512;
                while scaled * (root + 1) * (root + 1) < 1 << 28 {
                    root += 1;
                }
                ((root + 1) >> 1) as u8
            })
            .collect()
    })
}

impl Aarch64X86_64Lowerer {
    /// Set the low element of `X2`, which has `width`, to what `FRECPX` returns for
    /// that of `source`: the sign, the complement of the exponent and a fraction of
    /// zero. A zero and a subnormal number get the largest exponent of a finite
    /// number. Returns the jumps for a NaN, and for a subnormal number if FPCR may
    /// flush it. Changes the scratch general registers.
    pub(super) fn emit_reciprocal_exponent(
        &mut self,
        width: OpWidth,
        source: PhysReg,
    ) -> Vec<usize> {
        let exponent_bits = match width {
            OpWidth::W16 => 5,
            OpWidth::W32 => 8,
            _ => 11,
        };
        let unused = 64 - width.bits() as u8;
        // Exponents in the highest bits of a register.
        let least = 1u64 << (64 - exponent_bits);
        let infinite = least.wrapping_neg();

        self.vector_to_gpr(ACC, source);
        let mut e = self.asm();
        if unused != 0 {
            e.emit_shl_ri(ACC, unused, OpWidth::W64);
        }
        let magnitude = RHS;
        e.emit_mov_rr(magnitude, ACC, OpWidth::W64);
        e.emit_add_rr(magnitude, magnitude, OpWidth::W64);
        e.emit_mov_ri(HI, infinite as i64, OpWidth::W64);
        e.emit_cmp_rr(magnitude, HI, OpWidth::W64);
        let mut slow = vec![self.emit_jcc_placeholder(X86Cond::A)];
        if self.controls.excludes_subnormals() {
            // From 1 up to `least - 1`.
            let mut e = self.asm();
            e.emit_lea(B0, magnitude, -1);
            e.emit_mov_ri(ADDR, (least - 1) as i64, OpWidth::W64);
            e.emit_cmp_rr(B0, ADDR, OpWidth::W64);
            slow.push(self.emit_jcc_placeholder(X86Cond::B));
        }
        let mut e = self.asm();
        e.emit_xor_rr(magnitude, HI, OpWidth::W64);
        e.emit_and_rr(magnitude, HI, OpWidth::W64);
        e.emit_mov_ri(B0, infinite.wrapping_sub(least) as i64, OpWidth::W64);
        e.emit_cmp_rr(magnitude, HI, OpWidth::W64);
        e.emit_cmovcc(X86Cond::E, magnitude, B0, OpWidth::W64);
        e.emit_shr_ri(magnitude, 1, OpWidth::W64);
        e.emit_shr_ri(ACC, 63, OpWidth::W64);
        e.emit_shl_ri(ACC, 63, OpWidth::W64);
        e.emit_or_rr(ACC, magnitude, OpWidth::W64);
        if unused != 0 {
            e.emit_shr_ri(ACC, unused, OpWidth::W64);
        }
        self.gpr_to_vector(X2, ACC);
        slow
    }

    /// Set `X2` to the estimates for the elements of `source`. Returns the jumps
    /// for operands that need the CPU. Changes `X1`, `X3` to `X5` and the scratch
    /// general registers.
    pub(super) fn emit_estimate(
        &mut self,
        estimate: Estimate,
        shape: FloatShape,
        source: PhysReg,
    ) -> Vec<usize> {
        if estimate == Estimate::ReciprocalExponent {
            return self.emit_reciprocal_exponent(shape.width(), source);
        }
        let double = shape.double;
        let elem = shape.integer_element();
        // Bits of the fraction, and those of it in the upper word of an element.
        let (fraction, upper) = if double { (52, 20) } else { (23, 23) };
        let largest: u64 = if double { 2047 } else { 255 };

        // The exponent has to be from 1 up to `last`, and that of a result is
        // `sum - exponent`, or half of that for a root.
        let is_root = estimate == Estimate::ReciprocalRoot;
        let (last, sum) = match (is_root, double) {
            (false, false) => (252, 253),
            (false, true) => (2044, 2045),
            (true, false) => (254, 380),
            (true, true) => (2046, 3068),
        };
        self.load_constant(X3, splat(1 << upper, 4));
        if is_root {
            self.copy_vector(X1, source);
        } else {
            self.load_constant(X1, splat(0x7FFF_FFFF, 4));
            self.sse(PAND, X1, source);
        }
        // The upper words of X4 are negative for a smaller number, and those of
        // X3 for a larger one.
        self.vector_op(PSUBD, X4, X1, X3);
        self.load_constant(X3, splat((last << upper) - 1, 4));
        self.vector_op(PCMPGTD, X3, X4, X3);
        self.sse(POR, X4, X3);
        self.sse(POR, X4, X1);
        let slow = vec![self.emit_jump_if_sign(X4, elem, shape.bytes())];

        let bytes = elem.bytes();
        let exponent = largest << fraction;
        let sign = 1u64 << (8 * bytes - 1);
        let subtract = if double { PSUBQ } else { PSUBD };
        // The sign borrows from itself, so it stays.
        self.load_constant(X1, splat(sign | exponent, bytes));
        self.sse(PAND, X1, source);
        self.load_constant(X2, splat(sum << fraction, bytes));
        self.sse(subtract, X2, X1);
        let (table, index_bits) = if is_root {
            let halve = if double { PSRLQ_IMM } else { PSRLD_IMM };
            self.vector_shift_imm(halve, X2, 1);
            self.load_constant(X1, splat(exponent, bytes));
            self.sse(PAND, X2, X1);
            (reciprocal_root_table(), 9)
        } else {
            (reciprocal_table(), 8)
        };
        self.load_table_address(ADDR, table);
        self.vector_to_gpr(ACC, source);
        let elements = if double || shape.extent == Extent::Scalar {
            1
        } else {
            2
        };
        self.emit_estimate_lookups(elements, fraction, index_bits);
        self.gpr_to_vector(X3, B0);
        if shape.extent == Extent::Full {
            self.vector_op(PUNPCKHQDQ, X1, source, source);
            self.vector_to_gpr(ACC, X1);
            self.emit_estimate_lookups(elements, fraction, index_bits);
            self.gpr_to_vector(X1, B0);
            self.sse(PUNPCKLQDQ, X3, X1);
        }
        self.sse(POR, X2, X3);
        slow
    }

    /// Write the estimates for the words of `Vn` to `Vd`. An estimate has all bits
    /// set if the number is below 1/2, or below 1/4 for a root.
    pub(super) fn lower_unsigned_estimate(
        &mut self,
        word: Word,
        estimate: UnsignedEstimate,
    ) -> Result<(), LowerError> {
        const HIGHEST: u64 = 1 << 31;
        let source = self.read_vector(word.vn(), X0)?;
        let mut operand = source;
        // The words with numbers from 1/2 on.
        self.copy_vector(X1, source);
        self.vector_shift_imm(PSRAD_IMM, X1, 31);
        // Those with an estimate.
        self.copy_vector(X2, X1);
        if estimate.root {
            // A number below 1/2 moves up by one bit, and gets the other part of
            // the table, which bit 31 selects.
            self.vector_op(PANDN, X3, X1, source);
            self.vector_op(PADDD, X4, source, X3);
            self.copy_vector(X2, X4);
            self.vector_shift_imm(PSRAD_IMM, X2, 31);
            self.load_constant(X3, splat(HIGHEST, 4));
            self.sse(PAND, X1, X3);
            self.vector_op(PXOR, X0, X4, X1);
            operand = X0;
        }
        let (table, index_bits) = if estimate.root {
            (reciprocal_root_table(), 9)
        } else {
            (reciprocal_table(), 8)
        };
        self.load_table_address(ADDR, table);
        // The index ends at bit 30, or at bit 31.
        const FRACTION: u8 = 31;
        self.vector_to_gpr(ACC, operand);
        self.emit_estimate_lookups(2, FRACTION, index_bits);
        self.gpr_to_vector(X3, B0);
        if estimate.full {
            self.vector_op(PUNPCKHQDQ, X1, operand, operand);
            self.vector_to_gpr(ACC, X1);
            self.emit_estimate_lookups(2, FRACTION, index_bits);
            self.gpr_to_vector(X1, B0);
            self.sse(PUNPCKLQDQ, X3, X1);
        }
        // The highest bit is set in every estimate.
        self.ones_vector(X1);
        self.vector_shift_imm(PSRLD_IMM, X2, 1);
        self.sse(PXOR, X2, X1);
        self.sse(POR, X2, X3);
        self.write_extent(word.vd(), X2, word.vector_bytes())
    }

    /// Set `B0` to the fractions from the table at `ADDR` for the `elements`
    /// elements in `ACC`, of `fraction` fraction bits each. Uses `RHS` and `HI`.
    fn emit_estimate_lookups(&mut self, elements: u8, fraction: u8, index_bits: u8) {
        for element in 0..elements {
            // From the lowest bit of the index to bit 0.
            let position = 32 * element + fraction - 8;
            let value = if element == 0 { B0 } else { HI };
            let mut e = self.asm();
            e.emit_mov_rr(RHS, ACC, OpWidth::W64);
            e.emit_shr_ri(RHS, position, OpWidth::W64);
            e.emit_and_ri(RHS, (1 << index_bits) - 1, OpWidth::W32);
            e.emit_movzx_rm_sib_disp(
                value,
                Some(ADDR),
                RHS,
                1,
                0,
                DispSize::Auto,
                OpWidth::W8,
                OpWidth::W32,
            );
            e.emit_shl_ri(value, position, OpWidth::W64);
            if element != 0 {
                e.emit_or_rr(B0, value, OpWidth::W64);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_have_the_estimates_of_the_manual() {
        // 1 / 1.0 is 511 / 256 for the middle of the first interval, and the
        // last interval gives 1.
        let reciprocal = reciprocal_table();
        assert_eq!(reciprocal.len(), 256);
        assert_eq!([reciprocal[0], reciprocal[255]], [0xff, 0x00]);
        assert!(reciprocal.is_sorted_by(|first, second| first >= second));
        let root = reciprocal_root_table();
        assert_eq!(root.len(), 512);
        // 1 / sqrt(x) is close to 511 / 512 for x from 1 on, and to 361 / 512
        // for x from 2 on.
        assert_eq!([root[0x100], root[0]], [0xff, (361 - 256) as u8]);
        // The ends of both intervals.
        assert_eq!([root[0x1ff], root[0xff]], [(362 - 256) as u8, 0x00]);
    }
}
