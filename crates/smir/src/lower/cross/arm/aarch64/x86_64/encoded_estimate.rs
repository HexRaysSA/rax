//! `FRECPE`, `FRSQRTE` and `FRECPX` of single and double precision.
//!
//! The estimates have eight fraction bits, which the architecture defines for
//! every operand (Arm DDI 0487, `RecipEstimate` and `RecipSqrtEstimate`). The
//! upper fraction bits of the operand select them from a table. The CPU behind
//! the guest state handles operands and results that are not normal numbers.

use std::sync::OnceLock;

use crate::ir::types::{DispSize, OpWidth};
use crate::lower::regalloc::PhysReg;

use super::asm::*;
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
    /// Set `X2` to the estimates for the elements of `source`. Returns the jump
    /// for operands that need the CPU. Changes `X1`, `X3` to `X5` and the scratch
    /// general registers.
    pub(super) fn emit_estimate(
        &mut self,
        estimate: Estimate,
        shape: FloatShape,
        source: PhysReg,
    ) -> usize {
        let double = shape.double;
        let elem = shape.integer_element();
        // Bits of the fraction, and those of it in the upper word of an element.
        let (fraction, upper) = if double { (52, 20) } else { (23, 23) };
        let largest: u64 = if double { 2047 } else { 255 };

        // The exponent has to be from 1 up to `last`, and that of a result is
        // `sum - exponent`, or half of that for a root.
        let (last, sum) = match (estimate, double) {
            (Estimate::Reciprocal, false) => (252, 253),
            (Estimate::Reciprocal, true) => (2044, 2045),
            (Estimate::ReciprocalRoot, false) => (254, 380),
            (Estimate::ReciprocalRoot, true) => (2046, 3068),
            (Estimate::ReciprocalExponent, _) => (largest - 1, largest),
        };
        self.load_constant(X3, splat(1 << upper, 4));
        if estimate == Estimate::ReciprocalRoot {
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
        let slow = self.emit_jump_if_sign(X4, elem, shape.bytes());

        let bytes = elem.bytes();
        let exponent = largest << fraction;
        let sign = 1u64 << (8 * bytes - 1);
        let subtract = if double { PSUBQ } else { PSUBD };
        // The sign borrows from itself, so it stays.
        self.load_constant(X1, splat(sign | exponent, bytes));
        self.sse(PAND, X1, source);
        self.load_constant(X2, splat(sum << fraction, bytes));
        self.sse(subtract, X2, X1);
        if estimate == Estimate::ReciprocalExponent {
            return slow;
        }
        let (table, index_bits) = if estimate == Estimate::ReciprocalRoot {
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
