//! Lanes of binary16 numbers on a host without registers of 256 bits.
//!
//! Each half of a register becomes four binary32 lanes, with the rounding that
//! [`super::half`] describes. `xmm4` and `xmm5` are the only registers for that and
//! can hold operands, so that all operands move to the private bytes of the frame.

use super::encoding::{Op, RSP, Rm, op};
use super::half::VCVTPH2PS;
use super::simd::{
    MOVMSKPS, PACKSSDW, PAND, POR, PUNPCKLQDQ, PXOR, float_opcode, merge_zeros, packed, packed_add,
    repeat,
};
use super::{A, Assembler};
use crate::lower::cross::riscv::engine::masm::{Cc, Farith, Fsz, Label, Masm, Simd};

/// Bytes for the places below.
pub(super) const PLACES_BYTES: i32 = 80;
/// The operands, up to three. The result of the lower lanes takes the first 8 bytes.
const OPERANDS: i32 = Assembler::GROUPS;
/// Products of four lanes, and the results of a fused operation.
const PRODUCTS: i32 = Assembler::GROUPS + 48;
const RESULTS: i32 = Assembler::GROUPS + 64;

const CVTPS2PD: Op = op(0, 1, 0x5a);
const CVTPD2PS: Op = op(0x66, 1, 0x5a);
const CVTDQ2PS: Op = op(0, 1, 0x5b);
const PMOVSXWD: Op = op(0x66, 2, 0x23);
const PMOVZXWD: Op = op(0x66, 2, 0x33);
const UNORDERED: u8 = 3;

/// Opcode for four binary32 lanes.
fn four_singles(opcode: u8) -> Op {
    op(packed(Fsz::S), 1, opcode)
}

impl Assembler {
    fn place(&self, offset: i32) -> Rm {
        Rm::At(RSP, self.private + offset)
    }

    fn save_operands(&mut self, operands: &[Simd]) {
        for (operand, offset) in operands.iter().zip((OPERANDS..).step_by(16)) {
            let place = self.place(offset);
            self.store_simd(*operand, place, 16);
        }
    }

    /// Convert four lanes of the saved operand `index` with `extend`.
    fn load_group(&mut self, extend: Op, dst: Simd, index: i32, high: bool) {
        let place = self.place(OPERANDS + 16 * index + 8 * i32::from(high));
        self.two(extend, dst, place);
    }

    /// Run `operate` for the lower and for the upper four lanes. It leaves
    /// halfwords in the lower half of `xmm4`.
    fn in_groups(
        &mut self,
        dst: Simd,
        operands: &[Simd],
        mut operate: impl FnMut(&mut Self, bool),
    ) {
        self.save_operands(operands);
        operate(self, false);
        // The upper lanes do not need the lower half of the first operand.
        let lower = self.place(OPERANDS);
        self.store_simd(4, lower, 8);
        operate(self, true);
        self.load_simd(5, lower, 8);
        self.three(PUNPCKLQDQ, dst, 5, Rm::Reg(4));
    }

    pub(super) fn half_groups(&mut self, operation: Farith, dst: Simd, a: Simd, b: Simd) {
        let code = four_singles(float_opcode(operation));
        self.in_groups(dst, &[a, b], |m, high| {
            m.load_group(VCVTPH2PS, 4, 0, high);
            m.load_group(VCVTPH2PS, 5, 1, high);
            let Some(merge) = merge_zeros(operation) else {
                m.three(code, 4, 4, Rm::Reg(5));
                return m.narrow_single(4, 4);
            };
            let first = m.place(PRODUCTS);
            m.store_simd(4, first, 16);
            m.three(code, 4, 4, Rm::Reg(5));
            m.three(code, 5, 5, first);
            m.three(merge, 4, 4, Rm::Reg(5));
            m.narrow_single(4, 4);
        });
    }

    pub(super) fn half_groups_root(&mut self, dst: Simd, a: Simd) {
        self.in_groups(dst, &[a], |m, high| {
            m.load_group(VCVTPH2PS, 4, 0, high);
            m.two(four_singles(0x51), 4, Rm::Reg(4));
            m.narrow_single(4, 4);
        });
    }

    /// `xmm4` = all ones in the lanes for which the predicate of `CMPPS` holds.
    fn compare_group(&mut self, predicate: u8, high: bool) {
        self.load_group(VCVTPH2PS, 4, 0, high);
        self.load_group(VCVTPH2PS, 5, 1, high);
        self.three_with(four_singles(0xc2), 4, 4, Rm::Reg(5), &[predicate]);
    }

    pub(super) fn half_groups_compare(&mut self, predicate: u8, dst: Simd, a: Simd, b: Simd) {
        self.in_groups(dst, &[a, b], |m, high| {
            m.compare_group(predicate, high);
            m.three(PACKSSDW, 4, 4, Rm::Reg(4));
        });
    }

    /// The code at `target` relies on the invalid operations of all eight lanes, so
    /// both groups are compared before the jump.
    pub(super) fn half_groups_check_nan(&mut self, a: Simd, b: Simd, target: Label) {
        self.save_operands(&[a, b]);
        let lower = self.place(PRODUCTS);
        self.compare_group(UNORDERED, false);
        self.store_simd(4, lower, 16);
        self.compare_group(UNORDERED, true);
        self.load_simd(5, lower, 16);
        self.three(POR, 4, 4, Rm::Reg(5));
        self.two(MOVMSKPS, A, Rm::Reg(4));
        self.cmp_imm(false, A, 0);
        self.jump_if(Cc::Ne, target);
    }

    /// `dst = ±a * b ± c`. The product of four lanes is exact in binary32. The sums
    /// of each two of them are computed in binary64.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn half_groups_fused(
        &mut self,
        negate_product: bool,
        negate_addend: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
        c: Simd,
    ) {
        let combine = op(packed(Fsz::D), 1, if negate_addend { 0x5c } else { 0x58 });
        self.save_operands(&[a, b, c]);
        for high in [false, true] {
            self.load_group(VCVTPH2PS, 4, 0, high);
            self.load_group(VCVTPH2PS, 5, 1, high);
            self.three(four_singles(0x59), 4, 4, Rm::Reg(5));
            if negate_product {
                let sign = self.repeated(repeat(32, 1 << 31));
                self.three(PXOR, 4, 4, sign);
            }
            let products = self.place(PRODUCTS);
            self.store_simd(4, products, 16);
            for pair in 0..2 {
                let product = self.place(PRODUCTS + 8 * pair);
                self.two(CVTPS2PD, 4, product);
                self.load_group(VCVTPH2PS, 5, 2, high);
                if pair == 1 {
                    self.upper_half(5, 5);
                }
                self.two(CVTPS2PD, 5, Rm::Reg(5));
                self.three(combine, 4, 4, Rm::Reg(5));
                self.odd_pair(5, 4);
                self.two(CVTPD2PS, 4, Rm::Reg(5));
                self.narrow_single(4, 4);
                let result = self.place(RESULTS + 8 * i32::from(high) + 4 * pair);
                self.store_simd(4, result, 4);
            }
        }
        let results = self.place(RESULTS);
        self.load_simd(dst, results, 16);
    }

    /// [`Self::odd_significand`] for two lanes.
    fn odd_pair(&mut self, dst: Simd, src: Simd) {
        const DROPPED: u64 = (1 << (52 - 23)) - 1;
        let dropped = self.repeated(DROPPED);
        let kept = self.repeated(!DROPPED);
        self.three(PAND, dst, src, dropped);
        self.three(packed_add(64), dst, dst, dropped);
        self.three(POR, dst, dst, Rm::Reg(src));
        self.three(PAND, dst, dst, kept);
    }

    pub(super) fn half_groups_from_integers(&mut self, signed: bool, dst: Simd, src: Simd) {
        let extend = if signed { PMOVSXWD } else { PMOVZXWD };
        self.in_groups(dst, &[src], |m, high| {
            m.load_group(extend, 4, 0, high);
            m.two(CVTDQ2PS, 4, Rm::Reg(4));
            m.narrow_single(4, 4);
        });
    }
}
