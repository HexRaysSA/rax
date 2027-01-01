//! Lanes of binary16 numbers.
//!
//! The eight lanes of a register become binary32 lanes of a 256-bit register,
//! where an operation rounds as described in [`super::half`]. Every sequence
//! clears the upper halves of the registers at its end. A host without AVX2 has
//! the sequences of [`super::half_groups`] in their place.

use super::encoding::{Op, RSP, Rm, op};
use super::half::{VCVTPH2PS, VCVTPS2PH};
use super::simd::{
    MOVMSKPS, MXCSR_MODE, PACKSSDW, PACKUSDW, PAND, POR, PUNPCKLQDQ, PXOR, compare_equal,
    float_opcode, merge_zeros, packed, packed_add, repeat,
};
use super::{A, Assembler};
use crate::lower::cross::riscv::engine::masm::{
    Cc, Farith, Fsz, Label, Masm, Round, Simd, conversion_limit,
};

/// The destination is the ModRM operand.
const VEXTRACTF128: Op = op(0x66, 3, 0x19).long();
/// Minimum of unsigned halfwords.
const PMINUW: Op = op(0x66, 2, 0x3a);
const CVTPS2PD: Op = op(0, 1, 0x5a);
const CVTPD2PS: Op = op(0x66, 1, 0x5a);
const MULPS: Op = op(0, 1, 0x59);
/// Predicate of CMPPS.
const UNORDERED: u8 = 3;

/// Opcode for eight binary32 lanes.
fn eight_singles(opcode: u8) -> Op {
    op(packed(Fsz::S), 1, opcode).long()
}

impl Assembler {
    /// Convert the eight binary16 lanes of `src` to binary32.
    fn widen_all(&mut self, dst: Simd, src: Simd) {
        self.two(VCVTPH2PS.long(), dst, Rm::Reg(src));
    }

    /// Convert eight binary32 lanes to binary16 and leave 256-bit mode.
    fn narrow_all(&mut self, dst: Simd, src: Simd) {
        self.code
            .vex(VCVTPS2PH.long(), src, 0, Rm::Reg(dst), &[MXCSR_MODE]);
        self.clear_upper_halves();
    }

    /// `VZEROUPPER`
    fn clear_upper_halves(&mut self) {
        self.code.raw(&[0xc5, 0xf8, 0x77]);
    }

    pub(super) fn half_lanes(&mut self, operation: Farith, dst: Simd, a: Simd, b: Simd) {
        if !self.features.modern {
            return self.half_groups(operation, dst, a, b);
        }
        let code = eight_singles(float_opcode(operation));
        self.widen_all(4, a);
        self.widen_all(5, b);
        self.three(code, dst, 4, Rm::Reg(5));
        if let Some(merge) = merge_zeros(operation) {
            self.three(code, 4, 5, Rm::Reg(4));
            self.three(merge.long(), dst, dst, Rm::Reg(4));
        }
        self.narrow_all(dst, dst);
    }

    pub(super) fn half_lanes_root(&mut self, dst: Simd, a: Simd) {
        if !self.features.modern {
            return self.half_groups_root(dst, a);
        }
        self.widen_all(4, a);
        self.two(eight_singles(0x51), dst, Rm::Reg(4));
        self.narrow_all(dst, dst);
    }

    /// `ymm4` = all ones in the 32-bit lanes for which the predicate of `CMPPS`
    /// holds.
    fn compare_half_lanes(&mut self, predicate: u8, a: Simd, b: Simd) {
        self.widen_all(4, a);
        self.widen_all(5, b);
        self.code
            .vex(eight_singles(0xc2), 4, 4, Rm::Reg(5), &[predicate]);
    }

    pub(super) fn half_lanes_compare(&mut self, predicate: u8, dst: Simd, a: Simd, b: Simd) {
        if !self.features.modern {
            return self.half_groups_compare(predicate, dst, a, b);
        }
        self.compare_half_lanes(predicate, a, b);
        self.code.vex(VEXTRACTF128, 4, 0, Rm::Reg(5), &[1]);
        self.three(PACKSSDW, dst, 4, Rm::Reg(5));
        self.clear_upper_halves();
    }

    pub(super) fn half_lanes_check_nan(&mut self, a: Simd, b: Simd, target: Label) {
        if !self.features.modern {
            return self.half_groups_check_nan(a, b, target);
        }
        self.compare_half_lanes(UNORDERED, a, b);
        self.two(MOVMSKPS.long(), A, Rm::Reg(4));
        self.clear_upper_halves();
        self.cmp_imm(false, A, 0);
        self.jump_if(Cc::Ne, target);
    }

    /// `dst = ±a * b ± c`. The product of each half of the lanes is exact in
    /// binary32 and the sum is computed in binary64.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn half_lanes_fused(
        &mut self,
        negate_product: bool,
        negate_addend: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
        c: Simd,
    ) {
        if !self.features.modern {
            return self.half_groups_fused(negate_product, negate_addend, dst, a, b, c);
        }
        let combine = if negate_addend { 0x5c } else { 0x58 };
        let combine = op(packed(Fsz::D), 1, combine).long();
        for high in [false, true] {
            self.widen_half_lanes(high, 4, a);
            self.widen_half_lanes(high, 5, b);
            self.three(MULPS, 4, 4, Rm::Reg(5));
            if negate_product {
                let sign = self.repeated(repeat(32, 1 << 31));
                self.three(PXOR, 4, 4, sign);
            }
            self.two(CVTPS2PD.long(), 4, Rm::Reg(4));
            self.widen_half_lanes(high, 5, c);
            self.two(CVTPS2PD.long(), 5, Rm::Reg(5));
            self.three(combine, 4, 4, Rm::Reg(5));
            self.odd_significands(5, 4);
            self.two(CVTPD2PS.long(), 4, Rm::Reg(5));
            self.code.vex(VCVTPS2PH, 4, 0, Rm::Reg(4), &[MXCSR_MODE]);
            if !high {
                // The operands of the upper half may be in `dst`.
                self.fstore(4, RSP, self.private, 8);
            }
        }
        self.fload(5, RSP, self.private, 8);
        self.three(PUNPCKLQDQ, dst, 5, Rm::Reg(4));
        self.clear_upper_halves();
    }

    /// [`Self::odd_significand`] for four lanes.
    fn odd_significands(&mut self, dst: Simd, src: Simd) {
        const DROPPED: u64 = (1 << (52 - 23)) - 1;
        let dropped = self.code.constant(&DROPPED.to_le_bytes().repeat(4));
        let kept = self.code.constant(&(!DROPPED).to_le_bytes().repeat(4));
        self.three(PAND.long(), dst, src, dropped);
        self.three(packed_add(64).long(), dst, dst, dropped);
        self.three(POR.long(), dst, dst, Rm::Reg(src));
        self.three(PAND.long(), dst, dst, kept);
    }

    /// Convert the lower or upper four binary16 lanes to binary32.
    pub(super) fn widen_half_lanes(&mut self, high: bool, dst: Simd, src: Simd) {
        let source = if high {
            self.upper_half(dst, src);
            dst
        } else {
            src
        };
        self.widen_half(dst, source);
    }

    /// Convert the binary32 lanes of `low` and `high` to binary16.
    pub(super) fn narrow_to_half_lanes(&mut self, dst: Simd, low: Simd, high: Simd) {
        for (half, source) in [(4, low), (5, high)] {
            self.code
                .vex(VCVTPS2PH, source, 0, Rm::Reg(half), &[MXCSR_MODE]);
        }
        self.three(PUNPCKLQDQ, dst, 4, Rm::Reg(5));
    }

    /// Branch unless every lane is a number that converts to an integer of
    /// `bits` bits, of at most 16. A NaN has a greater magnitude than every
    /// limit, and a negative number is a greater unsigned halfword.
    fn check_convertible_halves(&mut self, signed: bool, bits: u32, src: Simd, invalid: Label) {
        // The formats have different exponent biases. 2^16 becomes infinity.
        const BIASES: u32 = (127 - 15) << 10;
        let limit = (conversion_limit(signed, bits, Fsz::H) as f32).to_bits();
        let most = (limit >> (23 - 10)) - BIASES - 1;
        let most = self.repeated(repeat(16, most.into()));
        let mut value = src;
        if signed {
            let magnitude = self.repeated(repeat(16, 0x7fff));
            self.three(PAND, 4, src, magnitude);
            value = 4;
        }
        self.three(PMINUW, 5, value, most);
        self.three(compare_equal(16), 4, 5, Rm::Reg(value));
        self.gather_mask(8, A, 4);
        self.cmp_imm(false, A, 0xffff);
        self.jump_if(Cc::Ne, invalid);
    }

    /// Convert to integers of `bits` bits in 16-bit lanes, one half after the
    /// other, because the conversion of binary32 lanes needs both private
    /// registers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn half_lanes_to_integers(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        dst: Simd,
        src: Simd,
        invalid: Label,
    ) {
        self.check_convertible_halves(signed, bits, src, invalid);
        self.upper_half(4, src);
        self.fstore(4, RSP, self.private, 8);
        self.widen_half(dst, src);
        self.lanes_in_range_to_integers(round, signed, bits, Fsz::S, dst, dst);
        // Halfwords of the lower half behind the remaining operand.
        self.pack_words(signed, dst);
        self.fstore(dst, RSP, self.private + 8, 8);
        self.two(VCVTPH2PS, dst, Rm::At(RSP, self.private));
        self.lanes_in_range_to_integers(round, signed, bits, Fsz::S, dst, dst);
        self.pack_words(signed, dst);
        self.fload(4, RSP, self.private + 8, 8);
        self.three(PUNPCKLQDQ, dst, 4, Rm::Reg(dst));
    }

    /// Pack the 32-bit lanes of `value`, which fit 16 bits, into each half.
    pub(super) fn pack_words(&mut self, signed: bool, value: Simd) {
        let pack = if signed { PACKSSDW } else { PACKUSDW };
        self.three(pack, value, value, Rm::Reg(value));
    }

    /// Convert 16-bit integers, which binary32 represents exactly.
    pub(super) fn half_lanes_from_integers(&mut self, signed: bool, dst: Simd, src: Simd) {
        if !self.features.modern {
            return self.half_groups_from_integers(signed, dst, src);
        }
        const VPMOVSXWD: Op = op(0x66, 2, 0x23).long();
        const VPMOVZXWD: Op = op(0x66, 2, 0x33).long();
        let extend = if signed { VPMOVSXWD } else { VPMOVZXWD };
        self.two(extend, 4, Rm::Reg(src));
        self.two(eight_singles(0x5b), 4, Rm::Reg(4));
        self.narrow_all(dst, 4);
    }
}
