//! AArch64 floating-point conversions and SIMD sequences of more than one
//! instruction.

use super::encoding::*;
use super::{A, Assembler, B};
use crate::lower::cross::riscv::engine::masm::{
    Alu, Cc, Fsz, Gpr, Label, Lane, Masm, Round, Shift, Simd, conversion_limit,
};

/// Bit `i` in byte `i`.
const BYTE_WEIGHTS: u64 = 0x8040_2010_0804_0201;
/// Bit `i` in halfword `i`.
const HALF_WEIGHTS: u64 = 0x0008_0004_0002_0001;
/// Bit `i` in word `i`.
const WORD_WEIGHTS: u64 = 0x0000_0002_0000_0001;

impl Assembler {
    pub(super) fn count_ones(&mut self, wide: bool, dst: Gpr, src: Gpr) {
        self.emit(move_general(true, wide, 4, src));
        self.emit(V_CNT | registers(4, 4, 0));
        self.emit((V_ADDV & !HALF) | registers(4, 4, 0));
        self.emit(move_general(false, false, dst, 4));
    }

    /// Place the 16 nibbles of `src` in the bytes of `dst`. Changes `v6` and
    /// `v7`.
    pub(super) fn split_nibbles(&mut self, dst: Simd, src: Gpr) {
        self.emit(move_general(true, true, dst, src));
        self.emit(lanes_immediate(V_USHR, 2 * 8 - 4, 6, dst));
        self.emit(splat_byte(7, 0x0f));
        self.emit(V_AND | registers(dst, dst, 7));
        self.emit(V_ZIP1 | registers(dst, dst, 6));
    }

    pub(super) fn compare_floats(&mut self, size: Fsz, a: Simd, b: Simd) {
        self.emit(0x1e20_2000 | float_type(size) | registers(0, a, b));
    }

    /// Convert with the instruction for `round`. The host saturates and
    /// reports invalid conversions only in FPSR, so the operand and the result
    /// are checked instead.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn convert_to_integer(
        &mut self,
        round: Round,
        signed: bool,
        wide: bool,
        dst: Gpr,
        size: Fsz,
        src: Simd,
        invalid: Label,
    ) {
        if signed {
            self.compare_floats(size, src, src);
            self.branch_if(OVERFLOW, invalid);
        } else {
            // Negative operands and NaNs compare less than or unordered.
            self.emit(0x1e20_2008 | float_type(size) | registers(0, src, 0));
            self.jump_if(Cc::Slt, invalid);
        }
        let (rounding, operand) = match round {
            Round::Nearest => (0, src),
            Round::Up => (1 << 19, src),
            Round::Down => (2 << 19, src),
            Round::Zero => (3 << 19, src),
            Round::Away => (4 << 16, src),
            Round::Current => {
                // FRINTI uses FPCR.RMode and does not report inexact.
                self.emit(0x1e27_c000 | float_type(size) | registers(4, src, 0));
                (3 << 19, 4)
            }
        };
        self.emit(
            0x1e20_0000
                | (u32::from(wide) << 31)
                | float_type(size)
                | rounding
                | (u32::from(!signed) << 16)
                | registers(dst, operand, 0),
        );
        // A saturated result may belong to an operand that is out of range.
        if signed {
            let sign = if wide { 63 } else { 31 };
            const ARITHMETIC: u32 = 2 << 22;
            self.emit(three_registers(EOR, wide, A, dst, dst, sign) | ARITHMETIC);
            self.cmp_imm(wide, A, -1);
            self.branch_if(OVERFLOW, invalid);
        } else {
            self.cmp_imm(wide, dst, -1);
            self.jump_if(Cc::Eq, invalid);
        }
        if round == Round::Current {
            // FRINTX raises inexact for an operand known to be in range.
            self.emit(0x1e27_4000 | float_type(size) | registers(4, src, 0));
        }
    }

    /// Convert lanes with the instruction for `round` after a check that every
    /// lane is in range.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn convert_lanes_to_integers(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        dst: Simd,
        src: Simd,
        scratch: Simd,
        invalid: Label,
    ) {
        let limit = conversion_limit(signed, bits, size);
        let limit = match size {
            Fsz::D => limit.to_bits(),
            Fsz::S => u64::from((limit as f32).to_bits()),
            Fsz::H => {
                // The exponents have a different bias. 2^16 becomes infinity.
                let bits = (limit as f32).to_bits() >> (23 - 10);
                u64::from(bits - ((127 - 15) << 10))
            }
        };
        self.imm(A, limit);
        self.emit(duplicate_general(size.bits(), 4, A));
        if signed {
            self.emit(float_lanes(V_FACGT, size, scratch, 4, src));
        } else {
            self.emit(float_lanes(V_FCMGT, size, scratch, 4, src));
            self.emit(float_lanes(V_FCMGE_ZERO, size, 4, src, 0));
            self.emit(V_AND | registers(scratch, scratch, 4));
        }
        self.emit(lanes(V_XTN, size.bits() / 2, scratch, scratch, 0));
        self.emit(move_general(false, true, A, scratch));
        self.cmp_imm(true, A, -1);
        self.jump_if(Cc::Ne, invalid);

        let (opcode, operand) = match round {
            Round::Nearest => (V_FCVTNS, src),
            Round::Zero => (V_FCVTZS, src),
            Round::Down => (V_FCVTMS, src),
            Round::Up => (V_FCVTPS, src),
            Round::Away => (V_FCVTAS, src),
            Round::Current => {
                self.emit(float_lanes(V_FRINTX, size, 4, src, 0));
                (V_FCVTZS, 4)
            }
        };
        let opcode = if signed { opcode } else { opcode | UNSIGNED };
        self.emit(float_lanes(opcode, size, dst, operand, 0));
    }

    pub(super) fn combine_signs(
        &mut self,
        size: Fsz,
        invert: bool,
        xor: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
    ) {
        if a == b {
            if xor {
                self.emit(0x1e20_c000 | float_type(size) | registers(dst, a, 0));
            } else if invert {
                self.emit(0x1e21_4000 | float_type(size) | registers(dst, a, 0));
            } else {
                self.fmov(dst, a);
            }
            return;
        }
        match size {
            Fsz::S => self.emit(splat_word(4, 0x80, 24)),
            Fsz::H => self.emit(splat_upper_byte(4, 0x80)),
            Fsz::D => {
                // -0.0 has only the sign bit set.
                self.emit(splat_byte(4, 0));
                self.emit(0x1e61_4000 | registers(4, 4, 0));
            }
        }
        if xor {
            self.emit(V_AND | registers(5, b, 4));
        } else {
            // Bits of `a` that differ from the selected sign.
            self.emit(V_EOR | registers(5, a, b));
            let select = if invert { V_BIC } else { V_AND };
            self.emit(select | registers(5, 4, 5));
        }
        self.emit(V_EOR | registers(dst, a, 5));
    }

    pub(super) fn lane_operation(&mut self, op: Lane, bits: u32, dst: Simd, a: Simd, b: Simd) {
        let opcode = match op {
            Lane::Add => V_ADD,
            Lane::Sub => V_SUB,
            Lane::Mul if bits == 64 => return self.multiply_doublewords(dst, a, b),
            Lane::Mul => V_MUL,
            Lane::And => return self.emit(V_AND | registers(dst, a, b)),
            Lane::Or => return self.emit(V_ORR | registers(dst, a, b)),
            Lane::Xor => return self.emit(V_EOR | registers(dst, a, b)),
            Lane::AndNot => return self.emit(V_BIC | registers(dst, a, b)),
            Lane::MinU | Lane::MinS | Lane::MaxU | Lane::MaxS if bits == 64 => {
                return self.extremum_of_doublewords(op, dst, a, b);
            }
            Lane::MinU => V_UMIN,
            Lane::MinS => V_SMIN,
            Lane::MaxU => V_UMAX,
            Lane::MaxS => V_SMAX,
            Lane::CmpEq => V_CMEQ,
            Lane::CmpGtS => V_CMGT,
            Lane::CmpGtU => V_CMHI,
        };
        self.emit(lanes(opcode, bits, dst, a, b));
    }

    /// `dst = c ± a * b`
    pub(super) fn multiply_add_lanes(
        &mut self,
        subtract: bool,
        bits: u32,
        dst: Simd,
        a: Simd,
        b: Simd,
        c: Simd,
    ) {
        if bits == 64 {
            self.multiply_doublewords(4, a, b);
            let combine = if subtract { V_SUB } else { V_ADD };
            self.emit(lanes(combine, 64, dst, c, 4));
            return;
        }
        let accumulator = if dst == c && dst != a && dst != b {
            dst
        } else {
            self.vmov(4, c);
            4
        };
        let multiply = if subtract { V_MLS } else { V_MLA };
        self.emit(lanes(multiply, bits, accumulator, a, b));
        self.vmov(dst, accumulator);
    }

    /// Halfword products of the lower and the upper bytes, added in pairs twice.
    pub(super) fn multiply_and_add_bytes(
        &mut self,
        [signed_a, signed_b]: [bool; 2],
        dst: Simd,
        a: Simd,
        b: Simd,
    ) {
        for (product, half) in [(4, 0), (5, HALF)] {
            if signed_a == signed_b {
                let multiply = if signed_a { V_SMULL } else { V_UMULL };
                self.emit(lanes(multiply | half, 8, product, a, b));
                continue;
            }
            for (extended, bytes, signed) in [(product, a, signed_a), (6, b, signed_b)] {
                let extend = if signed { V_SSHLL } else { V_USHLL };
                self.emit(lanes_immediate(extend | half, 8, extended, bytes));
            }
            self.emit(lanes(V_MUL, 16, product, product, 6));
        }
        let unsigned = !signed_a && !signed_b;
        let add_pairs = if unsigned { V_UADDLP } else { V_SADDLP };
        self.emit(lanes(add_pairs, 16, 4, 4, 0));
        self.emit(lanes(add_pairs, 16, 5, 5, 0));
        self.emit(lanes(V_ADDP, 32, 4, 4, 5));
        self.emit(lanes(V_ADD, 32, dst, dst, 4));
    }

    fn multiply_doublewords(&mut self, dst: Simd, a: Simd, b: Simd) {
        self.emit(move_general(false, true, A, a));
        self.emit(move_general(false, true, B, b));
        self.mul(true, A, A, B);
        self.emit(move_general(true, true, 6, A));
        self.emit(read_high(A, a));
        self.emit(read_high(B, b));
        self.mul(true, A, A, B);
        self.emit(write_lane(64, 6, 1, A));
        self.vmov(dst, 6);
    }

    fn extremum_of_doublewords(&mut self, op: Lane, dst: Simd, a: Simd, b: Simd) {
        let signed = matches!(op, Lane::MinS | Lane::MaxS);
        let compare = if signed { V_CMGT } else { V_CMHI };
        self.emit(lanes(compare, 64, 6, a, b));
        let (greater, other) = if matches!(op, Lane::MinU | Lane::MinS) {
            (b, a)
        } else {
            (a, b)
        };
        self.emit(V_BSL | registers(6, greater, other));
        self.vmov(dst, 6);
    }

    pub(super) fn gather_mask(&mut self, bits: u32, dst: Gpr, src: Simd) {
        if bits == 64 {
            self.emit(lanes(V_XTN, 32, 4, src, 0));
            self.emit(move_general(false, true, A, 4));
            self.alu_imm(Alu::And, true, dst, A, 1);
            self.shift_imm(Shift::Shr, true, A, A, 62);
            self.alu_imm(Alu::And, true, A, A, 2);
            self.alu(Alu::Or, true, dst, dst, A);
            return;
        }
        // Keep a distinct bit of every lane and add the lanes.
        if bits == 8 {
            self.imm(A, BYTE_WEIGHTS);
            self.emit(duplicate_general(64, 4, A));
            self.emit(V_AND | registers(4, 4, src));
            self.emit(extract_vector(5, 4, 4, 8));
            self.emit(V_ZIP1 | registers(4, 4, 5));
            self.emit(lanes(V_ADDV, 16, 4, 4, 0));
            self.emit(read_lane(16, dst, 4, 0));
            return;
        }
        let narrow = bits / 2;
        let weights = if narrow == 8 {
            BYTE_WEIGHTS
        } else {
            HALF_WEIGHTS
        };
        self.emit(lanes(V_XTN, narrow, 4, src, 0));
        self.imm(A, weights);
        self.emit(move_general(true, true, 5, A));
        self.emit(V_AND | registers(4, 4, 5));
        self.emit(lanes(V_ADDV & !HALF, narrow, 4, 4, 0));
        self.emit(read_lane(narrow, dst, 4, 0));
    }

    pub(super) fn spread_mask(&mut self, bits: u32, dst: Simd, src: Gpr) {
        self.emit(duplicate_general(bits, 4, src));
        if bits == 8 {
            // Mask bits 15:8 belong to the upper eight lanes.
            self.emit(bitfield(false, true, A, src, 8, 15));
            self.emit(duplicate_general(8, 5, A));
            self.emit(copy_lane(64, 4, 1, 5));
            self.imm(A, BYTE_WEIGHTS);
            self.emit(duplicate_general(64, 5, A));
        } else {
            let weights = match bits {
                16 => BYTE_WEIGHTS,
                32 => HALF_WEIGHTS,
                _ => WORD_WEIGHTS,
            };
            self.imm(A, weights);
            self.emit(move_general(true, true, 5, A));
            self.emit(lanes_immediate(V_USHLL, bits / 2, 5, 5));
        }
        self.emit(lanes(V_CMTST, bits, dst, 4, 5));
    }

    /// Compare the magnitudes, shifted left once, with twice infinity. A
    /// floating-point comparison would report the signaling NaNs of inactive
    /// elements.
    pub(super) fn check_nan_lanes(&mut self, size: Fsz, a: Simd, b: Simd, target: Label) {
        let infinity = match size {
            Fsz::D => 0xffe0_0000_0000_0000,
            Fsz::S => 0xff00_0000,
            Fsz::H => 0xf800,
        };
        let bits = size.bits();
        let compared = bits.min(32);
        self.emit(lanes_immediate(V_SHL, bits + 1, 4, a));
        if a != b {
            self.emit(lanes_immediate(V_SHL, bits + 1, 5, b));
        }
        if size == Fsz::D {
            self.imm(A, infinity);
            self.emit(duplicate_general(64, 6, A));
            self.emit(lanes(V_CMHI, 64, 4, 4, 6));
            if a != b {
                self.emit(lanes(V_CMHI, 64, 5, 5, 6));
                self.emit(V_ORR | registers(4, 4, 5));
            }
        } else if a != b {
            self.emit(lanes(V_UMAX, compared, 4, 4, 5));
        }
        self.emit(lanes(V_UMAXV, compared, 4, 4, 0));
        self.emit(move_general(false, false, A, 4));
        if size == Fsz::D {
            self.cmp_imm(false, A, 0);
            self.jump_if(Cc::Ne, target);
        } else {
            self.imm(B, infinity);
            self.cmp(false, A, B);
            self.jump_if(Cc::Ugt, target);
        }
    }

    /// Compare the magnitudes, shifted left once, with twice the smallest
    /// normal number and twice the smallest quiet NaN. No operation results in
    /// a signaling NaN. Binary64 lanes use their upper halves only.
    pub(super) fn check_ordinary_lanes(
        &mut self,
        size: Fsz,
        exact_small: bool,
        value: Simd,
        scratch: Simd,
        target: Label,
    ) {
        self.emit(lanes_immediate(V_SHL, size.bits() + 1, scratch, value));
        if size == Fsz::D {
            self.emit(lanes_immediate(V_SHRN, 64 - 32, scratch, scratch));
        }
        let excluded = self.exclude_small_lanes(size, exact_small, &[scratch]);
        if size == Fsz::D {
            self.emit(V_UMAXP_2S | registers(scratch, scratch, scratch));
        } else {
            self.emit(lanes(V_UMAXV, size.bits(), scratch, scratch, 0));
        }
        self.jump_if_large(size, excluded, scratch, target);
    }

    /// [`Self::check_ordinary_lanes`] for two registers.
    pub(super) fn check_ordinary_pair(
        &mut self,
        size: Fsz,
        exact_small: bool,
        [first, second]: [Simd; 2],
        scratch: Simd,
        target: Label,
    ) {
        let bits = size.bits().min(32);
        let excluded = if size == Fsz::D {
            // The upper halves of all four lanes.
            self.emit(lanes(V_UZP2, 32, scratch, first, second));
            self.emit(lanes_immediate(V_SHL, 32 + 1, scratch, scratch));
            self.exclude_small_lanes(size, exact_small, &[scratch])
        } else {
            self.emit(lanes_immediate(V_SHL, bits + 1, scratch, first));
            self.emit(lanes_immediate(V_SHL, bits + 1, 5, second));
            let excluded = self.exclude_small_lanes(size, exact_small, &[scratch, 5]);
            self.emit(lanes(V_UMAX, bits, scratch, scratch, 5));
            excluded
        };
        self.emit(lanes(V_UMAXV, bits, scratch, scratch, 0));
        self.jump_if_large(size, excluded, scratch, target);
    }

    /// Subtract twice the second smallest exponent from the 32-bit lanes, or
    /// the 16-bit lanes of binary16, so that small magnitudes become the largest
    /// ones. Returns the subtracted number. Small magnitudes stay small when
    /// they are exact.
    fn exclude_small_lanes(&mut self, size: Fsz, exact_small: bool, values: &[Simd]) -> u32 {
        if exact_small {
            return 0;
        }
        let (least, shift) = match size {
            Fsz::D => (0x40, 16),
            Fsz::S => (0x02, 24),
            Fsz::H => (0x10, 8),
        };
        if size == Fsz::H {
            self.emit(splat_upper_byte(4, least));
        } else {
            self.emit(splat_word(4, least, shift));
        }
        for &value in values {
            self.emit(lanes(V_SUB, size.bits().min(32), value, value, 4));
        }
        u32::from(least) << shift
    }

    /// Branch when the lowest lane of `value` is at least the upper bound,
    /// from which `excluded` has been subtracted. The other bits of the lowest
    /// word are 0.
    fn jump_if_large(&mut self, size: Fsz, excluded: u32, value: Simd, target: Label) {
        self.emit(move_general(false, false, A, value));
        let limit = match size {
            Fsz::D => 0xfff0_0000,
            Fsz::S => 0xff80_0000,
            Fsz::H => 0xfc00,
        } - excluded;
        if size == Fsz::D {
            // The bound fits an immediate operand.
            self.cmp_imm(false, A, i64::from(limit as i32));
        } else {
            self.imm(B, u64::from(limit));
            self.cmp(false, A, B);
        }
        self.jump_if(Cc::Uge, target);
    }
}
