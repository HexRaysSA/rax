//! AArch64 floating-point conversions and SIMD sequences of more than one
//! instruction.

use super::encoding::*;
use super::{A, Assembler, B};
use crate::lower::cross::riscv::engine::masm::{
    Alu, Cc, Fsz, Gpr, Label, Lane, Masm, Round, Simd, conversion_limit,
};

/// Round in the mode of FPCR and report a changed value.
const FRINTX: u32 = 0x1e27_4000;
/// Round in the mode of FPCR without a report.
const FRINTI: u32 = 0x1e27_c000;

/// Sticky invalid flag of FPSR.
const IOC: i64 = 1;

/// Encoding of the smallest normal number.
fn least_normal(size: Fsz) -> u64 {
    match size {
        Fsz::D => 1 << 52,
        Fsz::S => 1 << 23,
        Fsz::H => 1 << 10,
    }
}

/// Whether a number with a fraction can be too large or small for the integers.
fn fraction_can_be_out_of_range(signed: bool, wide: bool, size: Fsz) -> bool {
    !signed || (size == Fsz::D && !wide)
}

/// `FCVT*` from a scalar to a general register in a mode that has an instruction.
fn scalar_to_integer(
    round: Round,
    signed: bool,
    wide: bool,
    size: Fsz,
    dst: Gpr,
    src: Simd,
) -> u32 {
    let rounding = match round {
        Round::Nearest => 0,
        Round::Up => 1 << 19,
        Round::Down => 2 << 19,
        Round::Zero | Round::Current => 3 << 19,
        Round::Away => 4 << 16,
    };
    0x1e20_0000
        | (u32::from(wide) << 31)
        | float_type(size)
        | rounding
        | (u32::from(!signed) << 16)
        | registers(dst, src, 0)
}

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

    /// [`Self::compare_floats`] that raises invalid for every NaN.
    pub(super) fn compare_signaling(&mut self, size: Fsz, a: Simd, b: Simd) {
        self.emit(0x1e20_2010 | float_type(size) | registers(0, a, b));
    }

    fn compare_with_zero(&mut self, size: Fsz, value: Simd) {
        self.emit(0x1e20_2008 | float_type(size) | registers(0, value, 0));
    }

    /// Convert with the instruction for `round`, which saturates and raises the
    /// flags of RISC-V. Only the integer for a NaN differs.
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
        if round != Round::Current {
            self.emit(scalar_to_integer(round, signed, wide, size, dst, src));
            self.compare_floats(size, src, src);
            self.branch_if(OVERFLOW, invalid);
            return;
        }
        let truncate = |source| scalar_to_integer(Round::Zero, signed, wide, size, dst, source);
        if !fraction_can_be_out_of_range(signed, wide, size) {
            self.emit(FRINTX | float_type(size) | registers(4, src, 0));
            self.emit(truncate(4));
            self.compare_floats(size, src, src);
            self.branch_if(OVERFLOW, invalid);
            return;
        }
        // A number out of range must not raise inexact as well, so only the
        // check of the result permits FRINTX.
        if signed {
            self.compare_floats(size, src, src);
            self.branch_if(OVERFLOW, invalid);
        } else {
            self.compare_with_zero(size, src);
            // Less than or unordered.
            self.jump_if(Cc::Slt, invalid);
        }
        self.emit(FRINTI | float_type(size) | registers(4, src, 0));
        self.emit(truncate(4));
        if signed {
            // Equal to the largest or smallest integer.
            let sign = if wide { 63 } else { 31 };
            const ARITHMETIC: u32 = 2 << 22;
            self.emit(three_registers(EOR, wide, A, dst, dst, sign) | ARITHMETIC);
            self.cmp_imm(wide, A, -1);
            self.branch_if(OVERFLOW, invalid);
        } else {
            self.cmp_imm(wide, dst, -1);
            self.jump_if(Cc::Eq, invalid);
        }
        self.emit(FRINTX | float_type(size) | registers(4, src, 0));
    }

    /// Complete a conversion for which [`Self::convert_to_integer`] branched to
    /// `invalid`.
    pub(super) fn convert_special_to_integer(
        &mut self,
        round: Round,
        signed: bool,
        wide: bool,
        dst: Gpr,
        size: Fsz,
        src: Simd,
    ) {
        let bits = if wide { 64 } else { 32 };
        let largest = u64::MAX >> (64 - bits + u32::from(signed));
        if round != Round::Current || !fraction_can_be_out_of_range(signed, wide, size) {
            // The operand is a NaN, for which the flag is set already.
            self.imm(dst, largest);
            return;
        }
        let number = self.new_label();
        let done = self.new_label();
        self.emit(FRINTI | float_type(size) | registers(4, src, 0));
        self.emit(scalar_to_integer(Round::Zero, signed, wide, size, dst, 4));
        self.compare_floats(size, src, src);
        self.branch_if(NO_OVERFLOW, number);
        self.imm(dst, largest);
        self.jump(done);

        self.bind(number);
        if signed {
            self.imm(A, (-2f64.powi(31)).to_bits());
            self.emit(move_general(true, true, 5, A));
            self.compare_floats(size, 4, 5);
        } else {
            self.compare_with_zero(size, 4);
        }
        self.jump_if(Cc::Slt, done);
        if size == Fsz::D && !wide {
            // The other formats have no fractions near the largest integer.
            self.imm(A, 2f64.powi(32 - i32::from(signed)).to_bits());
            self.emit(move_general(true, true, 5, A));
            self.compare_floats(size, 4, 5);
            self.jump_if(Cc::Sge, done);
        }
        self.emit(FRINTX | float_type(size) | registers(4, src, 0));
        self.bind(done);
    }

    /// `dst` = `value` in every lane. The value has few significant bits. A power
    /// of two above the numbers of binary16 becomes infinity.
    fn splat_number(&mut self, size: Fsz, dst: Simd, value: f64) {
        let number = match size {
            Fsz::D => value.to_bits(),
            Fsz::S => u64::from((value as f32).to_bits()),
            Fsz::H if value == 0.0 => 0,
            Fsz::H => {
                // The exponents have a different bias.
                let bits = (value as f32).to_bits();
                let magnitude = ((bits & 0x7fff_ffff) >> (23 - 10)) - ((127 - 15) << 10);
                u64::from(bits >> 31 << 15 | magnitude)
            }
        };
        self.splat_constant(size.bits(), dst, number);
    }

    /// `FCVT*` for lanes. The current mode needs an integral operand.
    fn lanes_to_integers(round: Round, signed: bool, size: Fsz, dst: Simd, src: Simd) -> u32 {
        let opcode = match round {
            Round::Nearest => V_FCVTNS,
            Round::Zero | Round::Current => V_FCVTZS,
            Round::Down => V_FCVTMS,
            Round::Up => V_FCVTPS,
            Round::Away => V_FCVTAS,
        };
        let opcode = if signed { opcode } else { opcode | UNSIGNED };
        float_lanes(opcode, size, dst, src, 0)
    }

    /// Convert lanes with the instruction for `round`. It saturates and raises
    /// the flags of RISC-V if the integers have the size of the lanes, so only
    /// NaNs need the largest integer. Other conversions first check that every
    /// lane is in range, and those that round in the mode of FPCR do that if a
    /// number with a fraction can be out of range.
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
        if self.converts_all_lanes(round, signed, bits, size) {
            self.emit(float_lanes(V_FCMEQ, size, 5, src, src));
            let mut operand = src;
            if round == Round::Current {
                self.emit(float_lanes(V_FRINTX, size, 4, src, 0));
                operand = 4;
            }
            self.emit(Self::lanes_to_integers(round, signed, size, dst, operand));
            // A NaN has become 0.
            if signed {
                self.emit(V_MVN | registers(5, 5, 0));
                self.emit(lanes_immediate(V_USHR, 2 * bits - 1, 5, 5));
                self.emit(V_ORR | registers(dst, dst, 5));
            } else {
                self.emit(V_ORN | registers(dst, dst, 5));
            }
            return;
        }
        self.splat_number(size, 4, conversion_limit(signed, bits, size));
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

        let mut operand = src;
        if round == Round::Current {
            self.emit(float_lanes(V_FRINTX, size, 4, src, 0));
            operand = 4;
        }
        self.emit(Self::lanes_to_integers(round, signed, size, dst, operand));
    }

    /// Convert lanes for which [`Self::convert_lanes_to_integers`] branched to
    /// `invalid`: Numbers out of range become the nearest integer of `bits` bits
    /// and NaNs the largest one.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn convert_special_lanes_to_integers(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        dst: Simd,
        src: Simd,
        scratch: Simd,
    ) {
        let (least, bound) = if signed {
            let bound = 2f64.powi(bits as i32 - 1);
            (-bound, bound)
        } else {
            (0.0, 2f64.powi(bits as i32))
        };
        let round_quietly = match round {
            Round::Nearest => V_FRINTN,
            Round::Zero => V_FRINTZ,
            Round::Down => V_FRINTM,
            Round::Up => V_FRINTP,
            Round::Away => V_FRINTA,
            Round::Current => V_FRINTI,
        };
        self.emit(float_lanes(round_quietly, size, 4, src, 0));
        // v6 = lanes below the range, v5 = lanes in the range.
        self.splat_number(size, 5, least);
        self.emit(float_lanes(V_FCMGT, size, 6, 5, 4));
        self.splat_number(size, 7, bound);
        self.emit(float_lanes(V_FCMGT, size, 7, 7, 4));
        self.emit(V_BIC | registers(5, 7, 6));

        // The other lanes convert 0, which raises no flag.
        self.emit(V_AND | registers(scratch, src, 5));
        if round == Round::Current {
            self.emit(float_lanes(V_FRINTX, size, scratch, scratch, 0));
        }
        self.emit(Self::lanes_to_integers(round, signed, size, 4, scratch));

        let largest = u64::MAX >> (64 - bits + u32::from(signed));
        self.splat_constant(bits, scratch, if signed { !largest } else { 0 });
        self.splat_constant(bits, 7, largest);
        self.emit(V_BSL | registers(6, scratch, 7));

        let all_in_range = self.new_label();
        // Two binary16 lanes share a word, so the minimum has to be all ones.
        self.emit(lanes(V_UMINV, 32, 7, 5, 0));
        self.emit(move_general(false, false, A, 7));
        self.cmp_imm(false, A, -1);
        self.jump_if(Cc::Eq, all_in_range);
        self.emit(read_system(FPSR, A));
        self.alu_imm(Alu::Or, false, A, A, IOC);
        self.emit(write_system(FPSR, A));
        self.bind(all_in_range);
        self.emit(V_BSL | registers(5, 4, 6));
        self.vmov(dst, 5);
    }

    /// Lanewise minimum or maximum as RISC-V defines it. A signaling NaN raises
    /// invalid and then counts as a quiet one.
    pub(super) fn lanes_extremum(&mut self, maximum: bool, size: Fsz, dst: Simd, a: Simd, b: Simd) {
        let opcode = if maximum { V_FMAXNM } else { V_FMINNM };
        self.emit(float_lanes(opcode, size, 4, a, a));
        self.emit(float_lanes(opcode, size, 5, b, b));
        self.emit(float_lanes(opcode, size, dst, 4, 5));
    }

    /// Branch when the magnitude of a lane is at most the smallest normal
    /// number. The magnitudes are shifted left once. Binary64 lanes use their
    /// upper halves only, which also sends the numbers just above it.
    pub(super) fn check_tiny_lanes(
        &mut self,
        size: Fsz,
        values: &[Simd],
        scratch: Simd,
        target: Label,
    ) {
        let bits = size.bits().min(32);
        match *values {
            [value] => {
                self.emit(lanes_immediate(V_SHL, size.bits() + 1, scratch, value));
                if size == Fsz::D {
                    self.emit(lanes_immediate(V_SHRN, 64 - 32, scratch, scratch));
                    self.emit(V_UMINP_2S | registers(scratch, scratch, scratch));
                } else {
                    self.emit(lanes(V_UMINV, bits, scratch, scratch, 0));
                }
            }
            [first, second] => {
                if size == Fsz::D {
                    self.emit(lanes(V_UZP2, 32, scratch, first, second));
                    self.emit(lanes_immediate(V_SHL, 32 + 1, scratch, scratch));
                } else {
                    self.emit(lanes_immediate(V_SHL, bits + 1, scratch, first));
                    self.emit(lanes_immediate(V_SHL, bits + 1, 5, second));
                    self.emit(lanes(V_UMIN, bits, scratch, scratch, 5));
                }
                self.emit(lanes(V_UMINV, bits, scratch, scratch, 0));
            }
            _ => debug_assert!(false, "one or two registers"),
        }
        self.emit(move_general(false, false, A, scratch));
        self.imm(
            B,
            match size {
                Fsz::D => 0x0020_0000,
                Fsz::S => 0x0100_0000,
                Fsz::H => 0x0800,
            },
        );
        self.cmp(false, A, B);
        self.jump_if(Cc::Ule, target);
    }

    /// Branch when the magnitude of a lane is the smallest normal number.
    pub(super) fn check_least_lanes(
        &mut self,
        size: Fsz,
        values: &[Simd],
        scratch: Simd,
        target: Label,
    ) {
        let bits = size.bits();
        self.splat_constant(bits, 4, 2 * least_normal(size));
        self.emit(splat_byte(5, 0));
        for &value in values {
            self.emit(lanes_immediate(V_SHL, bits + 1, scratch, value));
            self.emit(lanes(V_CMEQ, bits, scratch, scratch, 4));
            self.emit(V_ORR | registers(5, 5, scratch));
        }
        self.emit(lanes(V_UMAXV, 32, 5, 5, 0));
        self.emit(move_general(false, false, A, 5));
        self.cmp_imm(false, A, 0);
        self.jump_if(Cc::Ne, target);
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
        let bits = size.bits();
        // A shift between bit 0 and the sign of a lane.
        let (to_sign, from_sign) = (2 * bits - 1, bits + 1);
        if xor {
            self.emit(lanes_immediate(V_USHR, from_sign, 4, b));
            self.emit(lanes_immediate(V_SHL, to_sign, 4, 4));
            self.emit(V_EOR | registers(dst, a, 4));
            return;
        }
        // Bit 0 becomes the new sign.
        if invert {
            self.emit(lanes(V_CMGE_ZERO, bits, 4, b, 0));
        } else {
            self.emit(lanes_immediate(V_USHR, from_sign, 4, b));
        }
        if dst != a {
            self.fmov(dst, a);
        }
        self.emit(lanes_immediate(V_SLI, to_sign, dst, 4));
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
        // Keep a distinct bit of every lane and add the lanes.
        self.load_lane_weights(bits, 4, 0);
        self.emit(V_AND | registers(4, 4, src));
        let sum = match bits {
            8 => {
                // The bits of the upper eight lanes belong above the others.
                self.emit(extract_vector(5, 4, 4, 8));
                self.emit(V_ZIP1 | registers(4, 4, 5));
                16
            }
            _ => bits,
        };
        self.reduce_add(sum, 4, 4);
        self.emit(read_lane(sum, dst, 4, 0));
    }

    pub(super) fn spread_mask(&mut self, bits: u32, dst: Simd, src: Gpr, first: u32) {
        self.emit(duplicate_general(bits, 4, src));
        if bits == 8 {
            // Mask bits 15:8 belong to the upper eight lanes.
            self.emit(bitfield(false, true, A, src, 8, 15));
            self.emit(duplicate_general(8, 5, A));
            self.emit(copy_lane(64, 4, 1, 5));
        }
        self.load_lane_weights(bits, 5, first);
        self.emit(lanes(V_CMTST, bits, dst, 4, 5));
    }
}
