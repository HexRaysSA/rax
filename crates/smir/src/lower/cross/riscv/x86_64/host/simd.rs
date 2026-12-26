//! x86-64 floating-point and SIMD sequences.

use super::encoding::*;
use super::{A, Assembler};
use crate::lower::cross::riscv::engine::masm::{
    Cc, Farith, Fsz, Gpr, Label, Lane, Masm, Round, Shift, Simd,
};

pub(super) const PADDUSB: Op = op(0x66, 1, 0xdc);
pub(super) const PSHUFB: Op = op(0x66, 2, 0x00);
pub(super) const PAND: Op = op(0x66, 1, 0xdb);
/// `!first & second`
pub(super) const PANDN: Op = op(0x66, 1, 0xdf);
pub(super) const POR: Op = op(0x66, 1, 0xeb);
pub(super) const PXOR: Op = op(0x66, 1, 0xef);
pub(super) const PBLENDW: Op = op(0x66, 3, 0x0e);
pub(super) const MOVMSKPS: Op = op(0, 1, 0x50);
pub(super) const AESIMC: Op = op(0x66, 2, 0xdb);
pub(super) const AESENC: Op = op(0x66, 2, 0xdc);
pub(super) const AESENCLAST: Op = op(0x66, 2, 0xdd);
pub(super) const AESDEC: Op = op(0x66, 2, 0xde);
pub(super) const AESDECLAST: Op = op(0x66, 2, 0xdf);

pub(super) const MOVMSKPD: Op = op(0x66, 1, 0x50);
const PMOVMSKB: Op = op(0x66, 1, 0xd7);
const PSHUFD: Op = op(0x66, 1, 0x70);
const SHUFPS: Op = op(0, 1, 0xc6);
const PUNPCKLBW: Op = op(0x66, 1, 0x60);
const PUNPCKLDQ: Op = op(0x66, 1, 0x62);
const PUNPCKHDQ: Op = op(0x66, 1, 0x6a);
const PACKSSWB: Op = op(0x66, 1, 0x63);
const PACKUSWB: Op = op(0x66, 1, 0x67);
pub(super) const PACKUSDW: Op = op(0x66, 2, 0x2b);
const PMADDUBSW: Op = op(0x66, 2, 0x04);
const PSADBW: Op = op(0x66, 1, 0xf6);
const PMADDWD: Op = op(0x66, 1, 0xf5);
const PMULLW: Op = op(0x66, 1, 0xd5);
const PMULLD: Op = op(0x66, 2, 0x40);
const PMULUDQ: Op = op(0x66, 1, 0xf4);
const PMULDQ: Op = op(0x66, 2, 0x28);
const PBLENDVB: Op = op(0x66, 3, 0x4c);
const ANDPS: Op = op(0, 1, 0x54);
const ORPS: Op = op(0, 1, 0x56);

/// Selects halfwords 1, 3, 5 and 7 in `PBLENDW`.
const ODD_HALVES: u8 = 0xaa;

// Control byte of the ROUND instructions.
pub(super) const TO_NEAREST: u8 = 0;
pub(super) const DOWN: u8 = 1;
pub(super) const UP: u8 = 2;
pub(super) const TRUNCATED: u8 = 3;
pub(super) const MXCSR_MODE: u8 = 4;
pub(super) const NO_PRECISION_FLAG: u8 = 8;

/// Opcode of the scalar and packed instructions for `operation`.
pub(super) fn float_opcode(operation: Farith) -> u8 {
    match operation {
        Farith::Add => 0x58,
        Farith::Mul => 0x59,
        Farith::Sub => 0x5c,
        Farith::Div => 0x5e,
        Farith::Min => 0x5d,
        Farith::Max => 0x5f,
    }
}

/// Combines the results for both operand orders of a minimum or maximum. Zeros
/// of different sign yield the second operand, so both orders together contain
/// both signs.
pub(super) fn merge_zeros(operation: Farith) -> Option<Op> {
    match operation {
        Farith::Min => Some(ORPS),
        Farith::Max => Some(ANDPS),
        _ => None,
    }
}

/// Mandatory prefix of scalar instructions.
pub(super) fn scalar(size: Fsz) -> u8 {
    if size == Fsz::D { 0xf2 } else { 0xf3 }
}

/// Mandatory prefix of packed instructions.
pub(super) fn packed(size: Fsz) -> u8 {
    if size == Fsz::D { 0x66 } else { 0 }
}

/// `bits`-wide `value` repeated in 64 bits.
pub(super) fn repeat(bits: u32, value: u64) -> u64 {
    match bits {
        8 => (value & 0xff) * 0x0101_0101_0101_0101,
        16 => (value & 0xffff) * 0x0001_0001_0001_0001,
        32 => (value & 0xffff_ffff) * 0x0000_0001_0000_0001,
        _ => value,
    }
}

pub(super) fn packed_add(bits: u32) -> Op {
    match bits {
        8 => op(0x66, 1, 0xfc),
        16 => op(0x66, 1, 0xfd),
        32 => op(0x66, 1, 0xfe),
        _ => op(0x66, 1, 0xd4),
    }
}

pub(super) fn packed_sub(bits: u32) -> Op {
    match bits {
        8 => op(0x66, 1, 0xf8),
        16 => op(0x66, 1, 0xf9),
        32 => op(0x66, 1, 0xfa),
        _ => op(0x66, 1, 0xfb),
    }
}

pub(super) fn compare_equal(bits: u32) -> Op {
    match bits {
        8 => op(0x66, 1, 0x74),
        16 => op(0x66, 1, 0x75),
        32 => op(0x66, 1, 0x76),
        _ => op(0x66, 2, 0x29),
    }
}

/// Signed comparison.
fn compare_greater(bits: u32) -> Op {
    match bits {
        8 => op(0x66, 1, 0x64),
        16 => op(0x66, 1, 0x65),
        32 => op(0x66, 1, 0x66),
        _ => op(0x66, 2, 0x37),
    }
}

/// Minimum or maximum of lanes of up to 32 bits.
fn extremum(op: Lane, bits: u32) -> Op {
    use super::encoding::op as encode;
    match (op, bits) {
        (Lane::MinU, 8) => encode(0x66, 1, 0xda),
        (Lane::MinU, 16) => encode(0x66, 2, 0x3a),
        (Lane::MinU, _) => encode(0x66, 2, 0x3b),
        (Lane::MinS, 8) => encode(0x66, 2, 0x38),
        (Lane::MinS, 16) => encode(0x66, 1, 0xea),
        (Lane::MinS, _) => encode(0x66, 2, 0x39),
        (Lane::MaxU, 8) => encode(0x66, 1, 0xde),
        (Lane::MaxU, 16) => encode(0x66, 2, 0x3e),
        (Lane::MaxU, _) => encode(0x66, 2, 0x3f),
        (_, 8) => encode(0x66, 2, 0x3c),
        (_, 16) => encode(0x66, 1, 0xee),
        _ => encode(0x66, 2, 0x3d),
    }
}

/// Per-lane variable shift of 32-bit or 64-bit lanes.
fn variable_shift(op: Shift, bits: u32) -> Op {
    let opcode = match op {
        Shift::Shl => 0x47,
        Shift::Shr => 0x45,
        Shift::Sar | Shift::Ror => 0x46,
    };
    super::encoding::op(0x66, 2, opcode).wide(bits == 64)
}

impl Assembler {
    /// `dst = first op second`
    pub(super) fn three(&mut self, op: Op, dst: Simd, first: Simd, second: Rm) {
        self.code.vex(op, dst, first, second, &[]);
    }

    /// `dst = op source`
    pub(super) fn two(&mut self, op: Op, dst: Simd, source: Rm) {
        self.code.vex(op, dst, 0, source, &[]);
    }

    fn shuffle_words(&mut self, dst: Simd, src: Simd, order: u8) {
        self.code.vex(PSHUFD, dst, 0, Rm::Reg(src), &[order]);
    }

    /// Shift 16-bit, 32-bit or 64-bit lanes. 64-bit lanes have no `Sar`.
    pub(super) fn packed_shift(&mut self, op: Shift, bits: u32, dst: Simd, src: Simd, amount: u32) {
        let opcode = match bits {
            16 => 0x71,
            32 => 0x72,
            _ => 0x73,
        };
        let extension = match op {
            Shift::Shr => 2,
            Shift::Sar | Shift::Ror => 4,
            Shift::Shl => 6,
        };
        let shift = super::encoding::op(0x66, 1, opcode);
        self.code
            .vex(shift, extension, dst, Rm::Reg(src), &[amount as u8]);
    }

    /// Move the upper half of `src` to the lower half of `dst`.
    pub(super) fn upper_half(&mut self, dst: Simd, src: Simd) {
        self.shuffle_words(dst, src, 0b11_10_11_10);
    }

    pub(super) fn load_mxcsr(&mut self, from: Rm) {
        self.code.legacy(op(0, 1, 0xae), 2, from, &[]);
    }

    pub(super) fn store_mxcsr(&mut self, offset: i32) {
        self.code
            .legacy(op(0, 1, 0xae), 3, Rm::At(RSP, offset), &[]);
    }

    pub(super) fn load_simd(&mut self, dst: Simd, from: Rm, size: u32) {
        match size {
            2 => {
                self.load_operand(A, from, 2, false);
                self.fmov_from_gpr(false, dst, A);
            }
            4 => self.simd_move(op(0xf3, 1, 0x10), dst, from),
            8 => self.simd_move(op(0xf3, 1, 0x7e), dst, from),
            _ => self.simd_move(op(0, 1, 0x10), dst, from),
        }
    }

    pub(super) fn store_simd(&mut self, src: Simd, to: Rm, size: u32) {
        match size {
            2 => {
                self.fmov_to_gpr(false, A, src);
                self.store_operand(A, to, 2);
            }
            4 => self.simd_move(op(0xf3, 1, 0x11), src, to),
            8 => self.simd_move(op(0x66, 1, 0xd6), src, to),
            _ => self.simd_move(op(0, 1, 0x11), src, to),
        }
    }

    pub(super) fn float_binary(
        &mut self,
        operation: Farith,
        prefix: u8,
        dst: Simd,
        a: Simd,
        b: Simd,
    ) {
        let code = op(prefix, 1, float_opcode(operation));
        let Some(merge) = merge_zeros(operation) else {
            return self.three(code, dst, a, Rm::Reg(b));
        };
        self.three(code, 4, a, Rm::Reg(b));
        self.three(code, 5, b, Rm::Reg(a));
        self.three(merge, dst, 4, Rm::Reg(5));
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn fused(
        &mut self,
        size: Fsz,
        scalar: u8,
        negate_product: bool,
        negate_addend: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
        c: Simd,
    ) {
        let base = match (negate_product, negate_addend) {
            (false, false) => 0xa8,
            (false, true) => 0xaa,
            (true, false) => 0xac,
            (true, true) => 0xae,
        };
        let form = |opcode: u8| op(0x66, 2, opcode | scalar).wide(size == Fsz::D);
        // Form 213 computes second * first + third, form 231 second * third +
        // first, where the first operand is also the destination.
        if dst == c {
            self.three(form(base + 0x10), dst, a, Rm::Reg(b));
        } else if dst == b {
            self.three(form(base), dst, a, Rm::Reg(c));
        } else {
            self.vmov(dst, a);
            self.three(form(base), dst, b, Rm::Reg(c));
        }
    }

    /// Set the flags for `a` compared with `b`.
    pub(super) fn compare_floats(&mut self, size: Fsz, a: Simd, b: Simd) {
        if size == Fsz::H {
            self.widen_half(4, a);
            self.widen_half(5, b);
            return self.compare_floats(Fsz::S, 4, 5);
        }
        self.two(op(packed(size), 1, 0x2e), a, Rm::Reg(b));
    }

    /// Accept magnitudes above the smallest normal and below the largest finite
    /// number. Binary64 uses the upper half only, which narrows the range
    /// slightly.
    pub(super) fn check_ordinary(&mut self, size: Fsz, value: Simd, target: Label) {
        // Twice the magnitude, minus twice the smallest accepted magnitude.
        let (least, limit) = match size {
            Fsz::D => {
                self.fmov_to_gpr(true, A, value);
                self.shift_by_immediate(Shift::Shr, true, A, A, 32);
                (0x0020_0002u32, 0xffdf_fffeu32)
            }
            Fsz::S => {
                self.fmov_to_gpr(false, A, value);
                (0x0100_0002, 0xfeff_fffe)
            }
            Fsz::H => {
                self.fmov_to_gpr(false, A, value);
                self.shift_by_immediate(Shift::Shl, false, A, A, 16);
                (0x0802_0000, 0xf7fe_0000)
            }
        };
        self.code.legacy(
            LEA_32,
            A,
            Rm::Indexed(A, A, 0, least.wrapping_neg() as i32),
            &[],
        );
        self.group_one(7, false, Rm::Reg(A), (limit - least) as i32);
        self.jump_if(Cc::Uge, target);
    }

    pub(super) fn convert_from_integer(
        &mut self,
        signed: bool,
        wide: bool,
        size: Fsz,
        dst: Simd,
        src: Gpr,
    ) {
        let convert = |wide| op(scalar(size), 1, 0x2a).wide(wide);
        // The instruction keeps the upper bits of its first operand.
        self.vzero(dst);
        if signed {
            self.three(convert(wide), dst, dst, Rm::Reg(src));
            return;
        }
        if !wide {
            self.mov_w(false, A, src);
            self.three(convert(true), dst, dst, Rm::Reg(A));
            return;
        }
        let large = self.new_label();
        let done = self.new_label();
        self.cmp_imm(true, src, 0);
        self.jump_if(Cc::Slt, large);
        self.three(convert(true), dst, dst, Rm::Reg(src));
        self.jump(done);
        self.bind(large);
        // Halve the value and keep the lost bit as a sticky bit, which rounds
        // the same way, then double the result.
        let odd = self.new_label();
        self.mov(A, src);
        self.shift_by_immediate(Shift::Shr, true, A, A, 1);
        self.test_low_bit(src);
        self.jump_if(Cc::Eq, odd);
        self.group_one(1, true, Rm::Reg(A), 1);
        self.bind(odd);
        self.three(convert(true), dst, dst, Rm::Reg(A));
        self.three(op(scalar(size), 1, 0x58), dst, dst, Rm::Reg(dst));
        self.bind(done);
    }

    fn test_low_bit(&mut self, reg: Gpr) {
        self.code
            .legacy(basic(0xf7), 0, Rm::Reg(reg), &1u32.to_le_bytes());
    }

    /// The host reports an unrepresentable result as the smallest integer and
    /// then does not set the precision flag. Every range check comes before a
    /// conversion that could set it.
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
        if !signed {
            self.vzero(4);
            self.compare_floats(size, src, 4);
            self.code.jump_if(PARITY, invalid);
            self.jump_if(Cc::Ult, invalid);
            if !wide {
                // Largest value that no rounding mode moves out of range.
                let bits = if size == Fsz::D {
                    4_294_967_295f64.to_bits()
                } else {
                    u64::from(4_294_967_040f32.to_bits())
                };
                let limit = self.repeated(bits);
                self.two(op(packed(size), 1, 0x2e), src, limit);
                self.jump_if(Cc::Ugt, invalid);
            }
        }
        // Unsigned 32-bit results are converted as signed 64-bit integers.
        let wide_form = wide || !signed;
        let convert = |opcode| op(scalar(size), 1, opcode).wide(wide_form);
        const TRUNCATE: u8 = 0x2c;
        const ROUND: u8 = 0x2d;
        // The precision flag waits until the result is known to be in range.
        let quiet = |direction| direction | NO_PRECISION_FLAG;
        let rounded = match round {
            Round::Current => {
                self.two(convert(ROUND), dst, Rm::Reg(src));
                false
            }
            Round::Zero => {
                self.two(convert(TRUNCATE), dst, Rm::Reg(src));
                false
            }
            Round::Nearest => {
                self.round_scalar(size, 4, src, quiet(TO_NEAREST));
                true
            }
            Round::Down => {
                self.round_scalar(size, 4, src, quiet(DOWN));
                true
            }
            Round::Up => {
                self.round_scalar(size, 4, src, quiet(UP));
                true
            }
            Round::Away => {
                // Twice the exact fraction truncates to the difference from
                // the truncated value. An infinity becomes a NaN, which the
                // conversion reports like a value out of range.
                let scalar = |opcode| op(scalar(size), 1, opcode);
                self.round_scalar(size, 5, src, quiet(TRUNCATED));
                self.three(scalar(0x5c), 4, src, Rm::Reg(5));
                self.three(scalar(0x58), 4, 4, Rm::Reg(4));
                self.round_scalar(size, 4, 4, quiet(TRUNCATED));
                self.three(scalar(0x58), 4, 4, Rm::Reg(5));
                true
            }
        };
        if rounded {
            self.two(convert(TRUNCATE), dst, Rm::Reg(4));
        }
        if signed || wide {
            // Only the smallest integer overflows when 1 is subtracted.
            self.group_one(7, wide_form, Rm::Reg(dst), 1);
            self.code.jump_if(OVERFLOW, invalid);
        }
        if rounded {
            self.two(convert(TRUNCATE), A, Rm::Reg(src));
        }
    }

    /// ROUNDSS or ROUNDSD with an explicit control byte.
    fn round_scalar(&mut self, size: Fsz, dst: Simd, src: Simd, control: u8) {
        let opcode = if size == Fsz::D { 0x0b } else { 0x0a };
        self.code
            .vex(op(0x66, 3, opcode), dst, src, Rm::Reg(src), &[control]);
    }

    pub(super) fn round_to_integral_scalar(
        &mut self,
        round: Round,
        inexact: bool,
        size: Fsz,
        dst: Simd,
        src: Simd,
    ) {
        let flag = if inexact { 0 } else { NO_PRECISION_FLAG };
        let direction = match round {
            Round::Nearest => TO_NEAREST,
            Round::Down => DOWN,
            Round::Up => UP,
            Round::Zero => TRUNCATED,
            Round::Current => MXCSR_MODE,
            Round::Away => {
                // Add one with the sign of the operand to the truncated value
                // when the exact fraction is at least one half. The comparison
                // is false for the NaN that an infinity produces, and the sum
                // of two zeros of the same sign keeps that sign.
                const GREATER_OR_EQUAL_QUIET: u8 = 0x1d;
                let bits = size.bits();
                let (half, one) = if size == Fsz::D {
                    (0.5f64.to_bits(), 1f64.to_bits())
                } else {
                    (0.5f32.to_bits().into(), 1f32.to_bits().into())
                };
                let sign = repeat(bits, 1 << (bits - 1));
                let [sign, magnitude, half, one] =
                    [sign, !sign, repeat(bits, half), repeat(bits, one)]
                        .map(|value| self.repeated(value));
                self.round_scalar(size, dst, src, TRUNCATED | flag);
                self.three(op(scalar(size), 1, 0x5c), 4, src, Rm::Reg(dst));
                self.three(PAND, 4, 4, magnitude);
                self.code.vex(
                    op(scalar(size), 1, 0xc2),
                    4,
                    4,
                    half,
                    &[GREATER_OR_EQUAL_QUIET],
                );
                self.three(PAND, 4, 4, one);
                self.three(PAND, 5, src, sign);
                self.three(POR, 4, 4, Rm::Reg(5));
                self.three(op(scalar(size), 1, 0x58), dst, dst, Rm::Reg(4));
                return;
            }
        };
        self.round_scalar(size, dst, src, direction | flag);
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
        let bits = size.bits();
        let sign = repeat(bits, 1 << (bits - 1));
        let sign_bits = self.repeated(sign);
        if a == b {
            if xor {
                let magnitude = self.repeated(!sign);
                self.three(PAND, dst, a, magnitude);
            } else if invert {
                self.three(PXOR, dst, a, sign_bits);
            } else {
                self.vmov(dst, a);
            }
            return;
        }
        if xor {
            self.three(PAND, 4, b, sign_bits);
            self.three(PXOR, dst, a, Rm::Reg(4));
            return;
        }
        let select = if invert { PANDN } else { PAND };
        self.three(select, 4, b, sign_bits);
        let magnitude = self.repeated(!sign);
        self.three(PAND, dst, a, magnitude);
        self.three(POR, dst, dst, Rm::Reg(4));
    }

    pub(super) fn combine_nibbles(&mut self, dst: Gpr, table: Gpr, index: Gpr) {
        let low = self.repeated(0x0f0f_0f0f_0f0f_0f0f);
        self.fmov_from_gpr(true, 4, table);
        self.packed_shift(Shift::Shr, 16, 5, 4, 4);
        self.three(PUNPCKLBW, 4, 4, Rm::Reg(5));
        self.three(PAND, 4, 4, low);
        self.fmov_from_gpr(true, 5, index);
        // Both private registers are in use, so the upper nibbles of the index
        // go to the upper half of its register.
        self.shift_by_immediate(Shift::Shr, true, A, index, 4);
        self.code
            .vex(op(0x66, 3, 0x22).wide(true), 5, 5, Rm::Reg(A), &[1]);
        let order = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15];
        let interleave = self.code.constant(&order);
        self.three(PSHUFB, 5, 5, interleave);
        self.three(PAND, 5, 5, low);
        self.three(PSHUFB, 4, 4, Rm::Reg(5));
        // Even bytes plus 16 times odd bytes.
        let weights = self.repeated(repeat(16, 0x1001));
        self.three(PMADDUBSW, 4, 4, weights);
        self.three(PACKUSWB, 4, 4, Rm::Reg(4));
        self.fmov_to_gpr(true, dst, 4);
    }

    pub(super) fn lane_operation(&mut self, op: Lane, bits: u32, dst: Simd, a: Simd, b: Simd) {
        let code = match op {
            Lane::Add => packed_add(bits),
            Lane::Sub => packed_sub(bits),
            Lane::Mul => return self.multiply_lanes(bits, dst, a, b),
            Lane::And => PAND,
            Lane::Or => POR,
            Lane::Xor => PXOR,
            Lane::AndNot => return self.three(PANDN, dst, b, Rm::Reg(a)),
            Lane::MinU | Lane::MinS | Lane::MaxU | Lane::MaxS if bits == 64 => {
                let signed = matches!(op, Lane::MinS | Lane::MaxS);
                self.compare_lanes_greater(signed, 64, 4, a, b);
                // PBLENDVB takes the second operand where the mask is set.
                let (clear, set) = if matches!(op, Lane::MinS | Lane::MinU) {
                    (a, b)
                } else {
                    (b, a)
                };
                let mask = 4 << 4;
                self.code.vex(PBLENDVB, dst, clear, Rm::Reg(set), &[mask]);
                return;
            }
            Lane::MinU | Lane::MinS | Lane::MaxU | Lane::MaxS => extremum(op, bits),
            Lane::CmpEq => compare_equal(bits),
            Lane::CmpGtS | Lane::CmpGtU => {
                self.compare_lanes_greater(op == Lane::CmpGtS, bits, dst, a, b);
                return;
            }
        };
        self.three(code, dst, a, Rm::Reg(b));
    }

    /// Uses `xmm4` and `xmm5` for an unsigned comparison.
    fn compare_lanes_greater(&mut self, signed: bool, bits: u32, dst: Simd, a: Simd, b: Simd) {
        let compare = compare_greater(bits);
        if signed {
            self.three(compare, dst, a, Rm::Reg(b));
            return;
        }
        // Inverting the sign bits turns unsigned order into signed order.
        let sign = self.repeated(repeat(bits, 1 << (bits - 1)));
        self.three(PXOR, 5, b, sign);
        self.three(PXOR, 4, a, sign);
        self.three(compare, dst, 4, Rm::Reg(5));
    }

    /// Lanes of 32 and 64 bits have no saturating instruction.
    pub(super) fn saturating_lanes(
        &mut self,
        subtract: bool,
        signed: bool,
        bits: u32,
        dst: Simd,
        a: Simd,
        b: Simd,
    ) {
        if bits <= 16 {
            let opcode = match (subtract, signed) {
                (false, false) => 0xdc,
                (false, true) => 0xec,
                (true, false) => 0xd8,
                (true, true) => 0xe8,
            };
            let code = op(0x66, 1, opcode | u8::from(bits == 16));
            return self.three(code, dst, a, Rm::Reg(b));
        }
        let plain = if subtract {
            packed_sub(bits)
        } else {
            packed_add(bits)
        };
        let sign = 1u64 << (bits - 1);
        if signed {
            // Adding a negative number makes the result smaller than `a`, any
            // other number does not. The sign bit of `xmm5` is set in the lanes
            // where this is not the case.
            self.three(plain, 4, a, Rm::Reg(b));
            let (first, second) = if subtract { (4, a) } else { (a, 4) };
            self.three(compare_greater(bits), 5, first, Rm::Reg(second));
            self.three(PXOR, 5, 5, Rm::Reg(b));
            // The wrapped result has the sign opposite to the limit.
            self.lane_shift_immediate(Shift::Sar, bits, dst, 4, bits - 1);
            let least = self.repeated(repeat(bits, sign));
            self.three(PXOR, dst, dst, least);
            let blend = op(0x66, 3, if bits == 32 { 0x4a } else { 0x4b });
            self.code.vex(blend, dst, 4, Rm::Reg(dst), &[5 << 4]);
            return;
        }
        match (subtract, bits) {
            (false, 32) => {
                // min(a, !b) + b
                let ones = self.repeated(u64::MAX);
                self.three(PXOR, 4, b, ones);
                self.three(extremum(Lane::MinU, 32), 4, 4, Rm::Reg(a));
                self.three(plain, dst, 4, Rm::Reg(b));
            }
            (true, 32) => {
                // max(a, b) - b
                self.three(extremum(Lane::MaxU, 32), 4, a, Rm::Reg(b));
                self.three(plain, dst, 4, Rm::Reg(b));
            }
            (false, _) => {
                // The sum overflows where `a` is greater than `!b`.
                let least = self.repeated(sign);
                let greatest = self.repeated(!sign);
                self.three(PXOR, 4, a, least);
                self.three(PXOR, 5, b, greatest);
                self.three(compare_greater(64), 5, 4, Rm::Reg(5));
                self.three(plain, dst, a, Rm::Reg(b));
                self.three(POR, dst, dst, Rm::Reg(5));
            }
            (true, _) => {
                self.compare_lanes_greater(false, 64, 5, b, a);
                self.three(plain, dst, a, Rm::Reg(b));
                self.three(PANDN, dst, 5, Rm::Reg(dst));
            }
        }
    }

    pub(super) fn select_bytes(&mut self, dst: Simd, table: Simd, index: Simd) {
        // Bit 7 of an index selects zero. Saturation sets it above 15.
        let excess = self.repeated(repeat(8, 0x70));
        self.three(PADDUSB, 4, index, excess);
        self.three(PSHUFB, dst, table, Rm::Reg(4));
    }

    pub(super) fn widen_floats(&mut self, high: bool, dst: Simd, src: Simd) {
        let source = if high {
            self.upper_half(dst, src);
            dst
        } else {
            src
        };
        self.two(op(0, 1, 0x5a), dst, Rm::Reg(source));
    }

    pub(super) fn narrow_floats(&mut self, odd: bool, dst: Simd, low: Simd, high: Simd) {
        let convert = op(0x66, 1, 0x5a);
        for (half, source) in [(4, low), (5, high)] {
            self.two(convert, half, Rm::Reg(source));
            if odd {
                // The first conversion has reported whether the result is
                // inexact, and the second one is exact.
                self.odd_significand(half, source);
                self.two(convert, half, Rm::Reg(half));
            }
        }
        // MOVLHPS combines the lower halves.
        self.three(op(0, 1, 0x16), dst, 4, Rm::Reg(5));
    }

    /// Clear the bits of binary64 significands that binary32 lacks. The lowest
    /// remaining bit is set if one of them was. `dst` is not `src`.
    pub(super) fn odd_significand(&mut self, dst: Simd, src: Simd) {
        const DROPPED: u64 = (1 << (52 - 23)) - 1;
        let dropped = self.repeated(DROPPED);
        let kept = self.repeated(!DROPPED);
        self.three(PAND, dst, src, dropped);
        self.three(packed_add(64), dst, dst, dropped);
        self.three(POR, dst, dst, Rm::Reg(src));
        self.three(PAND, dst, dst, kept);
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
        self.multiply_lanes(bits, 4, a, b);
        let combine = if subtract {
            packed_sub(bits)
        } else {
            packed_add(bits)
        };
        self.three(combine, dst, c, Rm::Reg(4));
    }

    /// `dst` may be `xmm4`.
    fn multiply_lanes(&mut self, bits: u32, dst: Simd, a: Simd, b: Simd) {
        match bits {
            16 => self.three(PMULLW, dst, a, Rm::Reg(b)),
            32 => self.three(PMULLD, dst, a, Rm::Reg(b)),
            8 => {
                // Products of the odd bytes, then of the even bytes.
                self.packed_shift(Shift::Shr, 16, 4, a, 8);
                self.packed_shift(Shift::Shr, 16, 5, b, 8);
                self.three(PMULLW, 4, 4, Rm::Reg(5));
                self.packed_shift(Shift::Shl, 16, 4, 4, 8);
                self.three(PMULLW, 5, a, Rm::Reg(b));
                let even = self.repeated(repeat(16, 0x00ff));
                self.three(PAND, 5, 5, even);
                self.three(POR, dst, 4, Rm::Reg(5));
            }
            _ => {
                // Both products of a high and a low half, then the low halves.
                self.packed_shift(Shift::Shr, 64, 4, a, 32);
                self.three(PMULUDQ, 4, 4, Rm::Reg(b));
                self.packed_shift(Shift::Shr, 64, 5, b, 32);
                self.three(PMULUDQ, 5, a, Rm::Reg(5));
                self.three(packed_add(64), 4, 4, Rm::Reg(5));
                self.packed_shift(Shift::Shl, 64, 4, 4, 32);
                self.three(PMULUDQ, 5, a, Rm::Reg(b));
                self.three(packed_add(64), dst, 4, Rm::Reg(5));
            }
        }
    }

    pub(super) fn lane_shift_immediate(
        &mut self,
        op: Shift,
        bits: u32,
        dst: Simd,
        a: Simd,
        amount: u32,
    ) {
        if amount == 0 {
            return self.vmov(dst, a);
        }
        match (op, bits) {
            (Shift::Sar, 64) => {
                // Shift the sign bit with the value and extend it.
                self.packed_shift(Shift::Shr, 64, dst, a, amount);
                let sign = self.repeated(1 << (63 - amount));
                self.three(PXOR, dst, dst, sign);
                self.three(packed_sub(64), dst, dst, sign);
            }
            (_, 8) => {
                let kept = if op == Shift::Shl {
                    0xffu64 << amount
                } else {
                    0xff >> amount
                };
                let direction = if op == Shift::Shl {
                    Shift::Shl
                } else {
                    Shift::Shr
                };
                self.packed_shift(direction, 16, dst, a, amount);
                let kept = self.repeated(repeat(8, kept));
                self.three(PAND, dst, dst, kept);
                if op == Shift::Sar {
                    let sign = self.repeated(repeat(8, 0x80 >> amount));
                    self.three(PXOR, dst, dst, sign);
                    self.three(packed_sub(8), dst, dst, sign);
                }
            }
            _ => self.packed_shift(op, bits, dst, a, amount),
        }
    }

    pub(super) fn lane_shift(&mut self, op: Shift, bits: u32, dst: Simd, a: Simd, b: Simd) {
        match bits {
            8 => return self.shift_bytes(op, dst, a, b),
            16 => return self.shift_halfwords(op, dst, a, b),
            _ => {}
        }
        let width = self.repeated(repeat(bits, u64::from(bits) - 1));
        self.three(PAND, 4, b, width);
        if op != Shift::Sar || bits == 32 {
            self.three(variable_shift(op, bits), dst, a, Rm::Reg(4));
            return;
        }
        // Shift the sign bit with the value and extend it.
        let sign = self.repeated(1 << 63);
        self.load_simd(5, sign, 16);
        let shift = variable_shift(Shift::Shr, 64);
        self.three(shift, 5, 5, Rm::Reg(4));
        self.three(shift, dst, a, Rm::Reg(4));
        self.three(PXOR, dst, dst, Rm::Reg(5));
        self.three(packed_sub(64), dst, dst, Rm::Reg(5));
    }

    /// Shift by 4, 2 and 1 where the amount has that bit.
    fn shift_bytes(&mut self, op: Shift, dst: Simd, a: Simd, b: Simd) {
        // PBLENDVB takes the second operand where the highest bit is set.
        const SELECTOR: u8 = 4 << 4;
        self.packed_shift(Shift::Shl, 16, 4, b, 5);
        let mut value = a;
        for amount in [4, 2, 1] {
            self.lane_shift_immediate(op, 8, 5, value, amount);
            self.code.vex(PBLENDVB, dst, value, Rm::Reg(5), &[SELECTOR]);
            value = dst;
            if amount != 1 {
                // The next lower bit of the amount becomes the highest one.
                self.three(packed_add(8), 4, 4, Rm::Reg(4));
            }
        }
    }

    /// Shift the halfwords of each word separately as 32-bit values.
    fn shift_halfwords(&mut self, op: Shift, dst: Simd, a: Simd, b: Simd) {
        let shift = variable_shift(op, 32);
        let width = self.repeated(repeat(32, 15));
        let low_halves = self.repeated(repeat(32, 0xffff));
        self.three(PAND, 4, b, width);
        self.packed_shift(Shift::Shr, 32, 5, b, 16);
        self.three(PAND, 5, 5, width);
        match op {
            Shift::Shl => {
                self.three(shift, 4, a, Rm::Reg(4));
                // Bits of the low halfword must not reach the high one.
                let high_halves = self.repeated(repeat(32, 0xffff_0000));
                self.three(PAND, dst, a, high_halves);
                self.three(shift, dst, dst, Rm::Reg(5));
                self.code.vex(PBLENDW, dst, 4, Rm::Reg(dst), &[ODD_HALVES]);
            }
            Shift::Shr | Shift::Ror => {
                self.three(shift, 5, a, Rm::Reg(5));
                self.three(PAND, dst, a, low_halves);
                self.three(shift, dst, dst, Rm::Reg(4));
                self.code.vex(PBLENDW, dst, dst, Rm::Reg(5), &[ODD_HALVES]);
            }
            Shift::Sar => {
                self.three(shift, 5, a, Rm::Reg(5));
                self.packed_shift(Shift::Shl, 32, dst, a, 16);
                self.packed_shift(Shift::Sar, 32, dst, dst, 16);
                self.three(shift, dst, dst, Rm::Reg(4));
                self.code.vex(PBLENDW, dst, dst, Rm::Reg(5), &[ODD_HALVES]);
            }
        }
    }

    /// PMADDWD multiplies the even bytes, extended to halfwords, and adds pairs
    /// of products. The same follows for the odd bytes.
    pub(super) fn multiply_and_add_bytes(
        &mut self,
        [signed_a, signed_b]: [bool; 2],
        dst: Simd,
        a: Simd,
        b: Simd,
    ) {
        for odd in [false, true] {
            for (halves, bytes, signed) in [(4, a, signed_a), (5, b, signed_b)] {
                let extend = if signed { Shift::Sar } else { Shift::Shr };
                let mut source = bytes;
                if !odd {
                    self.packed_shift(Shift::Shl, 16, halves, bytes, 8);
                    source = halves;
                }
                self.packed_shift(extend, 16, halves, source, 8);
            }
            self.three(PMADDWD, 4, 4, Rm::Reg(5));
            self.three(packed_add(32), dst, dst, Rm::Reg(4));
        }
    }

    pub(super) fn widening_product(
        &mut self,
        bits: u32,
        signed: bool,
        high: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
    ) {
        if bits == 32 {
            let unpack = if high { PUNPCKHDQ } else { PUNPCKLDQ };
            self.three(unpack, 4, a, Rm::Reg(a));
            self.three(unpack, 5, b, Rm::Reg(b));
            let multiply = if signed { PMULDQ } else { PMULUDQ };
            self.three(multiply, dst, 4, Rm::Reg(5));
            return;
        }
        self.widen_lanes(bits, signed, high, 4, a);
        self.widen_lanes(bits, signed, high, 5, b);
        self.multiply_lanes(2 * bits, dst, 4, 5);
    }

    pub(super) fn widen_lanes(
        &mut self,
        bits: u32,
        signed: bool,
        high: bool,
        dst: Simd,
        src: Simd,
    ) {
        let opcode = match bits {
            8 => 0x20,
            16 => 0x23,
            _ => 0x25,
        };
        let opcode = if signed { opcode } else { opcode | 0x10 };
        let source = if high {
            self.upper_half(dst, src);
            dst
        } else {
            src
        };
        self.two(op(0x66, 2, opcode), dst, Rm::Reg(source));
    }

    pub(super) fn narrow_lanes(&mut self, bits: u32, dst: Simd, low: Simd, high: Simd) {
        if bits == 32 {
            // Words 0 and 2 of both sources.
            self.code
                .vex(op(0, 1, 0xc6), dst, low, Rm::Reg(high), &[0b10_00_10_00]);
            return;
        }
        // The packing instructions saturate, so clear the upper halves first.
        let (kept, pack) = if bits == 8 {
            (repeat(16, 0x00ff), PACKUSWB)
        } else {
            (repeat(32, 0xffff), PACKUSDW)
        };
        let kept = self.repeated(kept);
        self.three(PAND, 4, low, kept);
        self.three(PAND, 5, high, kept);
        self.three(pack, dst, 4, Rm::Reg(5));
    }

    pub(super) fn add_lanes(&mut self, bits: u32, dst: Simd, src: Simd) {
        self.upper_half(4, src);
        self.three(packed_add(bits), dst, src, Rm::Reg(4));
        match bits {
            8 => {
                // Sum of the low eight bytes.
                self.vzero(4);
                self.three(PSADBW, dst, dst, Rm::Reg(4));
            }
            16 | 32 => {
                self.packed_shift(Shift::Shr, 64, 4, dst, 32);
                self.three(packed_add(bits), dst, dst, Rm::Reg(4));
                if bits == 16 {
                    self.packed_shift(Shift::Shr, 32, 4, dst, 16);
                    self.three(packed_add(16), dst, dst, Rm::Reg(4));
                }
            }
            _ => {}
        }
    }

    pub(super) fn gather_mask(&mut self, bits: u32, dst: Gpr, src: Simd) {
        match bits {
            8 => self.two(PMOVMSKB, dst, Rm::Reg(src)),
            16 => {
                self.vzero(5);
                self.three(PACKSSWB, 4, src, Rm::Reg(5));
                self.two(PMOVMSKB, dst, Rm::Reg(4));
            }
            32 => self.two(MOVMSKPS, dst, Rm::Reg(src)),
            _ => self.two(MOVMSKPD, dst, Rm::Reg(src)),
        }
    }

    pub(super) fn spread_mask(&mut self, bits: u32, dst: Simd, src: Gpr) {
        // Test a distinct bit in every lane.
        let mut weights = [0u8; 16];
        let bytes = bits as usize / 8;
        for lane in 0..16 / bytes {
            let bit = if bits == 8 { lane % 8 } else { lane };
            weights[lane * bytes] = 1 << bit;
        }
        let weights = self.code.constant(&weights);
        self.fmov_from_gpr(false, 4, src);
        if bits == 8 {
            let bytes = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
            let spread = self.code.constant(&bytes);
            self.three(PSHUFB, 4, 4, spread);
        } else {
            self.splat_lane(bits, 4, 4);
        }
        self.three(PAND, 4, 4, weights);
        self.three(compare_equal(bits), dst, 4, weights);
    }

    /// `CMPPS` or `CMPPD`
    pub(super) fn compare_lanes(&mut self, size: Fsz, predicate: u8, dst: Simd, a: Simd, b: Simd) {
        self.code
            .vex(op(packed(size), 1, 0xc2), dst, a, Rm::Reg(b), &[predicate]);
    }

    /// Accept the magnitudes of [`Self::check_ordinary`].
    pub(super) fn check_ordinary_lanes(
        &mut self,
        size: Fsz,
        exact_small: bool,
        value: Simd,
        scratch: Simd,
        target: Label,
    ) {
        let words = if size == Fsz::D {
            self.shuffle_words(scratch, value, 0b11_11_01_01);
            scratch
        } else {
            value
        };
        self.check_ordinary_words(size, exact_small, words, scratch, target);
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
        if size == Fsz::D {
            // The upper halves of all four lanes.
            self.code
                .vex(SHUFPS, scratch, first, Rm::Reg(second), &[0b11_01_11_01]);
            self.check_ordinary_words(size, exact_small, scratch, scratch, target);
        } else {
            self.check_ordinary_words(size, exact_small, first, scratch, target);
            self.check_ordinary_words(size, exact_small, second, scratch, target);
        }
    }

    /// Compare binary16 or binary32 values or the upper halves of binary64
    /// values in the 16-bit or 32-bit lanes of `words`.
    fn check_ordinary_words(
        &mut self,
        size: Fsz,
        exact_small: bool,
        words: Simd,
        scratch: Simd,
        target: Label,
    ) {
        // The largest accepted and the largest rejected small magnitude.
        let (most, least) = match size {
            Fsz::D => (0x7fef_fffe, 0x0010_0000),
            Fsz::S => (0x7f7f_fffe, 0x0080_0000),
            Fsz::H => (0x7bfe, 0x0400),
        };
        let bits = size.bits().min(32);
        let (gather, all) = if size == Fsz::H {
            (PMOVMSKB, 0xffff)
        } else {
            (MOVMSKPS, 0xf)
        };
        let sign = 1 << (bits - 1);
        let magnitude = self.repeated(repeat(bits, sign - 1));
        self.three(PAND, scratch, words, magnitude);
        let most = self.repeated(repeat(bits, most));
        self.three(compare_greater(bits), 4, scratch, most);
        if exact_small {
            self.two(gather, A, Rm::Reg(4));
            self.cmp_imm(false, A, 0);
        } else {
            let least = self.repeated(repeat(bits, least));
            self.three(compare_greater(bits), 5, scratch, least);
            self.three(PANDN, 4, 4, Rm::Reg(5));
            self.two(gather, A, Rm::Reg(4));
            self.cmp_imm(false, A, all);
        }
        self.jump_if(Cc::Ne, target);
    }
}

const LEA_32: Op = basic(0x8d);
