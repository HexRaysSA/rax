//! Integer and bitwise Advanced SIMD operations.
//!
//! The operands move to XMM registers and the result back to the extension
//! registers. The upper half of a doubleword operand is zero, so that a
//! comparison that finds saturated elements finds none there.

use super::super::copies::registers;
use super::super::vector::{
    Constant, FloatUnary, Integer, Logic, Long, Permute, Shift, Unary, Vector,
};
use super::asm::{Arith, Cond, RAX, RCX, RDX, Reg, Rm, ShiftOp, mem};
use super::shift::RegisterShift;
use super::sse::{Packed, PackedShift};
use super::{Emitter, Strategy, crypto, product, state};
use crate::abi::aarch32::region::A32NativeState;

pub(super) const RESULT: Reg = 0;
pub(super) const FIRST: Reg = 1;
pub(super) const SECOND: Reg = 2;
/// The old value of the destination.
pub(super) const OLD: Reg = 3;
/// Free in every helper that does not say otherwise.
pub(super) const WORK: Reg = 4;
pub(super) const OTHER: Reg = 5;
/// Changed by the shift helpers alone.
pub(super) const MASK: Reg = 6;
pub(super) const SPARE: Reg = 7;

/// Instructions by the logarithm of the element size in bytes.
pub(super) const ADD: [Packed; 4] = [
    Packed::AddBytes,
    Packed::AddWords,
    Packed::AddDwords,
    Packed::AddQwords,
];
pub(super) const SUB: [Packed; 4] = [
    Packed::SubBytes,
    Packed::SubWords,
    Packed::SubDwords,
    Packed::SubQwords,
];
pub(super) const EQUAL: [Packed; 4] = [
    Packed::CompareEqualBytes,
    Packed::CompareEqualWords,
    Packed::CompareEqualDwords,
    Packed::CompareEqualQwords,
];
pub(super) const GREATER: [Packed; 3] = [
    Packed::CompareGreaterBytes,
    Packed::CompareGreaterWords,
    Packed::CompareGreaterDwords,
];
const MIN_SIGNED: [Packed; 3] = [
    Packed::MinSignedBytes,
    Packed::MinSignedWords,
    Packed::MinSignedDwords,
];
const MAX_SIGNED: [Packed; 3] = [
    Packed::MaxSignedBytes,
    Packed::MaxSignedWords,
    Packed::MaxSignedDwords,
];
const MIN_UNSIGNED: [Packed; 3] = [
    Packed::MinUnsignedBytes,
    Packed::MinUnsignedWords,
    Packed::MinUnsignedDwords,
];
const MAX_UNSIGNED: [Packed; 3] = [
    Packed::MaxUnsignedBytes,
    Packed::MaxUnsignedWords,
    Packed::MaxUnsignedDwords,
];
const ABSOLUTE: [Packed; 3] = [
    Packed::AbsoluteBytes,
    Packed::AbsoluteWords,
    Packed::AbsoluteDwords,
];
const SIGN_EXTEND: [Packed; 3] = [
    Packed::SignExtendBytes,
    Packed::SignExtendWords,
    Packed::SignExtendDwords,
];
const ZERO_EXTEND: [Packed; 3] = [
    Packed::ZeroExtendBytes,
    Packed::ZeroExtendWords,
    Packed::ZeroExtendDwords,
];
pub(super) const UNPACK_LOW: [Packed; 3] = [
    Packed::UnpackLowBytes,
    Packed::UnpackLowWords,
    Packed::UnpackLowDwords,
];
pub(super) const UNPACK_HIGH: [Packed; 3] = [
    Packed::UnpackHighBytes,
    Packed::UnpackHighWords,
    Packed::UnpackHighDwords,
];

/// The entry for an element size of `1 << size` bytes.
pub(super) fn sized<const N: usize>(table: [Packed; N], size: u8) -> Packed {
    table[usize::from(size)]
}

/// A doubleword of equal elements.
pub(super) fn repeat(size: u8, value: u64) -> u64 {
    let bits = 8 << size;
    (0..64)
        .step_by(bits)
        .fold(0, |word, position| word | (value & ones(size)) << position)
}

/// An element with all bits set.
pub(super) fn ones(size: u8) -> u64 {
    u64::MAX >> (64 - (8 << size))
}

/// How a narrowing operation saturates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Narrowing {
    Signed,
    Unsigned,
    SignedToUnsigned,
}

/// The element size that the immediate of a shift encodes.
fn shift_size(immediate: u8) -> u8 {
    immediate.ilog2() as u8 - 3
}

impl Emitter {
    /// The strategy for an operation other than floating-point arithmetic.
    pub(super) fn vector_strategy(&self, vector: &Vector) -> Strategy {
        let is_native = match *vector {
            Vector::Logic { .. }
            | Vector::Extract { .. }
            | Vector::Table { .. }
            | Vector::Duplicate { .. }
            | Vector::Constant { .. }
            | Vector::Permute { .. } => true,
            Vector::Integer { op, size, quad, .. } => match op {
                Integer::Add
                | Integer::Sub
                | Integer::Sqadd
                | Integer::Uqadd
                | Integer::Sqsub
                | Integer::Uqsub => true,
                Integer::Sshl
                | Integer::Ushl
                | Integer::Sqshl
                | Integer::Uqshl
                | Integer::Srshl
                | Integer::Urshl
                | Integer::Sqrshl
                | Integer::Uqrshl => self.features.avx2,
                Integer::Pmul => size == 0,
                Integer::Smaxp
                | Integer::Umaxp
                | Integer::Sminp
                | Integer::Uminp
                | Integer::Addp => size < 3 && !quad,
                Integer::Sqdmulh | Integer::Sqrdmulh => size == 1 || size == 2,
                _ => size < 3,
            },
            Vector::Unary { op, size, .. } => match op {
                Unary::Cnt | Unary::Not => size == 0,
                Unary::Rev64 | Unary::Rev32 | Unary::Rev16 | Unary::Xtn => true,
                _ => size < 3,
            },
            Vector::FloatUnary { op, .. } => matches!(
                op,
                FloatUnary::Fabs | FloatUnary::Fneg | FloatUnary::Urecpe | FloatUnary::Ursqrte
            ),
            Vector::Long { op, size, .. } => match op {
                Long::Sqdmull | Long::Sqdmlal | Long::Sqdmlsl => size == 1 || size == 2,
                Long::Pmull => size == 0,
                _ => true,
            },
            Vector::Shift { .. } => true,
            Vector::Crypto { op, .. } => crypto::is_supported(op, &self.features),
            Vector::RoundingAccumulate { .. } => true,
            Vector::Product { op, .. } => product::is_integer(op),
            _ => false,
        };
        if is_native {
            Strategy::Inline
        } else {
            Strategy::Helper
        }
    }

    /// Emits an operation that is not left to the runtime.
    pub(super) fn vector(&mut self, vector: &Vector) {
        match *vector {
            Vector::Logic { op, quad, d, n, m } => {
                self.load_vector(FIRST, n, quad);
                self.load_vector(SECOND, m, quad);
                self.logic(op, d, quad);
                self.store_vector(d, RESULT, quad);
            }
            Vector::Integer {
                op,
                size,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                self.load_vector(FIRST, n, quad);
                self.load_operand(SECOND, m, size, quad, lane);
                self.integer(op, size);
                match op {
                    Integer::Saba | Integer::Uaba | Integer::Mla => {
                        self.load_vector(OLD, d, quad);
                        self.asm.packed(sized(ADD, size), RESULT, OLD);
                    }
                    Integer::Mls => {
                        self.asm.mov_xmm(WORK, RESULT);
                        self.load_vector(RESULT, d, quad);
                        self.asm.packed(sized(SUB, size), RESULT, WORK);
                    }
                    _ => {}
                }
                self.store_vector(d, RESULT, quad);
            }
            Vector::Unary {
                op,
                size,
                quad,
                d,
                m,
            } => {
                self.load_vector(FIRST, m, quad || op.narrows());
                self.unary_integer(op, size);
                if op.accumulates() {
                    self.load_vector(OLD, d, quad);
                    self.asm.packed(sized(ADD, size + 1), RESULT, OLD);
                }
                let quad = quad && !op.narrows() || op == Unary::Shll;
                self.store_vector(d, RESULT, quad);
            }
            Vector::FloatUnary {
                op,
                size,
                quad,
                d,
                m,
            } => {
                self.load_vector(FIRST, m, quad);
                let sign = 1 << ((8 << size) - 1);
                match op {
                    FloatUnary::Fabs => {
                        self.constant(RESULT, repeat(size, !sign));
                        self.asm.packed(Packed::And, RESULT, FIRST);
                    }
                    FloatUnary::Fneg => {
                        self.constant(RESULT, repeat(size, sign));
                        self.asm.packed(Packed::Xor, RESULT, FIRST);
                    }
                    _ => self.estimate_fractions(op, quad),
                }
                self.store_vector(d, RESULT, quad);
            }
            Vector::Long {
                op,
                size,
                d,
                n,
                m,
                lane,
            } => {
                self.load_vector(FIRST, n, op.is_wide() || op.narrows());
                if op.narrows() {
                    self.load_vector(SECOND, m, true);
                } else {
                    self.load_operand(SECOND, m, size, false, lane);
                }
                if op.accumulates() {
                    self.load_vector(OLD, d, true);
                }
                self.long(op, size);
                self.store_vector(d, RESULT, !op.narrows());
            }
            Vector::Shift {
                op,
                immediate,
                quad,
                d,
                m,
            } => {
                self.load_vector(FIRST, m, quad || op.narrows());
                if op.accumulates() {
                    self.load_vector(OLD, d, quad);
                }
                self.shift(op, immediate);
                let quad = quad && !op.narrows() || op.lengthens();
                self.store_vector(d, RESULT, quad);
            }
            Vector::Extract {
                byte,
                quad,
                d,
                n,
                m,
            } => {
                self.load_vector(FIRST, n, quad);
                self.load_vector(RESULT, m, quad);
                if quad {
                    self.asm.align_right(RESULT, FIRST, byte);
                } else {
                    self.asm.packed(Packed::UnpackLowQwords, FIRST, RESULT);
                    self.asm.packed_shift(PackedShift::RightBytes, FIRST, byte);
                    self.asm.mov_xmm(RESULT, FIRST);
                }
                self.store_vector(d, RESULT, quad);
            }
            Vector::Table {
                registers,
                keeps,
                d,
                n,
                m,
            } => {
                self.table(registers, n, m);
                if keeps {
                    // Take the old byte where the index is out of range.
                    self.load_vector(FIRST, m, false);
                    self.load_vector(OLD, d, false);
                    self.constant(WORK, repeat(0, u64::from(registers) * 8 - 1));
                    self.asm.packed(Packed::MinUnsignedBytes, WORK, FIRST);
                    self.asm.packed(Packed::CompareEqualBytes, WORK, FIRST);
                    self.asm.packed(Packed::AndNot, WORK, OLD);
                    self.asm.packed(Packed::Or, RESULT, WORK);
                }
                self.store_vector(d, RESULT, false);
            }
            Vector::Duplicate {
                size,
                lane,
                quad,
                d,
                m,
            } => {
                self.duplicate_lane(RESULT, m, size, lane);
                self.store_vector(d, RESULT, quad);
            }
            Vector::Constant { op, value, quad, d } => {
                self.constant(RESULT, value);
                let combine = match op {
                    Constant::Move => None,
                    Constant::Or => Some(Packed::Or),
                    Constant::And => Some(Packed::And),
                };
                if let Some(combine) = combine {
                    self.load_vector(FIRST, d, quad);
                    self.asm.packed(combine, RESULT, FIRST);
                }
                self.store_vector(d, RESULT, quad);
            }
            Vector::Permute {
                op,
                size,
                quad,
                d,
                m,
            } => self.permute(op, size, quad, d, m),
            Vector::Crypto { op, d, n, m } => self.crypto(op, d, n, m),
            Vector::RoundingAccumulate {
                subtract,
                size,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                self.load_vector(FIRST, n, quad);
                self.load_operand(SECOND, m, size, quad, lane);
                self.load_vector(OLD, d, quad);
                self.rounding_accumulate(subtract, size);
                self.store_vector(d, RESULT, quad);
            }
            Vector::Product {
                op,
                quad,
                d,
                n,
                m,
                lane,
            } => {
                self.load_vector(FIRST, n, quad);
                self.load_operand(SECOND, m, 2, quad, lane);
                self.load_vector(OLD, d, quad);
                self.byte_products(op);
                self.store_vector(d, RESULT, quad);
            }
            ref vector => unreachable!("{vector:?} has the strategy of a helper"),
        }
    }

    /// Loads a register. The upper half becomes zero for a doubleword.
    pub(super) fn load_vector(&mut self, xmm: Reg, register: u8, quad: bool) {
        self.load_view(xmm, registers(register, quad));
    }

    /// Stores a result, whose upper half has no meaning for a doubleword.
    pub(super) fn store_vector(&mut self, register: u8, xmm: Reg, quad: bool) {
        self.store_view(registers(register, quad), xmm, false);
    }

    /// Loads a register, or one of its elements to all elements. Uses RDX.
    pub(super) fn load_operand(
        &mut self,
        xmm: Reg,
        register: u8,
        size: u8,
        quad: bool,
        lane: Option<u8>,
    ) {
        let Some(lane) = lane else {
            self.load_vector(xmm, register, quad);
            return;
        };
        self.duplicate_lane(xmm, register, size, lane);
        if !quad {
            self.asm.movq_load(xmm, Rm::Reg(xmm));
        }
    }

    /// Copies an element of a doubleword to all elements. Uses RDX.
    fn duplicate_lane(&mut self, xmm: Reg, register: u8, size: u8, lane: u8) {
        if size == 2 {
            self.load_every_word(xmm, registers(register, false), lane);
            return;
        }
        let element = u32::from(register) * 8 + (u32::from(lane) << size);
        self.duplicate_element(xmm, mem(RCX, element), size);
    }

    /// Copies a doubleword to both halves of a register. Uses RAX.
    pub(super) fn constant(&mut self, xmm: Reg, value: u64) {
        if value as u32 == (value >> 32) as u32 {
            self.broadcast(xmm, value as u32);
        } else {
            self.asm.mov_imm_64(RAX, value);
            self.asm.movq_to_xmm(xmm, RAX);
            self.asm.packed(Packed::UnpackLowQwords, xmm, xmm);
        }
    }

    /// Inverts all bits. Uses [`MASK`].
    pub(super) fn invert_vector(&mut self, xmm: Reg) {
        self.asm.packed(Packed::CompareEqualDwords, MASK, MASK);
        self.asm.packed(Packed::Xor, xmm, MASK);
    }

    /// Sets FPSCR.QC if the registers differ. Changes `first`. Uses RAX and
    /// RDX.
    fn saturated_if_different(&mut self, first: Reg, second: Reg) {
        self.asm.packed(Packed::CompareEqualBytes, first, second);
        self.asm.byte_signs(first);
        self.asm.arith(Arith::Xor, RDX, Rm::Reg(RDX));
        self.asm.arith_imm(Arith::Cmp, Rm::Reg(RAX), 0xffff);
        self.set_cumulative_saturation();
    }

    /// Sets FPSCR.QC if a bit is set in the register. Uses RDX.
    pub(super) fn saturated_if_any(&mut self, mask: Reg) {
        self.asm.arith(Arith::Xor, RDX, Rm::Reg(RDX));
        self.asm.packed(Packed::Test, mask, mask);
        self.set_cumulative_saturation();
    }

    /// Sets FPSCR.QC if ZF is clear. RDX is zero.
    fn set_cumulative_saturation(&mut self) {
        const QC: u8 = 27;
        self.asm.setcc(Cond::NotEqual, Rm::Reg(RDX));
        self.asm.shift_imm(ShiftOp::Shl, Rm::Reg(RDX), QC);
        let raised = state(A32NativeState::FP_RAISED_OFFSET);
        self.asm.arith_store(Arith::Or, raised, RDX);
    }

    fn logic(&mut self, op: Logic, d: u8, quad: bool) {
        // The operand that ends up in RESULT is the second of AndNot.
        match op {
            Logic::And | Logic::Orr | Logic::Eor => {
                let operation = match op {
                    Logic::And => Packed::And,
                    Logic::Orr => Packed::Or,
                    _ => Packed::Xor,
                };
                self.asm.mov_xmm(RESULT, FIRST);
                self.asm.packed(operation, RESULT, SECOND);
            }
            Logic::Bic => {
                self.asm.mov_xmm(RESULT, SECOND);
                self.asm.packed(Packed::AndNot, RESULT, FIRST);
            }
            Logic::Orn => {
                self.asm.mov_xmm(RESULT, SECOND);
                self.invert_vector(RESULT);
                self.asm.packed(Packed::Or, RESULT, FIRST);
            }
            Logic::Bsl => {
                // m ^ (d & (n ^ m))
                self.load_vector(RESULT, d, quad);
                self.asm.packed(Packed::Xor, FIRST, SECOND);
                self.asm.packed(Packed::And, RESULT, FIRST);
                self.asm.packed(Packed::Xor, RESULT, SECOND);
            }
            Logic::Bit | Logic::Bif => {
                // d ^ (mask & (n ^ d))
                self.load_vector(RESULT, d, quad);
                self.asm.packed(Packed::Xor, FIRST, RESULT);
                let select = if op == Logic::Bit {
                    Packed::And
                } else {
                    Packed::AndNot
                };
                self.asm.packed(select, SECOND, FIRST);
                self.asm.packed(Packed::Xor, RESULT, SECOND);
            }
        }
    }

    /// Operates on [`FIRST`] and [`SECOND`]. The accumulating forms leave the
    /// value to accumulate.
    fn integer(&mut self, op: Integer, size: u8) {
        match op {
            Integer::Add => self.combine(sized(ADD, size)),
            Integer::Sub => self.combine(sized(SUB, size)),
            Integer::Shadd | Integer::Uhadd => {
                // (n & m) + ((n ^ m) >> 1)
                self.halve_difference(size, op == Integer::Shadd);
                self.asm.packed(Packed::And, FIRST, SECOND);
                self.asm.packed(sized(ADD, size), RESULT, FIRST);
            }
            Integer::Shsub | Integer::Uhsub => {
                // ((n ^ m) >> 1) - (!n & m)
                self.halve_difference(size, op == Integer::Shsub);
                self.asm.packed(Packed::AndNot, FIRST, SECOND);
                self.asm.packed(sized(SUB, size), RESULT, FIRST);
            }
            Integer::Srhadd | Integer::Urhadd => {
                // (n | m) - ((n ^ m) >> 1)
                self.halve_difference(size, op == Integer::Srhadd);
                self.asm.packed(Packed::Or, FIRST, SECOND);
                self.asm.packed(sized(SUB, size), FIRST, RESULT);
                self.asm.mov_xmm(RESULT, FIRST);
            }
            Integer::Sqadd | Integer::Sqsub => {
                self.saturating_signed(size, op == Integer::Sqsub);
            }
            Integer::Uqadd | Integer::Uqsub if size == 3 => {
                self.saturating_quadwords(false, op == Integer::Uqsub);
            }
            Integer::Uqadd => {
                // The sum with the lesser of n and !m does not wrap.
                self.asm.mov_xmm(RESULT, SECOND);
                self.invert_vector(RESULT);
                self.asm.packed(sized(MIN_UNSIGNED, size), RESULT, FIRST);
                self.asm.packed(sized(ADD, size), SECOND, RESULT);
                self.saturated_if_different(RESULT, FIRST);
                self.asm.mov_xmm(RESULT, SECOND);
            }
            Integer::Uqsub => {
                self.combine(sized(MAX_UNSIGNED, size));
                self.saturated_if_different(FIRST, RESULT);
                self.asm.packed(sized(SUB, size), RESULT, SECOND);
            }
            Integer::Cmeq => self.combine(sized(EQUAL, size)),
            Integer::Cmgt => self.combine(sized(GREATER, size)),
            Integer::Cmge | Integer::Cmhs => {
                let table = if op == Integer::Cmge {
                    MAX_SIGNED
                } else {
                    MAX_UNSIGNED
                };
                self.combine(sized(table, size));
                self.asm.packed(sized(EQUAL, size), RESULT, FIRST);
            }
            Integer::Cmhi => {
                // n > m unless m is the greater or equal one.
                self.combine(sized(MAX_UNSIGNED, size));
                self.asm.packed(sized(EQUAL, size), RESULT, SECOND);
                self.invert_vector(RESULT);
            }
            Integer::Cmtst => {
                self.combine(Packed::And);
                self.asm.packed(Packed::Xor, WORK, WORK);
                self.asm.packed(sized(EQUAL, size), RESULT, WORK);
                self.invert_vector(RESULT);
            }
            Integer::Smax => self.combine(sized(MAX_SIGNED, size)),
            Integer::Umax => self.combine(sized(MAX_UNSIGNED, size)),
            Integer::Smin => self.combine(sized(MIN_SIGNED, size)),
            Integer::Umin => self.combine(sized(MIN_UNSIGNED, size)),
            Integer::Sabd | Integer::Saba => self.difference(size, true),
            Integer::Uabd | Integer::Uaba => self.difference(size, false),
            Integer::Mul | Integer::Mla | Integer::Mls => self.multiply_low(size),
            Integer::Smaxp | Integer::Umaxp | Integer::Sminp | Integer::Uminp | Integer::Addp => {
                self.asm.packed(Packed::UnpackLowQwords, FIRST, SECOND);
                self.asm.mov_xmm(SECOND, FIRST);
                self.separate(size, FIRST, SECOND);
                let table = match op {
                    Integer::Smaxp => MAX_SIGNED,
                    Integer::Umaxp => MAX_UNSIGNED,
                    Integer::Sminp => MIN_SIGNED,
                    Integer::Uminp => MIN_UNSIGNED,
                    _ => [ADD[0], ADD[1], ADD[2]],
                };
                self.combine(sized(table, size));
            }
            Integer::Sqdmulh | Integer::Sqrdmulh => {
                self.multiply_high(size, op == Integer::Sqrdmulh);
            }
            Integer::Pmul => self.polynomial_products(size),
            Integer::Sshl
            | Integer::Ushl
            | Integer::Srshl
            | Integer::Urshl
            | Integer::Sqshl
            | Integer::Uqshl
            | Integer::Sqrshl
            | Integer::Uqrshl => self.shift_elements(RegisterShift::new(op), size),
        }
    }

    /// Writes `FIRST op SECOND` to [`RESULT`].
    pub(super) fn combine(&mut self, op: Packed) {
        self.asm.mov_xmm(RESULT, FIRST);
        self.asm.packed(op, RESULT, SECOND);
    }

    /// Half of the bits in which the operands differ.
    fn halve_difference(&mut self, size: u8, signed: bool) {
        self.combine(Packed::Xor);
        self.shift_right(RESULT, size, 1, signed);
    }

    /// The magnitude of the difference.
    fn difference(&mut self, size: u8, signed: bool) {
        let (max, min) = if signed {
            (MAX_SIGNED, MIN_SIGNED)
        } else {
            (MAX_UNSIGNED, MIN_UNSIGNED)
        };
        self.combine(sized(max, size));
        self.asm.packed(sized(min, size), FIRST, SECOND);
        self.asm.packed(sized(SUB, size), RESULT, FIRST);
    }

    /// A sum or difference that saturates. Keeps the operands.
    fn saturating_signed(&mut self, size: u8, subtract: bool) {
        if size == 3 {
            self.saturating_quadwords(true, subtract);
            return;
        }
        let table = if subtract { SUB } else { ADD };
        let saturating = match (size, subtract) {
            (0, false) => Some(Packed::AddSignedSaturateBytes),
            (0, true) => Some(Packed::SubSignedSaturateBytes),
            (1, false) => Some(Packed::AddSignedSaturateWords),
            (1, true) => Some(Packed::SubSignedSaturateWords),
            _ => None,
        };
        self.asm.mov_xmm(WORK, FIRST);
        self.asm.packed(sized(table, size), WORK, SECOND);
        if let Some(saturating) = saturating {
            self.combine(saturating);
            self.saturated_if_different(WORK, RESULT);
            return;
        }
        // The result overflowed if its sign differs from that of the first
        // operand, and that from the sign of the difference or sum of both.
        self.asm.mov_xmm(RESULT, FIRST);
        self.asm.packed(Packed::Xor, RESULT, WORK);
        self.asm.mov_xmm(OTHER, SECOND);
        self.asm
            .packed(Packed::Xor, OTHER, if subtract { FIRST } else { WORK });
        self.asm.packed(Packed::And, RESULT, OTHER);
        self.asm
            .packed_shift(PackedShift::RightSignedDwords, RESULT, 31);
        self.saturated_if_any(RESULT);
        // The limit with the sign of the first operand.
        self.asm.mov_xmm(OTHER, FIRST);
        self.asm
            .packed_shift(PackedShift::RightSignedDwords, OTHER, 31);
        self.constant(MASK, repeat(2, 0x7fff_ffff));
        self.asm.packed(Packed::Xor, OTHER, MASK);
        self.asm.packed(Packed::And, OTHER, RESULT);
        self.asm.packed(Packed::AndNot, RESULT, WORK);
        self.asm.packed(Packed::Or, RESULT, OTHER);
    }

    /// The lower halves of the products.
    fn multiply_low(&mut self, size: u8) {
        match size {
            0 => {
                // The even bytes and the odd ones.
                self.combine(Packed::MultiplyLowWords);
                self.asm.packed_shift(PackedShift::LeftWords, RESULT, 8);
                self.asm.packed_shift(PackedShift::RightWords, RESULT, 8);
                self.asm.packed_shift(PackedShift::RightWords, FIRST, 8);
                self.asm.packed_shift(PackedShift::RightWords, SECOND, 8);
                self.asm.packed(Packed::MultiplyLowWords, FIRST, SECOND);
                self.asm.packed_shift(PackedShift::LeftWords, FIRST, 8);
                self.asm.packed(Packed::Or, RESULT, FIRST);
            }
            1 => self.combine(Packed::MultiplyLowWords),
            _ => self.combine(Packed::MultiplyLowDwords),
        }
    }

    /// The upper halves of the doubled products.
    fn multiply_high(&mut self, size: u8, round: bool) {
        if size == 1 {
            if round {
                self.combine(Packed::MultiplyHighRoundedWords);
            } else {
                self.asm.mov_xmm(WORK, FIRST);
                self.asm.packed(Packed::MultiplyLowWords, WORK, SECOND);
                self.asm.packed_shift(PackedShift::RightWords, WORK, 15);
                self.combine(Packed::MultiplyHighSignedWords);
                self.asm.packed(Packed::AddWords, RESULT, RESULT);
                self.asm.packed(Packed::Or, RESULT, WORK);
            }
        } else {
            // The products of the even elements and of the odd ones.
            self.asm.mov_xmm(OTHER, FIRST);
            self.asm.packed(Packed::MultiplySignedDwords, OTHER, SECOND);
            self.asm.packed_shift(PackedShift::RightQwords, FIRST, 32);
            self.asm.packed_shift(PackedShift::RightQwords, SECOND, 32);
            self.combine(Packed::MultiplySignedDwords);
            for product in [OTHER, RESULT] {
                self.asm.packed(Packed::AddQwords, product, product);
            }
            if round {
                self.constant(WORK, 0x8000_0000);
                self.asm.packed(Packed::AddQwords, OTHER, WORK);
                self.asm.packed(Packed::AddQwords, RESULT, WORK);
            }
            self.asm.packed_shift(PackedShift::RightQwords, OTHER, 32);
            self.asm.blend_words(RESULT, OTHER, 0b0011_0011);
        }
        // Only the product of the least numbers with each other overflows,
        // to the least number.
        self.saturate_least(size);
    }

    /// Replaces the least number by the greatest and sets QC if there is one
    /// in [`RESULT`].
    fn saturate_least(&mut self, size: u8) {
        let least = 1 << ((8 << size) - 1);
        self.constant(WORK, repeat(size, least));
        self.asm.packed(sized(EQUAL, size), WORK, RESULT);
        self.asm.packed(Packed::Xor, RESULT, WORK);
        self.saturated_if_any(WORK);
    }

    /// Shifts each element right. Uses RAX and [`MASK`].
    pub(super) fn shift_right(&mut self, xmm: Reg, size: u8, distance: u8, signed: bool) {
        match (size, signed) {
            (0, false) => {
                self.asm
                    .packed_shift(PackedShift::RightWords, xmm, distance);
                self.constant(MASK, repeat(0, 0xff >> distance));
                self.asm.packed(Packed::And, xmm, MASK);
            }
            (1, false) => {
                self.asm
                    .packed_shift(PackedShift::RightWords, xmm, distance);
            }
            (1, true) => {
                self.asm
                    .packed_shift(PackedShift::RightSignedWords, xmm, distance);
            }
            (2, false) => {
                self.asm
                    .packed_shift(PackedShift::RightDwords, xmm, distance);
            }
            (2, true) => {
                self.asm
                    .packed_shift(PackedShift::RightSignedDwords, xmm, distance);
            }
            (_, false) => {
                self.asm
                    .packed_shift(PackedShift::RightQwords, xmm, distance);
            }
            (_, true) => {
                // Extend the sign bit from its position after the shift. A
                // shift by the whole element leaves copies of the sign, too.
                let bits = 8 << size;
                let distance = distance.min(bits - 1);
                self.shift_right(xmm, size, distance, false);
                self.constant(MASK, repeat(size, 1 << (bits - 1 - distance)));
                self.asm.packed(Packed::Xor, xmm, MASK);
                self.asm.packed(sized(SUB, size), xmm, MASK);
            }
        }
    }

    /// Shifts each element right and rounds to nearest, ties up. Uses RAX,
    /// [`SPARE`] and [`MASK`].
    fn shift_right_rounded(&mut self, xmm: Reg, size: u8, distance: u8, signed: bool) {
        // Add the last bit that is shifted out.
        self.asm.mov_xmm(SPARE, xmm);
        self.shift_right(xmm, size, distance, signed);
        self.shift_left(SPARE, size, (8 << size) - distance);
        self.shift_right(SPARE, size, (8 << size) - 1, false);
        self.asm.packed(sized(ADD, size), xmm, SPARE);
    }

    /// Shifts each element left. Uses RAX and [`MASK`].
    pub(super) fn shift_left(&mut self, xmm: Reg, size: u8, distance: u8) {
        match size {
            0 => {
                self.asm.packed_shift(PackedShift::LeftWords, xmm, distance);
                self.constant(MASK, repeat(0, 0xff << distance));
                self.asm.packed(Packed::And, xmm, MASK);
            }
            _ => {
                let shift = match size {
                    1 => PackedShift::LeftWords,
                    2 => PackedShift::LeftDwords,
                    _ => PackedShift::LeftQwords,
                };
                self.asm.packed_shift(shift, xmm, distance);
            }
        }
    }

    /// Packs the even elements of `even` followed by those of `odd` in
    /// `even`, and the odd elements of both in `odd`.
    pub(super) fn separate(&mut self, size: u8, even: Reg, odd: Reg) {
        if size == 2 {
            self.asm.mov_xmm(WORK, even);
            self.asm.shuffle_singles(even, odd, 0b10_00_10_00);
            self.asm.shuffle_singles(WORK, odd, 0b11_01_11_01);
            self.asm.mov_xmm(odd, WORK);
            return;
        }
        // Extend each kind to twice the size, so that packing cannot
        // saturate.
        let (left, right, pack) = if size == 0 {
            (
                PackedShift::LeftWords,
                PackedShift::RightWords,
                Packed::PackUnsignedWords,
            )
        } else {
            (
                PackedShift::LeftDwords,
                PackedShift::RightSignedDwords,
                Packed::PackSignedDwords,
            )
        };
        let bits = 8 << size;
        self.asm.mov_xmm(WORK, even);
        self.asm.mov_xmm(OTHER, odd);
        for xmm in [even, OTHER] {
            self.asm.packed_shift(left, xmm, bits);
            self.asm.packed_shift(right, xmm, bits);
        }
        self.asm.packed(pack, even, OTHER);
        self.asm.packed_shift(right, WORK, bits);
        self.asm.packed_shift(right, odd, bits);
        self.asm.packed(pack, WORK, odd);
        self.asm.mov_xmm(odd, WORK);
    }

    /// Operates on [`FIRST`]. The accumulating forms leave the value to
    /// accumulate.
    fn unary_integer(&mut self, op: Unary, size: u8) {
        match op {
            Unary::Rev64 | Unary::Rev32 | Unary::Rev16 => {
                self.reverse(op, size);
                self.asm.mov_xmm(RESULT, FIRST);
            }
            Unary::Saddlp | Unary::Uaddlp | Unary::Sadalp | Unary::Uadalp => {
                self.add_pairs(size, matches!(op, Unary::Saddlp | Unary::Sadalp));
            }
            Unary::Cls | Unary::Clz => self.count_leading(op, size),
            Unary::Cnt => self.count_bits(),
            Unary::Not => {
                self.asm.mov_xmm(RESULT, FIRST);
                self.invert_vector(RESULT);
            }
            Unary::Abs => self.asm.packed(sized(ABSOLUTE, size), RESULT, FIRST),
            Unary::Neg => {
                self.asm.packed(Packed::Xor, RESULT, RESULT);
                self.asm.packed(sized(SUB, size), RESULT, FIRST);
            }
            Unary::Sqabs | Unary::Sqneg => {
                // The host negates the least number to itself.
                if op == Unary::Sqabs {
                    self.asm.packed(sized(ABSOLUTE, size), RESULT, FIRST);
                    self.saturate_least(size);
                    return;
                }
                let least = 1 << ((8 << size) - 1);
                self.constant(WORK, repeat(size, least));
                self.asm.packed(sized(EQUAL, size), WORK, FIRST);
                self.asm.packed(Packed::Xor, RESULT, RESULT);
                self.asm.packed(sized(SUB, size), RESULT, FIRST);
                self.asm.packed(Packed::Xor, RESULT, WORK);
                self.saturated_if_any(WORK);
            }
            Unary::CmgtZero => {
                self.asm.packed(Packed::Xor, SECOND, SECOND);
                self.combine(sized(GREATER, size));
            }
            Unary::CmltZero => {
                self.asm.packed(Packed::Xor, RESULT, RESULT);
                self.asm.packed(sized(GREATER, size), RESULT, FIRST);
            }
            Unary::CmgeZero => {
                self.asm.packed(Packed::Xor, RESULT, RESULT);
                self.asm.packed(sized(GREATER, size), RESULT, FIRST);
                self.invert_vector(RESULT);
            }
            Unary::CmleZero => {
                self.asm.packed(Packed::Xor, SECOND, SECOND);
                self.combine(sized(GREATER, size));
                self.invert_vector(RESULT);
            }
            Unary::CmeqZero => {
                self.asm.packed(Packed::Xor, SECOND, SECOND);
                self.combine(sized(EQUAL, size));
            }
            Unary::Xtn => {
                self.asm.mov_xmm(RESULT, FIRST);
                self.narrow(size);
            }
            Unary::Sqxtn => {
                self.asm.mov_xmm(RESULT, FIRST);
                self.narrow_saturating(size, Narrowing::Signed);
            }
            Unary::Uqxtn => {
                self.asm.mov_xmm(RESULT, FIRST);
                self.narrow_saturating(size, Narrowing::Unsigned);
            }
            Unary::Sqxtun => {
                self.asm.mov_xmm(RESULT, FIRST);
                self.narrow_saturating(size, Narrowing::SignedToUnsigned);
            }
            Unary::Shll => {
                self.asm.packed(sized(ZERO_EXTEND, size), RESULT, FIRST);
                self.shift_left(RESULT, size + 1, 8 << size);
            }
        }
    }

    /// Reverses the elements of [`FIRST`] within the groups of a VREV.
    fn reverse(&mut self, op: Unary, size: u8) {
        let halfwords = match (op, size) {
            (Unary::Rev16, _) => return self.reverse_bytes(FIRST, 1),
            (Unary::Rev32, 0) => return self.reverse_bytes(FIRST, 2),
            (_, 0) => return self.reverse_bytes(FIRST, 3),
            (_, 2) => {
                self.asm.shuffle_words_32(FIRST, FIRST, 0b10_11_00_01);
                return;
            }
            (Unary::Rev32, _) => 0b10_11_00_01,
            _ => 0b00_01_10_11,
        };
        self.asm.shuffle_low_words(FIRST, FIRST, halfwords);
        self.asm.shuffle_high_words(FIRST, FIRST, halfwords);
    }

    /// Adds adjacent elements of [`FIRST`] to elements of twice the size.
    fn add_pairs(&mut self, size: u8, signed: bool) {
        let bits = 8 << size;
        // The odd elements, and the even ones after a shift to their place.
        self.asm.mov_xmm(RESULT, FIRST);
        self.shift_right(RESULT, size + 1, bits, signed);
        self.shift_left(FIRST, size + 1, bits);
        self.shift_right(FIRST, size + 1, bits, signed);
        self.asm.packed(sized(ADD, size + 1), RESULT, FIRST);
    }

    /// Packs the lower halves of the wide elements of [`RESULT`]. `size` is
    /// that of the halves.
    fn narrow(&mut self, size: u8) {
        match size {
            0 => {
                self.asm.packed_shift(PackedShift::LeftWords, RESULT, 8);
                self.asm.packed_shift(PackedShift::RightWords, RESULT, 8);
                self.asm.packed(Packed::PackUnsignedWords, RESULT, RESULT);
            }
            1 => {
                self.asm.packed_shift(PackedShift::LeftDwords, RESULT, 16);
                self.asm
                    .packed_shift(PackedShift::RightSignedDwords, RESULT, 16);
                self.asm.packed(Packed::PackSignedDwords, RESULT, RESULT);
            }
            _ => self.asm.shuffle_words_32(RESULT, RESULT, 0b10_00),
        }
    }

    /// Packs the wide elements of [`RESULT`] to `size` with saturation and
    /// sets QC.
    fn narrow_saturating(&mut self, size: u8, kind: Narrowing) {
        if size == 2 {
            self.narrow_saturating_quadwords(kind);
            return;
        }
        self.asm.mov_xmm(WORK, RESULT);
        if kind == Narrowing::Unsigned {
            // The host packs signed elements.
            self.constant(OTHER, repeat(size + 1, ones(size)));
            self.asm
                .packed(sized(MIN_UNSIGNED, size + 1), RESULT, OTHER);
        }
        let pack = match (size, kind) {
            (0, Narrowing::Signed) => Packed::PackSignedWords,
            (0, _) => Packed::PackUnsignedWords,
            (_, Narrowing::Signed) => Packed::PackSignedDwords,
            _ => Packed::PackUnsignedDwords,
        };
        self.asm.packed(pack, RESULT, RESULT);
        // A result that extends to the operand is exact.
        let extend = if kind == Narrowing::Signed {
            SIGN_EXTEND
        } else {
            ZERO_EXTEND
        };
        self.asm.packed(sized(extend, size), OTHER, RESULT);
        self.saturated_if_different(OTHER, WORK);
    }

    /// Operates on [`FIRST`], [`SECOND`] and [`OLD`].
    fn long(&mut self, op: Long, size: u8) {
        let wide = size + 1;
        match op {
            Long::Saddl
            | Long::Uaddl
            | Long::Ssubl
            | Long::Usubl
            | Long::Saddw
            | Long::Uaddw
            | Long::Ssubw
            | Long::Usubw => {
                let signed = matches!(op, Long::Saddl | Long::Ssubl | Long::Saddw | Long::Ssubw);
                let extend = if signed { SIGN_EXTEND } else { ZERO_EXTEND };
                let extend = sized(extend, size);
                if !op.is_wide() {
                    self.asm.packed(extend, FIRST, FIRST);
                }
                self.asm.packed(extend, SECOND, SECOND);
                let table = if matches!(op, Long::Saddl | Long::Uaddl | Long::Saddw | Long::Uaddw) {
                    ADD
                } else {
                    SUB
                };
                self.combine(sized(table, wide));
            }
            Long::Addhn | Long::Raddhn | Long::Subhn | Long::Rsubhn => {
                let table = if matches!(op, Long::Addhn | Long::Raddhn) {
                    ADD
                } else {
                    SUB
                };
                self.combine(sized(table, wide));
                if matches!(op, Long::Raddhn | Long::Rsubhn) {
                    self.constant(WORK, repeat(wide, 1 << ((8 << size) - 1)));
                    self.asm.packed(sized(ADD, wide), RESULT, WORK);
                }
                self.shift_right(RESULT, wide, 8 << size, false);
                self.narrow(size);
            }
            Long::Sabal | Long::Uabal | Long::Sabdl | Long::Uabdl => {
                self.difference(size, matches!(op, Long::Sabal | Long::Sabdl));
                self.asm.packed(sized(ZERO_EXTEND, size), RESULT, RESULT);
                if op.accumulates() {
                    self.asm.packed(sized(ADD, wide), RESULT, OLD);
                }
            }
            Long::Smull | Long::Umull | Long::Smlal | Long::Umlal | Long::Smlsl | Long::Umlsl => {
                let signed = matches!(op, Long::Smull | Long::Smlal | Long::Smlsl);
                self.multiply_long(size, signed);
                match op {
                    Long::Smlal | Long::Umlal => {
                        self.asm.packed(sized(ADD, wide), RESULT, OLD);
                    }
                    Long::Smlsl | Long::Umlsl => {
                        self.asm.packed(sized(SUB, wide), OLD, RESULT);
                        self.asm.mov_xmm(RESULT, OLD);
                    }
                    _ => {}
                }
            }
            Long::Sqdmull | Long::Sqdmlal | Long::Sqdmlsl => {
                self.multiply_long(size, true);
                self.asm.packed(sized(ADD, wide), RESULT, RESULT);
                // Only the product of the least numbers overflows.
                self.saturate_least(wide);
                if op != Long::Sqdmull {
                    self.asm.mov_xmm(FIRST, OLD);
                    self.asm.mov_xmm(SECOND, RESULT);
                    self.saturating_signed(wide, op == Long::Sqdmlsl);
                }
            }
            Long::Pmull => {
                self.asm.packed(Packed::ZeroExtendBytes, FIRST, FIRST);
                // The multiplier belongs to the upper bytes.
                self.asm.packed(Packed::ZeroExtendBytes, SECOND, SECOND);
                self.asm.packed_shift(PackedShift::LeftWords, SECOND, 8);
                self.polynomial_products(wide);
            }
        }
    }

    /// The products of the lower halves of [`FIRST`] and [`SECOND`].
    fn multiply_long(&mut self, size: u8, signed: bool) {
        match size {
            0 => {
                let extend = if signed {
                    Packed::SignExtendBytes
                } else {
                    Packed::ZeroExtendBytes
                };
                self.asm.packed(extend, FIRST, FIRST);
                self.asm.packed(extend, SECOND, SECOND);
                self.combine(Packed::MultiplyLowWords);
            }
            1 => {
                let high = if signed {
                    Packed::MultiplyHighSignedWords
                } else {
                    Packed::MultiplyHighUnsignedWords
                };
                self.combine(Packed::MultiplyLowWords);
                self.asm.packed(high, FIRST, SECOND);
                self.asm.packed(Packed::UnpackLowWords, RESULT, FIRST);
            }
            _ => {
                let multiply = if signed {
                    Packed::MultiplySignedDwords
                } else {
                    Packed::MultiplyUnsignedDwords
                };
                self.asm.packed(Packed::UnpackLowDwords, FIRST, FIRST);
                self.asm.packed(Packed::UnpackLowDwords, SECOND, SECOND);
                self.combine(multiply);
            }
        }
    }

    /// Operates on [`FIRST`] and [`OLD`].
    fn shift(&mut self, op: Shift, immediate: u8) {
        let size = shift_size(immediate);
        let bits = 8 << size;
        let left = immediate - bits;
        let right = (2 * u16::from(bits) - u16::from(immediate)) as u8;
        self.asm.mov_xmm(RESULT, FIRST);
        match op {
            Shift::Sshr | Shift::Ssra => self.shift_right(RESULT, size, right, true),
            Shift::Ushr | Shift::Usra => self.shift_right(RESULT, size, right, false),
            Shift::Srshr | Shift::Srsra => self.shift_right_rounded(RESULT, size, right, true),
            Shift::Urshr | Shift::Ursra => self.shift_right_rounded(RESULT, size, right, false),
            Shift::Sri => {
                self.shift_right(RESULT, size, right, false);
                // The upper `right` bits keep the old value.
                let kept = ones(size) & !ones(size).checked_shr(u32::from(right)).unwrap_or(0);
                self.insert(size, kept);
            }
            Shift::Shl => self.shift_left(RESULT, size, left),
            Shift::Sli => {
                self.shift_left(RESULT, size, left);
                self.insert(size, (1 << left) - 1);
            }
            Shift::Uqshl => self.shift_left_saturating(size, left),
            Shift::Sqshlu => {
                // A negative number saturates to zero.
                self.asm.mov_xmm(SECOND, FIRST);
                self.shift_right(SECOND, size, bits - 1, true);
                self.saturated_if_any(SECOND);
                self.asm.packed(Packed::AndNot, SECOND, FIRST);
                self.asm.mov_xmm(RESULT, SECOND);
                self.shift_left_saturating(size, left);
            }
            Shift::Sqshl => {
                self.shift_left(RESULT, size, left);
                // The elements that do not shift back to their value.
                self.asm.mov_xmm(SECOND, RESULT);
                self.shift_right(SECOND, size, left, true);
                self.asm.packed(sized(EQUAL, size), SECOND, FIRST);
                self.invert_vector(SECOND);
                self.saturated_if_any(SECOND);
                self.shift_right(FIRST, size, bits - 1, true);
                self.constant(WORK, repeat(size, ones(size) >> 1));
                self.asm.packed(Packed::Xor, FIRST, WORK);
                self.asm.packed(Packed::And, FIRST, SECOND);
                self.asm.packed(Packed::AndNot, SECOND, RESULT);
                self.asm.packed(Packed::Or, FIRST, SECOND);
                self.asm.mov_xmm(RESULT, FIRST);
            }
            Shift::Shrn => {
                self.shift_right(RESULT, size + 1, right, false);
                self.narrow(size);
            }
            Shift::Rshrn => {
                self.shift_right_rounded(RESULT, size + 1, right, false);
                self.narrow(size);
            }
            Shift::Sqshrn | Shift::Sqshrun => {
                self.shift_right(RESULT, size + 1, right, true);
                self.narrow_shifted(op, size);
            }
            Shift::Sqrshrn | Shift::Sqrshrun => {
                self.shift_right_rounded(RESULT, size + 1, right, true);
                self.narrow_shifted(op, size);
            }
            Shift::Uqshrn => {
                self.shift_right(RESULT, size + 1, right, false);
                self.narrow_shifted(op, size);
            }
            Shift::Uqrshrn => {
                self.shift_right_rounded(RESULT, size + 1, right, false);
                self.narrow_shifted(op, size);
            }
            Shift::Sshll | Shift::Ushll => {
                let extend = if op == Shift::Sshll {
                    SIGN_EXTEND
                } else {
                    ZERO_EXTEND
                };
                self.asm.packed(sized(extend, size), RESULT, FIRST);
                self.shift_left(RESULT, size + 1, left);
            }
            Shift::Scvtf | Shift::Ucvtf | Shift::Fcvtzs | Shift::Fcvtzu => {
                unreachable!("{op:?} is a floating-point operation")
            }
        }
        if matches!(op, Shift::Ssra | Shift::Usra | Shift::Srsra | Shift::Ursra) {
            self.asm.packed(sized(ADD, size), RESULT, OLD);
        }
    }

    /// Takes the bits of each element that are set in `kept` from [`OLD`].
    /// They are zero in [`RESULT`].
    fn insert(&mut self, size: u8, kept: u64) {
        self.constant(WORK, repeat(size, kept));
        self.asm.packed(Packed::And, WORK, OLD);
        self.asm.packed(Packed::Or, RESULT, WORK);
    }

    /// Shifts the unsigned elements of [`RESULT`] left. An element that
    /// loses a bit becomes the greatest number and sets QC.
    fn shift_left_saturating(&mut self, size: u8, distance: u8) {
        if size == 3 {
            self.shift_quadwords_left_saturating(distance);
            return;
        }
        self.constant(WORK, repeat(size, ones(size) >> distance));
        self.asm.packed(sized(MIN_UNSIGNED, size), WORK, RESULT);
        self.asm.packed(sized(EQUAL, size), WORK, RESULT);
        self.invert_vector(WORK);
        self.shift_left(RESULT, size, distance);
        self.asm.packed(Packed::Or, RESULT, WORK);
        self.saturated_if_any(WORK);
    }

    fn narrow_shifted(&mut self, op: Shift, size: u8) {
        let kind = match op {
            Shift::Sqshrn | Shift::Sqrshrn => Narrowing::Signed,
            Shift::Uqshrn | Shift::Uqrshrn => Narrowing::Unsigned,
            _ => Narrowing::SignedToUnsigned,
        };
        self.narrow_saturating(size, kind);
    }

    /// Looks the bytes of the D register `m` up in one to four registers
    /// from `n` on. An index out of range gives zero.
    fn table(&mut self, registers: u8, n: u8, m: u8) {
        self.load_vector(FIRST, m, false);
        // The host gives zero for an index with bit 7 set and otherwise uses
        // its low four bits.
        if registers == 1 {
            // An index of 8 or more gets bit 7. The others select from a
            // second copy of the register.
            self.load_vector(RESULT, n, false);
            self.asm.packed(Packed::UnpackLowQwords, RESULT, RESULT);
            self.constant(WORK, repeat(0, 0x78));
            self.asm
                .packed(Packed::AddUnsignedSaturateBytes, FIRST, WORK);
            self.asm.packed(Packed::ShuffleBytes, RESULT, FIRST);
            return;
        }
        self.load_vector(RESULT, n, true);
        self.constant(WORK, repeat(0, 0x70));
        if registers > 2 {
            // Indices from 16 on select from the other registers. The
            // smaller ones wrap to large numbers.
            self.load_vector(SECOND, n + 2, registers == 4);
            self.asm.mov_xmm(OTHER, FIRST);
            self.constant(MASK, repeat(0, 0x10));
            self.asm.packed(Packed::SubBytes, OTHER, MASK);
            self.asm
                .packed(Packed::AddUnsignedSaturateBytes, OTHER, WORK);
            self.asm.packed(Packed::ShuffleBytes, SECOND, OTHER);
        }
        self.asm
            .packed(Packed::AddUnsignedSaturateBytes, FIRST, WORK);
        self.asm.packed(Packed::ShuffleBytes, RESULT, FIRST);
        if registers > 2 {
            self.asm.packed(Packed::Or, RESULT, SECOND);
        }
    }

    fn permute(&mut self, op: Permute, size: u8, quad: bool, d: u8, m: u8) {
        self.load_vector(FIRST, d, quad);
        self.load_vector(SECOND, m, quad);
        match op {
            Permute::Swap => {
                self.store_vector(d, SECOND, quad);
                self.store_vector(m, FIRST, quad);
            }
            Permute::Transpose => {
                self.transpose(size);
                self.store_vector(d, RESULT, quad);
                self.store_vector(m, SECOND, quad);
            }
            Permute::Unzip => {
                if !quad {
                    // Work on one quadword of both.
                    self.asm.packed(Packed::UnpackLowQwords, FIRST, SECOND);
                    self.asm.mov_xmm(SECOND, FIRST);
                }
                self.separate(size, FIRST, SECOND);
                self.store_vector(d, FIRST, quad);
                self.store_vector(m, SECOND, quad);
            }
            Permute::Zip => {
                self.asm.mov_xmm(RESULT, FIRST);
                self.asm.packed(sized(UNPACK_LOW, size), RESULT, SECOND);
                if quad {
                    self.asm.packed(sized(UNPACK_HIGH, size), FIRST, SECOND);
                    self.store_vector(d, RESULT, true);
                    self.store_vector(m, FIRST, true);
                } else {
                    self.asm.mov_xmm(SECOND, RESULT);
                    self.asm.packed_shift(PackedShift::RightBytes, SECOND, 8);
                    self.store_vector(d, RESULT, false);
                    self.store_vector(m, SECOND, false);
                }
            }
        }
    }

    /// Exchanges the odd elements of [`FIRST`] with the even ones of
    /// [`SECOND`]. The results are in [`RESULT`] and [`SECOND`].
    fn transpose(&mut self, size: u8) {
        let bits = 8 << size;
        // The even elements of the second register in odd places, and the
        // reverse.
        self.asm.mov_xmm(WORK, SECOND);
        self.shift_left(WORK, size + 1, bits);
        self.asm.mov_xmm(OTHER, FIRST);
        self.shift_right(OTHER, size + 1, bits, false);
        let odd = repeat(size + 1, ones(size) << bits);
        match size {
            0 => {
                self.constant(MASK, odd);
                self.asm.packed(Packed::And, SECOND, MASK);
                self.asm.packed(Packed::Or, SECOND, OTHER);
                self.asm.packed(Packed::AndNot, MASK, FIRST);
                self.asm.packed(Packed::Or, MASK, WORK);
                self.asm.mov_xmm(RESULT, MASK);
            }
            _ => {
                let odd_words = if size == 1 { 0b1010_1010 } else { 0b1100_1100 };
                self.asm.mov_xmm(RESULT, FIRST);
                self.asm.blend_words(RESULT, WORK, odd_words);
                self.asm.blend_words(SECOND, OTHER, !odd_words);
            }
        }
    }
}
