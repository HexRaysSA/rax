//! Shifts of vector elements.

use crate::ir::ops::{OpKind, X86SsePrefix, X86VecMap};
use crate::ir::types::{ShiftOp, SrcOperand, VLaneOp, VReg, VecElementType, VecWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;
use crate::lower::x86_64::older_hosts::steps::{Insn, insn};

use super::Aarch64X86_64Lowerer;
use super::asm::*;
use super::region::{Fused, constant_shift_fits};
use super::vector::{splat, vector_extent};
use super::vector_integer::add;

/// Direction and type of a shift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VectorShift {
    Left,
    /// To the right, filling with zeros or, if `signed`, with the sign.
    Right {
        signed: bool,
    },
}

/// A shift by signed counts in a register, to the right for the negative ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RegisterShift {
    pub(super) signed: bool,
    /// Add half a unit of the result before a shift to the right.
    pub(super) rounding: bool,
    /// Whether a shift to the left saturates.
    pub(super) saturating: bool,
}

/// Shifts of AVX2 by the counts in a register. A count that is too large gives
/// zero, or all copies of the sign.
const VPSRLV: u8 = 0x45;
const VPSRAVD: u8 = 0x46;
const VPSLLV: u8 = 0x47;

/// The instruction that shifts all elements by one number like `opcode`, which
/// is an instruction of AVX2, shifts each of them.
fn common_shift(opcode: u8, double: bool) -> Sse {
    match (opcode, double) {
        (VPSLLV, false) => PSLLD,
        (VPSLLV, true) => PSLLQ,
        (VPSRLV, false) => PSRLD,
        (VPSRLV, true) => PSRLQ,
        _ => {
            debug_assert!(opcode == VPSRAVD && !double);
            PSRAD
        }
    }
}

impl Aarch64X86_64Lowerer {
    pub(super) fn lower_vector_shift(&mut self, kind: &OpKind) -> Result<bool, LowerError> {
        match kind {
            OpKind::VShift {
                dst,
                src,
                amount: SrcOperand::Imm(amount) | SrcOperand::Imm64(amount),
                shift,
                elem,
                lanes,
            } => self.lower_shift_immediate(*dst, *src, *amount, *shift, *elem, *lanes, false),
            OpKind::VShiftAcc {
                dst,
                src,
                amount: SrcOperand::Imm(amount) | SrcOperand::Imm64(amount),
                shift,
                elem,
                lanes,
            } => self.lower_shift_immediate(*dst, *src, *amount, *shift, *elem, *lanes, true),
            OpKind::VLane {
                dst,
                src1,
                src2,
                elem,
                lanes,
                op: op @ (VLaneOp::ShiftSigned8 | VLaneOp::ShiftSigned8Rnd),
                signed,
                set_ovf: false,
            } => {
                let rounding = *op == VLaneOp::ShiftSigned8Rnd;
                if let Some(Fused::Splat(count)) = self.fused_value(*src2) {
                    self.lower_shift_by_constant(
                        *dst, *src1, count, *elem, *lanes, *signed, rounding,
                    )
                } else {
                    self.lower_shift_by_register(
                        *dst,
                        [*src1, *src2],
                        *elem,
                        *lanes,
                        *signed,
                        rounding,
                    )
                }
            }
            _ => Ok(false),
        }
    }

    /// Shift each element of `register` by `amount`, which is less than the size
    /// of an element. Uses `X5`.
    pub(super) fn emit_shift_elements(
        &mut self,
        shift: VectorShift,
        register: PhysReg,
        elem: VecElementType,
        amount: u8,
    ) {
        if amount == 0 {
            return;
        }
        let bytes = elem.bytes();
        let direct = match (shift, bytes) {
            (VectorShift::Left, 2) => Some(PSLLW_IMM),
            (VectorShift::Left, 4) => Some(PSLLD_IMM),
            (VectorShift::Left, 8) => Some(PSLLQ_IMM),
            (VectorShift::Right { signed: false }, 2) => Some(PSRLW_IMM),
            (VectorShift::Right { signed: false }, 4) => Some(PSRLD_IMM),
            (VectorShift::Right { signed: false }, 8) => Some(PSRLQ_IMM),
            (VectorShift::Right { signed: true }, 2) => Some(PSRAW_IMM),
            (VectorShift::Right { signed: true }, 4) => Some(PSRAD_IMM),
            _ => None,
        };
        if let Some(direct) = direct {
            return self.vector_shift_imm(direct, register, amount);
        }
        // Bytes are shifted in halfwords, and the bits from the other byte are
        // cleared.
        let ones = if bytes == 1 { 0xFF } else { u64::MAX };
        let kept = match shift {
            VectorShift::Left => ones << amount & ones,
            VectorShift::Right { .. } => ones >> amount,
        };
        if bytes == 1 {
            let halfwords = if shift == VectorShift::Left {
                PSLLW_IMM
            } else {
                PSRLW_IMM
            };
            self.vector_shift_imm(halfwords, register, amount);
            self.load_constant(X5, splat(kept, bytes));
            self.sse(PAND, register, X5);
        } else {
            self.vector_shift_imm(PSRLQ_IMM, register, amount);
        }
        if shift == (VectorShift::Right { signed: true }) {
            // Extend from the position of the sign: (x ^ s) - s.
            let sign = (1u64 << (8 * bytes - 1)) >> amount;
            self.load_constant(X5, splat(sign, bytes));
            self.sse(PXOR, register, X5);
            self.sse(if bytes == 1 { PSUBB } else { PSUBQ }, register, X5);
        }
    }

    /// Shift the elements of `register` to the right by `amount`, from 1 up to
    /// the size of an element. `rounding` adds half a unit of the result first,
    /// without overflow. Uses `X4` and `X5`.
    pub(super) fn emit_shift_right(
        &mut self,
        register: PhysReg,
        elem: VecElementType,
        amount: u8,
        signed: bool,
        rounding: bool,
    ) {
        let bits = 8 * elem.bytes() as u8;
        if rounding {
            // The bit below the lowest one of the result.
            self.copy_vector(X4, register);
            self.emit_shift_elements(VectorShift::Right { signed: false }, X4, elem, amount - 1);
            self.load_constant(X5, splat(1, elem.bytes()));
            self.sse(PAND, X4, X5);
        }
        if amount < bits {
            self.emit_shift_elements(VectorShift::Right { signed }, register, elem, amount);
        } else if signed {
            self.emit_shift_elements(VectorShift::Right { signed }, register, elem, bits - 1);
        } else {
            self.zero_vector(register);
        }
        if rounding {
            self.sse(add(elem), register, X4);
        }
    }

    fn lower_shift_immediate(
        &mut self,
        dst: VReg,
        src: VReg,
        amount: i64,
        shift: ShiftOp,
        elem: VecElementType,
        lanes: u8,
        accumulate: bool,
    ) -> Result<bool, LowerError> {
        let Some(bytes) = vector_extent(elem, lanes) else {
            return Ok(false);
        };
        let shift = match shift {
            ShiftOp::Lsl => VectorShift::Left,
            ShiftOp::Lsr => VectorShift::Right { signed: false },
            ShiftOp::Asr => VectorShift::Right { signed: true },
            ShiftOp::Ror | ShiftOp::Rrx => return Ok(false),
        };
        // The count is taken modulo the size of an element.
        let amount = amount as u32 % (8 * elem.bytes());
        if accumulate && bytes != 16 && bytes != 8 {
            return Ok(false);
        }
        let source = self.read_vector(src, X0)?;
        self.copy_vector(X2, source);
        self.emit_shift_elements(shift, X2, elem, amount as u8);
        if !accumulate {
            self.write_extent(dst, X2, bytes)?;
            return Ok(true);
        }
        // Elements that the operation does not name keep their values.
        if bytes == 8 {
            self.sse(MOVQ, X2, X2);
        }
        let old = self.read_vector(dst, X0)?;
        self.vector_op(add(elem), X2, X2, old);
        self.write_vector(dst, X2)?;
        Ok(true)
    }

    /// Shift by a count that is the same for all elements: to the left, or to the
    /// right if it is negative.
    fn lower_shift_by_constant(
        &mut self,
        dst: VReg,
        src: VReg,
        count: i8,
        elem: VecElementType,
        lanes: u8,
        signed: bool,
        rounding: bool,
    ) -> Result<bool, LowerError> {
        let Some(bytes) = vector_extent(elem, lanes) else {
            return Ok(false);
        };
        debug_assert!(constant_shift_fits(count, elem));
        let amount = count.unsigned_abs();
        let source = self.read_vector(src, X0)?;
        self.copy_vector(X2, source);
        if count >= 0 {
            self.emit_shift_elements(VectorShift::Left, X2, elem, amount);
        } else {
            self.emit_shift_right(X2, elem, amount, signed, rounding);
        }
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    /// Emit an AVX2 shift, or a sequence with the same effect on a host without
    /// it.
    fn emit_variable_shift(
        &mut self,
        opcode: u8,
        double: bool,
        dst: PhysReg,
        src: PhysReg,
        counts: PhysReg,
    ) {
        if !self.host.avx2 && !self.host.sse42 {
            let shift = common_shift(opcode, double);
            return self.emit_sse2_element_shift(shift, double, dst, src, counts);
        }
        let shift = Insn {
            wide: double,
            ..insn(2, 1, opcode)
        };
        self.emit_modern(self.host.avx2, shift, [dst, src, counts], None);
    }

    fn lower_shift_by_register(
        &mut self,
        dst: VReg,
        [src, counts]: [VReg; 2],
        elem: VecElementType,
        lanes: u8,
        signed: bool,
        rounding: bool,
    ) -> Result<bool, LowerError> {
        let Some(bytes) = vector_extent(elem, lanes) else {
            return Ok(false);
        };
        let shift = RegisterShift {
            signed,
            rounding,
            saturating: false,
        };
        let source = self.read_vector(src, X0)?;
        let counts = self.read_vector(counts, X1)?;
        let slow = self.emit_shift_by_register(shift, source, counts, elem, bytes);
        debug_assert!(slow.is_empty());
        self.write_extent(dst, X2, bytes)?;
        Ok(true)
    }

    /// Set `X2` to the elements in the low `bytes` bytes of `source`, each
    /// shifted by the signed count in the low byte of the element of `counts`.
    /// Returns the jumps for results that saturate. Changes `X1` and `X3` to
    /// `X5`.
    pub(super) fn emit_shift_by_register(
        &mut self,
        shift: RegisterShift,
        source: PhysReg,
        counts: PhysReg,
        elem: VecElementType,
        bytes: usize,
    ) -> Vec<usize> {
        if elem.bytes() < 4 {
            return self.emit_narrow_shift_by_register(shift, source, counts, elem, bytes);
        }
        let double = elem.bytes() == 8;
        let RegisterShift {
            signed,
            rounding,
            saturating,
        } = shift;
        self.copy_vector(X1, counts);
        if double {
            // The count goes to the upper word, from there to the lower one, and
            // copies of its sign take its place.
            self.vector_shift_imm(PSLLQ_IMM, X1, 56);
            self.copy_vector(X3, X1);
            self.vector_shift_imm(PSRAD_IMM, X1, 24);
            self.vector_shift_imm(PSRLQ_IMM, X1, 32);
            self.vector_shift_imm(PSRAD_IMM, X3, 31);
            self.sse(POR, X1, X3);
        } else {
            self.vector_shift_imm(PSLLD_IMM, X1, 24);
            self.vector_shift_imm(PSRAD_IMM, X1, 24);
        }
        let mut slow = Vec::new();
        self.emit_variable_shift(VPSLLV, double, X4, source, X1);
        if saturating {
            // Shifting back gives the source, unless the count is negative.
            self.emit_variable_right(X2, X4, X1, double, signed, X3);
            self.sse(PXOR, X2, source);
            self.copy_vector(X3, X1);
            self.vector_shift_imm(PSRAD_IMM, X3, 31);
            if double {
                self.sse_imm(PSHUFD, X3, X3, 0b1111_0101);
            }
            self.sse(PANDN, X3, X2);
            slow.push(self.emit_jump_if_nonzero(X3, bytes));
        }
        if rounding {
            // Shift by one less, which is the complement of the count, and add the
            // lowest bit of that to its upper ones.
            let bits = 8 * elem.bytes() as u8;
            self.ones_vector(X3);
            self.sse(PXOR, X3, X1);
            self.emit_variable_right(X3, source, X3, double, signed, X2);
            self.copy_vector(X2, X3);
            let [left, right] = if double {
                [PSLLQ_IMM, PSRLQ_IMM]
            } else {
                [PSLLD_IMM, PSRLD_IMM]
            };
            self.vector_shift_imm(left, X2, bits - 1);
            self.vector_shift_imm(right, X2, bits - 1);
            self.emit_shift_elements(VectorShift::Right { signed }, X3, elem, 1);
            self.sse(add(elem), X3, X2);
        } else {
            self.zero_vector(X3);
            self.sse(if double { PSUBQ } else { PSUBD }, X3, X1);
            self.emit_variable_right(X3, source, X3, double, signed, X2);
        }
        self.emit_select_by_sign(double, X2, X4, X3, X1);
        slow
    }

    /// [`Self::emit_shift_by_register`] for bytes and halfwords, which are
    /// shifted in words.
    fn emit_narrow_shift_by_register(
        &mut self,
        shift: RegisterShift,
        source: PhysReg,
        counts: PhysReg,
        elem: VecElementType,
        bytes: usize,
    ) -> Vec<usize> {
        let RegisterShift {
            signed,
            rounding,
            saturating,
        } = shift;
        let size = elem.bytes() as usize;
        let bits = 8 * elem.bytes();
        let extend = match (size, signed) {
            (1, true) => PMOVSXBD,
            (1, false) => PMOVZXBD,
            (_, true) => PMOVSXWD,
            (_, false) => PMOVZXWD,
        };
        // Bytes of the elements that are shifted together.
        let step = 4 * size;
        let groups = bytes.div_ceil(step);
        let block = Self::frame_mem(self.call_block());
        let mut slow = Vec::new();
        for group in 0..groups {
            let position = if size == 1 {
                group as u8
            } else {
                // The low or the high two words.
                0b1110_0100 >> (4 * group)
            };
            self.sse_imm(PSHUFD, X2, source, position);
            self.sse(extend, X2, X2);
            self.sse_imm(PSHUFD, X3, counts, position);
            if size == 1 {
                self.sse(PMOVSXBD, X3, X3);
            } else {
                self.sse(PMOVZXWD, X3, X3);
                self.vector_shift_imm(PSLLD_IMM, X3, 24);
                self.vector_shift_imm(PSRAD_IMM, X3, 24);
            }
            if saturating {
                // A longer shift to the left also saturates everything but zero.
                self.load_constant(X4, splat(u64::from(bits), 4));
                self.sse(PMINSD, X3, X4);
            }
            self.emit_variable_shift(VPSLLV, false, X4, X2, X3);
            if rounding {
                self.ones_vector(X5);
                self.sse(PXOR, X5, X3);
                self.emit_variable_shift(VPSRAVD, false, X5, X2, X5);
                // Subtracting all ones adds 1.
                self.ones_vector(X2);
                self.sse(PSUBD, X5, X2);
                self.vector_shift_imm(PSRAD_IMM, X5, 1);
            } else {
                self.zero_vector(X5);
                self.sse(PSUBD, X5, X3);
                self.emit_variable_shift(VPSRAVD, false, X5, X2, X5);
            }
            self.emit_select_by_sign(false, X2, X4, X5, X3);
            if saturating {
                self.copy_vector(X4, X2);
                if signed {
                    self.vector_shift_imm(PSLLD_IMM, X4, 32 - bits as u8);
                    self.vector_shift_imm(PSRAD_IMM, X4, 32 - bits as u8);
                    self.sse(PXOR, X4, X2);
                } else {
                    self.vector_shift_imm(PSRLD_IMM, X4, bits as u8);
                }
                let used = (bytes - group * step).min(step) / size * 4;
                slow.push(self.emit_jump_if_nonzero(X4, used));
            }
            self.load_constant(X4, splat((1 << bits) - 1, 4));
            self.sse(PAND, X2, X4);
            if group + 1 < groups {
                self.store_vector128(block.offset(16 * group as i32), X2);
            }
        }
        match groups {
            1 => self.sse(PACKUSDW, X2, X2),
            2 => {
                self.load_vector128(X3, block);
                self.vector_op(PACKUSDW, X2, X3, X2);
            }
            _ => {
                self.load_vector128(X3, block.offset(32));
                self.vector_op(PACKUSDW, X2, X3, X2);
                self.load_vector128(X3, block);
                self.load_vector128(X4, block.offset(16));
                self.sse(PACKUSDW, X3, X4);
                self.vector_op(PACKUSWB, X2, X3, X2);
            }
        }
        if size == 1 && groups < 4 {
            self.sse(PACKUSWB, X2, X2);
        }
        slow
    }

    /// Shift each element of `source` to the right by an unsigned count, of which
    /// large ones give zero or all copies of the sign. `scratch` differs from
    /// `source` and `counts`. Uses `X5`.
    fn emit_variable_right(
        &mut self,
        dst: PhysReg,
        source: PhysReg,
        counts: PhysReg,
        double: bool,
        signed: bool,
        scratch: PhysReg,
    ) {
        if !double || !signed {
            let opcode = if signed { VPSRAVD } else { VPSRLV };
            return self.emit_variable_shift(opcode, double, dst, source, counts);
        }
        // AVX2 has no arithmetic shift of doublewords. The complement of a
        // negative number is not negative.
        self.zero_vector(scratch);
        self.sse(PCMPGTQ, scratch, source);
        self.vector_op(PXOR, X5, source, scratch);
        self.emit_variable_shift(VPSRLV, true, dst, X5, counts);
        self.sse(PXOR, dst, scratch);
    }

    /// Set each word or doubleword of `dst` to that of `negative` if the one of
    /// `selector` is negative, and to that of `other` if not. May change
    /// `negative` and `selector`, which are not `dst`.
    fn emit_select_by_sign(
        &mut self,
        double: bool,
        dst: PhysReg,
        other: PhysReg,
        negative: PhysReg,
        selector: PhysReg,
    ) {
        if !self.host.avx {
            self.vector_shift_imm(PSRAD_IMM, selector, 31);
            if double {
                self.sse_imm(PSHUFD, selector, selector, 0b1111_0101);
            }
            self.sse(PAND, negative, selector);
            self.sse(PANDN, selector, other);
            self.sse(POR, selector, negative);
            return self.copy_vector(dst, selector);
        }
        // VBLENDVPS and VBLENDVPD.
        let opcode = if double { 0x4B } else { 0x4A };
        self.asm().emit_vex_rrr_imm(
            X86VecMap::Map0F3A,
            X86SsePrefix::OpSize,
            VecWidth::V128,
            false,
            opcode,
            dst,
            other,
            negative,
            selector.encoding() << 4,
        );
    }

    /// Jump if a bit in the low `bytes` bytes of `register` is set. Clears the
    /// others.
    pub(super) fn emit_jump_if_nonzero(&mut self, register: PhysReg, bytes: usize) -> usize {
        if bytes < 16 {
            self.vector_shift_imm(PSLLDQ, register, 16 - bytes as u8);
        }
        if self.host.sse42 {
            self.sse(PTEST, register, register);
        } else {
            self.emit_sse2_bit_test(register);
        }
        self.emit_jcc_placeholder(X86Cond::Ne)
    }
}
