//! Vector operations that change the element width, and saturating arithmetic
//! that sets FPSR.QC.
//!
//! x86-64 saturates like AArch64 for bytes and halfwords. The code compares the
//! result with the exact one and sets QC out of line. For wider elements the
//! callback computes a result that saturates.
//!
//! All of this needs SSE4. A host without it uses the callback.

use crate::ir::ops::{
    ArmSimdLongKind, ArmSimdLongOp, ArmSimdNarrowKind, ArmSimdNarrowMode, ArmSimdNarrowOp,
    ArmSimdPart, ArmSimdSaturatingForm, ArmSimdSaturatingKind, ArmSimdSaturatingOp, OpKind,
};
use crate::ir::types::{DispSize, OpWidth, VReg, VecElementType, VecWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::*;
use super::vector::{splat, vector_call};
use super::vector_integer::{add, saturating, sign_bits, subtract};
use super::vector_shift::{RegisterShift, VectorShift};
use super::{A64_FPSR_OFFSET, ACC, Aarch64X86_64Lowerer, STATE};

/// FPSR.QC, the cumulative saturation bit.
const FPSR_QC: i64 = 1 << 27;

/// The element with twice the width.
pub(super) fn wide(elem: VecElementType) -> VecElementType {
    match elem.bytes() {
        1 => VecElementType::I16,
        2 => VecElementType::I32,
        _ => VecElementType::I64,
    }
}

/// How the products of a multiplication change the destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Accumulate {
    Replace,
    Add,
    Subtract,
}

impl Aarch64X86_64Lowerer {
    pub(super) fn lower_vector_resize(
        &mut self,
        guest_pc: u64,
        kind: &OpKind,
    ) -> Result<bool, LowerError> {
        if !self.host.sse42 {
            return Ok(false);
        }
        let slow = match kind {
            OpKind::ArmSimdSaturating(op) if op.shape_valid() => self.lower_saturating(op)?,
            OpKind::ArmSimdLong(op) if op.shape_valid() => Some(self.lower_long(op)?),
            OpKind::ArmSimdNarrow(op) if op.shape_valid() => Some(self.lower_narrow(op)?),
            _ => None,
        };
        let Some(slow) = slow else {
            return Ok(false);
        };
        let call = vector_call(kind)?;
        self.emit_cold_path(slow, move |s| s.emit_vector_helper(guest_pc, &call));
        Ok(true)
    }

    /// Jump if the low `bytes` bytes of the registers differ. Uses `X3` and
    /// `ACC`.
    fn emit_jump_if_differs(&mut self, first: PhysReg, second: PhysReg, bytes: usize) -> usize {
        self.vector_op(PCMPEQB, X3, first, second);
        let all = (1 << bytes) - 1;
        let mut e = self.asm();
        e.emit_sse_fp_to_int_rr(0x66, 0xD7, ACC, X3, OpWidth::W32); // PMOVMSKB
        if bytes != 16 {
            e.emit_and_ri(ACC, all, OpWidth::W32);
        }
        e.emit_cmp_ri(ACC, all, OpWidth::W32);
        self.emit_jcc_placeholder(X86Cond::Ne)
    }

    /// Jump if the sign of an element in the low `bytes` bytes is set. Uses
    /// `ACC`.
    pub(super) fn emit_jump_if_sign(
        &mut self,
        register: PhysReg,
        elem: VecElementType,
        bytes: usize,
    ) -> usize {
        let elements = bytes / elem.bytes() as usize;
        let mask = match elem.bytes() {
            // PMOVMSKB has two bits for each halfword.
            2 => 0xAAAA & ((1 << bytes) - 1),
            _ => (1 << elements) - 1,
        };
        let mut e = self.asm();
        match elem.bytes() {
            1 | 2 => e.emit_sse_fp_to_int_rr(0x66, 0xD7, ACC, register, OpWidth::W32),
            4 => e.emit_sse_mov_mask_rr(None, 0x50, ACC, register, false), // MOVMSKPS
            _ => e.emit_sse_mov_mask_rr(Some(0x66), 0x50, ACC, register, false), // MOVMSKPD
        }
        e.emit_test_ri(ACC, mask, OpWidth::W32);
        self.emit_jcc_placeholder(X86Cond::Ne)
    }

    /// Set FPSR.QC if the jump `saturated` is taken, and continue here.
    fn emit_saturation_path(&mut self, saturated: usize) {
        self.emit_cold_path(vec![saturated], |s| {
            s.asm().emit_alu_mi_disp(
                1, // OR
                STATE,
                A64_FPSR_OFFSET,
                DispSize::Auto,
                FPSR_QC,
                OpWidth::W32,
            );
            Ok(())
        });
    }

    /// Lower an operation that saturates at the element width. Returns the jumps
    /// that need the callback, or `None` if there is no inline code.
    fn lower_saturating(
        &mut self,
        op: &ArmSimdSaturatingOp,
    ) -> Result<Option<Vec<usize>>, LowerError> {
        use ArmSimdSaturatingKind as Kind;
        let elem = op.elem;
        let bytes = match op.form {
            ArmSimdSaturatingForm::Scalar => elem.bytes() as usize,
            ArmSimdSaturatingForm::Vector64 => 8,
            ArmSimdSaturatingForm::Vector128 => 16,
        };
        let mut slow = Vec::new();
        match (op.kind, op.src2) {
            (Kind::Add, Some(src2)) => {
                let first = self.read_vector(op.src1, X0)?;
                let second = self.read_vector(src2, X1)?;
                slow.extend(self.emit_saturating_sum(first, second, elem, op.signed, false, bytes));
            }
            (Kind::Subtract, Some(src2)) => {
                let first = self.read_vector(op.src1, X0)?;
                let second = self.read_vector(src2, X1)?;
                slow.extend(self.emit_saturating_sum(first, second, elem, op.signed, true, bytes));
            }
            (Kind::Negate, _) => {
                let second = self.read_vector(op.src1, X1)?;
                self.zero_vector(X0);
                slow.extend(self.emit_saturating_sum(X0, second, elem, true, true, bytes));
            }
            (Kind::Absolute, _) => {
                let source = self.read_vector(op.src1, X0)?;
                self.emit_absolute(X2, source, elem);
                // Only the smallest integer has no absolute value.
                slow.push(self.emit_jump_if_sign(X2, elem, bytes));
            }
            (Kind::ShiftImmediate { amount }, _) => {
                let source = self.read_vector(op.src1, X0)?;
                self.copy_vector(X2, source);
                self.emit_shift_elements(VectorShift::Left, X2, elem, amount);
                let signed = op.signed;
                slow.extend(self.emit_shift_check(X2, source, elem, amount, signed, bytes));
            }
            (Kind::ShiftSignedToUnsigned { amount }, _) => {
                let source = self.read_vector(op.src1, X0)?;
                slow.push(self.emit_jump_if_sign(source, elem, bytes));
                self.copy_vector(X2, source);
                self.emit_shift_elements(VectorShift::Left, X2, elem, amount);
                slow.extend(self.emit_shift_check(X2, source, elem, amount, false, bytes));
            }
            (Kind::DoublingMultiplyHigh { rounding, lane }, Some(src2)) => {
                let first = self.read_vector(op.src1, X0)?;
                let mut second = self.read_vector(src2, X1)?;
                if let Some(lane) = lane {
                    self.emit_splat_lane(X1, second, elem, lane);
                    second = X1;
                }
                self.emit_doubling_high(first, second, elem, rounding);
                // Only the square of the smallest integer saturates. It gives
                // the smallest integer, whose complement is the largest one.
                self.load_constant(X4, sign_bits(elem));
                let equal = if elem.bytes() == 2 { PCMPEQW } else { PCMPEQD };
                self.sse(equal, X4, X2);
                self.sse(PXOR, X2, X4);
                let saturated = self.emit_jump_if_sign(X4, elem, bytes);
                self.emit_saturation_path(saturated);
            }
            (Kind::ShiftRegister { rounding }, Some(src2)) if self.host.avx2 => {
                let shift = RegisterShift {
                    signed: op.signed,
                    rounding,
                    saturating: true,
                };
                let source = self.read_vector(op.src1, X0)?;
                let counts = self.read_vector(src2, X1)?;
                slow = self.emit_shift_by_register(shift, source, counts, elem, bytes);
            }
            (Kind::MixedAccumulate, _) => {
                let old = self.read_vector(op.dst, X0)?;
                let source = self.read_vector(op.src1, X1)?;
                slow.push(self.emit_mixed_sum(old, source, elem, op.signed, bytes));
            }
            _ => return Ok(None),
        }
        self.write_extent(op.dst, X2, bytes)?;
        Ok(Some(slow))
    }

    /// Set `X2` to the sums of the elements of `old`, which are signed if
    /// `signed`, and of `source`, which have the other type. Returns the jump for
    /// sums that saturate. Uses `X0`, `X3` to `X5` and `ACC`.
    fn emit_mixed_sum(
        &mut self,
        old: PhysReg,
        source: PhysReg,
        elem: VecElementType,
        signed: bool,
        bytes: usize,
    ) -> usize {
        let mut first = old;
        if signed {
            // Moved by the smallest integer, the signed numbers are unsigned.
            self.load_constant(X3, sign_bits(elem));
            self.vector_op(PXOR, X0, old, X3);
            first = X0;
        }
        self.vector_op(add(elem), X2, first, source);
        // The sign of X4 is the carry, (a & b) | ((a | b) & !sum).
        self.vector_op(POR, X4, first, source);
        self.vector_op(PANDN, X4, X2, X4);
        self.vector_op(PAND, X3, first, source);
        self.sse(POR, X4, X3);
        if !signed {
            // The sum with a negative number is in range if there is a carry.
            self.sse(PXOR, X4, source);
        }
        let saturates = self.emit_jump_if_sign(X4, elem, bytes);
        if signed {
            self.load_constant(X3, sign_bits(elem));
            self.sse(PXOR, X2, X3);
        }
        saturates
    }

    /// Jump unless shifting `shifted` back gives `source`. Uses `X3` to `X5` and
    /// `ACC`.
    fn emit_shift_check(
        &mut self,
        shifted: PhysReg,
        source: PhysReg,
        elem: VecElementType,
        amount: u8,
        signed: bool,
        bytes: usize,
    ) -> Option<usize> {
        if amount == 0 {
            return None;
        }
        self.copy_vector(X4, shifted);
        self.emit_shift_elements(VectorShift::Right { signed }, X4, elem, amount);
        Some(self.emit_jump_if_differs(X4, source, bytes))
    }

    /// Set `X2` to the saturated sum or difference. Returns the jump that needs
    /// the callback, if any. Uses `X3` to `X5` and `ACC`.
    fn emit_saturating_sum(
        &mut self,
        first: PhysReg,
        second: PhysReg,
        elem: VecElementType,
        signed: bool,
        subtracts: bool,
        bytes: usize,
    ) -> Option<usize> {
        let exact = if subtracts { subtract(elem) } else { add(elem) };
        if let Some(saturate) = saturating(elem, signed, subtracts) {
            self.vector_op(saturate, X2, first, second);
            self.vector_op(exact, X4, first, second);
            let saturated = self.emit_jump_if_differs(X2, X4, bytes);
            self.emit_saturation_path(saturated);
            return None;
        }
        self.vector_op(exact, X2, first, second);
        // The sign of each element of X4 is its overflow, carry or borrow.
        match (signed, subtracts) {
            (true, false) => {
                self.vector_op(PXOR, X4, X2, first);
                self.vector_op(PXOR, X3, X2, second);
                self.sse(PAND, X4, X3);
            }
            (true, true) => {
                self.vector_op(PXOR, X4, first, second);
                self.vector_op(PXOR, X3, X2, first);
                self.sse(PAND, X4, X3);
            }
            (false, false) => {
                // (a & b) | ((a | b) & !sum)
                self.vector_op(POR, X4, first, second);
                self.vector_op(PANDN, X4, X2, X4);
                self.vector_op(PAND, X3, first, second);
                self.sse(POR, X4, X3);
            }
            (false, true) => {
                // (!a & b) | (!(a ^ b) & difference)
                self.vector_op(PXOR, X4, first, second);
                self.vector_op(PANDN, X4, X4, X2);
                self.vector_op(PANDN, X3, first, second);
                self.sse(POR, X4, X3);
            }
        }
        Some(self.emit_jump_if_sign(X4, elem, bytes))
    }

    /// Set `X2` to the upper halves of the doubled products of halfwords or
    /// words. Uses `X3` to `X5`.
    fn emit_doubling_high(
        &mut self,
        first: PhysReg,
        second: PhysReg,
        elem: VecElementType,
        rounding: bool,
    ) {
        if elem.bytes() == 2 {
            if rounding {
                return self.vector_op(PMULHRSW, X2, first, second);
            }
            self.vector_op(PMULHW, X2, first, second);
            self.vector_op(PMULLW, X3, first, second);
            self.vector_shift_imm(PSLLW_IMM, X2, 1);
            self.vector_shift_imm(PSRLW_IMM, X3, 15);
            return self.sse(POR, X2, X3);
        }
        // Products of the even and the odd words, in doublewords.
        self.copy_vector(X3, first);
        self.vector_shift_imm(PSRLQ_IMM, X3, 32);
        self.copy_vector(X4, second);
        self.vector_shift_imm(PSRLQ_IMM, X4, 32);
        self.sse(PMULDQ, X3, X4);
        self.vector_op(PMULDQ, X2, first, second);
        if rounding {
            self.load_constant(X4, splat(1 << 30, 8));
            self.sse(PADDQ, X2, X4);
            self.sse(PADDQ, X3, X4);
        }
        // Bits 31 to 62 are the result.
        self.vector_shift_imm(PSRLQ_IMM, X2, 31);
        self.vector_shift_imm(PSLLQ_IMM, X3, 1);
        self.load_constant(X4, splat(0xFFFF_FFFF, 8));
        self.sse(PAND, X2, X4);
        self.sse(PANDN, X4, X3);
        self.sse(POR, X2, X4);
    }

    /// Set `dst` to the elements in the lower or upper half of `src`, extended to
    /// twice their width.
    fn emit_widen(
        &mut self,
        dst: PhysReg,
        src: PhysReg,
        elem: VecElementType,
        signed: bool,
        upper: bool,
    ) {
        let extend = match (elem.bytes(), signed) {
            (1, true) => PMOVSXBW,
            (1, false) => PMOVZXBW,
            (2, true) => PMOVSXWD,
            (2, false) => PMOVZXWD,
            (_, true) => PMOVSXDQ,
            (_, false) => PMOVZXDQ,
        };
        if upper {
            self.sse_imm(PSHUFD, dst, src, 0b1110_1110);
            self.sse(extend, dst, dst);
        } else {
            self.sse(extend, dst, src);
        }
    }

    /// Set `X2` to the double-width products of the elements in one half. Uses
    /// `X3` and `X4`.
    pub(super) fn emit_long_multiply(
        &mut self,
        first: PhysReg,
        second: PhysReg,
        elem: VecElementType,
        signed: bool,
        upper: bool,
    ) {
        match elem.bytes() {
            1 => {
                self.emit_widen(X2, first, elem, signed, upper);
                self.emit_widen(X3, second, elem, signed, upper);
                self.sse(PMULLW, X2, X3);
            }
            2 => {
                let high = if signed { PMULHW } else { PMULHUW };
                self.vector_op(PMULLW, X2, first, second);
                self.vector_op(high, X3, first, second);
                self.sse(if upper { PUNPCKHWD } else { PUNPCKLWD }, X2, X3);
            }
            _ => {
                // Copy each word to the lower half of its doubleword.
                let elements = if upper { 0b1111_1010 } else { 0b0101_0000 };
                self.sse_imm(PSHUFD, X2, first, elements);
                self.sse_imm(PSHUFD, X3, second, elements);
                self.sse(if signed { PMULDQ } else { PMULUDQ }, X2, X3);
            }
        }
    }

    /// Lower an operation whose result is twice as wide as its operands. Returns
    /// the jumps that need the callback.
    fn lower_long(&mut self, op: &ArmSimdLongOp) -> Result<Vec<usize>, LowerError> {
        use ArmSimdLongKind as Kind;
        let ArmSimdLongOp {
            dst,
            src1,
            src2,
            elem,
            kind,
            signed,
            part,
        } = *op;
        let upper = part == ArmSimdPart::UpperHalf;
        let result = wide(elem);
        let mut slow = Vec::new();
        let mut bytes = 16;
        let first = self.read_vector(src1, X0)?;
        match (kind, src2) {
            (Kind::ShiftLeft { amount }, _) => {
                self.emit_widen(X2, first, elem, signed, upper);
                self.emit_shift_elements(VectorShift::Left, X2, result, amount);
            }
            (Kind::PairwiseAdd { width, accumulate }, _) => {
                bytes = if width == VecWidth::V64 { 8 } else { 16 };
                self.emit_pairwise_sum(first, elem, signed);
                if accumulate {
                    let old = self.read_vector(dst, X1)?;
                    self.sse(add(result), X2, old);
                }
            }
            (_, Some(src2)) => {
                let second = self.read_vector(src2, X1)?;
                match kind {
                    Kind::Add | Kind::Subtract => {
                        self.emit_widen(X2, first, elem, signed, upper);
                        self.emit_widen(X3, second, elem, signed, upper);
                        let combine = match kind {
                            Kind::Subtract => subtract(result),
                            _ => add(result),
                        };
                        self.sse(combine, X2, X3);
                    }
                    Kind::AddWide | Kind::SubtractWide => {
                        self.emit_widen(X3, second, elem, signed, upper);
                        let combine = match kind {
                            Kind::SubtractWide => subtract(result),
                            _ => add(result),
                        };
                        self.vector_op(combine, X2, first, X3);
                    }
                    Kind::AbsoluteDifference | Kind::AbsoluteDifferenceAccumulate => {
                        self.emit_absolute_difference(first, second, elem, signed);
                        self.emit_widen(X2, X2, elem, false, upper);
                        if kind == Kind::AbsoluteDifferenceAccumulate {
                            let old = self.read_vector(dst, X1)?;
                            self.sse(add(result), X2, old);
                        }
                    }
                    Kind::Multiply => self.emit_long_multiply(first, second, elem, signed, upper),
                    Kind::MultiplyAccumulate => {
                        self.emit_long_multiply(first, second, elem, signed, upper);
                        let old = self.read_vector(dst, X1)?;
                        self.sse(add(result), X2, old);
                    }
                    Kind::MultiplySubtract => {
                        self.emit_long_multiply(first, second, elem, signed, upper);
                        let old = self.read_vector(dst, X1)?;
                        self.vector_op(subtract(result), X2, old, X2);
                    }
                    _ => {
                        let accumulate = match kind {
                            Kind::SaturatingDoublingMultiplyAccumulate => Accumulate::Add,
                            Kind::SaturatingDoublingMultiplySubtract => Accumulate::Subtract,
                            _ => Accumulate::Replace,
                        };
                        if part == ArmSimdPart::Scalar {
                            bytes = result.bytes() as usize;
                        }
                        self.emit_long_multiply(first, second, elem, true, upper);
                        slow = self.emit_doubling_accumulate(dst, result, accumulate, bytes)?;
                    }
                }
            }
            (_, None) => {
                return Err(LowerError::InvalidOperand {
                    op: "ArmSimdLong".into(),
                    operand: format!("{op:?}"),
                });
            }
        }
        self.write_extent(dst, X2, bytes)?;
        Ok(slow)
    }

    /// Double the products in `X2` and combine them with `dst`. Returns the jumps
    /// for results that saturate. Uses `X0`, `X1`, `X3`, `X4` and `ACC`.
    pub(super) fn emit_doubling_accumulate(
        &mut self,
        dst: VReg,
        elem: VecElementType,
        accumulate: Accumulate,
        bytes: usize,
    ) -> Result<Vec<usize>, LowerError> {
        self.sse(add(elem), X2, X2);
        // Only the square of the smallest integer is too large when doubled.
        self.load_constant(X4, sign_bits(elem));
        self.sse(if elem.bytes() == 4 { PCMPEQD } else { PCMPEQQ }, X4, X2);
        let mut slow = vec![self.emit_jump_if_sign(X4, elem, bytes)];
        if accumulate != Accumulate::Replace {
            let old = self.read_vector(dst, X1)?;
            self.copy_vector(X0, X2);
            let subtracts = accumulate == Accumulate::Subtract;
            slow.extend(self.emit_saturating_sum(old, X0, elem, true, subtracts, bytes));
        }
        Ok(slow)
    }

    /// Set `X2` to the sums of adjacent elements. Uses `X3` and `X4`.
    fn emit_pairwise_sum(&mut self, source: PhysReg, elem: VecElementType, signed: bool) {
        match (elem.bytes(), signed) {
            (1, _) => {
                // Multiplies unsigned bytes by signed ones.
                self.load_constant(X3, splat(1, 1));
                let (first, second) = if signed { (X3, source) } else { (source, X3) };
                self.vector_op(PMADDUBSW, X2, first, second);
            }
            (2, true) => {
                self.load_constant(X3, splat(1, 2));
                self.vector_op(PMADDWD, X2, source, X3);
            }
            (bytes, _) => {
                let (mask, right, plus) = if bytes == 2 {
                    (splat(0xFFFF, 4), PSRLD_IMM, PADDD)
                } else {
                    (splat(0xFFFF_FFFF, 8), PSRLQ_IMM, PADDQ)
                };
                self.copy_vector(X3, source);
                if signed {
                    // Make both elements unsigned, and correct the sum.
                    self.load_constant(X4, sign_bits(elem));
                    self.sse(PXOR, X3, X4);
                }
                self.load_constant(X2, mask);
                self.sse(PAND, X2, X3);
                self.vector_shift_imm(right, X3, 8 * bytes as u8);
                self.sse(plus, X2, X3);
                if signed {
                    self.load_constant(X4, splat(1 << (8 * bytes), 2 * bytes));
                    self.sse(PSUBQ, X2, X4);
                }
            }
        }
    }

    /// Lower an operation whose result is half as wide as its operands. Returns
    /// the jumps that need the callback.
    fn lower_narrow(&mut self, op: &ArmSimdNarrowOp) -> Result<Vec<usize>, LowerError> {
        use ArmSimdNarrowMode as Mode;
        let elem = op.elem;
        let source_elem = wide(elem);
        let bits = 8 * elem.bytes() as u8;
        let source = self.read_vector(op.src1, X0)?;
        let mode = match op.kind {
            ArmSimdNarrowKind::Extract { mode } => {
                self.copy_vector(X2, source);
                mode
            }
            ArmSimdNarrowKind::HighArithmetic {
                subtract: subtracts,
                rounding,
            } => {
                let Some(src2) = op.src2 else {
                    return Err(LowerError::InvalidOperand {
                        op: "ArmSimdNarrow".into(),
                        operand: format!("{op:?}"),
                    });
                };
                let second = self.read_vector(src2, X1)?;
                let combine = if subtracts {
                    subtract(source_elem)
                } else {
                    add(source_elem)
                };
                self.vector_op(combine, X2, source, second);
                if rounding {
                    self.load_constant(X3, splat(1 << (bits - 1), source_elem.bytes()));
                    self.sse(add(source_elem), X2, X3);
                }
                let shift = VectorShift::Right { signed: false };
                self.emit_shift_elements(shift, X2, source_elem, bits);
                Mode::Truncate
            }
            ArmSimdNarrowKind::ShiftRight {
                amount,
                rounding,
                mode,
            } => {
                self.copy_vector(X2, source);
                let signed = matches!(mode, Mode::SignedSaturate | Mode::SignedToUnsigned);
                self.emit_shift_right(X2, source_elem, amount, signed, rounding);
                mode
            }
        };
        let checked = if op.part == ArmSimdPart::Scalar {
            source_elem.bytes() as usize
        } else {
            16
        };
        let slow = self.emit_narrow(elem, mode, checked);
        match op.part {
            ArmSimdPart::LowerHalf => self.write_extent(op.dst, X4, 8)?,
            ArmSimdPart::Scalar => self.write_extent(op.dst, X4, elem.bytes() as usize)?,
            ArmSimdPart::UpperHalf => {
                let old = self.read_vector(op.dst, X1)?;
                let work = self.dst_vector(op.dst, X2);
                self.vector_op(PUNPCKLQDQ, work, old, X4);
                self.write_vector(op.dst, work)?;
            }
        }
        Ok(slow)
    }

    /// Set the low half of `X4` to the elements of `X2`, narrowed to `elem`. Only
    /// the low `checked` bytes of `X2` can saturate. Returns the jumps that need
    /// the callback. Uses `X0`, `X3` and `ACC`.
    fn emit_narrow(
        &mut self,
        elem: VecElementType,
        mode: ArmSimdNarrowMode,
        checked: usize,
    ) -> Vec<usize> {
        use ArmSimdNarrowMode as Mode;
        let bytes = elem.bytes();
        if bytes == 4 {
            // The even words.
            self.sse_imm(PSHUFD, X4, X2, 0b1110_1000);
        } else {
            match mode {
                Mode::Truncate => {
                    // The lower half of each element, in the low 8 bytes.
                    let control = (0..8u32).fold(0u128, |control, position| {
                        let source = position + position / bytes * bytes;
                        control | u128::from(source) << (8 * position)
                    });
                    self.load_constant(X3, control);
                    self.vector_op(PSHUFB, X4, X2, X3);
                }
                Mode::SignedSaturate => {
                    let pack = if bytes == 1 { PACKSSWB } else { PACKSSDW };
                    self.copy_vector(X4, X2);
                    self.sse(pack, X4, X4);
                }
                Mode::UnsignedSaturate | Mode::SignedToUnsigned => {
                    // The packing instructions take signed elements.
                    self.copy_vector(X4, X2);
                    if mode == Mode::UnsignedSaturate {
                        let maximum = (1 << (8 * bytes)) - 1;
                        self.load_constant(X3, splat(maximum, 2 * bytes));
                        self.sse(if bytes == 1 { PMINUW } else { PMINUD }, X4, X3);
                    }
                    self.sse(if bytes == 1 { PACKUSWB } else { PACKUSDW }, X4, X4);
                }
            }
        }
        if mode == Mode::Truncate {
            return Vec::new();
        }
        self.emit_widen(X0, X4, elem, mode == Mode::SignedSaturate, false);
        let saturated = self.emit_jump_if_differs(X0, X2, checked);
        if bytes == 4 {
            return vec![saturated];
        }
        self.emit_saturation_path(saturated);
        Vec::new()
    }
}
