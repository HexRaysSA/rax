//! Floating-point arithmetic and comparisons.
//!
//! Host instructions compute with the MXCSR that [`super::float_environment`]
//! describes. The exceptions that it records become the cumulative bits of FPSR.
//!
//! A callback evaluates the operation again for results on which the two
//! architectures disagree:
//!
//! - NaNs, whose sign and payload come from different operands,
//! - the smallest normal number, because AArch64 detects underflow before
//!   rounding and x86-64 after it,
//! - subnormal operands and results if FPCR flushes them to zero.
//!
//! What the discarded host operation adds to MXCSR, the callback adds to FPSR
//! too.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_64::{A64FpOpCode, encode_fp_precision, pack_fp_desc};
use crate::ir::ops::{ArmRuntimeOp, OpKind, X86SsePrefix};
use crate::ir::types::{FpPrecision, OpWidth, VReg, VecElementType};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;
use crate::lower::x86_64::older_hosts::steps::{Insn, insn};

use super::access::{Outcome, Receiver};
use super::asm::{
    ADD, ANDPS, CMP, CMP_UNORDERED, COMIS, DIV, MAX, MIN, MOVQ, MUL, ORPS, PADDD, PADDQ, PCMPEQD,
    SQRT, SUB, Sse, UCOMIS, X0, X1, X2, X3, X4, XORPS,
};
use super::flags::FlagForm;
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

/// Elements that one floating-point instruction computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Extent {
    /// Element 0.
    Scalar,
    /// The low 8 bytes.
    Low,
    /// All 16 bytes.
    Full,
}

/// Element type and number of elements that host instructions support.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FloatShape {
    pub(super) double: bool,
    pub(super) extent: Extent,
}

impl FloatShape {
    pub(super) fn scalar(precision: FpPrecision) -> Option<Self> {
        let double = match precision {
            FpPrecision::F32 => false,
            FpPrecision::F64 => true,
            _ => return None,
        };
        Some(Self {
            double,
            extent: Extent::Scalar,
        })
    }

    pub(super) fn vector(elem: VecElementType, lanes: u8) -> Option<Self> {
        let (double, extent) = match (elem, lanes) {
            (VecElementType::F32, 1) => (false, Extent::Scalar),
            (VecElementType::F32, 2) => (false, Extent::Low),
            (VecElementType::F32, 4) => (false, Extent::Full),
            (VecElementType::F64, 1) => (true, Extent::Scalar),
            (VecElementType::F64, 2) => (true, Extent::Full),
            _ => return None,
        };
        Some(Self { double, extent })
    }

    /// The prefix that selects this shape for an arithmetic instruction.
    pub(super) fn prefix(self) -> X86SsePrefix {
        match (self.extent, self.double) {
            (Extent::Scalar, false) => X86SsePrefix::Rep,
            (Extent::Scalar, true) => X86SsePrefix::Repne,
            _ => self.type_prefix(),
        }
    }

    /// The prefix that selects the element type for an instruction without a
    /// scalar form.
    pub(super) fn type_prefix(self) -> X86SsePrefix {
        if self.double {
            X86SsePrefix::OpSize
        } else {
            X86SsePrefix::None
        }
    }

    /// Width of one element.
    pub(super) fn width(self) -> OpWidth {
        if self.double {
            OpWidth::W64
        } else {
            OpWidth::W32
        }
    }

    /// Bytes of all elements.
    pub(super) fn bytes(self) -> usize {
        match self.extent {
            Extent::Scalar => self.width().bytes() as usize,
            Extent::Low => 8,
            Extent::Full => 16,
        }
    }

    /// A vector register with `value` in each element.
    pub(super) fn splat(self, single: u32, double: u64) -> u128 {
        if self.double {
            u128::from(double) << 64 | u128::from(double)
        } else {
            let pair = u128::from(single) << 32 | u128::from(single);
            pair << 64 | pair
        }
    }

    pub(super) fn sign_mask(self) -> u128 {
        self.splat(1 << 31, 1 << 63)
    }
}

/// An operation of two operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FloatBinary {
    Add,
    Subtract,
    Multiply,
    Divide,
    Minimum,
    Maximum,
}

impl FloatBinary {
    pub(super) fn instruction(self) -> Sse {
        match self {
            Self::Add => ADD,
            Self::Subtract => SUB,
            Self::Multiply => MUL,
            Self::Divide => DIV,
            Self::Minimum => MIN,
            Self::Maximum => MAX,
        }
    }

    /// Whether an inexact result can round up to the smallest normal number.
    fn may_round_to_normal(self) -> bool {
        matches!(self, Self::Multiply | Self::Divide)
    }
}

/// A call of `fp_op_fn(STATE, descriptor, a, b, c) -> bits`.
#[derive(Clone, Copy, Debug)]
pub(super) struct FloatCall {
    pub(super) descriptor: u64,
    pub(super) sources: [Option<VReg>; 3],
    /// Width of the result.
    pub(super) width: OpWidth,
}

fn unsupported(what: &str, detail: impl std::fmt::Debug) -> LowerError {
    LowerError::UnsupportedOp {
        op: format!("AArch64 {what} {detail:?}"),
    }
}

/// Descriptor code and element width of a precision.
pub(super) fn precision_code(precision: FpPrecision) -> Result<(u8, OpWidth), LowerError> {
    let width = match precision {
        FpPrecision::F16 => OpWidth::W16,
        FpPrecision::F32 => OpWidth::W32,
        FpPrecision::F64 => OpWidth::W64,
        FpPrecision::F80 => return Err(unsupported("scalar FP precision", precision)),
    };
    let code = encode_fp_precision(precision)
        .ok_or_else(|| unsupported("scalar FP precision", precision))?;
    Ok((code, width))
}

fn arithmetic_call(
    operation: A64FpOpCode,
    precision: FpPrecision,
    sources: [Option<VReg>; 3],
) -> Result<FloatCall, LowerError> {
    let (code, width) = precision_code(precision)?;
    Ok(FloatCall {
        descriptor: pack_fp_desc(operation, code, 0, 0, false),
        sources,
        width,
    })
}

impl Aarch64X86_64Lowerer {
    pub(super) fn is_scalar_float(kind: &OpKind) -> bool {
        matches!(
            kind,
            OpKind::FAdd { .. }
                | OpKind::FSub { .. }
                | OpKind::FMul { .. }
                | OpKind::FDiv { .. }
                | OpKind::FMin { .. }
                | OpKind::FMax { .. }
                | OpKind::FFma { .. }
                | OpKind::FSqrt { .. }
                | OpKind::FAbs { .. }
                | OpKind::FNeg { .. }
                | OpKind::FCmp { .. }
                | OpKind::FConvert { .. }
                | OpKind::IntToFp { .. }
                | OpKind::FpToInt { .. }
                | OpKind::FRound { .. }
        )
    }

    /// Whether the inline code for `kind` may change the exceptions in MXCSR or
    /// depends on its rounding mode.
    pub(super) fn uses_float_environment(&self, kind: &OpKind) -> bool {
        match kind {
            OpKind::FAbs { .. } | OpKind::FNeg { .. } => false,
            OpKind::ArmHost(operation) => self.encoded_uses_float_environment(operation.raw),
            OpKind::ArmRuntime(ArmRuntimeOp::Sequence(sequence)) => {
                self.sequence_uses_float_environment(sequence)
            }
            _ => Self::is_scalar_float(kind) || self.vector_uses_float_environment(kind),
        }
    }

    pub(super) fn lower_float(&mut self, guest_pc: u64, kind: &OpKind) -> Result<(), LowerError> {
        use FloatBinary as Op;
        match *kind {
            OpKind::FAdd {
                dst,
                src1,
                src2,
                precision,
            } => self.lower_float_binary(guest_pc, Op::Add, dst, [src1, src2], precision),
            OpKind::FSub {
                dst,
                src1,
                src2,
                precision,
            } => self.lower_float_binary(guest_pc, Op::Subtract, dst, [src1, src2], precision),
            OpKind::FMul {
                dst,
                src1,
                src2,
                precision,
            } => self.lower_float_binary(guest_pc, Op::Multiply, dst, [src1, src2], precision),
            OpKind::FDiv {
                dst,
                src1,
                src2,
                precision,
            } => self.lower_float_binary(guest_pc, Op::Divide, dst, [src1, src2], precision),
            OpKind::FMin {
                dst,
                src1,
                src2,
                precision,
            } => self.lower_float_binary(guest_pc, Op::Minimum, dst, [src1, src2], precision),
            OpKind::FMax {
                dst,
                src1,
                src2,
                precision,
            } => self.lower_float_binary(guest_pc, Op::Maximum, dst, [src1, src2], precision),
            OpKind::FFma {
                dst,
                src1,
                src2,
                src3,
                precision,
            } => self.lower_float_fused(guest_pc, dst, [src1, src2, src3], precision),
            OpKind::FSqrt {
                dst,
                src,
                precision,
            } => self.lower_float_sqrt(guest_pc, dst, src, precision),
            OpKind::FAbs {
                dst,
                src,
                precision,
            } => self.lower_float_sign(dst, src, precision, false),
            OpKind::FNeg {
                dst,
                src,
                precision,
            } => self.lower_float_sign(dst, src, precision, true),
            OpKind::FCmp {
                src1,
                src2,
                precision,
                signaling,
            } => self.lower_float_compare(guest_pc, [src1, src2], precision, signaling),
            OpKind::FConvert { dst, src, from, to } => {
                self.lower_float_convert(guest_pc, dst, src, from, to)
            }
            OpKind::IntToFp {
                dst,
                src,
                int_width,
                fp_precision,
                signed,
            } => self.lower_int_to_fp(guest_pc, dst, src, int_width, fp_precision, signed),
            OpKind::FpToInt {
                dst,
                src,
                fp_precision,
                int_width,
                signed,
                round,
            } => self.lower_fp_to_int(guest_pc, dst, src, fp_precision, int_width, signed, round),
            OpKind::FRound {
                dst,
                src,
                precision,
                mode,
            } => self.lower_float_round(guest_pc, dst, src, precision, mode),
            ref other => Err(unsupported("scalar FP op", other)),
        }
    }

    /// Let the callback compute `dst`.
    pub(super) fn emit_float_call(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        call: FloatCall,
    ) -> Result<(), LowerError> {
        self.emit_float_call_bits(guest_pc, call)?;
        self.store_reg_to(dst, ACC, call.width)
    }

    /// Leave the result of the callback in `ACC`.
    fn emit_float_call_bits(&mut self, guest_pc: u64, call: FloatCall) -> Result<(), LowerError> {
        for (source, register) in call.sources.into_iter().zip([HI, RHS, B0]) {
            match source {
                Some(source) => self.load_vreg_to(source, register, OpWidth::W64)?,
                None => self.emit_mov_imm(register, 0, OpWidth::W64),
            }
        }
        self.emit_mov_imm(ADDR, call.descriptor as i64, OpWidth::W64);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::FP_OP_FN_OFFSET,
            Receiver::State,
            Outcome::Result,
            None,
        )
    }

    /// Compute a scalar result inline. `compute` leaves it in `X2`, may use every
    /// scratch register, and returns the jumps that need the callback.
    pub(super) fn emit_scalar_float(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        call: FloatCall,
        compute: impl FnOnce(&mut Self) -> Result<Vec<usize>, LowerError>,
    ) -> Result<(), LowerError> {
        let mut slow = self.begin_float();
        slow.extend(compute(self)?);
        self.end_float(&mut slow);
        self.write_vector_scalar(dst, X2, call.width, X3)?;
        self.emit_float_cold_path(slow, move |s| s.emit_float_call(guest_pc, dst, call));
        Ok(())
    }

    /// Set `result` to `first op second` for each element of `shape`, and return
    /// the jumps for which the result does not hold. The registers differ from
    /// each other, except that both operands may be the same. The operands of a
    /// shape of 8 bytes have an upper half that raises no exception. Uses `X3`,
    /// `X4`, `ACC` and `RHS`.
    pub(super) fn emit_float_binary(
        &mut self,
        op: FloatBinary,
        shape: FloatShape,
        result: PhysReg,
        first: PhysReg,
        second: PhysReg,
    ) -> Vec<usize> {
        let instruction = op.instruction().with_prefix(shape.prefix());
        if !matches!(op, FloatBinary::Minimum | FloatBinary::Maximum) {
            self.vector_op(instruction, result, first, second);
            return self.emit_result_checks(shape, result, op.may_round_to_normal());
        }
        // MINPS and MAXPS signal for quiet NaNs, so find those first.
        let mut slow = self.emit_unordered_check(shape, first, second);
        self.vector_op(instruction, result, first, second);
        self.vector_op(instruction, X3, second, first);
        // For zeros of different signs the result is the second operand. That is
        // so with FPCR.AH, too, but not for every instruction.
        if self.controls.has_alternate_handling() {
            self.sse(XORPS, X3, result);
            slow.push(self.emit_jump_if_sign(X3, shape.integer_element(), shape.bytes()));
            return slow;
        }
        // Either sign makes the minimum negative, and both make the maximum so.
        let combine = if op == FloatBinary::Minimum {
            ORPS
        } else {
            ANDPS
        };
        self.vector_op(combine, result, result, X3);
        slow
    }

    /// Jump if an element of either register is a NaN. Signals only for
    /// signaling NaNs. Uses `X3` and `ACC`.
    pub(super) fn emit_unordered_check(
        &mut self,
        shape: FloatShape,
        first: PhysReg,
        second: PhysReg,
    ) -> Vec<usize> {
        if shape.extent == Extent::Scalar {
            self.sse(UCOMIS.with_prefix(shape.type_prefix()), first, second);
            return vec![self.emit_jcc_placeholder(X86Cond::P)];
        }
        let compare = CMP.with_prefix(shape.type_prefix());
        self.vector_op_imm(compare, X3, first, second, CMP_UNORDERED);
        vec![self.emit_jump_if_any(shape, X3)]
    }

    /// Jump if an element of the mask in `register` is set. Uses `ACC`.
    pub(super) fn emit_jump_if_any(&mut self, shape: FloatShape, register: PhysReg) -> usize {
        let prefix = shape.double.then_some(0x66);
        let mut e = self.asm();
        e.emit_sse_mov_mask_rr(prefix, 0x50, ACC, register, false); // MOVMSKPS
        e.emit_test_rr(ACC, ACC, OpWidth::W32);
        self.emit_jcc_placeholder(X86Cond::Ne)
    }

    /// Jump if an element of `result` is a NaN or, with `tiny`, the smallest
    /// normal number of either sign. Uses `X3`, `X4` and `ACC`.
    pub(super) fn emit_result_checks(
        &mut self,
        shape: FloatShape,
        result: PhysReg,
        tiny: bool,
    ) -> Vec<usize> {
        if shape.extent != Extent::Scalar {
            let compare = CMP.with_prefix(shape.type_prefix());
            self.vector_op_imm(compare, X3, result, result, CMP_UNORDERED);
            if tiny {
                // The sum drops the sign. For F64 this compares the high half,
                // whose sign bit is the one that is tested, and also finds the
                // next larger numbers.
                let sum = if shape.double { PADDQ } else { PADDD };
                self.vector_op(sum, X4, result, result);
                let smallest = shape.splat(1 << 24, 1 << 53);
                self.vector_op_constant(PCMPEQD, X4, X4, smallest);
                self.vector_op(ORPS, X3, X3, X4);
            }
            return vec![self.emit_jump_if_any(shape, X3)];
        }
        let mut slow = self.emit_unordered_check(shape, result, result);
        if tiny {
            if shape.double {
                self.vector_to_gpr(ACC, result);
                let mut e = self.asm();
                // Drop the sign. Bit 52 is then in bit 53, and rotates to bit 0.
                e.emit_add_rr(ACC, ACC, OpWidth::W64);
                e.emit_rol_ri(ACC, 11, OpWidth::W64);
                e.emit_cmp_ri(ACC, 1, OpWidth::W64);
            } else {
                self.vector_to_gpr32(ACC, result);
                let mut e = self.asm();
                e.emit_add_rr(ACC, ACC, OpWidth::W32);
                e.emit_cmp_ri(ACC, 1 << 24, OpWidth::W32);
            }
            slow.push(self.emit_jcc_placeholder(X86Cond::E));
        }
        slow
    }

    fn lower_float_binary(
        &mut self,
        guest_pc: u64,
        op: FloatBinary,
        dst: VReg,
        [src1, src2]: [VReg; 2],
        precision: FpPrecision,
    ) -> Result<(), LowerError> {
        let operation = match op {
            FloatBinary::Add => A64FpOpCode::FAdd,
            FloatBinary::Subtract => A64FpOpCode::FSub,
            FloatBinary::Multiply => A64FpOpCode::FMul,
            FloatBinary::Divide => A64FpOpCode::FDiv,
            FloatBinary::Minimum => A64FpOpCode::FMin,
            FloatBinary::Maximum => A64FpOpCode::FMax,
        };
        let call = arithmetic_call(operation, precision, [Some(src1), Some(src2), None])?;
        let Some(shape) = FloatShape::scalar(precision) else {
            return self.emit_float_call(guest_pc, dst, call);
        };
        self.emit_scalar_float(guest_pc, dst, call, |s| {
            let first = s.read_vector(src1, X0)?;
            let second = s.read_vector(src2, X1)?;
            Ok(s.emit_float_binary(op, shape, X2, first, second))
        })
    }

    /// `dst = src1 * src2 + src3`, rounded once.
    fn lower_float_fused(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        [src1, src2, src3]: [VReg; 3],
        precision: FpPrecision,
    ) -> Result<(), LowerError> {
        let sources = [Some(src1), Some(src2), Some(src3)];
        let call = arithmetic_call(A64FpOpCode::FFma, precision, sources)?;
        let shape = FloatShape::scalar(precision).filter(|_| self.host.has_fused_operations());
        let Some(shape) = shape else {
            return self.emit_float_call(guest_pc, dst, call);
        };
        self.emit_scalar_float(guest_pc, dst, call, |s| {
            let first = s.read_vector(src1, X0)?;
            let second = s.read_vector(src2, X1)?;
            s.load_vector(src3, X2)?;
            Ok(s.emit_float_fused(shape, X2, first, second, [false; 2]))
        })
    }

    /// Set `accumulator` to `first * second + accumulator`, or with the product
    /// or the accumulator negated first. Returns the jumps for which the result
    /// does not hold. The host [has code](super::HostFeatures::has_fused_operations)
    /// for it. Uses `X3`, `X4` and `ACC`.
    pub(super) fn emit_float_fused(
        &mut self,
        shape: FloatShape,
        accumulator: PhysReg,
        first: PhysReg,
        second: PhysReg,
        [negate_product, negate_accumulator]: [bool; 2],
    ) -> Vec<usize> {
        // VFMADD231PS, VFMSUB231PS, VFNMADD231PS and VFNMSUB231PS. The scalar
        // form of each is the next opcode.
        let opcode = 0xB8
            + 2 * u8::from(negate_accumulator)
            + 4 * u8::from(negate_product)
            + u8::from(shape.extent == Extent::Scalar);
        let fused = Insn {
            wide: shape.double,
            ..insn(2, 1, opcode)
        };
        self.emit_modern(self.host.fma, fused, [accumulator, first, second], None);
        self.emit_result_checks(shape, accumulator, true)
    }

    fn lower_float_sqrt(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        src: VReg,
        precision: FpPrecision,
    ) -> Result<(), LowerError> {
        let call = arithmetic_call(A64FpOpCode::FSqrt, precision, [Some(src), None, None])?;
        let Some(shape) = FloatShape::scalar(precision) else {
            return self.emit_float_call(guest_pc, dst, call);
        };
        self.emit_scalar_float(guest_pc, dst, call, |s| {
            let source = s.read_vector(src, X0)?;
            s.vector_op(SQRT.with_prefix(shape.prefix()), X2, source, source);
            Ok(s.emit_result_checks(shape, X2, false))
        })
    }

    /// Clear or invert the sign. NaNs and FPCR make no difference.
    fn lower_float_sign(
        &mut self,
        dst: VReg,
        src: VReg,
        precision: FpPrecision,
        negate: bool,
    ) -> Result<(), LowerError> {
        let (_, width) = precision_code(precision)?;
        let sign = 1u128 << (u32::from(width.bits()) - 1);
        let source = self.read_vector(src, X0)?;
        if negate {
            self.vector_op_constant(XORPS, X2, source, sign);
            self.write_vector_scalar(dst, X2, width, X3)
        } else {
            let work = self.dst_vector(dst, X2);
            self.vector_op_constant(ANDPS, work, source, sign - 1);
            self.write_vector(dst, work)
        }
    }

    fn lower_float_compare(
        &mut self,
        guest_pc: u64,
        [src1, src2]: [VReg; 2],
        precision: FpPrecision,
        signaling: bool,
    ) -> Result<(), LowerError> {
        let (code, width) = precision_code(precision)?;
        let call = FloatCall {
            descriptor: pack_fp_desc(A64FpOpCode::FCmp, code, 0, 0, signaling),
            sources: [Some(src1), Some(src2), None],
            width,
        };
        // F32 represents every F16 value.
        let half = precision == FpPrecision::F16
            && self.host.converts_halves()
            && self.controls.has_ieee_halves();
        let shape = if half {
            FloatShape::scalar(FpPrecision::F32)
        } else {
            FloatShape::scalar(precision)
        };
        let Some(shape) = shape else {
            // The callback leaves NZCV in its slot.
            self.emit_float_call_bits(guest_pc, call)?;
            self.emit_accept_nzcv(ACC);
            self.set_stored_nzcv();
            return Ok(());
        };
        let mut slow = self.begin_float();
        let mut first = self.read_vector(src1, X0)?;
        let mut second = self.read_vector(src2, X1)?;
        if half {
            // Only element 0 may raise an exception.
            for (register, work) in [(&mut first, X0), (&mut second, X1)] {
                self.emit_isolate_half(work, *register);
                self.emit_half_to_single(work, work);
                *register = work;
            }
        }
        let form = if self.swap_float_comparison() {
            std::mem::swap(&mut first, &mut second);
            FlagForm::FloatSwapped
        } else {
            FlagForm::Float
        };
        self.emit_float_compare(shape, first, second, signaling, &mut slow);
        self.set_host_nzcv(form);
        self.emit_float_cold_path(slow, move |s| {
            s.emit_float_call_bits(guest_pc, call)?;
            s.emit_accept_nzcv(ACC);
            s.emit_float_flags(form);
            Ok(())
        });
        Ok(())
    }

    /// `UCOMIS first, second`, or `COMIS` if `signaling`. Completes the
    /// computation, so that RFLAGS has the result.
    pub(super) fn emit_float_compare(
        &mut self,
        shape: FloatShape,
        first: PhysReg,
        second: PhysReg,
        signaling: bool,
        slow: &mut Vec<usize>,
    ) {
        let compare = if signaling { COMIS } else { UCOMIS };
        let compare = compare.with_prefix(shape.type_prefix());
        if self.controls.excludes_subnormals() {
            self.emit_hidden_subnormal_check(shape, first, second, slow);
            self.end_float(slow);
        }
        self.sse(compare, first, second);
    }

    /// Set RFLAGS to the result that a host comparison of `form` has for the
    /// NZCV in its slot. Uses `ACC` and `RHS`.
    fn emit_float_flags(&mut self, form: FlagForm) {
        const CF: u64 = 1 << 0;
        const PF: u64 = 1 << 2;
        const ZF: u64 = 1 << 6;
        let (less, greater) = match form {
            FlagForm::FloatSwapped => (0, CF),
            _ => (CF, 0),
        };
        // The low three bits of NZCV select a byte. NZCV is 0b1000 for less,
        // 0b0010 for greater, 0b0011 for unordered and 0b0110 for equal.
        let table = less | greater << (8 * 2) | (ZF | PF | CF) << (8 * 3) | ZF << (8 * 6);
        self.emit_load_nzcv(RHS);
        let mut e = self.asm();
        e.emit_mov_ri(ACC, table as i64, OpWidth::W64);
        e.emit_shr_ri(RHS, 28 - 3, OpWidth::W32);
        e.emit_and_ri(RHS, 0b111 << 3, OpWidth::W32);
        e.emit_shr_cl(ACC, OpWidth::W64);
        e.emit_movzx(ACC, ACC, OpWidth::W8, OpWidth::W32);
        e.emit_push(ACC);
        e.code.emit_u8(0x9D); // POPFQ
    }

    /// Copy the low 8 bytes of an operand of `shape` to `scratch` if the rest
    /// could raise an exception.
    pub(super) fn read_float(
        &mut self,
        vreg: VReg,
        shape: FloatShape,
        scratch: PhysReg,
    ) -> Result<PhysReg, LowerError> {
        let source = self.read_vector(vreg, scratch)?;
        if shape.extent != Extent::Low {
            return Ok(source);
        }
        self.sse(MOVQ, scratch, source);
        Ok(scratch)
    }
}
