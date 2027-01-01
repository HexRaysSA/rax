//! Conversions between floating-point formats and integers.
//!
//! AArch64 saturates an integer result that is out of range and then reports
//! only an invalid operation. The code here therefore finds such inputs before
//! an instruction could record an inexact result for them.

use crate::abi::aarch64::x86_64::{A64FpOpCode, encode_int_width, encode_round_mode, pack_fp_desc};
use crate::ir::ops::X86SsePrefix;
use crate::ir::types::{FpPrecision, FpRoundMode, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;
use crate::lower::x86_64::older_hosts::steps::{Insn, insn};

use super::asm::{
    ADD, ANDNPS, ANDPS, CMP, CMP_LE, CVT_FLOAT, ORPS, ROUNDPD, ROUNDPS, ROUNDSD, ROUNDSS, SUB, Sse,
    X0, X1, X2, X3, X4,
};
use super::float::{Extent, FloatCall, FloatShape, precision_code};
use super::float_environment::FloatControls;
use super::{ACC, Aarch64X86_64Lowerer, RHS};

/// Rounding modes in the immediate operand of ROUNDPS.
pub(super) const NEAREST: u8 = 0;
pub(super) const DOWN: u8 = 1;
pub(super) const UP: u8 = 2;
pub(super) const TRUNCATE: u8 = 3;
/// Keeps ROUNDPS from recording an inexact result.
pub(super) const SUPPRESS_INEXACT: u8 = 8;

/// Opcodes of CVTSD2SI, which rounds as MXCSR says, and CVTTSD2SI.
const CONVERT_ROUND: u8 = 0x2D;
pub(super) const CONVERT_TRUNCATE: u8 = 0x2C;

/// CVTSS2SD and CVTSD2SS.
const WIDEN: Sse = CVT_FLOAT.with_prefix(X86SsePrefix::Rep);
const NARROW: Sse = CVT_FLOAT.with_prefix(X86SsePrefix::Repne);
/// VCVTPH2PS and VCVTPS2PH.
const HALF_TO_SINGLE: Insn = insn(2, 1, 0x13);
const SINGLE_TO_HALF: Insn = insn(3, 1, 0x1D);

pub(super) const SCALAR_SINGLE: FloatShape = FloatShape {
    double: false,
    extent: Extent::Scalar,
};

/// How to round to an integral value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rounding {
    /// With one instruction, which has this mode in its immediate operand.
    Host(u8),
    /// As FPCR says.
    Control,
    /// To nearest, with ties away from zero.
    TiesAway,
}

impl Rounding {
    pub(super) fn new(mode: FpRoundMode) -> Self {
        match mode {
            FpRoundMode::RoundNearest => Self::Host(NEAREST),
            FpRoundMode::Dynamic => Self::Control,
            FpRoundMode::RoundDown => Self::Host(DOWN),
            FpRoundMode::RoundUp => Self::Host(UP),
            FpRoundMode::RoundTowardZero => Self::Host(TRUNCATE),
            FpRoundMode::RoundNearestTiesAway => Self::TiesAway,
        }
    }

    /// The immediate operand of ROUNDPS, or `None` for ties away from zero.
    pub(super) fn immediate(self, controls: FloatControls) -> Option<u8> {
        match self {
            Self::Host(mode) => Some(mode),
            Self::Control => Some(controls.rounding()),
            Self::TiesAway => None,
        }
    }
}

/// A conversion to an integer of 32 or 64 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ToInteger {
    pub(super) width: OpWidth,
    pub(super) signed: bool,
    pub(super) rounding: Rounding,
}

impl ToInteger {
    /// The opcode of the instruction that rounds as required, and so reports what
    /// it has to. Other conversions round first.
    pub(super) fn direct(self, controls: FloatControls) -> Option<u8> {
        let mode = self.rounding.immediate(controls)?;
        if mode == TRUNCATE {
            return Some(CONVERT_TRUNCATE);
        }
        // An unsigned result could still be out of range.
        (mode == controls.rounding() && self.signed).then_some(CONVERT_ROUND)
    }
}

fn conversion_error(what: &str, detail: impl std::fmt::Debug) -> LowerError {
    LowerError::UnsupportedOp {
        op: format!("AArch64 {what} {detail:?}"),
    }
}

impl Aarch64X86_64Lowerer {
    /// Copy the low 16 bits of `src` to `dst` and clear the rest. Uses `ACC`.
    pub(super) fn emit_isolate_half(&mut self, dst: PhysReg, src: PhysReg) {
        self.asm()
            .emit_sse_fp_to_int_rr(0x66, 0xC5, ACC, src, OpWidth::W32); // PEXTRW
        self.code.emit_u8(0);
        self.gpr32_to_vector(dst, ACC);
    }

    /// `VCVTPH2PS dst, src`. The host [has code](super::HostFeatures::converts_halves)
    /// for it.
    pub(super) fn emit_half_to_single(&mut self, dst: PhysReg, src: PhysReg) {
        let unused = PhysReg::Xmm(0);
        self.emit_modern(self.host.f16c, HALF_TO_SINGLE, [dst, unused, src], None);
    }

    /// `VCVTPS2PH dst, src` with the rounding mode of FPCR. The host
    /// [has code](super::HostFeatures::converts_halves) for it.
    pub(super) fn emit_single_to_half(&mut self, dst: PhysReg, src: PhysReg) {
        let unused = PhysReg::Xmm(0);
        let rounding = Some(self.controls.rounding());
        self.emit_modern(self.host.f16c, SINGLE_TO_HALF, [src, unused, dst], rounding);
    }

    /// Convert between floating-point formats. Both architectures keep the same
    /// bits of a NaN and signal for the same ones, unless FPCR.DN is set.
    pub(super) fn lower_float_convert(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        src: VReg,
        from: FpPrecision,
        to: FpPrecision,
    ) -> Result<(), LowerError> {
        use FpPrecision::{F16, F32, F64};
        let (from_code, from_width) = precision_code(from)?;
        let (to_code, width) = precision_code(to)?;
        if from == to {
            let source = self.read_vector(src, X0)?;
            return self.write_vector_scalar(dst, source, from_width, X2);
        }
        let call = FloatCall {
            descriptor: pack_fp_desc(A64FpOpCode::FConvert, from_code, to_code, 0, false),
            sources: [Some(src), None, None],
            width,
        };
        let inline = matches!((from, to), (F32, F64) | (F64, F32))
            || self.host.converts_halves() && self.controls.has_ieee_halves();
        if !inline {
            return self.emit_float_call(guest_pc, dst, call);
        }
        self.emit_scalar_float(guest_pc, dst, call, |s| {
            let source = s.read_vector(src, X0)?;
            let mut slow = Vec::new();
            match (from, to) {
                (F32, F64) => {
                    s.emit_payload_check(SCALAR_SINGLE, source, &mut slow);
                    s.vector_op(WIDEN, X2, source, source);
                }
                (F64, F32) => {
                    s.vector_op(NARROW, X2, source, source);
                    slow = s.emit_result_checks(SCALAR_SINGLE, X2, true);
                }
                (F16, _) => s.emit_convert_from_half(to == F64, source, &mut slow),
                _ => s.emit_convert_to_half(from == F64, source, &mut slow),
            }
            Ok(slow)
        })
    }

    /// Set the low element of `X2` to the half in `source` as a single, or as a
    /// double. Uses `X3` and `ACC`.
    pub(super) fn emit_convert_from_half(
        &mut self,
        double: bool,
        source: PhysReg,
        slow: &mut Vec<usize>,
    ) {
        self.emit_isolate_half(X2, source);
        self.emit_half_to_single(X2, X2);
        self.emit_payload_check(SCALAR_SINGLE, X2, slow);
        if double {
            self.vector_op(WIDEN, X2, X2, X2);
        }
    }

    /// Set the low element of `X2` to the single in `source` as a half, or to the
    /// double there. Uses `X3`, `ACC` and `RHS`.
    pub(super) fn emit_convert_to_half(
        &mut self,
        double: bool,
        source: PhysReg,
        slow: &mut Vec<usize>,
    ) {
        // The upper elements must raise no exception.
        if double {
            let double = FloatShape {
                double,
                ..SCALAR_SINGLE
            };
            self.emit_payload_check(double, source, slow);
            self.vector_to_gpr(ACC, source);
            self.emit_round_to_odd();
            self.gpr_to_vector(X3, ACC);
            self.zero_vector(X2);
            self.sse(NARROW, X2, X3);
        } else {
            self.emit_payload_check(SCALAR_SINGLE, source, slow);
            self.vector_to_gpr32(ACC, source);
            self.gpr32_to_vector(X2, ACC);
        }
        self.emit_single_to_half(X2, X2);
        self.vector_to_gpr32(ACC, X2);
        let mut e = self.asm();
        e.emit_and_ri(ACC, 0x7FFF, OpWidth::W32);
        e.emit_cmp_ri(ACC, 1 << 10, OpWidth::W32); // smallest normal number
        slow.push(self.emit_jcc_placeholder(X86Cond::E));
    }

    /// Round the double in `ACC` to the precision of a single: to the number itself,
    /// or else to the neighbor with an odd fraction. Its last bit then tells that the
    /// number was not exact, so rounding the result to a half does not round twice.
    /// NaNs keep the bits that a half has. Uses `RHS`.
    fn emit_round_to_odd(&mut self) {
        // The bits that a single does not have.
        const DROPPED: i64 = (1 << 29) - 1;
        let mut e = self.asm();
        e.emit_mov_rr(RHS, ACC, OpWidth::W32);
        e.emit_and_ri(RHS, DROPPED, OpWidth::W32);
        // Carries into the last bit that stays, unless all of them are clear.
        e.emit_add_ri(RHS, DROPPED, OpWidth::W32);
        e.emit_or_rr(ACC, RHS, OpWidth::W64);
        e.emit_and_ri(ACC, !DROPPED, OpWidth::W64);
    }

    /// `CVTSI2SD dst, src` or `CVTSI2SS dst, src`.
    pub(super) fn emit_convert_integer(
        &mut self,
        double: bool,
        dst: PhysReg,
        src: PhysReg,
        width: OpWidth,
    ) {
        // The instruction keeps the upper elements of its destination.
        self.zero_vector(dst);
        let prefix = if double { 0xF2 } else { 0xF3 };
        self.asm()
            .emit_sse_fp_to_int_rr(prefix, 0x2A, dst, src, width);
    }

    pub(super) fn lower_int_to_fp(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        src: VReg,
        int_width: OpWidth,
        precision: FpPrecision,
        signed: bool,
    ) -> Result<(), LowerError> {
        let (code, width) = precision_code(precision)?;
        let int_code = encode_int_width(int_width)
            .ok_or_else(|| conversion_error("IntToFp int_width", int_width))?;
        let call = FloatCall {
            descriptor: pack_fp_desc(A64FpOpCode::IntToFp, code, int_code, 0, signed),
            sources: [Some(src), None, None],
            width,
        };
        let shape = FloatShape::scalar(precision)
            .filter(|_| matches!(int_width, OpWidth::W32 | OpWidth::W64));
        let Some(shape) = shape else {
            return self.emit_float_call(guest_pc, dst, call);
        };
        let other_controls = self.emit_controls_guard();
        let mut source = self.read_gpr(src, ACC)?;
        let mut convert_width = int_width;
        let mut large = None;
        if !signed && int_width == OpWidth::W32 {
            self.asm().emit_mov_rr(ACC, source, OpWidth::W32);
            source = ACC;
            convert_width = OpWidth::W64;
        } else if !signed {
            self.asm().emit_test_rr(source, source, OpWidth::W64);
            large = Some(self.emit_jcc_placeholder(X86Cond::S));
        }
        let work = self.dst_vector(dst, X2);
        self.emit_convert_integer(shape.double, work, source, convert_width);
        self.write_vector(dst, work)?;

        self.emit_cold_path(other_controls, move |s| {
            s.emit_float_call(guest_pc, dst, call)
        });
        self.emit_cold_path(large.into_iter().collect(), move |s| {
            // Convert half of the value. The lowest bit stays set if any bit was
            // lost, so the result is rounded as the whole value would be.
            {
                let mut e = s.asm();
                e.emit_mov_rr(RHS, source, OpWidth::W64);
                e.emit_mov_rr(ACC, source, OpWidth::W64);
                e.emit_shr_ri(ACC, 1, OpWidth::W64);
                e.emit_and_ri(RHS, 1, OpWidth::W32);
                e.emit_or_rr(ACC, RHS, OpWidth::W64);
            }
            s.emit_convert_integer(shape.double, X2, ACC, OpWidth::W64);
            s.sse(ADD.with_prefix(shape.prefix()), X2, X2);
            s.write_vector(dst, X2)
        });
        Ok(())
    }

    /// `ROUNDPS result, source, mode` or one of its other forms. The elements are
    /// numbers, and `result` is not `source`.
    pub(super) fn emit_host_round(
        &mut self,
        shape: FloatShape,
        mode: u8,
        result: PhysReg,
        source: PhysReg,
    ) {
        if !self.host.sse42 {
            return self.emit_sse2_round(shape, mode, result, source);
        }
        match (shape.extent, shape.double) {
            (Extent::Scalar, false) => self.vector_op_imm(ROUNDSS, result, source, source, mode),
            (Extent::Scalar, true) => self.vector_op_imm(ROUNDSD, result, source, source, mode),
            (_, false) => self.sse_imm(ROUNDPS, result, source, mode),
            (_, true) => self.sse_imm(ROUNDPD, result, source, mode),
        }
    }

    /// Set `result` to `source`, whose elements are numbers, rounded to integral
    /// values. No inexact result is recorded. Uses `X1`, `X3` and `X4` for
    /// [`Rounding::TiesAway`], for which `source` is finite.
    pub(super) fn emit_round(
        &mut self,
        shape: FloatShape,
        rounding: Rounding,
        result: PhysReg,
        source: PhysReg,
    ) {
        let immediate = rounding.immediate(self.controls);
        let mode = immediate.unwrap_or(TRUNCATE) | SUPPRESS_INEXACT;
        self.emit_host_round(shape, mode, result, source);
        if immediate.is_some() {
            return;
        }
        // Add 1 with the sign of the source if the truncated part is at least
        // one half. The difference and the sum are exact.
        // Unused elements could signal.
        let used = shape.prefix();
        self.vector_op(SUB.with_prefix(used), X3, source, result);
        self.load_constant(X4, shape.sign_mask());
        self.vector_op(ANDPS, X1, source, X4);
        self.vector_op(ANDNPS, X3, X4, X3);
        self.load_constant(X4, shape.splat(0.5f32.to_bits(), 0.5f64.to_bits()));
        self.sse_imm(CMP.with_prefix(used), X4, X3, CMP_LE);
        self.load_constant(X3, shape.splat(1f32.to_bits(), 1f64.to_bits()));
        self.sse(ANDPS, X4, X3);
        self.sse(ORPS, X4, X1);
        self.sse(ADD.with_prefix(used), result, X4);
    }

    /// Jump if a scalar is infinite or a NaN. Uses `ACC`.
    fn emit_finite_check(&mut self, double: bool, source: PhysReg) -> usize {
        self.emit_high_word(double, source);
        let limit = if double { 0x7FF0_0000 } else { 0x7F80_0000 };
        let mut e = self.asm();
        e.emit_add_rr(ACC, ACC, OpWidth::W32);
        e.emit_cmp_ri(ACC, i64::from((limit << 1) as i32), OpWidth::W32);
        self.emit_jcc_placeholder(X86Cond::Ae)
    }

    /// Copy the sign, the exponent and the upper fraction bits of a scalar to
    /// `ACC`.
    pub(super) fn emit_high_word(&mut self, double: bool, source: PhysReg) {
        if double {
            self.vector_to_gpr(ACC, source);
            self.asm().emit_shr_ri(ACC, 32, OpWidth::W64);
        } else {
            self.vector_to_gpr32(ACC, source);
        }
    }

    pub(super) fn lower_float_round(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        src: VReg,
        precision: FpPrecision,
        mode: FpRoundMode,
    ) -> Result<(), LowerError> {
        let (code, width) = precision_code(precision)?;
        let round_code = encode_round_mode(mode);
        let call = FloatCall {
            descriptor: pack_fp_desc(A64FpOpCode::FRound, code, 0, round_code, false),
            sources: [Some(src), None, None],
            width,
        };
        let Some(shape) = FloatShape::scalar(precision) else {
            return self.emit_float_call(guest_pc, dst, call);
        };
        let rounding = Rounding::new(mode);
        self.emit_scalar_float(guest_pc, dst, call, |s| {
            let source = s.read_vector(src, X0)?;
            s.emit_report_subnormal(shape, source);
            let mut slow = Vec::new();
            if rounding == Rounding::TiesAway {
                slow.push(s.emit_finite_check(shape.double, source));
            } else {
                s.emit_rounded_nan_check(shape, source, &mut slow);
            }
            s.emit_round(shape, rounding, X2, source);
            Ok(slow)
        })
    }

    /// `CVTSD2SI dst, src` or one of its other forms.
    pub(super) fn emit_to_integer(
        &mut self,
        opcode: u8,
        double: bool,
        dst: PhysReg,
        src: PhysReg,
        width: OpWidth,
    ) {
        let prefix = if double { 0xF2 } else { 0xF3 };
        self.asm()
            .emit_sse_fp_to_int_rr(prefix, opcode, dst, src, width);
    }

    pub(super) fn lower_fp_to_int(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        src: VReg,
        precision: FpPrecision,
        int_width: OpWidth,
        signed: bool,
        round: FpRoundMode,
    ) -> Result<(), LowerError> {
        let (code, _) = precision_code(precision)?;
        let int_code = encode_int_width(int_width)
            .ok_or_else(|| conversion_error("FpToInt int_width", int_width))?;
        let round_code = encode_round_mode(round);
        let call = FloatCall {
            descriptor: pack_fp_desc(A64FpOpCode::FpToInt, code, int_code, round_code, signed),
            sources: [Some(src), None, None],
            width: int_width,
        };
        let conversion = ToInteger {
            width: int_width,
            signed,
            rounding: Rounding::new(round),
        };
        let shape = FloatShape::scalar(precision)
            .filter(|_| matches!(int_width, OpWidth::W32 | OpWidth::W64));
        let Some(shape) = shape else {
            return self.emit_float_call(guest_pc, dst, call);
        };
        let mut slow = self.begin_float();
        let source = self.read_vector(src, X0)?;
        self.emit_report_subnormal(shape, source);
        slow.extend(self.emit_scalar_to_integer(shape, conversion, source));
        self.end_float(&mut slow);
        self.write_gpr(dst, ACC)?;
        self.emit_float_cold_path(slow, move |s| s.emit_float_call(guest_pc, dst, call));
        Ok(())
    }

    /// Set `ACC` to the scalar `source` as an integer, zero-extended, and return
    /// the jumps for which that does not hold. Uses `RHS` and `X1` to `X4`.
    pub(super) fn emit_scalar_to_integer(
        &mut self,
        shape: FloatShape,
        conversion: ToInteger,
        source: PhysReg,
    ) -> Vec<usize> {
        let ToInteger {
            width: int_width,
            signed,
            rounding,
        } = conversion;
        let direct = conversion.direct(self.controls);
        let double = shape.double;
        let mut slow = Vec::new();
        if !signed {
            // Accept 0 up to 2^32 or 2^63. As an unsigned number, the pattern of
            // a negative value is larger than either.
            let limit: i64 = match (double, int_width) {
                (false, OpWidth::W32) => 0x4F80_0000,
                (false, _) => 0x5F00_0000,
                (true, OpWidth::W32) => 0x41F0_0000,
                (true, _) => 0x43E0_0000,
            };
            self.emit_high_word(double, source);
            self.asm().emit_cmp_ri(ACC, limit, OpWidth::W32);
            slow.push(self.emit_jcc_placeholder(X86Cond::Ae));
        }
        if direct.is_none() && signed && rounding == Rounding::TiesAway {
            slow.push(self.emit_finite_check(double, source));
        }
        // An unsigned 32-bit result is converted as a signed 64-bit number.
        let convert_width = if signed { int_width } else { OpWidth::W64 };
        let opcode = direct.unwrap_or(CONVERT_TRUNCATE);
        let operand = if direct.is_some() {
            source
        } else {
            self.emit_round(shape, rounding, X2, source);
            X2
        };
        self.emit_to_integer(opcode, double, ACC, operand, convert_width);
        if signed {
            // The result is the smallest integer for every input out of range.
            self.asm().emit_cmp_ri(ACC, 1, int_width);
            slow.push(self.emit_jcc_placeholder(X86Cond::O));
        } else if direct.is_none() && int_width == OpWidth::W32 {
            // The largest inputs may round up to 2^32.
            let mut e = self.asm();
            e.emit_mov_rr(RHS, ACC, OpWidth::W32);
            e.emit_cmp_rr(RHS, ACC, OpWidth::W64);
            slow.push(self.emit_jcc_placeholder(X86Cond::Ne));
        }
        if direct.is_none() {
            // Records an inexact result if the source is not integral.
            self.emit_to_integer(CONVERT_TRUNCATE, double, RHS, source, OpWidth::W64);
        }
        slow
    }
}
