//! Native A64 saturation encodings and fail-closed target admission.

use crate::ir::ops::{
    ArmSimdSaturatingForm, ArmSimdSaturatingKind, ArmSimdSaturatingOp, OpKind, SmirOp,
};
use crate::ir::types::{VReg, VecElementType};
use crate::lower::LowerError;

use super::Aarch64Lowerer;

pub fn aarch64_saturating_shape_valid(op: &SmirOp) -> bool {
    let OpKind::ArmSimdSaturating(operation) = &op.kind else {
        return false;
    };
    op.x86_hint.is_none()
        && operation.shape_valid()
        && Aarch64Lowerer::fp_reg(operation.dst).is_ok()
        && Aarch64Lowerer::fp_reg(operation.src1).is_ok()
        && operation
            .src2
            .is_none_or(|source| Aarch64Lowerer::fp_reg(source).is_ok())
}

impl Aarch64Lowerer {
    pub(super) fn lower_arm_simd_saturating(
        &mut self,
        operation: &ArmSimdSaturatingOp,
    ) -> Result<(), LowerError> {
        let rd = u32::from(Self::fp_reg(operation.dst)?);
        let rn = u32::from(Self::fp_reg(operation.src1)?);
        let rm = match operation.src2 {
            Some(source) => u32::from(Self::fp_reg(source)?),
            None => 0,
        };
        let size = operation.elem.bytes().trailing_zeros();
        let bits = operation.elem.bytes() * 8;
        let (q, scalar_bit) = match operation.form {
            ArmSimdSaturatingForm::Vector64 => (0, 0),
            ArmSimdSaturatingForm::Vector128 => (1, 0),
            ArmSimdSaturatingForm::Scalar => (1, 1 << 28),
        };
        let register_and_form_fields = (q << 30) | scalar_bit | (rn << 5) | rd;
        let u = u32::from(!operation.signed);
        let instruction = match operation.kind {
            ArmSimdSaturatingKind::MixedAccumulate => {
                register_and_form_fields | 0x0e20_0800 | (u << 29) | (size << 22) | (3 << 12)
            }
            ArmSimdSaturatingKind::Absolute | ArmSimdSaturatingKind::Negate => {
                let u = u32::from(operation.kind == ArmSimdSaturatingKind::Negate);
                register_and_form_fields | 0x0e20_0800 | (u << 29) | (size << 22) | (7 << 12)
            }
            ArmSimdSaturatingKind::ShiftImmediate { amount }
            | ArmSimdSaturatingKind::ShiftSignedToUnsigned { amount } => {
                let opcode = match operation.kind {
                    ArmSimdSaturatingKind::ShiftSignedToUnsigned { .. } => 12,
                    _ => 14,
                };
                let encoded = bits + u32::from(amount);
                register_and_form_fields
                    | 0x0f00_0400
                    | (u << 29)
                    | (encoded << 16)
                    | (opcode << 11)
            }
            ArmSimdSaturatingKind::DoublingMultiplyHigh {
                rounding,
                lane: Some(lane),
            } => {
                let lane = u32::from(lane);
                let index_fields = match bits {
                    16 => ((lane & 1) << 20) | (((lane >> 1) & 1) << 21) | ((lane >> 2) << 11),
                    _ => ((lane & 1) << 21) | ((lane >> 1) << 11),
                };
                register_and_form_fields
                    | 0x0f00_0000
                    | (size << 22)
                    | (rm << 16)
                    | ((12 + u32::from(rounding)) << 12)
                    | index_fields
            }
            kind => {
                let (u, opcode) = match kind {
                    ArmSimdSaturatingKind::Add => (u, 1),
                    ArmSimdSaturatingKind::Subtract => (u, 5),
                    ArmSimdSaturatingKind::ShiftRegister { rounding: false } => (u, 9),
                    ArmSimdSaturatingKind::ShiftRegister { rounding: true } => (u, 11),
                    ArmSimdSaturatingKind::DoublingMultiplyHigh {
                        rounding,
                        lane: None,
                    } => (u32::from(rounding), 22),
                    _ => {
                        return Err(LowerError::UnsupportedOp {
                            op: "A64 saturating operation shape".to_string(),
                        });
                    }
                };
                register_and_form_fields
                    | 0x0e20_0400
                    | (u << 29)
                    | (size << 22)
                    | (rm << 16)
                    | (opcode << 11)
            }
        };
        self.emit(instruction);
        Ok(())
    }

    /// Lower signed/unsigned saturating packed integer add/sub (`SQADD`/`UQADD`/`SQSUB`/`UQSUB`).
    pub(super) fn lower_vaddsub_sat(
        &mut self,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        subtract: bool,
        signed: bool,
    ) -> Result<(), LowerError> {
        let rd = Self::fp_reg(dst)?;
        let rn = Self::fp_reg(src1)?;
        let rm = Self::fp_reg(src2)?;
        if elem == VecElementType::I64 && lanes == 1 {
            // Scalar SQADD/UQADD/SQSUB/UQSUB Dd, Dn, Dm.
            let u = u32::from(!signed);
            let opcode = if subtract { 0b00101 } else { 0b00001 };
            self.emit(
                0x5ee0_0400
                    | (u << 29)
                    | ((rm as u32) << 16)
                    | (opcode << 11)
                    | ((rn as u32) << 5)
                    | (rd as u32),
            );
            return Ok(());
        }
        let (q, size) = Self::simd_integer_shape(elem, lanes)?;
        let u = u32::from(!signed);
        let opcode = if subtract { 0b00101 } else { 0b00001 };
        self.emit_simd_three_same(rd, rn, rm, q, u, size, opcode);
        Ok(())
    }
}
