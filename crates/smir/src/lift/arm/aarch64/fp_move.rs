//! Lifting of FMOV (register and general) and FCSEL.
//!
//! These instructions copy bits without FP arithmetic, so each is lane moves
//! through a scalar temporary. The scalar forms write `V[d]`, which clears the
//! destination above the copied element: a one-lane `VBroadcast` states that.
//! `Mov` and `CMove` operate on integer registers and do not describe the upper
//! half of a vector register.

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Condition, OpWidth, SignExtend, VReg, VecElementType};
use crate::lift::{LiftContext, LiftError};
use rax_model_arm::decoder::{DecodedInsn, FpRegSize, FpRegister, Operand, Register};

use super::Aarch64Lifter;

impl Aarch64Lifter {
    /// Lift the scalar FMOV forms that copy a register.
    ///
    /// Operands are the destination and the source. The two D[1] forms carry
    /// the element index as a third operand.
    pub(super) fn lift_fp_move(
        &self,
        insn: &DecodedInsn,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let lane = match insn.operands.get(2) {
            None => None,
            Some(Operand::Imm(index)) => Some(index.effective_value() as u8),
            Some(_) => return Err(LiftError::Internal("invalid FMOV element".to_string())),
        };
        match (insn.operands.first(), insn.operands.get(1), lane) {
            (Some(Operand::FpReg(rd)), Some(Operand::FpReg(rn)), None) => {
                let elem = Self::scalar_fp_element(rd.size, pc)?;
                let value = Self::extract_scalar_fp(rn, elem, pc, ops, ctx);
                Self::write_scalar_fp(rd, value, elem, pc, ops);
            }
            (Some(Operand::Reg(rd)), Some(Operand::FpReg(rn)), lane) => {
                let elem = Self::scalar_fp_element(rn.size, pc)?;
                let dst = self.dst_reg(rd, ctx);
                let kind = OpKind::VExtractLane {
                    dst,
                    vec: Self::fp_vreg(rn),
                    lane: lane.unwrap_or(0),
                    elem,
                    sign: SignExtend::Zero,
                };
                Self::push_lifted_op(ops, pc, kind);
            }
            (Some(Operand::FpReg(rd)), Some(Operand::Reg(rn)), None) => {
                let elem = Self::scalar_fp_element(rd.size, pc)?;
                Self::write_scalar_fp(rd, self.arm_reg(rn), elem, pc, ops);
            }
            (Some(Operand::FpReg(rd)), Some(Operand::Reg(rn)), Some(lane)) => {
                self.insert_upper_element(rd, rn, lane, pc, ops);
            }
            _ => return Err(LiftError::Internal("invalid FMOV operands".to_string())),
        }
        Ok(())
    }

    /// Lift FCSEL. Both sources are read before the destination is written, so
    /// it may name either of them.
    pub(super) fn lift_fp_conditional_select(
        &self,
        insn: &DecodedInsn,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let [
            Operand::FpReg(rd),
            Operand::FpReg(rn),
            Operand::FpReg(rm),
            Operand::Cond(cond),
        ] = insn.operands.as_slice()
        else {
            return Err(LiftError::Internal("invalid FCSEL operands".to_string()));
        };
        let elem = Self::scalar_fp_element(rd.size, pc)?;
        let result = match self.arm_cond(*cond) {
            // AL and NV both hold, so Vm is never selected.
            Condition::Always => Self::extract_scalar_fp(rn, elem, pc, ops, ctx),
            cond => {
                let result = Self::extract_scalar_fp(rm, elem, pc, ops, ctx);
                let selected = Self::extract_scalar_fp(rn, elem, pc, ops, ctx);
                let kind = OpKind::CMove {
                    dst: result,
                    src: selected,
                    cond,
                    width: OpWidth::W64,
                };
                Self::push_lifted_op(ops, pc, kind);
                result
            }
        };
        Self::write_scalar_fp(rd, result, elem, pc, ops);
        Ok(())
    }

    fn scalar_fp_element(size: FpRegSize, pc: u64) -> Result<VecElementType, LiftError> {
        match size {
            FpRegSize::H => Ok(VecElementType::I16),
            FpRegSize::S => Ok(VecElementType::I32),
            FpRegSize::D => Ok(VecElementType::I64),
            other => Err(LiftError::Unsupported {
                addr: pc,
                mnemonic: format!("scalar FP move of {other:?}"),
            }),
        }
    }

    /// Copy the low element of an FP register, zero-extended, to a temporary.
    fn extract_scalar_fp(
        source: &FpRegister,
        elem: VecElementType,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> VReg {
        let value = ctx.alloc_vreg();
        let kind = OpKind::VExtractLane {
            dst: value,
            vec: Self::fp_vreg(source),
            lane: 0,
            elem,
            sign: SignExtend::Zero,
        };
        Self::push_lifted_op(ops, pc, kind);
        value
    }

    /// Write the low element of an FP register and clear the rest of it.
    fn write_scalar_fp(
        destination: &FpRegister,
        value: VReg,
        elem: VecElementType,
        pc: u64,
        ops: &mut Vec<SmirOp>,
    ) {
        let kind = OpKind::VBroadcast {
            dst: Self::fp_vreg(destination),
            scalar: value,
            elem,
            lanes: 1,
        };
        Self::push_lifted_op(ops, pc, kind);
    }

    /// Write one doubleword of a vector register and keep the other one.
    fn insert_upper_element(
        &self,
        destination: &FpRegister,
        source: &Register,
        lane: u8,
        pc: u64,
        ops: &mut Vec<SmirOp>,
    ) {
        let vector = Self::fp_vreg(destination);
        let kind = OpKind::VInsertLane {
            dst: vector,
            vec: vector,
            scalar: self.arm_reg(source),
            lane,
            elem: VecElementType::I64,
        };
        Self::push_lifted_op(ops, pc, kind);
    }
}
