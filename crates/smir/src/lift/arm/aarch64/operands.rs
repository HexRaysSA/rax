//! Operand conversion and register writeback.

use crate::lift::arm::aarch64::*;

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::*;
use crate::lift::{LiftContext, LiftError};
use rax_model_arm::decoder::{
    AddressingMode, DecodedInsn, FpRegSize, FpRegister, MemOffset, MemOperand, Operand, Register,
};

impl Aarch64Lifter {
    /// Create a new AArch64 lifter
    pub fn new() -> Self {
        Aarch64Lifter {
            strict: false,
            memory_tagging: false,
            alternate_fp: true,
        }
    }

    /// Create a lifter in strict mode
    pub fn strict() -> Self {
        Aarch64Lifter {
            strict: true,
            ..Self::new()
        }
    }

    /// Whether the CPU has FEAT_AFP, which is the default. Without it, `MSR FPCR`
    /// clears FPCR.{NEP, AH, FIZ}, which are RES0 (Arm DDI 0487, FPCR). The host
    /// may have the feature.
    pub fn set_alternate_fp(&mut self, enabled: bool) {
        self.alternate_fp = enabled;
    }

    /// Whether the CPU has allocation tags. Without them, which is the default,
    /// `ADDG` and `SUBG` clear the tag. [`LiftContext::aarch64_features`]
    /// overrides this.
    pub fn set_memory_tagging(&mut self, enabled: bool) {
        self.memory_tagging = enabled;
    }

    // ========================================================================
    // Register Conversion
    // ========================================================================

    /// Convert ARM register to VReg
    pub(super) fn arm_reg(&self, reg: &Register) -> VReg {
        if reg.is_sp {
            VReg::Arch(ArchReg::Arm(ArmReg::Sp))
        } else if reg.num == 31 && !reg.is_sp {
            // XZR/WZR reads as zero
            VReg::Imm(0)
        } else {
            VReg::Arch(ArchReg::Arm(ArmReg::X(reg.num)))
        }
    }

    /// Get the width for an ARM register operand
    pub(super) fn reg_width(&self, reg: &Register) -> OpWidth {
        if reg.is_64bit {
            OpWidth::W64
        } else {
            OpWidth::W32
        }
    }

    /// Handle pre/post-index writeback for memory operand
    pub(super) fn handle_writeback(
        &self,
        mem: &MemOperand,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        _ctx: &mut LiftContext,
    ) {
        let offset = match &mem.offset {
            MemOffset::Imm(off) => *off,
            _ => return,
        };

        match mem.mode {
            AddressingMode::PreIndex | AddressingMode::PostIndex => {
                let width = self.reg_width(&mem.base);
                let base_reg = self.arm_reg(&mem.base);

                if matches!(base_reg, VReg::Imm(_)) {
                    return;
                }

                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::Add {
                        dst: base_reg,
                        src1: base_reg,
                        src2: SrcOperand::Imm(offset),
                        width,
                        flags: FlagUpdate::None,
                    },
                ));
            }
            AddressingMode::Offset => {}
        }
    }

    pub(super) fn materialize_src_operand(
        &self,
        src: SrcOperand,
        width: OpWidth,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> VReg {
        match src {
            SrcOperand::Reg(reg) => reg,
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => VReg::Imm(value),
            src => {
                let tmp = ctx.alloc_vreg();
                Self::push_lifted_op(
                    ops,
                    pc,
                    OpKind::Mov {
                        dst: tmp,
                        src,
                        width,
                    },
                );
                tmp
            }
        }
    }

    /// Get destination VReg from operand, handling XZR/WZR writes
    pub(super) fn dst_reg(&self, reg: &Register, ctx: &mut LiftContext) -> VReg {
        if reg.num == 31 && !reg.is_sp {
            ctx.alloc_vreg()
        } else if reg.is_sp {
            VReg::Arch(ArchReg::Arm(ArmReg::Sp))
        } else {
            VReg::Arch(ArchReg::Arm(ArmReg::X(reg.num)))
        }
    }

    /// Address of a load (literal). The base is the instruction's own PC, which
    /// differs from the PC at which its block was entered.
    pub(super) fn literal_address(pc: u64, offset: i64) -> Address {
        Address::PcRel {
            offset,
            disp_size: DispSize::Auto,
            base: Some(pc),
        }
    }

    pub(super) fn push_lifted_op(ops: &mut Vec<SmirOp>, pc: u64, kind: OpKind) {
        ops.push(SmirOp::new(OpId(ops.len() as u16), pc, kind));
    }

    pub(super) fn widen_w_to_x(
        &self,
        ops: &mut Vec<SmirOp>,
        pc: u64,
        ctx: &mut LiftContext,
        src: &Register,
        signed: bool,
    ) -> VReg {
        let dst = ctx.alloc_vreg();
        let kind = if signed {
            OpKind::SignExtend {
                dst,
                src: self.arm_reg(src),
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            }
        } else {
            OpKind::ZeroExtend {
                dst,
                src: self.arm_reg(src),
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            }
        };
        Self::push_lifted_op(ops, pc, kind);
        dst
    }

    // ========================================================================
    // FP Helpers
    // ========================================================================

    pub(super) fn fp_vreg(reg: &FpRegister) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::V(reg.num)))
    }

    pub(super) fn fp_precision(size: &FpRegSize) -> FpPrecision {
        match size {
            FpRegSize::S => FpPrecision::F32,
            FpRegSize::D => FpPrecision::F64,
            FpRegSize::H => FpPrecision::F16,
            _ => FpPrecision::F32,
        }
    }

    // ========================================================================
    // Helper Methods
    // ========================================================================

    pub(super) fn parse_arith_operands(
        &self,
        insn: &DecodedInsn,
        ctx: &mut LiftContext,
    ) -> Result<(VReg, VReg, SrcOperand, OpWidth), LiftError> {
        let rd = match insn.operands.get(0) {
            Some(Operand::Reg(r)) => r,
            _ => return Err(LiftError::Internal("missing rd".to_string())),
        };

        let rn = match insn.operands.get(1) {
            Some(Operand::Reg(r)) => r,
            _ => return Err(LiftError::Internal("missing rn".to_string())),
        };

        let src2 = self.parse_operand2(insn, 2, ctx)?;

        Ok((
            self.dst_reg(rd, ctx),
            self.arm_reg(rn),
            src2,
            self.reg_width(rd),
        ))
    }

    pub(super) fn parse_operand2(
        &self,
        insn: &DecodedInsn,
        idx: usize,
        _ctx: &mut LiftContext,
    ) -> Result<SrcOperand, LiftError> {
        match insn.operands.get(idx) {
            Some(Operand::Reg(r)) => Ok(SrcOperand::Reg(self.arm_reg(r))),
            Some(Operand::Imm(imm)) => Ok(SrcOperand::Imm(imm.effective_value())),
            Some(Operand::ShiftedReg(sr)) => {
                let amount = sr.immediate_amount().ok_or_else(|| {
                    LiftError::Internal("A64 operand has register-specified shift".to_string())
                })?;
                Ok(SrcOperand::Shifted {
                    reg: self.arm_reg(&sr.reg),
                    shift: self.arm_shift(sr.shift_type),
                    amount,
                })
            }
            Some(Operand::ExtendedReg(er)) => Ok(SrcOperand::Extended {
                reg: self.arm_reg(&er.reg),
                extend: self.arm_extend(er.extend_type),
                shift: er.shift,
            }),
            _ => Err(LiftError::Internal("invalid operand2".to_string())),
        }
    }

    pub(super) fn operand_to_src(
        &self,
        op: &Operand,
        _ctx: &mut LiftContext,
    ) -> Result<SrcOperand, LiftError> {
        match op {
            Operand::Reg(r) => Ok(SrcOperand::Reg(self.arm_reg(r))),
            Operand::Imm(imm) => Ok(SrcOperand::Imm(imm.effective_value())),
            Operand::ShiftedReg(sr) => {
                let amount = sr.immediate_amount().ok_or_else(|| {
                    LiftError::Internal("A64 operand has register-specified shift".to_string())
                })?;
                Ok(SrcOperand::Shifted {
                    reg: self.arm_reg(&sr.reg),
                    shift: self.arm_shift(sr.shift_type),
                    amount,
                })
            }
            Operand::ExtendedReg(er) => Ok(SrcOperand::Extended {
                reg: self.arm_reg(&er.reg),
                extend: self.arm_extend(er.extend_type),
                shift: er.shift,
            }),
            _ => Err(LiftError::Internal("invalid operand".to_string())),
        }
    }
}
