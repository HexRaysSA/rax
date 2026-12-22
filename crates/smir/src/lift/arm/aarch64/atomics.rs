//! Atomic read-modify-write and compare-and-swap.

use crate::lift::arm::aarch64::*;

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::*;
use crate::lift::{LiftContext, LiftError};
use rax_model_arm::decoder::{DecodedInsn, Mnemonic, Operand};

impl Aarch64Lifter {
    pub(super) fn lift_atomic_rmw(
        &self,
        insn: &DecodedInsn,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (rs, rt, mem) = match (
            insn.operands.get(0),
            insn.operands.get(1),
            insn.operands.get(2),
        ) {
            (Some(Operand::Reg(rs)), Some(Operand::Reg(rt)), Some(Operand::Mem(m))) => (rs, rt, m),
            _ => {
                return Err(LiftError::Internal(
                    "invalid atomic RMW operands".to_string(),
                ));
            }
        };

        let width = match (insn.raw >> 30) & 0x3 {
            0 => MemWidth::B1,
            1 => MemWidth::B2,
            2 => MemWidth::B4,
            _ => MemWidth::B8,
        };
        let order = match (((insn.raw >> 23) & 1) != 0, ((insn.raw >> 22) & 1) != 0) {
            (false, false) => MemoryOrder::Relaxed,
            (true, false) => MemoryOrder::Acquire,
            (false, true) => MemoryOrder::Release,
            (true, true) => MemoryOrder::AcqRel,
        };
        let atomic_op = match insn.mnemonic {
            Mnemonic::SWP | Mnemonic::SWPA | Mnemonic::SWPAL | Mnemonic::SWPL => AtomicOp::Swap,
            Mnemonic::LDADD | Mnemonic::LDADDA | Mnemonic::LDADDAL | Mnemonic::LDADDL => {
                AtomicOp::Add
            }
            Mnemonic::LDCLR => AtomicOp::And,
            Mnemonic::LDEOR => AtomicOp::Xor,
            Mnemonic::LDSET => AtomicOp::Or,
            Mnemonic::LDSMAX => AtomicOp::Max,
            Mnemonic::LDSMIN => AtomicOp::Min,
            Mnemonic::LDUMAX => AtomicOp::Umax,
            Mnemonic::LDUMIN => AtomicOp::Umin,
            _ => unreachable!(),
        };

        let dst = self.dst_reg(rt, ctx);
        let mut src = self.arm_reg(rs);
        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);

        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }

        if insn.mnemonic == Mnemonic::LDCLR {
            let inverted = ctx.alloc_vreg();
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Not {
                    dst: inverted,
                    src,
                    width: OpWidth::W64,
                },
            ));
            src = inverted;
        }

        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::AtomicRmw {
                dst,
                addr: self.indexed_access_addr(mem, addr),
                src,
                op: atomic_op,
                width,
                order,
            },
        ));

        Ok(())
    }

    pub(super) fn lift_cas(
        &self,
        insn: &DecodedInsn,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (compare, new_val, mem) = match (
            insn.operands.get(0),
            insn.operands.get(1),
            insn.operands.get(2),
        ) {
            (Some(Operand::Reg(compare)), Some(Operand::Reg(new_val)), Some(Operand::Mem(mem))) => {
                (compare, new_val, mem)
            }
            _ => return Err(LiftError::Internal("invalid CAS operands".to_string())),
        };

        let width = match (insn.raw >> 30) & 0x3 {
            0 => MemWidth::B1,
            1 => MemWidth::B2,
            2 => MemWidth::B4,
            _ => MemWidth::B8,
        };
        let order = match (((insn.raw >> 22) & 1) != 0, ((insn.raw >> 15) & 1) != 0) {
            (false, false) => MemoryOrder::Relaxed,
            (true, false) => MemoryOrder::Acquire,
            (false, true) => MemoryOrder::Release,
            (true, true) => MemoryOrder::AcqRel,
        };

        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);
        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }

        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Cas {
                dst: self.dst_reg(compare, ctx),
                success: ctx.alloc_vreg(),
                addr: self.indexed_access_addr(mem, addr),
                expected: self.arm_reg(compare),
                new_val: self.arm_reg(new_val),
                width,
                order,
            },
        ));

        Ok(())
    }
}
