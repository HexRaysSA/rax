//! memory.rs

use crate::lift::arm::aarch64::*;

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::*;
use crate::lift::{LiftContext, LiftError};
use rax_model_arm::decoder::{
    AddressingMode, DecodedInsn, FpRegSize, FpRegister, Operand, Register,
};

impl Aarch64Lifter {
    pub(crate) fn lift_load(
        &self,
        insn: &DecodedInsn,
        width: MemWidth,
        extend: SignExtend,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (rd, mem) = match (insn.operands.get(0), insn.operands.get(1)) {
            (Some(Operand::Reg(r)), Some(Operand::Mem(m))) => (r, m),
            (Some(Operand::Reg(r)), Some(Operand::Label(off))) => {
                let dst = self.dst_reg(r, ctx);
                let load_dst = if extend == SignExtend::Sign && !r.is_64bit {
                    ctx.alloc_vreg()
                } else {
                    dst
                };

                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::Load {
                        dst: load_dst,
                        addr: Address::PcRel {
                            offset: *off,
                            disp_size: DispSize::Auto,
                            base: None,
                        },
                        width,
                        sign: extend,
                    },
                ));
                if load_dst != dst {
                    ops.push(SmirOp::new(
                        OpId(ops.len() as u16),
                        pc,
                        OpKind::ZeroExtend {
                            dst,
                            src: load_dst,
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        },
                    ));
                }
                return Ok(());
            }
            _ => return Err(LiftError::Internal("invalid load operands".to_string())),
        };

        let dst = self.dst_reg(rd, ctx);
        let load_dst = if extend == SignExtend::Sign && !rd.is_64bit {
            ctx.alloc_vreg()
        } else {
            dst
        };
        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);

        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }

        if mem.mode == AddressingMode::PreIndex {
            self.handle_writeback(mem, pc, ops, ctx);
        }

        let load_addr = self.indexed_access_addr(mem, addr);

        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Load {
                dst: load_dst,
                addr: load_addr,
                width,
                sign: extend,
            },
        ));
        if load_dst != dst {
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::ZeroExtend {
                    dst,
                    src: load_dst,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                },
            ));
        }

        if mem.mode == AddressingMode::PostIndex {
            self.handle_writeback(mem, pc, ops, ctx);
        }

        Ok(())
    }

    pub(crate) fn lift_store(
        &self,
        insn: &DecodedInsn,
        width: MemWidth,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (rt, mem) = match (insn.operands.get(0), insn.operands.get(1)) {
            (Some(Operand::Reg(r)), Some(Operand::Mem(m))) => (r, m),
            _ => return Err(LiftError::Internal("invalid store operands".to_string())),
        };

        let src = self.arm_reg(rt);
        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);

        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }

        if mem.mode == AddressingMode::PreIndex {
            self.handle_writeback(mem, pc, ops, ctx);
        }

        let store_addr = self.indexed_access_addr(mem, addr);

        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Store {
                src,
                addr: store_addr,
                width,
            },
        ));

        if mem.mode == AddressingMode::PostIndex {
            self.handle_writeback(mem, pc, ops, ctx);
        }

        Ok(())
    }

    pub(crate) fn lift_atomic_load(
        &self,
        insn: &DecodedInsn,
        width: MemWidth,
        extend: SignExtend,
        order: MemoryOrder,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (rd, mem) = match (insn.operands.get(0), insn.operands.get(1)) {
            (Some(Operand::Reg(r)), Some(Operand::Mem(m))) => (r, m),
            _ => {
                return Err(LiftError::Internal(
                    "invalid atomic-load operands".to_string(),
                ));
            }
        };

        let dst = self.dst_reg(rd, ctx);
        let load_dst = if extend == SignExtend::Sign {
            ctx.alloc_vreg()
        } else {
            dst
        };
        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);
        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }
        let load_addr = self.indexed_access_addr(mem, addr);

        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::AtomicLoad {
                dst: load_dst,
                addr: load_addr,
                width,
                order,
            },
        ));

        if extend == SignExtend::Sign {
            let from_width = width.to_op_width().unwrap_or(OpWidth::W32);
            let sign_dst = if rd.is_64bit { dst } else { ctx.alloc_vreg() };
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::SignExtend {
                    dst: sign_dst,
                    src: load_dst,
                    from_width,
                    to_width: OpWidth::W64,
                },
            ));
            if !rd.is_64bit {
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    pc,
                    OpKind::ZeroExtend {
                        dst,
                        src: sign_dst,
                        from_width: OpWidth::W32,
                        to_width: OpWidth::W64,
                    },
                ));
            }
        }

        Ok(())
    }

    pub(crate) fn lift_atomic_store(
        &self,
        insn: &DecodedInsn,
        width: MemWidth,
        order: MemoryOrder,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (rt, mem) = match (insn.operands.get(0), insn.operands.get(1)) {
            (Some(Operand::Reg(r)), Some(Operand::Mem(m))) => (r, m),
            _ => {
                return Err(LiftError::Internal(
                    "invalid atomic-store operands".to_string(),
                ));
            }
        };

        let src = self.arm_reg(rt);
        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);
        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }
        let store_addr = self.indexed_access_addr(mem, addr);

        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::AtomicStore {
                src,
                addr: store_addr,
                width,
                order,
            },
        ));

        Ok(())
    }

    pub(crate) fn lift_load_exclusive(
        &self,
        insn: &DecodedInsn,
        width: MemWidth,
        order: MemoryOrder,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (rd, mem) = match (insn.operands.get(0), insn.operands.get(1)) {
            (Some(Operand::Reg(r)), Some(Operand::Mem(m))) => (r, m),
            _ => {
                return Err(LiftError::Internal(
                    "invalid load-exclusive operands".to_string(),
                ));
            }
        };

        let dst = self.dst_reg(rd, ctx);
        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);

        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }

        let load_addr = self.indexed_access_addr(mem, addr);

        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::LoadExclusive {
                dst,
                addr: load_addr,
                width,
                order,
            },
        ));

        Ok(())
    }

    pub(crate) fn lift_store_exclusive(
        &self,
        insn: &DecodedInsn,
        width: MemWidth,
        order: MemoryOrder,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (status, src, mem) = match (
            insn.operands.get(0),
            insn.operands.get(1),
            insn.operands.get(2),
        ) {
            (Some(Operand::Reg(status)), Some(Operand::Reg(src)), Some(Operand::Mem(mem))) => {
                (status, src, mem)
            }
            _ => {
                return Err(LiftError::Internal(
                    "invalid store-exclusive operands".to_string(),
                ));
            }
        };

        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);
        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }

        let store_addr = self.indexed_access_addr(mem, addr);

        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::StoreExclusive {
                status: self.dst_reg(status, ctx),
                src: self.arm_reg(src),
                addr: store_addr,
                width,
                order,
            },
        ));

        Ok(())
    }

    /// Width of each register in a general-purpose pair access.
    fn gpr_pair_width(first: &Register) -> MemWidth {
        if first.is_64bit {
            MemWidth::B8
        } else {
            MemWidth::B4
        }
    }

    /// Width of each register in a SIMD&FP pair access. The encoding has S, D,
    /// and Q forms only.
    fn fp_pair_width(first: &FpRegister, pc: u64) -> Result<MemWidth, LiftError> {
        match first.size {
            FpRegSize::S => Ok(MemWidth::B4),
            FpRegSize::D => Ok(MemWidth::B8),
            FpRegSize::Q => Ok(MemWidth::B16),
            other => Err(LiftError::Unsupported {
                addr: pc,
                mnemonic: format!("SIMD {other:?} register pair"),
            }),
        }
    }

    pub(crate) fn lift_load_pair(
        &self,
        insn: &DecodedInsn,
        extend: SignExtend,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (dst1, dst2, width, mem) = match (
            insn.operands.get(0),
            insn.operands.get(1),
            insn.operands.get(2),
        ) {
            (Some(Operand::Reg(r1)), Some(Operand::Reg(r2)), Some(Operand::Mem(m))) => (
                self.dst_reg(r1, ctx),
                self.dst_reg(r2, ctx),
                Self::gpr_pair_width(r1),
                m,
            ),
            (Some(Operand::FpReg(r1)), Some(Operand::FpReg(r2)), Some(Operand::Mem(m)))
                if extend == SignExtend::Zero =>
            {
                // `Rt == Rt2` is CONSTRAINED UNPREDICTABLE for a load, and the
                // interpreter selects UNDEFINED. Leave it at the frontier.
                if r1.num == r2.num {
                    return Err(LiftError::Unsupported {
                        addr: pc,
                        mnemonic: format!("SIMD load pair with equal destinations V{}", r1.num),
                    });
                }
                (
                    Self::fp_vreg(r1),
                    Self::fp_vreg(r2),
                    Self::fp_pair_width(r1, pc)?,
                    m,
                )
            }
            _ => return Err(LiftError::Internal("invalid LDP operands".to_string())),
        };
        let offset2 = i64::from(width.bytes());

        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);

        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }

        if mem.mode == AddressingMode::PreIndex {
            self.handle_writeback(mem, pc, ops, ctx);
        }

        let load_addr = self.indexed_access_addr(mem, addr);

        if extend == SignExtend::Zero {
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::LoadPair {
                    dst1,
                    dst2,
                    addr: load_addr,
                    width,
                },
            ));
        } else {
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Load {
                    dst: dst1,
                    addr: load_addr.clone(),
                    width,
                    sign: extend,
                },
            ));

            let addr2 = match &load_addr {
                Address::Direct(base) => Address::BaseOffset {
                    base: *base,
                    offset: offset2,
                    disp_size: DispSize::Auto,
                },
                Address::BaseOffset {
                    base,
                    offset,
                    disp_size,
                } => Address::BaseOffset {
                    base: *base,
                    offset: *offset + offset2,
                    disp_size: *disp_size,
                },
                _ => load_addr,
            };

            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Load {
                    dst: dst2,
                    addr: addr2,
                    width,
                    sign: extend,
                },
            ));
        }

        if mem.mode == AddressingMode::PostIndex {
            self.handle_writeback(mem, pc, ops, ctx);
        }

        Ok(())
    }

    pub(crate) fn lift_store_pair(
        &self,
        insn: &DecodedInsn,
        pc: u64,
        ops: &mut Vec<SmirOp>,
        ctx: &mut LiftContext,
    ) -> Result<(), LiftError> {
        let (src1, src2, width, mem) = match (
            insn.operands.get(0),
            insn.operands.get(1),
            insn.operands.get(2),
        ) {
            (Some(Operand::Reg(r1)), Some(Operand::Reg(r2)), Some(Operand::Mem(m))) => (
                self.arm_reg(r1),
                self.arm_reg(r2),
                Self::gpr_pair_width(r1),
                m,
            ),
            (Some(Operand::FpReg(r1)), Some(Operand::FpReg(r2)), Some(Operand::Mem(m))) => (
                Self::fp_vreg(r1),
                Self::fp_vreg(r2),
                Self::fp_pair_width(r1, pc)?,
                m,
            ),
            _ => return Err(LiftError::Internal("invalid STP operands".to_string())),
        };

        let (addr, pre_ops) = self.mem_to_addr(mem, ctx);

        for mut op in pre_ops {
            op.id = OpId(ops.len() as u16);
            ops.push(op);
        }

        if mem.mode == AddressingMode::PreIndex {
            self.handle_writeback(mem, pc, ops, ctx);
        }

        let store_addr = self.indexed_access_addr(mem, addr);

        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::StorePair {
                src1,
                src2,
                addr: store_addr,
                width,
            },
        ));

        if mem.mode == AddressingMode::PostIndex {
            self.handle_writeback(mem, pc, ops, ctx);
        }

        Ok(())
    }
}
