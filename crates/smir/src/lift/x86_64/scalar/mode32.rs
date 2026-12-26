//! Legacy 32-bit compatibility/protected-mode (`X86LiftMode::Mode32`) scalar
//! instruction lifting: `PUSHA`/`POPA`, `ARPL`, `BOUND`, and `INTO`.

use crate::ir::TrapKind;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Condition, MemWidth, OpId, OpWidth, SignExtend, SrcOperand, VReg};
use crate::lift::x86_64::{X86_64Lifter, X86Prefix, decode_modrm};
use crate::lift::{ControlFlow, LiftContext, LiftError, LiftResult};

impl X86_64Lifter {
    /// Lift Mode32 `PUSHA`/`PUSHAD` (`60`).
    ///
    /// All eight stores target `[ESP - (k+1)*step]` relative to the pre-push
    /// `ESP` so the 5th slot naturally stores the pre-push `ESP` and any `#PF`
    /// leaves `ESP` uncommitted.
    pub(crate) fn lift_pusha(&self, prefix: &X86Prefix, pc: u64) -> Result<LiftResult, LiftError> {
        if prefix.lock {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: vec![0x60],
            });
        }
        let width = prefix.op_width();
        let mem_width = if width == OpWidth::W16 {
            MemWidth::B2
        } else {
            MemWidth::B4
        };
        let step = i64::from(mem_width.bytes());
        let stack_w = self.stack_pointer_width(prefix);
        // Architectural push order: (E)AX, (E)CX, (E)DX, (E)BX, orig (E)SP, (E)BP, (E)SI, (E)DI.
        let order = [0u8, 1, 2, 3, 4, 5, 6, 7];
        let mut ops = Vec::with_capacity(9);
        for (i, &reg) in order.iter().enumerate() {
            let offset = -((i as i64 + 1) * step);
            let addr = self.stack_address_offset(prefix, offset);
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Store {
                    src: self.gpr(reg),
                    addr,
                    width: mem_width,
                },
            ));
        }
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Sub {
                dst: self.rsp(),
                src1: self.rsp(),
                src2: SrcOperand::Imm(8 * step),
                width: stack_w,
                flags: FlagUpdate::None,
            },
        ));
        Ok(LiftResult::fallthrough(ops, prefix.cursor))
    }

    /// Lift Mode32 `POPA`/`POPAD` (`61`).
    ///
    /// Loads all seven restored slots into virtual temporaries before writing
    /// any architectural register so any `#PF` leaves all GPRs and `ESP`
    /// unmodified. Stages `(E)BP` through `EAX` before committing `EAX` so
    /// 16-bit `POPA` preserves bits `[31:16]` of both `EBP` and `EAX` while
    /// keeping the state-backed `Rbp` move on the architectural-GPR fast path.
    pub(crate) fn lift_popa(
        &self,
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.lock {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: vec![0x61],
            });
        }
        let width = prefix.op_width();
        let mem_width = if width == OpWidth::W16 {
            MemWidth::B2
        } else {
            MemWidth::B4
        };
        let step = i64::from(mem_width.bytes());
        let stack_w = self.stack_pointer_width(prefix);

        // Stack layout from [ESP+0]: DI(0), SI(1), BP(2), skip SP(3), BX(4), DX(5), CX(6), AX(7).
        let slots: [(i64, u8); 7] = [
            (0, 7), // EDI
            (1, 6), // ESI
            (2, 5), // EBP
            (4, 3), // EBX
            (5, 2), // EDX
            (6, 1), // ECX
            (7, 0), // EAX
        ];
        let mut ops = Vec::with_capacity(16);
        let mut loaded: Vec<(u8, VReg)> = Vec::with_capacity(7);
        let mut tmp_bp = None;
        for &(slot, reg) in &slots {
            let tmp = ctx.alloc_vreg();
            let addr = self.stack_address_offset(prefix, slot * step);
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Load {
                    dst: tmp,
                    addr,
                    width: mem_width,
                    sign: SignExtend::Zero,
                },
            ));
            if reg == 5 {
                tmp_bp = Some(tmp);
            } else {
                loaded.push((reg, tmp));
            }
        }
        // Stage (E)BP through EAX -> EBP (both architectural X86 GPRs) so W16
        // preserves bits [31:16] of RBP and satisfies `mov_touches_state_backed_gpr`.
        // EAX is then overwritten with its own popped value at the end of `loaded`.
        if let Some(bp_val) = tmp_bp {
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Mov {
                    dst: self.gpr(0),
                    src: SrcOperand::Reg(bp_val),
                    width,
                },
            ));
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Mov {
                    dst: self.gpr(5),
                    src: SrcOperand::Reg(self.gpr(0)),
                    width,
                },
            ));
        }
        for (reg, tmp) in loaded {
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                pc,
                OpKind::Mov {
                    dst: self.gpr(reg),
                    src: SrcOperand::Reg(tmp),
                    width,
                },
            ));
        }
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Add {
                dst: self.rsp(),
                src1: self.rsp(),
                src2: SrcOperand::Imm(8 * step),
                width: stack_w,
                flags: FlagUpdate::None,
            },
        ));
        Ok(LiftResult::fallthrough(ops, prefix.cursor))
    }

    /// Lift Mode32 `ARPL r/m16, r16` (`63 /r`).
    pub(crate) fn lift_arpl(
        &self,
        bytes: &[u8],
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.lock {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: vec![0x63],
            });
        }
        let modrm = decode_modrm(bytes, prefix, pc)?;
        let bytes_consumed = prefix.cursor + modrm.bytes_consumed;
        let next_pc = pc.wrapping_add(bytes_consumed as u64);

        let mut ops = Vec::with_capacity(18);
        let push = |ops: &mut Vec<SmirOp>, kind: OpKind| {
            ops.push(SmirOp::new(OpId(ops.len() as u16), pc, kind));
        };

        let flags_in = ctx.alloc_vreg();
        push(&mut ops, OpKind::ReadFlags { dst: flags_in });

        let (dest_val, mem_addr) = if modrm.is_memory {
            let (addr, pre_ops) = self.x86_addr_to_smir(modrm.addr.as_ref().unwrap(), next_pc, ctx);
            ops.extend(pre_ops);
            let loaded = ctx.alloc_vreg();
            push(
                &mut ops,
                OpKind::Load {
                    dst: loaded,
                    addr: addr.clone(),
                    width: MemWidth::B2,
                    sign: SignExtend::Zero,
                },
            );
            (loaded, Some(addr))
        } else {
            let masked = ctx.alloc_vreg();
            push(
                &mut ops,
                OpKind::And {
                    dst: masked,
                    src1: self.gpr(modrm.rm),
                    src2: SrcOperand::Imm(0xFFFF),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            );
            (masked, None)
        };

        let src_rpl = ctx.alloc_vreg();
        push(
            &mut ops,
            OpKind::And {
                dst: src_rpl,
                src1: self.gpr(modrm.reg),
                src2: SrcOperand::Imm(3),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let dest_rpl = ctx.alloc_vreg();
        push(
            &mut ops,
            OpKind::And {
                dst: dest_rpl,
                src1: dest_val,
                src2: SrcOperand::Imm(3),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        // The sign of the difference tells whether the RPL increases. The store
        // can fault, so no operation in front of it changes the flags.
        let difference = ctx.alloc_vreg();
        push(
            &mut ops,
            OpKind::Sub {
                dst: difference,
                src1: dest_rpl,
                src2: SrcOperand::Reg(src_rpl),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let adjusted = ctx.alloc_vreg();
        push(
            &mut ops,
            OpKind::Shr {
                dst: adjusted,
                src: difference,
                amount: SrcOperand::Imm(63),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let dest_hi = ctx.alloc_vreg();
        push(
            &mut ops,
            OpKind::And {
                dst: dest_hi,
                src1: dest_val,
                src2: SrcOperand::Imm(0xFFFC),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let adjusted_val = ctx.alloc_vreg();
        push(
            &mut ops,
            OpKind::Or {
                dst: adjusted_val,
                src1: dest_hi,
                src2: SrcOperand::Reg(src_rpl),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        if let Some(addr) = mem_addr {
            // An operand that does not change is not written.
            push(
                &mut ops,
                OpKind::PredStore {
                    src: SrcOperand::Reg(adjusted_val),
                    cond: adjusted,
                    addr,
                    width: MemWidth::B2,
                },
            );
        } else {
            let final_val = ctx.alloc_vreg();
            push(
                &mut ops,
                OpKind::Select {
                    dst: final_val,
                    cond: adjusted,
                    src_true: adjusted_val,
                    src_false: dest_val,
                    width: OpWidth::W64,
                },
            );
            push(
                &mut ops,
                OpKind::Mov {
                    dst: self.gpr(modrm.rm),
                    src: SrcOperand::Reg(final_val),
                    width: OpWidth::W16,
                },
            );
        }

        // Set ZF = adjusted, preserve every other flag.
        let zf_bit = ctx.alloc_vreg();
        push(
            &mut ops,
            OpKind::Shl {
                dst: zf_bit,
                src: adjusted,
                amount: SrcOperand::Imm(6),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let preserved = ctx.alloc_vreg();
        push(
            &mut ops,
            OpKind::And {
                dst: preserved,
                src1: flags_in,
                src2: SrcOperand::Imm(!0x40i64),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        let flags_out = ctx.alloc_vreg();
        push(
            &mut ops,
            OpKind::Or {
                dst: flags_out,
                src1: preserved,
                src2: SrcOperand::Reg(zf_bit),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        push(&mut ops, OpKind::WriteFlags { src: flags_out });

        Ok(LiftResult::fallthrough(ops, bytes_consumed))
    }

    /// Lift Mode32 `BOUND r16/32, m16&16/32&32` (`62 /r`).
    ///
    /// Loads signed `(lower, upper)` bounds, checks `index < lower || index > upper`,
    /// restores guest `RFLAGS`, and conditionally traps with `TrapKind::Bounds` (`#BR`).
    pub(crate) fn lift_bound(
        &self,
        bytes: &[u8],
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.lock {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: vec![0x62],
            });
        }
        let modrm = decode_modrm(bytes, prefix, pc)?;
        let bytes_consumed = prefix.cursor + modrm.bytes_consumed;
        if !modrm.is_memory {
            return Ok(LiftResult {
                ops: Vec::new(),
                bytes_consumed,
                control_flow: ControlFlow::Trap {
                    kind: TrapKind::InvalidOpcode,
                },
                branch_targets: Vec::new(),
            });
        }

        let width = prefix.op_width(); // W16 or W32
        let mem_width = if width == OpWidth::W16 {
            MemWidth::B2
        } else {
            MemWidth::B4
        };
        let elem_bytes = i64::from(mem_width.bytes());
        let next_pc = pc.wrapping_add(bytes_consumed as u64);

        let x86_addr_lo = modrm.addr.as_ref().unwrap();
        let mut x86_addr_hi = x86_addr_lo.clone();
        x86_addr_hi.disp = x86_addr_hi.disp.wrapping_add(elem_bytes);

        let mut ops = Vec::with_capacity(14);
        let (addr_lo, pre_lo) = self.x86_addr_to_smir(x86_addr_lo, next_pc, ctx);
        ops.extend(pre_lo);
        let lower = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Load {
                dst: lower,
                addr: addr_lo,
                width: mem_width,
                sign: SignExtend::Zero,
            },
        ));
        let (addr_hi, pre_hi) = self.x86_addr_to_smir(&x86_addr_hi, next_pc, ctx);
        ops.extend(pre_hi);
        let upper = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Load {
                dst: upper,
                addr: addr_hi,
                width: mem_width,
                sign: SignExtend::Zero,
            },
        ));

        let saved_flags = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::ReadFlags { dst: saved_flags },
        ));
        let idx_reg = self.gpr(modrm.reg);
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Cmp {
                src1: idx_reg,
                src2: SrcOperand::Reg(lower),
                width,
            },
        ));
        let below = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::SetCC {
                dst: below,
                cond: Condition::Slt,
                width: OpWidth::W64,
            },
        ));
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Cmp {
                src1: idx_reg,
                src2: SrcOperand::Reg(upper),
                width,
            },
        ));
        let above = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::SetCC {
                dst: above,
                cond: Condition::Sgt,
                width: OpWidth::W64,
            },
        ));
        let out_of_bounds = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Or {
                dst: out_of_bounds,
                src1: below,
                src2: SrcOperand::Reg(above),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        ));
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::WriteFlags { src: saved_flags },
        ));

        Ok(LiftResult {
            ops,
            bytes_consumed,
            control_flow: ControlFlow::CondTrap {
                cond: out_of_bounds,
                kind: TrapKind::Bounds,
                fallthrough: next_pc,
            },
            branch_targets: vec![next_pc],
        })
    }

    /// Lift Mode32 `INTO` (`CE`): conditionally trap with `TrapKind::Overflow` (`INT 4`) when `OF=1`.
    pub(crate) fn lift_into(
        &self,
        prefix: &X86Prefix,
        pc: u64,
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if prefix.lock {
            return Err(LiftError::InvalidEncoding {
                addr: pc,
                bytes: vec![0xCE],
            });
        }
        let next_pc = pc.wrapping_add(prefix.cursor as u64);
        let cond = ctx.alloc_vreg();
        // Trailing `TestCondition` folds directly into native `JO` without
        // touching any register or modifying RFLAGS.
        let ops = vec![SmirOp::new(
            OpId(0),
            pc,
            OpKind::TestCondition {
                dst: cond,
                cond: Condition::Overflow,
            },
        )];
        Ok(LiftResult {
            ops,
            bytes_consumed: prefix.cursor,
            control_flow: ControlFlow::CondTrap {
                cond,
                kind: TrapKind::Overflow,
                fallthrough: next_pc,
            },
            branch_targets: vec![next_pc],
        })
    }
}
