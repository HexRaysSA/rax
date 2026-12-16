//! Translate interrupt mask arithmetic to ordinary 32-bit SMIR. Keep
//! every potentially addressed thread explicit so a lifted packet is
//! valid for any supported core count, including a one-thread board.
use super::*;
use crate::isa::hexagon::decode::{InterruptOperation, SupervisorTransfer};
use crate::isa::hexagon::hardware::MAX_THREADS;
use crate::smir::ir::ops::HexagonSupervisorOp::{Read, ReadThread, WriteInterrupt, WriteThread};

impl HexagonLifter {
    pub(super) fn lift_interrupt(
        &self,
        access: SupervisorTransfer,
        command: InterruptOperation,
        ctx: &mut LiftContext,
        mut push: impl FnMut(OpKind),
    ) {
        use InterruptOperation::*;
        let width = OpWidth::W32;
        let flags = FlagUpdate::None;
        let index = access.system;
        let gpr = self.hex_reg(access.gpr);
        match command {
            ReadMask { thread } => {
                self.lift_selected_thread(access, self.hex_reg(thread), ctx, push)
            }
            WriteMask { predicate } => {
                self.lift_selected_thread(access, self.hex_pred(predicate), ctx, push)
            }
            ReadAssignment { src } => self.lift_assignment(self.hex_reg(src), Some(gpr), ctx, push),
            Assign => self.lift_assignment(gpr, None, ctx, push),
            Raise | Cancel | Enable | Disable => {
                let old = ctx.alloc_vreg();
                push(OpKind::HexagonSupervisor(Read { index, dst: old }));
                let result = ctx.alloc_vreg();
                if matches!(command, Raise | Disable) {
                    push(OpKind::Or {
                        dst: result,
                        src1: old,
                        src2: SrcOperand::Reg(gpr),
                        width,
                        flags,
                    });
                } else {
                    let keep = ctx.alloc_vreg();
                    push(OpKind::Not {
                        dst: keep,
                        src: gpr,
                        width,
                    });
                    push(OpKind::And {
                        dst: result,
                        src1: old,
                        src2: SrcOperand::Reg(keep),
                        width,
                        flags,
                    });
                }
                push(OpKind::HexagonSupervisor(WriteInterrupt {
                    auto_disable: matches!(command, Enable | Disable),
                    src: result,
                }));
            }
        }
    }

    /// GETIMASK, SETIMASK and SETPRIO select by the original Rs or Pt.
    /// Complete all reads before publishing Rd, which can alias Rs.
    pub(super) fn lift_selected_thread(
        &self,
        access: SupervisorTransfer,
        selector: VReg,
        ctx: &mut LiftContext,
        mut push: impl FnMut(OpKind),
    ) {
        let width = OpWidth::W32;
        let gpr = self.hex_reg(access.gpr);
        let index = access.system;
        let mut value = gpr;
        if access.writes_gpr() {
            value = ctx.alloc_vreg();
            push(OpKind::Mov {
                dst: value,
                src: SrcOperand::Imm(0),
                width,
            });
        }
        for thread in 0..MAX_THREADS as u8 {
            let old = ctx.alloc_vreg();
            push(OpKind::HexagonSupervisor(ReadThread {
                index,
                thread,
                dst: old,
            }));
            let different = ctx.alloc_vreg();
            push(OpKind::Xor {
                dst: different,
                src1: selector,
                src2: SrcOperand::Imm(thread.into()),
                width,
                flags: FlagUpdate::None,
            });
            let selected = if index == 2 {
                let merged = ctx.alloc_vreg();
                push(OpKind::Bfi {
                    dst: merged,
                    dst_in: old,
                    src: gpr,
                    lsb: 16,
                    width_bits: 8,
                    op_width: width,
                });
                merged
            } else {
                value
            };
            let (src_true, src_false) = if access.writes_gpr() {
                (value, old)
            } else {
                (old, selected)
            };
            let result = ctx.alloc_vreg();
            push(OpKind::Select {
                dst: result,
                cond: different,
                src_true,
                src_false,
                width,
            });
            if access.writes_gpr() {
                value = result;
            } else {
                push(OpKind::HexagonSupervisor(WriteThread {
                    index,
                    thread,
                    src: result,
                }));
            }
        }
        if access.writes_gpr() {
            push(OpKind::Mov {
                dst: gpr,
                src: SrcOperand::Reg(value),
                width,
            });
        }
    }

    /// IASSIGNR gathers one bit per IMASK. IASSIGNW replaces that bit
    /// in each mask with the corresponding low bit of Rs.
    fn lift_assignment(
        &self,
        source: VReg,
        dst: Option<VReg>,
        ctx: &mut LiftContext,
        mut push: impl FnMut(OpKind),
    ) {
        let width = OpWidth::W32;
        let flags = FlagUpdate::None;
        let high = ctx.alloc_vreg();
        let bit = ctx.alloc_vreg();
        push(OpKind::Shr {
            dst: high,
            src: source,
            amount: SrcOperand::Imm(16),
            width,
            flags,
        });
        push(OpKind::And {
            dst: bit,
            src1: high,
            src2: SrcOperand::Imm(31),
            width,
            flags,
        });
        let mut result = ctx.alloc_vreg();
        if dst.is_some() {
            push(OpKind::Mov {
                dst: result,
                src: SrcOperand::Imm(0),
                width,
            });
        }
        for thread in 0..MAX_THREADS as u8 {
            let old = ctx.alloc_vreg();
            push(OpKind::HexagonSupervisor(ReadThread {
                index: 10,
                thread,
                dst: old,
            }));
            let shifted = ctx.alloc_vreg();
            push(OpKind::Shr {
                dst: shifted,
                src: old,
                amount: SrcOperand::Reg(bit),
                width,
                flags,
            });
            if dst.is_some() {
                let next = ctx.alloc_vreg();
                push(OpKind::Bfi {
                    dst: next,
                    dst_in: result,
                    src: shifted,
                    lsb: thread,
                    width_bits: 1,
                    op_width: width,
                });
                result = next;
            } else {
                // Toggle just the requested line when its assignment differs.
                let wanted = ctx.alloc_vreg();
                let difference = ctx.alloc_vreg();
                let toggle = ctx.alloc_vreg();
                let mask = ctx.alloc_vreg();
                let updated = ctx.alloc_vreg();
                push(OpKind::Shr {
                    dst: wanted,
                    src: source,
                    amount: SrcOperand::Imm(thread.into()),
                    width,
                    flags,
                });
                push(OpKind::Xor {
                    dst: difference,
                    src1: shifted,
                    src2: SrcOperand::Reg(wanted),
                    width,
                    flags,
                });
                push(OpKind::And {
                    dst: toggle,
                    src1: difference,
                    src2: SrcOperand::Imm(1),
                    width,
                    flags,
                });
                push(OpKind::Shl {
                    dst: mask,
                    src: toggle,
                    amount: SrcOperand::Reg(bit),
                    width,
                    flags,
                });
                push(OpKind::Xor {
                    dst: updated,
                    src1: old,
                    src2: SrcOperand::Reg(mask),
                    width,
                    flags,
                });
                push(OpKind::HexagonSupervisor(WriteThread {
                    index: 10,
                    thread,
                    src: updated,
                }));
            }
        }
        if let Some(dst) = dst {
            push(OpKind::Mov {
                dst,
                src: SrcOperand::Reg(result),
                width,
            });
        }
    }
}
