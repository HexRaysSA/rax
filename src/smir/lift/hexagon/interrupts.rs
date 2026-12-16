//! Translate interrupt mask arithmetic to ordinary 32-bit SMIR. The
//! interrupt controller sees only the final value at packet retirement.
use super::*;
use crate::isa::hexagon::decode::{InterruptOperation, SupervisorTransfer};
use crate::smir::ir::ops::HexagonSupervisorOp::{Read, Write, WriteInterrupt};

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
        let old = ctx.alloc_vreg();
        push(OpKind::HexagonSupervisor(Read { index, dst: old }));
        let result = ctx.alloc_vreg();
        match command {
            Raise | Cancel | Enable | Disable => {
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
                return;
            }
            ReadMask { thread } => {
                let zero = ctx.alloc_vreg();
                push(OpKind::Mov {
                    dst: zero,
                    src: SrcOperand::Imm(0),
                    width,
                });
                push(OpKind::Select {
                    dst: gpr,
                    cond: self.hex_reg(thread),
                    src_true: zero,
                    src_false: old,
                    width,
                });
                return;
            }
            WriteMask { predicate } => push(OpKind::Select {
                dst: result,
                cond: self.hex_pred(predicate),
                src_true: old,
                src_false: gpr,
                width,
            }),
            ReadAssignment { .. } | Assign => {
                let source = match command {
                    ReadAssignment { src } => self.hex_reg(src),
                    _ => gpr,
                };
                let high = ctx.alloc_vreg();
                let bit = ctx.alloc_vreg();
                let shifted = ctx.alloc_vreg();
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
                push(OpKind::Shr {
                    dst: shifted,
                    src: old,
                    amount: SrcOperand::Reg(bit),
                    width,
                    flags,
                });
                if matches!(command, ReadAssignment { .. }) {
                    push(OpKind::And {
                        dst: gpr,
                        src1: shifted,
                        src2: SrcOperand::Imm(1),
                        width,
                        flags,
                    });
                    return;
                }
                // Toggle just the requested line when its assignment differs.
                let difference = ctx.alloc_vreg();
                let toggle = ctx.alloc_vreg();
                let mask = ctx.alloc_vreg();
                push(OpKind::Xor {
                    dst: difference,
                    src1: shifted,
                    src2: SrcOperand::Reg(gpr),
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
                    dst: result,
                    src1: old,
                    src2: SrcOperand::Reg(mask),
                    width,
                    flags,
                });
            }
        }
        push(OpKind::HexagonSupervisor(Write { index, src: result }));
    }
}
