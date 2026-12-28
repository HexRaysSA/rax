//! Control transfers retire after the packet. Capture conditions and indirect
//! targets while old operands are in scope, then choose a destination and LR
//! once the packet end address is known. See V68 §§8.3 and 8.7.

mod loops;

use super::*;
use rax_model_hexagon::decode::PacketRules;

#[derive(Default)]
pub(super) struct PacketFlow {
    pub(super) rules: PacketRules,
    pub(super) words: [u32; 4],
    transfers: Vec<Transfer>,
    // Calls and predicated indirect jumps have no conditional variant in
    // ControlFlow. Their guard is a computed scalar, never an ambient flag.
    guard: Option<VReg>,
}

struct Transfer {
    flow: ControlFlow,
    guard: Option<VReg>,
}

struct Emitter<'a> {
    addr: GuestAddr,
    ctx: &'a mut LiftContext,
    ops: &'a mut Vec<SmirOp>,
}

impl Emitter<'_> {
    fn emit(&mut self, kind: OpKind) {
        self.ops
            .push(SmirOp::new(OpId(self.ops.len() as u16), self.addr, kind));
    }

    fn constant(&mut self, value: GuestAddr) -> VReg {
        let dst = self.ctx.alloc_vreg();
        self.emit(OpKind::Mov {
            dst,
            src: SrcOperand::Imm(value as u32 as i64),
            width: OpWidth::W32,
        });
        dst
    }

    fn select(&mut self, cond: VReg, src_true: VReg, src_false: VReg) -> VReg {
        let dst = self.ctx.alloc_vreg();
        self.emit(OpKind::Select {
            dst,
            cond,
            src_true,
            src_false,
            width: OpWidth::W32,
        });
        dst
    }

    fn link(&mut self, end: GuestAddr, enabled: Option<VReg>, earlier_taken: Option<VReg>) {
        // A call only claims the link register when its own predicate is
        // true and no earlier jump won the packet.
        let claim = match earlier_taken {
            Some(earlier) => {
                Some(self.select(earlier, VReg::imm(0), enabled.unwrap_or(VReg::imm(1))))
            }
            None => enabled,
        };
        self.emit(OpKind::HexagonCheckGprWrites {
            mask: 1 << 31,
            cond: claim,
            sense: true,
        });
        let lr = VReg::Arch(ArchReg::Hexagon(HexagonReg::R(31)));
        let mut value = self.constant(end);
        if let Some(cond) = enabled {
            value = self.select(cond, value, lr);
        }
        if let Some(cond) = earlier_taken {
            value = self.select(cond, lr, value);
        }
        self.emit(OpKind::Mov {
            dst: lr,
            src: SrcOperand::Reg(value),
            width: OpWidth::W32,
        });
    }
}

impl HexagonLifter {
    /// Evaluate the input side of a call or predicated indirect jump. In
    /// particular, callr R31 must capture the old target before linking.
    pub(super) fn lift_guarded_transfer(
        &mut self,
        insn: &DecodedInsn,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let mut ops = Vec::new();
        let mut id = 0;
        let (flow, guard) = match *insn {
            DecodedInsn::Call { offset, pred } => (
                ControlFlow::Call {
                    target: CallTarget::GuestAddr(self.pcrel_target(ctx, addr, offset)),
                },
                pred,
            ),
            DecodedInsn::CallReg { src, pred } => {
                let target = self.emit_align4(&mut ops, &mut id, addr, ctx, self.hex_reg(src));
                (
                    ControlFlow::Call {
                        target: CallTarget::Indirect(target),
                    },
                    pred,
                )
            }
            DecodedInsn::JumpRegCond {
                src,
                pred,
                sense,
                pred_new,
            } => {
                let target = self.emit_align4(&mut ops, &mut id, addr, ctx, self.hex_reg(src));
                (
                    ControlFlow::IndirectBranch { target },
                    Some(rax_model_hexagon::decode::PredCond {
                        pred,
                        sense,
                        pred_new,
                    }),
                )
            }
            _ => {
                return Err(LiftError::Internal(
                    "unexpected Hexagon guarded transfer".into(),
                ));
            }
        };
        self.packet_flow.guard = guard
            .map(|pred| self.emit_pred_truth(&mut ops, &mut id, addr, ctx, pred.pred, pred.sense));
        Ok((ops, flow))
    }
}

impl PacketFlow {
    pub(super) fn finish_word(
        &mut self,
        flow: ControlFlow,
        final_word: bool,
        addr: GuestAddr,
        ctx: &mut LiftContext,
        ops: &mut Vec<SmirOp>,
    ) -> Result<(ControlFlow, Vec<GuestAddr>), LiftError> {
        if flow.ends_block() {
            if !final_word
                && matches!(
                    flow,
                    ControlFlow::Syscall
                        | ControlFlow::Trap { .. }
                        | ControlFlow::Return
                        | ControlFlow::ReturnTo(_)
                )
            {
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: "Hexagon return/trap before packet end".into(),
                });
            }
            self.transfers.push(Transfer {
                flow,
                guard: self.guard.take(),
            });
        }
        if !final_word {
            return Ok((ControlFlow::Fallthrough, Vec::new()));
        }
        let end = u64::from((addr as u32).wrapping_add(4));
        let mut emit = Emitter { addr, ctx, ops };
        let invalid = || LiftError::Unsupported {
            addr,
            mnemonic: "multiple Hexagon packet control-flow instructions".into(),
        };
        let (inner, outer) = self.rules.loop_ends();
        if inner || outer {
            if !self.transfers.is_empty() {
                return Err(invalid());
            }
            return Ok((emit.end_loops(inner, outer, end), vec![end]));
        }
        if self.transfers.is_empty() {
            return Ok((ControlFlow::Fallthrough, Vec::new()));
        }
        let last = self.transfers.pop().ok_or_else(invalid)?;
        let first = match self.transfers.pop() {
            None => None,
            Some(Transfer {
                flow: ControlFlow::CondBranchReg { cond, taken, .. },
                guard: None,
            }) if self.transfers.is_empty() => Some((cond, taken)),
            _ => return Err(invalid()),
        };

        // Preserve the plain direct form when possible so CFG users can see
        // both statically known targets without inspecting data-flow ops.
        let mut targets = Vec::new();
        if let Some((_, target)) = first {
            targets.push(target);
        }
        let mut flow = last.flow;
        match &mut flow {
            ControlFlow::CondBranchReg { not_taken, .. } => *not_taken = end,
            ControlFlow::Call { target } => {
                if let CallTarget::GuestAddr(dest) = target {
                    targets.push(*dest);
                }
                emit.link(end, last.guard, first.map(|(cond, _)| cond));
            }
            _ => {}
        }
        targets.extend(flow.direct_targets());
        if let Some(guard) = last.guard {
            let dest = match flow {
                ControlFlow::Call {
                    target: CallTarget::GuestAddr(pc),
                } => emit.constant(pc),
                ControlFlow::Call {
                    target: CallTarget::Indirect(value),
                }
                | ControlFlow::IndirectBranch { target: value } => value,
                _ => return Err(invalid()),
            };
            let fall = emit.constant(end);
            targets.push(end);
            let target = emit.select(guard, dest, fall);
            flow = ControlFlow::IndirectBranch { target };
        }
        if let Some((cond, taken)) = first {
            flow = match flow {
                ControlFlow::Branch { target }
                | ControlFlow::DirectBranch(target)
                | ControlFlow::Call {
                    target: CallTarget::GuestAddr(target),
                } => ControlFlow::CondBranchReg {
                    cond,
                    taken,
                    not_taken: target,
                },
                other => {
                    let fallback = match other {
                        ControlFlow::CondBranchReg {
                            cond,
                            taken,
                            not_taken,
                        } => {
                            let yes = emit.constant(taken);
                            let no = emit.constant(not_taken);
                            emit.select(cond, yes, no)
                        }
                        ControlFlow::IndirectBranch { target } => target,
                        _ => return Err(invalid()),
                    };
                    let primary = emit.constant(taken);
                    ControlFlow::IndirectBranch {
                        target: emit.select(cond, primary, fallback),
                    }
                }
            };
        }
        Ok((flow, targets))
    }
}
