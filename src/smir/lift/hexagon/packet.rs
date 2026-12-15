//! A packet word has one ordinary instruction or two duplex slots. Both
//! slots share the same old register file, transaction, PC and retirement.
use super::*;
use crate::smir::ir::ops::HexagonVectorClaim;

impl HexagonLifter {
    pub(super) fn lift_duplex(
        &mut self,
        word: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        use crate::isa::hexagon::decode::{decode_duplex_extended, isa_supports_insn};
        // Consume once before either slot is lowered. The decoded immediate
        // already includes the high bits, even for a negative addend.
        let (high, low) = decode_duplex_extended(word, self.isa, ctx.extended_imm.take())
            .ok_or_else(|| LiftError::Unsupported {
                addr,
                mnemonic: "invalid Hexagon duplex container".into(),
            })?;
        for sub in [&high, &low] {
            if matches!(sub.insn, DecodedInsn::Unknown(_))
                || !isa_supports_insn(self.isa, &sub.insn, sub.opcode)
            {
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: "unsupported Hexagon duplex slot".into(),
                });
            }
        }
        let (mut ops, high_flow) =
            self.lift_slot(high.insn, high.opcode, None, addr, ctx, false)?;
        let (tail, low_flow) = self.lift_slot(low.insn, low.opcode, None, addr, ctx, true)?;
        if high_flow.ends_block() && low_flow.ends_block() {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: "multiple duplex control transfers".into(),
            });
        }
        ops.extend(tail);
        Ok((
            ops,
            if high_flow.ends_block() {
                high_flow
            } else {
                low_flow
            },
        ))
    }

    pub(super) fn lift_duplex_clear(
        &self,
        dst: u8,
        predicate: crate::isa::hexagon::decode::PredCond,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> (Vec<SmirOp>, ControlFlow) {
        let mut ops = Vec::new();
        let mut id = 0;
        let cond = self.emit_pred_truth(
            &mut ops,
            &mut id,
            addr,
            ctx,
            predicate.pred,
            predicate.sense,
        );
        let zero = ctx.alloc_vreg();
        ops.push(SmirOp::new(
            OpId(id),
            addr,
            OpKind::Mov {
                dst: zero,
                src: SrcOperand::Imm(0),
                width: OpWidth::W32,
            },
        ));
        let dst = self.hex_reg(dst);
        ops.push(SmirOp::new(
            OpId(id + 1),
            addr,
            OpKind::Select {
                dst,
                cond,
                src_true: zero,
                src_false: dst,
                width: OpWidth::W32,
            },
        ));
        (ops, ControlFlow::Fallthrough)
    }

    pub(super) fn lift_slot(
        &mut self,
        insn: DecodedInsn,
        opcode: Option<Opcode>,
        result_gpr: Option<u8>,
        addr: GuestAddr,
        ctx: &mut LiftContext,
        final_slot: bool,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        if !self.packet_flow.rules.accept(&insn, opcode, self.isa) {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: if let Some(error) = self.packet_flow.rules.system_error {
                    error.diagnostic()
                } else if self.packet_flow.rules.invalid_guest_group {
                    "Hexagon guest transfer requires exclusive use of slot 3"
                } else if let Some(error) = self.packet_flow.rules.extension_error {
                    error.diagnostic()
                } else if self.packet_flow.rules.invalid_temporary_group {
                    "multiple HVX temporary destinations"
                } else if let Some(error) = self.packet_flow.rules.issue_error {
                    error.diagnostic()
                } else if self.packet_flow.rules.invalid_vector_source {
                    "invalid HVX new-value store source or slot"
                } else {
                    "multiple Hexagon packet control-flow instructions in illegal order"
                }
                .into(),
            });
        }
        if final_slot && let Some(error) = self.packet_flow.rules.predicate_error() {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: error.diagnostic().into(),
            });
        }
        ctx.guest_pc = addr;

        let mut alignment_prefix = self.alignment_prefix(&insn, addr, ctx);
        let result = self.lift_insn_inner(&insn, addr, ctx);

        // An extender belongs to the immediately following instruction only.
        // Some decoded operands (notably absolute addresses) are already fully
        // extended and do not call extend_imm during lowering. Consume their
        // pending extender as well, including at packet boundaries.
        if !matches!(insn, DecodedInsn::ImmExt { .. }) {
            ctx.extended_imm = None;
        }

        let (mut ops, mut control_flow) = result?;
        self.rewrite_register_operands(&insn, &mut ops, addr, ctx)?;
        // Claim destinations before the slot's alignment or memory checks.
        // Generate the condition from the decoded predicate, independently
        // of any selects or intermediate writes within the lowering.
        let mut enable = None;
        let duplicate = crate::isa::hexagon::decode::frames::duplicate_frame_write(&insn);
        if duplicate.is_some()
            || !final_slot
            || addr != self.packet_start_pc
            || self.packet_registers.wrote_gpr()
        {
            let mask = ops
                .iter()
                .flat_map(|op| op.kind.dests())
                .filter_map(packet_registers::register_index)
                .fold(0u32, |mask, index| mask | (1 << index));
            if mask != 0 {
                let mut prefix = Vec::new();
                let predicate = crate::isa::hexagon::decode::scalar_write_predicate(&insn);
                if let Some(pred) = predicate {
                    let mut id = 0;
                    enable = Some(self.emit_pred_truth(
                        &mut prefix,
                        &mut id,
                        addr,
                        ctx,
                        pred.pred,
                        pred.sense,
                    ));
                }
                // Keep packet-entry predicates explicit for preflight, even
                // if this slot follows a producer of the same P register.
                let (cond, sense) = match predicate {
                    Some(p) if !p.pred_new => (
                        Some(VReg::Arch(ArchReg::Hexagon(HexagonReg::P(p.pred)))),
                        p.sense,
                    ),
                    _ => (enable, true),
                };
                prefix.push(SmirOp::new(
                    OpId(0),
                    addr,
                    OpKind::HexagonCheckGprWrites { mask, cond, sense },
                ));
                if let Some(register) = duplicate {
                    // A destination bitset folds two writes to the same GPR.
                    // Preserve the implicit frame write as a separate claim.
                    prefix.push(SmirOp::new(
                        OpId(0),
                        addr,
                        OpKind::HexagonCheckGprWrites {
                            mask: 1 << register,
                            cond,
                            sense,
                        },
                    ));
                }
                prefix.append(&mut alignment_prefix);
                alignment_prefix = prefix;
            }
        }
        alignment_prefix.extend(self.normalize_memory_addresses(ops, ctx));
        for (index, op) in alignment_prefix.iter_mut().enumerate() {
            op.id = OpId(index as u16);
        }
        let ops = self.packet_predicates.rewrite(
            alignment_prefix,
            &insn,
            &mut control_flow,
            addr,
            ctx,
        )?;

        if !matches!(insn, DecodedInsn::ImmExt { .. }) {
            self.packet_producers.push(result_gpr);
        }

        let ops = self
            .packet_registers
            .rewrite(ops, addr, ctx, final_slot, enable)?;
        let mut ops = self
            .packet_vectors
            .rewrite(&insn, ops, addr, ctx, final_slot);

        if final_slot {
            self.packet_predicates.finish(&mut ops, addr)?;
            // Resolve once the whole packet is known. The preflight pass
            // reads packet-entry P bits, independently of scalar forwarding.
            for (mask, guard) in self.packet_flow.rules.contested_vectors() {
                ops.push(SmirOp::new(
                    OpId(ops.len() as u16),
                    addr,
                    OpKind::HexagonCheckVectorWrites(HexagonVectorClaim { mask, guard }),
                ));
            }
        }
        Ok((ops, control_flow))
    }
}
