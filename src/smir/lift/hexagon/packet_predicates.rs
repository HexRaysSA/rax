//! Packet-old predicate inputs and auto-AND outputs (V68 sections 3.3.1/6.1.3).

use super::*;
use crate::isa::hexagon::decode::{
    new_predicate_source, predicate_producer, scalar_write_predicate,
};

#[derive(Default)]
pub(super) struct PacketPredicates {
    old: Option<[VReg; 4]>,
    new: [Option<VReg>; 4],
    packed_control_write: [bool; 4],
    // Predicate-only computations use packet-entry values. Emit them once
    // before consumers, leaving the transfer part of J4 in issue order.
    inputs: Vec<SmirOp>,
    early: [bool; 4],
    forwarded: [Option<VReg>; 4],
}

fn predicate(register: VReg) -> Option<usize> {
    match register {
        VReg::Arch(ArchReg::Hexagon(HexagonReg::P(index))) if index < 4 => Some(index as usize),
        _ => None,
    }
}

fn architectural(index: usize) -> VReg {
    VReg::Arch(ArchReg::Hexagon(HexagonReg::P(index as u8)))
}

fn push(ops: &mut Vec<SmirOp>, address: GuestAddr, kind: OpKind) {
    ops.push(SmirOp::new(OpId(ops.len() as u16), address, kind));
}

fn copy(ops: &mut Vec<SmirOp>, address: GuestAddr, destination: VReg, source: VReg) {
    push(
        ops,
        address,
        OpKind::Mov {
            dst: destination,
            src: SrcOperand::Reg(source),
            width: OpWidth::W32,
        },
    );
}

impl PacketPredicates {
    /// Capture old predicate bytes before their first use. Surround an
    /// instruction with the required old/new views, then retain its aggregate
    /// result in SSA so later old reads cannot destroy the in-flight value.
    /// Work is O(operations + predicate operands), with four persistent slots.
    pub(super) fn rewrite(
        &mut self,
        operations: Vec<SmirOp>,
        insn: &DecodedInsn,
        control_flow: &mut ControlFlow,
        address: GuestAddr,
        context: &mut LiftContext,
    ) -> Result<Vec<SmirOp>, LiftError> {
        if let Some(index) = new_predicate_source(insn)
            && self.packed_control_write[index]
        {
            return Err(LiftError::Unsupported {
                addr: address,
                mnemonic: "packed predicate control write is not a .new producer".into(),
            });
        }
        let mut reads = [false; 4];
        let mut writes = [false; 4];
        for op in &operations {
            for source in op.kind.source_vregs() {
                if let Some(index) = predicate(source) {
                    reads[index] = true;
                }
            }
            for destination in op.kind.dests() {
                if let Some(index) = predicate(destination) {
                    writes[index] = true;
                }
            }
        }
        if !(0..4).any(|index| reads[index] || writes[index]) {
            return Ok(operations);
        }
        // Fallback opcodes may consume P bytes as ordinary data (mux,
        // predicate logic, scaled FP, etc.). Only admit a dependency the
        // generated operand description can account for. An ALU guard
        // already carries its own old/.new selection in scalar_write_predicate.
        if let DecodedInsn::Unknown(word) = insn
            && scalar_write_predicate(insn).is_none()
            && (0..4).any(|i| reads[i] && self.new[i].is_some())
        {
            let mut ordinary = [false; 4];
            if let Some(decoded) = decode_word(*word) {
                for &field in
                    crate::isa::hexagon::opcode::scalar_predicate_data_fields(decoded.opcode)
                {
                    if let Some(input) = decoded.field(field)
                        && let Some(slot) = ordinary.get_mut(input.value as usize)
                    {
                        *slot = true;
                    }
                }
            }
            if (0..4).any(|i| reads[i] && self.new[i].is_some() && !ordinary[i]) {
                return Err(LiftError::Unsupported {
                    addr: address,
                    mnemonic: "opaque predicate consumer after a packet producer".into(),
                });
            }
        }
        let producer = predicate_producer(insn);
        let mut result = Vec::with_capacity(operations.len() + 16);
        let old = *self.old.get_or_insert_with(|| {
            std::array::from_fn(|index| {
                let value = context.alloc_vreg();
                copy(&mut self.inputs, address, value, architectural(index));
                value
            })
        });
        let new_read = new_predicate_source(insn);
        for index in 0..4 {
            if reads[index] {
                let source = if new_read == Some(index) && producer.is_none() {
                    *self.forwarded[index].get_or_insert_with(|| context.alloc_vreg())
                } else {
                    old[index]
                };
                copy(&mut result, address, architectural(index), source);
            }
        }
        for mut operation in operations {
            operation.id = OpId(result.len() as u16);
            result.push(operation);
        }
        for index in 0..4 {
            if writes[index] {
                let early = producer == Some(index);
                if self.new[index].is_some() && self.early[index] != early {
                    return Err(LiftError::Unsupported {
                        addr: address,
                        mnemonic: "incompatible Hexagon predicate producers".into(),
                    });
                }
                self.early[index] = early;
                self.packed_control_write[index] = matches!(
                    insn,
                    DecodedInsn::TfrRrCr { dst: 4, .. } | DecodedInsn::TfrRrCrPair { dst: 4, .. }
                );
                let computed = context.alloc_vreg();
                copy(&mut result, address, computed, architectural(index));
                self.new[index] = Some(if let Some(previous) = self.new[index] {
                    let aggregate = context.alloc_vreg();
                    push(
                        &mut result,
                        address,
                        OpKind::And {
                            dst: aggregate,
                            src1: previous,
                            src2: SrcOperand::Reg(computed),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        },
                    );
                    aggregate
                } else {
                    computed
                });
            }
            if reads[index] || writes[index] {
                copy(&mut result, address, architectural(index), old[index]);
            }
        }
        if producer.is_some() {
            self.inputs.append(&mut result);
        }
        // A compound compare-jump is the packet's aggregate predicate write
        // followed by a .new consumer, not a branch on its comparison alone.
        if let DecodedInsn::CompoundCmpJump {
            write_pred: Some(pred),
            sense,
            ..
        } = insn
        {
            if let ControlFlow::CondBranchReg { cond, .. } = control_flow {
                let truth = context.alloc_vreg();
                push(
                    &mut result,
                    address,
                    OpKind::And {
                        dst: truth,
                        src1: *self.forwarded[*pred as usize]
                            .get_or_insert_with(|| context.alloc_vreg()),
                        src2: SrcOperand::Imm(1),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    },
                );
                *cond = if *sense {
                    truth
                } else {
                    let inverted = context.alloc_vreg();
                    push(
                        &mut result,
                        address,
                        OpKind::Xor {
                            dst: inverted,
                            src1: truth,
                            src2: SrcOperand::Imm(1),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        },
                    );
                    inverted
                };
            }
        }
        Ok(result)
    }

    /// The vector layer buffers the complete packet body. Its input
    /// registers, and the GPRs used by comparisons, are still packet-old
    /// here. Bind each .new read to the final aggregate, even when the
    /// consumer preceded some or all of its comparisons in memory.
    pub(super) fn finish(
        &mut self,
        body: &mut Vec<SmirOp>,
        address: GuestAddr,
    ) -> Result<(), LiftError> {
        let Some(old) = self.old else { return Ok(()) };
        let mut ops = std::mem::take(&mut self.inputs);
        for index in 0..4 {
            if let Some(input) = self.forwarded[index] {
                if self.new[index].is_some() && !self.early[index] {
                    return Err(LiftError::Unsupported {
                        addr: address,
                        mnemonic: if self.packed_control_write[index] {
                            "packed predicate control write is not a .new producer"
                        } else {
                            "ineligible Hexagon .new predicate producer"
                        }
                        .into(),
                    });
                }
                // V68 §6.1.4 leaves missing-producer packets undefined.
                // Keep the existing deterministic packet-entry value.
                copy(
                    &mut ops,
                    address,
                    input,
                    self.new[index].unwrap_or(old[index]),
                );
            }
        }
        ops.append(body);
        for (index, value) in self.new.iter().enumerate() {
            if let Some(value) = value {
                copy(&mut ops, address, architectural(index), *value);
            }
        }
        *body = ops;
        Ok(())
    }
}
