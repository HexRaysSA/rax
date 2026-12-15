//! V68 §§6.1.3–4. A .new predicate is a packet dependency. In particular,
//! the compare may be the high half of the terminal duplex while its ALU
//! consumer is the first word. Only late inputs need an early evaluation.
use super::*;
use crate::isa::hexagon::decode::{new_predicate_source, predicate_producer};

#[derive(Default)]
pub(super) struct Forwarding {
    read: [bool; 4],
    late: Vec<(DecodedInsn, Option<u32>)>,
}

impl Forwarding {
    pub(super) fn observe(&mut self, insn: &DecodedInsn, prefix: Option<u32>) {
        if self.read.contains(&true)
            && let Some(predicate) = predicate_producer(insn)
            && self.read[predicate]
        {
            self.late.push((*insn, prefix));
        }
        // A compound's own comparison is already available to its
        // branch. Other comparisons may still contribute to the AND.
        if let Some(predicate) = new_predicate_source(insn) {
            self.read[predicate] = true;
        }
    }

    /// Seed the existing packet buffer before any consumers issue. A
    /// repeated contribution to the auto-AND is idempotent. Only normal
    /// issue can transfer control, set FP status, or publish other state.
    /// The buffer is retained by ordinary packet suspension and restore.
    pub(super) fn resolve(self, cpu: &mut HexagonVcpu, state: &mut PacketState) -> Result<()> {
        for (insn, prefix) in self.late {
            let mut discard = [None; 32];
            match insn {
                DecodedInsn::Cmp { .. }
                | DecodedInsn::CmpImm { .. }
                | DecodedInsn::CompoundCmpJump {
                    new_value: false,
                    write_pred: Some(_),
                    ..
                } => {
                    // These three handlers only compute a predicate and,
                    // for J4, a candidate branch. Preserve jump priority
                    // by discarding that candidate here.
                    if cpu
                        .execute_insn(
                            insn,
                            state.packet_pc,
                            prefix,
                            &[None; 32],
                            &mut discard,
                            &mut state.new_p,
                            &mut None,
                        )?
                        .is_none()
                    {
                        continue;
                    }
                }
                DecodedInsn::Unknown(word) => {
                    if let Some(op) = crate::isa::hexagon::opcode::decode_word(word) {
                        let mut inputs =
                            cpu.semantic_inputs(prefix, &mut discard, &mut state.new_p);
                        if crate::isa::hexagon::semantics::dispatch(&op, &mut inputs, &mut false) {
                            continue;
                        }
                    }
                }
                _ => {}
            }
            return Err(
                cpu.invalid_packet(state.packet_pc, "invalid .new predicate producer".into())
            );
        }
        Ok(())
    }
}
