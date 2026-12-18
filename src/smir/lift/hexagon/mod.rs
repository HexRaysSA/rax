//! Hexagon instruction lifter.
//!
//! This module lifts Hexagon machine code to SMIR. Since Hexagon's DecodedInsn
//! is already in an IR-like format, this is a relatively straightforward mapping.

use std::collections::HashSet;

use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::{HexDfOp, HexFpOp, HexFpRecipKind, OpKind, SmirOp};
use crate::smir::ir::types::*;
use crate::smir::ir::{
    CallTarget, CallingConv, FunctionAttrs, SmirBlock, SmirFunction, Terminator, TrapKind,
};
use crate::smir::lift::{
    ControlFlow, LiftContext, LiftError, LiftResult, MemoryReader, SmirLifter,
};

// Re-use the existing Hexagon decoder types
use rax_model_hexagon::decode::{
    AddrMode, CmpKind, DecodedInsn, ExtendKind, MemOpKind, MemOpSrc, MemSign,
    MemWidth as HexMemWidth, ShiftKind,
};
// Generated opcode dispatch is implemented in opcode_lift.
use rax_model_hexagon::opcode::{DecodedOp, Opcode, decode_word};

// ---- module tree (auto-split) ----
mod addresses;
mod alignment;
mod audit;
mod doubleword;
mod emit;
mod exclusive;
mod frames;
mod unpack;
pub use emit::*;
mod control_transfers;
mod helpers;
mod interrupts;
mod opcode_lift;
mod packet;
mod packet_flow;
mod packet_predicates;
mod packet_registers;
mod packet_vectors;
mod register_operands;
mod vector_memory;
pub use helpers::*;
mod lift;
pub use lift::*;
#[cfg(test)]
mod tests;

// ============================================================================
// Hexagon Lifter
// ============================================================================

/// The histogram word has no input register field. Its one input is the
/// packet temporary, which can be encoded in either word order.
#[derive(Clone)]
struct PendingHist {
    mask_q: VReg,
    use_q: bool,
    imm_match: Option<u8>,
    sat: bool,
    kind: u8,
}

/// Hexagon instruction lifter
pub struct HexagonLifter {
    /// ISA version for feature detection
    isa: crate::config::HexagonIsa,
    /// A histogram opcode awaiting its same-packet temporary.
    pending_hist: Option<PendingHist>,
    /// One position per non-extender instruction. Only scalar data
    /// destinations are eligible for Nt/Ns forwarding (V68 §10.10).
    packet_producers: Vec<Option<u8>>,
    /// `true` once the most recently lifted word ended its packet (parse bits
    /// `0b11` or `0b00`). The NEXT `lift_insn` clears `packet_producers` before
    /// processing — so producers never leak across packets within a block.
    prev_word_ended_packet: bool,
    /// Guest address of the FIRST instruction of the current packet (the packet
    /// PC). Hexagon PC-relative branches are computed relative to the packet
    /// start, not the branching instruction's own address — so a new-value
    /// compound compare-jump (which is NOT the first word of its packet) needs
    /// this. Updated at every packet boundary alongside `packet_producers`.
    packet_start_pc: GuestAddr,
    packet_flow: packet_flow::PacketFlow,
    packet_predicates: packet_predicates::PacketPredicates,
    packet_registers: packet_registers::PacketRegisters,
    packet_vectors: packet_vectors::PacketVectors,
}

impl HexagonLifter {
    fn lift_word(
        &mut self,
        addr: GuestAddr,
        bytes: &[u8],
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if bytes.len() < 4 {
            return Err(LiftError::Incomplete {
                addr,
                have: bytes.len(),
                need: 4,
            });
        }

        if addr & 3 != 0 {
            return Err(LiftError::MemoryError {
                addr,
                error: crate::smir::ir::memory::MemoryError::Alignment { addr, required: 4 },
            });
        }

        let word = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        // PACKET-PRODUCER TRACKING (for new-value `.new` resolution): the GPR
        // producers list is per-packet. If the previous word ended its packet,
        // start a fresh producers list before lifting this (first-of-packet)
        // instruction. The parse bits live in word[15:14] (`0b11`/`0b00` = end).
        let starts_packet = self.prev_word_ended_packet;
        if starts_packet {
            self.packet_producers.clear();
            self.pending_hist = None;
            self.packet_predicates = Default::default();
            self.packet_registers = Default::default();
            self.packet_vectors = Default::default();
            self.packet_start_pc = addr;
            self.packet_flow = Default::default();
        }
        // A prefix belongs to the decoded packet, even when the caller
        // changes or reuses its LiftContext between words.
        ctx.extended_imm = self
            .packet_flow
            .rules
            .prefix_at(self.packet_start_pc as u32, addr as u32)
            .map_err(|why| LiftError::Unsupported {
                addr,
                mnemonic: why.to_string(),
            })?;
        let parse = (word >> 14) & 0x3;
        if !self.packet_flow.rules.word(word) {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: "invalid Hexagon packet parse or hardware-loop combination".into(),
            });
        }
        // prefix_at checked the contiguous PC and word() bounded the packet.
        let offset = (addr as u32).wrapping_sub(self.packet_start_pc as u32);
        let Some(slot) = self.packet_flow.words.get_mut((offset / 4) as usize) else {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: "Hexagon packet exceeds four words".into(),
            });
        };
        *slot = word;
        // `0b00` is the duplex (two 16-bit sub-insns) end-of-packet marker;
        // `0b11` is a single-word end-of-packet (or a lone instruction).
        self.prev_word_ended_packet = parse == 0b11 || parse == 0b00;

        let (mut ops, control_flow) = if parse == 0 {
            self.lift_duplex(word, addr, ctx)?
        } else {
            let (decoded, result_gpr) =
                rax_model_hexagon::decode::packet_word(word, ctx.extended_imm, self.isa).map_err(
                    |why| LiftError::Unsupported {
                        addr,
                        mnemonic: why.to_string(),
                    },
                )?;
            self.lift_slot(
                decoded.insn,
                decoded.opcode,
                result_gpr,
                addr,
                ctx,
                self.prev_word_ended_packet,
            )?
        };

        if self.prev_word_ended_packet && !self.packet_flow.rules.valid_histogram() {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: "invalid HVX histogram packet".into(),
            });
        }
        if starts_packet {
            ops.insert(0, SmirOp::new(OpId(0), addr, OpKind::HexagonPacketBegin));
        }
        let (control_flow, branch_targets) = self.packet_flow.finish_word(
            control_flow,
            self.prev_word_ended_packet,
            addr,
            ctx,
            &mut ops,
        )?;
        if self.prev_word_ended_packet {
            if let Some(hist) = self.pending_hist.take() {
                let input =
                    self.packet_vectors
                        .histogram_input
                        .ok_or_else(|| LiftError::Unsupported {
                            addr,
                            mnemonic: "Hexagon histogram without packet input".into(),
                        })?;
                // A canceled temporary load cannot supply a histogram.
                // Keep the predicate check in the one memory operation,
                // before performing the read or updating any counters.
                for op in &mut ops {
                    if let OpKind::HvxMemory(mem) = &mut op.kind
                        && let crate::smir::ir::ops::HvxAccess::Load { dst, histogram, .. } =
                            &mut mem.access
                        && *dst == input
                    {
                        *histogram = true;
                    }
                }
                ops.push(SmirOp::new(
                    OpId(0),
                    addr,
                    OpKind::VHistReg {
                        input,
                        mask_q: hist.use_q.then_some(hist.mask_q),
                        imm_match: hist.imm_match,
                        sat: hist.sat,
                        kind: hist.kind,
                    },
                ));
            }
            let commit = OpKind::HexagonEncodedCommit {
                isa: self.isa,
                words: self.packet_flow.words,
            };
            ops.push(SmirOp::new(OpId(0), addr, commit));
        }
        for (index, op) in ops.iter_mut().enumerate() {
            op.id = OpId(index as u16);
        }

        Ok(LiftResult {
            ops,
            bytes_consumed: 4,
            control_flow,
            branch_targets,
        })
    }
}

impl SmirLifter for HexagonLifter {
    fn source_arch(&self) -> SourceArch {
        SourceArch::Hexagon
    }

    fn lift_insn(
        &mut self,
        addr: GuestAddr,
        bytes: &[u8],
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        let result = self.lift_word(addr, bytes, ctx);
        if matches!(&result, Err(error) if !matches!(error,LiftError::Incomplete{..})) {
            self.prev_word_ended_packet = true;
            ctx.extended_imm = None;
        }
        result
    }

    fn lift_block(
        &mut self,
        addr: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<SmirBlock, LiftError> {
        // Block entry is always a packet boundary, including a retry
        // after a failed instruction fetch in the preceding block.
        self.prev_word_ended_packet = true;
        let block_id = ctx.get_or_create_block(addr);
        let mut all_ops = Vec::new();
        let mut current_addr = addr;
        let mut packet_words = 0;

        loop {
            if packet_words == 4 {
                return Err(LiftError::Unsupported {
                    addr: current_addr,
                    mnemonic: "Hexagon packet exceeds four words".into(),
                });
            }
            packet_words += 1;
            // Fetch instruction bytes
            let bytes = mem
                .read(current_addr, 4)
                .map_err(|e| LiftError::MemoryError {
                    addr: current_addr,
                    error: e,
                })?;

            // Lift the instruction
            let result = self.lift_insn(current_addr, &bytes, ctx)?;
            all_ops.extend(result.ops);
            current_addr =
                u64::from((current_addr as u32).wrapping_add(result.bytes_consumed as u32));
            if self.prev_word_ended_packet {
                packet_words = 0;
            }
            // Only the final word exposes a transfer. In particular a pair
            // of jumps is represented by one decision for the entire packet.
            if result.control_flow.ends_block() {
                let packet_flow = result.control_flow;
                let terminator = match packet_flow {
                    ControlFlow::Fallthrough | ControlFlow::NextInsn => continue,
                    ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                        Terminator::Branch {
                            target: ctx.get_or_create_block(target),
                        }
                    }
                    ControlFlow::CondBranch { .. } => {
                        return Err(LiftError::Unsupported {
                            addr,
                            mnemonic: "Hexagon branch without a condition register".into(),
                        });
                    }
                    ControlFlow::CondBranchReg {
                        cond,
                        taken,
                        not_taken,
                    } => Terminator::CondBranch {
                        cond,
                        true_target: ctx.get_or_create_block(taken),
                        false_target: ctx.get_or_create_block(not_taken),
                    },
                    ControlFlow::IndirectBranch { target } => Terminator::IndirectBranch {
                        target,
                        possible_targets: result
                            .branch_targets
                            .into_iter()
                            .map(|pc| ctx.get_or_create_block(pc))
                            .collect(),
                    },
                    ControlFlow::IndirectBranchMem { addr } => Terminator::IndirectBranchMem {
                        addr,
                        possible_targets: vec![],
                    },
                    ControlFlow::Call { target } => Terminator::Call {
                        target,
                        args: vec![],
                        continuation: ctx.get_or_create_block(current_addr),
                    },
                    ControlFlow::Return => Terminator::Return { values: vec![] },
                    ControlFlow::Trap { kind } | ControlFlow::CondTrap { kind, .. } => {
                        Terminator::Trap { kind }
                    }
                    ControlFlow::Syscall => Terminator::Trap {
                        kind: TrapKind::SystemCall,
                    },
                };

                return Ok(SmirBlock {
                    id: block_id,
                    guest_pc: addr,
                    phis: vec![],
                    ops: all_ops,
                    terminator,
                    exec_count: 0,
                });
            }
        }
    }

    fn lift_function(
        &mut self,
        entry: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<SmirFunction, LiftError> {
        let func_id = FunctionId(ctx.known_functions.len() as u32);
        ctx.known_functions.insert(entry, func_id);

        let mut blocks = Vec::new();
        let mut worklist = vec![entry];
        let mut visited = HashSet::new();
        let mut min_addr = entry;
        let mut max_addr = entry;

        while let Some(addr) = worklist.pop() {
            if visited.contains(&addr) {
                continue;
            }
            visited.insert(addr);

            let block = self.lift_block(addr, mem, ctx)?;

            // Track address range
            if block.guest_pc < min_addr {
                min_addr = block.guest_pc;
            }
            // A word emits a variable number of IR operations, including two
            // subinstructions for a duplex. Only guest words determine extent.
            let block_end = block.ops.last().map_or(addr, |op| op.guest_pc + 4);
            if block_end > max_addr {
                max_addr = block_end;
            }

            // Add branch targets to worklist
            for succ in block.successors() {
                if let Some(&succ_addr) = ctx
                    .block_cache
                    .iter()
                    .find(|(_, id)| **id == succ)
                    .map(|(addr, _)| addr)
                {
                    if !visited.contains(&succ_addr) {
                        worklist.push(succ_addr);
                    }
                }
            }

            blocks.push(block);
        }

        Ok(SmirFunction {
            id: func_id,
            entry: ctx.get_or_create_block(entry),
            blocks,
            locals: vec![],
            guest_range: (min_addr, max_addr),
            calling_convention: CallingConv::HexagonStd,
            attrs: FunctionAttrs::default(),
            x86_instruction_bytes: std::collections::HashMap::new(),
        })
    }
}

// ============================================================================
// Tests
// ============================================================================
