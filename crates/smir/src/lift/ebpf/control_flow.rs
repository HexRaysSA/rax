//! Reachable control-flow discovery and exact guest byte extents.

use super::EbpfLifter;

use rax_model_ebpf::decode::EbpfInsn;
use rax_model_ebpf::{EbpfMemFault, EbpfOp, EbpfTrap, INSN_SIZE, WIDE_INSN_SIZE, decode_insn};

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{FunctionId, GuestAddr, OpWidth};
use crate::ir::{
    CallTarget, CallingConv, FunctionAttrs, SmirBlock, SmirFunction, Terminator, TrapKind,
};
use crate::lift::{ControlFlow, LiftContext, LiftError, MemoryReader, SmirLifter};
use std::collections::{BTreeSet, HashMap, HashSet};

impl EbpfLifter {
    /// Lift a program into distinct functions. Call targets are discovered
    /// separately from intraprocedural successors so each guest_range describes
    /// one function. Registered entries supply possible indirect-call targets.
    pub fn lift_program(
        &mut self,
        entry: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<Vec<SmirFunction>, LiftError> {
        self.lift_program_part(entry, mem, ctx, &mut |_, _| true)
    }

    /// Lift the function at `entry` and those of its transitive callees that
    /// `admit` accepts, given the entry address of the callee and the
    /// functions lifted so far. Calls of the others keep their guest target.
    pub fn lift_program_part(
        &mut self,
        entry: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
        admit: &mut dyn FnMut(GuestAddr, &[SmirFunction]) -> bool,
    ) -> Result<Vec<SmirFunction>, LiftError> {
        let mut pending = vec![entry];
        let mut visited = HashSet::new();
        let mut functions = Vec::new();
        while let Some(address) = pending.pop() {
            if !visited.insert(address) || (address != entry && !admit(address, &functions)) {
                continue;
            }
            let function = self.lift_reachable_function(address, mem, ctx)?;
            for block in &function.blocks {
                match &block.terminator {
                    Terminator::Call {
                        target: CallTarget::GuestAddr(target),
                        ..
                    } => pending.push(*target),
                    Terminator::Call {
                        target: CallTarget::Indirect(_),
                        ..
                    } => pending.extend(self.function_registry.values().copied()),
                    _ => {}
                }
            }
            functions.push(function);
        }
        Ok(functions)
    }

    /// Up to 16 readable bytes at `addr`: a wide LDDW needs both slots, every
    /// other instruction only the first.
    fn read_slots(addr: GuestAddr, mem: &dyn MemoryReader) -> Option<Vec<u8>> {
        mem.read(addr, WIDE_INSN_SIZE)
            .or_else(|_| mem.read(addr, INSN_SIZE))
            .ok()
    }

    /// The instruction at `addr`, unless fetching or decoding it fails.
    fn decode_at(&self, addr: GuestAddr, mem: &dyn MemoryReader) -> Option<EbpfInsn> {
        if addr % INSN_SIZE as u64 != 0 {
            return None;
        }
        let bytes = Self::read_slots(addr, mem)?;
        decode_insn(&bytes, self.dialect, self.endian).ok()
    }

    /// Block starts of the function at `entry`: the entry, every taken branch
    /// target, and the instruction after each branch or call. A walk over each
    /// reachable instruction once finds them, so blocks can end at the next
    /// start and no instruction is lifted into two blocks.
    fn discover_leaders(&self, entry: GuestAddr, mem: &dyn MemoryReader) -> BTreeSet<GuestAddr> {
        let mut leaders = BTreeSet::from([entry]);
        let mut pending = vec![entry];
        let mut visited = HashSet::new();
        while let Some(mut pc) = pending.pop() {
            while visited.insert(pc) {
                let Some(insn) = self.decode_at(pc, mem) else {
                    break;
                };
                let Some(next) = pc.checked_add(u64::from(insn.size)) else {
                    break;
                };
                let branch_target = |offset: i64| {
                    let delta = offset.wrapping_mul(INSN_SIZE as i64);
                    next.wrapping_add(delta as u64)
                };
                let starts = match insn.op {
                    EbpfOp::Jump { offset_insns } => {
                        vec![branch_target(i64::from(offset_insns))]
                    }
                    EbpfOp::JumpCond { offset_insns, .. } => {
                        vec![next, branch_target(i64::from(offset_insns))]
                    }
                    EbpfOp::CallImm { .. } | EbpfOp::CallReg { .. } => vec![next],
                    EbpfOp::Exit => vec![],
                    _ => {
                        pc = next;
                        continue;
                    }
                };
                leaders.extend(starts.iter().copied());
                pending.extend(starts);
                break;
            }
        }
        leaders
    }

    /// Lift the block at `addr`, ending it before the next address in
    /// `leaders`. Returns the block and the address after its last byte.
    pub(super) fn lift_block_with_end(
        &mut self,
        addr: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
        leaders: &BTreeSet<GuestAddr>,
    ) -> Result<(SmirBlock, GuestAddr), LiftError> {
        let block_id = ctx.get_or_create_block(addr);
        let mut all_ops = Vec::new();
        let mut extent = crate::ir::GuestExtent::empty(addr);
        let mut current_addr = addr;

        loop {
            let bytes = Self::read_slots(current_addr, mem);
            let lifted = match &bytes {
                Some(bytes) => self.lift_insn(current_addr, bytes, ctx),
                None => Err(LiftError::Internal("unreadable eBPF slot".into())),
            };
            let result = match lifted {
                Ok(result) => result,
                Err(error) => {
                    // A reachable instruction that cannot be lifted traps only
                    // if execution reaches it, exactly as the direct CPU does.
                    let Some((trap, marker_size, consumed)) =
                        self.deferred_trap(current_addr, bytes.as_deref())
                    else {
                        return Err(error);
                    };
                    all_ops.push(SmirOp::new(
                        ctx.next_op_id(),
                        current_addr,
                        OpKind::EbpfInstruction {
                            dialect: self.dialect,
                            endian: self.endian,
                            size: marker_size,
                            jumps: false,
                        },
                    ));
                    let end = extent
                        .record(current_addr, consumed)
                        .map_err(|why| LiftError::Internal(why.into()))?;
                    return Ok((
                        SmirBlock {
                            id: block_id,
                            guest_pc: addr,
                            phis: vec![],
                            ops: all_ops,
                            terminator: Terminator::Trap {
                                kind: TrapKind::Ebpf(trap),
                            },
                            extent: Some(extent),
                            exec_count: 0,
                        },
                        end,
                    ));
                }
            };
            all_ops.extend(result.ops);
            current_addr = extent
                .record(current_addr, result.bytes_consumed as u64)
                .map_err(|why| LiftError::Internal(why.into()))?;

            // Falling through to an address that cannot be fetched or decoded
            // traps there, unlike a jump to it, so the trap stays in the block.
            if !result.control_flow.ends_block()
                && leaders.contains(&current_addr)
                && self.decode_at(current_addr, mem).is_some()
            {
                let block = SmirBlock {
                    id: block_id,
                    guest_pc: addr,
                    phis: vec![],
                    ops: all_ops,
                    terminator: Terminator::Branch {
                        target: ctx.get_or_create_block(current_addr),
                    },
                    extent: Some(extent),
                    exec_count: 0,
                };
                return Ok((block, current_addr));
            }
            if result.control_flow.ends_block() {
                let terminator = match result.control_flow {
                    ControlFlow::Fallthrough | ControlFlow::NextInsn => unreachable!(),
                    ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                        Terminator::Branch {
                            target: ctx.get_or_create_block(target),
                        }
                    }
                    ControlFlow::CondBranch {
                        cond,
                        target,
                        fallthrough,
                    } => {
                        let cond_vreg = ctx.alloc_vreg();
                        all_ops.push(SmirOp::new(
                            ctx.next_op_id(),
                            current_addr - result.bytes_consumed as u64,
                            OpKind::SetCC {
                                dst: cond_vreg,
                                cond,
                                width: OpWidth::W8,
                            },
                        ));
                        Terminator::CondBranch {
                            cond: cond_vreg,
                            true_target: ctx.get_or_create_block(target),
                            false_target: ctx.get_or_create_block(fallthrough),
                        }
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
                        possible_targets: vec![],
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
                    ControlFlow::ReturnTo(target) => Terminator::return_to(target),
                    ControlFlow::Return => Terminator::Return { values: vec![] },
                    ControlFlow::Trap { kind } | ControlFlow::CondTrap { kind, .. } => {
                        Terminator::Trap { kind }
                    }
                    ControlFlow::Syscall => Terminator::Trap {
                        kind: TrapKind::SystemCall,
                    },
                };

                return Ok((
                    SmirBlock {
                        id: block_id,
                        guest_pc: addr,
                        phis: vec![],
                        ops: all_ops,
                        terminator,
                        extent: Some(extent),
                        exec_count: 0,
                    },
                    current_addr,
                ));
            }
        }
    }

    /// The direct-CPU trap for an instruction at `pc` that cannot be lifted,
    /// its fetch-marker size in bytes, and the guest bytes it occupies.
    /// `bytes` holds up to 16 readable bytes, or `None` when the first slot
    /// is unreadable. `EbpfCpu::fetch_and_decode` fetches 16 bytes for any
    /// 0x18 opcode before decoding, so its second-slot fault precedes decode.
    /// Returns `None` for failures with no direct-CPU equivalent.
    fn deferred_trap(&self, pc: GuestAddr, bytes: Option<&[u8]>) -> Option<(EbpfTrap, u8, u64)> {
        let slot = INSN_SIZE as u8;
        if pc % INSN_SIZE as u64 != 0 {
            return Some((
                EbpfTrap::CallOutsideTextSegment { pc, target_pc: pc },
                slot,
                0,
            ));
        }
        let fault = |addr| EbpfTrap::MemoryFault {
            pc,
            fault: EbpfMemFault {
                addr,
                size: INSN_SIZE,
                write: false,
            },
        };
        let Some(bytes) = bytes.filter(|bytes| bytes.len() >= INSN_SIZE) else {
            return Some((fault(pc), slot, 0));
        };
        let wide = bytes[0] == 0x18;
        let marker_size = if wide { WIDE_INSN_SIZE as u8 } else { slot };
        if wide && bytes.len() < WIDE_INSN_SIZE {
            return Some((fault(pc.wrapping_add(8)), marker_size, INSN_SIZE as u64));
        }
        let encoding = &bytes[..usize::from(marker_size)];
        let trap = match decode_insn(encoding, self.dialect, self.endian) {
            Err(error) => EbpfTrap::DecodeError { pc, error },
            Ok(insn) => match insn.op {
                EbpfOp::LoadImm64 {
                    src_type, imm64, ..
                } => self
                    .platform
                    .load_imm64(self.dialect, pc, src_type, imm64)
                    .err()?,
                _ => return None,
            },
        };
        Some((trap, marker_size, u64::from(marker_size)))
    }

    pub(super) fn lift_reachable_function(
        &mut self,
        entry: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<SmirFunction, LiftError> {
        let func_id = ctx.function_id(entry)?;

        // Every successor is a leader, so the leaders' block numbers name all
        // of them without searching the context's address map.
        let leaders = self.discover_leaders(entry, mem);
        let entry_block = ctx.get_or_create_block(entry);
        let mut addresses = HashMap::from([(entry_block, entry)]);
        for &leader in &leaders {
            addresses.insert(ctx.get_or_create_block(leader), leader);
        }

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

            let (block, block_end) = self.lift_block_with_end(addr, mem, ctx, &leaders)?;
            if block.guest_pc < min_addr {
                min_addr = block.guest_pc;
            }
            if block_end > max_addr {
                max_addr = block_end;
            }

            if matches!(
                block.terminator,
                Terminator::Trap {
                    kind: TrapKind::SystemCall
                }
            ) {
                worklist.push(block_end);
            }

            for succ in block.successors() {
                if let Some(&succ_addr) = addresses.get(&succ)
                    && !visited.contains(&succ_addr)
                {
                    worklist.push(succ_addr);
                }
            }

            blocks.push(block);
        }

        Ok(SmirFunction {
            id: func_id,
            entry: entry_block,
            blocks,
            locals: vec![],
            guest_range: (min_addr, max_addr),
            calling_convention: CallingConv::GuestPreserveAll,
            attrs: FunctionAttrs::default(),
            x86_instruction_bytes: std::collections::HashMap::new(),
        })
    }
}
