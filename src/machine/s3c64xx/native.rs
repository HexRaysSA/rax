//! Compilation of bounded S3C64xx ARM/Thumb regions. The architectural
//! dispatcher handles the first instruction beyond the native frontier.

use std::collections::HashMap;

use crate::isa::arm::decoder::Condition as ArmCondition;
use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{BlockId, FunctionId, OpId, SourceArch};
use crate::smir::ir::{SmirBlock, SmirFunction, Terminator};
use crate::smir::lift::aarch32::Aarch32Lifter;
use crate::smir::lift::thumb::ThumbLifter;
use crate::smir::lift::{ControlFlow, LiftContext, LiftResult, SmirLifter};
use crate::smir::lower::SmirLowerer;
use crate::smir::lower::cross::aarch32_guest_to_x86_64_host::{
    Aarch32X86_64Lowerer, slice::Instruction,
};
use crate::smir::lower::runtime::{ExecMem, is_aarch32_x86_64_native_safe_excluding_with_mem};

const MAX_INSTRUCTIONS: usize = 32;
pub(super) const MAX_BYTES: usize = MAX_INSTRUCTIONS * 4;

pub(super) struct Region {
    pub(super) bytes: Box<[u8]>,
    pub(super) code: ExecMem,
    pub(super) entry: usize,
    pub(super) uses_memory: bool,
}

fn lift(
    pc: u32,
    thumb: bool,
    bytes: &[u8],
    ctx: &mut LiftContext,
) -> Option<(LiftResult, Instruction)> {
    let address = u64::from(pc);
    if thumb {
        let result = ThumbLifter::new().lift_insn(address, bytes, ctx).ok()?;
        // ARM1176 supports the legacy 32-bit BL/BLX pair. Stay with the
        // architectural decoder for Thumb-2 forms and legacy half-pairs.
        if result.bytes_consumed != 2 {
            return None;
        }
        return Some((
            result,
            Instruction {
                size: 2,
                predicate: None,
            },
        ));
    }

    let mut lifter = Aarch32Lifter::new();
    if let Ok(result) = lifter.lift_insn(address, bytes, ctx) {
        return Some((
            result,
            Instruction {
                size: 4,
                predicate: None,
            },
        ));
    }
    let mut word: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
    let cond = ArmCondition::from_bits(word[3] >> 4);
    let predicate = Aarch32Lifter::branch_condition(cond, address).ok()?;
    word[3] = (word[3] & 15) | 0xe0;
    let result = lifter.lift_insn(address, &word, ctx).ok()?;
    if !matches!(
        result.control_flow,
        ControlFlow::Fallthrough | ControlFlow::NextInsn
    ) {
        return None;
    }
    Some((
        result,
        Instruction {
            size: 4,
            predicate: Some(predicate),
        },
    ))
}

pub(super) fn compile(start: u32, thumb: bool, bytes: &[u8]) -> Option<Region> {
    let mut instructions = Vec::new();
    let mut consumed = 0;
    let mut uses_memory = false;
    let mut ctx = LiftContext::new(if thumb {
        SourceArch::Thumb
    } else {
        SourceArch::Aarch32
    });
    for _ in 0..MAX_INSTRUCTIONS {
        let pc = start.checked_add(consumed as u32)?;
        let Some((result, instruction)) = lift(pc, thumb, &bytes[consumed..], &mut ctx) else {
            break;
        };
        let memory = result
            .ops
            .iter()
            .filter(|op| op.kind.reads_memory() || op.kind.writes_memory());
        let mut memory = memory.peekable();
        let uses_instruction_memory = memory.peek().is_some();
        let mut store = false;
        if let Some(op) = memory.next() {
            store = matches!(op.kind, OpKind::Store { .. });
            if (!store && !matches!(op.kind, OpKind::Load { .. })) || memory.next().is_some() {
                break;
            }
        }
        let control = result.control_flow;
        if !matches!(
            control,
            ControlFlow::Fallthrough
                | ControlFlow::NextInsn
                | ControlFlow::Branch { .. }
                | ControlFlow::DirectBranch(_)
                | ControlFlow::CondBranch { .. }
                | ControlFlow::CondBranchReg { .. }
                | ControlFlow::Call { .. }
                | ControlFlow::IndirectBranch { .. }
        ) {
            break;
        }
        let id = BlockId(instructions.len() as u32);
        let mut block = SmirBlock::new(id, u64::from(pc));
        block.ops = result.ops;
        // Validate each prefix instruction before extending the graph so an
        // unsupported instruction cannot discard an otherwise native prefix.
        let mut probe = SmirFunction::new(FunctionId(0), id, u64::from(pc));
        block.set_terminator(Terminator::Return { values: Vec::new() });
        probe.add_block(block);
        if !is_aarch32_x86_64_native_safe_excluding_with_mem(&probe, &HashMap::new(), true) {
            break;
        }
        let next_pc = pc.wrapping_add(u32::from(instruction.size));
        instructions.push((probe.blocks.remove(0), instruction, control, next_pc, store));
        consumed += usize::from(instruction.size);
        uses_memory |= uses_instruction_memory;
        if store
            || consumed == bytes.len()
            || matches!(
                instructions.last()?.2,
                ControlFlow::Branch { .. }
                    | ControlFlow::DirectBranch(_)
                    | ControlFlow::Call { .. }
                    | ControlFlow::IndirectBranch { .. }
            )
        {
            break;
        }
    }
    if instructions.is_empty() {
        return None;
    }
    let internal: HashMap<_, _> = instructions
        .iter()
        .map(|(block, ..)| (block.guest_pc, block.id))
        .collect();
    let mut exits = HashMap::new();
    let mut next_id = instructions.len() as u32;
    let mut target = |addr: u64, external: bool| {
        if !external && let Some(&id) = internal.get(&addr) {
            return id;
        }
        let id = BlockId(next_id);
        next_id += 1;
        exits.insert(id, addr);
        id
    };
    let mut function = SmirFunction::new(FunctionId(0), BlockId(0), u64::from(start));
    let mut sizes = HashMap::new();
    for (mut block, instruction, control, next_pc, store) in instructions {
        let next = u64::from(next_pc);
        let term = match control {
            ControlFlow::Fallthrough | ControlFlow::NextInsn => Terminator::Branch {
                target: target(next, store),
            },
            ControlFlow::Branch { target: addr } | ControlFlow::DirectBranch(addr) => {
                Terminator::Branch {
                    target: target(addr, false),
                }
            }
            ControlFlow::CondBranch {
                cond,
                target: taken,
                fallthrough,
            } => {
                let dst = ctx.alloc_vreg();
                block.ops.push(SmirOp::new(
                    OpId(block.ops.len() as u16),
                    block.guest_pc,
                    OpKind::TestCondition { dst, cond },
                ));
                Terminator::CondBranch {
                    cond: dst,
                    true_target: target(taken, false),
                    false_target: target(fallthrough, false),
                }
            }
            ControlFlow::CondBranchReg {
                cond,
                taken,
                not_taken,
            } => Terminator::CondBranch {
                cond,
                true_target: target(taken, false),
                false_target: target(not_taken, false),
            },
            ControlFlow::Call { target: callee } => Terminator::Call {
                target: callee,
                args: Vec::new(),
                continuation: target(next, true),
            },
            ControlFlow::IndirectBranch { target } => Terminator::IndirectBranch {
                target,
                possible_targets: Vec::new(),
            },
            _ => return None,
        };
        block.set_terminator(term);
        sizes.insert(block.id, instruction);
        function.add_block(block);
    }
    for (&id, &addr) in &exits {
        function.add_block(SmirBlock::new(id, addr));
    }
    if !is_aarch32_x86_64_native_safe_excluding_with_mem(&function, &exits, uses_memory) {
        return None;
    }
    let mut lowerer = Aarch32X86_64Lowerer::new();
    lowerer.set_mem_helpers(uses_memory);
    lowerer.set_native_exits(exits);
    lowerer.set_slice_instructions(sizes);
    let lowered = lowerer.lower_function(&function).ok()?;
    let code = ExecMem::new(&lowerer.finalize().ok()?).ok()?;
    Some(Region {
        bytes: bytes[..consumed].into(),
        code,
        entry: lowered.entry_offset,
        uses_memory,
    })
}
