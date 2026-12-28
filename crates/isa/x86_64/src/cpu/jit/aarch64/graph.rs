//! Region graph with one guest instruction for each block.
//!
//! Every instruction that the direct path or a jump can reach within the code
//! window belongs to the region. An instruction that the lifter does not know
//! becomes a block for the interpreter, so it never prevents a region.

use std::collections::{HashMap, HashSet, VecDeque};

use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    ArchReg, BlockId, FunctionId, MemWidth, OpId, OpWidth, SignExtend, SourceArch, VReg,
};
use rax_smir::ir::{
    CallTarget, SmirBlock, SmirFunction, Terminator, TrapKind, X86InstructionBytes,
};
use rax_smir::lift::x86_64::{X86_64Lifter, X86LiftMode};
use rax_smir::lift::{ControlFlow, LiftContext, LiftResult, SmirLifter};

use super::extensions::Extensions;

/// Bound on the compile time of one region. Execution continues behind it in
/// another region.
const MAX_INSTRUCTIONS: usize = 512;
const MAX_INSTRUCTION_BYTES: usize = 15;

/// Guest code and the mode in which it runs.
pub(super) struct CodeWindow<'a> {
    pub(super) entry: u64,
    /// Bytes from `entry` on.
    pub(super) bytes: &'a [u8],
    pub(super) mode: X86LiftMode,
    /// Last offset in the code segment outside 64-bit mode.
    pub(super) code_limit: u64,
    pub(super) segmented: bool,
    pub(super) stack_width_16: bool,
    pub(super) extensions: Extensions,
}

pub(super) struct RegionGraph {
    pub(super) function: SmirFunction,
    /// Blocks outside the region with their guest PCs.
    pub(super) exits: HashMap<BlockId, u64>,
    /// Blocks that only the interpreter can execute.
    pub(super) callouts: HashSet<BlockId>,
}

struct Builder<'a> {
    window: &'a CodeWindow<'a>,
    lifter: X86_64Lifter,
    context: LiftContext,
    graph: RegionGraph,
    pending: VecDeque<u64>,
    /// Every referenced block and its guest PC.
    referenced: HashMap<u64, BlockId>,
}

/// Lift the region that starts at the window's entry. Returns `None` if not a
/// single byte of the first instruction is readable.
pub(super) fn build_region(window: &CodeWindow<'_>) -> Option<RegionGraph> {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(window.mode);
    lifter.set_segmented_addressing(window.segmented);
    lifter.set_stack_width_16(window.stack_width_16);
    lifter.set_interpreter_frontiers(true);
    lifter.set_instruction_retirement(true);
    lifter.set_x87_availability_checks(true);
    lifter.set_sse_alignment_checks(true);

    let mut context = LiftContext::new(SourceArch::X86_64);
    let entry = context.get_or_create_block(window.entry);
    let mut function = SmirFunction::new(FunctionId(window.entry as u32), entry, window.entry);
    let mode64 = window.mode == X86LiftMode::Mode64;
    function.attrs.preserve_interpreter_frontiers = true;
    function.attrs.precise_memory_exits = true;
    function.attrs.x86_instruction_retirement = true;
    function.attrs.x86_mode32 = window.mode == X86LiftMode::Mode32;
    function.attrs.x86_mode16 = window.mode == X86LiftMode::Mode16;
    function.attrs.x86_stack16 = !mode64 && window.stack_width_16;
    function.attrs.x86_segmented = !mode64 && window.segmented;

    let mut builder = Builder {
        window,
        lifter,
        context,
        graph: RegionGraph {
            function,
            exits: HashMap::new(),
            callouts: HashSet::new(),
        },
        pending: VecDeque::from([window.entry]),
        referenced: HashMap::from([(window.entry, entry)]),
    };
    builder.run()?;
    Some(builder.graph)
}

/// Whether an instruction outside 64-bit mode has the prefix 66.
fn has_operand_size_prefix(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .take_while(|byte| {
            matches!(
                byte,
                0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0xF0 | 0xF2 | 0xF3
            )
        })
        .any(|byte| *byte == 0x66)
}

impl Builder<'_> {
    fn run(&mut self) -> Option<()> {
        self.bytes_at(self.window.entry)?;
        let mut built = HashSet::new();
        while built.len() < MAX_INSTRUCTIONS {
            let Some(pc) = self.pending.pop_front() else {
                break;
            };
            if built.contains(&pc) {
                continue;
            }
            if let Some(block) = self.instruction(pc) {
                self.graph.function.add_block(block);
                built.insert(pc);
            }
        }
        self.graph.exits = self
            .referenced
            .iter()
            .filter(|(pc, _)| !built.contains(pc))
            .map(|(pc, id)| (*id, *pc))
            .collect();
        Some(())
    }

    /// The readable bytes of the instruction at `pc`, or `None` outside the
    /// window.
    fn bytes_at(&self, pc: u64) -> Option<&[u8]> {
        let offset = usize::try_from(pc.checked_sub(self.window.entry)?).ok()?;
        let rest = self.window.bytes.get(offset..)?;
        (!rest.is_empty()).then(|| &rest[..rest.len().min(MAX_INSTRUCTION_BYTES)])
    }

    /// Refer to the block at `pc` and lift it later. EIP continues at 0 behind an
    /// instruction at the end of 4 GiB.
    fn successor(&mut self, pc: u64) -> BlockId {
        let pc = match self.window.mode {
            X86LiftMode::Mode64 => pc,
            _ => pc & u64::from(u32::MAX),
        };
        let id = self.context.get_or_create_block(pc);
        self.referenced.insert(pc, id);
        self.pending.push_back(pc);
        id
    }

    /// The block of the instruction at `pc`, or `None` if the region ends in
    /// front of it.
    fn instruction(&mut self, pc: u64) -> Option<SmirBlock> {
        let bytes: Vec<u8> = self.bytes_at(pc)?.to_vec();
        let id = self.context.get_or_create_block(pc);
        let mut block = SmirBlock::new(id, pc);
        let lifted = self
            .lifter
            .lift_insn(pc, &bytes, &mut self.context)
            .ok()
            .filter(|result| (1..=bytes.len()).contains(&result.bytes_consumed));
        let length = match lifted {
            // The dispatcher halts the CPU and reports it to its caller.
            Some(LiftResult {
                control_flow:
                    ControlFlow::Trap {
                        kind: TrapKind::Halt,
                    },
                ..
            }) if pc != self.window.entry => return None,
            Some(mut result) => {
                let length = result.bytes_consumed;
                if self.window.mode == X86LiftMode::Mode16
                    && !has_operand_size_prefix(&bytes[..length])
                {
                    self.narrow_jump_target(pc, &mut result);
                }
                self.terminate(&mut block, pc, result);
                if self
                    .window
                    .extensions
                    .refuse(self.window.mode, &bytes[..length])
                {
                    self.graph.callouts.insert(id);
                }
                length
            }
            None => {
                // The end of the window can hide a part of the instruction. A
                // region that starts there has a new window.
                if bytes.len() < MAX_INSTRUCTION_BYTES && pc != self.window.entry {
                    return None;
                }
                block.terminator = Terminator::Return { values: vec![] };
                self.graph.callouts.insert(id);
                bytes.len()
            }
        };
        let source = X86InstructionBytes::new(&bytes[..length])?;
        self.graph
            .function
            .x86_instruction_bytes
            .insert((id, pc), source);
        Some(block)
    }

    /// Load the 16-bit target of `FF /4` in the block. The lifter leaves its size
    /// to the consumer, because the terminators do not have one.
    fn narrow_jump_target(&mut self, pc: u64, result: &mut LiftResult) {
        let target = self.context.alloc_vreg();
        let kind = match &result.control_flow {
            ControlFlow::IndirectBranch {
                target: register @ VReg::Arch(ArchReg::X86(source)),
            } if source.gpr_index().is_some() => OpKind::ZeroExtend {
                dst: target,
                src: *register,
                from_width: OpWidth::W16,
                to_width: OpWidth::W64,
            },
            ControlFlow::IndirectBranchMem { addr } => OpKind::Load {
                dst: target,
                addr: addr.clone(),
                width: MemWidth::B2,
                sign: SignExtend::Zero,
            },
            _ => return,
        };
        let id = OpId(result.ops.len() as u16);
        result.ops.push(SmirOp::new(id, pc, kind));
        result.control_flow = ControlFlow::IndirectBranch { target };
    }

    /// Target of the direct near branch in `block`, which only the interpreter
    /// executes if the branch raises #GP when it is taken.
    fn branch_target(&mut self, block: &SmirBlock, target: u64) -> BlockId {
        self.check_target(block, target);
        self.successor(target)
    }

    /// Leave the direct near branch in `block` to the interpreter if a jump to
    /// `target` raises #GP.
    fn check_target(&mut self, block: &SmirBlock, target: u64) {
        let is_valid = if self.window.mode == X86LiftMode::Mode64 {
            ((target << 16) as i64 >> 16) as u64 == target
        } else {
            target <= self.window.code_limit
        };
        if !is_valid {
            self.graph.callouts.insert(block.id);
        }
    }

    fn terminate(&mut self, block: &mut SmirBlock, pc: u64, result: LiftResult) {
        let next = pc.wrapping_add(result.bytes_consumed as u64);
        block.ops = result.ops;
        block.terminator = match result.control_flow {
            ControlFlow::Fallthrough | ControlFlow::NextInsn => Terminator::Branch {
                target: self.successor(next),
            },
            ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                Terminator::Branch {
                    target: self.branch_target(block, target),
                }
            }
            ControlFlow::CondBranch {
                cond,
                target,
                fallthrough,
            } => {
                let condition = self.context.alloc_vreg();
                block.ops.push(SmirOp::new(
                    OpId(block.ops.len() as u16),
                    pc,
                    OpKind::TestCondition {
                        dst: condition,
                        cond,
                    },
                ));
                Terminator::CondBranch {
                    cond: condition,
                    true_target: self.branch_target(block, target),
                    false_target: self.successor(fallthrough),
                }
            }
            ControlFlow::CondBranchReg {
                cond,
                taken,
                not_taken,
            } => Terminator::CondBranch {
                cond,
                true_target: self.branch_target(block, taken),
                false_target: self.branch_target(block, not_taken),
            },
            ControlFlow::CondTrap { fallthrough, .. } => {
                // The interpreter raises the exception.
                self.graph.callouts.insert(block.id);
                Terminator::Branch {
                    target: self.successor(fallthrough),
                }
            }
            ControlFlow::IndirectBranch { target } => Terminator::IndirectBranch {
                target,
                possible_targets: vec![],
            },
            ControlFlow::IndirectBranchMem { addr } => Terminator::IndirectBranchMem {
                addr,
                possible_targets: vec![],
            },
            ControlFlow::Call { target } => {
                // The callee belongs to another region, which returns to the code
                // behind the call.
                if let CallTarget::GuestAddr(target) = target {
                    self.check_target(block, target);
                }
                Terminator::Call {
                    target,
                    args: vec![],
                    continuation: self.successor(next),
                }
            }
            ControlFlow::ReturnTo(target) => Terminator::Return {
                values: vec![target],
            },
            ControlFlow::Return => Terminator::Return { values: vec![] },
            ControlFlow::Trap { .. } | ControlFlow::Syscall => {
                self.graph.callouts.insert(block.id);
                Terminator::Return { values: vec![] }
            }
        };
    }
}
