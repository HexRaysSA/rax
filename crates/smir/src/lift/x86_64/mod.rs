//! x86_64 instruction lifter.
//!
//! This module lifts x86_64 machine code to SMIR. Unlike AArch64 which has a clean
//! decoder, x86 decoding is interleaved with lifting due to variable-length encoding.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::ir::flags::{FlagSet, FlagUpdate};
use crate::ir::memory::MemoryError;
use crate::ir::ops::{
    OpKind, SmirOp, X86CountKind, X86MonitorMwaitOp, X86OpHint, X86ReadPmcOp, X86ReadTscOp,
    X86SsePrefix, X86VecAlign, X86VecMap, X86WaitPkgOp,
};
use crate::ir::types::*;
use crate::ir::{CallTarget, SmirBlock, SmirFunction, Terminator, TrapKind, X86InstructionBytes};
use crate::lift::{ControlFlow, LiftContext, LiftError, LiftResult, MemoryReader, SmirLifter};

pub use crate::ir::X86LiftMode;

mod apx;
pub mod avx10;
mod common;
mod decode;
pub use decode::*;
mod dispatch;
mod scalar;
pub use scalar::*;
mod simd;
pub(crate) use simd::x86_fp_binary_operation;
#[cfg(test)]
mod decode_tests;

fn x86_rotate_flags() -> FlagUpdate {
    FlagUpdate::Specific(FlagSet::CF.union(FlagSet::OF))
}

fn x86_bextr_flags() -> FlagUpdate {
    FlagUpdate::Specific(FlagSet::CF.union(FlagSet::ZF).union(FlagSet::OF))
}

fn x86_bzhi_flags() -> FlagUpdate {
    FlagUpdate::Specific(
        FlagSet::CF
            .union(FlagSet::ZF)
            .union(FlagSet::SF)
            .union(FlagSet::OF),
    )
}

fn x86_bls_flags() -> FlagUpdate {
    FlagUpdate::Specific(
        FlagSet::CF
            .union(FlagSet::ZF)
            .union(FlagSet::SF)
            .union(FlagSet::OF),
    )
}

const APX_CCMP_FLAGS_MASK: i64 = 0x8D5; // CF, PF, AF, ZF, SF, OF

// ============================================================================
// x86_64 Lifter
// ============================================================================

/// x86_64 instruction lifter
pub struct X86_64Lifter {
    /// Architectural decode/lift mode (`Mode64`, `Mode32`, or `Mode16`).
    mode: X86LiftMode,
    /// Emit explicit segment-base addressing (`CS`/`DS`/`ES`/`SS`/`FS`/`GS`)
    /// for non-64-bit memory operands and stack accesses.
    segmented_addressing: bool,
    /// Use 16-bit stack address size (`!CS.L && !SS.DB`, wrapping `SP` modulo
    /// 2^16 while preserving `ESP[31:16]`).
    stack_width_16: bool,
    /// End a partially lifted block at an explicit interpreter frontier when
    /// decoding reaches an unsupported, invalid, incomplete, or unreadable
    /// instruction. Individual
    /// instruction lifting still reports the exact error, while region lifting
    /// can retain all preceding native work and hand control back at the exact
    /// faulting/unsupported guest PC.
    interpreter_frontiers: bool,
    /// Lift-through-calls: when set, `lift_function` follows a `CALL`'s
    /// continuation (return address) and keeps lifting the caller's CFG past the
    /// call, instead of ending the function at the call. Used by the JIT's
    /// lift-through-calls path (the call itself lowers to a runtime call-out).
    /// `max_blocks` bounds the lifted CFG so a large/looping function can't lift
    /// unboundedly.
    lift_through_calls: bool,
    /// Cap on lifted blocks (only enforced under `lift_through_calls`).
    max_blocks: usize,
    /// Exact instruction provenance accumulated by `lift_block` for transfer to
    /// the next `lift_function` result. The block ID participates in the key so
    /// synthetic ops carrying another block's guest PC cannot claim its bytes.
    lifted_instruction_bytes: HashMap<(BlockId, GuestAddr), X86InstructionBytes>,
    /// Preserve one guest instruction per block for native retirement.
    instruction_retirement: bool,
    /// When set under `interpreter_frontiers`, keep near register-indirect
    /// `JMP r` (`FF /4`) inside the lifted CFG for native dynamic-exit lowering.
    native_indirect_branch: bool,
    /// When set under `interpreter_frontiers`, keep near memory-indirect
    /// `JMP [mem]` (`FF /4`) inside the lifted CFG for native dynamic-exit lowering.
    native_indirect_branch_mem: bool,
    /// When set under `interpreter_frontiers`, keep near `RET` (`C3`/`C2 imm16`)
    /// inside the lifted CFG for native dynamic-exit lowering instead of
    /// terminating before `RET`.
    native_near_return: bool,
    /// Emit an operation for `FWAIT`, `FNOP`, `FNENI`, `FNDISI` and `FNSETPM`.
    x87_availability_checks: bool,
    /// Check the alignment of the operands of all legacy SSE instructions.
    sse_alignment_checks: bool,
    /// Synthetic trap blocks emitted by `ControlFlow::CondTrap` (e.g. `BOUND`/`INTO`)
    /// awaiting insertion into the lifted `SmirFunction`.
    pending_trap_blocks: Vec<SmirBlock>,
}

impl Default for X86_64Lifter {
    fn default() -> Self {
        Self::new()
    }
}

impl X86_64Lifter {
    /// Create a new x86_64 lifter
    pub fn new() -> Self {
        X86_64Lifter {
            mode: X86LiftMode::Mode64,
            segmented_addressing: false,
            stack_width_16: false,
            interpreter_frontiers: false,
            lift_through_calls: false,
            max_blocks: 0,
            lifted_instruction_bytes: HashMap::new(),
            instruction_retirement: false,
            native_indirect_branch: false,
            native_indirect_branch_mem: false,
            native_near_return: false,
            x87_availability_checks: false,
            sse_alignment_checks: false,
            pending_trap_blocks: Vec::new(),
        }
    }

    /// Construct a lifter that reports errors without interpreter frontiers.
    pub fn strict() -> Self {
        Self::new()
    }

    /// Select the architectural execution mode (`Mode64`, `Mode32`, or `Mode16`).
    pub fn set_mode(&mut self, mode: X86LiftMode) {
        self.mode = mode;
    }

    /// Return the currently configured architectural execution mode.
    pub fn mode(&self) -> X86LiftMode {
        self.mode
    }

    /// Enable explicit segment-base addressing (`CS`/`DS`/`ES`/`SS`/`FS`/`GS`)
    /// for non-64-bit modes.
    pub fn set_segmented_addressing(&mut self, enabled: bool) {
        self.segmented_addressing = enabled;
    }

    /// Configure 16-bit stack address width (`!CS.L && !SS.DB`).
    pub fn set_stack_width_16(&mut self, enabled: bool) {
        self.stack_width_16 = enabled;
    }

    /// Retain a supported region prefix when a later instruction must execute
    /// in the interpreter. The generated frontier contains no guest operation;
    /// the JIT records its guest PC and exits before executing that instruction.
    pub fn set_interpreter_frontiers(&mut self, enabled: bool) {
        self.interpreter_frontiers = enabled;
    }

    /// Preserve each successfully lifted instruction as one CFG block.
    /// Native runtimes can then count dynamic completion without inferring
    /// instruction counts from byte distances or surviving optimized ops.
    pub fn set_instruction_retirement(&mut self, enabled: bool) {
        self.instruction_retirement = enabled;
    }

    /// Enable lift-through-calls with a block cap (see the field docs).
    pub fn set_lift_through_calls(&mut self, max_blocks: usize) {
        self.lift_through_calls = true;
        self.max_blocks = max_blocks;
    }

    /// Admit near indirect `JMP r/m` (`FF /4`) into the lifted CFG under
    /// `interpreter_frontiers` so the native x86-64 lowerer can execute them
    /// as dynamic-target exits.
    pub fn set_native_indirect_branch(&mut self, reg: bool, mem: bool) {
        self.native_indirect_branch = reg;
        self.native_indirect_branch_mem = mem;
    }

    /// Admit near `RET` (`C3`/`C2 imm16`) into the lifted CFG under
    /// `interpreter_frontiers` for native dynamic-exit lowering.
    pub fn set_native_near_return(&mut self, enabled: bool) {
        self.native_near_return = enabled;
    }

    /// Emit [`X86X87ControlKind::Wait`] for `FWAIT` and
    /// [`X86X87ControlKind::NoOperation`] for `FNOP`, `FNENI`, `FNDISI` and
    /// `FNSETPM`. These instructions have no effect except #NM and #MF, and
    /// lift to no operation by default. A caller that does not check for these
    /// exceptions itself needs the operations.
    ///
    /// [`X86X87ControlKind::Wait`]: crate::ir::ops::X86X87ControlKind::Wait
    /// [`X86X87ControlKind::NoOperation`]: crate::ir::ops::X86X87ControlKind::NoOperation
    pub fn set_x87_availability_checks(&mut self, enabled: bool) {
        self.x87_availability_checks = enabled;
    }

    /// Emit [`OpKind::X86CheckAlignment`] for the 128-bit memory operand of every
    /// legacy SSE instruction that raises #GP if it is not aligned. By default
    /// only a part of these instructions has the check.
    ///
    /// [`OpKind::X86CheckAlignment`]: crate::ir::ops::OpKind::X86CheckAlignment
    pub fn set_sse_alignment_checks(&mut self, enabled: bool) {
        self.sse_alignment_checks = enabled;
    }
}

// ============================================================================
// SmirLifter Implementation
// ============================================================================

fn x86_interpreter_frontier_error(error: &LiftError) -> bool {
    matches!(
        error,
        LiftError::InvalidEncoding { .. }
            | LiftError::Unsupported { .. }
            | LiftError::MemoryError { .. }
            | LiftError::Incomplete { .. }
    )
}

fn x86_interpreter_frontier_control_flow(
    result: &LiftResult,
    mode: X86LiftMode,
    lift_through_calls: bool,
    native_indirect_branch: bool,
    native_indirect_branch_mem: bool,
    native_near_return: bool,
) -> bool {
    // A REX2 encoding starts with a guard that leaves the region without
    // effects while APX is disabled.
    let ops = match result.ops.split_first() {
        Some((guard, rest)) if guard.is_x86_apx_guard() => rest,
        _ => &result.ops[..],
    };
    match &result.control_flow {
        ControlFlow::IndirectBranch { target }
            if matches!(
                result.ops.last(),
                Some(SmirOp {
                    kind: OpKind::X86FarJump(jump),
                    ..
                }) if jump.target == *target
            ) || matches!(
                result.ops.last(),
                Some(SmirOp {
                    kind: OpKind::X86FarCall(call),
                    ..
                }) if call.target == *target
            ) || matches!(
                result.ops.last(),
                Some(SmirOp {
                    kind: OpKind::X86FarReturn(ret),
                    ..
                }) if ret.target == *target
            ) || matches!(
                result.ops.last(),
                Some(SmirOp {
                    kind: OpKind::X86FastSystemTransfer(transfer),
                    ..
                }) if transfer.target == *target
            ) =>
        {
            false
        }
        ControlFlow::IndirectBranch { target }
            if native_indirect_branch
                && ops.is_empty()
                && matches!(target, VReg::Arch(ArchReg::X86(reg)) if reg.gpr_index().is_some()) =>
        {
            false
        }
        // A near CALL or JMP with a 16-bit target computes it in the block.
        ControlFlow::IndirectBranch {
            target: VReg::Virtual(_),
        } if native_indirect_branch && mode != X86LiftMode::Mode64 => false,
        ControlFlow::IndirectBranchMem { addr }
            if native_indirect_branch_mem && ops.is_empty() && addr.is_x86_state_backed_shape() =>
        {
            false
        }
        ControlFlow::ReturnTo(target)
            if native_near_return
                && ops.len() == 2
                && matches!(
                    &ops[0].kind,
                    OpKind::Load {
                        dst: dst @ VReg::Virtual(_),
                        width,
                        sign: SignExtend::Zero,
                        ..
                    } if dst == target && match mode {
                        X86LiftMode::Mode64 => *width == MemWidth::B8,
                        X86LiftMode::Mode32 | X86LiftMode::Mode16 => {
                            matches!(width, MemWidth::B4 | MemWidth::B2)
                        }
                    }
                )
                && matches!(
                    &ops[1].kind,
                    OpKind::Add {
                        dst: VReg::Arch(ArchReg::X86(X86Reg::Rsp)),
                        src1: VReg::Arch(ArchReg::X86(X86Reg::Rsp)),
                        src2: SrcOperand::Imm(_),
                        width: OpWidth::W64 | OpWidth::W32 | OpWidth::W16,
                        flags: FlagUpdate::None,
                    }
                ) =>
        {
            false
        }
        ControlFlow::IndirectBranch { .. }
        | ControlFlow::IndirectBranchMem { .. }
        | ControlFlow::Return
        | ControlFlow::ReturnTo(_)
        | ControlFlow::Trap { .. }
        | ControlFlow::Syscall => true,
        ControlFlow::Call { target } => {
            !lift_through_calls
                || !match target {
                    CallTarget::GuestAddr(_) | CallTarget::Indirect(_) => true,
                    CallTarget::IndirectMem(addr) => addr.is_x86_state_backed_shape(),
                    CallTarget::X86IndirectMemAddr32(addr) => {
                        addr.is_x86_addr32_state_backed_shape()
                    }
                    _ => false,
                }
        }
        _ => false,
    }
}

fn terminate_at_interpreter_frontier(
    block: &mut SmirBlock,
    block_addr: GuestAddr,
    frontier_pc: GuestAddr,
    ctx: &mut LiftContext,
    enqueue: &mut impl FnMut(GuestAddr),
) {
    block.terminator = if frontier_pc == block_addr {
        // No instruction in this block can execute natively. Represent it as a
        // zero-op frontier so the runtime can reject an entry frontier or route
        // an incoming native edge back to the interpreter at this exact PC.
        Terminator::Return { values: vec![] }
    } else {
        // Preserve the supported prefix as executable native work. The target
        // is subsequently lifted into the zero-op frontier above.
        enqueue(frontier_pc);
        Terminator::Branch {
            target: ctx.get_or_create_block(frontier_pc),
        }
    };
}

impl X86_64Lifter {
    fn lift_block_with_successors<'bytes>(
        &mut self,
        addr: GuestAddr,
        read: &mut impl FnMut(GuestAddr) -> Result<Cow<'bytes, [u8]>, MemoryError>,
        ctx: &mut LiftContext,
        mut enqueue: impl FnMut(GuestAddr),
    ) -> Result<SmirBlock, LiftError> {
        let block_id = ctx.get_or_create_block(addr);
        let mut block = SmirBlock::new(block_id, addr);
        let mut extent = crate::ir::GuestExtent::empty(addr);

        let mut pc = addr;
        loop {
            // Read instruction bytes
            let bytes = match read(pc) {
                Ok(bytes) => bytes,
                Err(error) => {
                    let error = LiftError::MemoryError { addr: pc, error };
                    if self.interpreter_frontiers && x86_interpreter_frontier_error(&error) {
                        terminate_at_interpreter_frontier(&mut block, addr, pc, ctx, &mut enqueue);
                        break;
                    }
                    return Err(error);
                }
            };

            ctx.guest_pc = pc;
            let result = match self.lift_insn_inner(pc, &bytes, ctx) {
                Ok(result) => result,
                Err(error)
                    if self.interpreter_frontiers && x86_interpreter_frontier_error(&error) =>
                {
                    terminate_at_interpreter_frontier(&mut block, addr, pc, ctx, &mut enqueue);
                    break;
                }
                Err(error) => return Err(error),
            };

            // Ordinary terminal instructions are interpreter frontiers too.
            // Split them before appending their instruction-local ops so a
            // supported straight-line prefix remains native while the exact
            // terminal PC (RET/HLT/syscall/indirect/unsupported CALL form) is
            // re-executed by the interpreter. Supported callout forms remain in
            // the native block when lift-through-calls is enabled.
            if self.interpreter_frontiers
                && x86_interpreter_frontier_control_flow(
                    &result,
                    self.mode,
                    self.lift_through_calls,
                    self.native_indirect_branch,
                    self.native_indirect_branch_mem,
                    self.native_near_return,
                )
            {
                terminate_at_interpreter_frontier(&mut block, addr, pc, ctx, &mut enqueue);
                break;
            }

            if let Some(instruction) = X86InstructionBytes::new(&bytes[..result.bytes_consumed]) {
                self.lifted_instruction_bytes
                    .insert((block_id, pc), instruction);
            }

            // Add ops to block
            block.ops.extend(result.ops);
            let instruction_pc = pc;
            pc = extent
                .record(pc, result.bytes_consumed as u64)
                .map_err(|why| LiftError::Internal(why.into()))?;

            // Check for block-ending control flow
            match result.control_flow {
                ControlFlow::Fallthrough | ControlFlow::NextInsn => {
                    if self.instruction_retirement {
                        enqueue(pc);
                        block.terminator = Terminator::Branch {
                            target: ctx.get_or_create_block(pc),
                        };
                        break;
                    }
                    continue;
                }
                ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                    enqueue(target);
                    block.terminator = Terminator::Branch {
                        target: ctx.get_or_create_block(target),
                    };
                    break;
                }
                ControlFlow::CondBranch {
                    cond,
                    target,
                    fallthrough,
                } => {
                    enqueue(target);
                    enqueue(fallthrough);
                    // We need a VReg holding the condition result
                    let cond_vreg = ctx.alloc_vreg();
                    block.ops.push(SmirOp::new(
                        OpId(block.ops.len() as u16),
                        if self.instruction_retirement {
                            instruction_pc
                        } else {
                            pc
                        },
                        OpKind::TestCondition {
                            dst: cond_vreg,
                            cond,
                        },
                    ));
                    block.terminator = Terminator::CondBranch {
                        cond: cond_vreg,
                        true_target: ctx.get_or_create_block(target),
                        false_target: ctx.get_or_create_block(fallthrough),
                    };
                    break;
                }
                ControlFlow::CondBranchReg {
                    cond,
                    taken,
                    not_taken,
                } => {
                    enqueue(taken);
                    enqueue(not_taken);
                    block.terminator = Terminator::CondBranch {
                        cond,
                        true_target: ctx.get_or_create_block(taken),
                        false_target: ctx.get_or_create_block(not_taken),
                    };
                    break;
                }
                ControlFlow::IndirectBranch { target } => {
                    block.terminator = Terminator::IndirectBranch {
                        target,
                        possible_targets: vec![],
                    };
                    break;
                }
                ControlFlow::IndirectBranchMem { addr } => {
                    block.terminator = Terminator::IndirectBranchMem {
                        addr,
                        possible_targets: vec![],
                    };
                    break;
                }
                ControlFlow::Call { target } => {
                    if self.lift_through_calls {
                        enqueue(pc);
                    }
                    let continuation = ctx.get_or_create_block(pc);
                    block.terminator = Terminator::Call {
                        target,
                        args: vec![],
                        continuation,
                    };
                    break;
                }
                ControlFlow::ReturnTo(target) => {
                    block.terminator = Terminator::return_to(target);
                    break;
                }
                ControlFlow::Return => {
                    block.terminator = Terminator::Return { values: vec![] };
                    break;
                }
                ControlFlow::Trap { kind } => {
                    block.terminator = Terminator::Trap { kind };
                    break;
                }
                ControlFlow::CondTrap {
                    cond,
                    kind,
                    fallthrough,
                } => {
                    enqueue(fallthrough);
                    let trap_id = ctx.alloc_block();
                    let mut trap_block = SmirBlock::new(trap_id, instruction_pc);
                    trap_block.extent = Some(crate::ir::GuestExtent::empty(instruction_pc));
                    trap_block.set_terminator(Terminator::Trap { kind });
                    self.pending_trap_blocks.push(trap_block);
                    block.terminator = Terminator::CondBranch {
                        cond,
                        true_target: trap_id,
                        false_target: ctx.get_or_create_block(fallthrough),
                    };
                    break;
                }
                ControlFlow::Syscall => {
                    // For syscall, we'll use a TailCall to the syscall runtime
                    block.terminator = Terminator::TailCall {
                        target: CallTarget::Runtime(crate::ir::RuntimeFunc::Syscall),
                        args: vec![],
                    };
                    break;
                }
            }
        }

        block.extent = Some(extent);
        Ok(block)
    }
}

impl SmirLifter for X86_64Lifter {
    fn source_arch(&self) -> SourceArch {
        SourceArch::X86_64
    }

    fn lift_insn(
        &mut self,
        addr: GuestAddr,
        bytes: &[u8],
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        ctx.guest_pc = addr;
        self.lift_insn_inner(addr, bytes, ctx)
    }

    fn lift_block(
        &mut self,
        addr: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<SmirBlock, LiftError> {
        self.lift_block_with_successors(
            addr,
            &mut |pc| mem.read(pc, 15).map(Cow::Owned),
            ctx,
            |_| {},
        )
    }

    fn lift_function(
        &mut self,
        entry: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<SmirFunction, LiftError> {
        self.lift_function_with_reader(entry, ctx, |pc| mem.read(pc, 15).map(Cow::Owned))
    }
}

impl X86_64Lifter {
    /// Lift against a contiguous snapshot, including short reads at its end.
    pub fn lift_function_from_slice(
        &mut self,
        entry: GuestAddr,
        bytes: &[u8],
        ctx: &mut LiftContext,
    ) -> Result<SmirFunction, LiftError> {
        self.lift_function_with_reader(entry, ctx, |addr| {
            let offset = addr
                .checked_sub(entry)
                .and_then(|offset| usize::try_from(offset).ok())
                .filter(|&offset| offset < bytes.len())
                .ok_or(MemoryError::OutOfBounds { addr })?;
            let prefix = &bytes[offset..];
            Ok(Cow::Borrowed(&prefix[..prefix.len().min(15)]))
        })
    }

    fn lift_function_with_reader<'bytes>(
        &mut self,
        entry: GuestAddr,
        ctx: &mut LiftContext,
        mut read: impl FnMut(GuestAddr) -> Result<Cow<'bytes, [u8]>, MemoryError>,
    ) -> Result<SmirFunction, LiftError> {
        self.lifted_instruction_bytes.clear();
        self.pending_trap_blocks.clear();
        let entry_block = ctx.get_or_create_block(entry);
        let mut func = SmirFunction::new(ctx.function_id(entry)?, entry_block, entry);
        func.attrs.preserve_interpreter_frontiers =
            self.interpreter_frontiers || (self.lift_through_calls && self.max_blocks != 0);

        func.attrs.x86_instruction_retirement = self.instruction_retirement;

        // Work queue of blocks to lift
        let mut worklist = vec![entry];
        let mut visited = HashSet::new();

        while let Some(block_addr) = worklist.pop() {
            if visited.contains(&block_addr) {
                continue;
            }
            // Lift-through-calls: bound the lifted CFG so a large or call-chained
            // function can't lift unboundedly (the cap counts lifted blocks).
            // Every queued address is already referenced by a lifted terminator;
            // retain it as an exact-PC interpreter frontier instead of returning
            // a function with a dangling BlockId. Continue draining the worklist
            // so every other queued successor receives the same frontier.
            if self.lift_through_calls && self.max_blocks != 0 && visited.len() >= self.max_blocks {
                visited.insert(block_addr);
                let mut frontier = SmirBlock::new(ctx.get_or_create_block(block_addr), block_addr);
                frontier.extent = Some(crate::ir::GuestExtent::empty(block_addr));
                frontier.set_terminator(Terminator::Return { values: vec![] });
                func.add_block(frontier);
                continue;
            }
            visited.insert(block_addr);

            let block = self.lift_block_with_successors(block_addr, &mut read, ctx, |target| {
                worklist.push(target);
            })?;

            func.add_block(block);
            for trap_block in self.pending_trap_blocks.drain(..) {
                func.add_block(trap_block);
            }
        }

        func.attrs.x86_mode32 = self.mode == X86LiftMode::Mode32;
        func.attrs.x86_mode16 = self.mode == X86LiftMode::Mode16;
        func.attrs.x86_stack16 = self.mode != X86LiftMode::Mode64 && self.stack_width_16;
        func.attrs.x86_segmented = self.mode != X86LiftMode::Mode64 && self.segmented_addressing;
        func.x86_instruction_bytes = std::mem::take(&mut self.lifted_instruction_bytes);
        Ok(func)
    }
}
