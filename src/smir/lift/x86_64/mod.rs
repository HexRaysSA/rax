//! x86_64 instruction lifter.
//!
//! This module lifts x86_64 machine code to SMIR. Unlike AArch64 which has a clean
//! decoder, x86 decoding is interleaved with lifting due to variable-length encoding.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::memory::MemoryError;
use crate::smir::ir::ops::{
    OpKind, SmirOp, X86AdxKind, X86AluEncoding, X86BlsKind, X86CacheControlKind, X86CountKind,
    X86MonitorMwaitOp, X86OpHint, X86ReadPmcOp, X86ReadTscOp, X86RepMode, X86Sha32Op, X86SsePrefix,
    X86StringKind, X86ThreeDNowKind, X86VecAlign, X86VecMap, X86WaitPkgOp,
    X86X87ArithmeticDestination, X86X87ArithmeticSource, X86X87CompareSource, X86X87Constant,
    X86X87ControlKind, X86X87DataKind, X86X87EnvWidth, X86X87FloatWidth, X86X87IntWidth,
    X86XSaveKind,
};
use crate::smir::ir::types::*;
use crate::smir::ir::{
    CallTarget, CallingConv, FunctionAttrs, SmirBlock, SmirFunction, Terminator, TrapKind,
    X86InstructionBytes,
};
use crate::smir::lift::{
    ControlFlow, LiftContext, LiftError, LiftResult, MemoryReader, SmirLifter,
};

// ---- module tree (auto-split) ----
mod apx;
pub use apx::*;
mod common;
pub use common::*;
mod decode;
pub use decode::*;
mod dispatch;
pub use dispatch::*;
mod scalar;
pub use scalar::*;
mod simd;
pub use simd::*;
#[cfg(test)]
mod tests;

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

/// Architectural execution mode for x86 instruction lifting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum X86LiftMode {
    /// 64-bit long mode (`CS.L = 1`).
    #[default]
    Mode64,
    /// 32-bit compatibility or protected mode (`CR0.PE = 1`, `!CS.L`,
    /// `CS.DB = 1`, `!RFLAGS.VM`).
    Mode32,
    /// 16-bit real mode (`CR0.PE = 0`, `!CS.L`) or 16-bit protected mode
    /// (`CR0.PE = 1`, `!CS.L`, `!CS.DB`, `!RFLAGS.VM`).
    Mode16,
}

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
    /// Whether to use strict mode (fail on unsupported instructions)
    strict: bool,
    /// End a partially lifted block at an explicit interpreter frontier when
    /// decoding reaches an unsupported, invalid, incomplete, or unreadable
    /// instruction. This is intentionally independent of `strict`: individual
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
    /// When set under `interpreter_frontiers`, keep near `RET` (`C3`/`C2 imm16`,
    /// 64/32-bit operand width) inside the lifted CFG for native dynamic-exit
    /// lowering instead of terminating before `RET`.
    native_near_return: bool,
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
            strict: false,
            interpreter_frontiers: false,
            lift_through_calls: false,
            max_blocks: 0,
            lifted_instruction_bytes: HashMap::new(),
            instruction_retirement: false,
            native_indirect_branch: false,
            native_indirect_branch_mem: false,
            native_near_return: false,
            pending_trap_blocks: Vec::new(),
        }
    }

    /// Create a lifter in strict mode
    pub fn strict() -> Self {
        X86_64Lifter {
            mode: X86LiftMode::Mode64,
            segmented_addressing: false,
            stack_width_16: false,
            strict: true,
            interpreter_frontiers: false,
            lift_through_calls: false,
            max_blocks: 0,
            lifted_instruction_bytes: HashMap::new(),
            instruction_retirement: false,
            native_indirect_branch: false,
            native_indirect_branch_mem: false,
            native_near_return: false,
            pending_trap_blocks: Vec::new(),
        }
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

    /// Admit near `RET` (`C3`/`C2 imm16`, 64/32-bit operand width) into the
    /// lifted CFG under `interpreter_frontiers` for native dynamic-exit lowering.
    pub fn set_native_near_return(&mut self, enabled: bool) {
        self.native_near_return = enabled;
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
                && result.ops.is_empty()
                && matches!(target, VReg::Arch(ArchReg::X86(reg)) if reg.gpr_index().is_some()) =>
        {
            false
        }
        ControlFlow::IndirectBranchMem { addr }
            if native_indirect_branch_mem
                && result.ops.is_empty()
                && addr.is_x86_state_backed_shape() =>
        {
            false
        }
        ControlFlow::Return
            if native_near_return
                && result.ops.len() == 2
                && matches!(
                    &result.ops[0].kind,
                    OpKind::Load {
                        dst: VReg::Virtual(_),
                        width,
                        sign: SignExtend::Zero,
                        ..
                    } if (*width == MemWidth::B8 && mode == X86LiftMode::Mode64)
                        || (*width == MemWidth::B4 && mode == X86LiftMode::Mode32)
                        || (*width == MemWidth::B2 && mode == X86LiftMode::Mode16)
                )
                && matches!(
                    &result.ops[1].kind,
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
            pc += result.bytes_consumed as u64;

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
                        target: CallTarget::Runtime(crate::smir::ir::RuntimeFunc::Syscall),
                        args: vec![],
                    };
                    break;
                }
            }
        }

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
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn lift_function_from_slice(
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
        let mut func = SmirFunction::new(FunctionId(entry as u32), entry_block, entry);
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
