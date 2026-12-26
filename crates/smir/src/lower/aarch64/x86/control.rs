//! Control flow within a region and out of it.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{ArchReg, BlockId, Condition, OpWidth, VReg, X86Reg};
use crate::ir::{CallTarget, SmirBlock, Terminator};
use crate::lower::LowerError;

use super::asm::{Label, Logic, Shift};
use super::memory::Source;
use super::state::{ALL, HostCondition};
use super::system::RSP;
use super::{ColdKind, RETIRED, RegionEmitter, S0, S1, S2, STATE, unsupported};

const STACK_POINTER: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rsp));

/// Blocks of the region that a terminator can reach without leaving it.
pub(super) fn region_successors(terminator: &Terminator) -> Vec<BlockId> {
    match terminator {
        Terminator::Branch { target } => vec![*target],
        Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } => vec![*true_target, *false_target],
        _ => Vec::new(),
    }
}

/// Operations of an instruction behind the checks of its encoding.
fn without_guards(block: &SmirBlock) -> &[SmirOp] {
    match &block.ops[..] {
        [guard, rest @ ..] if matches!(guard.kind, OpKind::X86RequireApx) => rest,
        ops => ops,
    }
}

/// Register that holds the target of a near return, which is a load from the
/// stack followed by the adjustment of RSP.
fn return_target(block: &SmirBlock) -> Option<VReg> {
    let Terminator::Return { values } = &block.terminator else {
        return None;
    };
    let [load, adjust] = without_guards(block) else {
        return None;
    };
    match (&load.kind, &adjust.kind) {
        (
            OpKind::Load {
                dst: target @ VReg::Virtual(_),
                ..
            },
            OpKind::Add {
                dst: STACK_POINTER, ..
            },
        ) if values.is_empty() => Some(*target),
        _ => None,
    }
}

/// Registers that the terminator of a block reads.
pub(super) fn terminator_registers(block: &SmirBlock) -> Vec<VReg> {
    match &block.terminator {
        Terminator::CondBranch { cond, .. } => vec![*cond],
        Terminator::IndirectBranch { target, .. } => vec![*target],
        Terminator::Return { .. } => return_target(block).into_iter().collect(),
        _ => Vec::new(),
    }
}

/// How the outcome of a condition is available to a branch.
enum Test {
    /// A PSTATE condition.
    Flags(u32),
    /// The branch is taken if the W register is nonzero.
    NonZero(u8),
    /// The branch is taken if the W register is zero.
    Zero(u8),
    Always,
}

impl RegionEmitter<'_> {
    /// Emit the end of an instruction. Returns whether control can reach the
    /// code that is emitted next, which is the head of `next`.
    pub(super) fn emit_terminator(
        &mut self,
        block: &SmirBlock,
        next: Option<BlockId>,
    ) -> Result<bool, LowerError> {
        match &block.terminator {
            Terminator::Branch { target } => {
                self.state.retired += 1;
                self.end_instruction();
                self.emit_edge(block, *target, next)
            }
            Terminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => {
                let test = self.branch_test(*cond)?;
                self.state.retired += 1;
                self.emit_conditional(block, test, (*true_target, *false_target), next)
            }
            Terminator::Return { .. } => {
                let target = return_target(block)
                    .ok_or_else(|| unsupported("return without a stack operand"))?;
                self.reject_far_transfer()?;
                let target = self.read(target, S0)?;
                self.state.retired += 1;
                self.emit_indirect_exit(
                    Source::Reg(target),
                    Aarch64GuestRegs::EXIT_REASON_INDIRECT,
                );
                Ok(false)
            }
            Terminator::IndirectBranch { target, .. } => {
                self.reject_far_transfer()?;
                let target = self.read(*target, S0)?;
                self.state.retired += 1;
                self.emit_indirect_exit(
                    Source::Reg(target),
                    Aarch64GuestRegs::EXIT_REASON_INDIRECT,
                );
                Ok(false)
            }
            Terminator::IndirectBranchMem { addr, .. } if without_guards(block).is_empty() => {
                self.reject_far_transfer()?;
                let address = self.effective_address(addr)?;
                let target = self.alloc_temp()?;
                self.emit_load(&address, self.pointer_size(), false, target)?;
                self.state.retired += 1;
                self.emit_indirect_exit(
                    Source::Reg(target),
                    Aarch64GuestRegs::EXIT_REASON_INDIRECT,
                );
                Ok(false)
            }
            Terminator::Call {
                target,
                continuation,
                ..
            } if without_guards(block).is_empty() => {
                self.reject_far_transfer()?;
                let return_pc = self.block_pc(*continuation)?;
                self.emit_call(target, return_pc)?;
                Ok(false)
            }
            terminator => Err(unsupported(format!("terminator {terminator:?}"))),
        }
    }

    /// Calls, returns and indirect branches are native only on request.
    fn reject_far_transfer(&self) -> Result<(), LowerError> {
        if self.options.no_control_transfer {
            Err(unsupported("native control transfer"))
        } else {
            Ok(())
        }
    }

    /// log2 of the size of a code pointer.
    fn pointer_size(&self) -> u32 {
        if self.options.mode32 { 2 } else { 3 }
    }

    // ---------------------------------------------------------------------
    // Conditions
    // ---------------------------------------------------------------------

    /// Evaluate the condition register of a branch. It usually results from a
    /// condition on the flags, which then needs no register.
    fn branch_test(&mut self, register: VReg) -> Result<Test, LowerError> {
        if let Some((condition, dst)) = self.insn.branch_condition
            && dst == register
        {
            return Ok(self.test_condition(condition));
        }
        let reg = self.read(register, S2)?;
        Ok(Test::NonZero(reg))
    }

    fn test_condition(&mut self, condition: Condition) -> Test {
        match self.host_condition(condition) {
            HostCondition::Flags(flags) => Test::Flags(flags),
            HostCondition::ParityBitClear => {
                self.isolate_parity_bit();
                Test::Zero(S2)
            }
            HostCondition::ParityBitSet => {
                self.isolate_parity_bit();
                Test::NonZero(S2)
            }
            HostCondition::Always => Test::Always,
        }
    }

    pub(super) fn isolate_parity_bit(&mut self) {
        let encoded = self.asm.try_logic_imm(false, Logic::And, S2, S2, 1);
        debug_assert!(encoded);
    }

    fn branch_if(&mut self, test: &Test, holds: bool, label: Label) {
        match (test, holds) {
            (Test::Flags(flags), true) => self.asm.b_cond(*flags, label),
            (Test::Flags(flags), false) => self.asm.b_cond(*flags ^ 1, label),
            (Test::NonZero(reg), true) | (Test::Zero(reg), false) => {
                self.asm.cbnz(true, *reg, label);
            }
            (Test::NonZero(reg), false) | (Test::Zero(reg), true) => {
                self.asm.cbz(true, *reg, label);
            }
            (Test::Always, true) => self.asm.b(label),
            (Test::Always, false) => {}
        }
    }

    // ---------------------------------------------------------------------
    // Edges
    // ---------------------------------------------------------------------

    /// Whether an edge can close a loop. Every cycle has at least one edge
    /// that does not increase the address.
    pub(super) fn is_backward(&self, block: &SmirBlock, target: BlockId) -> bool {
        !self.options.exits.contains_key(&target)
            && self
                .function
                .get_block(target)
                .is_none_or(|target| target.guest_pc <= block.guest_pc)
    }

    /// Whether the head of a block has not been emitted yet.
    fn is_pending(&self, target: BlockId) -> bool {
        self.heads
            .get(&target)
            .is_none_or(|head| self.asm.offset_of(*head).is_none())
    }

    /// Continue at `target`. Returns whether that is the code emitted next.
    pub(super) fn emit_edge(
        &mut self,
        block: &SmirBlock,
        target: BlockId,
        next: Option<BlockId>,
    ) -> Result<bool, LowerError> {
        if self.is_backward(block, target) {
            self.emit_safepoint(self.block_pc(target)?);
        }
        if next == Some(target)
            && self.is_pending(target)
            && !self.options.exits.contains_key(&target)
        {
            return Ok(true);
        }
        if !self.emit_vector_loop_edge(target) {
            self.emit_edge_transfer(target)?;
        }
        Ok(false)
    }

    /// Reach the canonical state and jump to a block or leave at a frontier.
    pub(super) fn emit_edge_transfer(&mut self, target: BlockId) -> Result<(), LowerError> {
        if let Some(guest_pc) = self.options.exits.get(&target).copied() {
            self.emit_exit(guest_pc, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
            return Ok(());
        }
        let live = self.live_in.get(&target).copied().unwrap_or(ALL);
        self.settle(live);
        let head = self.head(target);
        self.asm.b(head);
        Ok(())
    }

    fn emit_conditional(
        &mut self,
        block: &SmirBlock,
        test: Test,
        (taken, not_taken): (BlockId, BlockId),
        next: Option<BlockId>,
    ) -> Result<bool, LowerError> {
        let falls_into_taken = next == Some(taken) && self.is_pending(taken);
        let (condition, target, other) = if falls_into_taken {
            (false, not_taken, taken)
        } else {
            (true, taken, not_taken)
        };
        let state = self.state;
        if self.is_backward(block, target) {
            // Keep the loop on the hot path.
            let skip = self.asm.label();
            self.branch_if(&test, !condition, skip);
            self.emit_safepoint(self.block_pc(target)?);
            if !self.emit_vector_loop_edge(target) {
                self.emit_edge_transfer(target)?;
            }
            self.asm.bind(skip);
            self.state = state;
        } else if self.is_vector_loop(target) {
            let skip = self.asm.label();
            self.branch_if(&test, !condition, skip);
            self.emit_vector_loop_edge(target);
            self.asm.bind(skip);
            self.state = state;
        } else {
            let live = self.live_in.get(&target).copied().unwrap_or(ALL);
            let direct = !self.options.exits.contains_key(&target) && self.is_settled(live);
            let label = if direct {
                self.head(target)
            } else {
                self.cold_stub(ColdKind::Edge(target))
            };
            self.branch_if(&test, condition, label);
        }
        self.emit_edge(block, other, next)
    }

    /// Leave the region in front of `guest_pc` if another iteration could
    /// exceed the budget or if the vCPU has been asked to stop.
    pub(super) fn emit_safepoint(&mut self, guest_pc: u64) {
        self.flush_retired();
        let leave = self.cold_stub(ColdKind::Exit {
            guest_pc,
            reason: Aarch64GuestRegs::EXIT_REASON_BUDGET,
        });
        let slice = u64::from(self.slice);
        let asm = &mut self.asm;
        let request = Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET as usize;
        let budget = Aarch64GuestRegs::RETIREMENT_BUDGET_OFFSET as usize;
        asm.ldr(3, S0, STATE, request);
        asm.ldr(3, S1, STATE, budget);
        asm.ldr(2, S0, S0, 0);
        asm.sub(true, S1, S1, RETIRED);
        let encoded = asm.try_addsub_imm(true, true, false, S1, S1, slice);
        debug_assert!(encoded, "region size fits an immediate");
        asm.logic(true, Logic::Orr, false, S0, S0, S1, Shift::Lsr, 63);
        asm.cbnz(true, S0, leave);
    }

    // ---------------------------------------------------------------------
    // Leaving the region
    // ---------------------------------------------------------------------

    /// Continue at a guest address that is not known to belong to this region.
    fn emit_indirect_exit(&mut self, target: Source, reason: u64) {
        self.settle(ALL);
        match target {
            Source::Reg(reg) if self.options.mode32 => self.asm.mov(false, S0, reg),
            Source::Reg(reg) => self.asm.mov(true, S0, reg),
            Source::Imm(pc) => self.asm.movi(S0, pc),
        }
        self.emit_transfer(reason);
    }

    /// Leave for the guest PC in `S0`, directly into another region if the
    /// jump cache knows it.
    pub(super) fn emit_transfer(&mut self, reason: u64) {
        self.asm.movi(S1, reason);
        let thunk = if self.options.jump_cache {
            self.thunks.chain(&mut self.asm)
        } else {
            self.thunks.exit()
        };
        self.asm.b(thunk);
    }

    /// Push the return address and continue at the callee. The lifter expresses
    /// a call with 16-bit operands as separate operations, so the operand has
    /// the size of a code pointer here.
    fn emit_call(&mut self, target: &CallTarget, return_pc: u64) -> Result<(), LowerError> {
        let target = match target {
            CallTarget::GuestAddr(pc) => Source::Imm(*pc),
            CallTarget::Indirect(reg) => {
                let source = self.read(*reg, S0)?;
                if source == RSP {
                    let copy = self.alloc_temp()?;
                    self.asm.mov(true, copy, source);
                    Source::Reg(copy)
                } else {
                    Source::Reg(source)
                }
            }
            CallTarget::IndirectMem(addr) | CallTarget::X86IndirectMemAddr32(addr) => {
                let mut address = self.effective_address(addr)?;
                if matches!(target, CallTarget::X86IndirectMemAddr32(_)) {
                    address.wrap_offset(32);
                }
                let loaded = self.alloc_temp()?;
                self.emit_load(&address, self.pointer_size(), false, loaded)?;
                Source::Reg(loaded)
            }
            target => return Err(unsupported(format!("call target {target:?}"))),
        };
        let size = self.pointer_size();
        let stack = self.stack_offset(RSP, -(1 << size))?;
        let address = self.stack_address(stack);
        self.emit_store(&address, size, Source::Imm(return_pc))?;
        self.set_stack_pointer(stack);
        self.state.retired += 1;
        self.emit_indirect_exit(target, Aarch64GuestRegs::EXIT_REASON_CALL);
        Ok(())
    }

    // ---------------------------------------------------------------------
    // Values of conditions
    // ---------------------------------------------------------------------

    /// Emit SETcc, CMOVcc and the condition of a branch.
    pub(super) fn emit_condition(
        &mut self,
        kind: &OpKind,
        zero_extended: bool,
    ) -> Result<bool, LowerError> {
        match kind {
            OpKind::TestCondition { dst, cond } => {
                if self.insn.is_last_op {
                    self.insn.branch_condition = Some((*cond, *dst));
                } else {
                    self.emit_condition_value(*cond, S0);
                    self.write_value(*dst, S0, 64)?;
                }
            }
            OpKind::SetCC { dst, cond, width } => {
                self.emit_condition_value(*cond, S0);
                self.write_value(*dst, S0, width.bits())?;
            }
            OpKind::CMove {
                dst,
                src,
                cond,
                width,
            } => self.emit_cmov(*dst, *src, *cond, *width, zero_extended)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Write 1 or 0 to `rd`.
    pub(super) fn emit_condition_value(&mut self, condition: Condition, rd: u8) {
        match self.host_condition(condition) {
            HostCondition::Flags(flags) => self.asm.cset(rd, flags),
            HostCondition::ParityBitSet => {
                self.isolate_parity_bit();
                self.asm.mov(true, rd, S2);
            }
            HostCondition::ParityBitClear => {
                self.isolate_parity_bit();
                let encoded = self.asm.try_logic_imm(false, Logic::Eor, rd, S2, 1);
                debug_assert!(encoded);
            }
            HostCondition::Always => self.asm.movi(rd, 1),
        }
    }

    fn emit_cmov(
        &mut self,
        dst: VReg,
        src: VReg,
        condition: Condition,
        width: OpWidth,
        zero_extended: bool,
    ) -> Result<(), LowerError> {
        let bits = super::scalar_bits(width)?;
        let old = self.read(dst, S0)?;
        let mut new = self.read(src, S0)?;
        // A move that is not taken leaves all 64 bits alone unless the
        // instruction clears the upper half.
        let x = bits == 64 || (bits == 32 && !zero_extended);
        if bits == 32 && !zero_extended {
            self.asm.mov(false, S0, new);
            new = S0;
        }
        let test = self.host_condition(condition);
        // The destination register may be written only after `touch`, which
        // `write` calls. It does not change PSTATE conditions or `S0`.
        let out = if bits < 32 { S1 } else { self.write(dst)? };
        match test {
            HostCondition::Flags(flags) => self.asm.csel(x, out, new, old, flags),
            HostCondition::Always => self.asm.zext(out, new, if x { 64 } else { 32 }),
            HostCondition::ParityBitSet | HostCondition::ParityBitClear => {
                // Without a PSTATE condition, select through a mask.
                let (set, clear) = match test {
                    HostCondition::ParityBitSet => (new, old),
                    _ => (old, new),
                };
                self.asm.sbfx(true, S2, S2, 0, 1);
                self.asm.eor(true, S1, set, clear);
                self.asm.and(true, S1, S1, S2);
                self.asm.eor(x, out, clear, S1);
            }
        }
        if bits < 32 {
            self.write_narrow(dst, S1, 0, bits)?;
        }
        Ok(())
    }
}
