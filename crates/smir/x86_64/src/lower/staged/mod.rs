//! Native lowering of one instruction through a host stack frame.
//!
//! The other lowerers map block-local virtual registers through exact patterns
//! or not at all. A staged block instead gives every virtual register and every
//! guest register that it writes a slot in a stack frame. RAX, RCX, RDX and the
//! host flags are scratch inside the block. Guest registers and flags change
//! only in the commit at its end, so an access that faults or needs the
//! interpreter leaves the region with the state of the block's entry.
//!
//! The planner of a region chooses staged blocks after
//! [`X86_64Lowerer::check_staged_block`] has emitted the block once.

mod atomic;
mod flags;
mod frame;
mod memory;
mod ops;

use super::{X86_64Lowerer, X86Cond, X86HostScalarCaps};
use crate::regalloc::PhysReg;
use crate::{LowerError, X86_GUEST_EXIT_PC_OFFSET, X86_STATE_PTR_AT_RBP};
use flags::check_flag_images;
use frame::{Frame, StagedBlock, unsupported};
pub(super) use memory::DeferredStagedAccess;
use rax_smir::abi::x86_64::X86_GUEST_NEAR_TARGET_LIMIT_OFFSET;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{BlockId, OpWidth, VReg};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use std::collections::HashSet;

/// Reject blocks whose effects a single commit cannot make precise.
fn check_shape(block: &SmirBlock) -> Result<(), LowerError> {
    if block.ops.is_empty()
        || !block.phis.is_empty()
        || block.ops.iter().any(|op| op.guest_pc != block.guest_pc)
    {
        return Err(unsupported("not a single instruction"));
    }
    // A store is final. No later access may leave the block after it.
    let mut stored = false;
    for op in &block.ops {
        match op.kind {
            OpKind::Load { .. } | OpKind::PredLoad { .. } if stored => {
                return Err(unsupported("access after a store"));
            }
            OpKind::Store { .. }
            | OpKind::PredStore { .. }
            | OpKind::AtomicRmw { .. }
            | OpKind::Cas { .. } => {
                if std::mem::replace(&mut stored, true) {
                    return Err(unsupported("second store"));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

impl X86_64Lowerer {
    /// Lower `blocks` through stack frames instead of the usual lowerers. Each
    /// must have passed [`Self::check_staged_block`].
    pub fn set_staged_blocks(&mut self, blocks: HashSet<BlockId>) {
        self.staged_blocks = blocks;
    }

    /// Whether `op` calls the memory helpers of a staged block.
    pub fn staged_op_accesses_memory(kind: &OpKind) -> bool {
        matches!(
            kind,
            OpKind::Load { .. }
                | OpKind::Store { .. }
                | OpKind::PredLoad { .. }
                | OpKind::PredStore { .. }
                | OpKind::AtomicRmw { .. }
                | OpKind::Cas { .. }
        )
    }

    /// Check that `block` of `func` has a staged form on a host with `caps`.
    ///
    /// The caller ensures that no other block shares a virtual register with
    /// it, that its successors have no phi nodes and that memory helpers are
    /// available.
    pub fn check_staged_block(
        func: &SmirFunction,
        block: &SmirBlock,
        caps: X86HostScalarCaps,
    ) -> Result<(), LowerError> {
        let mut lowerer = Self::new();
        lowerer.host_scalar_caps = caps;
        lowerer.jit_fault_deopt_guards = true;
        lowerer.mem_helpers = true;
        lowerer.x86_instruction_retirement = func.attrs.x86_instruction_retirement;
        lowerer.x86_mode32 = func.attrs.x86_mode32;
        lowerer.x86_mode16 = func.attrs.x86_mode16;
        lowerer.x86_stack16 = func.attrs.x86_stack16;
        lowerer.x86_segmented = func.attrs.x86_segmented;
        lowerer.lower_staged_block(block)
    }

    pub(super) fn lower_staged_block(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        check_shape(block)?;
        if !super::jit::host_supports_lahf_lm() {
            return Err(unsupported("host without LAHF in 64-bit mode"));
        }
        self.block_offsets.insert(block.id, self.code.position());
        self.block_guest_pcs.insert(block.id, block.guest_pc);

        // The APX guard leaves the region before the instruction has effects.
        let ops = match block.ops.split_first() {
            Some((guard, rest)) if guard.is_x86_apx_guard() => {
                self.lower_op(guard)?;
                rest
            }
            _ => &block.ops[..],
        };
        check_flag_images(ops)?;
        let frame = Frame::new(ops)?;
        let mut staged = StagedBlock::new(self, frame, block.guest_pc);
        staged.open();
        // A target that is refused leaves the block before a CALL stores its
        // return address.
        let mut unchecked_target = match block.terminator {
            Terminator::IndirectBranch { target, .. } => Some(target),
            _ => None,
        };
        for op in ops {
            if unchecked_target.is_some() && matches!(op.kind, OpKind::Store { .. }) {
                return Err(unsupported("store in front of the target"));
            }
            staged.operation(op)?;
            if let Some(target) = unchecked_target
                && staged.locate(target).is_ok()
            {
                staged.check_near_target(target)?;
                unchecked_target = None;
            }
        }
        staged.finish(block)
    }
}

impl StagedBlock<'_> {
    /// Leave the region in front of the transfer to `target` if that address is
    /// beyond the limit of CS, because the transfer itself raises #GP then.
    fn check_near_target(&mut self, target: VReg) -> Result<(), LowerError> {
        self.release_flags();
        self.read(PhysReg::Rcx, target)?;
        self.emit().emit_mov_rm(
            PhysReg::Rax,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
        self.bytes(&[0x48, 0x3B, 0x88]); // cmp rcx, [rax + disp32]
        let lowerer = &mut *self.lowerer;
        lowerer.code.emit_i32(X86_GUEST_NEAR_TARGET_LIMIT_OFFSET);
        let accepted = lowerer.emit_jcc_placeholder(X86Cond::Be);
        lowerer.emit_staged_entry_state();
        self.release_frame();
        self.lowerer.emit_native_exit(self.guest_pc);
        self.lowerer.patch_rel32_to_current(accepted)
    }

    /// Commit the block and continue at its successors.
    fn finish(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        match block.terminator {
            Terminator::Branch { target } => {
                self.retire(self.lowerer.edge_count(target, 1));
                self.lowerer.lower_terminator(block.id, &block.terminator)
            }
            Terminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => self.conditional_branch(block.id, cond, true_target, false_target),
            // Outside 64-bit code the lifter truncates the target to the
            // operand size. `check_near_target` has compared it with the limit.
            Terminator::IndirectBranch {
                target,
                ref possible_targets,
            } if possible_targets.is_empty()
                && (self.lowerer.x86_mode16 || self.lowerer.x86_mode32) =>
            {
                self.indirect_branch(target)
            }
            _ => Err(unsupported("terminator")),
        }
    }

    /// Leave the region at the guest address in `target`.
    fn indirect_branch(&mut self, target: VReg) -> Result<(), LowerError> {
        self.require_flags();
        self.read(PhysReg::Rcx, target)?;
        let mut emitter = self.emit();
        emitter.emit_mov_rm(
            PhysReg::Rax,
            PhysReg::Rbp,
            X86_STATE_PTR_AT_RBP,
            OpWidth::W64,
        );
        emitter.emit_mov_mr(
            PhysReg::Rax,
            X86_GUEST_EXIT_PC_OFFSET,
            PhysReg::Rcx,
            OpWidth::W64,
        );
        self.retire(self.lowerer.unpublished_retirement + 1);
        self.lowerer.emit_epilogue_with_ret(None);
        Ok(())
    }

    /// Commit the guest state and add `count` instructions.
    fn retire(&mut self, count: i32) {
        self.require_flags();
        self.commit();
        self.lowerer.emit_x86_retirement_count(count);
    }

    fn conditional_branch(
        &mut self,
        source: BlockId,
        cond: VReg,
        true_target: BlockId,
        false_target: BlockId,
    ) -> Result<(), LowerError> {
        self.require_flags();
        self.read(PhysReg::Rcx, cond)?;
        self.bytes(&[0xE3, 0x05, 0xE9]); // jrcxz +5; jmp rel32
        let taken = self.lowerer.code.position();
        self.lowerer.code.emit_i32(0);
        let (true_count, false_count) =
            self.lowerer
                .branch_counts(source, true_target, false_target);
        self.retire(false_count);
        self.lowerer.emit_branch_edge(source, false_target)?;

        self.lowerer.patch_rel32_to_current(taken)?;
        if self.lowerer.native_exits.get(&true_target) == Some(&self.guest_pc) {
            // The instruction traps. It has no effect and does not retire.
            self.lowerer.emit_staged_entry_state();
            self.release_frame();
            self.lowerer.emit_x86_retirement_count(true_count);
        } else {
            self.retire(true_count);
        }
        self.lowerer.emit_branch_edge(source, true_target)
    }
}
