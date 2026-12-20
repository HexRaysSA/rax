//! Terminator and control-flow lowering for `Aarch64X86_64Lowerer`.

use crate::ir::types::{BlockId, OpWidth, VReg};
use crate::ir::{CallTarget, SmirBlock, Terminator};
use crate::lower::x86_64::{X86Cond, X86Emitter};
use crate::lower::{LowerError, RelocKind};

use super::{A64_PC_OFFSET, ACC, Aarch64X86_64Lowerer, B0, STATE};

impl Aarch64X86_64Lowerer {
    fn lower_exit_to_vreg(&mut self, target: VReg, reason: u64) -> Result<(), LowerError> {
        self.load_vreg_to(target, ACC, OpWidth::W64)?;
        self.emit_exit_to_acc_with_reason(reason);
        Ok(())
    }

    fn lower_exit_to_call_target(&mut self, target: &CallTarget) -> Result<(), LowerError> {
        match target {
            CallTarget::GuestAddr(addr) => {
                self.emit_exit_to_guest_addr_with_reason(
                    *addr,
                    crate::abi::aarch64::Aarch64GuestRegs::EXIT_REASON_CALL,
                );
                Ok(())
            }
            CallTarget::Indirect(reg) => self.lower_exit_to_vreg(
                *reg,
                crate::abi::aarch64::Aarch64GuestRegs::EXIT_REASON_CALL,
            ),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 state-backed call target {other:?}"),
            }),
        }
    }

    pub(super) fn emit_jump_to_block(
        &mut self,
        from: BlockId,
        target: BlockId,
    ) -> Result<(), LowerError> {
        if let Some(&exit_pc) = self.native_exit_edges.get(&(from, target)) {
            if self.budgeted_native_exit_edges {
                return self.emit_budgeted_branch_edge(target, exit_pc);
            }
            self.emit_exit_to_guest_addr(exit_pc);
            return Ok(());
        }
        let off = self.code.position();
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_jmp_rel32(0);
        self.pending_jumps
            .push((off + 1, target, RelocKind::PcRel32));
        Ok(())
    }

    pub(super) fn emit_jcc_to_block(
        &mut self,
        from: BlockId,
        cond: X86Cond,
        target: BlockId,
    ) -> Result<(), LowerError> {
        if let Some(&exit_pc) = self.native_exit_edges.get(&(from, target)) {
            let skip = self.emit_jcc_placeholder(cond.invert());
            if self.budgeted_native_exit_edges {
                self.emit_budgeted_branch_edge(target, exit_pc)?;
            } else {
                self.emit_exit_to_guest_addr(exit_pc);
            }
            return self.patch_rel32_to_current(skip);
        }
        let off = self.code.position();
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_jcc_rel32(cond, 0);
        self.pending_jumps
            .push((off + 2, target, RelocKind::PcRel32));
        Ok(())
    }

    pub(super) fn lower_terminator(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        match &block.terminator {
            Terminator::Branch { target } => {
                self.emit_jump_to_block(block.id, *target)?;
            }
            Terminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => {
                self.load_vreg_to(*cond, ACC, OpWidth::W64)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_test_rr(ACC, ACC, OpWidth::W64);
                }
                self.emit_jcc_to_block(block.id, X86Cond::Ne, *true_target)?;
                self.emit_jump_to_block(block.id, *false_target)?;
            }
            Terminator::Switch {
                index,
                targets,
                default,
            } => {
                self.load_vreg_to(*index, ACC, OpWidth::W64)?;
                for (i, &target) in targets.iter().enumerate() {
                    let idx_i64 = i as i64;
                    if i32::try_from(idx_i64).is_ok() {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_cmp_ri(ACC, idx_i64, OpWidth::W64);
                    } else {
                        self.emit_mov_imm(B0, idx_i64, OpWidth::W64);
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_cmp_rr(ACC, B0, OpWidth::W64);
                    }
                    self.emit_jcc_to_block(block.id, X86Cond::E, target)?;
                }
                self.emit_jump_to_block(block.id, *default)?;
            }
            Terminator::IndirectBranch { target, .. } => {
                self.lower_exit_to_vreg(
                    *target,
                    crate::abi::aarch64::Aarch64GuestRegs::EXIT_REASON_INDIRECT,
                )?;
            }
            Terminator::IndirectBranchMem { .. } => {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64-to-x86 IndirectBranchMem".into(),
                });
            }
            Terminator::Return { .. } => {
                if let Some(pc) = fallthrough_pc(block) {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_ri_imm64(ACC, pc as i64);
                    e.emit_mov_mr(STATE, A64_PC_OFFSET, ACC, OpWidth::W64);
                }
                self.emit_epilogue();
            }
            Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => {
                self.lower_exit_to_call_target(target)?;
            }
            Terminator::Trap { .. } | Terminator::Unreachable => {
                // Never emit host `ud2`; exit cleanly to the interpreter at the
                // trapping instruction's PC.
                let trap_pc = block.ops.last().map_or(block.guest_pc, |op| op.guest_pc);
                self.emit_fault_bail(trap_pc);
            }
        }
        Ok(())
    }
}

fn fallthrough_pc(block: &SmirBlock) -> Option<u64> {
    block
        .ops
        .last()
        .map(|op| op.guest_pc + 4)
        .or(Some(block.guest_pc))
}
