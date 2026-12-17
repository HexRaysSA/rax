//! Control-flow and interworking exit lowering for `Aarch32X86_64Lowerer`.

use crate::smir::ir::types::{BlockId, OpWidth};
use crate::smir::ir::{CallTarget, SmirBlock, Terminator};
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};
use crate::smir::lower::{Aarch64GuestRegs, LowerError, RelocKind};

use super::{A64_LOOP_BUDGET_OFFSET, ACC, Aarch32X86_64Lowerer, B0, STATE};

impl Aarch32X86_64Lowerer {
    fn emit_budgeted_backedge(
        &mut self,
        target: BlockId,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(
                B0,
                STATE,
                Aarch64GuestRegs::EXIT_REQUEST_PTR_OFFSET,
                OpWidth::W64,
            );
            e.emit_test_rr(B0, B0, OpWidth::W64);
        }
        let null_kick = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B0, B0, 0, OpWidth::W32);
            e.emit_test_rr(B0, B0, OpWidth::W32);
        }
        let kicked = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_kick)?;

        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B0, STATE, A64_LOOP_BUDGET_OFFSET, OpWidth::W64);
            e.emit_cmp_ri(B0, 1, OpWidth::W64);
        }
        let exhausted = self.emit_jcc_placeholder(X86Cond::Be);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_sub_ri(B0, 1, OpWidth::W64);
            e.emit_mov_mr(STATE, A64_LOOP_BUDGET_OFFSET, B0, OpWidth::W64);
        }
        let off = self.code.position();
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jmp_rel32(0);
        }
        self.pending_jumps
            .push((off + 1, target, RelocKind::PcRel32));
        self.patch_rel32_to_current(kicked)?;
        self.patch_rel32_to_current(exhausted)?;
        self.emit_exit_to_guest_addr_with_reason(resume_pc, Aarch64GuestRegs::EXIT_REASON_BUDGET);
        Ok(())
    }

    fn emit_jump_to_block(&mut self, source: BlockId, target: BlockId) -> Result<(), LowerError> {
        if let Some(&resume_pc) = self.native_exit_edges.get(&(source, target)) {
            if self.budgeted_native_exit_edges {
                return self.emit_budgeted_backedge(target, resume_pc);
            }
            self.emit_exit_to_guest_addr(resume_pc);
            return Ok(());
        }
        let off = self.code.position();
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_jmp_rel32(0);
        self.pending_jumps
            .push((off + 1, target, RelocKind::PcRel32));
        Ok(())
    }

    fn emit_jcc_to_block(
        &mut self,
        source: BlockId,
        cond: X86Cond,
        target: BlockId,
    ) -> Result<(), LowerError> {
        if let Some(&resume_pc) = self.native_exit_edges.get(&(source, target)) {
            let skip = self.emit_jcc_placeholder(cond.invert());
            if self.budgeted_native_exit_edges {
                self.emit_budgeted_backedge(target, resume_pc)?;
            } else {
                self.emit_exit_to_guest_addr(resume_pc);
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
                self.emit_jump_to_block(block.id, *target)
            }
            Terminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => {
                self.load_vreg_w32(*cond, ACC)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_test_rr(ACC, ACC, OpWidth::W32);
                }
                self.emit_jcc_to_block(block.id, X86Cond::Ne, *true_target)?;
                self.emit_jump_to_block(block.id, *false_target)
            }
            Terminator::IndirectBranch {
                target,
                possible_targets,
            } => {
                if !possible_targets.is_empty() {
                    return Err(LowerError::UnsupportedOp {
                        op: "AArch32 IndirectBranch with possible_targets".into(),
                    });
                }
                self.load_vreg_w32(*target, ACC)?;
                self.emit_interworking_acc_exit();
                Ok(())
            }
            Terminator::Call { target, args, .. } => {
                if !args.is_empty() {
                    return Err(LowerError::UnsupportedOp {
                        op: "AArch32 Call with args".into(),
                    });
                }
                match target {
                    CallTarget::GuestAddr(addr) => {
                        if *addr > u64::from(u32::MAX) || (*addr & 1) != 0 {
                            return Err(LowerError::InvalidOperand {
                                op: "AArch32 direct Call".into(),
                                operand: format!("target={addr:#x}"),
                            });
                        }
                        self.emit_exit_to_guest_addr(*addr);
                        Ok(())
                    }
                    CallTarget::GuestAddrInterworking { addr, thumb } => {
                        self.emit_interworking_const_exit(*addr, *thumb)
                    }
                    CallTarget::IndirectInterworking(vreg) => {
                        self.load_vreg_w32(*vreg, ACC)?;
                        self.emit_interworking_acc_exit();
                        Ok(())
                    }
                    other => Err(LowerError::UnsupportedOp {
                        op: format!("AArch32 CallTarget {other:?}"),
                    }),
                }
            }
            Terminator::Return { values } => {
                if !values.is_empty() {
                    return Err(LowerError::UnsupportedOp {
                        op: "AArch32 Return with values".into(),
                    });
                }
                // Deliberately leave `state.exit_flags` (EXIT_VALID == 0) and
                // `state.x[15]` untouched so `run_aarch32_exit` distinguishes
                // ordinary Return from an explicit exit to guest PC 0.
                self.emit_epilogue();
                Ok(())
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch32-to-x86 terminator {other:?}"),
            }),
        }
    }
}
