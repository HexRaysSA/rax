//! Control-flow and interworking exit lowering for `Aarch32X86_64Lowerer`.

use crate::smir::ir::types::{BlockId, OpWidth};
use crate::smir::ir::{CallTarget, SmirBlock, Terminator};
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};
use crate::smir::lower::{LowerError, RelocKind};

use super::{ACC, Aarch32X86_64Lowerer};

impl Aarch32X86_64Lowerer {
    fn emit_jump_to_block(&mut self, source: BlockId, target: BlockId) {
        if let Some(&resume_pc) = self.native_exit_edges.get(&(source, target)) {
            self.emit_exit_to_guest_addr(resume_pc);
            return;
        }
        let off = self.code.position();
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_jmp_rel32(0);
        self.pending_jumps
            .push((off + 1, target, RelocKind::PcRel32));
    }

    fn emit_jcc_to_block(
        &mut self,
        source: BlockId,
        cond: X86Cond,
        target: BlockId,
    ) -> Result<(), LowerError> {
        if let Some(&resume_pc) = self.native_exit_edges.get(&(source, target)) {
            let skip = self.emit_jcc_placeholder(cond.invert());
            self.emit_exit_to_guest_addr(resume_pc);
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
                self.emit_jump_to_block(block.id, *target);
                Ok(())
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
                self.emit_jump_to_block(block.id, *false_target);
                Ok(())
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
