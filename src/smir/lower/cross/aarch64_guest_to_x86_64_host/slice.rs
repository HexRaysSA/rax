//! Instruction budgeting and VM boundary checks for the private slice ABI.

use super::*;
use crate::smir::ir::types::{Condition, DispSize};
use std::mem::offset_of;

#[repr(C)]
pub(crate) struct Aarch64NativeSlice {
    // Existing memory helpers receive a pointer to this field and use its
    // unchanged layout. Only slice-specific generated code reads the rest.
    pub(crate) regs: Aarch64GuestRegs,
    pub(crate) remaining: u64,
    pub(crate) guard: Option<unsafe extern "sysv64" fn(*mut Self, u64, u32) -> u64>,
    pub(crate) guard_context: *mut (),
}

const REMAINING: i32 = offset_of!(Aarch64NativeSlice, remaining) as i32;
const GUARD: i32 = offset_of!(Aarch64NativeSlice, guard) as i32;

impl Aarch64X86_64Lowerer {
    pub(crate) fn set_native_slice(&mut self, words: HashMap<BlockId, u32>, guarded: bool) {
        self.slice_words = Some((words, guarded));
    }

    pub(super) fn emit_slice_entry(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        let Some((words, guarded)) = &self.slice_words else {
            return Ok(());
        };
        let word = *words
            .get(&block.id)
            .ok_or_else(|| LowerError::UnsupportedOp {
                op: "missing instruction in AArch64 native slice".into(),
            })?;
        let guarded = *guarded;
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(ACC, STATE, REMAINING, OpWidth::W64);
        e.emit_test_rr(ACC, ACC, OpWidth::W64);
        let has_budget = self.emit_jcc_placeholder(X86Cond::Ne);
        self.emit_exit_to_guest_addr(block.guest_pc);
        self.patch_rel32_to_current(has_budget)?;
        if guarded {
            self.emit_mov_imm(ADDR, block.guest_pc as i64, OpWidth::W64);
            self.emit_mov_imm(HI, i64::from(word), OpWidth::W32);
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, GUARD, OpWidth::W64);
            // The frame is 16-byte aligned, and this saves the caller-saved
            // state pointer without changing alignment at the SysV call.
            e.emit_push(STATE);
            e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_call_reg(B3);
            e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
            e.emit_pop(STATE);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
            let ready = self.emit_jcc_placeholder(X86Cond::Ne);
            self.emit_exit_to_guest_addr(block.guest_pc);
            self.patch_rel32_to_current(ready)?;
        }
        Ok(())
    }

    fn emit_slice_retirement(&mut self) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(ACC, STATE, REMAINING, OpWidth::W64);
        e.emit_sub_ri(ACC, 1, OpWidth::W64);
        e.emit_mov_mr(STATE, REMAINING, ACC, OpWidth::W64);
    }

    pub(super) fn lower_slice_body(
        &mut self,
        block: &SmirBlock,
        next: Option<BlockId>,
    ) -> Result<(), LowerError> {
        if let Terminator::CondBranch {
            cond,
            true_target,
            false_target,
        } = block.terminator
            && let [op] = block.ops.as_slice()
            && matches!(cond, VReg::Virtual(_))
        {
            // Slice blocks represent one source instruction. The branch
            // operand is local to the block and can stay in host flags.
            let branch = match op.kind {
                OpKind::TestCondition { dst, cond: flag } if dst == cond => {
                    let test = match flag {
                        Condition::Eq => Some((NZCV_Z, X86Cond::Ne)),
                        Condition::Ne => Some((NZCV_Z, X86Cond::E)),
                        Condition::Uge => Some((NZCV_C, X86Cond::Ne)),
                        Condition::Ult => Some((NZCV_C, X86Cond::E)),
                        Condition::Negative => Some((NZCV_N, X86Cond::Ne)),
                        Condition::Positive => Some((NZCV_N, X86Cond::E)),
                        Condition::Overflow => Some((NZCV_V, X86Cond::Ne)),
                        Condition::NoOverflow => Some((NZCV_V, X86Cond::E)),
                        _ => None,
                    };
                    test.map(|(mask, branch)| {
                        self.emit_slice_retirement();
                        X86Emitter::new(&mut self.code).emit_test_mi_disp(
                            STATE,
                            A64_NZCV_OFFSET,
                            DispSize::Auto,
                            mask,
                            OpWidth::W32,
                        );
                        branch
                    })
                }
                OpKind::ZeroExtend {
                    dst,
                    src,
                    from_width: OpWidth::W32,
                    to_width: OpWidth::W64,
                } if dst == cond => {
                    self.emit_slice_retirement();
                    self.load_vreg_to(src, ACC, OpWidth::W32)?;
                    X86Emitter::new(&mut self.code).emit_test_rr(ACC, ACC, OpWidth::W32);
                    Some(X86Cond::Ne)
                }
                _ => None,
            };
            if let Some(branch) = branch {
                if next == Some(true_target) {
                    self.emit_jcc_to_block(block.id, branch.invert(), false_target)?;
                } else {
                    self.emit_jcc_to_block(block.id, branch, true_target)?;
                    if next != Some(false_target) {
                        self.emit_jump_to_block(block.id, false_target);
                    }
                }
                return Ok(());
            }
        }
        for op in &block.ops {
            self.lower_op(op)?;
        }
        self.emit_slice_retirement();
        if matches!(block.terminator, Terminator::Branch { target } if next == Some(target)) {
            return Ok(());
        }
        self.lower_terminator(block)
    }
}
