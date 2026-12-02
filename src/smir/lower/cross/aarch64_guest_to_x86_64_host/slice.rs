//! Instruction budgeting and VM boundary checks for the private slice ABI.

use super::*;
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

    pub(super) fn emit_slice_retirement(&mut self) {
        if self.slice_words.is_some() {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, STATE, REMAINING, OpWidth::W64);
            e.emit_sub_ri(ACC, 1, OpWidth::W64);
            e.emit_mov_mr(STATE, REMAINING, ACC, OpWidth::W64);
        }
    }
}
