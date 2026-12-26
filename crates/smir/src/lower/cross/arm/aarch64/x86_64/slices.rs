//! Instruction budget and boundary guard of the private slice ABI.
//!
//! A slice block holds one instruction. Its entry leaves when the budget is used
//! up or the guard refuses the instruction, and its end charges the budget.

use crate::ir::SmirBlock;
use crate::lower::LowerError;

use super::Aarch64X86_64Lowerer;

#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "jit"))]
mod native {
    use std::collections::HashMap;

    use super::{Aarch64X86_64Lowerer, LowerError, SmirBlock};
    use crate::abi::aarch64::slice::Aarch64NativeSlice;
    use crate::ir::types::{BlockId, DispSize, OpWidth};
    use crate::lower::cross::arm::aarch64::x86_64::{ACC, ADDR, HI, STATE};
    use crate::lower::regalloc::PhysReg;
    use crate::lower::x86_64::X86Cond;

    impl Aarch64X86_64Lowerer {
        /// Lower a slice: `words` has the instruction of each block. A `guarded`
        /// slice asks the callback in [`Aarch64NativeSlice`] before each one.
        pub fn set_native_slice(&mut self, words: HashMap<BlockId, u32>, guarded: bool) {
            self.slice_words = Some((words, guarded));
        }

        fn is_slice_guarded(&self) -> Option<bool> {
            self.slice_words.as_ref().map(|(_, guarded)| *guarded)
        }

        pub(in super::super) fn lowers_unguarded_slice(&self) -> bool {
            self.is_slice_guarded() == Some(false)
        }

        /// Whether a callback runs between any two instructions.
        pub(in super::super) fn calls_between_blocks(&self) -> bool {
            self.is_slice_guarded() == Some(true)
        }

        pub(in super::super) fn emit_slice_entry(
            &mut self,
            block: &SmirBlock,
        ) -> Result<(), LowerError> {
            let Some((words, guarded)) = &self.slice_words else {
                return Ok(());
            };
            let guarded = *guarded;
            let word = words.get(&block.id).copied();
            let word = word.ok_or_else(|| LowerError::UnsupportedOp {
                op: "missing instruction in AArch64 native slice".into(),
            })?;
            let mut refusals = Vec::with_capacity(2);
            self.asm().emit_alu_mi_disp(
                7, // CMP
                STATE,
                Aarch64NativeSlice::REMAINING_OFFSET,
                DispSize::Auto,
                0,
                OpWidth::W64,
            );
            refusals.push(self.emit_jcc_placeholder(X86Cond::E));
            if guarded {
                self.emit_mov_imm(ADDR, block.guest_pc as i64, OpWidth::W64);
                self.emit_mov_imm(HI, i64::from(word), OpWidth::W32);
                self.emit_spill(&[])?;
                let mut e = self.asm();
                // The frame is 16-byte aligned, and so is RSP at the call.
                e.emit_push(STATE);
                e.emit_sub_ri(PhysReg::Rsp, 8, OpWidth::W64);
                e.emit_mov_rm(ACC, STATE, Aarch64NativeSlice::GUARD_OFFSET, OpWidth::W64);
                e.emit_call_reg(ACC);
                e.emit_add_ri(PhysReg::Rsp, 8, OpWidth::W64);
                e.emit_pop(STATE);
                self.emit_reload(&[])?;
                self.asm().emit_test_rr(ACC, ACC, OpWidth::W64);
                refusals.push(self.emit_jcc_placeholder(X86Cond::E));
            }
            let pc = block.guest_pc;
            self.emit_cold_path(refusals, move |s| {
                s.emit_exit_to_guest_addr(pc);
                Ok(())
            });
            Ok(())
        }

        /// Charge the budget of a slice. Returns whether this is a slice.
        pub(in super::super) fn emit_slice_retirement(&mut self) -> bool {
            if self.slice_words.is_none() {
                return false;
            }
            self.emit_add_to_counter(Aarch64NativeSlice::REMAINING_OFFSET, -1);
            true
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64", feature = "jit")))]
impl Aarch64X86_64Lowerer {
    pub(super) fn lowers_unguarded_slice(&self) -> bool {
        false
    }

    pub(super) fn calls_between_blocks(&self) -> bool {
        false
    }

    pub(super) fn emit_slice_entry(&mut self, _block: &SmirBlock) -> Result<(), LowerError> {
        Ok(())
    }

    pub(super) fn emit_slice_retirement(&mut self) -> bool {
        false
    }
}
