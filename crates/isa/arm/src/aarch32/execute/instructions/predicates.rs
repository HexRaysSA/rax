//! Instruction/condition predicate helpers

use crate::aarch32::cpu::ArmMemory;
use crate::aarch32::execute::instructions::*;
use rax_model_arm::ExecutionState;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

/// Thumb-2's nonzero SUBS PC, LR, #imm8 exception return.
pub(crate) fn thumb_subs_exception_return(insn: &DecodedInsn) -> bool {
    insn.state.is_thumb()
        && insn.mnemonic == Mnemonic::SUBS
        && insn.raw & 0xffff_ff00 == 0xf3de_8f00
}

/// The returned CPSR already contains the destination IT state.
pub fn thumb_restores_cpsr(insn: &DecodedInsn) -> bool {
    insn.state.is_thumb()
        && (matches!(insn.mnemonic, Mnemonic::ERET | Mnemonic::RFE)
            || thumb_subs_exception_return(insn))
}

impl<'a, M: ArmMemory> Executor<'a, M> {
    pub(crate) fn is_a32_state(state: ExecutionState) -> bool {
        matches!(state, ExecutionState::Arm | ExecutionState::Aarch32)
    }
}
