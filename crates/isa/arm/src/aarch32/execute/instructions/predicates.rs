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

/// The stores among the instructions whose alignment the executor checks. An
/// alignment fault of any other instruction is one of a load.
pub fn is_store(mnemonic: Mnemonic) -> bool {
    matches!(
        mnemonic,
        Mnemonic::STXR
            | Mnemonic::STXRB
            | Mnemonic::STXRH
            | Mnemonic::STXP
            | Mnemonic::STLXR
            | Mnemonic::STLXRB
            | Mnemonic::STLXRH
            | Mnemonic::STLXP
            | Mnemonic::STLR
            | Mnemonic::STLRB
            | Mnemonic::STLRH
            | Mnemonic::STP
            | Mnemonic::STM
            | Mnemonic::STMIA
            | Mnemonic::STMIB
            | Mnemonic::STMDA
            | Mnemonic::STMDB
            | Mnemonic::PUSH
            | Mnemonic::SRS
            | Mnemonic::VSTR
            | Mnemonic::VSTM
            | Mnemonic::VPUSH
            | Mnemonic::VST1
            | Mnemonic::VST2
            | Mnemonic::VST3
            | Mnemonic::VST4
    )
}

impl<'a, M: ArmMemory> Executor<'a, M> {
    pub(crate) fn is_a32_state(state: ExecutionState) -> bool {
        matches!(state, ExecutionState::Arm | ExecutionState::Aarch32)
    }
}
