//! Admission of instructions for native code.
//!
//! [`Executor::execute`] checks an instruction against the core before it
//! evaluates its operands. Native code makes those checks once, when it is
//! compiled, and runs every instruction that fails one through the
//! interpreter.

use super::{ArmMemory, Executor};
use crate::aarch32::cpu::ProcessorMode;
use rax_model_arm::common::sysreg::Cp15Encoding;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};

impl<M: ArmMemory> Executor<'_, M> {
    /// Whether the core executes `insn` as its encoding describes when the
    /// condition passes, with `it_state` as CPSR.IT before it.
    ///
    /// The answer depends on the core profile, the mode, the SCTLR and the
    /// access controls of the coprocessors, and on nothing else that an
    /// instruction can change.
    pub(crate) fn admits_native(&mut self, insn: &DecodedInsn, it_state: u8) -> bool {
        let thumb = insn.state.is_thumb();
        let profile = self.cpu.configured_profile;
        if thumb && insn.size == 4 && profile.is_some_and(|profile| !profile.has_thumb2()) {
            return false;
        }
        if let Some(profile) = profile.filter(|profile| profile.is_pre_v6())
            && !(self.admit_pre_v6_unconditional(insn, profile) && self.admit_pre_v6(insn, profile))
        {
            return false;
        }
        if matches!(
            insn.mnemonic,
            Mnemonic::UNKNOWN | Mnemonic::UNDEFINED | Mnemonic::UDF
        ) {
            return false;
        }
        if self.is_trapped_cp15(insn) {
            return false;
        }
        // The interpreter takes an HVC with a condition for an undefined
        // instruction, whether the condition passes or not.
        let is_conditional = if thumb {
            it_state & 0xf != 0
        } else {
            insn.raw >> 28 != 14
        };
        if insn.mnemonic == Mnemonic::HVC && is_conditional {
            return false;
        }
        // Compiled code does not depend on the HSCTLR.
        let is_hyp = self.cpu.cpsr.mode == ProcessorMode::Hyp as u8;
        if insn.mnemonic == Mnemonic::SETEND && (is_hyp || !self.has_setend()) {
            return false;
        }
        // The floating-point rules for IT blocks read the state in the CPU.
        let saved = std::mem::replace(&mut self.cpu.cpsr.it_state, it_state);
        let fault = self.fp_access_fault(insn);
        self.cpu.cpsr.it_state = saved;
        fault.is_none()
    }

    /// Whether the access rules stop an MCR or MRC of a cache operation, a
    /// barrier, a thread ID register or SCTLR. Native code has other CP15
    /// transfers only where no rule stops them.
    fn is_trapped_cp15(&self, insn: &DecodedInsn) -> bool {
        let is_read = match insn.mnemonic {
            Mnemonic::MCR => false,
            Mnemonic::MRC => true,
            _ => return false,
        };
        let raw = insn.raw;
        let register = Cp15Encoding::new(
            (raw >> 16 & 15) as u8,
            (raw >> 21 & 7) as u8,
            (raw & 15) as u8,
            (raw >> 5 & 7) as u8,
        );
        let is_system_control = register == Cp15Encoding::new(1, 0, 0, 0);
        raw >> 8 & 15 == 15
            && (matches!(register.crn, 7 | 13) || is_system_control)
            && self.fp_cp15_fault(insn, register, is_read).is_some()
    }
}
