//! ARM/Thumb execution after a checked exception-return width transition.

mod coprocessor;
mod exceptions;
mod firmware;
mod fp_controls;
mod gic;
mod instruction;
mod memory;
mod preflight;
mod state;
#[cfg(test)]
mod tests;

use crate::aarch32::execute::instructions::Executor;
use crate::aarch64::cpu::AArch64Cpu;
use rax_core::attempt;
use rax_model_arm::aarch64::exception_return;
use rax_model_arm::common::cpu::{ArmError, CpuExit};
use rax_model_arm::decoder::Mnemonic;

impl AArch64Cpu {
    pub(in crate::aarch64) fn execute_aarch32_instruction(
        &mut self,
        honor_wait_controls: bool,
    ) -> Result<CpuExit, ArmError> {
        let pstate = self.aarch32.expect("AArch32 dispatch checked the mode");
        let pc = self.pc as u32;
        self.last_instruction_size = if pstate.t { 2 } else { 4 };
        let mode = attempt::AARCH32 | if pstate.t { attempt::THUMB } else { 0 };
        self.begin_attempt(u64::from(pc), mode);
        self.check_aarch32_translation_regime()?;
        self.begin_aarch32_instruction();
        if self.il {
            let target = self.pauth_controls().local_exception_target();
            // AArch32_CheckIllegalState takes UNDEF at AArch32 EL1, while
            // AArch64 handlers and Hyp receive Exception_IllegalState.
            let undef = target == 1
                && exception_return::uses_aarch32(
                    self.pauth_controls(),
                    self.sysregs.id_aa64pfr0_el1,
                    1,
                ) == Some(true);
            return Err(ArmError::ArchitecturalException {
                ec: if undef { 0 } else { 0x0e },
                iss: 0,
                target_el: Some(target),
            });
        }
        let bytes = self.fetch_aarch32_instruction(pc, pstate.t)?;
        self.attempts.fetched(bytes.as_slice());
        self.check_instruction_breakpoints()?;
        if self.breakpoints.contains(&self.pc) {
            self.attempts.take();
            return Ok(CpuExit::Breakpoint(pc));
        }
        let insn = bytes.decode()?;
        let mut state = self.aarch32_register_state();
        let in_it = pstate.t && state.cpsr.in_it_block();
        if insn.mnemonic == Mnemonic::HVC {
            return self.execute_aarch32_hvc(insn.raw, pstate.t, in_it);
        }
        let exit = if insn.mnemonic == Mnemonic::ERET && self.current_el == 2 && {
            let mut memory = memory::Aarch32Memory::new(self, state.cpsr.e);
            Executor::new(&mut state, &mut memory).condition_matches(&insn)
        } {
            if in_it && !state.cpsr.last_in_it_block() {
                return Err(ArmError::UndefinedInstruction(insn.raw));
            }
            // ELR_EL2 and SPSR_EL2 belong to the enclosing PE. Its checked
            // return also selects the destination execution width.
            self.exception_return()?
        } else {
            self.execute_aarch32_once(state, &insn, honor_wait_controls)?
        };
        self.insn_count = self.insn_count.wrapping_add(1);
        self.cycle_count = self.cycle_count.wrapping_add(1);
        Ok(exit)
    }
}
