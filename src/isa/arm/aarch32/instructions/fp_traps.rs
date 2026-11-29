//! Predicate/access admission precedes the optional FP destination transaction.
use super::*;
impl<'a, M: ArmMemory> Executor<'a, M> {
    pub fn execute(&mut self, insn: &DecodedInsn) -> ExecResult {
        self.execute_with_wfi_wakeup(insn, false)
    }

    pub(crate) fn execute_with_wfi_wakeup(
        &mut self,
        insn: &DecodedInsn,
        interrupt_pending: bool,
    ) -> ExecResult {
        if let Some(exception) = ExceptionType::for_illegal_aarch32_state(self.cpu) {
            return ExecResult::Exception(exception);
        }
        self.cpu.instruction_size = insn.size;
        // HVC has an unconditional A1 encoding and is forbidden in Thumb IT.
        if insn.mnemonic == Mnemonic::HVC
            && if insn.state.is_thumb() {
                self.cpu.cpsr.in_it_block()
            } else {
                insn.raw >> 28 != 14
            }
        {
            return ExecResult::Exception(ExceptionType::UndefinedInstruction);
        }
        if !self.condition_matches(insn) {
            return ExecResult::Continue;
        }
        let legacy_undefined = if self.cpu.cpsr.mode == ProcessorMode::Hyp as u8 {
            Self::undefined_in_hyp(insn)
        } else {
            self.cpu.is_user_or_system() && Self::a32_legacy_uses_banked_state(insn)
        };
        if legacy_undefined {
            return ExecResult::Exception(ExceptionType::UndefinedInstruction);
        }
        if insn.state.is_thumb() {
            let thumb2_return = thumb_restores_cpsr(insn);
            let invalid_it =
                thumb2_return && self.cpu.cpsr.in_it_block() && !self.cpu.cpsr.last_in_it_block();
            let unavailable =
                (thumb2_return || insn.mnemonic == Mnemonic::SRS) && !self.cpu.supports_thumb2();
            if invalid_it || unavailable {
                return ExecResult::Exception(ExceptionType::UndefinedInstruction);
            }
        }
        if insn.mnemonic == Mnemonic::WFI && self.cpu.fp_access_context.is_none() {
            // Arm DDI0406C.d, HCR.TWI. A pending wakeup completes WFI
            // without entering a wait state or taking a trap.
            if interrupt_pending {
                return ExecResult::Continue;
            }
            if (self.cpu.cp15.id_pfr1 >> 12) & 15 != 0
                && self.cpu.cp15.hcr & (1 << 13) != 0
                && self.cpu.cpsr.mode != ProcessorMode::Hyp as u8
                && !self.cpu.is_secure()
            {
                let condition = if insn.state.is_thumb() { 0 } else { 0x1e0_0000 };
                let syndrome = (1 << 26) | (u32::from(insn.size == 4) << 25) | condition;
                return ExecResult::Exception(ExceptionType::HypervisorTrap {
                    syndrome,
                    undefined: false,
                });
            }
        }
        if let Some(fault) = self.fp_access_fault(insn) {
            return fault;
        }
        let pending = crate::isa::arm::aarch32::fp_traps::Transaction::begin(self.cpu, insn);
        let arm11 = self.cpu.fp_access_context.is_none() && self.cpu.vfp.is_arm11();
        if arm11 {
            self.cpu.vfp.fpscr.set_arm11(true);
        }
        let result = self.execute_admitted(insn);
        if arm11 {
            self.cpu.vfp.fpscr.set_arm11(false);
        }
        match pending {
            Some(pending) => pending.finish(self.cpu, result),
            None => result,
        }
    }
}
