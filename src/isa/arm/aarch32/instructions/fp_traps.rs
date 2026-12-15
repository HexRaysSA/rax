//! Predicate/access admission precedes the optional FP destination transaction.
use super::*;
impl<'a, M: ArmMemory> Executor<'a, M> {
    pub fn execute(&mut self, insn: &DecodedInsn) -> ExecResult {
        self.execute_with_interrupt_wakeup(insn, false, false)
    }

    /// Deliver decoder and FP admission rejections as guest exceptions. The
    /// public instruction-level API exposes them as Undefined diagnostics.
    pub(crate) fn execute_for_vcpu(&mut self, insn: &DecodedInsn) -> ExecResult {
        self.execute_instruction(insn, false, false, true)
    }

    pub(crate) fn execute_with_interrupt_wakeup(
        &mut self,
        insn: &DecodedInsn,
        interrupt_pending: bool,
        interrupt_unmasked: bool,
    ) -> ExecResult {
        self.execute_instruction(insn, interrupt_pending, interrupt_unmasked, false)
    }

    fn execute_instruction(
        &mut self,
        insn: &DecodedInsn,
        interrupt_pending: bool,
        interrupt_unmasked: bool,
        deliver_undefined: bool,
    ) -> ExecResult {
        if let Some(exception) = ExceptionType::for_illegal_aarch32_state(self.cpu) {
            return ExecResult::Exception(exception);
        }
        self.cpu.instruction_size = insn.size;
        let pre_v6_profile = self.cpu.configured_profile.filter(|p| p.is_pre_v6());
        let unsupported_thumb2 = insn.state.is_thumb()
            && insn.size == 4
            && self.cpu.configured_profile.is_some_and(|p| !p.has_thumb2());
        if unsupported_thumb2
            || pre_v6_profile.is_some_and(|profile| !self.admit_pre_v6_unconditional(insn, profile))
        {
            return if deliver_undefined {
                ExecResult::Exception(ExceptionType::UndefinedInstruction)
            } else {
                ExecResult::Undefined
            };
        }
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
        if let Some(profile) = pre_v6_profile
            && !self.admit_pre_v6(insn, profile)
        {
            return if deliver_undefined {
                ExecResult::Exception(ExceptionType::UndefinedInstruction)
            } else {
                ExecResult::Undefined
            };
        }
        if deliver_undefined && insn.mnemonic == Mnemonic::UNDEFINED {
            return ExecResult::Exception(ExceptionType::UndefinedInstruction);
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
        if let Some(result) = self.standalone_wait_hint(insn, interrupt_pending, interrupt_unmasked)
        {
            return result;
        }
        if let Some(fault) = self.fp_access_fault(insn) {
            if deliver_undefined && matches!(fault, ExecResult::Undefined) {
                return ExecResult::Exception(ExceptionType::UndefinedInstruction);
            }
            return fault;
        }
        let pending = crate::isa::arm::aarch32::fp_traps::Transaction::begin(self.cpu, insn);
        let arm11 = self.cpu.fp_access_context.is_none()
            && (self.cpu.vfp.is_arm11() || self.cpu.vfp.is_vfp9_s());
        if arm11 {
            self.cpu.vfp.fpscr.set_arm11(true);
        }
        let mut result = self.execute_admitted(insn);
        if deliver_undefined && pre_v6_profile.is_some() && matches!(result, ExecResult::Undefined)
        {
            result = ExecResult::Exception(ExceptionType::UndefinedInstruction);
        }
        if arm11 {
            self.cpu.vfp.fpscr.set_arm11(false);
        }
        match pending {
            Some(pending) => pending.finish(self.cpu, result),
            None => result,
        }
    }
}
