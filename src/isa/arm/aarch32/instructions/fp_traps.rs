//! Predicate/access admission precedes the optional FP destination transaction.
use super::*;
impl<'a, M: ArmMemory> Executor<'a, M> {
    pub fn execute(&mut self, insn: &DecodedInsn) -> ExecResult {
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
