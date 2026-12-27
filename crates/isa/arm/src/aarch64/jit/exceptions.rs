//! `SVC`, `ERET`, faults and accesses of devices within a burst of native code.
//!
//! `SVC` and `ERET` end a region, because the exception level selects the TLBs,
//! the linked regions and the permissions. They need nothing else from the
//! dispatcher: the general-purpose and vector registers keep their values, and
//! the burst ends at the next timer deadline in any case. So the CPU changes the
//! level, and the burst goes on in the region at the target. A system call then
//! costs two returns of native code instead of four steps of the dispatcher.
//!
//! Native code also leaves at an access that it cannot make, because the page is
//! that of a device or not mapped. The interpreter makes it, and the burst goes
//! on after it or in the handler of its fault.

use super::*;
use crate::aarch64::system::exceptions::SyndromeRegister;
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// What a burst does with an instruction that native code left to others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// It ends before the instruction, or with its fault.
    EndsBurst,
    /// The interpreter executes the instruction, and the CPU takes the exception
    /// if it faults.
    IsExecuted,
    /// The interpreter executes the instruction. The burst ends with its fault.
    IsExecutedExceptFaults,
}

/// `ERET`. The forms that authenticate the address use the registers.
const ERET: u32 = 0xd69f_03e0;

/// `SVC`, for every immediate.
fn is_supervisor_call(word: u32) -> bool {
    word & 0xffe0_001f == 0xd400_0001
}

impl AArch64Cpu {
    /// Execute the instruction at the PC of `registers`, which is where native
    /// code stopped, if it is an `SVC` or `ERET` that stays in AArch64 state.
    ///
    /// Returns `None` with nothing changed if the dispatcher has to execute the
    /// instruction. Otherwise it has retired, and the result tells whether the
    /// burst may go on at the new PC.
    pub(super) fn jit_change_level(&mut self, registers: &mut Aarch64GuestRegs) -> Option<bool> {
        use std::sync::atomic::Ordering;

        let pc = registers.pc;
        let word = self.jit_peek_word(pc)?;
        if !is_supervisor_call(word) && !(word == ERET && self.returns_to_a64()) {
            return None;
        }
        self.check_instruction_entry(word).ok()?;

        // Of the registers, an exception only uses those that PSTATE selects.
        self.set_current_sp(registers.sp);
        self.nzcv = (registers.nzcv >> 28 & 0xf) as u8;
        self.pc = pc;
        self.last_instruction_size = 4;
        self.tbi_tag.store(0, Ordering::Relaxed);
        self.last_fault_level.store(0, Ordering::Relaxed);
        self.jit.multi_block_active = false;
        let outcome = self.execute_fetched_instruction(word, true);
        let outcome = match outcome {
            Ok(CpuExit::Svc(immediate)) => {
                self.enter_sync_exception(SyndromeRegister::svc(immediate as u16), None)
            }
            Ok(_) => Ok(()),
            // The PC and PSTATE are those before the instruction.
            Err(error) => Err(error),
        };
        self.jit.multi_block_active = true;
        outcome.ok()?;

        self.jit_count(|stats| stats.level_changes += 1);
        registers.sp = self.current_sp();
        registers.nzcv = u64::from(self.nzcv & 0xf) << 28;
        registers.pc = self.pc;
        Some(!self.jit_poll_interrupts() && self.jit_state_allows_entry())
    }

    /// Finish the instruction at the PC of `registers`, at which native code
    /// left. It has faulted if `jit.fallback_exit` has a fault. Otherwise native
    /// code has refused it, and the interpreter executes it.
    ///
    /// Returns `None` if the burst ends with the outcome in `jit.fallback_exit`.
    /// Otherwise the instruction was attempted, and the result tells whether the
    /// burst may go on at the new PC. `with_fp` tells whether `registers` has
    /// the vector registers.
    pub(super) fn jit_finish_refused(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        with_fp: bool,
        refusal: Refusal,
    ) -> Option<bool> {
        self.jit_publish_with_fp(registers, with_fp);
        let timers = self.timer_controls();
        let outcome = match self.jit.fallback_exit.take() {
            Some(outcome) => outcome,
            None => {
                let pc = self.pc;
                self.jit.executed.insert(pc);
                self.jit.exit_pc = pc;
                let outcome = self.interpret_callout(0);
                self.tlb_insert_missed_pages();
                if matches!(outcome, Ok(CpuExit::Continue)) {
                    self.insn_count = self.insn_count.wrapping_add(1);
                    self.cycle_count = self.cycle_count.wrapping_add(1);
                }
                outcome
            }
        };
        let outcome = match outcome {
            Err(fault) if refusal == Refusal::IsExecuted => {
                self.jit_count(|stats| stats.level_changes += 1);
                self.deliver_fault(fault)
            }
            outcome => outcome,
        };
        self.load_native_registers(registers, with_fp);
        if !matches!(outcome, Ok(CpuExit::Continue)) {
            self.jit.fallback_exit = Some(outcome);
            return None;
        }
        Some(
            self.timer_controls() == timers
                && self.region_may_continue(false)
                && self.jit_state_allows_entry(),
        )
    }

    /// Whether `ERET` is permitted and returns to AArch64 state.
    fn returns_to_a64(&self) -> bool {
        const AARCH32: u64 = 1 << 4;
        self.current_el != 0
            && self.sysregs.bank(self.current_el).spsr & AARCH32 == 0
            && self.check_exception_return_trap(false, false).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_supervisor_calls_are_found() {
        for (word, is_call) in [
            (0xd400_0001, true),  // svc #0
            (0xd41f_ffe1, true),  // svc #0xffff
            (0xd400_0002, false), // hvc #0
            (0xd400_0003, false), // smc #0
            (0xd420_0000, false), // brk #0
        ] {
            assert_eq!(is_supervisor_call(word), is_call, "{word:#010x}");
        }
    }
}
