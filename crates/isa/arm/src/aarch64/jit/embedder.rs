//! Native code for an embedder that executes a number of instructions at a time.
//!
//! The embedder handles exceptions itself, so an instruction that fails stays at
//! the PC. Between two batches of instructions the embedder has control: it can
//! store to code and to translation tables, change the permissions of a user
//! process and store to a location with a reservation, all without telling the
//! CPU.

use super::*;
use crate::aarch64::jit::entry::NextEntry;
use crate::aarch64::jit::run::a64_jit_globally_enabled;

impl AArch64Cpu {
    /// Start a batch of instructions. Nothing that the CPU has cached is used
    /// again without a comparison with the memory.
    pub fn begin_embedder_batch(&mut self) {
        self.jit.has_unreported_stores = true;
        self.invalidate_jit_fast_tlb();
    }

    /// End a batch of instructions. A reservation then belongs to the memory
    /// system, where every store reaches it.
    pub fn end_embedder_batch(&mut self) {
        self.jit_publish_monitor();
    }

    /// As [`Self::step_system_accelerated`], but the error of an instruction is
    /// the outcome, and the instruction stays at the PC.
    pub fn step_system_accelerated_with_fault_exit(
        &mut self,
        budget: u64,
    ) -> (Result<CpuExit, ArmError>, u64) {
        self.step_accelerated(budget, true)
    }

    /// Execute at least one and at most `budget` instructions of a user process,
    /// in native code where possible. Returns the outcome of the last one and
    /// the number of attempts. An instruction that fails did not retire.
    pub fn step_user_accelerated(&mut self, budget: u64) -> (Result<CpuExit, ArmError>, u64) {
        let pc = self.pc;
        if !a64_jit_globally_enabled() {
            self.jit.exit_pc = pc;
            return (self.step_user_pauth(false), 1);
        }
        let _caches = self.jit_open_caches();
        if self.jit.next_entry == NextEntry::At(pc)
            && let Some((retired, exit)) = self.run_user_jit_burst(budget, true)
        {
            self.jit.next_entry = NextEntry::At(self.pc);
            let failed = matches!(exit, Some(Err(_) | Ok(CpuExit::Undefined(_))));
            let outcome = exit.unwrap_or(Ok(CpuExit::Continue));
            return (outcome, retired + u64::from(failed));
        }
        self.jit.exit_pc = pc;
        let outcome = self.step_user_pauth(false);
        let continues = matches!(outcome, Ok(CpuExit::Continue));
        if continues {
            self.jit_sample_multi_target(pc);
        }
        // The embedder goes on after an exit, for example that of a system call.
        self.jit.next_entry = if continues && self.pc == pc.wrapping_add(4) {
            NextEntry::None
        } else {
            NextEntry::At(self.pc)
        };
        (outcome, 1)
    }

    /// Address of the instruction behind the last outcome of an accelerated
    /// step, if that was an exit or an error.
    pub fn accelerated_exit_pc(&self) -> u64 {
        self.jit.exit_pc
    }
}
