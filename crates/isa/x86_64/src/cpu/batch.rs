//! Batches of instructions that end where single steps would.

use super::{Result, VCpu, VcpuExit, X86_64Vcpu};
use rax_contracts::RetirementStop;
use rax_core::sync::kick_bits;

/// Requests of other threads that end with the start of a batch. The CPU
/// answers those for changed code and translations itself.
const WAKEUPS: u32 = kick_bits::RUN_NOTIFICATIONS & !(kick_bits::SMC | kick_bits::TLB);

impl X86_64Vcpu {
    /// Do what `budget` calls of [`VCpu::step_insn`] do, in native code where
    /// that is possible. [`VCpu::step_insns`] describes the parameters.
    pub(super) fn step_batch(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        *attempted = self.regs.rip;
        if budget == 0 || until == Some(self.regs.rip) {
            return Ok(None);
        }
        self.mmu.adopt_host_ordering();
        if budget == 1 || self.must_step_singly() {
            return self.step_single();
        }
        self.kick.take(WAKEUPS);
        self.owner_may_store();
        let result = self.run_batch(budget, until);
        self.jit_pc_bounds = None;
        self.owner_may_store();
        *attempted = self.attempted_rip;
        result
    }

    /// Whether somebody observes each instruction or limits its address.
    fn must_step_singly(&self) -> bool {
        #[cfg(feature = "debug")]
        if self.single_step || !self.debug_breakpoints.is_empty() {
            return true;
        }
        self.jit_pc_bounds.is_some() || self.mmu.mem_rec_on()
    }

    /// [`VCpu::step_insn`] as a step of a batch.
    fn step_single(&mut self) -> Result<Option<VcpuExit>> {
        let before = self.insn_count;
        let exit = self.step_insn()?;
        if exit.is_none() && self.insn_count == before {
            self.exception_entries = self.exception_entries.wrapping_add(1);
        }
        Ok(exit)
    }

    fn run_batch(&mut self, budget: u64, until: Option<u64>) -> Result<Option<VcpuExit>> {
        let mut left = budget;
        while left != 0 && until != Some(self.regs.rip) {
            let rip = self.regs.rip;
            self.attempted_rip = rip;
            if self.jit_callout_exit.is_none() {
                self.io_completion_result()?;
            }
            // Neither native code nor the interpreter leaves the addresses on
            // this side of the stop address.
            self.jit_pc_bounds = until.map(|stop| {
                if rip < stop {
                    (0, stop)
                } else {
                    (stop + 1, u64::MAX)
                }
            });
            let entries = self.exception_entries;
            let run = self.run_retirement_budget_inner(left)?;
            if matches!(run.stop, RetirementStop::StateChange) {
                // The guest has received an exception instead.
                self.exception_entries = self.exception_entries.wrapping_add(1);
            }
            let steps = run.retired + self.exception_entries.wrapping_sub(entries);
            left = left.saturating_sub(steps);
            match run.stop {
                RetirementStop::BudgetExhausted if steps == 0 => {
                    // The bounds exclude the last address.
                    left -= 1;
                    if let Some(exit) = self.step_single()? {
                        return Ok(Some(exit));
                    }
                }
                RetirementStop::BudgetExhausted | RetirementStop::StateChange => {}
                RetirementStop::Exit(exit) => return Ok(Some(exit)),
                RetirementStop::Fault(error) => return Err(error),
            }
            if self.kick.is_pending() {
                break;
            }
        }
        Ok(None)
    }
}
