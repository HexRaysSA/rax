//! Batches of instructions that end where single steps would.

use std::sync::Arc;

use super::{Result, VCpu, VcpuExit, X86_64Vcpu};
use rax_contracts::{OwnerChanges, RetirementStop};
use rax_core::sync::kick_bits;

/// Requests of other threads that end with the start of a batch. The CPU
/// answers those for changed code and translations itself.
const WAKEUPS: u32 = kick_bits::RUN_NOTIFICATIONS & !(kick_bits::SMC | kick_bits::TLB);

/// Shortest batch for which native code is faster than single steps, if the
/// tables for it are still valid from the last batch.
const NATIVE_MINIMUM: u64 = 8;

/// The same if each region has to compare its source first and the translations
/// of user memory are gone.
const COMPARED_MINIMUM: u64 = 40;

impl X86_64Vcpu {
    /// Do what `budget` calls of [`VCpu::step_insn`] do, in native code where
    /// that is possible. [`VCpu::step_insns`] describes the parameters.
    pub(super) fn step_batch(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
        changes: OwnerChanges,
    ) -> Result<Option<VcpuExit>> {
        if changes == OwnerChanges::Possible {
            // Every region compares its source once. Nobody makes a store that
            // is not reported before the next call.
            self.owner_may_store();
            self.serialize_instructions();
            self.mmu.begin_user_run();
        }
        *attempted = self.regs.rip;
        if budget == 0 || until == Some(self.regs.rip) {
            return Ok(None);
        }
        self.mmu.adopt_host_ordering();
        if budget == 1 || self.must_step_singly() {
            return self.step_single();
        }
        self.kick.take(WAKEUPS);
        let minimum = match changes {
            OwnerChanges::Possible => COMPARED_MINIMUM,
            OwnerChanges::None => NATIVE_MINIMUM,
        };
        let result = self.run_batch(budget, until, budget >= minimum);
        // As behind native code, RFLAGS contains the result of the last ALU
        // instruction.
        self.materialize_flags();
        self.jit_pc_bounds = None;
        *attempted = self.attempted_rip;
        result
    }

    /// Whether somebody observes each instruction or limits its address.
    fn must_step_singly(&self) -> bool {
        #[cfg(feature = "debug")]
        if self.single_step || !self.debug_breakpoints.is_empty() {
            return true;
        }
        self.jit_pc_bounds.is_some() || self.mmu.records_everything()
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

    fn run_batch(
        &mut self,
        budget: u64,
        until: Option<u64>,
        is_native: bool,
    ) -> Result<Option<VcpuExit>> {
        let stops = Arc::clone(&self.stop_ranges);
        let mut left = budget;
        while left != 0 && until != Some(self.regs.rip) {
            let rip = self.regs.rip;
            let gap = stops.gap_around_until(rip, until);
            if gap.is_none() && left != budget {
                break;
            }
            self.attempted_rip = rip;
            if self.jit_callout_exit.is_none() {
                self.io_completion_result()?;
            }
            let Some(gap) = gap.filter(|_| is_native) else {
                left -= 1;
                if let Some(exit) = self.step_single()? {
                    return Ok(Some(exit));
                }
                if self.has_to_return() {
                    break;
                }
                continue;
            };
            // Neither native code nor the interpreter leaves the addresses
            // between two stops.
            let is_limited = until.is_some() || !stops.is_empty();
            self.jit_pc_bounds = is_limited.then_some(gap);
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
            if self.has_to_return() {
                break;
            }
        }
        Ok(None)
    }

    /// Whether the embedder has something to do before the next instruction.
    fn has_to_return(&self) -> bool {
        self.kick.is_pending() || self.mmu.has_watched_access()
    }
}
