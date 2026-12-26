//! Execution of more than one instruction.

use rax_model_arm::common::cpu::{ArmCpu, ArmError, CpuExit};

use super::CortexMCpu;
use crate::cortex_m::execute::{Fault, Snapshot};

/// The instruction that ended a run.
#[derive(Clone, Debug)]
pub(in crate::cortex_m) struct Stop {
    /// The registers before the instruction.
    pub before: Snapshot,
    /// Its address.
    pub pc: u32,
    /// What it did other than to continue. After a fault the registers are
    /// those in `before`.
    pub result: Result<CpuExit, Fault>,
}

impl Stop {
    /// Whether the instruction retired.
    #[cfg(all(test, feature = "smir-jit"))]
    pub fn retired(&self) -> bool {
        !matches!(self.result, Err(_) | Ok(CpuExit::Breakpoint(_)))
    }
}

/// What a run did.
#[derive(Debug)]
pub(in crate::cortex_m) struct Progress {
    /// The instructions it attempted: those that retired, and possibly the
    /// one that stopped it.
    pub steps: u64,
    /// `None` when the caller can continue.
    pub stop: Option<Stop>,
}

impl CortexMCpu {
    /// Counts `retired` instructions of one cycle each.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    pub(in crate::cortex_m) fn add_retired(&mut self, retired: u64) {
        self.insn_count = self.insn_count.wrapping_add(retired);
        self.cycle_count = self.cycle_count.wrapping_add(retired);
    }

    /// Prepares for calls of [`Self::execute`], before which the host may have
    /// changed the memory and the registers. They stop in front of the
    /// instruction at `stop_before`.
    pub(in crate::cortex_m) fn begin_run(&mut self, stop_before: Option<u32>) {
        self.stop_before = stop_before;
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        self.begin_native_run();
    }

    /// Executes at least one and at most `limit` instructions, until one does
    /// not continue or the next one is that at [`Self::stop_before`]. With
    /// `poll` the run also ends where an exception that is pending may have
    /// become possible.
    pub(in crate::cortex_m) fn execute(&mut self, limit: u64, poll: bool) -> Progress {
        let mut steps = 0;
        while steps < limit {
            if steps != 0 && self.stop_before == Some(self.pc) {
                break;
            }
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            if let Some(native) = self.run_native(limit - steps, poll) {
                steps += native.steps;
                if native.stop.is_some() || (poll && steps != 0) {
                    return Progress {
                        steps,
                        stop: native.stop,
                    };
                }
                if !native.interpret || steps == limit {
                    continue;
                }
            }
            let before = self.snapshot();
            let pc = self.pc;
            let result = self.execute_from(before);
            steps += 1;
            if result != Ok(CpuExit::Continue) {
                let stop = Some(Stop { before, pc, result });
                return Progress { steps, stop };
            }
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "aarch64", target_arch = "x86_64")
            ))]
            self.note_interpreted(pc);
            if poll {
                break;
            }
        }
        Progress { steps, stop: None }
    }

    /// [`ArmCpu::run_for`]: the steps of [`ArmCpu::step`], with the checks
    /// between instructions that cannot change anything left out.
    pub(super) fn run_steps(&mut self, max_instructions: u64) -> Result<CpuExit, ArmError> {
        let mut left = max_instructions;
        while left != 0 {
            if self.halted || self.sleeping || !self.breakpoints.is_empty() {
                left -= 1;
                match self.step()? {
                    CpuExit::Continue => continue,
                    exit => return Ok(exit),
                }
            }
            if let Some(exit) = self.check_pending_exceptions()? {
                return Ok(exit);
            }
            // An instruction executes after the timer advanced for it, and
            // the exception is taken before the next one.
            let limit = self
                .systick
                .steps_until_event()
                .map_or(left, |event| left.min(event));
            let progress = self.execute(limit, true);
            self.systick.advance_steps(progress.steps);
            left -= progress.steps;
            if let Some(stop) = progress.stop {
                match self.report(stop.result)? {
                    CpuExit::Continue => {}
                    exit => return Ok(exit),
                }
            }
        }
        Ok(CpuExit::MaxInstructions)
    }
}
