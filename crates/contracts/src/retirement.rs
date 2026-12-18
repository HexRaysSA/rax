//! Count completed instructions or packets at a single-step boundary.

use crate::VcpuExit;
use rax_core::{Error, Result, timing};

/// A failed attempt can charge a meter without retiring an instruction. Only
/// backends whose counter records completed retirement may select CounterDelta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorRetirement {
    NoRetirement,
    CounterDelta,
}

/// Planned deterministic scheduler quantum, in retired instructions/packets.
/// This constant does not change existing VMM scheduling by itself.
pub const DEFAULT_RETIREMENT_QUANTUM: u64 = 1_000;

#[derive(Debug)]
pub struct RetirementRun {
    pub retired: u64,
    pub stop: RetirementStop,
}

#[derive(Debug)]
pub enum RetirementStop {
    /// Exactly the requested number retired; no architectural exit occurred.
    BudgetExhausted,
    /// A synchronous exit, including halt/I/O, whether or not that step retired.
    Exit(VcpuExit),
    /// A successful step changed execution state without retiring a unit.
    /// Return control rather than spin through unbounded exception delivery.
    StateChange,
    /// Backend execution failed. `retired` includes completed work reported by
    /// the backend, including retirement before a host completion error.
    /// Existing charged instruction meters (eBPF/SBPF) may charge the failing
    /// attempt; that charge remains in the backend meter and is not retirement.
    Fault(Error),
}

/// Execute up to `budget` units, publishing each retirement before the next step.
/// An exit or fault on the final step takes precedence over budget exhaustion.
pub fn run_with_step<T: ?Sized>(
    cpu: &mut T,
    budget: u64,
    error_retirement: ErrorRetirement,
    instruction_count: impl Fn(&T) -> u64,
    mut step: impl FnMut(&mut T) -> Result<Option<VcpuExit>>,
) -> RetirementRun {
    let mut retired = 0;
    while retired < budget {
        let before = instruction_count(cpu);
        let result = step(cpu);

        if error_retirement == ErrorRetirement::NoRetirement
            && let Err(error) = result
        {
            return RetirementRun {
                retired,
                stop: RetirementStop::Fault(error),
            };
        }

        // A counter may wrap, but one step can complete at most one unit.
        let delta = instruction_count(cpu).wrapping_sub(before);
        if delta > 1 {
            return RetirementRun {
                retired,
                stop: RetirementStop::Fault(Error::Emulator(format!(
                    "single step reported {delta} retired units; expected at most one"
                ))),
            };
        }

        timing::record_retirement(delta);
        retired += delta;

        let stop = match result {
            Err(error) => RetirementStop::Fault(error),
            Ok(Some(exit)) => RetirementStop::Exit(exit),
            Ok(None) if delta == 0 => RetirementStop::StateChange,
            Ok(None) => continue,
        };
        return RetirementRun { retired, stop };
    }

    RetirementRun {
        retired,
        stop: RetirementStop::BudgetExhausted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synchronous_exit_wins_at_a_wrapping_budget_boundary() {
        let mut count = u64::MAX;
        let run = run_with_step(
            &mut count,
            1,
            ErrorRetirement::CounterDelta,
            |count| *count,
            |count| {
                *count = count.wrapping_add(1);
                Ok(Some(VcpuExit::Hlt))
            },
        );

        assert_eq!(run.retired, 1);
        assert!(matches!(run.stop, RetirementStop::Exit(VcpuExit::Hlt)));
    }

    #[test]
    fn charged_attempts_and_committed_faults_have_distinct_counts() {
        for (policy, expected) in [
            (ErrorRetirement::NoRetirement, 0),
            (ErrorRetirement::CounterDelta, 1),
        ] {
            let mut count = 0;
            let run = run_with_step(
                &mut count,
                1,
                policy,
                |count| *count,
                |count| {
                    *count += 1;
                    Err(Error::Emulator("step failed".into()))
                },
            );

            assert_eq!(count, 1);
            assert_eq!(run.retired, expected);
            assert!(matches!(run.stop, RetirementStop::Fault(_)));
        }
    }
}
