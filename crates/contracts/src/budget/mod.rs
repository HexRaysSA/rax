//! Adapt backend single stepping to shared retirement accounting.

use super::{RetirementRun, RetirementStop, StopRanges, VCpu, VcpuExit};
pub use crate::retirement::ErrorRetirement;
use rax_core::error::{Error, Result};

#[cfg(test)]
mod error_tests;

pub fn run<T: VCpu + ?Sized>(
    cpu: &mut T,
    budget: u64,
    error_retirement: ErrorRetirement,
) -> Result<RetirementRun> {
    run_with_step(cpu, budget, error_retirement, T::step_insn)
}

/// [`VCpu::run_retirement_budget_until`] with a budget of one for each
/// instruction, unless there are no `stops`.
pub fn run_until<T: VCpu + ?Sized>(
    cpu: &mut T,
    budget: u64,
    stops: &StopRanges,
) -> Result<RetirementRun> {
    if stops.is_empty() {
        return cpu.run_retirement_budget(budget);
    }
    let mut retired = 0;
    for attempts in 0..budget {
        if attempts != 0 && stops.contains(cpu.code_address()) {
            break;
        }
        let run = cpu.run_retirement_budget(1)?;
        retired += run.retired;
        if !matches!(run.stop, RetirementStop::BudgetExhausted) {
            let stop = run.stop;
            return Ok(RetirementRun { retired, stop });
        }
    }
    let stop = RetirementStop::BudgetExhausted;
    Ok(RetirementRun { retired, stop })
}

pub fn run_with_step<T: VCpu + ?Sized>(
    cpu: &mut T,
    budget: u64,
    error_retirement: ErrorRetirement,
    step: impl FnMut(&mut T) -> Result<Option<VcpuExit>>,
) -> Result<RetirementRun> {
    if budget != 0 && !cpu.supports_stepping() {
        return Err(Error::InvalidConfig(
            "retirement-budget execution requires single-instruction stepping".to_string(),
        ));
    }

    Ok(crate::retirement::run_with_step(
        cpu,
        budget,
        error_retirement,
        T::instruction_count,
        step,
    ))
}
