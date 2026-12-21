//! Adapt backend single stepping to shared retirement accounting.

use super::{RetirementRun, VCpu, VcpuExit};
pub use crate::retirement::ErrorRetirement;
use rax_core::error::{Error, Result};

#[cfg(test)]
use super::RetirementStop;
#[cfg(test)]
mod error_tests;

pub fn run<T: VCpu + ?Sized>(
    cpu: &mut T,
    budget: u64,
    error_retirement: ErrorRetirement,
) -> Result<RetirementRun> {
    run_with_step(cpu, budget, error_retirement, T::step_insn)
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
