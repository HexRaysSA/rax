//! Saved execution state validation shared by direct execution and SMIR.

use super::aarch32_state::Aarch32Pstate;
use super::exception_return::{
    ExceptionReturnMode, MODELED_AARCH64_PSTATE, classify_exception_return,
};
use super::pauth_execution::PauthEnvironment;
use crate::common::{ArmFeatures, cpu::ArmError};
use rax_state::arm::aarch64::Aarch64SystemRegisters;

/// Validate a 64-bit SPSR state image before mutating the CPU. Legal
/// AArch32 destinations use their complete 32-bit saved-state layout.
/// Monitor state is unavailable on the PE's AArch64-reset EL3.
pub fn validate_pstate_bits(value: u64) -> Result<(), ArmError> {
    if value & 16 != 0 {
        if value >> 32 == 0 && value & 31 != 0x16 && Aarch32Pstate::from_spsr(value).is_some() {
            return Ok(());
        }
        return Err(ArmError::Internal(
            "unsupported AArch32 saved PSTATE image".into(),
        ));
    }
    if value & !MODELED_AARCH64_PSTATE != 0 || !matches!(value & 31, 0 | 4 | 5 | 8 | 9 | 12 | 13) {
        return Err(ArmError::Internal(
            "unsupported AArch64 PSTATE image".to_string(),
        ));
    }
    Ok(())
}

/// Validate a saved width against its advertised EL support and controlling
/// SCR/HCR, before a restore can mutate registers or reset the CPU.
pub fn validate_saved_state(value: u64, system: &Aarch64SystemRegisters) -> Result<(), ArmError> {
    validate_pstate_bits(value)?;
    if value & 16 == 0 {
        return Ok(());
    }
    let execution = system.execution.as_ref().ok_or_else(|| {
        ArmError::Configuration("AArch32 state requires complete execution controls".into())
    })?;
    let features = ArmFeatures::from_bits(execution.features)
        .ok_or_else(|| ArmError::Configuration("unknown AArch64 feature bits in state".into()))?;
    let environment =
        PauthEnvironment::from_system_registers(features, execution.pauth, 3, &execution.sysregs);
    if !matches!(
        classify_exception_return(
            environment.controls,
            execution.sysregs.id_aa64pfr0_el1,
            value,
        ),
        ExceptionReturnMode::Aarch32 { .. }
    ) {
        return Err(ArmError::Configuration(
            "AArch32 PSTATE disagrees with ID/SCR/HCR execution controls".into(),
        ));
    }
    Ok(())
}
