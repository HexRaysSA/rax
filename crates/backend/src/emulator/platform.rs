//! Interrupt, timer and power state shared by the CPUs of one software VM.
//!
//! The names exist in every build. A build without the guest has no value of
//! the shared types and rejects their saved records.

#[cfg(feature = "guest-arm")]
pub use rax_backend_emulator::arm::aarch64::cluster::{ArmCluster, ArmClusterCheckpoint};
#[cfg(feature = "guest-riscv")]
pub use rax_backend_emulator::riscv::checkpoint_profiles as riscv_checkpoint_profiles;
#[cfg(feature = "guest-riscv")]
pub use rax_backend_emulator::riscv::platform::{
    Platform as RiscvPlatform, PlatformCheckpoint as RiscvPlatformCheckpoint,
};

#[cfg(not(feature = "guest-arm"))]
pub use super::excluded::arm::{
    ArmCluster, ArmClusterCheckpoint, validate_counter_clock_set as validate_arm_counter_clocks,
    validate_saved_state as validate_arm_saved_state,
};
#[cfg(not(feature = "guest-riscv"))]
pub use super::excluded::riscv::{
    Platform as RiscvPlatform, PlatformCheckpoint as RiscvPlatformCheckpoint,
    checkpoint_profiles as riscv_checkpoint_profiles,
};

/// Whether a saved x86-64 CPU record depends on the shared I/O APIC.
#[cfg(feature = "guest-x86_64")]
pub fn x86_context_requires_ioapic(raw: &[u8]) -> bool {
    rax_isa_x86_64::X86_64Vcpu::context_requires_ioapic(raw)
}

/// A build without the x86-64 CPU cannot rule out the dependency.
#[cfg(not(feature = "guest-x86_64"))]
pub fn x86_context_requires_ioapic(_raw: &[u8]) -> bool {
    true
}

/// Check that saved AArch64 registers describe a state the CPU can enter.
#[cfg(feature = "guest-arm")]
pub fn validate_arm_saved_state(
    state: &rax_state::snapshot::Aarch64CpuState,
) -> rax_core::Result<()> {
    rax_isa_arm::aarch64::AArch64Cpu::validate_saved_state(state.regs.pstate, &state.sregs)
        .map_err(|error| rax_core::Error::Emulator(error.to_string()))
}

/// Check each AArch64 CPU record against the topology and clock saved beside it.
#[cfg(feature = "guest-arm")]
pub fn validate_arm_counter_clocks(
    arch: rax_core::guest::ArchKind,
    count: u8,
    records: Option<&rax_contracts::backend_context::BackendContexts>,
    clock: Option<&rax_core::timing::ClockState>,
    cluster: Option<&ArmClusterCheckpoint>,
    has_cpu_and_execution_state: bool,
) -> rax_core::Result<()> {
    rax_backend_emulator::arm::aarch64::Aarch64Vcpu::validate_counter_clock_set(
        arch,
        count,
        records,
        clock,
        cluster,
        has_cpu_and_execution_state,
    )
}
