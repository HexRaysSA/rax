//! AArch64 software CPU and VM checkpoint integration.

pub(crate) use rax_backend_emulator::arm::aarch64::cluster;
pub use rax_backend_emulator::arm::aarch64::{
    A64_EC_BKPT32, A64_EC_BRK, A64_EC_UNKNOWN, A64UserTrap, Aarch64Vcpu,
};

use crate::error::Result;
use crate::vm::snapshot::SnapshotBundle;

/// Validate private CPU records against the enclosing VM snapshot.
pub(crate) fn validate_counter_clock_set(bundle: &SnapshotBundle) -> Result<()> {
    let execution = bundle.execution();
    let config = &bundle.base().config;

    Aarch64Vcpu::validate_counter_clock_set(
        config.arch,
        config.vcpus,
        bundle.backend_contexts(),
        bundle.clock(),
        execution.and_then(|state| state.arm_cluster.as_ref()),
        bundle.cpus().is_some() && execution.is_some(),
    )
}
