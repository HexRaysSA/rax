//! Stand-ins for the AArch64 interrupt and power state shared by all CPUs.

use rax_contracts::backend_context::{AARCH64_CONTEXT, BackendContexts};
use rax_core::guest::ArchKind;
use rax_core::timing::ClockState;
use rax_core::{Error, Result};
use rax_state::snapshot::{Aarch64CpuState, Aarch64SystemRegisters};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use vm_memory::GuestMemoryMmap;

use crate::emulator::excluded_guest;

fn excluded() -> Error {
    excluded_guest(ArchKind::Aarch64)
}

/// No AArch64 cluster exists without the `guest-arm` feature.
pub enum ArmCluster {}

impl ArmCluster {
    pub fn shutdown(&self) -> bool {
        match *self {}
    }

    pub fn has_pending_requests(&self) -> bool {
        match *self {}
    }

    pub fn checkpoint(&self) -> Result<ArmClusterCheckpoint> {
        match *self {}
    }

    pub fn checkpoint_with<T>(
        &self,
        _capture: impl FnOnce(ArmClusterCheckpoint) -> Result<T>,
    ) -> Result<T> {
        match *self {}
    }

    pub fn capture_legacy_with<T>(&self, _capture: impl FnOnce() -> Result<T>) -> Result<T> {
        match *self {}
    }

    pub fn validate_checkpoint(&self, _: &ArmClusterCheckpoint, _online: &[bool]) -> Result<()> {
        match *self {}
    }

    pub fn restore_with<T>(
        &self,
        _state: ArmClusterCheckpoint,
        _commit: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        match *self {}
    }

    pub fn restore_legacy_with<T>(
        &self,
        _shutdown: bool,
        _commit: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        match *self {}
    }
}

/// Saved cluster state, which only a build with `guest-arm` can read.
#[derive(Clone)]
pub enum ArmClusterCheckpoint {}

impl ArmClusterCheckpoint {
    pub fn decode_legacy(_raw: &[u8]) -> Result<Self> {
        Err(excluded())
    }

    pub fn decode_previous_sources(_raw: &[u8]) -> Result<Self> {
        Err(excluded())
    }

    pub fn decode_without_terminal(_raw: &[u8]) -> Result<Self> {
        Err(excluded())
    }

    pub fn decode_pre_apr(_raw: &[u8]) -> Result<Self> {
        Err(excluded())
    }

    pub fn has_suspended_cpu(&self) -> bool {
        match *self {}
    }

    pub fn include_shutdown(&mut self, _shutdown: bool) {
        match *self {}
    }

    pub fn validate(&self, _online: &[bool]) -> Result<()> {
        match *self {}
    }

    pub fn validate_uart_irq(&self, _level: bool) -> Result<()> {
        match *self {}
    }

    pub fn validate_cpu_power(&self, _id: usize, _powered_off: bool) -> Result<()> {
        match *self {}
    }

    pub fn validate_start_targets<'a>(
        &self,
        _memory: &GuestMemoryMmap,
        _system: impl Fn(usize) -> Option<&'a Aarch64SystemRegisters>,
    ) -> Result<()> {
        match *self {}
    }
}

impl Serialize for ArmClusterCheckpoint {
    fn serialize<S: Serializer>(&self, _serializer: S) -> std::result::Result<S::Ok, S::Error> {
        match *self {}
    }
}

impl<'de> Deserialize<'de> for ArmClusterCheckpoint {
    fn deserialize<D: Deserializer<'de>>(_deserializer: D) -> std::result::Result<Self, D::Error> {
        Err(serde::de::Error::custom(excluded()))
    }
}

/// Saved AArch64 registers need the Arm CPU to check them.
pub fn validate_saved_state(_state: &Aarch64CpuState) -> Result<()> {
    Err(excluded())
}

/// Other guests carry no Arm counter records, so there is nothing to compare.
pub fn validate_counter_clock_set(
    _arch: ArchKind,
    _count: u8,
    records: Option<&BackendContexts>,
    _clock: Option<&ClockState>,
    _cluster: Option<&ArmClusterCheckpoint>,
    _has_cpu_and_execution_state: bool,
) -> Result<()> {
    let has_arm_record = records.is_some_and(|records| {
        records
            .entries()
            .iter()
            .flatten()
            .any(|record| record.kind == AARCH64_CONTEXT)
    });
    if has_arm_record {
        return Err(excluded());
    }
    Ok(())
}
