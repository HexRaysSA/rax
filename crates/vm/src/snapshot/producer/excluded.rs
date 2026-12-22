//! Native records whose guest this build leaves out.
//!
//! Admission rejects the saved architecture before it reaches these checks.

#[cfg(not(feature = "guest-arm"))]
pub(in crate::snapshot) mod arm64 {
    use crate::backend::emulator::excluded_guest;
    use crate::config::ArchKind;
    use crate::error::Result;
    use crate::snapshot::{
        BackendContext, BackendContexts, CpuSnapshots, ExecutionSnapshot, Snapshot,
    };

    pub(in crate::snapshot::producer) fn validate(
        _: &Snapshot,
        _: Option<&CpuSnapshots>,
        _: Option<&BackendContexts>,
        _: Option<&BackendContext>,
    ) -> Result<()> {
        Err(excluded_guest(ArchKind::Aarch64))
    }

    pub(in crate::snapshot) fn validate_execution(
        _: &BackendContext,
        _: &ExecutionSnapshot,
    ) -> Result<()> {
        Err(excluded_guest(ArchKind::Aarch64))
    }
}

#[cfg(not(feature = "guest-x86_64"))]
pub(in crate::snapshot) mod intel {
    use crate::backend::emulator::excluded_guest;
    use crate::config::ArchKind;
    use crate::devices::lapic::LapicCheckpoint;
    use crate::error::Result;
    use crate::snapshot::{BackendContext, BackendContexts, CpuSnapshots, Snapshot};

    pub(in crate::snapshot::producer) fn validate(
        _: &Snapshot,
        _: Option<&CpuSnapshots>,
        _: Option<&BackendContexts>,
        _: Option<&BackendContext>,
    ) -> Result<()> {
        Err(excluded_guest(ArchKind::X86_64))
    }

    pub(in crate::snapshot) fn mapped_ram(_: &BackendContext) -> Result<Vec<(u64, u64)>> {
        Err(excluded_guest(ArchKind::X86_64))
    }

    pub(in crate::snapshot) fn validate_local_apics(
        _: &BackendContexts,
        _: &[LapicCheckpoint],
    ) -> Result<()> {
        Err(excluded_guest(ArchKind::X86_64))
    }
}
