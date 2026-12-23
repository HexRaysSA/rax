//! Admission of public CPU projections with their complete native producer graph.

use super::{BackendContext, BackendContexts, CpuSnapshots, Snapshot};
use crate::config::{ArchKind, BackendKind, CheckpointConfig};
use rax_core::error::{Error, Result};

#[cfg(feature = "guest-arm")]
pub(super) mod arm64;
mod excluded;
#[cfg(feature = "guest-x86_64")]
pub(super) mod intel;

#[cfg(not(feature = "guest-arm"))]
pub(super) use excluded::arm64;
#[cfg(not(feature = "guest-x86_64"))]
pub(super) use excluded::intel;

pub(super) fn is_native(config: &CheckpointConfig) -> bool {
    config.backend == BackendKind::Hvf
        && matches!(config.arch, ArchKind::Aarch64 | ArchKind::X86_64)
}

pub(super) fn claims_kvm(
    contexts: Option<&BackendContexts>,
    shared: Option<&BackendContext>,
) -> bool {
    let is_kvm = |record: &BackendContext| record.kind == super::KVM_X86_64_CONTEXT;
    shared.is_some_and(is_kvm)
        || contexts.is_some_and(|set| set.entries().iter().flatten().any(is_kvm))
}

fn invalid(message: &str) -> Error {
    Error::Emulator(format!("checkpoint producer graph: {message}"))
}

pub(super) fn validate(
    base: &Snapshot,
    cpus: Option<&CpuSnapshots>,
    contexts: Option<&BackendContexts>,
    shared: Option<&BackendContext>,
) -> Result<()> {
    if claims_kvm(contexts, shared) {
        return validate_kvm(base, cpus, contexts, shared);
    }
    if !is_native(&base.config) {
        if shared.is_some()
            || contexts.is_some_and(|set| {
                set.entries().iter().flatten().any(|record| {
                    matches!(
                        record.kind,
                        super::HVF_AARCH64_CONTEXT | super::HVF_INTEL_CONTEXT
                    )
                })
            })
        {
            return Err(invalid("native records require their native configuration"));
        }
        base.validate_for_restore()?;
        if let Some(cpus) = cpus {
            cpus.validate(base)?;
        }
        return Ok(());
    }

    base.validate_envelope()?;
    if base.config.arch == ArchKind::X86_64 {
        return intel::validate(base, cpus, contexts, shared);
    }
    arm64::validate(base, cpus, contexts, shared)
}

/// Whether a shared KVM record includes the in-kernel interrupt controllers.
pub(super) fn kvm_irqchip(record: &BackendContext) -> Option<bool> {
    if record.kind != super::KVM_X86_64_CONTEXT || !record.data.starts_with(super::KVM_VM_TAG) {
        return None;
    }
    match record.data.get(9)? {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

/// Validate the framing on every host. The destination KVM backend admits its
/// native banks, projections and actual kernel/CPU profile under exclusion.
fn validate_kvm(
    base: &Snapshot,
    cpus: Option<&CpuSnapshots>,
    contexts: Option<&BackendContexts>,
    shared: Option<&BackendContext>,
) -> Result<()> {
    use super::{KVM_CPU_TAG, KVM_X86_64_CONTEXT};
    if base.config.backend != BackendKind::Kvm || base.config.arch != ArchKind::X86_64 {
        return Err(invalid("KVM records require an x86-64 KVM configuration"));
    }
    base.validate_for_restore()?;
    cpus.ok_or_else(|| invalid("native KVM checkpoint requires the CPU set"))?
        .validate_structure(base)?;
    let shared = shared
        .filter(|record| record.kind == KVM_X86_64_CONTEXT)
        .ok_or_else(|| invalid("missing shared KVM record"))?;
    super::vm_context::validate(shared)?;
    if kvm_irqchip(shared).is_none() || shared.data[8] != base.config.vcpus {
        return Err(invalid("KVM VM record header or topology differs"));
    }
    let contexts = contexts.ok_or_else(|| invalid("missing KVM CPU records"))?;
    contexts.validate(base.config.vcpus)?;
    for (id, context) in contexts.entries().iter().enumerate() {
        let record = context
            .as_ref()
            .filter(|record| record.kind == KVM_X86_64_CONTEXT)
            .ok_or_else(|| invalid("missing or mismatched KVM CPU record"))?;
        if record.data.len() <= 9
            || !record.data.starts_with(KVM_CPU_TAG)
            || record.data[8] != id as u8
        {
            return Err(invalid("KVM CPU record header or ID differs"));
        }
    }
    Ok(())
}
