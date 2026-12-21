//! Admission of public CPU projections with their complete native producer graph.

use super::{BackendContext, BackendContexts, CpuSnapshots, EmulatorState, Snapshot};
use crate::config::{ArchKind, BackendKind, CheckpointConfig};
use crate::error::{Error, Result};
use rax_backend::hvf::aarch64::context::{Context, GlobalContext};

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
        return validate_intel(base, cpus, contexts, shared);
    }
    let cpus = cpus.ok_or_else(|| invalid("native producer requires the complete CPU set"))?;
    cpus.validate_structure(base)?;
    let contexts = contexts.ok_or_else(|| invalid("missing native CPU contexts"))?;
    contexts.validate(base.config.vcpus)?;
    let shared = shared.ok_or_else(|| invalid("missing shared native VM context"))?;
    super::vm_context::validate(shared)?;
    if shared.kind != super::HVF_AARCH64_CONTEXT {
        return Err(invalid("shared context belongs to a different producer"));
    }
    let shared = GlobalContext::decode(&shared.data)?;
    if shared.cpus != base.config.vcpus
        || shared.ram_size != base.memory_size
        || shared.ram_base != crate::machine::arm_virt::AARCH64_RAM_BASE
        || shared.distributor_base != crate::machine::arm_virt::AARCH64_GICD_BASE
        || shared.redistributor_base != crate::machine::arm_virt::AARCH64_GICR_BASE
    {
        return Err(invalid("shared native topology differs from the machine"));
    }
    let encode_emulator = |state: &EmulatorState| {
        crate::codec::serialize_limited(state, 4096)
            .map_err(|error| Error::Emulator(format!("native emulator projection: {error}")))
    };
    let default_emulator = encode_emulator(&EmulatorState::default())?;
    let mut profile = None;
    for (id, (cpu, context)) in cpus.entries().iter().zip(contexts.entries()).enumerate() {
        let context = context
            .as_ref()
            .filter(|record| record.kind == super::HVF_AARCH64_CONTEXT)
            .ok_or_else(|| invalid("missing or mismatched native CPU producer"))?;
        let context = Context::decode(&context.data)?;
        context.admit(id as u32, &context.profile, &cpu.state)?;
        if context.shutdown != shared.power.shutdown {
            return Err(invalid(
                "native CPU terminal state differs from the VM power graph",
            ));
        }
        if profile
            .as_ref()
            .is_some_and(|saved| saved != &context.profile)
        {
            return Err(invalid("native CPU profiles differ within one VM"));
        }
        profile = Some(context.profile);
        if encode_emulator(&cpu.emulator)? != default_emulator {
            return Err(invalid(
                "native CPU contains foreign emulator-private state",
            ));
        }
    }
    // ID_AA64MMFR0_EL1.BigEnd[11:8]: only 1 denotes BE support. A
    // checkpoint must not manufacture an entry mode absent from its profile.
    if shared
        .power
        .pending
        .iter()
        .any(|pending| pending.big_endian)
        && !profile
            .as_ref()
            .and_then(|profile| profile.feature_values.iter().find(|r| r.id == 0xc038))
            .is_some_and(|r| (r.value >> 8) & 15 == 1)
    {
        return Err(invalid(
            "pending big-endian startup requires native BigEnd capability",
        ));
    }
    // SDK compatibility and the opaque GIC image are admitted independently by
    // the actual destination backend before it performs any restore writes.
    Ok(())
}

/// Decode and admit the complete Intel producer before any destination writes.
/// SDK/host compatibility is checked again against the destination owner.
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

fn validate_intel(
    base: &Snapshot,
    cpus: Option<&CpuSnapshots>,
    contexts: Option<&BackendContexts>,
    shared: Option<&BackendContext>,
) -> Result<()> {
    use rax_backend::hvf::x86_64::context::{Context, GlobalContext};
    let cpus =
        cpus.ok_or_else(|| invalid("native Intel producer requires the complete CPU set"))?;
    cpus.validate_structure(base)?;
    let contexts = contexts.ok_or_else(|| invalid("missing native Intel CPU contexts"))?;
    contexts.validate(base.config.vcpus)?;
    let shared = shared
        .filter(|record| record.kind == super::HVF_INTEL_CONTEXT)
        .ok_or_else(|| invalid("missing or mismatched native Intel VM producer"))?;
    super::vm_context::validate(shared)?;
    let shared = GlobalContext::decode(&shared.data)?;
    if shared.cpus != base.config.vcpus || shared.ram_size != base.memory_size {
        return Err(invalid("shared Intel topology differs from the machine"));
    }
    let mut profile = None;
    for (id, (cpu, record)) in cpus.entries().iter().zip(contexts.entries()).enumerate() {
        let record = record
            .as_ref()
            .filter(|record| record.kind == super::HVF_INTEL_CONTEXT)
            .ok_or_else(|| invalid("missing or mismatched native Intel CPU producer"))?;
        let context = Context::decode(&record.data)?;
        context.admit(id as u32, &context.profile, &cpu.state, &cpu.emulator)?;
        if context.anchor != shared.anchor
            || context.clock.epoch != shared.resume_clock
            || profile
                .as_ref()
                .is_some_and(|profile| profile != &context.profile)
        {
            return Err(invalid(
                "native Intel CPU profiles or clock graph differ within one VM",
            ));
        }
        profile = Some(context.profile);
    }
    Ok(())
}
