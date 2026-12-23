//! Admission of checkpoints written by the Intel Hypervisor.framework backend.

use super::invalid;
use crate::snapshot::vm_context;
use crate::snapshot::{BackendContext, BackendContexts, CpuSnapshots, HVF_INTEL_CONTEXT, Snapshot};
use rax_backend::hvf::x86_64::context::{Context, GlobalContext};
use rax_core::error::{Error, Result};
use rax_devices::interrupt::lapic::LapicCheckpoint;

/// Decode and admit the complete Intel producer before any destination writes.
/// SDK/host compatibility is checked again against the destination owner.
pub(super) fn validate(
    base: &Snapshot,
    cpus: Option<&CpuSnapshots>,
    contexts: Option<&BackendContexts>,
    shared: Option<&BackendContext>,
) -> Result<()> {
    let cpus =
        cpus.ok_or_else(|| invalid("native Intel producer requires the complete CPU set"))?;
    cpus.validate_structure(base)?;
    let contexts = contexts.ok_or_else(|| invalid("missing native Intel CPU contexts"))?;
    contexts.validate(base.config.vcpus)?;
    let shared = shared
        .filter(|record| record.kind == HVF_INTEL_CONTEXT)
        .ok_or_else(|| invalid("missing or mismatched native Intel VM producer"))?;
    vm_context::validate(shared)?;
    let shared = GlobalContext::decode(&shared.data)?;
    if shared.cpus != base.config.vcpus || shared.ram_size != base.memory_size {
        return Err(invalid("shared Intel topology differs from the machine"));
    }
    let mut profile = None;
    for (id, (cpu, record)) in cpus.entries().iter().zip(contexts.entries()).enumerate() {
        let record = record
            .as_ref()
            .filter(|record| record.kind == HVF_INTEL_CONTEXT)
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

/// The RAM ranges mapped into the native VM, as (base, size) pairs.
pub(in crate::snapshot) fn mapped_ram(shared: &BackendContext) -> Result<Vec<(u64, u64)>> {
    let shared = GlobalContext::decode(&shared.data)?;
    shared.require_controller_owned_irqs()?;
    Ok(shared.regions)
}

/// Compare each CPU's saved priority and deadline with its local APIC.
pub(in crate::snapshot) fn validate_local_apics(
    contexts: &BackendContexts,
    local_apics: &[LapicCheckpoint],
) -> Result<()> {
    for (context, apic) in contexts.entries().iter().zip(local_apics) {
        let record = context
            .as_ref()
            .ok_or_else(|| Error::InvalidConfig("missing native Intel CPU producer".into()))?;
        let context = Context::decode(&record.data)?;
        if context.tpr != apic.registers.priority_handle().load() {
            return Err(Error::InvalidConfig(
                "native Intel TPR and local APIC priority differ".into(),
            ));
        }
        let timer = apic.registers.deadline_handle().snapshot();
        if context
            .deadline
            .map_or(!timer.is_quiescent(), |saved| saved != timer)
        {
            return Err(Error::InvalidConfig(
                "native Intel deadline and local APIC timer differ".into(),
            ));
        }
    }
    Ok(())
}
