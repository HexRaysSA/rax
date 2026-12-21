//! Bind the stopped native graph to the ordered public CPU and VM records.
use super::*;
use rax_contracts::backend_context::{
    BackendContext, BackendContexts, KVM_CPU_TAG, KVM_VM_TAG, KVM_X86_64_CONTEXT,
};
use rax_state::snapshot::CpuSnapshot;
use rax_state::x86_64::emulator::EmulatorState;
use serde::de::DeserializeOwned;

const CPU_LIMIT: usize = 16 * 1024 * 1024;
const VM_LIMIT: usize = 64 * 1024;

#[derive(Serialize, Deserialize)]
struct CpuRecord {
    state: cpu::Image,
    deferred: Option<deferred::Image>,
    terminal: Option<super::super::super::io::TerminalImage>,
}

#[derive(Serialize, Deserialize)]
struct VmRecord {
    // The leading option marker selects the target IRQ chip before creation.
    controllers: Option<shared::Image>,
    powered_off: bool,
    clock: clock::Image,
}

pub struct Capture {
    pub cpus: Vec<CpuSnapshot>,
    pub contexts: Vec<Option<BackendContext>>,
    pub priorities: Vec<Option<u8>>,
    pub shared: BackendContext,
}

/// Saved native records with the public state each one must agree with.
pub struct CheckpointRecords<'a> {
    pub vm: &'a BackendContext,
    pub contexts: &'a BackendContexts,
    /// One public projection per CPU in the saved topology.
    pub cpus: &'a [CpuSnapshot],
    /// Task priority from each saved local APIC, in CPU order.
    pub local_apic_priorities: Vec<u32>,
    /// Task priority from the bootstrap CPU's legacy APIC record.
    pub bootstrap_priority: u32,
    /// Output latch levels when the machine has an i8042, one per IRQ line.
    pub i8042_irq_levels: Option<[(u8, bool); 2]>,
}

fn encode<const LIMIT: usize>(
    tag: &[u8; 8],
    identity: u8,
    payload: &impl Serialize,
) -> Result<BackendContext> {
    Ok(BackendContext {
        kind: KVM_X86_64_CONTEXT,
        data: rax_core::codec::serialize_limited(&(tag, identity, payload), LIMIT)
            .map_err(invalid)?,
    })
}

fn decode<T: DeserializeOwned, const LIMIT: usize>(
    record: &BackendContext,
    tag: &[u8; 8],
    identity: u8,
) -> Result<T> {
    if record.kind != KVM_X86_64_CONTEXT
        || record.data.len() > LIMIT
        || !record.data.starts_with(tag)
        || record.data.get(8) != Some(&identity)
    {
        return Err(invalid("checkpoint record type, bound or identity differs"));
    }
    rax_core::codec::deserialize_limited::<T, LIMIT>(&record.data[9..]).map_err(invalid)
}

impl Image {
    pub fn validate_rtc_irq_level(&self, expected: Option<bool>) -> Result<()> {
        if let (Some(chip), Some(expected)) = (&self.shared, expected)
            && chip.rtc_irq_level() != expected
        {
            return Err(invalid("native RTC line differs from Register C"));
        }
        Ok(())
    }

    pub fn validate_serial_irq_level(&self, irq: Option<u32>, asserted: bool) -> Result<()> {
        if let (Some(chip), Some(irq)) = (&self.shared, irq)
            && chip.irq_level(irq) != Some(asserted)
        {
            return Err(invalid(
                "native serial IRQ line differs from the UART source",
            ));
        }
        Ok(())
    }

    /// Compare the output latch levels of the machine's i8042, one per IRQ line.
    pub fn validate_i8042_irq_levels(&self, levels: Option<[(u8, bool); 2]>) -> Result<()> {
        if let (Some(chip), Some(levels)) = (&self.shared, levels) {
            // The userspace GSI shadow is the external wire. A kernel PIC
            // or I/O APIC request can outlive a deasserted edge.
            for (irq, asserted) in levels {
                if chip.irq_level(u32::from(irq)) != Some(asserted) {
                    return Err(invalid(format!(
                        "native i8042 IRQ{irq} line differs from the output latch"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn into_checkpoint_capture(self) -> Result<Capture> {
        let count = self.cpus.len();
        let mut cpus = Vec::with_capacity(count);
        let mut contexts = Vec::with_capacity(count);
        let mut priorities = Vec::with_capacity(count);
        for (id, ((state, deferred), terminal)) in self
            .cpus
            .into_iter()
            .zip(self.deferred)
            .zip(self.terminal)
            .enumerate()
        {
            priorities.push(state.checkpoint_priority(&self.clock)?);
            let (public, emulator) = state.public()?;
            cpus.push(CpuSnapshot {
                state: CpuState::X86_64(public),
                emulator,
            });
            let row = CpuRecord {
                state,
                deferred,
                terminal,
            };
            contexts.push(Some(encode::<CPU_LIMIT>(KVM_CPU_TAG, id as u8, &row)?));
        }
        let shared = VmRecord {
            controllers: self.shared,
            powered_off: self.powered_off,
            clock: self.clock,
        };
        Ok(Capture {
            cpus,
            contexts,
            priorities,
            shared: encode::<VM_LIMIT>(KVM_VM_TAG, count as u8, &shared)?,
        })
    }

    /// Decode saved banks and compare them with the public CPU projections.
    pub fn from_checkpoint_records(records: &CheckpointRecords<'_>) -> Result<Self> {
        let count = u8::try_from(records.cpus.len())
            .map_err(|_| invalid("CPU count exceeds the KVM record"))?;
        if records.contexts.entries().len() != records.cpus.len()
            || records.local_apic_priorities.len() != records.cpus.len()
        {
            return Err(invalid("KVM CPU record count differs from the topology"));
        }
        let shared: VmRecord = decode::<_, VM_LIMIT>(records.vm, KVM_VM_TAG, count)?;
        let mut image = Self {
            version: 4,
            cpus: Vec::with_capacity(usize::from(count)),
            deferred: Vec::with_capacity(usize::from(count)),
            terminal: Vec::with_capacity(usize::from(count)),
            clock: shared.clock,
            powered_off: shared.powered_off,
            shared: shared.controllers,
        };
        image.validate_i8042_irq_levels(records.i8042_irq_levels)?;
        let projection = |state: &CpuState, emulator: &EmulatorState| {
            rax_core::codec::serialize_limited(&(state, emulator), CPU_LIMIT).map_err(invalid)
        };
        for (id, ((record, cpu), apic_priority)) in records
            .contexts
            .entries()
            .iter()
            .zip(records.cpus)
            .zip(&records.local_apic_priorities)
            .enumerate()
        {
            let record = record
                .as_ref()
                .ok_or_else(|| invalid("missing KVM CPU record"))?;
            let row: CpuRecord = decode::<_, CPU_LIMIT>(record, KVM_CPU_TAG, id as u8)?;
            let (state, emulator) = row.state.public()?;
            let priority_differs =
                row.state
                    .checkpoint_priority(&image.clock)?
                    .is_some_and(|priority| {
                        let priority = u32::from(priority);
                        priority != *apic_priority
                            || (id == 0 && priority != records.bootstrap_priority)
                    });
            if row.state.id != id as u32
                || priority_differs
                || projection(&CpuState::X86_64(state), &emulator)?
                    != projection(&cpu.state, &cpu.emulator)?
            {
                return Err(invalid(
                    "KVM CPU record disagrees with its public projection",
                ));
            }
            image.cpus.push(row.state);
            image.deferred.push(row.deferred);
            image.terminal.push(row.terminal);
        }
        Ok(image)
    }

    /// Make the native debug register setter reject one saved CPU record.
    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn break_debug_setter(record: &mut BackendContext, id: u8) {
        let mut row: CpuRecord = decode::<_, CPU_LIMIT>(record, KVM_CPU_TAG, id).unwrap();
        row.state.break_debug_setter();
        *record = encode::<CPU_LIMIT>(KVM_CPU_TAG, id, &row).unwrap();
    }

    /// Leave a live target untouched when materializing SMM would make an
    /// in-place rollback impossible. A new, unpublished VM can be discarded.
    pub fn admit_public_restore(
        &self,
        vm: &KvmVm,
        boundary: &CheckpointBoundary<'_>,
        disposable: bool,
    ) -> Result<()> {
        let handles = vm.checkpoint_cpu_handles(boundary)?;
        let prepare = self.admit_restore_locked(vm, &lock_cpus(vm, &handles)?)?;
        if !disposable && prepare.into_iter().any(|required| required) {
            return Err(invalid(
                "nested SMM requires a new VM for checkpoint restore",
            ));
        }
        Ok(())
    }

    pub fn admit_public_backup(&self, vm: &KvmVm, boundary: &CheckpointBoundary<'_>) -> Result<()> {
        for cpu in &self.cpus {
            cpu.checkpoint_priority(&self.clock)?;
        }
        self.admit_public_restore(vm, boundary, false)
    }
}
