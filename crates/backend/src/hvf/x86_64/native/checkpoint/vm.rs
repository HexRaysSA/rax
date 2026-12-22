//! Shared Intel checkpoint state, matched to the registered RAM and CPU graph.
use crate::CheckpointBoundary;
use crate::hvf::x86_64::context::{Context, GlobalContext};
use crate::hvf::x86_64::native::HvfVm;
use crate::hvf::x86_64::native::memory::registration;
use crate::hvf::x86_64::native::vm::Lifetime;
use rax_config::CheckpointConfig;
use rax_config::kinds::{ArchKind, BackendKind};
use rax_contracts::backend_context::{BackendContext, BackendContexts, HVF_INTEL_CONTEXT};
use rax_core::{Error, Result};
use std::sync::atomic::Ordering;

impl HvfVm {
    /// Start the shared TSC epoch and device wall clock before the first VMM
    /// turn. A halted guest can then reach its timer deadline without entry.
    pub fn resume_managed_checkpoint_clock(
        &self,
        timing: &rax_core::timing::TimingContext,
        saved_nanos: u64,
    ) -> Result<()> {
        let boundary = self.lifetime.stopped()?;
        let anchor = self.lifetime.capture_anchor(&boundary)?;
        let instant = boundary
            .host_clock_sample()
            .ok_or_else(|| Error::InvalidConfig("native Intel host clock sample absent".into()))?;
        let mut epoch = self
            .lifetime
            .resume_clock
            .lock()
            .map_err(|_| Error::Emulator("native clock epoch lock poisoned".into()))?;
        if epoch.is_some() || !timing.resume_wall_at_phase(instant, saved_nanos) {
            return Err(Error::Emulator(
                "native Intel checkpoint clock phase changed before the first turn".into(),
            ));
        }
        *epoch = Some(anchor);
        Ok(())
    }
}

impl Lifetime {
    fn topology(&self) -> Result<u8> {
        let cpus = self
            .cpus
            .lock()
            .map_err(|_| Error::Emulator("native Intel topology lock poisoned".into()))?;
        let count = u8::try_from(cpus.len()).map_err(|_| {
            Error::InvalidConfig("native CPU count exceeds checkpoint format".into())
        })?;
        let configured = self
            .configured
            .lock()
            .map_err(|_| Error::Emulator("native Intel configuration lock poisoned".into()))?;
        if count == 0
            || cpus.iter().copied().ne(0..u32::from(count))
            || configured.is_some_and(|(expected, _)| expected != count)
        {
            return Err(Error::InvalidConfig(
                "native Intel CPU graph is incomplete".into(),
            ));
        }
        Ok(count)
    }
    pub(in crate::hvf::x86_64::native) fn capture_shared(
        &self,
        boundary: &CheckpointBoundary<'_>,
    ) -> Result<BackendContext> {
        let anchor = self.capture_anchor(boundary)?;
        self.ready()?;
        let cpus = self.topology()?;
        let (ram_size, regions, fixed_holes) = registration::checkpoint_shape(&self.memory_layout)?;
        self.software_ioapic.require_bound()?;
        let context = GlobalContext {
            configured_topology: self
                .configured
                .lock()
                .map_err(|_| Error::Emulator("native Intel configuration lock poisoned".into()))?
                .is_some()
                && !self.legacy_topology.load(Ordering::Acquire),
            cpus,
            ram_size,
            regions,
            fixed_holes,
            pending_irqs: Vec::new(),
            resume_clock: *self
                .resume_clock
                .lock()
                .map_err(|_| Error::Emulator("native clock epoch lock poisoned".into()))?,
            anchor,
        };
        Ok(BackendContext {
            kind: HVF_INTEL_CONTEXT,
            data: context.encode()?,
        })
    }

    fn admit_shared(&self, record: Option<&BackendContext>) -> Result<GlobalContext> {
        let record = record
            .filter(|record| record.kind == HVF_INTEL_CONTEXT)
            .ok_or_else(|| {
                Error::InvalidConfig("native Intel checkpoint requires its shared VM record".into())
            })?;
        let context = GlobalContext::decode(&record.data)?;
        context.require_controller_owned_irqs()?;
        self.software_ioapic.require_bound()?;
        let (ram_size, regions, fixed_holes) = registration::checkpoint_shape(&self.memory_layout)?;
        if context.cpus != self.topology()?
            || context.configured_topology
                && self
                    .configured
                    .lock()
                    .map_err(|_| {
                        Error::Emulator("native Intel configuration lock poisoned".into())
                    })?
                    .is_none()
            || context.ram_size != ram_size
            || context.regions != regions
            || context.fixed_holes != fixed_holes
        {
            return Err(Error::InvalidConfig(
                "native Intel VM topology or RAM/MMIO association differs".into(),
            ));
        }
        Ok(context)
    }
    pub(in crate::hvf::x86_64::native) fn validate_shared(
        &self,
        config: &CheckpointConfig,
        record: Option<&BackendContext>,
        cpus: Option<&BackendContexts>,
    ) -> Result<()> {
        self.ready()?;
        if config.backend != BackendKind::Hvf || config.arch != ArchKind::X86_64 {
            return Err(Error::InvalidConfig(
                "native Intel context has a foreign configuration".into(),
            ));
        }
        let context = self.admit_shared(record)?;
        if config.vcpus != context.cpus || config.memory_bytes != context.ram_size {
            return Err(Error::InvalidConfig(
                "native Intel declared topology differs".into(),
            ));
        }
        let cpus =
            cpus.ok_or_else(|| Error::InvalidConfig("missing native Intel CPU records".into()))?;
        if cpus.entries().len() != usize::from(context.cpus) {
            return Err(Error::InvalidConfig(
                "native Intel CPU record count differs".into(),
            ));
        }
        let mut profile = None;
        for (id, record) in cpus.entries().iter().enumerate() {
            let record = record
                .as_ref()
                .filter(|record| record.kind == HVF_INTEL_CONTEXT)
                .ok_or_else(|| Error::InvalidConfig("missing native Intel CPU producer".into()))?;
            let cpu = Context::decode(&record.data)?;
            if cpu.id != id as u32
                || cpu.anchor != context.anchor
                || cpu.clock.epoch != context.resume_clock
                || profile
                    .as_ref()
                    .is_some_and(|profile| profile != &cpu.profile)
            {
                return Err(Error::InvalidConfig(
                    "native Intel CPU identity, profile or clock graph differs".into(),
                ));
            }
            profile = Some(cpu.profile);
        }
        Ok(())
    }
    pub(in crate::hvf::x86_64::native) fn restore_shared(
        &self,
        boundary: &CheckpointBoundary<'_>,
        record: Option<&BackendContext>,
        rollback: bool,
    ) -> Result<()> {
        boundary.require_owner(self.identity())?;
        self.ready()?;
        let context = self.admit_shared(record)?;
        let mut clock = self
            .resume_clock
            .lock()
            .map_err(|_| Error::Emulator("native clock epoch lock poisoned".into()))?;
        *clock = if rollback { context.resume_clock } else { None };
        self.legacy_topology
            .store(!context.configured_topology, Ordering::Release);
        Ok(())
    }
}
