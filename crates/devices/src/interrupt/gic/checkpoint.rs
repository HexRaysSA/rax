//! Complete represented GIC state, retaining target-owned IRQ line handles.
use super::active_priority::{running_priority, set_priority_bit};
use super::sources::SourceBank;
use super::{CpuInterface, Gic, GicConfig, InterruptConfig};
use rax_core::error::{Error, Result};

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GicCheckpoint {
    config: GicConfig,
    dist_groups: u8,
    spis: Vec<InterruptConfig>,
    cpu_interfaces: Vec<CpuInterface>,
    sources: SourceBank,
    active_priority_registers: Vec<[[u32; 4]; 2]>,
}

/// Frozen distributor/source layout from before APRs became guest-writable.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PreAprGicCheckpoint {
    config: GicConfig,
    dist_groups: u8,
    spis: Vec<InterruptConfig>,
    cpu_interfaces: Vec<CpuInterface>,
    sources: SourceBank,
}

impl PreAprGicCheckpoint {
    pub fn upgrade(self) -> Result<GicCheckpoint> {
        let mut state = GicCheckpoint {
            config: self.config,
            dist_groups: self.dist_groups,
            spis: self.spis,
            cpu_interfaces: self.cpu_interfaces,
            sources: self.sources,
            active_priority_registers: Vec::new(),
        };
        for cpu in &mut state.cpu_interfaces {
            let mut registers = [[0; 4]; 2];
            for (intid, priority) in &cpu.active_priorities {
                let group = cpu.interrupt_group(*intid, &state.spis).ok_or_else(|| {
                    Error::Emulator("legacy GIC active priority has no interrupt binding".into())
                })?;
                set_priority_bit(&mut registers, group, *priority);
            }
            let recorded = cpu.running_priority_register();
            cpu.running_priority = running_priority(&registers);
            if recorded != cpu.running_priority {
                return Err(Error::Emulator(
                    "legacy GIC running priority disagrees with active interrupts".into(),
                ));
            }
            state.active_priority_registers.push(registers);
        }
        state.validate_shape(state.cpu_interfaces.len())?;
        state.update_selection();
        Ok(state)
    }
}

/// Frozen source-bearing layout used by private6405/06 and sharedEXE05/06.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SourceGicCheckpoint {
    config: GicConfig,
    dist_enabled: bool,
    security_enabled: bool,
    are_s: bool,
    are_ns: bool,
    spis: Vec<InterruptConfig>,
    cpu_interfaces: Vec<CpuInterface>,
    sources: SourceBank,
}

impl SourceGicCheckpoint {
    pub fn upgrade(self) -> Result<GicCheckpoint> {
        // The former public readback expanded true to both enables. This is
        // a logical migration; individual historical writes are not recoverable.
        PreAprGicCheckpoint {
            config: self.config,
            dist_groups: if self.dist_enabled { 3 } else { 0 },
            spis: self.spis,
            cpu_interfaces: self.cpu_interfaces,
            sources: self.sources,
        }
        .upgrade()
    }
}

/// Frozen positional GIC layout used before physical source state was retained.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LegacyGicCheckpoint {
    config: GicConfig,
    dist_enabled: bool,
    security_enabled: bool,
    are_s: bool,
    are_ns: bool,
    spis: Vec<InterruptConfig>,
    cpu_interfaces: Vec<CpuInterface>,
}

impl LegacyGicCheckpoint {
    pub fn upgrade(self) -> Result<GicCheckpoint> {
        // For a level input, aggregate pending = physical OR software. Only
        // aggregate false uniquely determines both sources. Edge inputs also
        // require the lost physical input history, even when not pending.
        if self
            .spis
            .iter()
            .chain(
                self.cpu_interfaces
                    .iter()
                    .flat_map(|cpu| &cpu.private_interrupts[super::NUM_SGI..]),
            )
            .any(|config| config.trigger != super::TriggerType::Level || config.state.is_pending())
        {
            return Err(Error::Emulator(
                "legacy GIC pending or edge sources are ambiguous".into(),
            ));
        }
        let sources = SourceBank::new(self.cpu_interfaces.len(), self.spis.len());
        let result = SourceGicCheckpoint {
            config: self.config,
            dist_enabled: self.dist_enabled,
            security_enabled: self.security_enabled,
            are_s: self.are_s,
            are_ns: self.are_ns,
            spis: self.spis,
            cpu_interfaces: self.cpu_interfaces,
            sources,
        };
        result.upgrade()
    }
}

impl GicCheckpoint {
    pub fn spi_level(&self, intid: u32) -> Option<bool> {
        self.sources.spi_level(intid)
    }

    fn update_selection(&mut self) {
        super::forwarding::update_selection(&mut self.cpu_interfaces, &self.spis, self.dist_groups);
    }

    #[cfg(any(test, feature = "checkpoint-test-support"))]
    pub fn pre_apr_for_test(&self) -> PreAprGicCheckpoint {
        PreAprGicCheckpoint {
            config: self.config.clone(),
            dist_groups: self.dist_groups,
            spis: self.spis.clone(),
            cpu_interfaces: self.cpu_interfaces.clone(),
            sources: self.sources.clone(),
        }
    }

    #[cfg(any(test, feature = "checkpoint-test-support"))]
    pub fn legacy_fields_for_test(&self) -> serde_json::Value {
        let mut value = serde_json::to_value(self).unwrap();
        let object = value.as_object_mut().unwrap();
        object.insert("dist_enabled".into(), (self.dist_groups != 0).into());
        object.insert("security_enabled".into(), false.into());
        object.insert("are_s".into(), true.into());
        object.insert("are_ns".into(), true.into());
        value
    }

    pub fn validate_timer_inputs(&self, cpu: usize, levels: (bool, bool)) -> Result<()> {
        self.validate_shape(self.cpu_interfaces.len())?;
        if self.sources.ppi_level(cpu, 27) != Some(levels.0)
            || self.sources.ppi_level(cpu, 30) != Some(levels.1)
        {
            return Err(Error::Emulator(
                "GIC physical timer inputs disagree with last published CPU outputs".into(),
            ));
        }
        Ok(())
    }

    pub fn validate_shape(&self, count: usize) -> Result<()> {
        let invalid =
            || Error::Emulator("GIC checkpoint topology or interrupt state is invalid".into());
        if self.dist_groups & !3 != 0
            || count == 0
            || count != usize::from(self.config.num_cpus)
            || self.cpu_interfaces.len() != count
            || self.active_priority_registers.len() != count
            || self.spis.len() != usize::from(self.config.num_spis)
            || self.spis.len() > 992
            || !self.sources.valid(&self.cpu_interfaces, &self.spis)
        {
            return Err(invalid());
        }
        for (id, cpu) in self.cpu_interfaces.iter().enumerate() {
            if usize::from(cpu.cpu_id) != id
                || cpu.affinity != id as u64
                || cpu.active_priorities.len() > 1024
                || cpu.pending_lpis.len() > 65536
                || cpu.private_interrupts.iter().any(|irq| irq.group > 1)
                || cpu
                    .active_priorities
                    .iter()
                    .any(|(intid, _)| *intid >= 1020)
                || cpu.bpr0 > 7
                || cpu.bpr1 > 7
                || cpu.running_priority != running_priority(&self.active_priority_registers[id])
            {
                return Err(invalid());
            }
        }
        if self.spis.iter().any(|irq| irq.group > 1) {
            return Err(invalid());
        }
        Ok(())
    }
}

impl Gic {
    pub fn checkpoint(&self) -> GicCheckpoint {
        let mut state = GicCheckpoint {
            config: self.config.clone(),
            dist_groups: self.dist_groups,
            spis: self.spis.clone(),
            cpu_interfaces: self.cpu_interfaces.clone(),
            sources: self.sources.clone(),
            active_priority_registers: self
                .cpu_interfaces
                .iter()
                .map(|cpu| cpu.active_priority_registers)
                .collect(),
        };
        state
            .sources
            .reconcile(&mut state.cpu_interfaces, &mut state.spis);
        state.update_selection();
        state
    }

    pub fn validate_checkpoint(&self, state: &GicCheckpoint) -> Result<()> {
        state.validate_shape(self.cpu_interfaces.len())?;
        let a = &state.config;
        let b = &self.config;
        if a.version != b.version
            || a.num_spis != b.num_spis
            || a.dist_base != b.dist_base
            || a.redist_base != b.redist_base
            || a.redist_stride != b.redist_stride
        {
            return Err(Error::Emulator(
                "GIC checkpoint configuration mismatch".into(),
            ));
        }
        Ok(())
    }

    /// The caller validated this state before publication. IRQ mirrors are
    /// recomputed into existing Arcs, so every PE retains its live binding.
    pub fn restore_checkpoint(&mut self, state: GicCheckpoint) {
        self.dist_groups = state.dist_groups;
        self.spis = state.spis;
        self.cpu_interfaces = state.cpu_interfaces;
        self.sources = state.sources;
        for (cpu, registers) in self
            .cpu_interfaces
            .iter_mut()
            .zip(state.active_priority_registers)
        {
            cpu.active_priority_registers = registers;
        }
        self.update_all_cpus();
    }
}
