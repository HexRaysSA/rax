//! Capture of the CPU 0 and legacy device record, and the states it excludes.
use super::*;

impl Vmm {
    #[cfg(test)]
    pub(in crate::runtime) fn capture_devices(&self) -> Result<DeviceState> {
        self.with_legacy_device_state(Ok)
    }

    /// Capture the represented legacy device models while retaining their locks.
    fn with_legacy_device_state<T>(
        &self,
        capture: impl FnOnce(DeviceState) -> Result<T>,
    ) -> Result<T> {
        let lock_err =
            |what: &str| Error::Emulator(format!("device {what} lock poisoned during snapshot"));
        let pic = self.pic.lock().map_err(|_| lock_err("pic"))?;
        let pit = self.pit.lock().map_err(|_| lock_err("pit"))?;
        let serial = self.serial.lock().map_err(|_| lock_err("serial"))?;
        let lapics = self
            .local_apics
            .iter()
            .map(|apic| apic.lock().map_err(|_| lock_err("lapic")))
            .collect::<Result<Vec<_>>>()?;
        Self::validate_legacy_lapic_frontier(&lapics)?;
        let lapic = lapics
            .first()
            .ok_or_else(|| Error::InvalidConfig("no local controller".into()))?;
        capture(DeviceState {
            pic: pic.clone(),
            pit: pit.clone(),
            serial: serial.clone(),
            lapic: lapic.checkpoint_registers(),
        })
    }

    pub(super) fn validate_base_snapshot_frontier(&self) -> Result<()> {
        for cpu in &self.vcpus {
            cpu.validate_legacy_checkpoint_frontier()?;
            if cpu.pending_software_port_io()?.is_some() {
                return Err(Error::InvalidConfig(
                    "pending software x86 port I/O requires a complete checkpoint".into(),
                ));
            }
            if cpu.pending_software_mmio_write()?.is_some() {
                return Err(Error::InvalidConfig(
                    "pending software MMIO write requires a complete checkpoint".into(),
                ));
            }
        }
        Ok(())
    }

    pub(super) fn validate_legacy_ipi_frontier(&self) -> Result<()> {
        if self.coordinator.pending_ipi.is_some() {
            return Err(Error::InvalidConfig(
                "pending x86 IPI delivery requires a complete snapshot bundle".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn validate_legacy_lapic_frontier(
        lapics: &[MutexGuard<'_, LocalApic>],
    ) -> Result<()> {
        for (cpu, lapic) in lapics.iter().enumerate() {
            if lapic.has_pending_ipi() {
                return Err(Error::InvalidConfig(format!(
                    "pending x86 IPI on local APIC {cpu} requires a complete snapshot bundle"
                )));
            }
            if lapic.has_pending_eoi() {
                return Err(Error::InvalidConfig(format!(
                    "pending LAPIC EOI on local APIC {cpu} requires a complete snapshot bundle"
                )));
            }
        }
        Ok(())
    }

    /// Capture the represented CPU-0 and legacy-device base checkpoint.
    /// KVM and HVF require a stopped frontier across all managed CPUs.
    /// Use a complete snapshot bundle for in-flight I/O, private state, or a
    /// PL011 with queued input or non-reset control registers.
    pub fn take_snapshot(&self, insn_count: u64) -> Result<Snapshot> {
        if self.pc_powered_off() {
            return Err(Error::InvalidConfig(
                "PC S5 capture requires a complete snapshot bundle".into(),
            ));
        }
        if self
            .riscv_platform()
            .is_some_and(|platform| platform.enabled())
        {
            return Err(Error::InvalidConfig(
                "CLINT capture requires a complete snapshot bundle".into(),
            ));
        }
        self.validate_legacy_ipi_frontier()?;
        self.validate_base_snapshot_clock()?;
        self.validate_base_snapshot_frontier()?;
        #[cfg(feature = "debug")]
        self.debugger.ready()?;
        let _timing = self.timing_context.enter();
        if self.checkpoint_config.storage.has_images() {
            return Err(Error::InvalidConfig(
                "image-backed checkpoint capture requires complete device/media state".to_string(),
            ));
        }
        let vcpu = self
            .vcpus
            .get(0)
            .ok_or_else(|| Error::InvalidConfig("no vcpu available".to_string()))?;

        let capture = || {
            // Hold the endpoint through CPU and RAM capture in the same lock
            // order as a complete bundle.
            let uart = self.lock_pl011_for_capture()?;
            let capture_ram = |cpu_state, emulator_state, devices| {
                self.validate_legacy_checkpoint_cpu(self.backend_kind, &cpu_state)?;
                if uart.as_ref().is_some_and(|uart| !uart.is_reset()) {
                    return Err(Error::InvalidConfig(
                        "live PL011 state requires a complete snapshot bundle".into(),
                    ));
                }
                let memory = self.guest_mem.try_read_all()?;
                Ok((
                    cpu_state,
                    emulator_state,
                    devices,
                    memory,
                    crate::timing::elapsed_nanos(),
                ))
            };
            #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
            if let Some(kvm) = self
                .vm
                .as_any()
                .downcast_ref::<crate::backend::kvm::KvmVm>()
            {
                return self.with_legacy_device_state(|devices| {
                    // Match complete checkpoints: devices, native VM, RAM, CPUs.
                    let boundary = kvm.checkpoint_boundary()?;
                    let bindings = crate::memory::checkpoint::CheckpointBindings::new(
                        self.guest_mem.memory(),
                        Vec::new(),
                    );
                    let _scope = bindings.enter()?;
                    let state = kvm.capture_public_bootstrap_state(&boundary)?;
                    capture_ram(state, Default::default(), devices)
                });
            }
            #[cfg(all(
                feature = "hvf",
                target_os = "macos",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if self.backend_kind == BackendKind::Hvf {
                return self.with_legacy_device_state(|devices| {
                    let boundary = self.vm.checkpoint_boundary()?;
                    let bindings = crate::memory::checkpoint::CheckpointBindings::new(
                        self.guest_mem.memory(),
                        Vec::new(),
                    );
                    let _scope = bindings.enter()?;
                    for peer in self.vcpus.iter().skip(1) {
                        peer.capture_legacy_checkpoint_projection(&boundary, false)?;
                    }
                    let state = vcpu
                        .capture_legacy_checkpoint_projection(&boundary, true)?
                        .ok_or_else(|| Error::Emulator("HVF BSP projection absent".into()))?;
                    capture_ram(state.state, state.emulator, devices)
                });
            }
            let capture_legacy = || {
                let state = vcpu.get_state()?;
                let cpu_private = vcpu.get_emulator_state().unwrap_or_default();
                self.with_legacy_device_state(|devices| capture_ram(state, cpu_private, devices))
            };
            match self.arm_cluster() {
                Some(cluster) => cluster.capture_legacy_with(capture_legacy),
                None => capture_legacy(),
            }
        };
        let (cpu_state, emulator_state, devices, memory, elapsed_nanos) = capture()?;

        Snapshot::new(
            self.checkpoint_config.clone(),
            insn_count,
            elapsed_nanos,
            cpu_state,
            emulator_state,
            devices,
            &memory,
        )
    }

    /// Capture each vCPU's represented public/base-private payload in ID order.
    /// Callers must quiesce independent writers. Additional backend-private and
    /// scheduler state remains outside this represented-state interface.
    pub fn capture_cpu_states(&self) -> Result<Vec<crate::snapshot::CpuSnapshot>> {
        #[cfg(feature = "debug")]
        self.debugger.ready()?;
        let _timing = self.timing_context.enter();
        use crate::snapshot::CpuSnapshot;
        let mut cpus = Vec::new();
        cpus.try_reserve_exact(self.vcpus.len())
            .map_err(|e| Error::Emulator(format!("CPU capture allocation: {e}")))?;
        for vcpu in &self.vcpus {
            cpus.push(CpuSnapshot {
                state: vcpu.get_state()?,
                emulator: vcpu.get_emulator_state().unwrap_or_default(),
            });
        }
        Ok(cpus)
    }
}
