//! Capture CPU, platform, endpoint and RAM state under one writer boundary.
use super::*;
use crate::machine::pc::PcCheckpoint;
use crate::vm::memory::checkpoint::CheckpointBindings;
use crate::vm::snapshot::{ExecutionSnapshot, PhysicalMemorySnapshot, SnapshotBundle};

impl Vmm {
    pub(super) fn lock_pl011_for_capture(&self) -> Result<Option<MutexGuard<'_, Pl011>>> {
        self.pl011
            .as_ref()
            .map(|uart| {
                uart.lock()
                    .map_err(|_| Error::Emulator("PL011 capture lock poisoned".into()))
            })
            .transpose()
    }

    /// Capture a stopped VM. Controlled RAM and endpoint writers are excluded;
    /// external raw aliases and host mapping changes still require coordination.
    pub fn take_snapshot_bundle(&self, insn_count: u64) -> Result<SnapshotBundle> {
        let last_snapshot_insn = self
            .snapshot_config
            .as_ref()
            .map(|_| self.last_snapshot_insn);
        self.capture_snapshot_bundle(insn_count, last_snapshot_insn)
    }

    pub(super) fn capture_snapshot_bundle(
        &self,
        insn_count: u64,
        last_snapshot_insn: Option<u64>,
    ) -> Result<SnapshotBundle> {
        #[cfg(feature = "debug")]
        self.debugger.ready()?;
        // Drain any asynchronous DMA/storage jobs before capturing RAM and device state.
        self.io_pool.flush();
        let _timing = self.timing_context.enter();
        // Software producers may need a stable copy of read-only host media.
        // This stopped-VMM API owns its vCPU vector exclusively with respect to
        // execution. Prepare such input before any UART/device/RAM locks; the
        // producer verifies its source witness again at scoped capture. Native
        // producers return None and retain the existing SDK boundary ordering.
        let mut prepared = Vec::new();
        prepared
            .try_reserve_exact(self.vcpus.len())
            .map_err(|e| Error::Emulator(format!("checkpoint preparation allocation: {e}")))?;
        for cpu in &self.vcpus {
            prepared.push(cpu.prepare_checkpoint_capture()?);
        }
        #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
        let kvm = self
            .vm
            .as_any()
            .downcast_ref::<crate::backend::kvm::KvmVm>();
        let retains_native_io = cfg!(all(
            feature = "kvm",
            target_os = "linux",
            target_arch = "x86_64"
        )) && self.backend_kind == BackendKind::Kvm;
        self.settle_checkpoint_io(retains_native_io)?;
        self.refresh_pc_irq_sources()?;
        // Match dispatch: UART/PCI endpoints, PC inventory, shared platform, legacy devices,
        // owned S3C UARTs and GICs, then physical RAM. No guest callback runs
        // while the physical domain is held.
        let uart = self.lock_pl011_for_capture()?;
        let cluster = self
            .vm
            .as_any()
            .downcast_ref::<crate::backend::emulator::EmulatorVm>()
            .and_then(|vm| vm.arm_cluster());
        let riscv_platform = self
            .vm
            .as_any()
            .downcast_ref::<crate::backend::emulator::EmulatorVm>()
            .and_then(|vm| vm.riscv_platform());
        let bindings = CheckpointBindings::new(
            self.guest_mem.memory(),
            self.vcpus
                .iter()
                .flat_map(|cpu| cpu.checkpoint_owned_gics())
                .collect(),
        )
        .with_s3c_uarts(
            self.vcpus
                .iter()
                .flat_map(|cpu| cpu.checkpoint_owned_s3c_uarts())
                .collect(),
        );
        let capture = |pci| {
            let capture = |pc: Option<PcCheckpoint>, pc_resources: Vec<_>| {
                let capture = |arm_cluster, riscv_platform| {
                    let lock_error =
                        || Error::Emulator("legacy device capture lock poisoned".into());
                    let pic = self.pic.lock().map_err(|_| lock_error())?;
                    let pit = self.pit.lock().map_err(|_| lock_error())?;
                    let serial = self.serial.lock().map_err(|_| lock_error())?;
                    let mut lapics = Vec::with_capacity(self.local_apics.len());
                    for apic in &self.local_apics {
                        lapics.push(apic.lock().map_err(|_| lock_error())?);
                    }
                    let boundary = self.vm.checkpoint_boundary()?;
                    let scope = bindings.enter()?;
                    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
                    let native = kvm
                        .map(|kvm| -> Result<_> {
                            let (banks, sampled_at) = kvm.capture_native_banks_at(&boundary)?;
                            banks.validate_serial_irq_level(
                                self.serial_irq,
                                serial.has_pending_interrupt(),
                            )?;
                            let i8042_levels =
                                pc.as_ref().map(|pc| pc.i8042_irq_levels()).transpose()?;
                            banks.validate_i8042_irq_levels(i8042_levels)?;
                            Ok((banks.into_checkpoint_capture()?, sampled_at))
                        })
                        .transpose()?;
                    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
                    let sampled_at = native.as_ref().and_then(|(_, sampled_at)| *sampled_at);
                    #[cfg(not(all(feature = "kvm", target_os = "linux", target_arch = "x86_64")))]
                    let sampled_at = None;
                    // Keep timer ages and the clock anchor in the same epoch.
                    let now = sampled_at
                        .or_else(|| boundary.host_clock_sample())
                        .unwrap_or_else(crate::host::time::Instant::now);
                    let clock = self.timing_context.checkpoint_state_at(Some(now));
                    let pc = if self.vm.uses_native_x86_irqchip() {
                        pc
                    } else {
                        pc.map(|pc| pc.with_software_pic_inputs(pic.irq_input_levels()))
                    };
                    let execution = ExecutionSnapshot {
                        cursor: self.coordinator.cursor,
                        retired: self.coordinator.retired,
                        last_snapshot_insn,
                        online: self.coordinator.online.clone(),
                        pending_ipi: self.coordinator.pending_ipi.clone(),
                        local_apics: lapics.iter().map(|apic| apic.checkpoint_at(now)).collect(),
                        arm_cluster,
                        riscv_platform,
                        pc,
                        pl011: uart.as_ref().map(|uart| uart.checkpoint()).transpose()?,
                    };
                    if let Some(cluster) = &execution.arm_cluster {
                        for (id, cpu) in self.vcpus.iter().enumerate() {
                            if let Some(off) = cpu.checkpoint_powered_off() {
                                cluster.validate_cpu_power(id, off)?;
                            }
                        }
                    }
                    let mut cpus = Vec::with_capacity(self.vcpus.len());
                    let mut backend_contexts = Vec::with_capacity(self.vcpus.len());
                    let mut resources = pc_resources;
                    let base_lapic = lapics
                        .first()
                        .ok_or_else(|| Error::InvalidConfig("no local controller".into()))?
                        .checkpoint_registers();
                    let mut shared = None;
                    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
                    if let Some((native, _)) = native {
                        for (apic, priority) in execution.local_apics.iter().zip(&native.priorities)
                        {
                            if let Some(priority) = priority {
                                apic.registers.priority_handle().store(u32::from(*priority));
                            }
                        }
                        if let Some(priority) = native.priorities[0] {
                            base_lapic.priority_handle().store(u32::from(priority));
                        }
                        cpus = native.cpus;
                        backend_contexts = native.contexts;
                        shared = Some(native.shared);
                    }
                    if shared.is_none() {
                        use crate::backend::emulator::riscv::{
                            platform::FREQUENCY_HZ, project_checkpoint_signals,
                        };

                        let riscv_frontier = execution
                            .riscv_platform
                            .as_ref()
                            .map(|platform| (platform, clock.counter_ticks(FREQUENCY_HZ)));
                        for (hart, (cpu, prepared)) in self.vcpus.iter().zip(&prepared).enumerate()
                        {
                            let (mut public, mut private, cpu_resources) = cpu
                                .capture_prepared_checkpoint_record(
                                    &boundary,
                                    Some(&scope),
                                    prepared.as_ref(),
                                )?;
                            if let Some((platform, ticks)) = riscv_frontier {
                                let (registers, context) = project_checkpoint_signals(
                                    hart,
                                    platform.signals_at(hart, ticks)?,
                                    private.as_ref(),
                                )?;
                                public.state = registers;
                                private = Some(context);
                            }
                            cpus.push(public);
                            backend_contexts.push(private);
                            resources.extend(cpu_resources);
                        }
                        shared = self.vm.capture_checkpoint_vm_context(&boundary)?;
                    }
                    let first = cpus
                        .first()
                        .ok_or_else(|| Error::InvalidConfig("no vcpu available".into()))?;
                    let devices = DeviceState {
                        pic: pic.clone(),
                        pit: pit.clone(),
                        serial: serial.clone(),
                        lapic: base_lapic,
                    };
                    let (physical, memory_data) = PhysicalMemorySnapshot::capture_with_projection(
                        self.guest_mem.memory(),
                        self.guest_mem.size(),
                    )?;
                    let base = Snapshot {
                        version: 8,
                        config: self.checkpoint_config.clone(),
                        instruction_count: insn_count,
                        elapsed_nanos: clock.elapsed_nanos,
                        cpu_state: first.state.clone(),
                        emulator_state: first.emulator.clone(),
                        devices,
                        memory_size: self.guest_mem.size(),
                        memory_data,
                    };
                    let mut bundle = SnapshotBundle::new(base)
                        .with_checkpoint_records(cpus, backend_contexts, shared)?
                        .with_clock(clock)?;
                    bundle = bundle.with_machine_state(execution, resources)?;
                    if let Some(pci) = pci {
                        bundle = bundle.with_pci(pci)?;
                    }
                    let bundle = bundle.with_physical_memory(physical)?;
                    crate::config::runtime::validate_checkpoint_clock(self.backend_kind, &bundle)?;
                    bundle.validate_riscv_platform_graph()?;
                    Ok(bundle.record_capture_sections())
                };
                let capture = |riscv_platform| match &cluster {
                    Some(cluster) => {
                        cluster.checkpoint_with(|state| capture(Some(state), riscv_platform))
                    }
                    None => capture(None, riscv_platform),
                };
                match &riscv_platform {
                    Some(platform) => platform.checkpoint_with(capture),
                    None => capture(None),
                }
            };
            match &self.pc_devices {
                Some(devices) => {
                    devices.checkpoint_with(|pc, resources| capture(Some(pc), resources))
                }
                None => capture(None, Vec::new()),
            }
        };
        match &self.pci_devices {
            Some(pci) => pci.checkpoint_with(|state| capture(Some(state))),
            None => capture(None),
        }
    }
}
