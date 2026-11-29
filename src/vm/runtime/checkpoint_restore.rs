//! Checkpoint target admission and coordinated component publication.
use super::*;
use crate::backend::emulator::riscv::{platform::FREQUENCY_HZ, project_checkpoint_signals};

impl Vmm {
    pub(super) fn validate_legacy_checkpoint_cpu(
        &self,
        source: BackendKind,
        state: &CpuState,
    ) -> Result<()> {
        const CR0_PG: u64 = 1 << 31;
        const CR4_PAE: u64 = 1 << 5;
        const EFER_LMA: u64 = 1 << 10;

        // The hardware can cache pointers that differ from the table in RAM.
        // A native overlay can also retain pointers from the destination CPU.
        let caches_pdptrs = |backend| matches!(backend, BackendKind::Kvm | BackendKind::Hvf);
        if (caches_pdptrs(source) || caches_pdptrs(self.backend_kind))
            && let CpuState::X86_64(cpu) = state
            && cpu.sregs.cr0 & CR0_PG != 0
            && cpu.sregs.cr4 & CR4_PAE != 0
            && cpu.sregs.efer & EFER_LMA == 0
        {
            return Err(Error::InvalidConfig(
                "active native x86 PAE requires a complete checkpoint with cached PDPTRs".into(),
            ));
        }
        Ok(())
    }

    fn validate_snapshot_target(&self, snapshot: &Snapshot) -> Result<()> {
        if let CpuState::X86_64(cpu) = &snapshot.cpu_state {
            let tpr = snapshot.devices.lapic.priority_handle().load();
            if tpr > 255 || cpu.sregs.cr8 > 15 || u64::from(tpr >> 4) != cpu.sregs.cr8 {
                return Err(Error::InvalidConfig(
                    "checkpoint BSP CR8 and local APIC TPR disagree".into(),
                ));
            }
        }
        snapshot.validate_envelope()?;
        if snapshot.config.arch != self.checkpoint_config.arch {
            return Err(Error::InvalidConfig(
                "checkpoint architecture does not match target machine".to_string(),
            ));
        }
        snapshot
            .config
            .validate_aarch32_isa(self.checkpoint_config.aarch32_isa)?;
        if snapshot.memory_size != self.guest_mem.size() {
            return Err(Error::InvalidConfig(
                "checkpoint RAM extent does not match target machine".to_string(),
            ));
        }
        if snapshot.config.vcpus as usize != self.vcpus.len() {
            return Err(Error::InvalidConfig(
                "checkpoint CPU count does not match target machine".to_string(),
            ));
        }
        if snapshot.config.pci_devices != self.checkpoint_config.pci_devices {
            return Err(Error::InvalidConfig(
                "checkpoint PCI topology does not match target machine".to_string(),
            ));
        }
        Ok(())
    }

    /// Restore the represented CPU, device, physical memory and timing owners
    /// together. Independent writers must be quiescent.
    pub fn restore_snapshot_bundle(
        &mut self,
        bundle: &crate::vm::snapshot::SnapshotBundle,
    ) -> Result<()> {
        self.restore_snapshot_bundle_inner(bundle, false)
    }

    pub(super) fn restore_snapshot_bundle_inner(
        &mut self,
        bundle: &crate::vm::snapshot::SnapshotBundle,
        disposable: bool,
    ) -> Result<()> {
        #[cfg(feature = "debug")]
        self.debugger.ready()?;
        let _timing = self.timing_context.enter();
        bundle.validate_complete()?;
        let native_kvm = bundle.has_kvm_context();
        let native_intel = bundle
            .vm_context()
            .is_some_and(|context| context.kind == crate::vm::snapshot::HVF_INTEL_CONTEXT);
        if native_kvm {
            if self.backend_kind != BackendKind::Kvm {
                return Err(Error::InvalidConfig(
                    "KVM checkpoint requires a KVM target".into(),
                ));
            }
        } else {
            self.vm.validate_checkpoint_vm_context(
                &bundle.base().config,
                bundle.vm_context(),
                bundle.backend_contexts(),
            )?;
        }
        let snapshot = bundle.base();
        self.validate_snapshot_target(snapshot)?;
        if bundle.execution().is_none() {
            self.validate_legacy_ipi_frontier()?;
        }
        crate::config::runtime::validate_checkpoint_clock(self.backend_kind, bundle)?;
        if self.timing_context.mode().uses_retirement() && bundle.clock().is_none() {
            return Err(Error::InvalidConfig(
                "retired VM restore requires complete clock state".into(),
            ));
        }
        #[cfg(feature = "debug")]
        if let Some(execution) = bundle.execution() {
            self.validate_debugger_restore_online(execution.online())?;
        }
        let timing_context = &self.timing_context;
        let clock_restore = bundle
            .clock()
            .map(|state| {
                if native_intel {
                    timing_context.prepare_stopped_checkpoint_state(state)
                } else {
                    timing_context.prepare_checkpoint_state(state)
                }
            })
            .transpose()?;
        // Legacy wall bundles rebase only nanoseconds. Retained device epochs
        // still need that incoming base before the final clock publication;
        // diagnostic counters and notifications keep the historical contract.
        let publication_clock = bundle.clock().copied().unwrap_or_else(|| {
            let mut state = timing_context.checkpoint_state();
            state.elapsed_nanos = snapshot.elapsed_nanos;
            state
        });
        if snapshot.config.vcpus > 1 && bundle.cpus().is_none() {
            return Err(Error::InvalidConfig(
                "checkpoint is missing additional CPU state".to_string(),
            ));
        }
        if bundle.pci().is_none()
            && bundle.physical_memory().is_none()
            && bundle.cpus().is_none()
            && bundle.clock().is_none()
            && bundle.execution().is_none()
            && bundle.backend_contexts().is_none()
            && bundle.resources().is_none()
            && bundle.vm_context().is_none()
        {
            return self.restore_snapshot(snapshot);
        }
        for (source, target) in [
            (
                &snapshot.config.storage.nvme,
                &self.checkpoint_config.storage.nvme,
            ),
            (
                &snapshot.config.storage.ahci,
                &self.checkpoint_config.storage.ahci,
            ),
        ] {
            match (source, target) {
                (None, None) => (),
                (Some(s), Some(t)) if s.identity == t.identity && s.mode == t.mode => (),
                _ => {
                    return Err(Error::InvalidConfig(
                        "checkpoint storage binding does not match target machine".to_string(),
                    ));
                }
            }
        }
        match (&self.pci_devices, bundle.pci()) {
            (Some(_), Some(_)) | (None, None) => (),
            _ => {
                return Err(Error::InvalidConfig(
                    "checkpoint PCI component does not match target machine".to_string(),
                ));
            }
        }
        let pc_image = bundle.execution().and_then(|state| state.pc.as_ref());
        match (&self.pc_devices, pc_image) {
            (Some(_), Some(_)) | (None, None) => (),
            (Some(_), None) if bundle.execution().is_none() => (),
            _ => {
                return Err(Error::InvalidConfig(
                    "checkpoint PC component is missing or target binding differs".into(),
                ));
            }
        }
        let mut states = Vec::new();
        let count = bundle.cpus().map_or(1, |c| c.entries().len());
        if count > self.vcpus.len() {
            return Err(Error::InvalidConfig(
                "checkpoint CPU set exceeds target count".to_string(),
            ));
        }
        states
            .try_reserve_exact(count)
            .map_err(|e| Error::Emulator(format!("CPU restore allocation: {e}")))?;
        if let Some(cpus) = bundle.cpus() {
            if cpus.entries().len() != self.vcpus.len() {
                return Err(Error::InvalidConfig(
                    "checkpoint CPU set count does not match target".to_string(),
                ));
            }
            for (index, entry) in cpus.entries().iter().enumerate() {
                let context = bundle
                    .backend_contexts()
                    .and_then(|contexts| contexts.entries()[index].as_ref());
                states.push((&entry.state, &entry.emulator, context));
            }
        } else {
            states.push((&snapshot.cpu_state, &snapshot.emulator_state, None));
        }
        // A saved x86 coordinator resumes execution at the captured frontier.
        // Public CPU records alone do not carry work such as unfinished input.
        let requires_private_contexts = bundle.backend_contexts().is_some()
            || (snapshot.config.arch == ArchKind::X86_64 && bundle.execution().is_some());
        for (vcpu, (state, emulator, context)) in self.vcpus.iter().zip(&states) {
            if !native_kvm {
                // The producer graph and target have already admitted the
                // complete Intel record, which carries the VMCS PDPTE bank.
                if !context
                    .is_some_and(|record| record.kind == crate::vm::snapshot::HVF_INTEL_CONTEXT)
                {
                    self.validate_legacy_checkpoint_cpu(snapshot.config.backend, state)?;
                }
                vcpu.validate_checkpoint_for_machine(&snapshot.config, state, emulator, *context)?;
            }
            if requires_private_contexts
                && context.is_none()
                && let Some(kind) = vcpu.required_private_checkpoint_kind()
            {
                return Err(Error::InvalidConfig(format!(
                    "checkpoint missing private context for vCPU {} (producer {kind})",
                    vcpu.id()
                )));
            }
        }
        if self.checkpoint_config.arch == ArchKind::Aarch64
            && self.checkpoint_config.vcpus > 1
            && self
                .vm
                .as_any()
                .downcast_ref::<crate::backend::emulator::EmulatorVm>()
                .is_some()
            && bundle
                .execution()
                .and_then(|state| state.arm_cluster.as_ref())
                .is_none()
        {
            return Err(Error::InvalidConfig(
                "AArch64 SMP checkpoint requires shared interrupt/power state".into(),
            ));
        }
        let arm_cluster = self
            .vm
            .as_any()
            .downcast_ref::<crate::backend::emulator::EmulatorVm>()
            .and_then(|vm| vm.arm_cluster());
        let mut arm_restore = if let Some(saved) = bundle.execution()
            && let Some(state) = &saved.arm_cluster
        {
            let cluster = arm_cluster.as_ref().ok_or_else(|| {
                Error::InvalidConfig("ARM platform checkpoint requires the software cluster".into())
            })?;
            cluster.validate_checkpoint(state, saved.online())?;
            state.validate_start_targets(self.guest_mem.memory(), |id| {
                states.get(id)?.0.as_aarch64().map(|cpu| &cpu.sregs)
            })?;
            Some(state.clone())
        } else {
            None
        };
        if arm_cluster.is_some()
            && arm_restore.is_none()
            && bundle
                .execution()
                .is_some_and(|state| state.online().first() == Some(&false))
        {
            return Err(Error::InvalidConfig(
                "offline bootstrap CPU requires saved PSCI power state".into(),
            ));
        }
        let resources = match bundle.resources() {
            Some(resources) => resources.prepare()?,
            None => Arc::new(crate::vm::snapshot::PreparedResources::default()),
        };
        let mut referenced = std::collections::BTreeSet::new();
        for (vcpu, (_, _, context)) in self.vcpus.iter().zip(&states) {
            for key in vcpu.checkpoint_resource_references(*context)? {
                resources.resolve(key)?;
                referenced.insert(key);
            }
        }
        if let Some(image) = pc_image {
            image.admit_calendar(
                self.timing_context.mode() == crate::vm::timing::ClockMode::Retired,
            )?;
            for key in image.references()? {
                resources.resolve(key)?;
                referenced.insert(key);
            }
        }
        let mut pc_restore = pc_image
            .map(|image| image.prepare(&resources))
            .transpose()?;
        let native_irqchip = self.vm.uses_native_x86_irqchip();
        let software_pic_inputs = pc_restore
            .as_ref()
            .map(|pc| pc.software_pic_inputs(native_irqchip))
            .transpose()?
            .flatten();
        let rtc_irq_level = pc_restore
            .as_ref()
            .map(|pc| pc.rtc_irq_level(native_irqchip))
            .transpose()?
            .flatten();
        if referenced != resources.keys().collect() {
            return Err(Error::InvalidConfig(
                "checkpoint contains unreferenced resources".into(),
            ));
        }
        let mut replacements = Vec::new();
        replacements
            .try_reserve_exact(states.len())
            .map_err(|e| Error::Emulator(format!("CPU replacement allocation: {e}")))?;
        let riscv_state = bundle
            .execution()
            .and_then(|state| state.riscv_platform.as_ref());
        let riscv_frontier =
            riscv_state.map(|platform| (platform, publication_clock.counter_ticks(FREQUENCY_HZ)));
        for (hart, (vcpu, (state, emulator, context))) in self.vcpus.iter().zip(&states).enumerate()
        {
            let projected;
            let (state, context) = if let Some((platform, ticks)) = riscv_frontier {
                // The original pair has been validated. Rebuild cached inputs
                // from the shared devices before publishing the replacement.
                projected =
                    project_checkpoint_signals(hart, platform.signals_at(hart, ticks)?, *context)?;
                (&projected.0, Some(&projected.1))
            } else {
                (*state, *context)
            };
            let mut replacement =
                vcpu.prepare_checkpoint_replacement(state, emulator, context, &resources)?;
            #[cfg(feature = "debug")]
            if let (Some(controls), Some(candidate)) =
                (vcpu.debugger_controls(), replacement.as_mut())
            {
                // The frontend remains authoritative while guest state moves
                // backward. Bind only offside CPUs; rejection cannot publish a
                // prefix or roll the current controller back to a saved session.
                candidate.bind_debugger_controls(&controls)?;
            }
            replacements.push(replacement);
        }
        let physical = bundle
            .physical_memory()
            .map(|p| {
                p.prepare_with_projection(
                    self.guest_mem.memory(),
                    &snapshot.memory_data,
                    snapshot.memory_size,
                )
            })
            .transpose()?;
        let memory = if physical.is_none() {
            let memory = snapshot.decompress_memory()?;
            self.guest_mem.validate_restore_target(memory.len())?;
            Some(memory)
        } else {
            None
        };
        let pci = bundle.pci().map(|p| p.to_devices()).transpose()?;
        let execution = bundle
            .execution()
            .map(|state| {
                state.validate(snapshot)?;
                let now = crate::host::time::Instant::now();
                let apics = state
                    .local_apics
                    .iter()
                    .map(|apic| {
                        apic.prepare_for_clock(
                            now,
                            timing_context,
                            bundle
                                .clock()
                                .map_or(snapshot.elapsed_nanos, |clock| clock.elapsed_nanos),
                        )
                    })
                    .collect::<Vec<_>>();
                Ok::<_, Error>((
                    coordinator::ExecutionCoordinator {
                        cursor: state.cursor,
                        retired: state.retired,
                        online: state.online.clone(),
                        pending_ipi: state.pending_ipi.clone(),
                    },
                    apics,
                ))
            })
            .transpose()?;
        let riscv_platform = self
            .vm
            .as_any()
            .downcast_ref::<crate::backend::emulator::EmulatorVm>()
            .and_then(|vm| vm.riscv_platform());
        if let Some(platform) = &riscv_platform {
            platform.validate_checkpoint(riscv_state)?;
        } else if riscv_state.is_some() {
            return Err(Error::InvalidConfig(
                "CLINT checkpoint requires the software platform".into(),
            ));
        }
        let mut legacy_arm_shutdown = false;
        if arm_cluster.is_some() {
            for (id, cpu) in replacements.iter_mut().enumerate() {
                let Some(cpu) = cpu else { continue };
                if let Some(state) = &arm_restore
                    && let Some(off) = cpu.checkpoint_powered_off()
                {
                    state.validate_cpu_power(id, off)?;
                }
                legacy_arm_shutdown |= cpu.take_legacy_aarch64_shutdown();
            }
        }
        if let Some(state) = &mut arm_restore {
            state.shutdown |= legacy_arm_shutdown;
        }
        let uart_state = bundle.execution().and_then(|state| state.pl011.clone());
        if uart_state.is_some() && self.pl011.is_none() {
            return Err(Error::InvalidConfig(
                "checkpoint PL011 target binding differs".into(),
            ));
        }
        if let Some(state) = &uart_state {
            state.validate()?;
        }
        let mut devices = snapshot.devices.clone();
        if snapshot.config.backend == BackendKind::Kvm && !native_kvm {
            devices.pit.admit_legacy_native_phase();
        }
        if let Some(pc) = &mut pc_restore {
            // Historical PC records latched port B without driving GATE. Route
            // their saved input at the imported epoch. A matching gate leaves
            // the captured counter's phase intact.
            devices
                .pit
                .set_channel2_gate_at(pc.speaker_gate(), publication_clock.elapsed_nanos);
            if let Some(inputs) = software_pic_inputs {
                devices.pic.restore_irq_input_levels(inputs);
            } else if !native_irqchip {
                // Older PC records can recover only inputs with a known source.
                if let Some(irq) = self.serial_irq.filter(|&pin| pin < 16) {
                    let irq = irq as u8;
                    devices
                        .pic
                        .restore_irq_input_level(irq, pc.irq_input_level(irq));
                }
                for (irq, level) in pc.recover_legacy_i8042_inputs()? {
                    devices.pic.restore_irq_input_level(irq, level);
                }
                if let Some(level) = rtc_irq_level {
                    devices
                        .pic
                        .restore_irq_input_level(crate::devices::rtc::RTC_IRQ, level);
                }
            }
        }
        let lock_err =
            |what: &str| Error::Emulator(format!("device {what} lock poisoned during restore"));
        // UART/PCI -> PC inventory -> shared platform -> legacy -> owned S3C UART/GIC -> RAM.
        let mut uart = self
            .pl011
            .as_ref()
            .map(|uart| uart.lock().map_err(|_| lock_err("PL011")))
            .transpose()?;
        let bindings = crate::vm::memory::checkpoint::CheckpointBindings::new(
            self.guest_mem.memory(),
            replacements
                .iter()
                .flatten()
                .flat_map(|cpu| cpu.checkpoint_owned_gics())
                .collect(),
        )
        .with_s3c_uarts(
            replacements
                .iter()
                .flatten()
                .flat_map(|cpu| cpu.checkpoint_owned_s3c_uarts())
                .collect(),
        );
        // This guard outlives both controller wrappers, which publish their
        // state after the inner closure returns. Releasing it inside the
        // closure would expose RAM/leases before controller publication.
        let mut publication = None;
        let mut legacy_publication = None;
        let mut backend_publication = None;
        let vm = &*self.vm;
        #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
        let projected_kvm = vm.as_any().downcast_ref::<crate::backend::kvm::KvmVm>();
        #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
        let stopped_kvm_projection = projected_kvm.is_some();
        #[cfg(not(all(feature = "kvm", target_os = "linux", target_arch = "x86_64")))]
        let stopped_kvm_projection = false;
        let guest_memory = self.guest_mem.memory();
        let coordinator = &mut self.coordinator;
        let last_snapshot_insn = &mut self.last_snapshot_insn;
        #[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
        let intel_resume_clock = &mut self.intel_resume_clock;
        let restored_snapshot_insn = bundle
            .execution()
            .map_or(snapshot.instruction_count, |state| {
                state.last_snapshot_insn.unwrap_or(state.retired)
            });
        let vcpus = &mut self.vcpus;
        let pic = &self.pic;
        let pit = &self.pit;
        let serial = &self.serial;
        let local_apics = &self.local_apics;
        let commit = || -> Result<()> {
            let pic = pic.lock().map_err(|_| lock_err("pic"))?;
            let pit = pit.lock().map_err(|_| lock_err("pit"))?;
            let serial = serial.lock().map_err(|_| lock_err("serial"))?;
            let mut lapics = Vec::with_capacity(local_apics.len());
            for controller in local_apics {
                lapics.push(controller.lock().map_err(|_| lock_err("lapic"))?);
            }
            if bundle.execution().is_none() {
                Self::validate_legacy_lapic_frontier(&lapics)?;
            }
            legacy_publication = Some((pic, pit, serial, lapics));
            let (pic, pit, serial, lapics) =
                legacy_publication.as_mut().expect("legacy locks installed");
            // Historical/native setters remain fallible and do not promise
            // whole-VM rollback. Run them before the physical freeze: legacy
            // reset may clear a monitor through the ordinary domain API.
            backend_publication = Some(vm.checkpoint_boundary()?);
            let boundary = backend_publication
                .as_ref()
                .expect("backend exclusion installed");
            if bundle.vm_context().is_none() && !stopped_kvm_projection {
                for ((vcpu, (state, emulator, context)), replacement) in
                    vcpus.iter_mut().zip(&states).zip(&replacements)
                {
                    if replacement.is_none() {
                        vcpu.restore_checkpoint_record(boundary, state, emulator, *context)?;
                    }
                }
            }
            publication = Some(bindings.enter_for_restore(Some(&publication_clock))?);
            let scope = publication.as_ref().expect("publication installed");
            if bundle.vm_context().is_some() && replacements.iter().any(Option::is_some) {
                return Err(Error::InvalidConfig(
                    "shared hardware restore cannot replace CPU owners".into(),
                ));
            }
            let mut permits = Vec::with_capacity(replacements.len());
            for cpu in replacements.iter_mut().flatten() {
                permits.push(cpu.prepare_checkpoint_publication(scope)?);
            }
            if bundle.vm_context().is_some() {
                drop(permits);
                backend_transaction::BackendRestore {
                    vm,
                    cpus: vcpus,
                    boundary,
                    publication: scope,
                    memory: guest_memory,
                    bundle,
                    timing: timing_context,
                    disposable,
                    rtc_irq_level,
                    serial_irq: self.serial_irq,
                }
                .commit(physical, memory.as_deref())?;
            } else {
                let publish_ram = || -> Result<()> {
                    if let Some(physical) = physical {
                        physical.commit_in_scope(scope)?;
                    } else if let Some(memory) = memory {
                        scope.write(0, &memory)?;
                    }
                    Ok(())
                };
                #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
                if let Some(kvm) = projected_kvm {
                    kvm.restore_public_cpu_set(
                        boundary,
                        states.iter().map(|(state, _, _)| *state),
                        publish_ram,
                    )?;
                } else {
                    publish_ram()?;
                }
                #[cfg(not(all(feature = "kvm", target_os = "linux", target_arch = "x86_64")))]
                publish_ram()?;
                // RAM invalidates old rights before admitted source rights
                // are installed under the same controller/writer boundary.
                for permit in permits {
                    permit.commit();
                }
            }
            for (vcpu, replacement) in vcpus.iter_mut().zip(replacements) {
                if let Some(replacement) = replacement {
                    *vcpu = replacement;
                } else {
                    vcpu.checkpoint_memory_replaced();
                }
            }
            **pic = devices.pic;
            **pit = devices.pit;
            **serial = devices.serial;
            if let (Some(target), Some(state)) = (&mut uart, uart_state) {
                target.restore_checkpoint(state);
            }
            if let Some((saved, apics)) = execution {
                *coordinator = saved;
                let resume = crate::host::time::Instant::now();
                for (target, mut restored) in lapics.iter_mut().zip(apics) {
                    restored.resume_timer_at(resume);
                    target.replace_state(restored);
                }
            } else {
                lapics[0].replace_state(devices.lapic);
                lapics[0].enable_coordinated_delivery();
                coordinator.retired = snapshot.instruction_count;
            }
            *last_snapshot_insn = restored_snapshot_insn;
            if !native_kvm {
                if let Some(clock) = clock_restore {
                    clock.commit();
                    #[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
                    if native_intel {
                        *intel_resume_clock = Some(publication_clock.elapsed_nanos);
                    }
                } else {
                    timing_context.set_resume_base(snapshot.elapsed_nanos);
                }
            }
            Ok(())
        };
        let commit = || match &riscv_platform {
            Some(platform) => platform.restore_with(riscv_state.cloned(), commit),
            None => commit(),
        };
        let commit = || match (arm_cluster, arm_restore) {
            (Some(cluster), Some(state)) => cluster.restore_with(state, commit),
            (Some(cluster), None) => cluster.restore_legacy_with(legacy_arm_shutdown, commit),
            (None, _) => commit(),
        };
        let commit = || match (&self.pc_devices, pc_restore) {
            (Some(devices), Some(state)) => devices.restore_with(state, commit),
            (Some(devices), None) => {
                commit()?;
                devices.set_powered_off(false);
                Ok(())
            }
            (None, None) => commit(),
            _ => unreachable!("PC target admitted before commit"),
        };
        let result = match (&self.pci_devices, pci) {
            (Some(devices), Some(pci)) => devices.restore_checkpoint_with(pci, commit),
            (None, None) => commit(),
            _ => unreachable!("PCI topology admitted before commit"),
        };
        drop(publication);
        drop(legacy_publication);
        drop(backend_publication);
        result
    }

    /// Restore represented base state after validating input and target admission.
    /// On KVM, stop the managed CPU set while publishing CPU 0, RAM and
    /// legacy devices. Pending native work requires a complete snapshot bundle.
    /// Full SMP/private/platform/PCI closure remains separate.
    pub fn restore_snapshot(&mut self, snapshot: &Snapshot) -> Result<()> {
        self.validate_base_snapshot_clock()?;
        self.validate_base_snapshot_frontier()?;
        self.validate_legacy_ipi_frontier()?;
        #[cfg(feature = "debug")]
        self.debugger.ready()?;
        let _timing = self.timing_context.enter();
        snapshot.validate_for_restore()?;
        if self.checkpoint_config.storage.has_images() || snapshot.config.storage.has_images() {
            return Err(Error::InvalidConfig(
                "image-backed checkpoint restore requires complete device/media state".to_string(),
            ));
        }
        self.validate_snapshot_target(snapshot)?;
        self.validate_legacy_checkpoint_cpu(snapshot.config.backend, &snapshot.cpu_state)?;
        let vcpu = self
            .vcpus
            .first()
            .ok_or_else(|| Error::InvalidConfig("no vcpu available".to_string()))?;
        vcpu.validate_checkpoint_state(&snapshot.cpu_state, &snapshot.emulator_state)?;
        let memory = snapshot.decompress_memory()?;
        self.guest_mem.validate_restore_target(memory.len())?;
        let mut devices = snapshot.devices.clone();
        if snapshot.config.backend == BackendKind::Kvm {
            devices.pit.admit_legacy_native_phase();
        }
        let lock_err =
            |what: &str| Error::Emulator(format!("device {what} lock poisoned during restore"));
        let emulator = self
            .vm
            .as_any()
            .downcast_ref::<crate::backend::emulator::EmulatorVm>();
        let platform = emulator.and_then(|vm| vm.riscv_platform());
        let arm_cluster = emulator.and_then(|vm| vm.arm_cluster());
        let commit = || -> Result<()> {
            let mut pic = self.pic.lock().map_err(|_| lock_err("pic"))?;
            let mut pit = self.pit.lock().map_err(|_| lock_err("pit"))?;
            let mut serial = self.serial.lock().map_err(|_| lock_err("serial"))?;
            let mut lapics = self
                .local_apics
                .iter()
                .map(|apic| apic.lock().map_err(|_| lock_err("lapic")))
                .collect::<Result<Vec<_>>>()?;
            Self::validate_legacy_lapic_frontier(&lapics)?;
            let lapic = lapics
                .first_mut()
                .ok_or_else(|| Error::InvalidConfig("no local controller".into()))?;
            let mut restore = || -> Result<()> {
                let vcpu = &mut self.vcpus[0];
                vcpu.set_state(&snapshot.cpu_state)?;
                vcpu.set_emulator_state(&snapshot.emulator_state)?;
                self.guest_mem.write_all(&memory)
            };
            #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
            let bindings;
            #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
            let _publication = if let Some(kvm) = self
                .vm
                .as_any()
                .downcast_ref::<crate::backend::kvm::KvmVm>()
            {
                let boundary = kvm.checkpoint_boundary()?;
                bindings = crate::vm::memory::checkpoint::CheckpointBindings::new(
                    self.guest_mem.memory(),
                    Vec::new(),
                );
                let scope = bindings.enter()?;
                kvm.restore_public_bootstrap_state(&boundary, &snapshot.cpu_state, || {
                    scope.write(0, &memory)?;
                    Ok(())
                })?;
                Some((scope, boundary))
            } else {
                restore()?;
                None
            };
            #[cfg(not(all(feature = "kvm", target_os = "linux", target_arch = "x86_64")))]
            restore()?;
            for cpu in &mut self.vcpus {
                cpu.checkpoint_memory_replaced();
            }
            *pic = devices.pic;
            *pit = devices.pit;
            *serial = devices.serial;
            lapic.replace_state(devices.lapic);
            lapic.enable_coordinated_delivery();
            self.coordinator.retired = snapshot.instruction_count;
            self.last_snapshot_insn = snapshot.instruction_count;
            crate::vm::timing::set_resume_base(snapshot.elapsed_nanos);
            Ok(())
        };
        let commit = || match arm_cluster {
            Some(cluster) => cluster.restore_legacy_with(false, commit),
            None => commit(),
        };
        match platform {
            Some(platform) => platform.restore_with(None, commit)?,
            None => commit()?,
        }
        if let Some(pc) = &self.pc_devices {
            pc.set_powered_off(false);
        }

        info!(
            insn_count = snapshot.instruction_count,
            summary = %snapshot.summary(),
            "restored checkpoint"
        );

        Ok(())
    }
}
