//! Movable public interface; every SDK operation stays on its permanent owner.
use super::intel_owner::{Owner, Pending, StartError};
use super::intel_vm::Lifetime;
use super::*;

struct IntelHvfKickBackend {
    hv_vcpu_id: std::sync::atomic::AtomicU32,
    live: std::sync::atomic::AtomicBool,
}

impl crate::vm::sync::BackendKick for IntelHvfKickBackend {
    fn kick_backend(&self) {
        if self.live.load(std::sync::atomic::Ordering::Acquire) {
            let mut id = self.hv_vcpu_id.load(std::sync::atomic::Ordering::Acquire) as hv_vcpuid_t;
            // SAFETY: `id` is a live Intel HVF vCPU handle guarded by `live`.
            unsafe {
                let _ = hv_vcpu_interrupt(&mut id, 1);
            }
        }
    }
}

pub struct HvfVcpu {
    id: u32,
    owner: Owner<HvfCore>,
    lifetime: Arc<Lifetime>,
    local_apic: Option<Arc<Mutex<crate::devices::lapic::LocalApic>>>,
    pending_entry: Option<Pending<Result<Option<VcpuExit>>>>,
    kick: Arc<crate::vm::sync::VcpuKick>,
    kick_backend: Arc<IntelHvfKickBackend>,
}

impl HvfVcpu {
    pub(super) fn new(
        id: u32,
        memory: Arc<GuestMemoryMmap>,
        cpuid: CpuidConfig,
        lifetime: Arc<Lifetime>,
    ) -> Result<Self> {
        let boundary = lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("Intel HVF exclusion lock poisoned".into()))?;
        lifetime.ready()?;
        let configured = *lifetime
            .configured
            .lock()
            .map_err(|_| Error::Emulator("Intel HVF configuration lock poisoned".into()))?;
        if configured.is_some_and(|(count, _)| id >= u32::from(count)) {
            return Err(Error::InvalidConfig(
                "Intel HVF CPU identity exceeds configured topology".into(),
            ));
        }
        if !lifetime
            .cpus
            .lock()
            .map_err(|_| Error::Emulator("Intel HVF topology lock poisoned".into()))?
            .insert(id)
        {
            return Err(Error::InvalidConfig(format!(
                "Intel HVF CPU {id} already exists"
            )));
        }
        let core_lifetime = lifetime.clone();
        let failure_lifetime = lifetime.clone();
        let kick_backend = Arc::new(IntelHvfKickBackend {
            hv_vcpu_id: std::sync::atomic::AtomicU32::new(0),
            live: std::sync::atomic::AtomicBool::new(false),
        });
        let owner_kick = kick_backend.clone();
        let owner = Owner::spawn(
            format!("rax-hvf-intel-{id}"),
            move || {
                let core = HvfCore::create(id, memory, cpuid, core_lifetime)?;
                owner_kick
                    .hv_vcpu_id
                    .store(core.vcpu_id as u32, std::sync::atomic::Ordering::Release);
                owner_kick
                    .live
                    .store(true, std::sync::atomic::Ordering::Release);
                Ok(core)
            },
            Arc::new(move |error| failure_lifetime.poison(error)),
        );
        match owner {
            Ok(owner) => {
                drop(boundary);
                let kick = Arc::new(crate::vm::sync::VcpuKick::new());
                kick.set_backend(Some(kick_backend.clone()));
                Ok(Self {
                    id,
                    owner,
                    lifetime,
                    local_apic: None,
                    pending_entry: None,
                    kick,
                    kick_backend,
                })
            }
            Err(error) => {
                if lifetime.ready().is_ok() {
                    if let Ok(mut cpus) = lifetime.cpus.lock() {
                        cpus.remove(&id);
                    } else {
                        lifetime.poison("topology lock poisoned after creation failure".into());
                    }
                }
                drop(boundary);
                Err(match error {
                    StartError::Create(error) => error,
                    StartError::Spawn(error) => {
                        Error::Emulator(format!("Intel HVF owner spawn failed: {error}"))
                    }
                    StartError::Owner(error) => Error::Emulator(error),
                })
            }
        }
    }

    fn request<R: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut HvfCore) -> Result<R> + Send + 'static,
    ) -> Result<R> {
        let _boundary = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("Intel HVF exclusion lock poisoned".into()))?;
        self.request_stopped(operation)
    }

    fn request_stopped<R: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut HvfCore) -> Result<R> + Send + 'static,
    ) -> Result<R> {
        self.require_collected_entry()?;
        self.lifetime.ready()?;
        let lifetime = self.lifetime.clone();
        let timing = crate::vm::timing::TimingContext::current();
        self.owner
            .call(move |core| {
                let _timing = timing.as_ref().map(|clock| clock.enter());
                lifetime.ready()?;
                operation(core)
            })
            .map_err(Error::Emulator)?
    }

    fn require_collected_entry(&self) -> Result<()> {
        if self.pending_entry.is_some() {
            return Err(Error::InvalidConfig(
                "Intel HVF host slice must be collected before using the vCPU".into(),
            ));
        }
        Ok(())
    }
}

impl Drop for HvfVcpu {
    fn drop(&mut self) {
        // The queued owner must acquire read exclusion before it can finish.
        if self.pending_entry.is_some() {
            let _ = self.collect_host_slice();
        }
        let _boundary = self
            .lifetime
            .quiescence
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.kick_backend
            .live
            .store(false, std::sync::atomic::Ordering::Release);
        let _ = self.owner.close();
        if self.lifetime.ready().is_ok() {
            if let Ok(mut cpus) = self.lifetime.cpus.lock() {
                cpus.remove(&self.id);
            } else {
                self.lifetime
                    .poison("topology lock poisoned during owner teardown".into());
            }
        }
    }
}

impl VCpu for HvfVcpu {
    fn kick_handle(&self) -> Option<Arc<crate::vm::sync::VcpuKick>> {
        Some(self.kick.clone())
    }

    fn run(&mut self) -> Result<VcpuExit> {
        self.request(HvfCore::run)
    }
    fn supports_host_slices(&self) -> bool {
        true
    }
    fn run_host_slice(&mut self, limit: std::time::Duration) -> Result<Option<VcpuExit>> {
        self.request(move |core| core.run_host_slice(limit))
    }
    fn resume_native_device_io(&mut self) -> Result<Option<VcpuExit>> {
        self.request(|core| {
            core.execution_ready()?;
            core.pending_device_io()
        })
    }
    fn run_coordinated_host_slice(
        &mut self,
        limit: std::time::Duration,
        pending_maskable_irq: bool,
    ) -> Result<Option<VcpuExit>> {
        self.run_coordinated_host_slice_with_events(limit, pending_maskable_irq, false)
    }
    fn run_coordinated_host_slice_with_events(
        &mut self,
        limit: std::time::Duration,
        pending_maskable_irq: bool,
        pending_nmi: bool,
    ) -> Result<Option<VcpuExit>> {
        self.request(move |core| {
            core.run_coordinated_host_slice(limit, pending_maskable_irq, pending_nmi)
        })
    }
    fn post_host_slice(&mut self, limit: std::time::Duration) -> Result<()> {
        self.post_coordinated_host_slice(limit, false, false)
    }
    fn post_coordinated_host_slice(
        &mut self,
        limit: std::time::Duration,
        pending_maskable_irq: bool,
        pending_nmi: bool,
    ) -> Result<()> {
        self.require_collected_entry()?;
        let _posting = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("Intel HVF exclusion lock poisoned".into()))?;
        self.lifetime.ready()?;
        let lifetime = self.lifetime.clone();
        let timing = crate::vm::timing::TimingContext::current();
        let entry = self
            .owner
            .post(move |core| {
                let _entry = lifetime
                    .quiescence
                    .read()
                    .map_err(|_| Error::Emulator("Intel HVF exclusion lock poisoned".into()))?;
                let _timing = timing.as_ref().map(|clock| clock.enter());
                lifetime.ready()?;
                core.run_coordinated_host_slice(limit, pending_maskable_irq, pending_nmi)
            })
            .map_err(Error::Emulator)?;
        // Publish the reservation before releasing posting exclusion. This
        // fences capture even if the owner has yet to start or already ended.
        self.pending_entry = Some(entry);
        self.lifetime.pending_entries.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
    fn collect_host_slice(&mut self) -> Result<Option<VcpuExit>> {
        let entry = self
            .pending_entry
            .take()
            .ok_or_else(|| Error::InvalidConfig("no Intel HVF host slice is in flight".into()))?;
        let result = self.owner.collect(entry);
        self.lifetime.pending_entries.fetch_sub(1, Ordering::AcqRel);
        result.map_err(Error::Emulator)?
    }
    fn poll_vm_clock(&mut self) -> Result<()> {
        let Some(controller) = &self.local_apic else {
            return Ok(());
        };
        // Complete the native request before acquiring the controller lock.
        // A pending restored clock returns its frozen guest TSC here; polling
        // cannot start the first-entry epoch or consume publication delay.
        let now = self.request(|core| core.read_guest_tsc())?;
        controller
            .lock()
            .map_err(|_| Error::Emulator("local APIC deadline lock poisoned".into()))?
            .poll_tsc_deadline(now);
        Ok(())
    }
    fn get_state(&self) -> Result<CpuState> {
        self.request(|core| core.get_state())
    }
    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let state = state.clone();
        self.request(move |core| core.set_state(&state))
    }
    fn deliver_init(&mut self) -> Result<()> {
        self.request(HvfCore::deliver_init_signal)
    }
    fn wake(&mut self) {
        let _ = self.request(|core| {
            core.wake();
            Ok(())
        });
    }
    fn complete_io_in(&mut self, data: &[u8]) {
        // Preserve invalid lengths too: completion diagnostics report the
        // original received length, rather than a truncated channel payload.
        let reply = data.to_vec();
        let _ = self.request(move |core| {
            core.complete_io_in(&reply);
            Ok(())
        });
    }
    fn complete_io_out(&mut self) -> Result<()> {
        self.request(HvfCore::complete_io_out)
    }
    fn io_completion_result(&self) -> Result<()> {
        self.request(|core| core.io_completion_result())
    }
    fn inject_interrupt(&mut self, vector: u8) -> Result<bool> {
        self.request(move |core| core.inject_interrupt(vector))
    }
    fn inject_nmi(&mut self) -> Result<bool> {
        self.request(HvfCore::inject_nmi)
    }
    fn can_inject_interrupt(&self) -> bool {
        self.request(|core| Ok(core.can_inject_interrupt()))
            .unwrap_or(false)
    }
    fn attach_local_apic(&mut self, lapic: Arc<Mutex<crate::devices::lapic::LocalApic>>) {
        // Resolve model identity before native exclusion. Checkpoint capture
        // takes controller locks before its native writer; the owner must never
        // wait for the controller while this request retains a native reader.
        let binding = match lapic.lock() {
            Ok(controller) => Ok((controller.priority_handle(), controller.deadline_handle())),
            Err(_) => Err("attached local APIC lock poisoned".to_owned()),
        };
        let attached = self.request(move |core| {
            match binding {
                Ok((priority, deadline)) => {
                    core.priority.rebind(priority);
                    core.deadline = deadline;
                }
                Err(error) => {
                    core.priority.poison(error);
                }
            }
            Ok(())
        });
        if attached.is_ok() {
            self.local_apic = Some(lapic);
        }
    }
    fn is_bootstrap_processor(&self) -> Result<bool> {
        self.request(|core| core.is_bootstrap_processor())
    }
    fn id(&self) -> u32 {
        self.id
    }
    fn instruction_count(&self) -> u64 {
        0
    }
    #[cfg(feature = "debug")]
    fn set_single_step(&mut self, enabled: bool) {
        let _ = self.request(move |core| {
            core.set_single_step(enabled);
            Ok(())
        });
    }
    #[cfg(feature = "debug")]
    fn is_single_step(&self) -> bool {
        self.request(|core| Ok(core.is_single_step()))
            .unwrap_or(false)
    }
    #[cfg(feature = "debug")]
    fn debug_address_space(&self) -> Result<crate::vm::vcpu::DebugAddressSpace> {
        self.request(|core| core.debug_address_space())
    }
    #[cfg(feature = "debug")]
    fn debug_memory_changed(&mut self, _pages: &[u64]) -> Result<()> {
        // The SDK invalidates the entire TLB; there is no per-page selector.
        self.request(|core| core.debug_memory_changed(&[]))
    }
    #[cfg(feature = "debug")]
    fn invalidate_code_cache(&mut self, address: u64) {
        let _ = self.request(move |core| {
            core.invalidate_code_cache(address);
            Ok(())
        });
    }

    fn get_emulator_state(&self) -> Option<crate::vm::snapshot::EmulatorState> {
        self.request(|core| core.native_emulator_state()).ok()
    }
    fn set_emulator_state(&mut self, state: &crate::vm::snapshot::EmulatorState) -> Result<()> {
        let state = state.clone();
        self.request(move |core| core.set_native_emulator_state(&state))
    }
    fn validate_checkpoint_state(
        &self,
        _state: &CpuState,
        _emulator: &crate::vm::snapshot::EmulatorState,
    ) -> Result<()> {
        Err(Error::InvalidConfig(
            "native Intel checkpoint restore requires its complete backend record".into(),
        ))
    }
    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        let (state, emulator, context) = (state.clone(), emulator.clone(), context.cloned());
        self.request(move |core| {
            core.admit_native(&state, &emulator, context.as_ref())
                .map(|_| ())
        })
    }
    fn capture_backend_context(&self) -> Result<Option<crate::vm::snapshot::BackendContext>> {
        self.request(|core| core.capture_native_record(None).map(|(_, private)| private))
    }
    fn capture_legacy_checkpoint_projection(
        &self,
        boundary: &crate::backend::CheckpointBoundary<'_>,
        bootstrap: bool,
    ) -> Result<Option<crate::vm::snapshot::CpuSnapshot>> {
        boundary.require_owner(self.lifetime.identity())?;
        let id = self.id;
        self.request_stopped(move |core| {
            core.io_ready().map_err(|error| {
                Error::InvalidConfig(format!(
                    "Intel HVF vCPU {id} cannot publish a legacy checkpoint: {error}"
                ))
            })?;
            if !bootstrap {
                return Ok(None);
            }
            Ok(Some(crate::vm::snapshot::CpuSnapshot {
                state: core.get_state()?,
                emulator: core.native_emulator_state()?,
            }))
        })
    }
    fn capture_checkpoint_record(
        &self,
        boundary: &crate::backend::CheckpointBoundary<'_>,
        _scope: Option<&crate::vm::memory::checkpoint::CheckpointPublication<'_>>,
    ) -> Result<(
        crate::vm::snapshot::CpuSnapshot,
        Option<crate::vm::snapshot::BackendContext>,
    )> {
        let anchor = self.lifetime.capture_anchor(boundary)?;
        self.request_stopped(move |core| core.capture_native_record(Some(anchor)))
    }
    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        let (state, emulator, context) = (state.clone(), emulator.clone(), context.cloned());
        self.request(move |core| {
            let context = core.admit_native(&state, &emulator, context.as_ref())?;
            core.restore_native_raw(&context)
        })
    }
    fn restore_checkpoint_record(
        &mut self,
        boundary: &crate::backend::CheckpointBoundary<'_>,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        boundary.require_owner(self.lifetime.identity())?;
        let (state, emulator, context) = (state.clone(), emulator.clone(), context.cloned());
        self.request_stopped(move |core| {
            let context = core.admit_native(&state, &emulator, context.as_ref())?;
            core.apply_native(
                &context,
                true,
                super::intel_checkpoint::ClockPublication::RebaseVm,
            )
        })
    }
    fn rollback_checkpoint_record(
        &mut self,
        boundary: &crate::backend::CheckpointBoundary<'_>,
        state: &CpuState,
        emulator: &crate::vm::snapshot::EmulatorState,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        boundary.require_owner(self.lifetime.identity())?;
        let (state, emulator, context) = (state.clone(), emulator.clone(), context.cloned());
        self.request_stopped(move |core| {
            let context = core.admit_native(&state, &emulator, context.as_ref())?;
            core.apply_native(
                &context,
                false,
                super::intel_checkpoint::ClockPublication::Rollback,
            )
        })
    }
    fn finish_checkpoint_restore(
        &mut self,
        boundary: &crate::backend::CheckpointBoundary<'_>,
        context: Option<&crate::vm::snapshot::BackendContext>,
    ) -> Result<()> {
        boundary.require_owner(self.lifetime.identity())?;
        let context = context.cloned();
        self.request_stopped(move |core| {
            let record = context
                .as_ref()
                .filter(|record| record.kind == crate::vm::snapshot::HVF_INTEL_CONTEXT)
                .ok_or_else(|| {
                    Error::InvalidConfig("native Intel finalization record absent".into())
                })?;
            let context = crate::backend::intel_hvf_context::Context::decode(&record.data)?;
            core.finish_native(&context)
        })
    }
}
