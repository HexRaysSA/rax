//! vCPU interface with a permanent native SDK owner.
//!
//! Only the worker creates, accesses, runs and destroys its native vCPU.
//! Callers may move the front end without moving that ownership.
use super::slice;
use crate::hvf::aarch64::context::Context;
use crate::hvf::aarch64::native::bindings::{HV_REG_PC, hv_vcpu_t, hv_vcpus_exit};
use crate::hvf::aarch64::native::{HvfArm64Core, NativeVmLifetime};
use crate::{CheckpointBoundary, Vm};
use rax_checkpoint::CheckpointPublication;
use rax_contracts::backend_context::{BackendContext, HVF_AARCH64_CONTEXT};
use rax_contracts::{DEFAULT_HOST_SLICE, VCpu, VcpuExit};
use rax_core::sync::{BackendKick, VcpuKick};
use rax_core::timing::TimingContext;
use rax_core::{Error, Result};
use rax_state::snapshot::{CpuSnapshot, CpuState};
use rax_state::x86_64::emulator::EmulatorState;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, mpsc};
use tracing::warn;
use vm_memory::GuestMemoryMmap;

type Operation = Box<dyn FnOnce(&mut HvfArm64Core) + Send + 'static>;
type HostSliceReply = mpsc::Receiver<Result<Option<VcpuExit>>>;

struct Arm64HvfKickBackend {
    hv_vcpu: std::sync::atomic::AtomicU64,
    live: std::sync::atomic::AtomicBool,
}

impl BackendKick for Arm64HvfKickBackend {
    fn kick_backend(&self) {
        if self.live.load(std::sync::atomic::Ordering::Acquire) {
            let mut handle = self.hv_vcpu.load(std::sync::atomic::Ordering::Acquire) as hv_vcpu_t;
            // SAFETY: `handle` is a live ARM64 HVF vCPU handle guarded by `live`.
            unsafe {
                let _ = hv_vcpus_exit(&mut handle, 1);
            }
        }
    }
}

/// ARM64 HVF vCPU whose native handle remains on its creating thread.
pub struct HvfArm64Vcpu {
    id: u32,
    sender: Option<mpsc::Sender<Operation>>,
    worker: Option<std::thread::JoinHandle<()>>,
    lifetime: Arc<NativeVmLifetime>,
    // Collection takes the receiver by value. The mutex preserves Sync for
    // the concrete vCPU type, since a channel receiver alone is not Sync.
    pending_entry: Option<Mutex<HostSliceReply>>,
    kick: Arc<VcpuKick>,
    kick_backend: Arc<Arm64HvfKickBackend>,
}

impl HvfArm64Vcpu {
    pub(in crate::hvf::aarch64::native) fn new(
        id: u32,
        memory: Arc<GuestMemoryMmap>,
        lifetime: Arc<NativeVmLifetime>,
    ) -> Result<Self> {
        let (sender, receiver) = mpsc::channel::<Operation>();
        let frontend_lifetime = lifetime.clone();
        let (ready, created) = mpsc::sync_channel(1);
        let kick_backend = Arc::new(Arm64HvfKickBackend {
            hv_vcpu: std::sync::atomic::AtomicU64::new(0),
            live: std::sync::atomic::AtomicBool::new(false),
        });
        let worker_kick = kick_backend.clone();
        let worker = std::thread::Builder::new()
            .name(format!("rax-hvf-arm64-{id}"))
            .spawn(move || {
                let mut core = match HvfArm64Core::new(id, memory, lifetime) {
                    Ok(core) => core,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                worker_kick
                    .hv_vcpu
                    .store(core.vcpu as u64, std::sync::atomic::Ordering::Release);
                worker_kick
                    .live
                    .store(true, std::sync::atomic::Ordering::Release);
                if ready.send(Ok(())).is_err() {
                    worker_kick
                        .live
                        .store(false, std::sync::atomic::Ordering::Release);
                    return;
                }
                for operation in receiver {
                    operation(&mut core);
                }
                worker_kick
                    .live
                    .store(false, std::sync::atomic::Ordering::Release);
                // Core destruction, including the kick-thread join, runs here.
            })
            .map_err(|error| Error::Emulator(format!("ARM64 HVF owner spawn failed: {error}")))?;
        match created.recv() {
            Ok(Ok(())) => {
                let kick = Arc::new(VcpuKick::new());
                kick.set_backend(Some(kick_backend.clone()));
                Ok(Self {
                    id,
                    sender: Some(sender),
                    worker: Some(worker),
                    lifetime: frontend_lifetime,
                    pending_entry: None,
                    kick,
                    kick_backend,
                })
            }
            result => {
                drop(sender);
                let _ = worker.join();
                match result {
                    Ok(Err(error)) => Err(error),
                    _ => Err(Error::Emulator(
                        "ARM64 HVF owner stopped during creation".into(),
                    )),
                }
            }
        }
    }

    fn request<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut HvfArm64Core) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let _boundary = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("native exclusion lock poisoned".into()))?;
        self.request_stopped(operation)
    }

    fn request_stopped<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut HvfArm64Core) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        self.require_collected_entry()?;
        self.lifetime.ensure_live()?;
        self.receive(self.post_operation(operation)?)
    }

    fn post_operation<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&mut HvfArm64Core) -> Result<T> + Send + 'static,
    ) -> Result<mpsc::Receiver<Result<T>>> {
        let (reply, result) = mpsc::sync_channel(1);
        let sender = self.sender.as_ref().ok_or_else(|| self.owner_stopped())?;
        let timing = TimingContext::current();
        sender
            .send(Box::new(move |core| {
                let _timing = timing.as_ref().map(|clock| clock.enter());
                let _ = reply.send(operation(core));
            }))
            .map_err(|_| self.owner_stopped())?;
        Ok(result)
    }

    fn receive<T>(&self, reply: mpsc::Receiver<Result<T>>) -> Result<T> {
        reply.recv().map_err(|_| self.owner_stopped())?
    }

    fn owner_stopped(&self) -> Error {
        Error::Emulator(format!("ARM64 HVF vCPU {} owner stopped", self.id))
    }

    fn require_collected_entry(&self) -> Result<()> {
        if self.pending_entry.is_some() {
            return Err(Error::InvalidConfig(
                "ARM64 HVF host slice must be collected before using the vCPU".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod timing_tests {
    use super::*;
    use crate::Backend;
    use crate::hvf::aarch64::native::{HvfArm64Backend, HvfArm64Vm};
    use rax_core::timing::{self, ClockMode, TimingContext};
    use vm_memory::GuestAddress;

    #[test]
    #[ignore = "requires physical Apple Silicon and signed Hypervisor executable"]
    fn native_instruction_frontier_advance_wraps_the_sdk_pc_at_64_bits() {
        let backend = HvfArm64Backend::new().unwrap();
        let vm = backend.create_vm().unwrap();
        let native = vm.as_any().downcast_ref::<HvfArm64Vm>().unwrap();
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
        let cpu = HvfArm64Vcpu::new(0, memory, native.lifetime.clone()).unwrap();
        let pc = cpu
            .request(|core| {
                core.write_gpr(HV_REG_PC, u64::MAX - 3)?;
                core.advance_pc(4)?;
                core.read_gpr(HV_REG_PC)
            })
            .unwrap();
        assert_eq!(pc, 0);
    }

    #[test]
    #[ignore = "requires physical Apple Silicon and signed Hypervisor executable"]
    fn native_owner_requests_preserve_nested_caller_clocks_without_leaking_bindings() {
        let backend = HvfArm64Backend::new().unwrap();
        let vm = backend.create_vm().unwrap();
        let native = vm.as_any().downcast_ref::<HvfArm64Vm>().unwrap();
        let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
        let cpu = HvfArm64Vcpu::new(0, memory, native.lifetime.clone()).unwrap();
        let first = Arc::new(TimingContext::with_mode(ClockMode::Retired));
        let second = Arc::new(TimingContext::with_mode(ClockMode::Retired));
        {
            let _first = first.enter();
            cpu.request(|_| {
                timing::record_retirement(3);
                Ok(())
            })
            .unwrap();
            assert_eq!(first.retirement_count(), Some(3));
            assert_eq!(first.elapsed_nanos(), 1);
            {
                let _second = second.enter();
                cpu.request(|_| {
                    timing::record_retirement(2);
                    Ok(())
                })
                .unwrap();
            }
            cpu.request(|_| {
                timing::record_retirement(1);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(
            cpu.request(|_| Ok(timing::retired_counter())).unwrap(),
            None
        );
        assert_eq!(first.retirement_count(), Some(4));
        assert_eq!(second.retirement_count(), Some(2));
    }
}

impl VCpu for HvfArm64Vcpu {
    fn kick_handle(&self) -> Option<Arc<VcpuKick>> {
        Some(self.kick.clone())
    }

    fn start_aarch64_cpu(&mut self, entry: u64, context: u64, pstate: u64) -> Result<()> {
        self.request(move |core| core.start_cpu(entry, context, pstate, false))
    }

    fn start_coordinated_aarch64_cpu(
        &mut self,
        _vm: &dyn Vm,
        entry: u64,
        context: u64,
        pstate: u64,
    ) -> Result<()> {
        self.request(move |core| core.start_cpu(entry, context, pstate, true))
    }
    fn validate_checkpoint_state(
        &self,
        _state: &CpuState,
        _emulator: &EmulatorState,
    ) -> Result<()> {
        Err(Error::InvalidConfig(
            "native checkpoint restore requires the complete CPU/backend/VM graph".into(),
        ))
    }

    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &EmulatorState,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        let (state, emulator, context) = (state.clone(), emulator.clone(), context.cloned());
        self.request(move |core| {
            core.admit_native_context(&state, &emulator, context.as_ref())
                .map(|_| ())
        })
    }

    fn restore_checkpoint_record(
        &mut self,
        boundary: &CheckpointBoundary<'_>,
        state: &CpuState,
        emulator: &EmulatorState,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        boundary.require_owner(self.lifetime.identity())?;
        let (state, emulator, context) = (state.clone(), emulator.clone(), context.cloned());
        self.request_stopped(move |core| {
            let context = core.admit_native_context(&state, &emulator, context.as_ref())?;
            core.apply_native_context(&context)
        })
    }

    fn restore_checkpoint_context(
        &mut self,
        _state: &CpuState,
        _emulator: &EmulatorState,
        _context: Option<&BackendContext>,
    ) -> Result<()> {
        Err(Error::InvalidConfig(
            "native backend context requires coordinated VM restoration".into(),
        ))
    }

    fn finish_checkpoint_restore(
        &mut self,
        boundary: &CheckpointBoundary<'_>,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        boundary.require_owner(self.lifetime.identity())?;
        let context = context.cloned();
        self.request_stopped(move |core| {
            let record = context
                .as_ref()
                .ok_or_else(|| Error::InvalidConfig("native finalization record absent".into()))?;
            let context = Context::decode(&record.data)?;
            core.finish_native_context(&context)
        })
    }

    fn capture_backend_context(&self) -> Result<Option<BackendContext>> {
        self.request(|core| {
            let context = core.capture_native_context()?;
            Ok(Some(BackendContext {
                kind: HVF_AARCH64_CONTEXT,
                data: context.encode()?,
            }))
        })
    }

    fn capture_legacy_checkpoint_projection(
        &self,
        boundary: &CheckpointBoundary<'_>,
        bootstrap: bool,
    ) -> Result<Option<CpuSnapshot>> {
        boundary.require_owner(self.lifetime.identity())?;
        let id = self.id;
        self.request_stopped(move |core| {
            if core.pending_mmio_read.is_some()
                || core.pending_mmio_write.is_some()
                || core.pending_io_reply.is_some()
                || core.io_completion_error.is_some()
            {
                return Err(Error::InvalidConfig(format!(
                    "ARM64 HVF vCPU {id} pending MMIO requires a complete checkpoint"
                )));
            }
            if !bootstrap {
                return Ok(None);
            }
            core._vm.validate_legacy_power_capture()?;
            Ok(Some(CpuSnapshot {
                state: core.get_state()?,
                emulator: Default::default(),
            }))
        })
    }

    fn capture_checkpoint_record(
        &self,
        boundary: &CheckpointBoundary<'_>,
        _scope: Option<&CheckpointPublication<'_>>,
    ) -> Result<(CpuSnapshot, Option<BackendContext>)> {
        boundary.require_owner(self.lifetime.identity())?;
        self.request_stopped(|core| {
            let context = core.capture_native_context()?;
            let public = CpuSnapshot {
                state: CpuState::Aarch64(context.public.clone()),
                emulator: EmulatorState::default(),
            };
            Ok((
                public,
                Some(BackendContext {
                    kind: HVF_AARCH64_CONTEXT,
                    data: context.encode()?,
                }),
            ))
        })
    }

    fn run(&mut self) -> Result<VcpuExit> {
        loop {
            if let Some(exit) = self.run_host_slice(DEFAULT_HOST_SLICE)? {
                return Ok(exit);
            }
        }
    }
    fn supports_host_slices(&self) -> bool {
        true
    }
    fn run_host_slice(&mut self, limit: std::time::Duration) -> Result<Option<VcpuExit>> {
        self.request(move |core| core.run_host_slice(limit))
    }

    fn resume_native_device_io(&mut self) -> Result<Option<VcpuExit>> {
        self.request(|core| {
            if core.power_entry_exit()?.is_some() {
                return Ok(None);
            }
            core.resume_device_io()
        })
    }

    fn post_host_slice(&mut self, limit: std::time::Duration) -> Result<()> {
        self.require_collected_entry()?;
        slice::validate_interval(limit).map_err(|error| Error::InvalidConfig(error.into()))?;
        let _posting = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("native exclusion lock poisoned".into()))?;
        self.lifetime.ensure_live()?;
        let lifetime = self.lifetime.clone();
        let entry = self.post_operation(move |core| {
            let _entry = lifetime
                .quiescence
                .read()
                .map_err(|_| Error::Emulator("native exclusion lock poisoned".into()))?;
            lifetime.ensure_live()?;
            core.run_host_slice(limit)
        })?;
        // Stopped operations also exclude queued and returned-but-uncollected
        // entries. Publish the reservation before releasing the posting guard.
        self.pending_entry = Some(Mutex::new(entry));
        self.lifetime.pending_entries.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn collect_host_slice(&mut self) -> Result<Option<VcpuExit>> {
        let entry = self
            .pending_entry
            .take()
            .ok_or_else(|| Error::InvalidConfig("no ARM64 HVF host slice is in flight".into()))?;
        let receiver = entry
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let result = self.receive(receiver);
        self.lifetime.pending_entries.fetch_sub(1, Ordering::AcqRel);
        result
    }

    fn get_state(&self) -> Result<CpuState> {
        self.request(|core| core.get_state())
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let state = state.clone();
        self.request(move |core| core.set_state(&state))
    }

    fn update_state(&mut self, state: &CpuState) -> Result<()> {
        let state = state.clone();
        // A register overlay retains in-flight I/O. Explicit state replacement
        // uses set_state, whose successful completion cancels the transaction.
        self.request(move |core| {
            if let CpuState::Aarch64(overlay) = &state {
                core.validate_pending_pc_overlay(overlay.regs.pc)?;
            }
            core.restore_native_state(&state)
        })
    }

    fn set_current_pc(&mut self, pc: u64) -> Result<()> {
        self.request(move |core| {
            core.validate_pending_pc_overlay(pc)?;
            core.write_gpr(HV_REG_PC, pc)
        })
    }

    fn wake(&mut self) {
        let _ = self.request(|core| {
            core.shutdown = false;
            core.clear_system_shutdown()?;
            Ok(())
        });
    }

    fn complete_io_in(&mut self, data: &[u8]) {
        // Native scalar MMIO consumes at most eight bytes of the reply.
        let mut reply = [0; 8];
        let length = data.len().min(reply.len());
        reply[..length].copy_from_slice(&data[..length]);
        let _ = self.request(move |core| {
            core.complete_io_in(&reply[..length]);
            Ok(())
        });
    }

    fn io_completion_result(&self) -> Result<()> {
        self.request(|core| {
            if let Some(error) = &core.io_completion_error {
                return Err(match error {
                    Error::Emulator(message) => Error::Emulator(message.clone()),
                    other => Error::Emulator(other.to_string()),
                });
            }
            if core.pending_mmio_read.is_some() {
                Err(Error::Emulator(
                    "native MMIO read awaits a complete reply".into(),
                ))
            } else if let Some(pending) = &core.pending_mmio_write {
                Err(Error::Emulator(if pending.awaits_dispatch() {
                    "native MMIO store awaits successful caller dispatch".into()
                } else {
                    "native MMIO store awaits PC retirement".into()
                }))
            } else {
                Ok(())
            }
        })
    }

    fn complete_io_out(&mut self) -> Result<()> {
        self.request(|core| core.complete_io_out())
    }

    fn inject_interrupt(&mut self, vector: u8) -> Result<bool> {
        self.request(move |core| core.inject_interrupt(vector))
    }

    fn can_inject_interrupt(&self) -> bool {
        false
    }

    fn inject_nmi(&mut self) -> Result<bool> {
        self.request(HvfArm64Core::inject_nmi)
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
        false
    }

    #[cfg(feature = "debug")]
    fn invalidate_code_cache(&mut self, _addr: u64) {}

    fn id(&self) -> u32 {
        self.id
    }
    fn instruction_count(&self) -> u64 {
        0
    }
}

impl Drop for HvfArm64Vcpu {
    fn drop(&mut self) {
        if self.pending_entry.is_some() {
            let _ = self.collect_host_slice();
        }
        let _boundary = self
            .lifetime
            .quiescence
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Disconnect after every preceding owner operation has completed.
        drop(self.sender.take());
        if let Some(worker) = self.worker.take() {
            if worker.join().is_err() {
                self.lifetime
                    .owner_teardown_failed
                    .store(true, Ordering::Release);
                warn!(id = self.id, "ARM64 HVF owner panicked");
            }
        }
        // Successful per-CPU destruction leaves peers usable and releases this
        // logical identity. The final lifetime Arc owns whole-VM destruction.
        match self.lifetime.topology.lock() {
            Ok(mut topology) => {
                topology.created.remove(&self.id);
            }
            Err(_) => {
                self.lifetime
                    .owner_teardown_failed
                    .store(true, Ordering::Release);
                warn!(
                    id = self.id,
                    "ARM64 HVF topology lock poisoned during teardown"
                );
            }
        }
    }
}
