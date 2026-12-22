//! Apple Hypervisor.framework ARM64 backend implementation.
//!
//! This backend uses Apple's Hypervisor.framework to provide hardware-accelerated
//! virtualization for AArch64 guests on Apple Silicon Macs.
//!
//! Note: This is only compiled on aarch64 macOS targets.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use tracing::{debug, info, warn};
use vm_memory::GuestMemoryMmap;

use super::context::{PendingWrite, Profile};
use super::power::Power;
use crate::hvf::common::status;
use crate::{Backend, CheckpointBoundary, Vm};
use rax_config::CheckpointConfig;
use rax_config::kinds::{ArchKind, BackendKind};
use rax_contracts::backend_context::{BackendContext, BackendContexts};
use rax_contracts::{CpuPowerRequest, VCpu};
use rax_core::{Error, Result};
use rax_isa_arm::aarch64::AArch64Cpu;
use rax_platform::arm_virt::{AARCH64_GICD_BASE, AARCH64_GICR_BASE};
use rax_state::snapshot::CpuState;

use bindings::*;
use execution::slice;
use memory::{mmio::PendingMmioRead, registration::RegisteredMemory};

mod bindings;
mod checkpoint;
mod execution;
mod memory;
mod registers;
mod vtimer_clock;
pub use execution::worker::HvfArm64Vcpu;

/// ARM64 HVF backend.
pub struct HvfArm64Backend;

impl HvfArm64Backend {
    pub fn new() -> Result<Self> {
        // Check if ARM64 HVF is available
        if let Err(msg) = hv_arm64_check_available() {
            return Err(Error::InvalidConfig(msg.to_string()));
        }

        info!("ARM64 HVF backend initialized for Apple Silicon");
        Ok(HvfArm64Backend)
    }
}

impl Backend for HvfArm64Backend {
    fn name(&self) -> &'static str {
        "hvf-arm64"
    }

    fn create_vm(&self) -> Result<Box<dyn Vm>> {
        // Create VM (NULL config for default settings)
        let ret = unsafe { hv_vm_create(ptr::null()) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to create ARM64 VM: {}",
                hv_error_string(ret)
            )));
        }

        // Create the in-kernel GICv3 before any vCPU exists. Linux requires an
        // interrupt controller; HVF's in-kernel GIC handles the distributor and
        // redistributor MMIO plus the ICC system registers, and wires the
        // virtual timer to PPI 27.
        let gic_config = OwnedHypervisorObject(unsafe { hv_gic_config_create() });
        if gic_config.0.is_null() {
            unsafe { hv_vm_destroy() };
            return Err(Error::Emulator(
                "hv_gic_config_create failed (requires macOS 15+)".to_string(),
            ));
        }
        let ret = unsafe { hv_gic_config_set_distributor_base(gic_config.0, AARCH64_GICD_BASE) };
        if ret != HV_SUCCESS {
            unsafe { hv_vm_destroy() };
            return Err(Error::Emulator(format!(
                "hv_gic_config_set_distributor_base({:#x}) failed: {}",
                AARCH64_GICD_BASE,
                hv_error_string(ret)
            )));
        }
        let ret = unsafe { hv_gic_config_set_redistributor_base(gic_config.0, AARCH64_GICR_BASE) };
        if ret != HV_SUCCESS {
            unsafe { hv_vm_destroy() };
            return Err(Error::Emulator(format!(
                "hv_gic_config_set_redistributor_base({:#x}) failed: {}",
                AARCH64_GICR_BASE,
                hv_error_string(ret)
            )));
        }
        let ret = unsafe { hv_gic_create(gic_config.0) };
        if ret != HV_SUCCESS {
            unsafe { hv_vm_destroy() };
            return Err(Error::Emulator(format!(
                "Failed to create in-kernel GICv3: {}",
                hv_error_string(ret)
            )));
        }

        let (mut dist_size, mut redist_size) = (0usize, 0usize);
        unsafe {
            hv_gic_get_distributor_size(&mut dist_size);
            hv_gic_get_redistributor_region_size(&mut redist_size);
        }
        info!(
            gicd_base = format!("{:#x}", AARCH64_GICD_BASE),
            gicr_base = format!("{:#x}", AARCH64_GICR_BASE),
            dist_size = format!("{:#x}", dist_size),
            redist_region_size = format!("{:#x}", redist_size),
            "Created ARM64 HVF VM with in-kernel GICv3"
        );

        Ok(Box::new(HvfArm64Vm {
            lifetime: Arc::new(NativeVmLifetime {
                mapping: Mutex::new(None),
                quiescence: RwLock::new(()),
                pending_entries: AtomicUsize::new(0),
                topology: Mutex::new(NativeTopology::default()),
                irq_levels: Mutex::new(BTreeMap::new()),
                power: Mutex::new(None),
                vtimer_clock: Mutex::new(vtimer_clock::VtimerClock::default()),
                standalone_shutdown: AtomicBool::new(false),
                owner_teardown_failed: AtomicBool::new(false),
                entered: AtomicBool::new(false),
                restore_failed: AtomicBool::new(false),
                cancellation: Arc::new(slice::Cancellation::default()),
                #[cfg(any(test, feature = "test-instrumentation"))]
                test_gpr_failures: Mutex::new(BTreeMap::new()),
                #[cfg(any(test, feature = "test-instrumentation"))]
                test_gpr_after_failures: Mutex::new(BTreeMap::new()),
                #[cfg(any(test, feature = "test-instrumentation"))]
                test_kick_spawn_failure: AtomicBool::new(false),
            }),
        }))
    }
}

/// ARM64 HVF VM instance.
pub struct HvfArm64Vm {
    /// The VM outlives every native vCPU owner.
    lifetime: Arc<NativeVmLifetime>,
}

struct NativeVmLifetime {
    mapping: Mutex<Option<RegisteredMemory>>,
    quiescence: RwLock<()>,
    pending_entries: AtomicUsize,
    topology: Mutex<NativeTopology>,
    irq_levels: Mutex<BTreeMap<u32, bool>>,
    power: Mutex<Option<Power>>,
    vtimer_clock: Mutex<vtimer_clock::VtimerClock>,
    // SYSTEM_OFF is VM-wide even when an embedder does not configure PSCI topology.
    standalone_shutdown: AtomicBool,
    owner_teardown_failed: AtomicBool,
    entered: AtomicBool,
    restore_failed: AtomicBool,
    cancellation: Arc<slice::Cancellation>,
    #[cfg(any(test, feature = "test-instrumentation"))]
    test_gpr_failures: Mutex<BTreeMap<u32, (u32, u32)>>,
    #[cfg(any(test, feature = "test-instrumentation"))]
    test_gpr_after_failures: Mutex<BTreeMap<u32, (u32, u32)>>,
    #[cfg(any(test, feature = "test-instrumentation"))]
    test_kick_spawn_failure: AtomicBool,
}
#[derive(Default)]
struct NativeTopology {
    configured: Option<(u8, u64)>,
    created: BTreeSet<u32>,
}
struct OwnedHypervisorObject(*mut std::ffi::c_void);
impl Drop for OwnedHypervisorObject {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: SDK create returned one owned OS object reference.
            unsafe { os_release(self.0) };
        }
    }
}

impl HvfArm64Vm {
    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn fail_next_kick_spawn(&self) {
        self.lifetime
            .test_kick_spawn_failure
            .store(true, Ordering::Release);
    }

    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn fail_next_gpr_writes(&self, id: u32, reg: u32, count: u32) {
        self.lifetime
            .test_gpr_failures
            .lock()
            .unwrap()
            .insert(id, (reg, count));
    }
    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn fail_next_gpr_writes_after_mutation(&self, id: u32, reg: u32, count: u32) {
        self.lifetime
            .test_gpr_after_failures
            .lock()
            .unwrap()
            .insert(id, (reg, count));
    }
}

impl Vm for HvfArm64Vm {
    fn checkpoint_boundary(&self) -> Result<CheckpointBoundary<'_>> {
        self.lifetime.stopped()
    }

    fn capture_checkpoint_vm_context(
        &self,
        boundary: &CheckpointBoundary<'_>,
    ) -> Result<Option<BackendContext>> {
        self.lifetime.capture_shared(boundary).map(Some)
    }

    fn validate_checkpoint_vm_context(
        &self,
        config: &CheckpointConfig,
        context: Option<&BackendContext>,
        _cpus: Option<&BackendContexts>,
    ) -> Result<()> {
        if config.backend != BackendKind::Hvf || config.arch != ArchKind::Aarch64 {
            return Err(Error::InvalidConfig(
                "native target requires its native checkpoint producer".into(),
            ));
        }
        let shared = self.lifetime.admit_shared(context)?;
        if shared.cpus != config.vcpus || shared.ram_size != config.memory_bytes {
            return Err(Error::InvalidConfig(
                "native checkpoint configuration differs from shared state".into(),
            ));
        }
        Ok(())
    }

    fn restore_checkpoint_vm_context(
        &self,
        boundary: &CheckpointBoundary<'_>,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        self.lifetime.restore_shared(boundary, context, false)
    }

    fn rollback_checkpoint_vm_context(
        &self,
        boundary: &CheckpointBoundary<'_>,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        self.lifetime.restore_shared(boundary, context, true)
    }

    fn poison_checkpoint_restore(&self) {
        self.lifetime.restore_failed.store(true, Ordering::Release);
    }

    fn configure_cpu_topology(&self, count: u8, ram_end: u64) -> Result<()> {
        let _boundary = self.lifetime.stopped()?;
        if count == 0 {
            return Err(Error::InvalidConfig("native CPU count is zero".into()));
        }
        let mut topology = self
            .lifetime
            .topology
            .lock()
            .map_err(|_| Error::Emulator("native topology lock poisoned".into()))?;
        if topology.configured == Some((count, ram_end)) {
            return Ok(());
        }
        if topology.configured.is_some() || !topology.created.is_empty() {
            return Err(Error::InvalidConfig(
                "native CPU topology is already established".into(),
            ));
        }
        let mapping = self
            .lifetime
            .mapping
            .lock()
            .map_err(|_| Error::Emulator("native memory association lock poisoned".into()))?;
        if mapping
            .as_ref()
            .is_some_and(|mapping| mapping.ram_base.checked_add(mapping.ram_size) != Some(ram_end))
        {
            return Err(Error::InvalidConfig(
                "native RAM topology differs from its mapping".into(),
            ));
        }
        topology.configured = Some((count, ram_end));
        *self
            .lifetime
            .power
            .lock()
            .map_err(|_| Error::Emulator("native power lock poisoned".into()))? =
            Some(Power::new(count));
        Ok(())
    }

    fn firmware_shutdown(&self) -> Result<bool> {
        let _guard = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("native exclusion lock poisoned".into()))?;
        self.lifetime.ensure_live()?;
        self.lifetime.firmware_shutdown()
    }

    fn take_cpu_power_requests(&self) -> Result<Vec<CpuPowerRequest>> {
        let _guard = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("native exclusion lock poisoned".into()))?;
        self.lifetime.power_requests()
    }
    fn complete_cpu_start(&self, id: u32) -> Result<()> {
        let _guard = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("native exclusion lock poisoned".into()))?;
        self.lifetime.complete_power(id, true)
    }
    fn complete_cpu_stop(&self, id: u32) -> Result<()> {
        let _guard = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("native exclusion lock poisoned".into()))?;
        self.lifetime.complete_power(id, false)
    }

    fn create_vcpu(&self, id: u32, mem: Arc<GuestMemoryMmap>) -> Result<Box<dyn VCpu>> {
        let _boundary = self.lifetime.stopped()?;
        let mut topology = self
            .lifetime
            .topology
            .lock()
            .map_err(|_| Error::Emulator("native topology lock poisoned".into()))?;
        if id >= u32::from(u8::MAX)
            || topology.created.contains(&id)
            || topology
                .configured
                .is_some_and(|(count, _)| id >= u32::from(count))
        {
            return Err(Error::InvalidConfig(
                "native vCPU identity differs from available topology".into(),
            ));
        }
        let vcpu = HvfArm64Vcpu::new(id, mem, self.lifetime.clone())?;
        topology.created.insert(id);
        Ok(Box::new(vcpu))
    }

    fn set_irq_line(&self, irq: u32, level: bool) -> Result<()> {
        let _boundary = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("native exclusion lock poisoned".into()))?;
        self.lifetime.ensure_live()?;
        // Route SPI lines through the in-kernel GICv3.
        if irq < 32 {
            return Err(Error::InvalidConfig(format!(
                "intid {irq} is not an SPI (must be >= 32)"
            )));
        }
        let (mut base, mut count) = (0, 0);
        checkpoint::api::check(
            unsafe { hv_gic_get_spi_interrupt_range(&mut base, &mut count) },
            "query native SPI range",
        )?;
        if !irq.checked_sub(base).is_some_and(|index| index < count) {
            return Err(Error::InvalidConfig(
                "native IRQ lies outside the SPI range".into(),
            ));
        }
        let mut levels = self
            .lifetime
            .irq_levels
            .lock()
            .map_err(|_| Error::Emulator("native IRQ shadow lock poisoned".into()))?;
        if levels.get(&irq).copied().unwrap_or(false) == level {
            return Ok(());
        }
        let ret = unsafe { hv_gic_set_spi(irq, level) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "hv_gic_set_spi({irq}, {level}) failed: {}",
                hv_error_string(ret)
            )));
        }
        levels.insert(irq, level);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Drop for NativeVmLifetime {
    fn drop(&mut self) {
        // SAFETY: the final Arc proves that no native CPU owner or public VM
        // remains. Registered backing stays live until SDK destruction succeeds.
        let ret = unsafe { hv_vm_destroy() };
        if ret != HV_SUCCESS {
            warn!("Failed to destroy ARM64 VM: {}", hv_error_string(ret));
            // The SDK may retain its mapping after a failed destroy. Quarantine
            // that backing rather than free memory which the SDK still owns.
            if let Some(mapping) = self
                .mapping
                .get_mut()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
            {
                std::mem::forget(mapping);
            }
        }
    }
}

/// Native state used only by its creating worker thread.
struct HvfArm64Core {
    checkpoint_profile: std::result::Result<Profile, String>,
    /// Retain the VM until native destruction has completed.
    _vm: Arc<NativeVmLifetime>,
    /// vCPU handle
    vcpu: hv_vcpu_t,
    /// Exit information pointer
    exit: hv_vcpu_exit_t,
    /// Our vCPU ID (index)
    id: u32,
    /// Guest memory reference
    mem: Arc<GuestMemoryMmap>,
    /// MMIO read awaiting completion by the VMM.
    pending_mmio_read: Option<PendingMmioRead>,
    /// Scalar output retaining its caller acknowledgement and PC retirement.
    pending_mmio_write: Option<PendingWrite>,
    pending_io_reply: Option<Vec<u8>>,
    /// Report a failed completion write before another hardware entry.
    io_completion_error: Option<Error>,
    /// A terminal PSCI exit remains stopped until an explicit embedding restart.
    shutdown: bool,
    startup_sctlr: u64,
    ever_entered: bool,
    vtimer_offset_adjustment: u64,
    /// Stops the periodic kick thread on drop.
    kick_stop: Arc<std::sync::atomic::AtomicBool>,
    /// Kick thread handle.
    kick_thread: Option<std::thread::JoinHandle<()>>,
}

impl HvfArm64Core {
    fn new(id: u32, mem: Arc<GuestMemoryMmap>, lifetime: Arc<NativeVmLifetime>) -> Result<Self> {
        lifetime.admit_memory(&mem)?;
        let mut vcpu: hv_vcpu_t = 0;
        let mut exit: hv_vcpu_exit_t = ptr::null_mut();
        // SAFETY: this permanent owner thread supplies initialized, exclusive
        // output slots of the SDK ABI types. No CPU handle exists before success.
        let ret = unsafe { hv_vcpu_create(&mut vcpu, &mut exit, ptr::null()) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to create ARM64 vCPU {}: {}",
                id,
                hv_error_string(ret)
            )));
        }
        // Establish ownership before any fallible initialization. Every later
        // return or unwind destroys the SDK handle on this thread, retaining
        // the VM and mapped memory until that destruction has completed.
        let mut core = HvfArm64Core {
            checkpoint_profile: Err("native checkpoint profile was not initialized".into()),
            _vm: lifetime,
            vcpu,
            exit,
            id,
            mem,
            pending_mmio_read: None,
            pending_mmio_write: None,
            pending_io_reply: None,
            io_completion_error: None,
            shutdown: false,
            startup_sctlr: 0,
            ever_entered: false,
            vtimer_offset_adjustment: 0,
            kick_stop: Arc::new(AtomicBool::new(false)),
            kick_thread: None,
        };
        // Aff0 matches the logical index advertised by the device tree.
        let mpidr = AArch64Cpu::mpidr_for_cpu_id(id);
        // SAFETY: core owns the successful SDK allocation on its creating
        // thread; its VM/backing remain live and no guest entry has occurred.
        let ret = unsafe { hv_vcpu_set_sys_reg(core.vcpu, HV_SYS_REG_MPIDR_EL1, mpidr) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "failed to set MPIDR_EL1 for vCPU {id}: {}",
                hv_error_string(ret)
            )));
        }
        let mut rdist_base: u64 = 0;
        // SAFETY: the owner-thread handle is live and the SDK receives one
        // initialized, exclusively borrowed u64 output slot.
        let gret = unsafe { hv_gic_get_redistributor_base(core.vcpu, &mut rdist_base) };
        debug!(id, vcpu = ?core.vcpu, rdist_base = format!("{rdist_base:#x}"), gret,
            "Created ARM64 HVF vCPU");
        core.kick_thread = Some(core.spawn_kick_thread().map_err(|error| {
            Error::Emulator(format!(
                "ARM64 HVF kick spawn failed for vCPU {id}: {error}"
            ))
        })?);
        core.checkpoint_profile = core
            .detect_checkpoint_profile()
            .map_err(|error| error.to_string());
        core.startup_sctlr = core.read_sys_reg(HV_SYS_REG_SCTLR_EL1)?;
        Ok(core)
    }
}

impl HvfArm64Core {
    fn get_state(&self) -> Result<CpuState> {
        self.native_state()
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        self.restore_native_state(state)?;
        // Successful external state replacement cancels the old transaction.
        // Failed replacement leaves the staged transaction pending.
        self.pending_mmio_read = None;
        self.pending_mmio_write = None;
        self.pending_io_reply = None;
        self.io_completion_error = None;
        self.shutdown = false;
        self.clear_system_shutdown()?;
        Ok(())
    }

    fn inject_interrupt(&mut self, _vector: u8) -> Result<bool> {
        // All interrupts flow through the in-kernel GICv3 (hv_gic_set_spi via
        // Vm::set_irq_line); the legacy x86 PIC/LAPIC injection paths in the
        // run loop must not poke the vCPU directly.
        Ok(false)
    }

    fn can_inject_interrupt(&self) -> bool {
        false
    }

    fn inject_nmi(&mut self) -> Result<bool> {
        Ok(false)
    }

    #[cfg(feature = "debug")]
    fn set_single_step(&mut self, _enabled: bool) {
        // ARM single-step would need debug register setup
        // Not implemented yet
    }

    #[cfg(feature = "debug")]
    fn is_single_step(&self) -> bool {
        false
    }

    #[cfg(feature = "debug")]
    fn invalidate_code_cache(&mut self, _addr: u64) {
        // HVF doesn't have a software decode cache
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn instruction_count(&self) -> u64 {
        // HVF doesn't provide instruction count
        0
    }
}

impl Drop for HvfArm64Core {
    fn drop(&mut self) {
        self.kick_stop
            .store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(handle) = self.kick_thread.take() {
            let _ = handle.join();
        }
        // SAFETY: this is the permanent creating thread, its kick thread has
        // joined, and the retained VM/backing outlive this SDK handle.
        let ret = unsafe { hv_vcpu_destroy(self.vcpu) };
        if ret != HV_SUCCESS {
            self._vm
                .owner_teardown_failed
                .store(true, Ordering::Release);
            warn!(
                "Failed to destroy ARM64 vCPU {}: {}",
                self.id,
                hv_error_string(ret)
            );
        }
    }
}
