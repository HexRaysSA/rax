//! VMX execution and worker ownership on Intel Macs.

mod bindings;
mod checkpoint;
mod clock;
mod execution;
mod interrupts;
mod memory;
mod registers;
mod topology;
mod vm;

use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tracing::{info, warn};
use vm_memory::GuestMemoryMmap;

use super::context::Packet;
use super::io::{mmio, port_io};
use crate::hvf::common::{rosetta, status};
use crate::{Backend, CheckpointBoundary, Vm, software_irq};
use rax_config::CheckpointConfig;
use rax_contracts::VCpu;
use rax_contracts::backend_context::{BackendContext, BackendContexts};
use rax_core::{Error, Result};
use rax_devices_core::{bus::MmioRange, pci::PciStub};
use rax_devices_pc::{ioapic::IoApic, lapic};
use rax_memory::guest::GuestMemoryWrapper;
use rax_model_x86_64::identity as apic_profile;
use rax_state::snapshot::CpuState;
use rax_state::x86_64::X86_64CpuState;

use bindings::*;
use execution::{native_step, native_step_host, output, run_loop};
use interrupts::{cr8, priority_native};
use memory::registration;
use registers::{convert::*, fp, native_msr};
use rosetta::CpuidConfig;
use vm::Lifetime;

pub use execution::worker::HvfVcpu;

/// HVF backend.
pub struct HvfBackend {
    /// CPUID configuration for x86_64 guests
    cpuid_config: CpuidConfig,
}

impl HvfBackend {
    pub fn new() -> Result<Self> {
        // This backend only works on Intel Macs - verified at compile time via cfg
        // Check if Hypervisor.framework is available and we have entitlements
        if let Err(msg) = bindings::hv_check_available() {
            return Err(Error::InvalidConfig(msg.to_string()));
        }

        info!("HVF backend initialized for native x86_64 virtualization (Intel Mac)");

        Ok(HvfBackend {
            cpuid_config: CpuidConfig::default(),
        })
    }
}

impl Backend for HvfBackend {
    fn name(&self) -> &'static str {
        "hvf"
    }

    fn create_vm(&self) -> Result<Box<dyn Vm>> {
        // Create VM
        let flags = rosetta::get_vm_creation_flags();
        let ret = unsafe { hv_vm_create(flags) };
        if ret != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to create VM: {}",
                hv_error_string(ret)
            )));
        }

        info!("Created HVF VM");

        Ok(Box::new(HvfVm {
            cpuid_config: self.cpuid_config.clone(),
            lifetime: Arc::new(Lifetime::default()),
        }))
    }
}

impl Drop for HvfBackend {
    fn drop(&mut self) {
        // The final retained Lifetime owns SDK VM destruction.
    }
}

/// HVF VM instance.
pub struct HvfVm {
    /// CPUID configuration
    cpuid_config: CpuidConfig,
    lifetime: Arc<Lifetime>,
}

impl HvfVm {
    /// Register guest memory with the VM.
    pub fn register_memory(&self, mem: &GuestMemoryWrapper) -> Result<()> {
        self.register_memory_with_mmio(mem, &[], None)
    }

    /// Map reported RAM excluding fixed device pages and the exact live BARs.
    pub fn register_memory_with_mmio(
        &self,
        mem: &GuestMemoryWrapper,
        holes: &[MmioRange],
        pci: Option<Arc<Mutex<PciStub>>>,
    ) -> Result<()> {
        let _boundary = self.lifetime.stopped()?;
        registration::register(&self.lifetime.memory_layout, mem, holes, pci)
    }
}

impl Vm for HvfVm {
    fn x86_firmware_identity(&self) -> Result<Option<(u32, u32)>> {
        let _boundary = self.lifetime.stopped()?;
        let (eax, _, _, edx) = topology::project(&self.cpuid_config, &self.lifetime, 0, 1, 0)?;
        Ok(Some((eax, edx)))
    }

    fn bind_software_ioapic(&self, controller: Arc<Mutex<IoApic>>) -> Result<()> {
        let _boundary = self
            .lifetime
            .quiescence
            .write()
            .map_err(|_| Error::Emulator("Intel HVF exclusion lock poisoned".into()))?;
        self.lifetime.ready()?;
        self.lifetime.software_ioapic.bind(controller)
    }

    fn configure_cpu_topology(&self, count: u8, ram_end: u64) -> Result<()> {
        let _boundary = self.lifetime.stopped()?;
        if count == 0 || ram_end == 0 {
            return Err(Error::InvalidConfig("invalid native Intel topology".into()));
        }
        let cpus = self
            .lifetime
            .cpus
            .lock()
            .map_err(|_| Error::Emulator("Intel HVF topology lock poisoned".into()))?;
        let mut configured = self
            .lifetime
            .configured
            .lock()
            .map_err(|_| Error::Emulator("Intel HVF configuration lock poisoned".into()))?;
        match *configured {
            Some(current) if current == (count, ram_end) => Ok(()),
            None if cpus.is_empty() => {
                *configured = Some((count, ram_end));
                Ok(())
            }
            _ => Err(Error::InvalidConfig(
                "native Intel topology is already established".into(),
            )),
        }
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
        cpus: Option<&BackendContexts>,
    ) -> Result<()> {
        self.lifetime.validate_shared(config, context, cpus)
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
    fn checkpoint_boundary(&self) -> Result<CheckpointBoundary<'_>> {
        self.lifetime.stopped()
    }
    fn poison_checkpoint_restore(&self) {
        self.lifetime
            .poison("checkpoint rollback could not restore the VM".into());
    }
    fn create_vcpu(&self, id: u32, mem: Arc<GuestMemoryMmap>) -> Result<Box<dyn VCpu>> {
        Ok(Box::new(HvfVcpu::new(
            id,
            mem,
            self.cpuid_config.clone(),
            self.lifetime.clone(),
        )?))
    }

    fn set_irq_line(&self, irq: u32, level: bool) -> Result<()> {
        // Capture holds PC controller locks before native exclusion. Acquire
        // this source in the same order, with no mutation until both succeed.
        let mut source = self.lifetime.software_ioapic.source(irq)?;
        let _boundary = self
            .lifetime
            .quiescence
            .read()
            .map_err(|_| Error::Emulator("Intel HVF exclusion lock poisoned".into()))?;
        self.lifetime.ready()?;
        source.set_level(level);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Native core confined to its permanent SDK owner. Each responsibility below
/// `native/` adds its operations in a separate `impl` block.
struct HvfCore {
    /// HVF vCPU ID
    vcpu_id: hv_vcpuid_t,
    /// Our vCPU ID (index)
    id: u32,
    /// Guest memory reference
    mem: Arc<GuestMemoryMmap>,
    memory_layout: registration::Shared,
    /// CPUID configuration
    cpuid_config: CpuidConfig,
    bit_count: mmio::BitCountDecoding,
    priority: priority_native::State,
    deadline: lapic::tsc_deadline::Handle,
    apic_base: AtomicU64,
    /// Scalar input request and terminal completion failure.
    port_input: port_io::InputState,
    mmio_input: mmio::InputState,
    output: output::State<Packet>,
    native_step: native_step::State,
    /// Whether the vCPU is halted
    halted: bool,
    shutdown: bool,
    /// Architectural PAT is software-owned: the SDK exposes no PAT access.
    pat: u64,
    checkpoint_profile: Option<super::context::Profile>,
    pending_request: Option<Packet>,
    execution_failure: Option<String>,
    restore_failure: Option<String>,
    tsc_offset: i64,
    pending_clock: Option<(u64, bool)>,
    _vm: Arc<Lifetime>,
    _owner_thread: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl HvfCore {
    fn create(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        cpuid_config: CpuidConfig,
        lifetime: Arc<Lifetime>,
    ) -> Result<Self> {
        lifetime.ready()?;
        let mut native_id = 0;
        // SAFETY: this factory runs on the permanent owner. The SDK receives
        // a live exclusive output word; the resulting handle never leaves it.
        let result = unsafe { hv_vcpu_create(&mut native_id, 0) };
        if result != HV_SUCCESS {
            return Err(Error::Emulator(format!(
                "Failed to create vCPU {id}: {}",
                hv_error_string(result)
            )));
        }
        Self::new(native_id, id, mem, cpuid_config, lifetime)
    }
    fn new(
        vcpu_id: hv_vcpuid_t,
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        cpuid_config: CpuidConfig,
        lifetime: Arc<Lifetime>,
    ) -> Result<Self> {
        let mut vcpu = HvfCore {
            vcpu_id,
            id,
            mem,
            memory_layout: lifetime.memory_layout.clone(),
            cpuid_config,
            bit_count: Self::host_bit_count_decoding(),
            priority: priority_native::new(),
            deadline: lapic::tsc_deadline::TimerLvt::new(1 << 16).handle(),
            apic_base: AtomicU64::new(apic_profile::initial_apic_base(id)),
            port_input: port_io::InputState::default(),
            mmio_input: mmio::InputState::default(),
            output: output::State::default(),
            native_step: native_step::State::default(),
            halted: false,
            shutdown: false,
            pat: rosetta::MsrDefaults::default().pat,
            checkpoint_profile: None,
            pending_request: None,
            execution_failure: None,
            restore_failure: None,
            tsc_offset: 0,
            pending_clock: None,
            _vm: lifetime,
            _owner_thread: std::marker::PhantomData,
        };

        // Initialize VMCS
        native_step_host::validate_halt_activity().map_err(Error::Emulator)?;
        vcpu.init_vmcs()?;
        vcpu.native_step
            .configure(&mut native_step_host::Host(vcpu_id), false)
            .map_err(Error::Emulator)?;
        native_msr::initialize(vcpu_id)?;
        clock::Api::load()?.set(vcpu_id, 0)?;
        write_register(vcpu_id, hv_x86_reg_t::HV_X86_XCR0, 1)?;
        let layout = fp::discover(vcpu_id)?;
        fp::reset(vcpu_id, &layout)?;
        vcpu.checkpoint_profile = Some(fp::profile(vcpu_id, &vcpu.cpuid_config, layout)?);

        Ok(vcpu)
    }

    fn is_bootstrap_processor(&self) -> Result<bool> {
        self.priority.ready().map_err(Error::Emulator)?;
        Ok(self.apic_base.load(Ordering::SeqCst) & apic_profile::APIC_BASE_BSP != 0)
    }

    fn get_state(&self) -> Result<CpuState> {
        self.io_ready()?;
        let mut regs = regs_from_hvf(self.vcpu_id)?;
        let fp = fp::read(self.vcpu_id, &self.native_profile()?.xsave)?;
        self.native_profile()?.xsave.project(&fp, &mut regs)?;
        let mut sregs = sregs_from_hvf(self.vcpu_id)?;
        sregs.cr8 = self.priority.read().map_err(Error::Emulator)? >> 4;
        Ok(CpuState::X86_64(X86_64CpuState { regs, sregs }))
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let state = match state {
            CpuState::X86_64(state) => state,
            _ => {
                return Err(Error::InvalidConfig(
                    "HVF backend only supports x86_64 state".to_string(),
                ));
            }
        };

        self.io_ready()?;
        // Reject invalid CR8 before any externally supplied CPU state is written.
        if cr8::tpr_value(state.sregs.cr8).is_none() {
            return Err(Error::InvalidConfig(format!(
                "invalid CR8 value {:#x}",
                state.sregs.cr8
            )));
        }
        let tpr = lapic::priority::import_value(
            self.priority.read().map_err(Error::Emulator)? as u32,
            state.sregs.cr8,
        )
        .ok_or_else(|| Error::InvalidConfig("invalid CR8/TPR priority projection".into()))?;
        let fp = fp::read(self.vcpu_id, &self.native_profile()?.xsave)?;
        let fp = self.native_profile()?.xsave.overlay(&fp, &state.regs)?;
        regs_to_hvf(self.vcpu_id, &state.regs)
            .and_then(|()| sregs_to_hvf(self.vcpu_id, &state.sregs))
            .and_then(|()| fp::write(self.vcpu_id, &self.native_profile()?.xsave, &fp))
            .map_err(|e| Error::Emulator(self.priority.poison(e.to_string())))?;
        if tpr & 15 != 0 {
            self.priority
                .write(&mut priority_native::Host(self.vcpu_id), u64::from(tpr))
                .map_err(Error::Emulator)?;
        } else {
            self.priority.commit_import(tpr).map_err(Error::Emulator)?;
        }

        self.native_step.discard_completion();
        Ok(())
    }

    #[cfg(feature = "debug")]
    fn set_single_step(&mut self, enabled: bool) {
        if let Err(error) = self
            .native_step
            .configure(&mut native_step_host::Host(self.vcpu_id), enabled)
        {
            // The compatibility setter cannot return errors. Retain failure
            // before any subsequent entry or architectural-state capture.
            self.native_step.poison(error);
        }
    }

    #[cfg(feature = "debug")]
    fn is_single_step(&self) -> bool {
        self.native_step.enabled()
    }

    #[cfg(feature = "debug")]
    fn debug_address_space(&self) -> Result<rax_contracts::DebugAddressSpace> {
        self.debug_paging_state()
    }

    #[cfg(feature = "debug")]
    fn debug_memory_changed(&mut self, _pages: &[u64]) -> Result<()> {
        self.debug_invalidate_translation()
    }

    #[cfg(feature = "debug")]
    fn invalidate_code_cache(&mut self, _addr: u64) {
        if let Err(error) = self.debug_invalidate_translation() {
            self.native_step.poison(error.to_string());
        }
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn instruction_count(&self) -> u64 {
        // HVF doesn't provide instruction count, return 0
        0
    }
}

impl Drop for HvfCore {
    fn drop(&mut self) {
        // SAFETY: the non-Send core is dropped on its creating worker, after
        // every synchronous operation. The VM and RAM remain retained here.
        let ret = unsafe { hv_vcpu_destroy(self.vcpu_id) };
        if ret != HV_SUCCESS {
            self._vm.poison(format!(
                "vCPU {} SDK destruction failed: {}",
                self.id,
                hv_error_string(ret)
            ));
            warn!(
                "Failed to destroy vCPU {}: {}",
                self.id,
                hv_error_string(ret)
            );
        }
    }
}
