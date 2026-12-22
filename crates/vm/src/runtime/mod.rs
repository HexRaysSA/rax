#[cfg(feature = "debug")]
use std::sync::mpsc::TryRecvError;
use std::sync::{Arc, MutexGuard};

use tracing::{debug, info};
use vm_memory::Bytes;

use crate::backend::emulator::EmulatorVm;
use crate::backend::emulator::platform::{ArmCluster, RiscvPlatform};
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
use crate::backend::kvm::KvmVm;
use crate::backend::{self, Vm};
use crate::config::{ArchKind, BackendKind, CheckpointConfig, VmConfig};
#[cfg(feature = "debug")]
use crate::debug::gdb::{self, GdbCommand, GdbResponse, VmmGdbChannels};
use crate::devices::bus::{IoBus, IoDevice, IoRange, MmioBus, MmioRange, SharedIoDevice};
use crate::devices::lapic::{
    IpiRequest, IpiTarget, LAPIC_BASE, LAPIC_SIZE, LapicDevice, LocalApic,
};
use crate::devices::pci::{PCI_CONFIG_ADDRESS, PciStub};
use crate::devices::pic::{DualPic, MasterPicDevice, SlavePicDevice};
use crate::devices::pit::Pit;
use crate::devices::pl011::{Pl011, Pl011MmioDevice};
use crate::devices::s3c64xx::S3cUart;
use crate::devices::serial::{Serial16550, SerialMmioDevice};
use crate::error::{Error, Result};
use crate::machine::{
    self, ArmBootInfo, BootInfo, HexagonBootInfo, Machine, RiscVBootInfo, X86_64BootInfo,
};
use crate::memory::GuestMemoryWrapper;
use crate::snapshot::{
    DEFAULT_CHECKPOINT_FILE, DeviceState, EmulatorState, Snapshot, SnapshotConfig,
};
use crate::vcpu::{CpuState, VCpu, VcpuExit};
use rax_host::console::{Console, ConsoleAction, ESCAPE_HELP};
use rax_host::terminal::RawTty;

const SERIAL_BASE: u16 = 0x3f8;
const PL011_MMIO_LEN: u64 = 0x1000;

/// Physical aperture diverted from RAM to PCI BAR-mapped MMIO when the optional
/// PCI devices are attached. Chosen high (just below the IOAPIC/HPET/LAPIC fixed
/// MMIO at 0xFEC00000+) so it sits above the guest's RAM and per-CPU overflow
/// window, and inside the 32-bit PCI memory window the kernel advertises.
const PCI_MMIO_AP_BASE: u64 = 0xFC00_0000;
const PCI_MMIO_AP_END: u64 = 0xFE00_0000;

/// Set by the SIGUSR1 handler to request a checkpoint from the run loop. This is
/// the non-keyboard "event" trigger: `kill -USR1 <pid>` dumps a checkpoint to
/// the configured `--snapshot-out` path, the same as the `Ctrl-A s` hotkey.
static CHECKPOINT_SIGNAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn sigusr1_handler(_sig: libc::c_int) {
    CHECKPOINT_SIGNAL.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// A construction seed without a kernel entry state. Native PC reservation
/// addresses still describe its fixed platform; guest CPU state comes from
/// the checkpoint instead of a boot-time register injection.
fn null_boot_info(arch: ArchKind) -> BootInfo {
    match arch {
        ArchKind::Hexagon => BootInfo::Hexagon(HexagonBootInfo {
            entry_point: 0,
            load_addr: 0,
            image_size: 0,
        }),
        ArchKind::Riscv64 => BootInfo::RiscV(RiscVBootInfo {
            entry_point: 0,
            load_addr: 0,
            image_size: 0,
            tohost_addr: None,
        }),
        ArchKind::Aarch64
        | ArchKind::Armv5tej
        | ArchKind::Armv7a
        | ArchKind::Armv8a32
        | ArchKind::CortexM
        | ArchKind::CortexR => BootInfo::Arm(ArmBootInfo {
            entry_point: 0,
            load_addr: 0,
            image_size: 0,
            dtb_addr: None,
            initial_sp: None,
        }),
        ArchKind::X86_64 => {
            let (tss_addr, identity_map_addr) = crate::machine::pc::kvm_setup_addresses();
            BootInfo::X86_64(X86_64BootInfo {
                entry_point: 0,
                boot_params_addr: vm_memory::GuestAddress(0),
                tss_addr,
                identity_map_addr,
                real_mode: None,
            })
        }
    }
}

mod bus_owner;
mod checkpoint_io;
use bus_owner::BusOwner;

type CreateCpu = dyn Fn(
    Arc<vm_memory::GuestMemoryMmap>,
    Arc<crate::timing::TimingContext>,
) -> Result<Box<dyn VCpu>>;

/// A board from outside the machine factory, with the CPU wired to its devices.
struct ExternalPlatform {
    machine: Box<dyn Machine>,
    create_cpu: Box<CreateCpu>,
}

#[cfg(all(test, feature = "all-guests"))]
mod tests {
    use std::any::Any;

    use vm_memory::GuestMemoryMmap;

    use super::*;
    use crate::vcpu::VCpu;

    #[derive(Default)]
    struct RecordingVm {
        irq_calls: std::sync::Mutex<Vec<(u32, bool)>>,
        native_irqchip: bool,
    }

    impl Vm for RecordingVm {
        fn create_vcpu(&self, _id: u32, _mem: Arc<GuestMemoryMmap>) -> Result<Box<dyn VCpu>> {
            Err(Error::InvalidConfig("unused test vcpu".to_string()))
        }

        fn set_irq_line(&self, irq: u32, level: bool) -> Result<()> {
            self.irq_calls.lock().unwrap().push((irq, level));
            Ok(())
        }

        fn uses_native_x86_irqchip(&self) -> bool {
            self.native_irqchip
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn legacy_serial_irq_drives_pic_and_native_irq_line() {
        let vm = RecordingVm {
            native_irqchip: true,
            ..Default::default()
        };
        let pic = Arc::new(std::sync::Mutex::new(DualPic::new()));

        drive_legacy_serial_irq(&vm, &pic, Some(4), true);

        assert_eq!(vm.irq_calls.lock().unwrap().as_slice(), &[(4, true)]);
        let (master_irr, _, _, _, _, _) = pic.lock().unwrap().debug_info();
        assert_eq!(master_irr & (1 << 4), 1 << 4);
    }

    #[test]
    fn legacy_serial_irq_uses_pic_with_userspace_interrupt_ownership() {
        let vm = RecordingVm::default();
        let pic = Arc::new(std::sync::Mutex::new(DualPic::new()));

        drive_legacy_serial_irq(&vm, &pic, Some(4), true);

        assert!(vm.irq_calls.lock().unwrap().is_empty());
        let (master_irr, _, _, _, _, _) = pic.lock().unwrap().debug_info();
        assert_eq!(master_irr & (1 << 4), 1 << 4);
    }
}

/// Guest-memory DMA adapter for the PCI device models (e.g. the NVMe/AHCI
/// admin/command queues). Wraps the guest RAM mmap behind the device models'
/// `virtio::Mem` trait so a bus-master device can read/write guest physical
/// memory; the same mmap the CPU sees, so DMA is coherent.
struct GuestDmaMem(Arc<vm_memory::GuestMemoryMmap>);

impl crate::devices::virtio::Mem for GuestDmaMem {
    fn read(&self, gpa: u64, buf: &mut [u8]) -> bool {
        crate::memory::atomic_ram::read_bytes_relaxed(&self.0, gpa, buf).is_ok()
    }
    fn write(&mut self, gpa: u64, buf: &[u8]) -> bool {
        crate::memory::reservations::write(&self.0, gpa, buf).is_ok()
    }
}

/// AC'97 has two separate I/O BARs (the 16-bit codec mixer "NAM" and the
/// bus-master "NABM" register blocks). The PCI bridge maps one handler per BAR,
/// so the device is shared behind an Arc<Mutex<Ac97>> and exposed through two
/// thin window adapters that receive BAR-relative offsets.
type SharedAc97 = Arc<std::sync::Mutex<crate::devices::ac97::Ac97>>;

/// BAR0 window: the 16-bit codec mixer (NAM). The bus dispatches byte-wise, so
/// each access maps to the appropriate byte of the 16-bit mixer register.
struct Ac97NamWindow(SharedAc97);
impl IoDevice for Ac97NamWindow {
    fn read(&mut self, off: u16) -> u8 {
        match self.0.lock() {
            Ok(d) => {
                let word = d.mixer_read(off & !1);
                if off & 1 == 0 {
                    word as u8
                } else {
                    (word >> 8) as u8
                }
            }
            Err(_) => 0xff,
        }
    }
    fn write(&mut self, off: u16, value: u8) {
        if let Ok(mut d) = self.0.lock() {
            let reg = off & !1;
            let cur = d.mixer_read(reg);
            let new = if off & 1 == 0 {
                (cur & 0xFF00) | u16::from(value)
            } else {
                (cur & 0x00FF) | (u16::from(value) << 8)
            };
            d.mixer_write(reg, new);
        }
    }
}

/// BAR1 window: the bus-master register block (NABM).
struct Ac97NabmWindow(SharedAc97);
impl IoDevice for Ac97NabmWindow {
    fn read(&mut self, off: u16) -> u8 {
        self.0.lock().map(|d| d.nabm_read_u8(off)).unwrap_or(0xff)
    }
    fn write(&mut self, off: u16, value: u8) {
        if let Ok(mut d) = self.0.lock() {
            d.nabm_write_u8(off, value);
        }
    }
}

/// Attach the optional PCI device models to the host bridge. Their BARs are
/// pre-assigned (memory BARs inside [`PCI_MMIO_AP_BASE`], I/O BARs at fixed
/// ports) so the guest sees valid firmware resources; the bridge tracks any
/// reprogramming. Device models are built with a zero base so the bridge can
/// feed them BAR-relative offsets wherever the BAR lands.
fn attach_pci_devices(
    pci: &Arc<std::sync::Mutex<PciStub>>,
    mem: Arc<vm_memory::GuestMemoryMmap>,
    storage: &crate::config::StorageConfig,
) -> Result<PciDevices> {
    PciDevices::attach(pci, mem, storage)
}

/// Wrapper to make Pit implement IoDevice via shared reference
struct PitDevice {
    pit: Arc<std::sync::Mutex<Pit>>,
}

impl PitDevice {
    fn new(pit: Arc<std::sync::Mutex<Pit>>) -> Self {
        PitDevice { pit }
    }
}

impl IoDevice for PitDevice {
    fn read(&mut self, port: u16) -> u8 {
        if let Ok(mut pit) = self.pit.lock() {
            pit.read(port)
        } else {
            0xFF
        }
    }

    fn write(&mut self, port: u16, value: u8) {
        if let Ok(mut pit) = self.pit.lock() {
            pit.write(port, value);
        }
    }
}

pub mod pci_state;
use pci_state::PciDevices;

pub struct Vmm {
    timing_context: Arc<crate::timing::TimingContext>,
    #[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
    intel_resume_clock: Option<u64>,
    /// Typed ownership of the x86 bridge and every optional endpoint.
    pci_devices: Option<PciDevices>,
    pc_devices: Option<crate::machine::pc::PcDevices>,
    vm: Arc<dyn Vm>,
    backend_kind: BackendKind,
    hvf_parallel_vcpus: bool,
    threading_mode: crate::config::ThreadingMode,
    tso_policy: crate::config::TsoPolicy,
    quantum: u64,
    io_pool: crate::devices::io_pool::AsyncIoPool,
    guest_mem: GuestMemoryWrapper,
    io_bus: BusOwner<IoBus>,
    mmio_bus: BusOwner<MmioBus>,
    serial: Arc<std::sync::Mutex<Serial16550>>,
    /// PL011 console device (AArch64 machines only).
    pl011: Option<Arc<std::sync::Mutex<Pl011>>>,
    /// Samsung S3C UART console device (ARMv6 machines only).
    s3c_uart: Option<Arc<std::sync::Mutex<S3cUart>>>,
    /// Shared host-to-guest console RX queue for ARM926EJ-S (`versatilepb` / `integratorcp`) boards.
    arm926_rx: Option<Arc<std::sync::Mutex<Vec<u8>>>>,
    pit: Arc<std::sync::Mutex<Pit>>,
    pic: Arc<std::sync::Mutex<DualPic>>,
    lapic: Arc<std::sync::Mutex<LocalApic>>,
    /// One owner per configured CPU; element zero aliases the legacy BSP view.
    local_apics: Vec<Arc<std::sync::Mutex<LocalApic>>>,
    /// Per-vCPU asynchronous wakeup handles (retained across parallel runs).
    vcpu_kicks: Vec<Arc<crate::sync::VcpuKick>>,
    vcpus: Vec<Box<dyn VCpu>>,
    coordinator: coordinator::ExecutionCoordinator,
    machine: Box<dyn Machine>,
    boot_info: BootInfo,
    serial_mmio_base: Option<u64>,
    serial_irq: Option<u32>,
    /// GDB server channels (when --features debug and --gdb is used).
    #[cfg(feature = "debug")]
    gdb_channels: Option<VmmGdbChannels>,
    /// GDB server thread handle.
    #[cfg(feature = "debug")]
    gdb_thread: Option<gdb::OwnedServer>,
    /// Whether in single-step mode for GDB.
    #[cfg(feature = "debug")]
    gdb_single_step: bool,
    #[cfg(feature = "debug")]
    debugger: debugger::State,
    /// Whether GDB requested a stop.
    #[cfg(feature = "debug")]
    gdb_stopped: bool,
    /// Internal debugger execute breakpoints.
    #[cfg(feature = "debug")]
    gdb_breakpoints: std::collections::HashSet<u64>,
    /// Wait for GDB connection before starting.
    #[cfg(feature = "debug")]
    wait_gdb: bool,
    /// Snapshot configuration
    snapshot_config: Option<SnapshotConfig>,
    /// Retirement count of the last successful automatic checkpoint.
    last_snapshot_insn: u64,
    /// Machine-defining configuration embedded in checkpoints this VM writes.
    checkpoint_config: CheckpointConfig,
    /// Where hotkey/signal-triggered checkpoints are written.
    snapshot_out: std::path::PathBuf,
}

fn publish_native_serial_irq(vm: &dyn Vm, irq: u32, pending: bool) -> Result<()> {
    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    if let Some(kvm) = vm.as_any().downcast_ref::<crate::backend::kvm::KvmVm>() {
        return kvm.set_irq_line_if_changed(irq, pending);
    }
    vm.set_irq_line(irq, pending)
}

fn drive_legacy_serial_irq(
    vm: &dyn Vm,
    pic: &Arc<std::sync::Mutex<DualPic>>,
    serial_irq: Option<u32>,
    pending: bool,
) {
    let Some(irq) = serial_irq else {
        return;
    };

    if let Ok(mut pic) = pic.lock() {
        pic.set_irq(irq as u8, pending);
    }

    if vm.uses_native_x86_irqchip() {
        if let Err(e) = publish_native_serial_irq(vm, irq, pending) {
            debug!(irq, pending, error = %e, "failed to drive serial irq line");
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConstructionMode {
    Boot,
    RestoreTarget,
    Checkpoint { initialize_kvm_irqchip: bool },
}

impl Vmm {
    /// Build a fresh machine: load the kernel and set boot-time CPU state.
    pub fn new(config: VmConfig) -> Result<Self> {
        Self::build(config, ConstructionMode::Boot)
    }

    /// Build a machine for base checkpoint restoration, skipping kernel loading,
    /// backend VM init and boot-time CPU injection. The caller supplies represented
    /// base state through [`restore_snapshot`](Self::restore_snapshot); expanded
    /// private/platform/SMP state is a separate checkpoint contract.
    pub fn new_resume(config: VmConfig) -> Result<Self> {
        Self::build(config, ConstructionMode::RestoreTarget)
    }

    /// Construct and restore the represented bundle without reopening kernel,
    /// initrd or configured image sources. Additional CPU/platform/scheduler
    /// capture and full quiescence remain separate contracts.
    pub fn new_resume_bundle(
        mut config: VmConfig,
        bundle: &crate::snapshot::SnapshotBundle,
    ) -> Result<Self> {
        config.hexagon_board = config.resume_hexagon_board(bundle)?;
        config.validate_resume_bundle(bundle)?;
        if config.arch == ArchKind::X86_64
            && bundle.execution().is_some_and(|state| state.pc.is_none())
        {
            return Err(Error::InvalidConfig(
                "checkpoint PC component is missing; complete restore requires its device image"
                    .into(),
            ));
        }

        if config.storage.has_images() {
            info!(
                "using captured media; writable disk changes are retained in memory and subsequent checkpoints"
            );
        }
        let mode = bundle
            .clock()
            .map_or(crate::timing::ClockMode::Wall, |clock| clock.mode);
        let mut vm = Self::build_with_contexts(
            config,
            ConstructionMode::Checkpoint {
                initialize_kvm_irqchip: bundle.saved_kvm_irqchip().unwrap_or(true),
            },
            bundle.backend_contexts(),
            mode,
        )?;
        vm.restore_snapshot_bundle_inner(bundle, true)?;
        Ok(vm)
    }

    fn build(config: VmConfig, construction: ConstructionMode) -> Result<Self> {
        let mode = config.clock_mode.unwrap_or(crate::timing::ClockMode::Wall);
        Self::build_with_contexts(config, construction, None, mode)
    }

    fn build_with_contexts(
        config: VmConfig,
        construction: ConstructionMode,
        contexts: Option<&crate::snapshot::BackendContexts>,
        clock_mode: crate::timing::ClockMode,
    ) -> Result<Self> {
        Self::build_platform(config, construction, contexts, clock_mode, None)
    }

    /// Boot an external machine through the normal ARM926 execution coordinator.
    /// Register physical devices in the factory so restore can rebuild them.
    #[cfg(feature = "guest-arm")]
    pub fn new_arm926(
        config: VmConfig,
        machine: Box<dyn Machine>,
        factory: Arc<dyn machine::arm926_platform::PlatformFactory>,
    ) -> Result<Self> {
        if config.arch != ArchKind::Armv5tej
            || config.backend != BackendKind::Emulator
            || config.vcpus != 1
            || machine.ram_base() != 0
            || config.aarch32_isa != crate::config::Aarch32Isa::V5TEJ
            || !(1..=0x1000_0000).contains(&config.memory.bytes())
        {
            return Err(Error::InvalidConfig(
                "expected one software ARM926 core with up to 256 MiB at zero".into(),
            ));
        }
        let mode = config
            .clock_mode
            .unwrap_or(crate::timing::ClockMode::RetiredWithIdle);
        let create_cpu = Box::new(
            move |memory: Arc<vm_memory::GuestMemoryMmap>,
                  timing: Arc<crate::timing::TimingContext>| {
                let cpu = machine::versatilepb::Arm926BoardVcpu::with_platform(
                    memory,
                    factory.clone(),
                    timing,
                )?;
                Ok(Box::new(cpu) as Box<dyn VCpu>)
            },
        );
        Self::build_platform(
            config,
            ConstructionMode::Boot,
            None,
            mode,
            Some(ExternalPlatform {
                machine,
                create_cpu,
            }),
        )
    }

    fn build_platform(
        mut config: VmConfig,
        construction: ConstructionMode,
        contexts: Option<&crate::snapshot::BackendContexts>,
        clock_mode: crate::timing::ClockMode,
        platform: Option<ExternalPlatform>,
    ) -> Result<Self> {
        backend::emulator::require_guest(config.arch)?;
        let resume = construction != ConstructionMode::Boot;
        let detached_media = matches!(construction, ConstructionMode::Checkpoint { .. });
        config.validate_clock_mode(clock_mode)?;
        let timing_context = Arc::new(crate::timing::TimingContext::with_mode(clock_mode));
        let _timing = timing_context.enter();
        info!(
            vcpus = config.vcpus,
            mem_bytes = config.memory.bytes(),
            resume = resume,
            "initializing VMM"
        );

        // Initialize instruction tracing if requested (requires trace feature)
        #[cfg(feature = "trace")]
        if let Some(ref trace_path) = config.trace {
            rax_observability::trace::init(trace_path)
                .map_err(|e| Error::InvalidConfig(format!("failed to open trace file: {}", e)))?;
            info!(trace_path = ?trace_path, "instruction tracing enabled");
        }
        #[cfg(not(feature = "trace"))]
        if config.trace.is_some() {
            return Err(Error::InvalidConfig(
                "--trace requires building with --features trace".to_string(),
            ));
        }

        // Create backend
        let backend = backend::create_for_checkpoint(&config, contexts)?;
        info!(backend = backend.name(), "using backend");

        // Create VM
        let vm: Arc<dyn Vm> = Arc::from(backend.create_vm()?);
        if config.vcpus == 1
            && clock_mode == crate::timing::ClockMode::Wall
            && config.trace.is_none()
            && !config.profile
            && let Some(emulator) = vm.as_any().downcast_ref::<EmulatorVm>()
        {
            // Only VMM-managed turns own all CPU and device activity on this
            // board. Standalone embedders retain instruction-granular entry.
            emulator.enable_coordinated_armv6_jit();
        }

        // Allocate guest memory
        let guest_mem = if config.arch == ArchKind::Armv5tej {
            let memory = GuestMemoryWrapper::new_unpadded(config.memory.bytes())?;
            // Boot parameters, stack and checkpoint metadata must describe
            // the same page-rounded RAM extent as the physical bus.
            config.memory = crate::config::MemorySize(memory.size());
            memory
        } else if config.hexagon_board == Some(crate::config::HexagonBoardKind::Comet) {
            GuestMemoryWrapper::new_unpadded(config.memory.bytes())?
        } else {
            GuestMemoryWrapper::new(config.memory.bytes())?
        };

        // Register memory with VM (backend-specific)
        #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
        if matches!(config.backend, BackendKind::Kvm) {
            let kvm_vm = vm
                .as_any()
                .downcast_ref::<KvmVm>()
                .ok_or_else(|| Error::InvalidConfig("expected KVM VM".to_string()))?;
            kvm_vm.register_memory(&guest_mem)?;
        }
        // Emulator accesses memory directly, no registration needed

        // Select the guest machine.
        let (machine, create_external_cpu) = match platform {
            Some(platform) => (platform.machine, Some(platform.create_cpu)),
            None => (machine::from_config(&config), None),
        };
        vm.configure_cpu_topology(
            config.vcpus,
            machine
                .ram_base()
                .checked_add(guest_mem.size())
                .ok_or_else(|| Error::InvalidConfig("guest RAM extent overflows".into()))?,
        )?;

        info!(machine = machine.name(), "selected guest machine");

        // ARM64 HVF: map only the platform RAM window into the guest so that
        // device MMIO below it (UART, ...) traps out as data aborts.
        #[cfg(all(
            feature = "guest-arm",
            feature = "hvf",
            target_os = "macos",
            target_arch = "aarch64"
        ))]
        if matches!(config.backend, BackendKind::Hvf) {
            use crate::backend::hvf::HvfArm64Vm;
            let hvf_vm = vm
                .as_any()
                .downcast_ref::<HvfArm64Vm>()
                .ok_or_else(|| Error::InvalidConfig("expected ARM64 HVF VM".to_string()))?;
            hvf_vm.register_memory(&guest_mem, machine.ram_base(), config.memory.bytes())?;
        }

        // Setup I/O devices
        let mut io_bus = IoBus::new();
        let mut mmio_bus = MmioBus::new();
        let pc_devices = machine.setup_owned_devices(&mut io_bus, &mut mmio_bus)?;
        // KVM creates its kernel IRQ chip later, and staging targets may not
        // initialize one. Its transient flag cannot select a software owner.
        if matches!(config.backend, BackendKind::Emulator | BackendKind::Hvf) {
            if let Some(pc) = &pc_devices {
                vm.bind_software_ioapic(pc.ioapic.clone())?;
            }
        }

        // PCI host bridge (x86). Owned here so it can be shared with the
        // emulator MMU for BAR-mapped MMIO routing. The bridge (config ports
        // 0xCF8-0xCFF) is always present on x86; the optional device models are
        // attached only with --pci-devices.
        let mut pci_devices = None;
        let pci_bridge: Option<Arc<std::sync::Mutex<PciStub>>> = if config.arch == ArchKind::X86_64
        {
            let pci = Arc::new(std::sync::Mutex::new(PciStub::new()));
            if config.pci_devices {
                pci_devices = Some(if detached_media {
                    PciDevices::attach_detached(&pci, Arc::new(guest_mem.memory().clone()))?
                } else {
                    attach_pci_devices(&pci, Arc::new(guest_mem.memory().clone()), &config.storage)?
                });
                info!("attached optional PCI devices (e1000, uhci, nvme, ahci, ac97)");
            }
            if pci_devices.is_none() {
                pci_devices = Some(PciDevices::bridge_only(
                    pci.clone(),
                    Arc::new(guest_mem.memory().clone()),
                )?);
            }
            io_bus.register(
                IoRange {
                    base: PCI_CONFIG_ADDRESS,
                    len: 8,
                },
                Box::new(SharedIoDevice::new(pci.clone())),
            )?;
            // Dynamically-assigned PCI I/O BARs are reached via this fallback.
            io_bus.set_pci(pci.clone());
            mmio_bus.set_pci(pci.clone());
            Some(pci)
        } else {
            None
        };

        let serial_mmio_base = machine.serial_mmio_base();
        let serial_irq = machine.serial_irq();

        // Create serial device with input enabled. AArch64 uses a PL011 at
        // the platform UART base; everything else keeps the 16550.
        let pl011 = if config.arch == ArchKind::Aarch64 {
            let uart = Arc::new(std::sync::Mutex::new(Pl011::new()));
            if let Some(base) = serial_mmio_base {
                mmio_bus.register(
                    MmioRange {
                        base,
                        len: PL011_MMIO_LEN,
                    },
                    Box::new(Pl011MmioDevice::new(base, uart.clone())),
                )?;
            }
            Some(uart)
        } else {
            None
        };

        // ARMv6/S3C64xx console: the UART lives inside the vCPU's memory
        // bridge; the VMM only feeds it host console input.
        let s3c_uart = if config.arch == ArchKind::Armv7a {
            Some(Arc::new(std::sync::Mutex::new(S3cUart::new())))
        } else {
            None
        };
        let arm926_rx = if config.arch == ArchKind::Armv5tej && create_external_cpu.is_none() {
            Some(Arc::new(std::sync::Mutex::new(Vec::new())))
        } else {
            None
        };

        let serial = Arc::new(std::sync::Mutex::new(Serial16550::new(SERIAL_BASE)));
        if let Ok(mut serial_guard) = serial.lock() {
            if let Some(base) = serial_mmio_base {
                serial_guard.set_mmio_base(base);
            }
        }
        if let Some(platform) = vm
            .as_any()
            .downcast_ref::<EmulatorVm>()
            .and_then(EmulatorVm::riscv_platform)
        {
            platform.bind_serial(serial.clone())?;
        }
        if pl011.is_none() && s3c_uart.is_none() && arm926_rx.is_none() {
            if let Some(base) = serial_mmio_base {
                mmio_bus.register(
                    MmioRange { base, len: 8 },
                    Box::new(SerialMmioDevice::new(serial.clone())),
                )?;
            }
        }

        // Create PIT (Programmable Interval Timer) at ports 0x40-0x43
        let pit = Arc::new(std::sync::Mutex::new(
            if config.backend == BackendKind::Kvm {
                Pit::new_unprogrammed()
            } else {
                Pit::new()
            },
        ));
        if let Some(pc) = &pc_devices {
            pc.sysctl
                .lock()
                .map_err(|_| Error::Emulator("system control speaker lock poisoned".into()))?
                .bind_speaker_pit(pit.clone(), config.backend == BackendKind::Kvm);
        }

        // Create PIC (Programmable Interrupt Controller)
        let pic = Arc::new(std::sync::Mutex::new(DualPic::new()));

        // Register PIT on I/O bus
        io_bus.register(
            IoRange { base: 0x40, len: 4 },
            Box::new(PitDevice::new(pit.clone())),
        )?;

        // Register master PIC (0x20-0x21)
        io_bus.register(
            IoRange { base: 0x20, len: 2 },
            Box::new(MasterPicDevice::new(pic.clone())),
        )?;

        // Register slave PIC (0xA0-0xA1)
        io_bus.register(
            IoRange { base: 0xA0, len: 2 },
            Box::new(SlavePicDevice::new(pic.clone())),
        )?;

        // Create and register Local APIC at 0xFEE00000
        let lapic = Arc::new(std::sync::Mutex::new(LocalApic::new(0)));
        mmio_bus.register(
            MmioRange {
                base: LAPIC_BASE,
                len: LAPIC_SIZE,
            },
            Box::new(LapicDevice::new(lapic.clone())),
        )?;

        // Intel EPT must reflect the actual fixed device windows and live BARs,
        // after device construction and before creating any native CPU.
        #[cfg(all(
            feature = "guest-x86_64",
            feature = "hvf",
            target_os = "macos",
            target_arch = "x86_64"
        ))]
        if matches!(config.backend, BackendKind::Hvf) {
            let hvf_vm = vm
                .as_any()
                .downcast_ref::<crate::backend::hvf::HvfVm>()
                .ok_or_else(|| Error::InvalidConfig("expected HVF VM".into()))?;
            hvf_vm.register_memory_with_mmio(&guest_mem, &mmio_bus.ranges(), pci_bridge.clone())?;
            mmio_bus.set_ram_fallback(Arc::new(guest_mem.memory().clone()), guest_mem.size())?;
        }

        // Load kernel — skipped when resuming (the kernel is already present in
        // the RAM image restored from the checkpoint).
        let boot_info = if resume {
            null_boot_info(config.arch)
        } else {
            machine.load_kernel_with_devices(guest_mem.memory(), &config, pc_devices.as_ref())?
        };
        let pc_discovery = !resume
            && boot_info
                .as_x86_64()
                .is_some_and(|boot| boot.real_mode.is_none() || config.vcpus > 1);
        #[cfg(not(feature = "guest-x86_64"))]
        let pc_boot_image: Option<std::ops::Range<u64>> = None;
        #[cfg(feature = "guest-x86_64")]
        let pc_boot_image = if pc_discovery {
            boot_info
                .as_x86_64()
                .and_then(|boot| boot.real_mode.as_ref())
                .map(|boot| crate::machine::pc::bios_boot::boot_image_range(&boot.cdrom))
                .transpose()
                .map_err(Error::KernelLoad)?
        } else {
            None
        };

        // Determine the native IRQ chip and CPU profile before allocating
        // vCPUs. Legacy full files use the boot profile. New full files
        // declare whether their IRQ chip lived in the kernel.
        #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
        if !matches!(
            construction,
            ConstructionMode::RestoreTarget
                | ConstructionMode::Checkpoint {
                    initialize_kvm_irqchip: false
                }
        ) && matches!(config.backend, BackendKind::Kvm)
        {
            let kvm_vm = vm
                .as_any()
                .downcast_ref::<KvmVm>()
                .ok_or_else(|| Error::InvalidConfig("expected KVM VM".to_string()))?;
            machine.init_vm(kvm_vm, &boot_info)?;
            if pc_discovery {
                kvm_vm.publish_pc_multiprocessor_tables(
                    guest_mem.memory(),
                    config.vcpus,
                    pc_boot_image.as_ref(),
                )?;
            }
        }
        // Emulator doesn't need VM-level initialization

        debug!("creating vCPUs");
        // Create vCPUs
        let mem_arc = Arc::new(guest_mem.memory().clone());
        let mut vcpus = Vec::with_capacity(config.vcpus as usize);
        let mut coordinator = coordinator::ExecutionCoordinator::new(usize::from(config.vcpus));
        let mut local_apics = Vec::with_capacity(config.vcpus as usize);
        for cpu_id in 0..config.vcpus {
            debug!(cpu_id, "creating vCPU");
            let mut vcpu: Box<dyn VCpu> = if let Some(create) = &create_external_cpu {
                create(mem_arc.clone(), timing_context.clone())?
            } else {
                vm.create_vcpu(cpu_id as u32, mem_arc.clone())?
            };
            if clock_mode.uses_retirement() && !vcpu.supports_stepping() {
                return Err(Error::InvalidConfig(
                    "retired VM clock requires single-instruction stepping for every vCPU".into(),
                ));
            }
            debug!(cpu_id, "created vCPU, setting initial state");

            // A fresh machine supplies its platform's initial CPU set. Resume
            // leaves captured registers and online/cursor state to publication.
            if !resume {
                if let Some(initial_state) = riscv_startup::boot_state(
                    &*vm,
                    &*machine,
                    guest_mem.memory(),
                    &boot_info,
                    &*vcpu,
                    config.vcpus,
                )? {
                    vcpu.set_state(&initial_state)?;
                    coordinator.online[usize::from(cpu_id)] = true;
                } else if config.hexagon_board == Some(crate::config::HexagonBoardKind::Monitor) {
                    // Secondary Monitor threads are present but stopped.
                    // MODECTL, not the host coordinator, gates the first fetch.
                    coordinator.online[usize::from(cpu_id)] = true;
                }
            }
            if cpu_id == 0 {
                if let Some(real_mode) = boot_info
                    .as_x86_64()
                    .and_then(|boot| boot.real_mode.as_ref())
                {
                    vcpu.attach_x86_64_bios(Some(real_mode.cdrom.clone()), real_mode.mem_bytes);
                }
            }
            #[cfg(feature = "debug")]
            if config.gdb_port.is_some() {
                vcpu.set_debugger_active(true);
            }

            // Share the PL011 console device with the vCPU so its memory
            // bridge services UART MMIO against the instance the VMM feeds.
            if let (Some(pl011), Some(base)) = (&pl011, serial_mmio_base) {
                vcpu.attach_pl011(base, pl011.clone());
            }
            if let Some(uart) = &s3c_uart {
                vcpu.attach_s3c_uart(uart.clone());
            }
            if let Some(rx) = &arm926_rx {
                vcpu.attach_arm926_console_rx(rx.clone());
            }

            let local_apic = if cpu_id == 0 {
                lapic.clone()
            } else {
                Arc::new(std::sync::Mutex::new(LocalApic::new(u32::from(cpu_id))))
            };
            if config.arch == ArchKind::X86_64 {
                local_apic
                    .lock()
                    .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
                    .enable_coordinated_delivery();
                vcpu.attach_local_apic(local_apic.clone());
                if let Some(pc) = &pc_devices {
                    vcpu.attach_ioapic(pc.ioapic.clone());
                    vcpu.attach_hpet(pc.hpet.clone());
                }
            }
            local_apics.push(local_apic);

            debug!(vcpu_id = cpu_id, "created vCPU");
            vcpus.push(vcpu);
        }

        // Register per-CPU LAPIC bank so concurrent `&self` MMIO dispatch routes
        // every vCPU to its own LocalApic without mutating MmioBus.
        if config.arch == ArchKind::X86_64 && !local_apics.is_empty() {
            let bank: Vec<Box<dyn crate::devices::bus::MmioDevice>> = local_apics
                .iter()
                .map(|apic| {
                    Box::new(LapicDevice::new(apic.clone()))
                        as Box<dyn crate::devices::bus::MmioDevice>
                })
                .collect();
            mmio_bus.register_per_cpu(
                MmioRange {
                    base: LAPIC_BASE,
                    len: LAPIC_SIZE,
                },
                bank,
            )?;
        }

        if pc_discovery {
            pc_firmware::publish(
                vm.as_ref(),
                guest_mem.memory(),
                config.vcpus,
                pc_devices.as_ref(),
                &local_apics,
                pc_boot_image.as_ref(),
            )?;
        }

        // Hand the PCI host bridge to the BSP's MMU so BAR-mapped MMIO in the
        // aperture is routed to PCI device handlers (emulator backend only; the
        // default VCpu::set_pci_bridge is a no-op for KVM/HVF). Only needed when
        // device models are actually attached.
        if config.pci_devices {
            if let Some(ref pci) = pci_bridge {
                for vcpu in &mut vcpus {
                    vcpu.set_pci_bridge(pci.clone(), PCI_MMIO_AP_BASE, PCI_MMIO_AP_END);
                }
            }
        }

        // Initialize GDB server if configured
        #[cfg(feature = "debug")]
        let (gdb_channels, gdb_thread) = if let Some(port) = config.gdb_port {
            let (gdb_ch, vmm_ch) = gdb::create_channels();
            let handle = gdb::spawn_owned_server(port, gdb_ch, config.wait_gdb)
                .map_err(|e| Error::InvalidConfig(format!("failed to start GDB server: {}", e)))?;
            (Some(vmm_ch), Some(handle))
        } else {
            (None, None)
        };

        #[cfg(not(feature = "debug"))]
        if config.gdb_port.is_some() {
            return Err(Error::InvalidConfig(
                "--gdb requires building with --features debug".to_string(),
            ));
        }

        // Capture the machine-defining config for embedding in checkpoints, and
        // resolve where hotkey/signal checkpoints will be written.
        let mut checkpoint_config = config.to_checkpoint();
        checkpoint_config.memory_bytes = guest_mem.size();
        let snapshot_out = config
            .snapshot_out
            .clone()
            .unwrap_or_else(|| std::path::PathBuf::from(DEFAULT_CHECKPOINT_FILE));

        let use_async_io = config.io_threads > 0
            && clock_mode == crate::timing::ClockMode::Wall
            && config.threading_mode != crate::config::ThreadingMode::Deterministic;
        let io_pool = if use_async_io {
            crate::devices::io_pool::AsyncIoPool::new(config.io_threads)?
        } else {
            crate::devices::io_pool::AsyncIoPool::sync()
        };

        let vcpu_kicks: Vec<Arc<crate::sync::VcpuKick>> = vcpus
            .iter()
            .map(|cpu| {
                cpu.kick_handle()
                    .unwrap_or_else(|| Arc::new(crate::sync::VcpuKick::new()))
            })
            .collect();

        if let Some(pci_devs) = &pci_devices {
            let irq_sink: Option<Arc<dyn crate::devices::pci::PciIrqSink>> =
                pc_devices.as_ref().map(|pc| {
                    Arc::new(pc_interrupts::PcPciIrqSink::new(
                        vm.clone(),
                        pc.ioapic.clone(),
                        pic.clone(),
                        local_apics.clone(),
                        vcpu_kicks.clone(),
                    )) as Arc<dyn crate::devices::pci::PciIrqSink>
                });
            pci_devs.attach_runtime_services(io_pool.handle(), irq_sink);
        }

        Ok(Vmm {
            timing_context,
            #[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
            intel_resume_clock: None,
            pci_devices,
            pc_devices,
            vm,
            backend_kind: config.backend,
            hvf_parallel_vcpus: config.hvf_parallel_vcpus,
            threading_mode: config.threading_mode,
            tso_policy: config.tso_policy,
            quantum: config.quantum,
            io_pool,
            guest_mem,
            io_bus: BusOwner::new(io_bus),
            mmio_bus: BusOwner::new(mmio_bus),
            serial,
            pl011,
            s3c_uart,
            arm926_rx,
            pit,
            pic,
            lapic,
            local_apics,
            vcpu_kicks,
            coordinator,
            vcpus,
            machine,
            boot_info,
            serial_mmio_base,
            serial_irq,
            #[cfg(feature = "debug")]
            gdb_channels,
            #[cfg(feature = "debug")]
            gdb_thread,
            #[cfg(feature = "debug")]
            gdb_single_step: false,
            #[cfg(feature = "debug")]
            debugger: debugger::State::default(),
            #[cfg(feature = "debug")]
            gdb_stopped: false,
            #[cfg(feature = "debug")]
            gdb_breakpoints: std::collections::HashSet::new(),
            #[cfg(feature = "debug")]
            wait_gdb: config.wait_gdb,
            snapshot_config: if config.snapshot_interval > 0 || !config.snapshot_at.is_empty() {
                Some(SnapshotConfig {
                    interval: config.snapshot_interval,
                    at_instructions: config.snapshot_at.clone(),
                    output_dir: config
                        .snapshot_dir
                        .as_ref()
                        .map(|p| p.to_string_lossy().to_string())
                        .unwrap_or_else(|| ".".to_string()),
                    prefix: "snapshot".to_string(),
                })
            } else {
                None
            },
            last_snapshot_insn: 0,
            checkpoint_config,
            snapshot_out,
        })
    }

    /// Bind this VM's timing domain in explicitly managed worker threads.
    /// Worker contexts are not inherited implicitly across thread creation.
    pub fn timing_context(&self) -> &Arc<crate::timing::TimingContext> {
        &self.timing_context
    }

    pub fn boot_info(&self) -> &BootInfo {
        &self.boot_info
    }

    pub fn retired_units(&self) -> u64 {
        self.coordinator.retired
    }

    pub fn arm926_input(&mut self, event: crate::host::board::Command) -> Result<()> {
        self.vcpus
            .first_mut()
            .ok_or_else(|| Error::InvalidConfig("no vCPU".into()))?
            .arm926_input(event)
    }

    pub fn guest_mem(&self) -> &GuestMemoryWrapper {
        &self.guest_mem
    }

    pub fn machine(&self) -> &dyn Machine {
        self.machine.as_ref()
    }

    /// Compatibility accessor for callers using the previous terminology.
    pub fn arch(&self) -> &dyn Machine {
        self.machine()
    }

    #[cfg(test)]
    fn capture_devices(&self) -> Result<DeviceState> {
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

    fn pc_powered_off(&self) -> bool {
        self.pc_devices.as_ref().is_some_and(|pc| pc.powered_off())
    }

    fn validate_base_snapshot_frontier(&self) -> Result<()> {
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

    fn validate_legacy_ipi_frontier(&self) -> Result<()> {
        if self.coordinator.pending_ipi.is_some() {
            return Err(Error::InvalidConfig(
                "pending x86 IPI delivery requires a complete snapshot bundle".into(),
            ));
        }
        Ok(())
    }

    fn validate_legacy_lapic_frontier(lapics: &[MutexGuard<'_, LocalApic>]) -> Result<()> {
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

    /// Write a checkpoint to the configured `--snapshot-out` path (default
    /// `./checkpoint.rxc`). Invoked from the `Ctrl-A s` console hotkey and the
    /// SIGUSR1 signal. The machine is effectively paused while this runs because
    /// the run loop is single-threaded — the vCPU is not executing during the
    /// poll phase where this is called.
    pub fn console_checkpoint(&self) {
        let insn = self.coordinator.retired;
        let path = self.snapshot_out.clone();
        info!(path = %path.display(), insn = insn, "checkpoint requested");
        match self.take_snapshot_bundle(insn) {
            Ok(snapshot) => match snapshot.save(&path) {
                Ok(()) => {
                    // \r\n so the message renders cleanly in raw terminal mode.
                    eprint!("\r\n[rax] checkpoint written: {}\r\n", path.display());
                    info!(summary = %snapshot.base().summary(), "checkpoint written");
                }
                Err(e) => eprint!("\r\n[rax] checkpoint save failed: {}\r\n", e),
            },
            Err(e) => eprint!("\r\n[rax] checkpoint capture failed: {}\r\n", e),
        }
    }

    /// Earliest unconsumed automatic checkpoint in the current count epoch.
    fn next_snapshot_insn(&self) -> Option<u64> {
        let config = self.snapshot_config.as_ref()?;
        let explicit = config
            .at_instructions
            .iter()
            .copied()
            .filter(|&at| at > self.last_snapshot_insn)
            .min();
        let periodic = if config.interval == 0 {
            None
        } else {
            self.last_snapshot_insn.checked_add(config.interval)
        };
        explicit.into_iter().chain(periodic).min()
    }

    /// Check if we should take a snapshot and do so if needed
    fn maybe_snapshot(&mut self, insn_count: u64) -> Result<()> {
        let Some(config) = &self.snapshot_config else {
            return Ok(());
        };
        if insn_count % 1_000_000_000 == 0 {
            eprintln!(
                "[SNAPSHOT] insn_count={} interval={} at={:?}",
                insn_count, config.interval, config.at_instructions
            );
        }
        if self
            .next_snapshot_insn()
            .is_none_or(|next| next > insn_count)
        {
            return Ok(());
        }
        let filename = config.filename(insn_count);
        // The file records its own completed write boundary. Publish it into
        // the live VM only after the write succeeds.
        let snapshot = self.capture_snapshot_bundle(insn_count, Some(insn_count))?;
        info!(
            filename = %filename,
            insn_count = insn_count,
            summary = %snapshot.base().summary(),
            "saving snapshot"
        );
        snapshot.save(&filename)?;
        self.last_snapshot_insn = insn_count;

        Ok(())
    }
}

mod backend_transaction;
mod checkpoint_capture;
mod checkpoint_restore;
mod clock;
mod coordinator;
#[cfg(feature = "debug")]
mod debugger;
#[cfg(feature = "debug")]
mod debugger_control;
#[cfg(feature = "debug")]
mod debugger_memory;
mod execution;
mod lapic;
mod mmio;
mod parallel;
mod pc_firmware;
mod pc_interrupts;
mod port_io;
mod riscv_startup;

#[cfg(feature = "debug")]
impl Drop for Vmm {
    fn drop(&mut self) {
        // Cancel pending owner-response waits before joining the transport.
        // Guest/backend resources remain alive until this shutdown completes.
        drop(self.gdb_channels.take());
        drop(self.gdb_thread.take());
    }
}

// These tests build machines or saved records for more than one guest.
#[cfg(all(test, feature = "all-guests"))]
mod aarch64_cluster_tests;
#[cfg(all(test, feature = "all-guests"))]
mod backend_context_tests;
#[cfg(all(test, feature = "all-guests"))]
mod bundle_tests;
#[cfg(all(test, feature = "all-guests"))]
mod checkpoint_tests;
#[cfg(all(test, feature = "all-guests"))]
mod clock_tests;
#[cfg(all(test, feature = "all-guests"))]
mod cortex_m_context_tests;
#[cfg(all(test, feature = "all-guests"))]
mod cpu_identity_tests;
#[cfg(all(test, feature = "all-guests"))]
mod cpu_set_tests;
#[cfg(all(test, feature = "all-guests"))]
mod execution_tests;
#[cfg(all(test, feature = "all-guests", feature = "debug"))]
mod gdb_lifecycle_tests;
#[cfg(all(test, feature = "all-guests", feature = "debug"))]
mod gdb_smp_tests;
#[cfg(all(test, feature = "all-guests"))]
mod gsc_bounded_tests;
#[cfg(all(test, feature = "all-guests"))]
mod gsc_context_tests;
#[cfg(all(test, feature = "all-guests"))]
mod hexagon_context_tests;
#[cfg(all(test, feature = "all-guests"))]
mod lapic_clock_tests;
#[cfg(all(test, feature = "all-guests"))]
mod lapic_priority_tests;
#[cfg(all(test, feature = "all-guests"))]
mod lapic_tests;
#[cfg(all(test, feature = "all-guests"))]
mod mmio_rmw_tests;
#[cfg(all(
    test,
    feature = "all-guests",
    feature = "hvf",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod native_checkpoint_tests;
#[cfg(all(
    test,
    feature = "all-guests",
    feature = "hvf",
    target_os = "macos",
    target_arch = "x86_64"
))]
mod native_intel_checkpoint_tests;
#[cfg(all(test, feature = "all-guests"))]
mod native_mmio_tests;
#[cfg(all(test, feature = "all-guests"))]
mod native_scheduling_tests;
#[cfg(all(test, feature = "all-guests"))]
mod pc_firmware_tests;
#[cfg(all(test, feature = "all-guests"))]
mod pc_owned_capture_tests;
#[cfg(all(test, feature = "all-guests"))]
mod resume_tests;
#[cfg(all(test, feature = "all-guests"))]
mod riscv_clint_tests;
#[cfg(all(test, feature = "all-guests"))]
mod riscv_context_tests;
#[cfg(all(test, feature = "all-guests"))]
mod riscv_plic_tests;
#[cfg(all(test, feature = "all-guests"))]
mod riscv_startup_tests;
#[cfg(all(test, feature = "all-guests"))]
mod riscv_supervisor_irq_tests;
#[cfg(all(test, feature = "all-guests"))]
mod riscv_trap_tests;
#[cfg(all(test, feature = "all-guests"))]
mod rtc_clock_tests;
#[cfg(all(test, feature = "all-guests"))]
mod s5l_bounded_tests;
#[cfg(all(test, feature = "all-guests"))]
mod s5l_context_tests;
#[cfg(all(test, feature = "all-guests"))]
mod storage_tests;
#[cfg(all(test, feature = "all-guests"))]
mod x86_context_tests;
