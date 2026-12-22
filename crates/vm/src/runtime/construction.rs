//! Building a machine for boot or restore, before any processor runs.
use super::devices::{PCI_MMIO_AP_END, PitDevice};
use super::interrupts::pc::PcPciIrqSink;
use super::startup::{pc_firmware, riscv};
use super::*;
use crate::backend;
use crate::devices::bus::{IoRange, SharedIoDevice};
use crate::devices::lapic::LapicDevice;
use crate::devices::pci::{PCI_CONFIG_ADDRESS, PciStub};
use crate::devices::pic::{MasterPicDevice, SlavePicDevice};
use crate::devices::pl011::Pl011MmioDevice;
use crate::devices::serial::SerialMmioDevice;
use crate::machine::{ArmBootInfo, HexagonBootInfo, RiscVBootInfo, X86_64BootInfo};
use crate::snapshot::DEFAULT_CHECKPOINT_FILE;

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

type CreateCpu = dyn Fn(
    Arc<vm_memory::GuestMemoryMmap>,
    Arc<crate::timing::TimingContext>,
) -> Result<Box<dyn VCpu>>;

/// A board from outside the machine factory, with the CPU wired to its devices.
struct ExternalPlatform {
    machine: Box<dyn Machine>,
    create_cpu: Box<CreateCpu>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ConstructionMode {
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

    pub(super) fn build(config: VmConfig, construction: ConstructionMode) -> Result<Self> {
        let mode = config.clock_mode.unwrap_or(crate::timing::ClockMode::Wall);
        Self::build_with_contexts(config, construction, None, mode)
    }

    pub(super) fn build_with_contexts(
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
                let memory = Arc::new(guest_mem.memory().clone());
                pci_devices = Some(if detached_media {
                    PciDevices::attach_detached(&pci, memory)?
                } else {
                    PciDevices::attach(&pci, memory, &config.storage)?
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
                if let Some(initial_state) = riscv::boot_state(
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
                    Arc::new(PcPciIrqSink::new(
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
}
