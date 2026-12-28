//! CLI configuration input, resolved VM configuration, and checkpoint metadata.

use super::file::FileConfig;
use super::kinds::{
    Aarch32Isa, Aarch64Isa, ArchKind, Arm32BoardKind, BackendKind, CortexMIsa, CortexRIsa,
    Endianness, HexagonBoardKind, HexagonIsa, ThreadingMode, TsoPolicy,
};
use super::values::{Address, MemorySize};
use super::{ImageAccess, ImageAttachment, StorageConfig};
use crate::memory::validate_guest_memory_size;
pub use rax_config::CheckpointConfig;
use rax_core::error::{Error, Result};
use rax_core::timing::ClockMode;
use std::path::{Path, PathBuf};

const MIN_MEM_MIB: u64 = 128;
const DEFAULT_VCPUS: u8 = 1;
/// Default kernel command line for emulator boot.
/// Includes timing options for stable emulation:
/// - tsc=reliable: Don't recalibrate TSC (we provide a stable virtual TSC)
/// - nohz=off: Disable tickless mode (simplifies timer handling)
/// - clocksource=tsc: Use TSC as clock source (its source is the selected VM clock)
const DEFAULT_CMDLINE: &str =
    "console=ttyS0 earlyprintk=serial,ttyS0,115200 nokaslr tsc=reliable nohz=off clocksource=tsc";
/// Default kernel command line for AArch64 guests: PL011 console at the virt
/// machine UART base.
const DEFAULT_CMDLINE_AARCH64: &str = "console=ttyAMA0 earlycon=pl011,mmio32,0x09000000";
/// Default kernel command line for ARM926EJ-S Versatile/PB & Integrator/CP PL011 UART0.
const DEFAULT_CMDLINE_ARMV5TEJ: &str = "console=ttyAMA0,115200";

#[derive(Clone, Debug, Default)]
pub struct CliConfig {
    pub arch: Option<ArchKind>,
    pub backend: Option<BackendKind>,
    pub memory: Option<MemorySize>,
    pub vcpus: Option<u8>,
    pub hvf_parallel_vcpus: Option<bool>,
    pub threading_mode: Option<ThreadingMode>,
    pub tso_policy: Option<TsoPolicy>,
    pub io_threads: Option<usize>,
    pub quantum: Option<u64>,
    pub clock_mode: Option<ClockMode>,
    pub kernel: Option<PathBuf>,
    pub initrd: Option<PathBuf>,
    pub cmdline: Option<String>,
    // Hexagon options
    pub hexagon_board: Option<HexagonBoardKind>,
    pub hexagon_isa: Option<HexagonIsa>,
    pub hexagon_endian: Option<Endianness>,
    pub hexagon_entry: Option<Address>,
    pub hexagon_load_addr: Option<Address>,
    // ARM options
    pub aarch64_isa: Option<Aarch64Isa>,
    pub aarch32_isa: Option<Aarch32Isa>,
    pub arm_board: Option<Arm32BoardKind>,
    pub cortexm_isa: Option<CortexMIsa>,
    pub cortexr_isa: Option<CortexRIsa>,
    pub arm_entry: Option<Address>,
    pub arm_load_addr: Option<Address>,
    pub arm_dtb: Option<PathBuf>,
    // Debug/profiling options
    pub trace: Option<PathBuf>,
    /// GDB server port (enables GDB server when set).
    pub gdb_port: Option<u16>,
    /// Wait for GDB connection before starting.
    pub wait_gdb: bool,
    /// Snapshot interval (take snapshot every N instructions, 0 = disabled)
    pub snapshot_interval: u64,
    /// Take snapshot at specific instruction counts (comma-separated)
    pub snapshot_at: Vec<u64>,
    /// Directory to save snapshots
    pub snapshot_dir: Option<PathBuf>,
    /// Snapshot file to resume from
    pub resume: Option<PathBuf>,
    /// Checkpoint (.rxc) file to resume the whole machine from.
    pub checkpoint: Option<PathBuf>,
    /// Output path for checkpoints triggered by hotkey/signal (default
    /// `./checkpoint.rxc` relative to the working directory).
    pub snapshot_out: Option<PathBuf>,
    /// Enable instruction profiling
    pub profile: bool,
    /// JSON output path for profiling results
    pub profile_output: Option<PathBuf>,
    /// Live profiling stats interval (instructions)
    pub profile_interval: Option<u64>,
    /// Attach the optional PCI device models behind the host bridge.
    pub pci_devices: bool,
    pub nvme_image: Option<PathBuf>,
    pub nvme_image_mode: Option<ImageAccess>,
    pub nvme_image_limit: Option<MemorySize>,
    pub ahci_image: Option<PathBuf>,
    pub ahci_image_mode: Option<ImageAccess>,
    pub ahci_image_limit: Option<MemorySize>,
    // PC real-firmware options
    pub bios: Option<PathBuf>,
    pub vga_bios: Option<PathBuf>,
    pub ide_image: Option<PathBuf>,
    pub ide_image_mode: Option<ImageAccess>,
    pub ide_image_limit: Option<MemorySize>,
    pub cdrom: Option<PathBuf>,
    pub boot_order: Option<String>,
    pub no_reboot: bool,
    pub debugcon: Option<PathBuf>,
    pub debugcon_port: Option<u16>,
}

#[derive(Clone, Debug)]
pub struct VmConfig {
    pub arch: ArchKind,
    pub backend: BackendKind,
    pub memory: MemorySize,
    pub vcpus: u8,
    /// Host scheduling policy for Intel HVF, explicitly selected on resume.
    pub hvf_parallel_vcpus: bool,
    /// Host threading policy for multi-vCPU execution (`Auto`, `Parallel`, `Deterministic`).
    pub threading_mode: ThreadingMode,
    /// Cross-ISA TSO policy for x86-64 guests on AArch64 hosts.
    pub tso_policy: TsoPolicy,
    /// Worker thread count for asynchronous DMA/storage I/O (0 = inline sync).
    pub io_threads: usize,
    /// Retirement budget per scheduling quantum (instructions / packets).
    pub quantum: u64,
    /// Optional explicit clock mode override (defaults to `ClockMode::Wall`).
    pub clock_mode: Option<ClockMode>,
    pub kernel: PathBuf,
    pub initrd: Option<PathBuf>,
    pub cmdline: String,
    // Hexagon options
    /// None selects flat memory for a cold boot and the stored profile on resume.
    pub hexagon_board: Option<HexagonBoardKind>,
    pub hexagon_isa: HexagonIsa,
    pub hexagon_endian: Endianness,
    pub hexagon_entry: Option<Address>,
    pub hexagon_load_addr: Option<Address>,
    // ARM options
    pub aarch64_isa: Aarch64Isa,
    pub aarch32_isa: Aarch32Isa,
    pub arm_board: Option<Arm32BoardKind>,
    pub cortexm_isa: CortexMIsa,
    pub cortexr_isa: CortexRIsa,
    pub arm_entry: Option<Address>,
    pub arm_load_addr: Option<Address>,
    pub arm_dtb: Option<PathBuf>,
    // Debug/profiling options
    pub trace: Option<PathBuf>,
    /// GDB server port (enables GDB server when set).
    pub gdb_port: Option<u16>,
    /// Wait for GDB connection before starting.
    pub wait_gdb: bool,
    /// Snapshot interval (take snapshot every N instructions, 0 = disabled)
    pub snapshot_interval: u64,
    /// Take snapshot at specific instruction counts
    pub snapshot_at: Vec<u64>,
    /// Directory to save snapshots
    pub snapshot_dir: Option<PathBuf>,
    /// Snapshot file to resume from
    pub resume: Option<PathBuf>,
    /// Checkpoint (.rxc) file to resume the whole machine from.
    pub checkpoint: Option<PathBuf>,
    /// Output path for checkpoints triggered by hotkey/signal.
    pub snapshot_out: Option<PathBuf>,
    /// Enable instruction profiling
    pub profile: bool,
    /// JSON output path for profiling results
    pub profile_output: Option<PathBuf>,
    /// Live profiling stats interval (instructions)
    pub profile_interval: Option<u64>,
    /// Attach the optional PCI device models behind the host bridge. Off by
    /// default so the default machine (and its verified boot) is unchanged.
    pub pci_devices: bool,
    pub storage: StorageConfig,
    // PC real-firmware options
    pub bios: Option<PathBuf>,
    pub vga_bios: Option<PathBuf>,
    pub ide_primary: Option<ImageAttachment>,
    pub cdrom: Option<ImageAttachment>,
    pub boot_order: Option<String>,
    pub no_reboot: bool,
    pub debugcon: Option<PathBuf>,
    pub debugcon_port: u16,
}

/// Sniff the guest architecture from the kernel image: the ARM64 `Image`
/// magic, or an ELF `e_machine`. Returns None when the format is unknown
/// (e.g. an x86 bzImage), letting the caller fall back to the default.
fn detect_arch_from_kernel(kernel: &Path) -> Option<ArchKind> {
    use std::io::Read;

    let mut head = [0u8; 64];
    let mut f = std::fs::File::open(kernel).ok()?;
    let n = f.read(&mut head).ok()?;
    let head = &head[..n];

    // ARM64 Linux Image: "ARM\x64" magic at offset 56.
    if n >= 60 && u32::from_le_bytes(head[56..60].try_into().unwrap()) == 0x644D_5241 {
        return Some(ArchKind::Aarch64);
    }
    if head.starts_with(b"\x7fELF") && n >= 20 {
        return match u16::from_le_bytes(head[18..20].try_into().unwrap()) {
            62 => Some(ArchKind::X86_64),
            183 => Some(ArchKind::Aarch64),
            243 => Some(ArchKind::Riscv64),
            164 => Some(ArchKind::Hexagon),
            40 => Some(ArchKind::Armv7a),
            _ => None,
        };
    }
    None
}

/// Pick a backend suited to the guest architecture when none was requested.
/// AArch64 defaults to the software emulator everywhere; on Apple Silicon,
/// `--backend hvf` selects near-native Hypervisor.framework instead.
fn default_backend_for(arch: ArchKind) -> BackendKind {
    match arch {
        ArchKind::X86_64 => BackendKind::default(),
        _ => BackendKind::Emulator,
    }
}

impl VmConfig {
    pub fn from_sources(cli: CliConfig, file: Option<FileConfig>) -> Result<Self> {
        let file = file.unwrap_or_default();
        let storage = super::storage::from_sources(&cli, &file)?;
        let (ide_primary, cdrom) = super::storage::resolve_ide_and_cdrom(&cli, &file)?;
        let pci_devices = cli.pci_devices || file.pci_devices.unwrap_or(storage.has_images());
        let bios = cli.bios.or(file.bios);
        let vga_bios = cli.vga_bios.or(file.vga_bios);
        let boot_order = cli.boot_order.or(file.boot_order);
        let no_reboot = cli.no_reboot || file.no_reboot.unwrap_or(false);
        let debugcon = cli.debugcon.or(file.debugcon);
        let debugcon_port = cli
            .debugcon_port
            .or(file.debugcon_port)
            .unwrap_or(rax_devices::serial::debug::PORT_BASE);
        let kernel = match cli.kernel.or(file.kernel) {
            Some(path) => path,
            None if bios.is_some() => PathBuf::new(),
            None => return Err(Error::InvalidConfig("kernel path is required".to_string())),
        };
        let hexagon_board = cli.hexagon_board.or(file.hexagon_board);
        let comet = hexagon_board == Some(HexagonBoardKind::Comet);
        let arch = cli
            .arch
            .or(file.arch)
            .or(hexagon_board.map(|_| ArchKind::Hexagon))
            .or_else(|| bios.as_ref().map(|_| ArchKind::X86_64))
            .or_else(|| {
                let detected = detect_arch_from_kernel(&kernel);
                if let Some(a) = detected {
                    tracing::info!(arch = ?a, "auto-detected guest architecture from kernel image");
                }
                detected
            })
            .unwrap_or_default();
        let backend = cli.backend.or(file.backend).unwrap_or_else(|| {
            if bios.is_some() {
                BackendKind::Emulator
            } else {
                default_backend_for(arch)
            }
        });
        let memory = cli.memory.or(file.memory).unwrap_or_else(|| {
            if comet || arch == ArchKind::Armv5tej {
                MemorySize(128 << 20)
            } else {
                MemorySize::default()
            }
        });
        let vcpus = cli.vcpus.or(file.vcpus).unwrap_or(DEFAULT_VCPUS);
        let initrd = cli.initrd.or(file.initrd);
        let cmdline = cli.cmdline.or(file.cmdline).unwrap_or_else(|| {
            match arch {
                ArchKind::Hexagon if comet => "",
                ArchKind::Aarch64 => DEFAULT_CMDLINE_AARCH64,
                ArchKind::Armv5tej => DEFAULT_CMDLINE_ARMV5TEJ,
                _ => DEFAULT_CMDLINE,
            }
            .to_string()
        });
        // Hexagon options
        let hexagon_isa = cli.hexagon_isa.or(file.hexagon_isa).unwrap_or_default();
        let hexagon_endian = cli
            .hexagon_endian
            .or(file.hexagon_endian)
            .unwrap_or_default();
        let hexagon_entry = cli.hexagon_entry.or(file.hexagon_entry);
        let hexagon_load_addr = cli.hexagon_load_addr.or(file.hexagon_load_addr);
        // ARM options
        let aarch64_isa = cli.aarch64_isa.or(file.aarch64_isa).unwrap_or_default();
        let aarch32_isa = cli
            .aarch32_isa
            .or(file.aarch32_isa)
            .unwrap_or_else(|| Aarch32Isa::default_for_arch(arch));
        let arm_board = cli.arm_board.or(file.arm_board);
        let cortexm_isa = cli.cortexm_isa.or(file.cortexm_isa).unwrap_or_default();
        let cortexr_isa = cli.cortexr_isa.or(file.cortexr_isa).unwrap_or_default();
        let arm_entry = cli.arm_entry.or(file.arm_entry);
        let arm_load_addr = cli.arm_load_addr.or(file.arm_load_addr);
        let arm_dtb = cli.arm_dtb.or(file.arm_dtb);

        let config = VmConfig {
            arch,
            backend,
            memory,
            vcpus,
            hvf_parallel_vcpus: cli
                .hvf_parallel_vcpus
                .or(file.hvf_parallel_vcpus)
                .unwrap_or(false),
            threading_mode: cli
                .threading_mode
                .or(file.threading_mode)
                .unwrap_or_default(),
            tso_policy: cli.tso_policy.or(file.tso_policy).unwrap_or_default(),
            io_threads: cli.io_threads.or(file.io_threads).unwrap_or(2),
            quantum: cli
                .quantum
                .or(file.quantum)
                .unwrap_or(crate::vcpu::DEFAULT_RETIREMENT_QUANTUM),
            clock_mode: cli.clock_mode.or(file.clock_mode),
            kernel,
            initrd,
            cmdline,
            hexagon_board,
            hexagon_isa,
            hexagon_endian,
            hexagon_entry,
            hexagon_load_addr,
            aarch64_isa,
            aarch32_isa,
            arm_board,
            cortexm_isa,
            cortexr_isa,
            arm_entry,
            arm_load_addr,
            arm_dtb,
            trace: cli.trace,
            gdb_port: cli.gdb_port,
            wait_gdb: cli.wait_gdb,
            snapshot_interval: cli.snapshot_interval,
            snapshot_at: cli.snapshot_at,
            snapshot_dir: cli.snapshot_dir,
            resume: cli.resume,
            checkpoint: cli.checkpoint,
            snapshot_out: cli.snapshot_out,
            profile: cli.profile,
            profile_output: cli.profile_output,
            profile_interval: cli.profile_interval,
            pci_devices,
            storage,
            bios,
            vga_bios,
            ide_primary,
            cdrom,
            boot_order,
            no_reboot,
            debugcon,
            debugcon_port,
        };

        config.validate()?;
        Ok(config)
    }

    /// Build a config to resume a machine from a checkpoint's embedded config,
    /// applying CLI overrides (CLI takes precedence over the embedded values).
    ///
    /// Unlike [`from_sources`](Self::from_sources) this does NOT require the
    /// kernel/initrd to exist on disk: the entire machine image is restored from
    /// the checkpoint, so the embedded kernel path is informational only. The
    /// user may still override any field (memory size, cmdline, even the arch)
    /// — including in ways that will not work — which is intentional.
    pub fn from_checkpoint(
        cp: CheckpointConfig,
        cli: CliConfig,
        checkpoint_memory_size: u64,
    ) -> Result<Self> {
        Self::from_checkpoint_inner(cp, cli, checkpoint_memory_size, false)
    }

    /// Resolve recorded configuration with CLI overrides while admitting image
    /// metadata only when the bundle represents complete PCI endpoint/media state.
    pub fn from_checkpoint_bundle(
        bundle: &crate::snapshot::SnapshotBundle,
        cli: CliConfig,
    ) -> Result<Self> {
        let base = bundle.base();
        bundle.validate_complete()?;
        let mut cli = cli;
        cli.hexagon_board = rax_backend::emulator::hexagon::resume_board(
            base.config.arch,
            cli.hexagon_board,
            bundle.backend_contexts(),
        )?;
        Self::from_checkpoint_inner(
            base.config.clone(),
            cli,
            base.memory_size,
            bundle.pci().is_some_and(|p| p.has_endpoints()),
        )
    }
    fn from_checkpoint_inner(
        cp: CheckpointConfig,
        cli: CliConfig,
        checkpoint_memory_size: u64,
        stored_media: bool,
    ) -> Result<Self> {
        if cp.memory_bytes != checkpoint_memory_size {
            return Err(Error::InvalidConfig(format!(
                "checkpoint config memory_bytes ({}) does not match snapshot memory_size ({})",
                cp.memory_bytes, checkpoint_memory_size
            )));
        }

        let storage = super::storage::from_checkpoint(&cp.storage, &cli)?;
        let config = VmConfig {
            arch: cli.arch.unwrap_or(cp.arch),
            backend: cli.backend.unwrap_or(cp.backend),
            memory: cli.memory.unwrap_or(MemorySize(cp.memory_bytes)),
            vcpus: cli.vcpus.unwrap_or(cp.vcpus),
            hvf_parallel_vcpus: cli.hvf_parallel_vcpus.unwrap_or(false),
            threading_mode: cli.threading_mode.unwrap_or_default(),
            tso_policy: cli.tso_policy.unwrap_or_default(),
            io_threads: cli.io_threads.unwrap_or(2),
            quantum: cli
                .quantum
                .unwrap_or(crate::vcpu::DEFAULT_RETIREMENT_QUANTUM),
            clock_mode: cli.clock_mode,
            kernel: cli.kernel.unwrap_or(cp.kernel),
            initrd: cli.initrd.or(cp.initrd),
            cmdline: cli.cmdline.unwrap_or(cp.cmdline),
            hexagon_board: cli.hexagon_board,
            hexagon_isa: cli.hexagon_isa.unwrap_or(cp.hexagon_isa),
            hexagon_endian: cli.hexagon_endian.unwrap_or(cp.hexagon_endian),
            hexagon_entry: cli.hexagon_entry.or(cp.hexagon_entry.map(Address)),
            hexagon_load_addr: cli.hexagon_load_addr.or(cp.hexagon_load_addr.map(Address)),
            aarch64_isa: cli.aarch64_isa.unwrap_or(cp.aarch64_isa),
            aarch32_isa: cli.aarch32_isa.unwrap_or(cp.aarch32_isa),
            arm_board: cli.arm_board,
            cortexm_isa: cli.cortexm_isa.unwrap_or(cp.cortexm_isa),
            cortexr_isa: cli.cortexr_isa.unwrap_or(cp.cortexr_isa),
            arm_entry: cli.arm_entry.or(cp.arm_entry.map(Address)),
            arm_load_addr: cli.arm_load_addr.or(cp.arm_load_addr.map(Address)),
            arm_dtb: cli.arm_dtb.or(cp.arm_dtb),
            trace: cli.trace,
            gdb_port: cli.gdb_port,
            wait_gdb: cli.wait_gdb,
            snapshot_interval: cli.snapshot_interval,
            snapshot_at: cli.snapshot_at,
            snapshot_dir: cli.snapshot_dir,
            resume: cli.resume,
            checkpoint: cli.checkpoint,
            snapshot_out: cli.snapshot_out,
            profile: cli.profile,
            profile_output: cli.profile_output,
            profile_interval: cli.profile_interval,
            pci_devices: cli.pci_devices || cp.pci_devices || storage.has_images(),
            storage,
            bios: cli
                .bios
                .or_else(|| cp.firmware.as_ref().map(|f| f.bios.clone())),
            vga_bios: cli
                .vga_bios
                .or_else(|| cp.firmware.as_ref().and_then(|f| f.vga_bios.clone())),
            ide_primary: None,
            cdrom: None,
            boot_order: cli
                .boot_order
                .or_else(|| cp.firmware.as_ref().and_then(|f| f.boot_order.clone())),
            no_reboot: cli.no_reboot || cp.firmware.as_ref().is_some_and(|f| f.no_reboot),
            debugcon: cli.debugcon,
            debugcon_port: cli.debugcon_port.unwrap_or_else(|| {
                cp.firmware
                    .as_ref()
                    .map_or(rax_devices::serial::debug::PORT_BASE, |f| f.debugcon_port)
            }),
        };
        config.validate_inner(false, stored_media)?;
        Ok(config)
    }

    /// Capture the machine-defining portion of this config for embedding in a
    /// checkpoint.
    pub fn to_checkpoint(&self) -> CheckpointConfig {
        CheckpointConfig {
            arch: self.arch,
            backend: self.backend,
            memory_bytes: self.memory.bytes(),
            vcpus: self.vcpus,
            kernel: self.kernel.clone(),
            initrd: self.initrd.clone(),
            cmdline: self.cmdline.clone(),
            hexagon_isa: self.hexagon_isa,
            hexagon_endian: self.hexagon_endian,
            hexagon_entry: self.hexagon_entry.map(|a| a.raw()),
            hexagon_load_addr: self.hexagon_load_addr.map(|a| a.raw()),
            aarch64_isa: self.aarch64_isa,
            aarch32_isa: self.aarch32_isa,
            cortexm_isa: self.cortexm_isa,
            cortexr_isa: self.cortexr_isa,
            arm_entry: self.arm_entry.map(|a| a.raw()),
            arm_load_addr: self.arm_load_addr.map(|a| a.raw()),
            arm_dtb: self.arm_dtb.clone(),
            pci_devices: self.pci_devices,
            storage: self.storage.clone(),
            firmware: self
                .bios
                .as_ref()
                .map(|bios| rax_config::PcFirmwareCheckpointConfig {
                    bios: bios.clone(),
                    vga_bios: self.vga_bios.clone(),
                    boot_order: self.boot_order.clone(),
                    no_reboot: self.no_reboot,
                    debugcon_port: self.debugcon_port,
                }),
        }
    }

    /// Select only clock modes whose retirement source the backend implements.
    /// This check precedes host backend, device and memory construction.
    pub(crate) fn validate_clock_mode(&self, mode: ClockMode) -> Result<()> {
        if mode.uses_retirement() && self.threading_mode == ThreadingMode::Parallel {
            return Err(Error::InvalidConfig(
                "parallel threading mode is incompatible with deterministic retired clock mode"
                    .into(),
            ));
        }
        validate_clock_mode(self.backend, self.arch, mode)
    }

    pub fn validate(&self) -> Result<()> {
        self.validate_inner(true, false)
    }

    /// Validate a config used to resume from a checkpoint. Identical to
    /// [`validate`](Self::validate) except it does NOT require the kernel/initrd
    /// files to exist on disk — when resuming, the machine image (including the
    /// kernel that was loaded into RAM) comes from the checkpoint itself.
    pub fn validate_resume(&self) -> Result<()> {
        self.validate_inner(false, false)
    }

    /// Validate resume configuration without requiring source paths when the
    /// actual bundle contains the represented endpoint/media state.
    /// Multi-vCPU resume requires the saved scheduler and local controllers.
    pub fn validate_resume_bundle(&self, bundle: &crate::snapshot::SnapshotBundle) -> Result<()> {
        bundle.validate_complete()?;
        validate_checkpoint_clock(self.backend, bundle)?;

        self.validate_inner(false, bundle.pci().is_some_and(|p| p.has_endpoints()))?;
        let base = bundle.base();
        if self.arch != base.config.arch {
            return Err(Error::InvalidConfig(
                "checkpoint architecture does not match target machine".to_string(),
            ));
        }
        base.config.validate_aarch32_isa(self.aarch32_isa)?;
        self.resume_hexagon_board(bundle)?;
        // validate_inner already checked overflow and the supported byte limit.
        let allocated = crate::memory::align_up(self.memory.bytes(), crate::memory::PAGE_SIZE);
        if allocated != base.memory_size {
            return Err(Error::InvalidConfig(
                "checkpoint RAM extent does not match target machine".to_string(),
            ));
        }
        if self.vcpus != base.config.vcpus {
            return Err(Error::InvalidConfig(
                "checkpoint CPU count does not match target machine".to_string(),
            ));
        }
        if self.vcpus > 1 {
            if bundle.cpus().is_none() {
                return Err(Error::InvalidConfig(
                    "checkpoint is missing additional CPU state".to_string(),
                ));
            }
            if bundle.execution().is_none() {
                return Err(Error::InvalidConfig(
                    "SMP checkpoint is missing execution coordinator state".to_string(),
                ));
            }
        }
        if self.pci_devices != base.config.pci_devices {
            return Err(Error::InvalidConfig(
                "checkpoint PCI topology does not match target machine".to_string(),
            ));
        }
        for (source, target) in [
            (&base.config.storage.nvme, &self.storage.nvme),
            (&base.config.storage.ahci, &self.storage.ahci),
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
        if bundle.physical_memory().is_some()
            && (self.arch == ArchKind::X86_64) != bundle.pci().is_some()
        {
            return Err(Error::InvalidConfig(
                "checkpoint PCI component does not match target machine".to_string(),
            ));
        }
        Ok(())
    }
    fn validate_inner(&self, check_files: bool, stored_media: bool) -> Result<()> {
        rax_backend::emulator::require_guest(self.arch)?;
        self.storage.validate_metadata()?;
        if self.storage.has_images() && (self.arch != ArchKind::X86_64 || !self.pci_devices) {
            return Err(Error::InvalidConfig(
                "configured NVMe/AHCI images require x86 PCI devices".to_string(),
            ));
        }
        if !check_files && self.storage.has_images() && !stored_media {
            return Err(Error::InvalidConfig(
                "image-backed checkpoint resume requires complete device/media state".to_string(),
            ));
        }
        if self.vcpus == 0 {
            return Err(Error::InvalidConfig("vcpus must be at least 1".to_string()));
        }
        if self.quantum == 0 {
            return Err(Error::InvalidConfig(
                "quantum must be at least 1".to_string(),
            ));
        }
        if let Some(mode) = self.clock_mode {
            self.validate_clock_mode(mode)?;
        }
        if self.hvf_parallel_vcpus
            && (self.backend != BackendKind::Hvf
                || !matches!(self.arch, ArchKind::X86_64 | ArchKind::Aarch64))
        {
            return Err(Error::InvalidConfig(
                "parallel HVF vCPUs require an x86-64 or AArch64 HVF guest".into(),
            ));
        }
        let min_mem_bytes = MIN_MEM_MIB << 20;
        if self.memory.bytes() < min_mem_bytes {
            return Err(Error::InvalidConfig(format!(
                "memory must be at least {MIN_MEM_MIB} MiB"
            )));
        }
        if self.arch == ArchKind::Armv5tej && self.memory.bytes() > 0x1000_0000 {
            return Err(Error::InvalidConfig(
                "ARM926 board RAM overlaps MMIO above 256 MiB".into(),
            ));
        }
        validate_guest_memory_size(self.memory.bytes())?;
        if let Some(ref bios) = self.bios {
            if self.arch != ArchKind::X86_64 {
                return Err(Error::InvalidConfig(
                    "--bios is supported only for --arch x86-64".into(),
                ));
            }
            if self.backend != BackendKind::Emulator {
                return Err(Error::InvalidConfig(
                    "--bios is currently supported only with --backend emulator".into(),
                ));
            }
            if !self.kernel.as_os_str().is_empty() {
                return Err(Error::InvalidConfig(
                    "--bios and --kernel cannot be combined".into(),
                ));
            }
            if check_files {
                if !bios.is_file() {
                    return Err(Error::InvalidConfig(format!(
                        "BIOS ROM not found: {}",
                        bios.display()
                    )));
                }
                let len = std::fs::metadata(bios)?.len() as usize;
                if !len.is_power_of_two()
                    || !(rax_devices::pc_firmware::MIN_BIOS_ROM_BYTES
                        ..=rax_devices::pc_firmware::MAX_BIOS_ROM_BYTES)
                        .contains(&len)
                {
                    return Err(Error::InvalidConfig(format!(
                        "BIOS ROM size ({len} bytes) must be a power of two between 64 KiB and 4 MiB"
                    )));
                }
            }
        } else if check_files && !self.kernel.exists() {
            return Err(Error::InvalidConfig(format!(
                "kernel not found: {}",
                self.kernel.display()
            )));
        }
        if let Some(ref vga_bios) = self.vga_bios {
            if self.bios.is_none() {
                return Err(Error::InvalidConfig("--vga-bios requires --bios".into()));
            }
            if check_files {
                if !vga_bios.is_file() {
                    return Err(Error::InvalidConfig(format!(
                        "VGA BIOS ROM not found: {}",
                        vga_bios.display()
                    )));
                }
                let len = std::fs::metadata(vga_bios)?.len();
                if len == 0 || len > 512 * 1024 {
                    return Err(Error::InvalidConfig(format!(
                        "VGA BIOS ROM size ({len} bytes) must be between 1 byte and 512 KiB"
                    )));
                }
            }
        }
        if let Some(ref order) = self.boot_order {
            if order.is_empty()
                || order.len() > 2
                || !order.bytes().all(|b| matches!(b, b'c' | b'd'))
            {
                return Err(Error::InvalidConfig(format!(
                    "invalid --boot-order {order:?} (expected combinations of 'c' and 'd')"
                )));
            }
        }
        if (self.ide_primary.is_some() || self.cdrom.is_some()) && self.arch != ArchKind::X86_64 {
            return Err(Error::InvalidConfig(
                "--ide-image and --cdrom require --arch x86-64".into(),
            ));
        }
        if check_files {
            if let Some(initrd) = &self.initrd {
                if !initrd.exists() {
                    return Err(Error::InvalidConfig(format!(
                        "initrd not found: {}",
                        initrd.display()
                    )));
                }
            }
        }
        if self.arch == ArchKind::Hexagon && self.backend == BackendKind::Kvm {
            return Err(Error::InvalidConfig(
                "hexagon is only supported with the emulator backend".to_string(),
            ));
        }
        if self.arch == ArchKind::Hexagon && self.backend == BackendKind::Hvf {
            return Err(Error::InvalidConfig(
                "hexagon is only supported with the emulator backend".to_string(),
            ));
        }
        // ARM architecture validation
        match self.arch {
            ArchKind::Aarch64 => {
                // Aarch64 can use HVF on Apple Silicon, or emulator everywhere
                if self.backend == BackendKind::Kvm {
                    return Err(Error::InvalidConfig(
                        "aarch64 with KVM is not yet implemented".to_string(),
                    ));
                }
                #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                if self.backend == BackendKind::Hvf {
                    return Err(Error::InvalidConfig(
                        "HVF for aarch64 guests requires Apple Silicon (ARM64 Mac)".to_string(),
                    ));
                }
            }
            ArchKind::Armv5tej
            | ArchKind::Armv7a
            | ArchKind::Armv8a32
            | ArchKind::CortexM
            | ArchKind::CortexR => {
                // 32-bit ARM variants only support emulator for now
                if self.backend != BackendKind::Emulator {
                    return Err(Error::InvalidConfig(format!(
                        "{:?} is only supported with the emulator backend",
                        self.arch
                    )));
                }
            }
            ArchKind::Riscv64 => {
                if self.backend != BackendKind::Emulator {
                    return Err(Error::InvalidConfig(
                        "riscv64 is only supported with the emulator backend".to_string(),
                    ));
                }
            }
            _ => {}
        }
        // HVF backend architecture validation
        if self.backend == BackendKind::Hvf {
            #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
            if self.arch != ArchKind::X86_64 {
                return Err(Error::InvalidConfig(
                    "HVF on Intel Mac only supports x86_64 guests".to_string(),
                ));
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if self.arch != ArchKind::Aarch64 {
                return Err(Error::InvalidConfig(
                    "HVF on Apple Silicon only supports aarch64 guests".to_string(),
                ));
            }
        }
        self.validate_hexagon_board(self.hexagon_board)?;
        if self.arch == ArchKind::Hexagon {
            let mem_bytes = self.memory.bytes();
            if mem_bytes > (u32::MAX as u64 + 1) {
                return Err(Error::InvalidConfig(
                    "hexagon guest memory must not exceed 4 GiB".to_string(),
                ));
            }
            if let Some(addr) = self.hexagon_load_addr {
                if addr.raw() >= mem_bytes {
                    return Err(Error::InvalidConfig(format!(
                        "hexagon load address {:#x} outside guest memory",
                        addr.raw()
                    )));
                }
            }
            if let Some(entry) = self.hexagon_entry {
                if entry.raw() >= mem_bytes {
                    return Err(Error::InvalidConfig(format!(
                        "hexagon entry address {:#x} outside guest memory",
                        entry.raw()
                    )));
                }
            }
        }
        if let Some(board) = self.arm_board {
            let valid = matches!(
                (self.arch, board),
                (
                    ArchKind::Armv5tej,
                    Arm32BoardKind::VersatilePb | Arm32BoardKind::IntegratorCp
                ) | (
                    ArchKind::Armv7a,
                    Arm32BoardKind::S3c64xx | Arm32BoardKind::S5l8900
                )
            );
            if !valid {
                return Err(Error::InvalidConfig(format!(
                    "ARM board {:?} is incompatible with architecture {:?}",
                    board, self.arch
                )));
            }
        }
        Ok(())
    }
}

fn validate_clock_mode(backend: BackendKind, arch: ArchKind, mode: ClockMode) -> Result<()> {
    if mode.uses_retirement() && backend != BackendKind::Emulator {
        return Err(Error::InvalidConfig(
            "retired VM clock requires the software backend".into(),
        ));
    }
    if mode == ClockMode::RetiredWithIdle
        && !matches!(
            arch,
            ArchKind::Aarch64 | ArchKind::Riscv64 | ArchKind::Armv5tej
        )
    {
        return Err(Error::InvalidConfig(
            "idle-enabled VM clock requires software AArch64, ARMv5TEJ or Riscv64".into(),
        ));
    }
    Ok(())
}

/// Retired-mode files require the coordinator and complete software CPU records;
/// a public/base projection cannot preserve that execution timeline.
pub(crate) fn validate_checkpoint_clock(
    backend: BackendKind,
    bundle: &crate::snapshot::SnapshotBundle,
) -> Result<()> {
    bundle.validate_arm_counter_clocks()?;
    let Some(clock) = bundle.clock() else {
        return Ok(());
    };
    clock.validate()?;
    validate_clock_mode(backend, bundle.base().config.arch, clock.mode)?;
    if clock.mode.uses_retirement() {
        let execution = bundle.execution().ok_or_else(|| {
            Error::InvalidConfig(
                "retired VM checkpoint requires execution coordinator state".into(),
            )
        })?;
        if execution.retired() != clock.retired_units {
            return Err(Error::InvalidConfig(
                "retired VM clock and coordinator counts disagree".into(),
            ));
        }
        if clock.mode == ClockMode::RetiredWithIdle
            && bundle.base().config.arch == ArchKind::Riscv64
            && execution.riscv_platform.is_none()
        {
            return Err(Error::InvalidConfig(
                "idle-enabled RISC-V checkpoint requires shared interrupt and timer state".into(),
            ));
        }
        if bundle.cpus().is_none()
            || bundle
                .backend_contexts()
                .is_none_or(|contexts| contexts.entries().iter().any(Option::is_none))
        {
            return Err(Error::InvalidConfig(
                "retired VM checkpoint requires complete CPU/private records".into(),
            ));
        }
    }
    Ok(())
}
