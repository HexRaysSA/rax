#![allow(
    warnings,
    clippy::approx_constant,
    clippy::bad_bit_mask,
    clippy::eq_op,
    clippy::erasing_op,
    clippy::overly_complex_bool_expr
)]

#[cfg(all(any(unix, windows), not(target_family = "wasm")))]
mod interrupt;

use std::path::{Path, PathBuf};

use clap::Parser;

use rax::Result;
use rax::config::{
    Aarch32Isa, Address, ArchKind, Arm32BoardKind, BackendKind, CliConfig, Endianness, FileConfig,
    HexagonBoardKind, HexagonIsa, MemorySize, ThreadingMode, TsoPolicy, VmConfig,
};
use rax::error::Error;
use rax::vm::runtime::{Vmm, recording};
use rax::vm::snapshot::SnapshotBundle;
use rax_record::cli::{Guest, RecordArgs};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(
    name = "rax",
    version,
    about = "Multi-architecture CPU emulator and hypervisor (x86-64, AArch64, 32-bit Arm, \
Cortex-M, Hexagon, RISC-V)",
    long_about = "rax is a multi-architecture CPU emulator and hypervisor. It boots Linux two \
ways: on hardware virtualization (KVM on Linux, Hypervisor.framework on macOS), or on a \
from-scratch software interpreter that covers the x86-64 ISA out to AVX-512, AVX10.2, and Intel \
APX, with a native hot-block JIT (SMIR) on by default. More software CPUs cover AArch64 with \
SVE2, ARMv7-A, ARMv5TEJ, Cortex-M4, Hexagon with HVX, and RISC-V RV64GCV. The tests compare many \
instructions with a reference: KVM for x86-64 instructions that the host CPU supports, and QEMU \
for the other guests. APX has no executing reference; LLVM checks only its encodings. The x86-64 \
emulator loads a bootable ISO through a real-mode mini-BIOS."
)]
struct Cli {
    /// TOML configuration file. Command-line values override its settings.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Guest architecture. By default, it is detected from the kernel image, or
    /// is x86-64.
    #[arg(long, value_enum)]
    arch: Option<ArchKind>,
    /// Execution backend. By default, x86-64 guests use kvm on Linux and hvf on
    /// Intel macOS. Everything else uses the emulator.
    #[arg(long, value_enum)]
    backend: Option<BackendKind>,
    /// Guest RAM in bytes or with a suffix, such as 512M or 2G (default 512M;
    /// 128M for armv5tej and the Comet board).
    #[arg(long, value_parser = clap::value_parser!(MemorySize))]
    memory: Option<MemorySize>,
    /// Number of vCPUs (default 1).
    #[arg(long)]
    vcpus: Option<u8>,
    /// Run HVF vCPUs at the same time during round-robin turns, which
    /// `--threading-mode deterministic` and scheduled snapshots select.
    /// Otherwise HVF vCPUs already run in parallel. Supply again when resuming
    /// a checkpoint.
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    hvf_parallel_vcpus: Option<bool>,
    /// Multi-vCPU host threading mode (auto, parallel, deterministic).
    #[arg(long, value_enum)]
    threading_mode: Option<ThreadingMode>,
    /// Memory ordering of x86-64 guests on AArch64 hosts (auto, strict,
    /// relaxed). `auto` keeps the x86 order while vCPUs run at the same time.
    #[arg(long, value_enum)]
    tso_policy: Option<TsoPolicy>,
    /// Async host I/O worker threads for DMA/storage devices (0 = inline sync).
    #[arg(long)]
    io_threads: Option<usize>,
    /// Instructions or packets per slice of a software vCPU that has its own
    /// host thread (default 32,768; 1,000 also selects the default).
    /// Round-robin turns, KVM and HVF ignore this option.
    #[arg(long)]
    quantum: Option<u64>,
    /// VM clock source (wall, retired, retired-with-idle).
    #[arg(long, value_enum)]
    clock_mode: Option<rax::vm::timing::ClockMode>,
    /// Guest image: a Linux kernel, a bare-metal ELF, a bootable x86 ISO or a
    /// firmware file of the machine.
    #[arg(long)]
    kernel: Option<PathBuf>,
    /// Initial ramdisk for the guest kernel.
    #[arg(long)]
    initrd: Option<PathBuf>,
    /// Device tree blob for 32-bit ARM Linux boot (armv7a on the s3c64xx board, armv5tej)
    #[arg(long)]
    dtb: Option<PathBuf>,
    /// Command line of the guest kernel. The default depends on the architecture.
    #[arg(long)]
    cmdline: Option<String>,
    /// Hexagon board (flat bare metal by default, Monitor for firmware, Comet for HVM guests)
    #[arg(long, value_enum)]
    hexagon_board: Option<HexagonBoardKind>,
    /// Hexagon ISA version (default v68).
    #[arg(long, value_enum)]
    hexagon_isa: Option<HexagonIsa>,
    /// Hexagon byte order (default little).
    #[arg(long, value_enum)]
    hexagon_endian: Option<Endianness>,
    /// Entry address of a Hexagon program, instead of the one in its ELF file.
    #[arg(long, value_parser = clap::value_parser!(Address))]
    hexagon_entry: Option<Address>,
    /// Load address of a flat Hexagon image. An ELF file ignores this option.
    #[arg(long, value_parser = clap::value_parser!(Address))]
    hexagon_load_addr: Option<Address>,
    /// 32-bit ARM ISA profile (v4, v4t, v5t, v5te, v5tej, xscale, iwmmxt, iwmmxt2, v6..v8a32)
    #[arg(long, value_enum)]
    aarch32_isa: Option<Aarch32Isa>,
    /// 32-bit ARM board model (versatile-pb, integrator-cp, s3c64xx, s5l8900)
    #[arg(long, value_enum)]
    arm_board: Option<Arm32BoardKind>,
    /// Entry point address on the armv5tej boards. Other ARM guests ignore it.
    #[arg(long, value_parser = clap::value_parser!(Address))]
    arm_entry: Option<Address>,
    /// Load address of a raw image on the armv5tej boards. Other ARM guests
    /// ignore it.
    #[arg(long, value_parser = clap::value_parser!(Address))]
    arm_load_addr: Option<Address>,
    /// Write an instruction trace in an SDE-compatible format (requires
    /// --features trace). Only x86-64 guests on the software backend are traced.
    #[arg(long)]
    trace: Option<PathBuf>,
    /// Enable GDB server on specified port (requires --features debug)
    #[arg(long)]
    gdb: Option<u16>,
    /// Wait for GDB connection before starting execution
    #[arg(long)]
    wait_gdb: bool,
    /// Enable GDB protocol tracing (shows all RX/TX packets)
    #[arg(long)]
    gdb_trace: bool,
    /// Take a snapshot every N instructions (0 = disabled). Software CPUs only:
    /// KVM and HVF do not count instructions, so they write no snapshot.
    #[arg(long, default_value = "0")]
    snapshot_interval: u64,
    /// Take a snapshot at these instruction counts (comma-separated). Software
    /// CPUs only.
    #[arg(long, value_delimiter = ',')]
    snapshot_at: Vec<u64>,
    /// Directory to save snapshots
    #[arg(long)]
    snapshot_dir: Option<PathBuf>,
    /// Resume from snapshot file
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Resume the whole machine from a checkpoint (.rxc). The checkpoint's
    /// embedded config is used, so no other flags are required. Host settings
    /// such as --threading-mode still apply. A different backend, architecture,
    /// RAM size, vCPU count, PCI device set or storage image is rejected.
    /// --kernel, --initrd, --cmdline and --clock-mode have no effect.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    /// Output path for checkpoints triggered by the Ctrl-A s console hotkey or
    /// SIGUSR1 (default: ./checkpoint.rxc relative to the working directory).
    #[arg(long)]
    snapshot_out: Option<PathBuf>,
    /// Attach the optional PCI device models (e1000 NIC, NVMe, AHCI, AC'97,
    /// UHCI) behind the PCI host bridge. Off by default.
    #[arg(long)]
    pci_devices: bool,
    /// Raw NVMe image; defaults to an instance-local copy-on-write attachment.
    #[arg(long)]
    nvme_image: Option<PathBuf>,
    /// Write policy of the NVMe image (default copy-on-write).
    #[arg(long, value_enum)]
    nvme_image_mode: Option<rax::config::ImageAccess>,
    /// Largest accepted size of the NVMe image (default 4G).
    #[arg(long)]
    nvme_image_limit: Option<MemorySize>,
    /// Raw AHCI image; defaults to an instance-local copy-on-write attachment.
    #[arg(long)]
    ahci_image: Option<PathBuf>,
    /// Write policy of the AHCI image (default copy-on-write).
    #[arg(long, value_enum)]
    ahci_image_mode: Option<rax::config::ImageAccess>,
    /// Largest accepted size of the AHCI image (default 4G).
    #[arg(long)]
    ahci_image_limit: Option<MemorySize>,
    /// System BIOS ROM image (e.g. SeaBIOS bios-256k.bin) for real-firmware PC boot.
    #[arg(long)]
    bios: Option<PathBuf>,
    /// VGA Option ROM image (e.g. vgabios-stdvga.bin) for 00:02.0 StdVGA.
    #[arg(long)]
    vga_bios: Option<PathBuf>,
    /// Raw disk image attached to Primary IDE Master (ide0-hd0).
    #[arg(long)]
    ide_image: Option<PathBuf>,
    /// Write policy of the IDE image (default copy-on-write).
    #[arg(long, value_enum)]
    ide_image_mode: Option<rax::config::ImageAccess>,
    /// Largest accepted size of the IDE image (default 4G).
    #[arg(long)]
    ide_image_limit: Option<MemorySize>,
    /// Read-only ISO-9660/UDF CD-ROM image attached to Secondary IDE Master (ide1-cd0).
    #[arg(long)]
    cdrom: Option<PathBuf>,
    /// Firmware boot order ('c' = HDD first, 'd' = CD-ROM first, 'cd', 'dc').
    #[arg(long)]
    boot_order: Option<String>,
    /// Exit cleanly (status 0) on guest OS reboot/triple fault instead of resetting.
    #[arg(long)]
    no_reboot: bool,
    /// Write debug console port output to a host file instead of stderr.
    #[arg(long)]
    debugcon: Option<PathBuf>,
    /// I/O port for debug console (default 0xE9; use 0x402 for SeaBIOS debug log).
    #[arg(long, value_parser = parse_u16_port)]
    debugcon_port: Option<u16>,
    /// Enable instruction profiling (requires --features profiling). Only
    /// x86-64 guests on the software backend are profiled.
    #[arg(long)]
    profile: bool,
    /// JSON output path for profiling results
    #[arg(long)]
    profile_output: Option<PathBuf>,
    /// Live profiling stats interval (instructions, default: 10M, 0 = disabled)
    #[arg(long)]
    profile_interval: Option<u64>,
    #[command(flatten)]
    record: RecordArgs,
}

/// Completes the recording, if there is one, after the last instruction.
fn finish_recording(path: Option<&Path>) {
    let Some(path) = path else { return };
    match recording::detach() {
        None => {}
        Some(Ok(totals)) => {
            let path = path.display();
            eprintln!("rax: {path}: {totals}\nrax: {path}: {}", totals.usage);
        }
        Some(Err(error)) => eprintln!("rax: the recording failed: {error}"),
    }
}

fn parse_u16_port(raw: &str) -> std::result::Result<u16, String> {
    let trimmed = raw.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u16::from_str_radix(hex, 16).map_err(|e| format!("invalid hex I/O port {raw:?}: {e}"))
    } else {
        trimmed
            .parse::<u16>()
            .map_err(|e| format!("invalid I/O port {raw:?}: {e}"))
    }
}

/// Add the debugger's packet logs to `base` when `--gdb-trace` is set.
fn log_filter(base: EnvFilter, gdb_trace: bool) -> EnvFilter {
    if gdb_trace {
        base.add_directive("rax_vm::debug::gdb=trace".parse().unwrap())
    } else {
        base
    }
}

pub fn run() -> Result<()> {
    // Parse CLI first so we can check --gdb-trace
    let cli = Cli::parse();

    let base_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(log_filter(base_filter, cli.gdb_trace))
        .with_writer(std::io::stderr)
        .try_init();
    let recorded = cli.record.settings(Guest::Machine);
    let recorded = recorded.map_err(Error::InvalidConfig)?;
    let file_config = match cli.config.as_deref() {
        Some(path) => Some(FileConfig::load(path)?),
        None => None,
    };
    let cli_config = CliConfig {
        arch: cli.arch,
        backend: cli.backend,
        memory: cli.memory,
        vcpus: cli.vcpus,
        hvf_parallel_vcpus: cli.hvf_parallel_vcpus,
        threading_mode: cli.threading_mode,
        tso_policy: cli.tso_policy,
        io_threads: cli.io_threads,
        quantum: cli.quantum,
        clock_mode: cli.clock_mode,
        kernel: cli.kernel,
        initrd: cli.initrd,
        cmdline: cli.cmdline,
        hexagon_board: cli.hexagon_board,
        hexagon_isa: cli.hexagon_isa,
        hexagon_endian: cli.hexagon_endian,
        hexagon_entry: cli.hexagon_entry,
        hexagon_load_addr: cli.hexagon_load_addr,
        // ARM options
        aarch64_isa: None,
        aarch32_isa: cli.aarch32_isa,
        arm_board: cli.arm_board,
        cortexm_isa: None,
        cortexr_isa: None,
        arm_entry: cli.arm_entry,
        arm_load_addr: cli.arm_load_addr,
        arm_dtb: cli.dtb,
        trace: cli.trace,
        gdb_port: cli.gdb,
        wait_gdb: cli.wait_gdb,
        snapshot_interval: cli.snapshot_interval,
        snapshot_at: cli.snapshot_at,
        snapshot_dir: cli.snapshot_dir,
        resume: cli.resume,
        checkpoint: cli.checkpoint.clone(),
        snapshot_out: cli.snapshot_out,
        profile: cli.profile,
        profile_output: cli.profile_output,
        profile_interval: cli.profile_interval,
        pci_devices: cli.pci_devices,
        nvme_image: cli.nvme_image,
        nvme_image_mode: cli.nvme_image_mode,
        nvme_image_limit: cli.nvme_image_limit,
        ahci_image: cli.ahci_image,
        ahci_image_mode: cli.ahci_image_mode,
        ahci_image_limit: cli.ahci_image_limit,
        bios: cli.bios,
        vga_bios: cli.vga_bios,
        ide_image: cli.ide_image,
        ide_image_mode: cli.ide_image_mode,
        ide_image_limit: cli.ide_image_limit,
        cdrom: cli.cdrom,
        boot_order: cli.boot_order,
        no_reboot: cli.no_reboot,
        debugcon: cli.debugcon,
        debugcon_port: cli.debugcon_port,
    };

    // Resolve the final config and any checkpoint to restore. With --checkpoint
    // the machine is rebuilt from the checkpoint's embedded config (no --kernel
    // required). CLI flags replace embedded values, but a different
    // architecture, RAM size, vCPU count or device set is rejected. Otherwise
    // we build from CLI + file config and optionally restore a legacy --resume
    // file.
    let (mut config, restore, resume_bare): (VmConfig, Option<SnapshotBundle>, bool) =
        if let Some(ckpt_path) = cli.checkpoint.clone() {
            let snapshot = SnapshotBundle::load(&ckpt_path)?;
            tracing::info!("resuming from checkpoint {:?}", ckpt_path);
            tracing::info!("{}", snapshot.base().summary());
            let config = VmConfig::from_checkpoint_bundle(&snapshot, cli_config)?;
            (config, Some(snapshot), true)
        } else {
            let config = VmConfig::from_sources(cli_config, file_config)?;
            let restore = match config.resume.clone() {
                Some(path) => {
                    tracing::info!("Loading snapshot from {:?}", path);
                    let snapshot = SnapshotBundle::load(&path)?;
                    tracing::info!("{}", snapshot.base().summary());
                    Some(snapshot)
                }
                None => None,
            };
            (config, restore, false)
        };

    if recorded.is_some() && recording::prepare(&mut config)? {
        eprintln!(
            "rax: the CPUs take turns while they are recorded; with --threading-mode parallel \
             they run at the same time"
        );
    }

    // Initialize profiling if requested
    #[cfg(feature = "profiling")]
    if config.profile {
        let profiling_config = rax::observability::profiling::ProfilingConfig {
            track_memory: true,
            live_interval: config.profile_interval.unwrap_or(10_000_000),
            json_path: config.profile_output.clone(),
        };
        rax::observability::profiling::init(profiling_config);
    }

    #[cfg(not(feature = "profiling"))]
    if config.profile {
        return Err(rax::error::Error::InvalidConfig(
            "--profile requires building with --features profiling".to_string(),
        ));
    }

    // wasm hosts have no interrupts. A recording and a profile are completed
    // only on the normal exit path there.
    #[cfg(all(any(unix, windows), not(target_family = "wasm")))]
    interrupt::prepare(recorded.is_some())?;

    let mut vmm = if resume_bare {
        let snapshot = restore.as_ref().ok_or_else(|| {
            rax::error::Error::InvalidConfig("checkpoint state is missing".to_string())
        })?;
        Vmm::new_resume_bundle(config, snapshot)?
    } else {
        let mut vm = Vmm::new(config)?;
        if let Some(snapshot) = restore.as_ref() {
            vm.restore_snapshot_bundle(snapshot)?;
        }
        vm
    };

    let file = recorded.as_ref().map(|settings| settings.path.clone());
    if let Some(mut settings) = recorded {
        let version = concat!("rax ", env!("CARGO_PKG_VERSION"));
        settings.properties = vec![("recorder".into(), version.into())];
        if restore.is_some() {
            settings
                .properties
                .push(("start".into(), "snapshot".into()));
        }
        if let Some(advice) = vmm.record(settings)? {
            eprintln!("rax: {advice}");
        }
    }
    let result = vmm.run();
    finish_recording(file.as_deref());
    result?;

    // Shutdown profiling (exports JSON and prints summary)
    #[cfg(feature = "profiling")]
    rax::observability::profiling::shutdown();

    #[cfg(all(any(unix, windows), not(target_family = "wasm")))]
    interrupt::end_if_interrupted();

    Ok(())
}

#[cfg(test)]
mod storage_flag_tests {
    use super::*;
    #[test]
    fn image_flags_parse_modes_and_byte_budgets_without_running_machine() {
        let cli = Cli::try_parse_from([
            "rax",
            "--nvme-image",
            "a.raw",
            "--nvme-image-mode",
            "read-write",
            "--nvme-image-limit",
            "8GiB",
            "--ahci-image",
            "b.raw",
            "--ahci-image-mode",
            "read-only",
            "--ahci-image-limit",
            "16MiB",
        ])
        .unwrap();
        assert_eq!(cli.nvme_image, Some(PathBuf::from("a.raw")));
        assert_eq!(
            cli.nvme_image_mode,
            Some(rax::config::ImageAccess::ReadWrite)
        );
        assert_eq!(
            cli.nvme_image_limit.unwrap().bytes(),
            8 * 1024 * 1024 * 1024
        );
        assert_eq!(
            cli.ahci_image_mode,
            Some(rax::config::ImageAccess::ReadOnly)
        );
        assert_eq!(cli.ahci_image_limit.unwrap().bytes(), 16 * 1024 * 1024);
    }
    #[test]
    fn invalid_image_modes_and_units_fail_during_cli_parsing() {
        for args in [
            vec!["rax", "--nvme-image-mode", "unsupported"],
            vec!["rax", "--ahci-image-limit", "bad-size"],
        ] {
            assert!(Cli::try_parse_from(args).is_err());
        }
    }
    #[test]
    fn image_paths_are_optional_and_default_mode_is_resolved_by_config() {
        let cli = Cli::try_parse_from(["rax"]).unwrap();
        assert!(
            cli.nvme_image.is_none()
                && cli.nvme_image_mode.is_none()
                && cli.nvme_image_limit.is_none()
        );
        assert!(
            cli.ahci_image.is_none()
                && cli.ahci_image_mode.is_none()
                && cli.ahci_image_limit.is_none()
        );
    }
}

#[cfg(all(test, feature = "debug"))]
mod gdb_trace_tests {
    use super::*;
    use std::io::{self, Write};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);

    impl Write for Log {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Send one debugger packet and return what the CLI's filter logged.
    fn packet_log(gdb_trace: bool) -> String {
        let log = Log::default();
        let writer = log.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_env_filter(log_filter(EnvFilter::new("info"), gdb_trace))
            .with_writer(move || writer.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            rax::debug::gdb::send_packet(&mut Vec::new(), "OK").unwrap();
        });
        let bytes = log.0.lock().unwrap().clone();
        String::from_utf8(bytes).unwrap()
    }

    #[test]
    fn gdb_trace_logs_debugger_packets() {
        assert_eq!(packet_log(false), "");
        assert!(packet_log(true).contains("GDB TX"));
    }
}

#[cfg(test)]
mod scheduling_flag_tests {
    use super::*;

    #[test]
    fn intel_hvf_parallel_flag_is_explicit_and_can_override_a_true_file_setting() {
        for (args, expected) in [
            (vec!["rax"], None),
            (vec!["rax", "--hvf-parallel-vcpus"], Some(true)),
            (vec!["rax", "--hvf-parallel-vcpus=false"], Some(false)),
        ] {
            assert_eq!(
                Cli::try_parse_from(args).unwrap().hvf_parallel_vcpus,
                expected
            );
        }
    }
}
