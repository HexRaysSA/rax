//! Typed file resume, missing sources, allocated geometry and actual CLI execution.
use rax::config::{ArchKind, BackendKind, CliConfig, MemorySize, VmConfig};
use rax::devices::{lapic::LocalApic, pic::DualPic, pit::Pit, serial::Serial16550};
use rax::vm::memory::vm::{Bytes, GuestAddress};
use rax::vm::runtime::Vmm;
use rax::vm::snapshot::{DeviceState, EmulatorState, Snapshot, SnapshotBundle};
use rax::vm::vcpu::state::CpuState;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
const RAM: u64 = 128 * 1024 * 1024;
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture {
    dir: PathBuf,
    kernel: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        let temporary = option_env!("CARGO_TARGET_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&temporary).unwrap();
        let dir = temporary.join(format!(
            "rax-file-resume-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let kernel = dir.join("kernel");
        std::fs::write(&kernel, [0; 64]).unwrap();
        Self { dir, kernel }
    }
    fn config(&self, arch: ArchKind, bytes: u64) -> VmConfig {
        VmConfig::from_sources(
            CliConfig {
                arch: Some(arch),
                backend: Some(BackendKind::Emulator),
                memory: Some(MemorySize(bytes)),
                kernel: Some(self.kernel.clone()),
                ..Default::default()
            },
            None,
        )
        .unwrap()
    }
    fn base(&self) -> Snapshot {
        Snapshot::new(
            self.config(ArchKind::X86_64, RAM).to_checkpoint(),
            53,
            97,
            CpuState::x86_64(Default::default(), Default::default()),
            EmulatorState::default(),
            DeviceState {
                pic: DualPic::new(),
                pit: Pit::new(),
                serial: Serial16550::new(0x3f8),
                lapic: LocalApic::new(0),
            },
            &vec![0; RAM as usize],
        )
        .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!(
                "retaining owned failed resume fixture:{}",
                self.dir.display()
            );
        } else {
            std::fs::remove_dir_all(&self.dir).unwrap();
        }
    }
}
#[test]
fn typed_base_config_keeps_original_resolution_and_missing_path_support() {
    let f = Fixture::new();
    let b = SnapshotBundle::new(f.base());
    std::fs::remove_file(&f.kernel).unwrap();
    let old =
        VmConfig::from_checkpoint(b.base().config.clone(), CliConfig::default(), RAM).unwrap();
    let new = VmConfig::from_checkpoint_bundle(&b, CliConfig::default()).unwrap();
    assert_eq!(
        rax::codec::serialize(&old.to_checkpoint()).unwrap(),
        rax::codec::serialize(&new.to_checkpoint()).unwrap()
    );
}
#[test]
fn typed_config_applies_existing_cli_precedence() {
    let f = Fixture::new();
    let b = SnapshotBundle::new(f.base());
    let c = VmConfig::from_checkpoint_bundle(
        &b,
        CliConfig {
            memory: Some(MemorySize(RAM + 4096)),
            vcpus: Some(2),
            cmdline: Some("override".into()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(c.memory.bytes(), RAM + 4096);
    assert_eq!(c.vcpus, 2);
    assert_eq!(c.cmdline, "override");
    assert!(c.validate_resume_bundle(&b).is_err());
}
#[test]
fn unsupported_version_rejects_before_trace_creation() {
    let f = Fixture::new();
    let mut base = f.base();
    base.version = 7;
    let b = SnapshotBundle::new(base);
    let mut c = f.config(ArchKind::X86_64, RAM);
    let trace = f.dir.join("unexpected.trace");
    c.trace = Some(trace.clone());
    let error = Vmm::new_resume_bundle(c, &b).err().unwrap();
    assert!(error.to_string().contains("Unsupported checkpoint version"));
    assert!(!trace.exists());
}
#[test]
fn incompatible_extent_rejects_before_runtime_trace_side_effects() {
    let f = Fixture::new();
    let b = SnapshotBundle::new(f.base());
    let mut c = f.config(ArchKind::X86_64, RAM + 4096);
    let trace = f.dir.join("unexpected.trace");
    c.trace = Some(trace.clone());
    let error = Vmm::new_resume_bundle(c, &b).err().unwrap();
    assert!(error.to_string().contains("RAM extent"));
    assert!(!trace.exists());
}
#[test]
fn incompatible_cpu_count_rejects_before_runtime_trace_side_effects() {
    let f = Fixture::new();
    let b = SnapshotBundle::new(f.base());
    let mut c = f.config(ArchKind::X86_64, RAM);
    c.vcpus = 2;
    let trace = f.dir.join("unexpected.trace");
    c.trace = Some(trace.clone());
    assert!(
        Vmm::new_resume_bundle(c, &b)
            .err()
            .unwrap()
            .to_string()
            .contains("CPU count")
    );
    assert!(!trace.exists());
}
#[test]
fn cpu_register_set_alone_cannot_resume_a_fresh_smp_vm() {
    for count in [2, 4] {
        let f = Fixture::new();
        let mut config = f.config(ArchKind::X86_64, RAM);
        config.vcpus = count;
        let source = Vmm::new_resume(config).unwrap();
        let full = source.take_snapshot_bundle(53).unwrap();
        let projection = SnapshotBundle::new(source.take_snapshot(53).unwrap())
            .with_cpus(source.capture_cpu_states().unwrap())
            .unwrap()
            .with_pci(full.pci().unwrap().to_devices().unwrap())
            .unwrap();
        let path = f.dir.join("projected-cpu-set.rxc");
        projection.save(&path).unwrap();
        let loaded = SnapshotBundle::load(&path).unwrap();
        assert_eq!(loaded.cpus().unwrap().entries().len(), usize::from(count));
        assert!(loaded.execution().is_none());
        drop(source);
        std::fs::remove_file(&f.kernel).unwrap();

        let trace = f.dir.join("unexpected.trace");
        let resume = VmConfig::from_checkpoint_bundle(
            &loaded,
            CliConfig {
                trace: cfg!(feature = "trace").then_some(trace.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let error = Vmm::new_resume_bundle(resume, &loaded)
            .err()
            .expect("CPU register projection resumed without scheduler state");
        assert!(
            error.to_string().contains("execution coordinator"),
            "{error}"
        );
        assert!(!trace.exists());

        let resume = VmConfig::from_checkpoint_bundle(&full, CliConfig::default()).unwrap();
        let restored = Vmm::new_resume_bundle(resume, &full).unwrap();
        assert_eq!(
            restored.capture_cpu_states().unwrap().len(),
            usize::from(count)
        );
    }
}
#[test]
fn wall_smp_bundle_without_coordinator_cannot_change_a_live_vm_or_replace_a_file() {
    let f = Fixture::new();
    let path = f.dir.join("machine.rxc");
    let address = GuestAddress(0x7000);
    let cpu_states = |vm: &Vmm| {
        vm.capture_cpu_states()
            .unwrap()
            .iter()
            .map(|cpu| rax::codec::serialize(&cpu.state).unwrap())
            .collect::<Vec<_>>()
    };
    for count in [2, 4] {
        let mut config = f.config(ArchKind::CortexM, RAM);
        config.vcpus = count;
        let source = Vmm::new_resume(config.clone()).unwrap();
        source
            .guest_mem()
            .memory()
            .write_slice(&[0x41], address)
            .unwrap();
        let captured = source.take_snapshot_bundle(0).unwrap();
        assert!(captured.physical_memory().is_some());
        assert_eq!(
            captured.clock().unwrap().mode,
            rax::vm::timing::ClockMode::Wall
        );
        assert!(captured.execution().is_some());
        captured.save(&path).unwrap();
        drop(captured);
        drop(source);

        let mut incoming = SnapshotBundle::load(&path).unwrap();
        let mut target = Vmm::new_resume_bundle(config, &incoming).unwrap();
        let mut byte = [0];
        target
            .guest_mem()
            .memory()
            .read_slice(&mut byte, address)
            .unwrap();
        assert_eq!(byte, [0x41]);
        target
            .guest_mem()
            .memory()
            .write_slice(&[0x82], address)
            .unwrap();
        let before_cpus = cpu_states(&target);
        let valid_file = std::fs::read(&path).unwrap();
        incoming.take_execution().unwrap();

        let restore = target.restore_snapshot_bundle(&incoming);
        target
            .guest_mem()
            .memory()
            .read_slice(&mut byte, address)
            .unwrap();
        assert_eq!(
            byte,
            [0x82],
            "CPU count {count}, restore result {restore:?}"
        );
        assert!(
            restore
                .unwrap_err()
                .to_string()
                .contains("execution coordinator")
        );
        assert_eq!(cpu_states(&target), before_cpus);
        assert!(
            incoming
                .save(&path)
                .unwrap_err()
                .to_string()
                .contains("execution coordinator")
        );
        assert_eq!(std::fs::read(&path).unwrap(), valid_file);
    }
}

fn without_checkpoint_sections(raw: &[u8], omitted: &[u32]) -> Vec<u8> {
    assert_eq!(&raw[12..16], b"RXS8");
    let count = u32::from_le_bytes(raw[16..20].try_into().unwrap());
    let mut rebuilt = raw[..20].to_vec();
    let mut offset = 20;
    let mut removed = 0;
    for _ in 0..count {
        let kind = u32::from_le_bytes(raw[offset..offset + 4].try_into().unwrap());
        let size = u64::from_le_bytes(raw[offset + 8..offset + 16].try_into().unwrap());
        let end = offset + 16 + usize::try_from(size).unwrap();
        if omitted.contains(&kind) {
            removed += 1;
        } else {
            rebuilt.extend_from_slice(&raw[offset..end]);
        }
        offset = end;
    }
    assert_eq!(offset, raw.len());
    assert_eq!(removed as usize, omitted.len());
    rebuilt[16..20].copy_from_slice(&(count - removed).to_le_bytes());
    rebuilt
}

const PHYSICAL_SECTION: u32 = 10;
const CPU_SECTION: u32 = 11;
const CLOCK_SECTION: u32 = 12;
const EXECUTION_SECTION: u32 = 13;
const PRIVATE_CPU_SECTION: u32 = 14;

fn legacy_wall_projection(raw: &[u8]) -> Vec<u8> {
    let mut legacy = without_checkpoint_sections(raw, &[EXECUTION_SECTION, PRIVATE_CPU_SECTION]);
    let config_size = u64::from_le_bytes(legacy[28..36].try_into().unwrap());
    let metadata = 36 + usize::try_from(config_size).unwrap();
    assert_eq!(legacy[metadata..metadata + 8], [2, 0, 0, 0, 2, 0, 0, 0]);
    assert_eq!(legacy[metadata + 8..metadata + 16], 25u64.to_le_bytes());
    legacy[metadata + 4..metadata + 8].copy_from_slice(&1u32.to_le_bytes());
    legacy[metadata + 8..metadata + 16].copy_from_slice(&24u64.to_le_bytes());
    legacy.remove(metadata + 40);
    legacy
}

fn require_wall_bundle_owners(cases: &[(&[u32], &str)]) {
    const LOW: GuestAddress = GuestAddress(0x7000);
    const PADDING: GuestAddress = GuestAddress(RAM + 3);
    let f = Fixture::new();
    let path = f.dir.join("complete.rxc");
    let incomplete_path = f.dir.join("incomplete.rxc");
    let read = |vm: &Vmm, address| vm.guest_mem().memory().read_obj::<u8>(address).unwrap();
    for count in [1, 2, 4] {
        let mut config = f.config(ArchKind::CortexM, RAM);
        config.vcpus = count;
        let source = Vmm::new_resume(config.clone()).unwrap();
        let ram = source.guest_mem().memory();
        ram.write_obj(0x41u8, LOW).unwrap();
        ram.write_obj(0x42u8, PADDING).unwrap();
        source.timing_context().tick();
        source.timing_context().tick();
        source.timing_context().set_timer_pending();
        source.take_snapshot_bundle(0).unwrap().save(&path).unwrap();
        drop(source);

        let valid_file = std::fs::read(&path).unwrap();
        let complete = SnapshotBundle::load(&path).unwrap();
        assert_eq!(complete.clock().unwrap().diagnostic_ticks, 2);
        assert!(complete.clock().unwrap().timer_pending);
        assert!(complete.backend_contexts().is_some());
        let mut target = Vmm::new_resume_bundle(config.clone(), &complete).unwrap();
        assert_eq!((read(&target, LOW), read(&target, PADDING)), (0x41, 0x42));
        target.guest_mem().memory().write_obj(0x81u8, LOW).unwrap();
        target
            .guest_mem()
            .memory()
            .write_obj(0x82u8, PADDING)
            .unwrap();
        target.timing_context().reset();
        target.timing_context().tick();
        for &(omitted, expected) in cases {
            let mut incoming = SnapshotBundle::load(&path).unwrap();
            for section in omitted {
                match *section {
                    PHYSICAL_SECTION => assert!(incoming.take_physical_memory().is_some()),
                    CLOCK_SECTION => assert!(incoming.take_clock().is_some()),
                    EXECUTION_SECTION => assert!(incoming.take_execution().is_some()),
                    PRIVATE_CPU_SECTION => assert!(incoming.take_backend_contexts().is_some()),
                    _ => unreachable!(),
                }
            }

            std::fs::write(
                &incomplete_path,
                without_checkpoint_sections(&valid_file, omitted),
            )
            .unwrap();
            let load = SnapshotBundle::load(&incomplete_path);
            let save = incoming.save(&path);
            let detached = Vmm::new_resume_bundle(config.clone(), &incoming);
            let live = target.restore_snapshot_bundle(&incoming);
            let retained = (
                read(&target, LOW),
                read(&target, PADDING),
                target.timing_context().instruction_count(),
                target.timing_context().is_timer_pending(),
            );
            for (route, error) in [
                ("load", load.err()),
                ("save", save.err()),
                ("detached restore", detached.err()),
                ("live restore", live.err()),
            ] {
                assert!(
                    error
                        .as_ref()
                        .is_some_and(|error| error.to_string().contains(expected)),
                    "{count} vCPUs, {route}, omitted {omitted:?}: {error:?}, live state {retained:?}"
                );
            }
            assert_eq!(retained, (0x81, 0x82, 1, false));
            assert_eq!(std::fs::read(&path).unwrap(), valid_file);
        }
        if count == 1 {
            let base_only = without_checkpoint_sections(
                &valid_file,
                &[
                    PHYSICAL_SECTION,
                    CPU_SECTION,
                    CLOCK_SECTION,
                    EXECUTION_SECTION,
                    PRIVATE_CPU_SECTION,
                ],
            );
            std::fs::write(&incomplete_path, base_only).unwrap();
            assert!(
                Snapshot::load(&incomplete_path)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("requires SnapshotBundle::load")
            );
            assert!(
                SnapshotBundle::load(&incomplete_path)
                    .unwrap_err()
                    .to_string()
                    .contains("missing captured physical RAM")
            );
            std::fs::write(&incomplete_path, legacy_wall_projection(&valid_file)).unwrap();
            let projected = SnapshotBundle::load(&incomplete_path).unwrap();
            let target = Vmm::new_resume_bundle(config, &projected).unwrap();
            assert_eq!((read(&target, LOW), read(&target, PADDING)), (0x41, 0x42));
            assert_eq!(target.timing_context().instruction_count(), 2);
            assert!(target.timing_context().is_timer_pending());
        }
    }
}

#[test]
fn wall_bundle_requires_admitted_clock_with_its_coordinator_and_physical_ram() {
    require_wall_bundle_owners(&[
        (&[CLOCK_SECTION], "clock state"),
        (&[PHYSICAL_SECTION, CLOCK_SECTION], "clock state"),
    ]);
}

#[test]
fn wall_bundle_requires_complete_physical_ram_with_its_clock_and_coordinator() {
    require_wall_bundle_owners(&[(&[PHYSICAL_SECTION], "physical RAM")]);
}

#[test]
fn wall_bundle_requires_captured_private_cpu_contexts() {
    require_wall_bundle_owners(&[
        (&[PRIVATE_CPU_SECTION], "backend contexts"),
        (
            &[PRIVATE_CPU_SECTION, EXECUTION_SECTION],
            "execution coordinator",
        ),
    ]);
}

#[test]
fn wall_bundle_requires_coordinator_even_with_one_cpu_or_without_a_clock() {
    require_wall_bundle_owners(&[
        (&[EXECUTION_SECTION], "execution coordinator"),
        (&[CLOCK_SECTION, EXECUTION_SECTION], "execution coordinator"),
    ]);
}

#[test]
fn incompatible_architecture_rejects_before_runtime_creation() {
    let f = Fixture::new();
    let b = SnapshotBundle::new(f.base());
    let c = f.config(ArchKind::Riscv64, RAM);
    assert!(
        Vmm::new_resume_bundle(c, &b)
            .err()
            .unwrap()
            .to_string()
            .contains("architecture")
    );
}
#[test]
fn incompatible_pci_topology_rejects_before_runtime_creation() {
    let f = Fixture::new();
    let b = SnapshotBundle::new(f.base());
    let mut c = f.config(ArchKind::X86_64, RAM);
    c.pci_devices = true;
    assert!(
        Vmm::new_resume_bundle(c, &b)
            .err()
            .unwrap()
            .to_string()
            .contains("PCI topology")
    );
}
#[test]
fn page_rounded_request_captures_consistent_base_geometry_and_last_byte() {
    let f = Fixture::new();
    let vm = Vmm::new_resume(f.config(ArchKind::X86_64, RAM + 1)).unwrap();
    let actual = vm.guest_mem().size();
    assert_eq!(actual, RAM + 4096);
    vm.guest_mem()
        .memory()
        .write_slice(&[0xab], GuestAddress(actual - 1))
        .unwrap();
    let b = vm.take_snapshot(53).unwrap();
    assert_eq!(b.config.memory_bytes, actual);
    assert_eq!(b.memory_size, actual);
    assert_eq!(b.decompress_memory().unwrap().last(), Some(&0xab));
}
#[test]
fn typed_base_constructor_restores_without_kernel_file() {
    let f = Fixture::new();
    let b = SnapshotBundle::new(f.base());
    std::fs::remove_file(&f.kernel).unwrap();
    let c = VmConfig::from_checkpoint_bundle(&b, CliConfig::default()).unwrap();
    let vm = Vmm::new_resume_bundle(c, &b).unwrap();
    assert_eq!(vm.guest_mem().size(), RAM);
    assert_eq!(
        vm.guest_mem().try_read_all().unwrap(),
        vec![0; RAM as usize]
    );
}
/// Capture before guest execution. The CLI consumer must supply execution proof.
pub fn emit_reference(out: &Path) {
    let f = Fixture::new();
    std::fs::write(
        &f.kernel,
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/checkpoint/resume-riscv.elf"
        )),
    )
    .unwrap();
    let mut c = f.config(ArchKind::Riscv64, RAM + 1);
    c.snapshot_out = Some(out.join("console.rxc"));
    let mut vm = Vmm::new(c).unwrap();
    let actual = vm.guest_mem().size();
    vm.console_checkpoint();
    let bundle = SnapshotBundle::load(out.join("console.rxc")).unwrap();
    assert_eq!(bundle.base().config.memory_bytes, actual);
    assert_eq!(bundle.base().memory_size, actual);
    assert_eq!(
        bundle.physical_memory().unwrap().total_bytes(),
        actual + 4 * 1024 * 1024 * 1024
    );
    std::fs::write(
        out.join("kernel-path.txt"),
        f.kernel.to_string_lossy().as_bytes(),
    )
    .unwrap();
    drop(vm);
    std::fs::remove_file(&f.kernel).unwrap();
    assert!(!bundle.base().config.kernel.exists());
    println!(
        "{}\t{}\t{}",
        RAM + 1,
        actual,
        bundle.physical_memory().unwrap().total_bytes()
    );
}
#[cfg(test)]
fn run_cli(file: &Path, out: &Path) {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    let stdout = out.join("cli.stdout");
    let stderr = out.join("cli.stderr");
    let mut child = Command::new(env!("CARGO_BIN_EXE_rax"))
        .args(["--checkpoint"])
        .arg(file)
        .args(["--backend", "emulator"])
        .env("RUST_LOG", "info")
        .stdin(Stdio::piped())
        .stdout(std::fs::File::create(&stdout).unwrap())
        .stderr(std::fs::File::create(&stderr).unwrap())
        .spawn()
        .unwrap();
    let end = Instant::now() + Duration::from_secs(120);
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if Instant::now() >= end {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!(
                "owned resume CLI exceeded120s;stdout/stderr retained at{}",
                out.display()
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let mut bytes = std::fs::read(stdout).unwrap();
    bytes.extend_from_slice(&std::fs::read(stderr).unwrap());
    let text = String::from_utf8_lossy(&bytes);
    assert!(status.success(), "{status}: {text}");
    assert!(
        text.matches("RAX\n").count() == 1,
        "missing or duplicated actual guest UART marker:{text}"
    );
    assert!(
        text.contains("vCPU shutdown"),
        "missing actual guest shutdown event:{text}"
    );
}
#[test]
fn console_file_resumes_missing_high_elf_kernel_and_executes_uart_shutdown() {
    let f = Fixture::new();
    emit_reference(&f.dir);
    run_cli(&f.dir.join("console.rxc"), &f.dir);
}
