//! Actual Hexagon checkpoint files must retain packet and adapter phase.
use super::*;
use crate::config::{CliConfig, MemorySize};
use crate::snapshot::SnapshotBundle;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use vm_memory::{Bytes, GuestAddress};

const CODE: u64 = 0x1000;
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture {
    kernel: PathBuf,
    checkpoint: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        let base = std::env::temp_dir().join(format!(
            "rax-hexagon-checkpoint-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let kernel = base.with_extension("kernel");
        std::fs::write(&kernel, [0; 64]).unwrap();
        Self {
            kernel,
            checkpoint: base.with_extension("rxc"),
        }
    }
    fn config(&self, count: u8) -> VmConfig {
        VmConfig::from_sources(
            CliConfig {
                arch: Some(ArchKind::Hexagon),
                backend: Some(BackendKind::Emulator),
                kernel: Some(self.kernel.clone()),
                memory: Some(MemorySize(128 << 20)),
                vcpus: Some(count),
                ..Default::default()
            },
            None,
        )
        .unwrap()
    }
    fn source(&self, count: u8, words: &[u32]) -> Vmm {
        let mut vm = Vmm::new_resume(self.config(count)).unwrap();
        let code: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        vm.guest_mem
            .memory()
            .write_slice(&code, GuestAddress(CODE))
            .unwrap();
        for cpu in &mut vm.vcpus {
            cpu.set_current_pc(CODE).unwrap();
        }
        vm
    }
    fn restore(&self, vm: &Vmm, count: u8, retired: u64) -> Vmm {
        vm.take_snapshot_bundle(retired)
            .unwrap()
            .save(&self.checkpoint)
            .unwrap();
        let loaded = SnapshotBundle::load(&self.checkpoint).unwrap();
        Vmm::new_resume_bundle(self.config(count), &loaded).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.kernel);
        let _ = std::fs::remove_file(&self.checkpoint);
    }
}
fn regs(cpu: &dyn VCpu) -> crate::vcpu::HexagonRegisters {
    let CpuState::Hexagon(s) = cpu.get_state().unwrap() else {
        panic!()
    };
    s.regs
}
fn configure(cpu: &mut dyn VCpu, edit: impl FnOnce(&mut crate::vcpu::HexagonRegisters)) {
    let mut r = regs(cpu);
    edit(&mut r);
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
}

#[test]
fn actual_hexagon_file_retains_each_cpus_committed_packet_count() {
    let f = Fixture::new();
    for count in [1, 2, 4] {
        // LLVM 23 hexagonv68: {r0=#42}.
        let mut source = f.source(count, &[0x7800_c540]);
        for cpu in &mut source.vcpus {
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(cpu.instruction_count(), 1);
        }
        let restored = f.restore(&source, count, u64::from(count));
        for (id, (a, b)) in source.vcpus.iter().zip(&restored.vcpus).enumerate() {
            assert_eq!(
                b.instruction_count(),
                a.instruction_count(),
                "CPU{id} committed packet count lost after actual file restore"
            );
        }
    }
}

/// The coordinator hands out budgets that a vCPU can spend in native code,
/// and the registers equal those of a CPU that steps single packets.
#[test]
fn a_turn_of_a_hexagon_cpu_is_one_budget() {
    // LLVM 23 hexagonv68:
    // { r0 = #0 }
    // loop: { r0 = add(r0,#1) ; r1 = xor(r1,r0) }
    // { r2 = add(r2,r1) ; jump loop }
    const PROGRAM: [u32; 5] = [
        0x7800_c000,
        0xb000_4020,
        0xf161_c001,
        0xf302_4102,
        0x59ff_fffc,
    ];
    let f = Fixture::new();
    for count in [1, 2] {
        let mut vm = f.source(count, &PROGRAM);
        vm.coordinator.online.fill(true);
        let turn = if count == 1 {
            coordinator::LONE_CPU_TURN
        } else {
            crate::vcpu::DEFAULT_RETIREMENT_QUANTUM
        };
        for turns in 1..=6u64 {
            assert!(vm.execute_turn().unwrap().is_none());
            assert_eq!(vm.coordinator.retired, turns * turn);
        }
        let mut reference = f.source(1, &PROGRAM);
        for _ in 0..vm.vcpus[0].instruction_count() {
            assert!(reference.vcpus[0].step_insn().unwrap().is_none());
        }
        let expected = regs(reference.vcpus[0].as_ref());
        assert_ne!(expected.r[2], 0);
        for cpu in &vm.vcpus {
            let actual = regs(cpu.as_ref());
            assert_eq!(actual.r, expected.r);
            assert_eq!(actual.c, expected.c);
        }
    }
}

#[test]
fn actual_hexagon_file_retains_a_pending_mmio_read_and_its_completion() {
    let f = Fixture::new();
    for count in [1, 2, 4] {
        // LLVM 23 hexagonv68: {r1=memw(r2)}; r2 names the modeled UART.
        let mut source = f.source(count, &[0x9182_c001]);
        for cpu in &mut source.vcpus {
            configure(cpu.as_mut(), |r| r.r[2] = 0xf000_0000);
            assert!(matches!(
                cpu.step_insn().unwrap(),
                Some(VcpuExit::MmioRead {
                    addr: 0xf000_0000,
                    size: 4
                })
            ));
            assert_eq!(cpu.instruction_count(), 0);
        }
        let mut restored = f.restore(&source, count, 0);
        for vm in [&mut source, &mut restored] {
            for (id, cpu) in vm.vcpus.iter_mut().enumerate() {
                let response = 0x1122_3300u32 + id as u32;
                cpu.complete_io_in(&response.to_le_bytes());
                let exit = cpu.step_insn().unwrap();
                assert!(
                    exit.is_none(),
                    "CPU{id} lost the saved input completion and requested input again: {exit:?}"
                );
                assert_eq!(regs(cpu.as_ref()).r[1], response);
                assert_eq!(cpu.instruction_count(), 1);
                assert_eq!(cpu.current_pc(), CODE + 4);
            }
        }
    }
}
#[test]
fn actual_hexagon_file_retains_local_load_locked_state_until_store_conditional() {
    let f = Fixture::new();
    for count in [1, 2, 4] {
        // LLVM 23 hexagonv68: {r1=memw_locked(r2)}; {memw_locked(r2,p0)=r3}.
        let mut source = f.source(count, &[0x9202_c001, 0xa0a2_c300]);
        for (id, cpu) in source.vcpus.iter_mut().enumerate() {
            let address = 0x2000 + 8 * id as u64;
            source
                .guest_mem
                .memory()
                .write_slice(&0x1122_3344u32.to_le_bytes(), GuestAddress(address))
                .unwrap();
            configure(cpu.as_mut(), |r| {
                r.r[2] = address as u32;
                r.r[3] = 0x5566_7788;
            });
            assert!(cpu.step_insn().unwrap().is_none());
        }
        let mut restored = f.restore(&source, count, u64::from(count));
        for vm in [&mut source, &mut restored] {
            for (id, cpu) in vm.vcpus.iter_mut().enumerate() {
                assert!(cpu.step_insn().unwrap().is_none());
                assert_eq!(
                    regs(cpu.as_ref()).p[0],
                    0xff,
                    "CPU{id} lost its modeled local reservation during file restore"
                );
            }
            for id in 0..count {
                let mut data = [0; 4];
                vm.guest_mem
                    .memory()
                    .read_slice(&mut data, GuestAddress(0x2000 + 8 * u64::from(id)))
                    .unwrap();
                assert_eq!(u32::from_le_bytes(data), 0x5566_7788);
            }
        }
    }
}

#[test]
fn last_hexagon_private_record_rejects_before_any_cpu_or_ram_mutation() {
    let f = Fixture::new();
    for count in [2, 4] {
        for missing in [false, true] {
            let mut source = f.source(count, &[0x7800_c540]);
            for cpu in &mut source.vcpus {
                cpu.step_insn().unwrap();
            }
            let mut bundle = source.take_snapshot_bundle(u64::from(count)).unwrap();
            let mut entries = bundle.take_backend_contexts().unwrap().entries().to_vec();
            if missing {
                *entries.last_mut().unwrap() = None;
            } else {
                entries.last_mut().unwrap().as_mut().unwrap().data[0] ^= 1;
            }
            let bundle = bundle.with_backend_contexts(entries).unwrap();
            bundle.save(&f.checkpoint).unwrap();
            let loaded = SnapshotBundle::load(&f.checkpoint).unwrap();
            let mut target = f.source(count, &[0x7800_c540]);
            target
                .guest_mem
                .memory()
                .write_slice(&[0x77], GuestAddress(0x2000))
                .unwrap();
            let before: Vec<_> = target
                .vcpus
                .iter()
                .map(|c| c.capture_backend_context().unwrap())
                .collect();
            let ram = target.guest_mem.try_read_all().unwrap();
            let error = target
                .restore_snapshot_bundle(&loaded)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains(if missing {
                    "missing private context"
                } else {
                    "tag differs"
                }),
                "{error}"
            );
            assert_eq!(
                target
                    .vcpus
                    .iter()
                    .map(|c| c.capture_backend_context().unwrap())
                    .collect::<Vec<_>>(),
                before
            );
            assert_eq!(target.guest_mem.try_read_all().unwrap(), ram);
            assert!(Vmm::new_resume_bundle(f.config(count), &loaded).is_err());
            std::fs::remove_file(&f.checkpoint).unwrap();
        }
    }
}
#[test]
fn absent_hexagon_private_section_retains_legacy_projection_semantics() {
    let f = Fixture::new();
    for count in [1, 2, 4] {
        let mut source = f.source(count, &[0x7800_c540]);
        for cpu in &mut source.vcpus {
            cpu.step_insn().unwrap();
        }
        let bundle = SnapshotBundle::new(source.take_snapshot(u64::from(count)).unwrap())
            .with_cpus(source.capture_cpu_states().unwrap())
            .unwrap();
        // Fresh SMP resume still requires the coordinator when private CPU
        // records are absent. Keep the single-CPU fixture in its older format.
        let bundle = if count > 1 {
            bundle
                .with_execution(source.capture_execution_state().unwrap())
                .unwrap()
        } else {
            bundle
        };
        assert!(bundle.backend_contexts().is_none());
        bundle.save(&f.checkpoint).unwrap();
        let loaded = SnapshotBundle::load(&f.checkpoint).unwrap();
        let target = Vmm::new_resume_bundle(f.config(count), &loaded).unwrap();
        for (id, cpu) in target.vcpus.iter().enumerate() {
            assert_eq!(
                rax_core::codec::serialize(&cpu.get_state().unwrap()).unwrap(),
                rax_core::codec::serialize(&loaded.cpus().unwrap().entries()[id].state).unwrap()
            );
            assert_eq!(
                cpu.instruction_count(),
                0,
                "legacy files cannot supply an omitted packet count"
            );
        }
    }
}

#[test]
fn comet_cold_boot_and_file_restore_keep_the_board_and_clock() {
    use crate::config::{HexagonBoardKind, HexagonIsa};
    let f = Fixture::new();
    let mut image = vec![0u8; 0x2000];
    // Two vmgettime calls followed by vmstop, encoded per HVM Table A-1.
    for (out, insn) in image
        .chunks_exact_mut(4)
        .zip([0x5480_c118u32, 0x5480_c118, 0x5480_c20c])
    {
        out.copy_from_slice(&insn.to_le_bytes());
    }
    image[0xfff] = 0x45;
    image[0x1200] = 0x67;
    std::fs::write(&f.kernel, &image).unwrap();
    let command = "x".repeat(511);
    let config = VmConfig::from_sources(
        CliConfig {
            kernel: Some(f.kernel.clone()),
            hexagon_board: Some(HexagonBoardKind::Comet),
            cmdline: Some(command.clone()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(config.arch, ArchKind::Hexagon);
    assert_eq!(config.backend, BackendKind::Emulator);
    assert_eq!(config.hexagon_isa, HexagonIsa::V68);
    assert_eq!(config.memory.bytes(), 128 << 20);
    assert_eq!(machine::from_config(&config).name(), "hexagon-comet");
    let mut source = Vmm::new(config).unwrap();
    assert_eq!(source.guest_mem.actual_size(), 128 << 20);
    assert_eq!(regs(&*source.vcpus[0]).r[29..], [(128 << 20) - 16, 0, 0]);
    assert!(
        source
            .guest_mem
            .memory()
            .read_obj::<u8>(GuestAddress(128 << 20))
            .is_err()
    );
    let mut loaded_image = vec![0; image.len()];
    source
        .guest_mem
        .memory()
        .read_slice(&mut loaded_image, GuestAddress(0))
        .unwrap();
    image[0x1000..0x11ff].copy_from_slice(command.as_bytes());
    assert_eq!(loaded_image, image);
    let cpu = &mut source.vcpus[0];
    assert_eq!(cpu.current_pc(), 0);
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&**cpu).r[..2], [0, 0]);
    source
        .take_snapshot_bundle(1)
        .unwrap()
        .save(&f.checkpoint)
        .unwrap();
    let loaded = SnapshotBundle::load(&f.checkpoint).unwrap();
    let unspecified = f.config(1);
    let mut wrong = unspecified.clone();
    wrong.hexagon_board = Some(HexagonBoardKind::Baremetal);
    assert!(wrong.validate_resume_bundle(&loaded).is_err());
    assert!(Vmm::new_resume_bundle(wrong, &loaded).is_err());
    assert!(
        VmConfig::from_checkpoint_bundle(
            &loaded,
            CliConfig {
                hexagon_board: Some(HexagonBoardKind::Baremetal),
                ..Default::default()
            }
        )
        .is_err()
    );

    // Restore must neither open nor re-load the original kernel.
    std::fs::remove_file(&f.kernel).unwrap();
    let inferred = VmConfig::from_checkpoint_bundle(&loaded, CliConfig::default()).unwrap();
    assert_eq!(inferred.hexagon_board, Some(HexagonBoardKind::Comet));
    assert!(unspecified.hexagon_board.is_none());
    for config in [inferred, unspecified] {
        let mut target = Vmm::new_resume_bundle(config, &loaded).unwrap();
        assert_eq!(target.machine().name(), "hexagon-comet");
        let cpu = &mut target.vcpus[0];
        assert_eq!(cpu.current_pc(), 4);
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&**cpu).r[..2], [6, 0]);
        assert!(matches!(cpu.step_insn().unwrap(), Some(VcpuExit::Shutdown)));
        assert_eq!(cpu.instruction_count(), 3);
    }
}

#[test]
fn comet_board_rejects_flat_missing_or_mixed_cpu_records() {
    use crate::config::HexagonBoardKind;
    let f = Fixture::new();
    let mut config = f.config(1);
    config.hexagon_board = Some(HexagonBoardKind::Comet);
    let target = Vmm::new_resume(config.clone()).unwrap();
    let record = target.vcpus[0].capture_backend_context().unwrap();
    for count in [1, 2] {
        let flat = f.source(count, &[0x7800_c540]);
        let mut bundle = flat.take_snapshot_bundle(0).unwrap();
        assert!(config.validate_resume_bundle(&bundle).is_err());
        let mut entries = bundle.take_backend_contexts().unwrap().entries().to_vec();
        assert!(
            VmConfig::from_checkpoint_bundle(
                &bundle,
                CliConfig {
                    hexagon_board: Some(HexagonBoardKind::Comet),
                    ..Default::default()
                }
            )
            .is_err()
        );
        if count == 2 {
            entries[0] = record.clone();
            for second in [entries[1].clone(), None] {
                entries[1] = second;
                bundle = bundle.with_backend_contexts(entries.clone()).unwrap();
                assert!(VmConfig::from_checkpoint_bundle(&bundle, CliConfig::default()).is_err());
                bundle.take_backend_contexts();
            }
        }
    }
}

#[test]
fn comet_config_and_standalone_backend_enforce_the_up_address_map() {
    use crate::config::{Address, FileConfig, HexagonBoardKind};
    let f = Fixture::new();
    let file: FileConfig = toml::from_str("hexagon_board = \"comet\"").unwrap();
    let cli = CliConfig {
        kernel: Some(f.kernel.clone()),
        ..Default::default()
    };
    let config = VmConfig::from_sources(cli.clone(), Some(file.clone())).unwrap();
    assert_eq!(config.hexagon_board, Some(HexagonBoardKind::Comet));
    assert!(config.cmdline.is_empty());
    let mut override_cli = cli.clone();
    override_cli.hexagon_board = Some(HexagonBoardKind::Baremetal);
    let bare = VmConfig::from_sources(override_cli, Some(file.clone())).unwrap();
    assert_eq!(machine::from_config(&bare).name(), "hexagon");
    assert_eq!(bare.memory, MemorySize::default());
    for bad in [
        CliConfig {
            arch: Some(ArchKind::Riscv64),
            ..cli.clone()
        },
        CliConfig {
            vcpus: Some(2),
            ..cli.clone()
        },
        CliConfig {
            memory: Some(MemorySize(0xab00_0001)),
            ..cli.clone()
        },
        CliConfig {
            initrd: Some(f.kernel.clone()),
            ..cli.clone()
        },
        CliConfig {
            hexagon_entry: Some(Address(2)),
            ..cli.clone()
        },
        CliConfig {
            hexagon_load_addr: Some(Address(1)),
            ..cli.clone()
        },
    ] {
        assert!(VmConfig::from_sources(bad, Some(file.clone())).is_err());
    }
    let backend = crate::backend::create(&config).unwrap();
    let vm = backend.create_vm().unwrap();
    assert!(vm.configure_cpu_topology(2, 128 << 20).is_err());
    assert!(vm.configure_cpu_topology(1, 0xab00_0001).is_err());
    vm.configure_cpu_topology(1, 0xab00_0000).unwrap();
    let ram =
        Arc::new(vm_memory::GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x2000)]).unwrap());
    assert!(vm.create_vcpu(1, ram.clone()).is_err());
    let _cpu = vm.create_vcpu(0, ram.clone()).unwrap();
    assert!(vm.create_vcpu(0, ram).is_err());
}

#[test]
fn comet_loader_checks_the_whole_image_before_publication() {
    use crate::config::{Address, HexagonBoardKind};
    let f = Fixture::new();
    let mut config = f.config(1);
    config.hexagon_board = Some(HexagonBoardKind::Comet);
    config.cmdline.clear();
    let m = machine::from_config(&config);
    let ram = vm_memory::GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x2000)]).unwrap();
    let empty = vec![0x5a; 0x2000];
    ram.write_slice(&empty, GuestAddress(0)).unwrap();
    for (image, load, entry) in [
        (vec![0; 3], 0, 0),
        (vec![0; 8], 0x1ffc, 0x1ffc),
        (vec![0; 8], 4, 0),
        (vec![0; 7], 4, 8),
        (vec![0; 8], 4, 6),
        (b"\x7fELF".to_vec(), 0, 0),
    ] {
        std::fs::write(&f.kernel, image).unwrap();
        config.hexagon_load_addr = Some(Address(load));
        config.hexagon_entry = Some(Address(entry));
        assert!(m.load_kernel(&ram, &config).is_err());
        let mut contents = vec![0; 0x2000];
        ram.read_slice(&mut contents, GuestAddress(0)).unwrap();
        assert_eq!(contents, empty);
    }
    config.hexagon_load_addr = Some(Address(0x1ff8));
    config.hexagon_entry = Some(Address(0x1ffc));
    std::fs::write(&f.kernel, [0x81; 8]).unwrap();
    let boot = m.load_kernel(&ram, &config).unwrap();
    let CpuState::Hexagon(state) = m.initial_cpu_state(&ram, &boot).unwrap() else {
        panic!()
    };
    assert_eq!(state.regs.pc(), 0x1ffc);
    assert_eq!(ram.read_obj::<u8>(GuestAddress(0x1fff)).unwrap(), 0x81);
}

#[test]
fn monitor_board_round_trips_the_system_file_without_changing_flat_boot() {
    use crate::config::HexagonBoardKind::{Baremetal, Comet, Monitor};
    let f = Fixture::new();
    // Persist both the private register file and the last V68N VTCM word,
    // which lies outside the 128 MiB legacy snapshot prefix.
    let words = [
        0x7800_c6e2u32, // R2=55
        0x6702_c000,    // SGP0=R2
        0xa188_c700,    // memw(R8)=R7
        0x6e80_c003,    // R3=SGP0
        0x9188_c002,    // R2=memw(R8)
    ];
    std::fs::write(
        &f.kernel,
        words
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let setup = |count| {
        VmConfig::from_sources(
            CliConfig {
                hexagon_board: Some(Monitor),
                hexagon_isa: Some(crate::config::HexagonIsa::V68),
                kernel: Some(f.kernel.clone()),
                memory: Some(MemorySize(128 << 20)),
                vcpus: Some(count),
                ..Default::default()
            },
            None,
        )
    };
    assert!(setup(2).is_ok());
    assert!(setup(7).is_err());
    let config = setup(1).unwrap();
    assert_eq!(config.arch, ArchKind::Hexagon);
    assert_eq!(config.backend, BackendKind::Emulator);
    let mut vm = Vmm::new(config).unwrap();
    let cpu = &mut vm.vcpus[0];
    assert_eq!(cpu.current_pc(), 0);
    configure(&mut **cpu, |r| {
        r.r[8] = 0xd87f_fffc;
        r.r[7] = 0x1234_abcd;
    });
    for _ in 0..3 {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert_eq!(regs(&**cpu).r[2], 55);
    assert_eq!(
        vm.guest_mem
            .memory()
            .read_obj::<[u8; 4]>(GuestAddress(0xd87f_fffc))
            .unwrap(),
        0x1234_abcdu32.to_le_bytes()
    );
    vm.take_snapshot_bundle(1)
        .unwrap()
        .save(&f.checkpoint)
        .unwrap();
    let saved = SnapshotBundle::load(&f.checkpoint).unwrap();
    for board in [Baremetal, Comet] {
        assert!(
            VmConfig::from_checkpoint_bundle(
                &saved,
                CliConfig {
                    hexagon_board: Some(board),
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
    let inferred = VmConfig::from_checkpoint_bundle(&saved, CliConfig::default()).unwrap();
    assert_eq!(inferred.hexagon_board, Some(Monitor));
    let mut resumed = Vmm::new_resume_bundle(inferred, &saved).unwrap();
    let cpu = &mut resumed.vcpus[0];
    assert_eq!(cpu.current_pc(), 12);
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&**cpu).r[3], 55);
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&**cpu).r[2], 0x1234_abcd);
    assert_eq!(cpu.instruction_count(), 5);
}

#[test]
fn monitor_threads_restore_pending_start_shared_state_and_vm_turns() {
    use crate::config::{HexagonBoardKind, HexagonIsa};
    let f = Fixture::new();
    let mut image = vec![0u8; 0x110];
    // EVB=R1, START(R4), STOP(R4). The worker observes HTID, EVB
    // and MODECTL after the supervisor has stopped itself.
    for (offset, word) in [
        (0, 0x6701_c010u32),
        (4, 0x6464_c020),
        (8, 0x6464_c000),
        (0x100, 0x6e88_c006),
        (0x104, 0x6e90_c008),
        (0x108, 0x6e91_c005),
        (0x10c, 0x6464_c000),
    ] {
        image[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    }
    std::fs::write(&f.kernel, image).unwrap();
    let config = VmConfig::from_sources(
        CliConfig {
            hexagon_board: Some(HexagonBoardKind::Monitor),
            hexagon_isa: Some(HexagonIsa::V68),
            kernel: Some(f.kernel.clone()),
            memory: Some(MemorySize(128 << 20)),
            vcpus: Some(2),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let mut vm = Vmm::new(config).unwrap();
    assert_eq!(vm.coordinator.online, [true, true]);
    configure(&mut *vm.vcpus[0], |r| {
        r.r[1] = 0x100;
        r.r[4] = 2;
    });
    assert!(vm.vcpus[0].step_insn().unwrap().is_none());
    let idle = vm.vcpus[1].capture_backend_context().unwrap();
    assert!(vm.vcpus[0].step_insn().unwrap().is_none());
    vm.take_snapshot_bundle(2)
        .unwrap()
        .save(&f.checkpoint)
        .unwrap();
    let mut saved = SnapshotBundle::load(&f.checkpoint).unwrap();
    for record in saved.backend_contexts().unwrap().entries() {
        assert_eq!(&record.as_ref().unwrap().data[..8], b"RAXHS012");
    }
    let inferred = VmConfig::from_checkpoint_bundle(&saved, CliConfig::default()).unwrap();
    assert_eq!(inferred.hexagon_board, Some(HexagonBoardKind::Monitor));
    assert_eq!(inferred.vcpus, 2);
    let mut resumed = Vmm::new_resume_bundle(inferred.clone(), &saved).unwrap();
    assert_eq!(resumed.coordinator.online, [true, true]);
    for index in 0..2 {
        let turn = resumed.execute_turn().unwrap().unwrap();
        assert_eq!(turn.cpu_index, index);
        assert!(matches!(turn.exit, VcpuExit::Hlt));
    }
    let worker = regs(&*resumed.vcpus[1]);
    assert_eq!((worker.r[6], worker.r[8], worker.r[5]), (1, 0x100, 2));
    assert_eq!(resumed.vcpus[0].instruction_count(), 3);
    assert_eq!(resumed.vcpus[1].instruction_count(), 4);
    let stopped = resumed.take_snapshot_bundle(7).unwrap();
    let mut target = Vmm::new_resume_bundle(inferred, &stopped).unwrap();
    for cpu in &mut target.vcpus {
        let before = cpu.instruction_count();
        assert!(matches!(cpu.step_insn().unwrap(), Some(VcpuExit::Hlt)));
        assert_eq!(cpu.instruction_count(), before);
    }
    // Both records are individually valid. Mixing different generations of
    // the core must fail before any replacement becomes externally visible.
    let mut entries = saved.take_backend_contexts().unwrap().entries().to_vec();
    entries[1] = idle;
    let mixed = saved.with_backend_contexts(entries).unwrap();
    let snapshot = |vm: &Vmm| {
        vm.vcpus
            .iter()
            .map(|cpu| cpu.capture_backend_context().unwrap())
            .collect::<Vec<_>>()
    };
    let before = snapshot(&target);
    target
        .guest_mem
        .memory()
        .write_slice(&[0x5a], GuestAddress(0x2000))
        .unwrap();
    let error = target
        .restore_snapshot_bundle(&mixed)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("inconsistent Hexagon shared core records"),
        "{error}"
    );
    assert_eq!(snapshot(&target), before);
    assert_eq!(
        target
            .guest_mem
            .memory()
            .read_obj::<u8>(GuestAddress(0x2000))
            .unwrap(),
        0x5a
    );
}
