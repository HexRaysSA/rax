//! Actual platform adapters must retain private controls and device phase.
use super::*;
use crate::config::{CliConfig, MemorySize};
use crate::snapshot::{BackendContext, SnapshotBundle};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use vm_memory::{Bytes, GuestAddress};

mod el2_profile;
mod fp_traps;
mod restricted_fp;
mod v6t2_fp;

static NEXT: AtomicU64 = AtomicU64::new(0);
const CODE: u64 = 0x5000_0100;
const CONTROLS: [u32; 4] = [0x0050_0000, 0x00f0_0000, 0x8050_0000, 0x80f0_0000];
const VIC_PENDING: u32 = 1 << 12;
const VIC_ENABLED: u32 = 1 << 13;
// Keep the software-pending VIC input masked so WFI reaches a stop.
const GUEST: [u32; 12] = [
    0xee01_0f50,
    0xe588_3010, // STR r3, [r8, #0x10] (VICINTENABLE).
    0xe588_9018, // STR r9, [r8, #0x18] (VICSOFTINT).
    0xe582_403c,
    0xe582_5008,
    0xe582_6044,
    0xe320_f003,
    0xee11_1f50,
    0xe592_7040,
    0xe598_a018, // LDR r10, [r8, #0x18] (VICSOFTINT).
    0xe598_b010, // LDR r11, [r8, #0x10] (VICINTENABLE).
    0xe320_f003,
];

#[test]
fn a32_checkpoint_rejects_a_different_isa_before_publication() {
    use crate::config::Aarch32Isa;

    let fixture = Fixture::new();
    let mut config = fixture.config(1);
    config.aarch32_isa = Aarch32Isa::V7A;
    let source = Vmm::new_resume(config.clone()).unwrap();
    let bundle = source.take_snapshot_bundle(0).unwrap();
    drop(source);

    let target_config = VmConfig::from_checkpoint_bundle(
        &bundle,
        CliConfig {
            aarch32_isa: Some(Aarch32Isa::V8A32),
            ..Default::default()
        },
    )
    .unwrap();
    let mut target = Vmm::new_resume(target_config.clone()).unwrap();
    let CpuState::Aarch32(mut sentinel) = target.vcpus[0].get_state().unwrap() else {
        panic!("expected AArch32 CPU");
    };
    sentinel.regs.r[0] = 0x1234_5678;
    target.vcpus[0]
        .set_state(&CpuState::Aarch32(sentinel))
        .unwrap();
    target
        .guest_mem
        .memory()
        .write_obj(5u8, GuestAddress(CODE))
        .unwrap();
    let before = contexts(&target);

    let warm = target.restore_snapshot_bundle(&bundle);
    let base = target.restore_snapshot(bundle.base());
    let cold = Vmm::new_resume_bundle(target_config, &bundle).map(drop);
    for (entry, result) in [("warm", warm), ("base", base), ("cold", cold)] {
        assert!(
            matches!(result, Err(Error::InvalidConfig(ref reason)) if reason.contains("AArch32 ISA")),
            "{entry} restore returned {result:?}"
        );
    }
    assert_eq!(contexts(&target), before);
    assert_eq!(
        target
            .guest_mem
            .memory()
            .read_obj::<u8>(GuestAddress(CODE))
            .unwrap(),
        5
    );
    drop(target);
    Vmm::new_resume_bundle(config, &bundle).unwrap();
}

struct Fixture {
    kernel: PathBuf,
    checkpoint: PathBuf,
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn armv6_turns_retire_a_native_loop_in_every_clock_mode() {
    use rax_core::timing::ClockMode;

    for (count, clock_mode, profile) in [
        (1, ClockMode::Wall, false),
        (1, ClockMode::Retired, false),
        (2, ClockMode::Wall, false),
        (2, ClockMode::Retired, false),
        (1, ClockMode::Wall, true),
    ] {
        let fixture = Fixture::new();
        let mut config = fixture.config(count);
        config.clock_mode = Some(clock_mode);
        config.profile = profile;
        let mut vm = Vmm::new_resume(config).unwrap();
        vm.guest_mem
            .memory()
            .write_slice(&0xeaff_fffeu32.to_le_bytes(), GuestAddress(CODE))
            .unwrap();
        for cpu in &mut vm.vcpus {
            let CpuState::Aarch32(mut state) = cpu.get_state().unwrap() else {
                panic!("expected the SMDK6410 vCPU");
            };
            state.regs.pc = CODE as u32;
            cpu.set_state(&CpuState::Aarch32(state)).unwrap();
        }
        vm.coordinator.online.fill(true);
        for _ in 0..count {
            vm.execute_turn().unwrap();
        }
        // A lone CPU waits for nobody. The profile observes each instruction.
        let turn = if count == 1 && clock_mode == ClockMode::Wall && !profile {
            coordinator::LONE_CPU_TURN
        } else {
            crate::vcpu::DEFAULT_RETIREMENT_QUANTUM
        };
        assert_eq!(vm.coordinator.retired, u64::from(count) * turn);
        let is_native = !profile && std::env::var_os("RAX_NO_JIT").is_none();
        for cpu in &vm.vcpus {
            assert_eq!(cpu.instruction_count(), turn);
            let native = cpu.bounded_native_test_count();
            if is_native {
                assert!(native >= turn - 100, "{native} in {clock_mode:?}");
            } else {
                assert_eq!(native, 0);
            }
        }
    }
}

impl Fixture {
    fn new() -> Self {
        let prefix = std::env::temp_dir().join(format!(
            "rax-backend-context-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let kernel = prefix.with_extension("kernel");
        std::fs::write(&kernel, [0; 64]).unwrap();
        Self {
            kernel,
            checkpoint: prefix.with_extension("rax"),
        }
    }
    fn config(&self, count: u8) -> VmConfig {
        let mut config = VmConfig::from_sources(
            CliConfig {
                arch: Some(ArchKind::Armv7a),
                backend: Some(BackendKind::Emulator),
                kernel: Some(self.kernel.clone()),
                vcpus: Some(count),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        config.memory = MemorySize(128 << 20);
        config
    }
    fn source(&self, count: u8) -> Vmm {
        let mut vm = Vmm::new_resume(self.config(count)).unwrap();
        for index in 0..usize::from(count) {
            let code = CODE + 0x100 * index as u64;
            for (i, word) in GUEST.iter().enumerate() {
                vm.guest_mem
                    .memory()
                    .write_slice(&word.to_le_bytes(), GuestAddress(code + i as u64 * 4))
                    .unwrap();
            }
            let CpuState::Aarch32(mut state) = vm.vcpus[index].get_state().unwrap() else {
                panic!()
            };
            state.regs.pc = code as u32;
            state.regs.r[0] = CONTROLS[index];
            state.regs.r[2] = 0x7f00_6000;
            state.regs.r[3] = VIC_ENABLED;
            state.regs.r[4] = 17;
            state.regs.r[5] = (1 << 21) | (1 << 20);
            state.regs.r[6] = 1 << 4;
            state.regs.r[8] = 0x7120_0000;
            state.regs.r[9] = VIC_PENDING;
            vm.vcpus[index]
                .set_state(&CpuState::Aarch32(state))
                .unwrap();
            assert!(matches!(vm.vcpus[index].run().unwrap(), VcpuExit::Hlt));
            assert_eq!(vm.vcpus[index].instruction_count(), 7);
        }
        let mut uart = vm.s3c_uart.as_ref().unwrap().lock().unwrap();
        uart.queue_input(&[0x39, 0xa6]);
        uart.write(0x38, 0xe);
        drop(uart);
        vm
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.kernel);
        let _ = std::fs::remove_file(&self.checkpoint);
    }
}
fn contexts(vm: &Vmm) -> Vec<Option<BackendContext>> {
    vm.vcpus
        .iter()
        .map(|cpu| cpu.capture_backend_context().unwrap())
        .collect()
}
fn resume(vm: &mut Vmm) {
    for (index, cpu) in vm.vcpus.iter_mut().enumerate() {
        assert_eq!(cpu.current_pc(), CODE + index as u64 * 0x100 + 28);
        cpu.wake();
        assert!(matches!(cpu.run().unwrap(), VcpuExit::Hlt));
        let CpuState::Aarch32(state) = cpu.get_state().unwrap() else {
            panic!()
        };
        assert_eq!(state.regs.r[1], CONTROLS[index], "CPACR/{index}");
        assert_eq!(state.regs.r[7], 13, "PWM phase/{index}");
        assert_eq!(state.regs.r[10], VIC_PENDING, "pending VIC/{index}");
        assert_eq!(state.regs.r[11], VIC_ENABLED, "enabled VIC/{index}");
        assert_eq!(cpu.instruction_count(), GUEST.len() as u64);
    }
}

#[test]
fn backend_context_files_resume_one_two_four_actual_s3c_adapters() {
    let continue_guest = |vm: &mut Vmm| {
        resume(vm);
        {
            let mut uart = vm.s3c_uart.as_ref().unwrap().lock().unwrap();
            assert!(uart.irq_pending());
            assert_eq!(uart.read(0x24), 0x39);
            assert_eq!(uart.read(0x24), 0xa6);
            assert!(!uart.irq_pending());
        }
        contexts(vm)
    };
    for count in [1, 2, 4] {
        let fixture = Fixture::new();
        let config = fixture.config(count);
        let mut uninterrupted = fixture.source(count);
        let before = contexts(&uninterrupted);
        let bundle = uninterrupted
            .take_snapshot_bundle(7 * u64::from(count))
            .unwrap();
        assert_eq!(bundle.backend_contexts().unwrap().entries(), before);
        bundle.save(&fixture.checkpoint).unwrap();
        drop(bundle);
        let continued = continue_guest(&mut uninterrupted);
        drop(uninterrupted);
        std::fs::remove_file(&fixture.kernel).unwrap();

        let loaded = SnapshotBundle::load(&fixture.checkpoint).unwrap();
        assert_eq!(loaded.backend_contexts().unwrap().entries(), before);
        let mut restored = Vmm::new_resume_bundle(config, &loaded).unwrap();
        assert_eq!(contexts(&restored), before);
        assert_eq!(continue_guest(&mut restored), continued);
    }
}

#[test]
fn invalid_final_backend_context_rejects_before_cpu_ram_or_uart_changes() {
    let fixture = Fixture::new();
    let source = fixture.source(4);
    let cpus = source.capture_cpu_states().unwrap();
    let original = contexts(&source);
    let mut target = Vmm::new_resume(fixture.config(4)).unwrap();
    target
        .guest_mem
        .memory()
        .write_slice(&[0xa5; 4096], GuestAddress(0))
        .unwrap();
    target
        .s3c_uart
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .queue_input(&[0x77]);
    let before = contexts(&target);
    for mutation in 0..4 {
        let mut entries = original.clone();
        let last = entries.last_mut().unwrap().as_mut().unwrap();
        match mutation {
            0 => last.kind = u32::MAX,
            1 => last.data[0] ^= 0x80,
            2 => {
                last.data.pop();
            }
            3 => {
                last.data[8..12].copy_from_slice(&0u32.to_le_bytes());
            }
            _ => unreachable!(),
        }
        let bundle = SnapshotBundle::new(source.take_snapshot(28).unwrap())
            .with_cpus(cpus.clone())
            .unwrap()
            .with_backend_contexts(entries)
            .unwrap();
        assert!(
            target.restore_snapshot_bundle(&bundle).is_err(),
            "mutation {mutation}"
        );
        assert_eq!(contexts(&target), before);
        let mut memory = [0; 4096];
        target
            .guest_mem
            .memory()
            .read_slice(&mut memory, GuestAddress(0))
            .unwrap();
        assert_eq!(memory, [0xa5; 4096]);
    }
}

#[test]
fn conflicting_aarch32_halt_state_is_rejected_before_restore() {
    let fixture = Fixture::new();
    let mut source = fixture.source(2);
    let mut target = Vmm::new_resume(fixture.config(2)).unwrap();
    let bundle = source.take_snapshot_bundle(14).unwrap();
    let valid_cpus = bundle.cpus().unwrap().entries().to_vec();
    let valid_private = bundle.backend_contexts().unwrap().entries().to_vec();
    assert!(valid_cpus[1].emulator.halted);

    let addr = GuestAddress(CODE);
    let sentinel = [0xa5; 16];
    target
        .guest_mem
        .memory()
        .write_slice(&sentinel, addr)
        .unwrap();
    target
        .s3c_uart
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .queue_input(&[0x77]);
    let before = contexts(&target);
    std::fs::remove_file(&fixture.kernel).unwrap();
    let assert_rejected = |target: &mut Vmm, bundle: &SnapshotBundle| {
        let warm = target.restore_snapshot_bundle(bundle).unwrap_err();
        assert!(warm.to_string().contains("public halt state"), "{warm}");
        let config = VmConfig::from_checkpoint_bundle(bundle, CliConfig::default()).unwrap();
        let cold = Vmm::new_resume_bundle(config, bundle).err().unwrap();
        assert!(cold.to_string().contains("public halt state"), "{cold}");

        assert_eq!(contexts(target), before);
        let mut ram = [0; 16];
        target
            .guest_mem
            .memory()
            .read_slice(&mut ram, addr)
            .unwrap();
        assert_eq!(ram, sentinel);
    };

    let mut missing_halt = valid_cpus.clone();
    missing_halt[1].emulator.halted = false;
    let bundle = bundle.with_cpus(missing_halt).unwrap();
    assert_rejected(&mut target, &bundle);

    // Earlier writers could omit the halt flag of a waiting private CPU.
    let mut legacy = valid_private.clone();
    let raw = &mut legacy[1].as_mut().unwrap().data;
    let hstr = raw.split_off(raw.len() - 4);
    assert_eq!(hstr, [0; 4]);
    raw[..8].copy_from_slice(b"RAXS3C02");
    let mut legacy_cpus = bundle.cpus().unwrap().entries().to_vec();
    let CpuState::Aarch32(registers) = &mut legacy_cpus[1].state else {
        unreachable!();
    };
    registers.regs.spsr = 0;
    registers.sregs = Default::default();
    let bundle = bundle
        .with_cpus(legacy_cpus)
        .unwrap()
        .with_backend_contexts(legacy)
        .unwrap();
    let legacy_target = Vmm::new_resume_bundle(
        VmConfig::from_checkpoint_bundle(&bundle, CliConfig::default()).unwrap(),
        &bundle,
    )
    .unwrap();
    assert!(legacy_target.vcpus[1].get_emulator_state().unwrap().halted);
    drop(legacy_target);

    source.vcpus[1].wake();
    let mut false_halt = valid_private.clone();
    false_halt[1] = source.vcpus[1].capture_backend_context().unwrap();
    let bundle = bundle
        .with_cpus(valid_cpus)
        .unwrap()
        .with_backend_contexts(false_halt)
        .unwrap();
    assert_rejected(&mut target, &bundle);

    let bundle = bundle.with_backend_contexts(valid_private).unwrap();
    target.restore_snapshot_bundle(&bundle).unwrap();
    assert!(target.vcpus[1].get_emulator_state().unwrap().halted);
    resume(&mut target);
}

#[test]
fn backend_contexts_cannot_be_dropped_by_base_or_cpu_set_extraction() {
    let fixture = Fixture::new();
    let source = fixture.source(1);
    let build = || {
        SnapshotBundle::new(source.take_snapshot(7).unwrap())
            .with_cpus(source.capture_cpu_states().unwrap())
            .unwrap()
            .with_backend_contexts(contexts(&source))
            .unwrap()
    };
    assert!(build().into_base().is_err());
    assert!(build().into_parts().is_err());
    let mut missing = build();
    missing.take_cpus();
    assert!(missing.save(&fixture.checkpoint).is_err());
    assert!(!fixture.checkpoint.exists());
}

// The current S3C payloads begin with a fixed-width ID and the complete typed CPU.
// Preserve its remaining controller/adapter bytes exactly. Checking the decoded
// prefix against re-encoding prevents a wire-layout change from going unnoticed.
fn profile_cpu(context: &BackendContext) -> (u32, rax_isa_arm::aarch32::cpu::Armv7Cpu, usize) {
    assert_eq!(context.kind, crate::snapshot::S3C64XX_CONTEXT);
    assert!(matches!(
        &context.data[..8],
        b"RAXS3C02"
            | b"RAXS3C03"
            | b"RAXS3C04"
            | b"RAXS3C05"
            | b"RAXS3C06"
            | b"RAXS3C07"
            | b"RAXS3C08"
            | b"RAXS3C09"
            | b"RAXS3C10"
    ));
    let mut reader = std::io::Cursor::new(&context.data[8..]);
    let id: u32 = rax_core::codec::deserialize_from(&mut reader).unwrap();
    let cpu: rax_isa_arm::aarch32::cpu::Armv7Cpu =
        rax_core::codec::deserialize_from(&mut reader).unwrap();
    let length = reader.position() as usize;
    assert_eq!(
        rax_core::codec::serialize(&(id, &cpu)).unwrap(),
        &context.data[8..8 + length]
    );
    (id, cpu, 8 + length)
}

#[test]
fn a32_vm_config_selects_arm11_vfp_admission_through_checkpoint() {
    use crate::config::Aarch32Isa;
    const RUNFAST: u32 = (1 << 25) | (1 << 24);
    const PROGRAM: [u32; 22] = [
        0xee11_0f50, // MRC p15, 0, r0, c1, c0, 2 (reset CPACR)
        0xee01_7f50, // MCR p15, 0, r7, c1, c0, 2 (enable CP10/11)
        0xeef7_1a10, // VMRS r1, MVFR0
        0xeef6_2a10, // VMRS r2, MVFR1
        0xeef8_5a10, // VMRS r5, FPEXC
        0xeee8_3a10, // VMSR FPEXC, r3
        0xeee1_4a10, // VMSR FPSCR, r4
        0xee31_0a02, // VADD.F32 s0, s2, s4
        0xeeb7_0a00, // VMOV.F32 s0, #1.0
        0xee71_0b02, // VADD.F64 d16, d1, d2
        0xee11_6f50, // MRC p15, 0, r6, c1, c0, 2 (restore CPACR)
        0xeee1_8a10, // VMSR FPSCR, r8 (enable DN and FZ)
        0xee23_0a04, // VMUL.F32 s0, s6, s8
        0xeef1_9a10, // VMRS r9, FPSCR
        0xee25_0a44, // VNMUL.F32 s0, s10, s8
        0xeef1_9a10, // VMRS r9, FPSCR
        0xeee1_4a10, // VMSR FPSCR, r4 (clear DN, FZ, and status)
        0xee26_0a47, // VNMUL.F32 s0, s12, s14
        0xeef1_9a10, // VMRS r9, FPSCR
        0xeee1_4a10, // VMSR FPSCR, r4 (clear accumulated IOC)
        0xee06_8a47, // VMLS.F32 s16, s12, s14
        0xeef1_9a10, // VMRS r9, FPSCR
    ];
    let fixture = Fixture::new();
    for isa in [Aarch32Isa::V6, Aarch32Isa::V6K, Aarch32Isa::V7A] {
        let legacy = isa != Aarch32Isa::V7A;
        let mut config = fixture.config(1);
        config.aarch32_isa = isa;
        let mut vm = Vmm::new_resume(config).unwrap();
        let program: Vec<u8> = PROGRAM.into_iter().flat_map(u32::to_le_bytes).collect();
        vm.guest_mem
            .memory()
            .write_slice(&program, GuestAddress(CODE))
            .unwrap();
        let CpuState::Aarch32(mut state) = vm.vcpus[0].get_state().unwrap() else {
            panic!("expected AArch32 CPU");
        };
        state.regs.pc = CODE as u32;
        state.regs.r[3] = 1 << 30; // EN
        state.regs.r[4] = 0; // Reset FPSCR, including DN and FZ clear.
        state.regs.r[7] = 0x00f0_0000;
        state.regs.r[8] = RUNFAST;
        state.regs.s[2] = 1.0_f32.to_bits();
        state.regs.s[4] = 2.0_f32.to_bits();
        state.regs.s[6] = 0x8000_0001;
        state.regs.s[8] = 1.0_f32.to_bits();
        state.regs.s[10] = 0x7f80_0009; // Signaling NaN.
        state.regs.s[12] = 0;
        state.regs.s[14] = f32::INFINITY.to_bits();
        state.regs.s[16] = 1.0_f32.to_bits();
        vm.vcpus[0].set_state(&CpuState::Aarch32(state)).unwrap();
        for _ in 0..8 {
            assert!(vm.vcpus[0].step_insn().unwrap().is_none());
        }
        let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
            panic!("expected AArch32 CPU");
        };
        let expected = if legacy {
            [0x1111_1111, 0, 0]
        } else {
            [0x1011_0222, 0x1111_1111, 1 << 30]
        };
        assert_eq!(
            [
                state.regs.r[1],
                state.regs.r[2],
                state.regs.r[5] & (1 << 30)
            ],
            expected,
            "{isa:?}"
        );
        assert_eq!(state.regs.s[0], 3.0_f32.to_bits(), "{isa:?}");
        assert_eq!(state.regs.r[0], if legacy { 0 } else { 0x00f0_0000 });
        if isa == Aarch32Isa::V6K {
            vm.take_snapshot_bundle(8)
                .unwrap()
                .save(&fixture.checkpoint)
                .unwrap();
            let file = SnapshotBundle::load(&fixture.checkpoint).unwrap();
            let config = VmConfig::from_checkpoint_bundle(&file, CliConfig::default()).unwrap();
            assert_eq!(config.aarch32_isa, isa);
            vm = Vmm::new_resume_bundle(config, &file).unwrap();
            vm.vcpus[0].set_current_pc(CODE + 10 * 4).unwrap();
            assert!(vm.vcpus[0].step_insn().unwrap().is_none());
            let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
                panic!("expected restored AArch32 CPU");
            };
            assert_eq!(state.regs.r[6], 0x00f0_0000);
            let pc = CODE + 7 * 4;
            vm.vcpus[0].set_current_pc(pc).unwrap();
            let retired = vm.vcpus[0].instruction_count();
            assert!(vm.vcpus[0].step_insn().unwrap().is_none());
            assert_eq!(vm.vcpus[0].current_pc(), pc + 4);
            assert_eq!(vm.vcpus[0].instruction_count(), retired + 1);
            vm.vcpus[0].set_current_pc(CODE + 11 * 4).unwrap();
            for _ in 0..3 {
                assert!(vm.vcpus[0].step_insn().unwrap().is_none());
            }
            let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
                panic!("expected restored AArch32 CPU");
            };
            assert_eq!(state.regs.s[0], 0, "ARM1176 flush sign after restore");
            assert_eq!(state.regs.r[9], RUNFAST | 0x80);
            for _ in 0..2 {
                assert!(vm.vcpus[0].step_insn().unwrap().is_none());
            }
            let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
                panic!("expected restored AArch32 CPU");
            };
            assert_eq!(
                state.regs.s[0], 0x7fc0_0000,
                "ARM1176 default NaN after restore"
            );
            assert_eq!(state.regs.r[9], RUNFAST | 0x81);
            for _ in 0..3 {
                assert!(vm.vcpus[0].step_insn().unwrap().is_none());
            }
            let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
                panic!("expected restored AArch32 CPU");
            };
            assert_eq!(
                state.regs.s[0], 0x7fc0_0000,
                "invalid product with DN clear"
            );
            assert_eq!(state.regs.r[9], 1);
            for _ in 0..3 {
                assert!(vm.vcpus[0].step_insn().unwrap().is_none());
            }
            let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
                panic!("expected restored AArch32 CPU");
            };
            assert_eq!(state.regs.s[16], 0x7fc0_0000, "invalid VMLS product");
            assert_eq!(state.regs.r[9], 1);
        }
        for index in [8, 9] {
            let pc = CODE + 4 * index;
            vm.vcpus[0].set_current_pc(pc).unwrap();
            let retired = vm.vcpus[0].instruction_count();
            assert!(vm.vcpus[0].step_insn().unwrap().is_none());
            assert_eq!(
                vm.vcpus[0].current_pc(),
                if legacy { 4 } else { pc + 4 },
                "{isa:?}"
            );
            assert_eq!(
                vm.vcpus[0].instruction_count(),
                retired + u64::from(!legacy),
                "{isa:?}"
            );
        }
    }
}

#[test]
fn a32_fp_transfer_revision_survives_checkpoint_restore() {
    use crate::config::Aarch32Isa;

    const TRANSFERS: [u32; 17] = [
        0xeef1_da10, // VMRS SP, FPSCR
        0xeee1_da10, // VMSR FPSCR, SP
        0xee11_da10, // VMOV SP, S2
        0xee01_da10, // VMOV S2, SP
        0xec52_da11, // VMOV SP, R2, S2, S3
        0xec5d_2a11, // VMOV R2, SP, S2, S3
        0xec42_da11, // VMOV S2, S3, SP, R2
        0xec4d_2a11, // VMOV S2, S3, R2, SP
        0xec52_db11, // VMOV SP, R2, D1
        0xec5d_2b11, // VMOV R2, SP, D1
        0xec42_db11, // VMOV D1, SP, R2
        0xec4d_2b11, // VMOV D1, R2, SP
        0xee21_db10, // VMOV.32 D1[1], SP
        0xee31_db10, // VMOV.32 SP, D1[1]
        0xee01_db70, // VMOV.16 D1[1], SP
        0xee91_db70, // VMOV.U16 SP, D1[1]
        0xeea0_db10, // VDUP.32 Q0, SP
    ];
    let check = |vm: &mut Vmm, thumb: bool, legacy: bool| {
        for (raw, reject, skip) in TRANSFERS
            .map(|raw| (raw, thumb && legacy, false))
            .into_iter()
            .chain([
                (0xeef5_2a10, legacy, false), // VMRS R2, MVFR2
                (0xee11_2a10, false, false),  // VMOV R2, S2
                (if thumb { 0xffbc_0c41 } else { 0xf3bc_0c41 }, false, false), // VDUP.32 Q0, D1[1]
            ])
            .chain(thumb.then_some((TRANSFERS[0], false, true)))
        {
            let mut bytes = Vec::new();
            if skip {
                bytes.extend_from_slice(&0xbf08u16.to_le_bytes()); // IT EQ with Z clear.
            }
            if thumb {
                bytes.extend_from_slice(&raw.rotate_left(16).to_le_bytes());
            } else {
                bytes.extend_from_slice(&raw.to_le_bytes());
            }
            vm.guest_mem
                .memory()
                .write_slice(&bytes, GuestAddress(CODE))
                .unwrap();
            let vcpu = &mut vm.vcpus[0];
            let CpuState::Aarch32(mut state) = vcpu.get_state().unwrap() else {
                panic!("expected AArch32 CPU");
            };
            state.regs.pc = CODE as u32;
            state.regs.cpsr = 0x13 | (u32::from(thumb) << 5);
            state.regs.r[2] = 0x7473_7271;
            state.regs.sp = 0x4000_0080;
            state.regs.fpscr = 0xa000_0000;
            state.regs.s[..4].copy_from_slice(&[0, 0, 0x4433_2211, 0x8877_6655]);
            let seed = state.regs.clone();
            vcpu.set_state(&CpuState::Aarch32(state)).unwrap();
            if skip {
                assert!(vcpu.step_insn().unwrap().is_none());
                assert_eq!(vcpu.current_pc(), CODE + 2);
            }
            let before = vcpu.instruction_count();

            assert!(vcpu.step_insn().unwrap().is_none());
            let label = format_args!("{raw:#010x} thumb={thumb} legacy={legacy} skip={skip}");
            assert_eq!(
                vcpu.current_pc(),
                if reject { 4 } else { CODE + bytes.len() as u64 },
                "{label}"
            );
            assert_eq!(
                vcpu.instruction_count(),
                before + u64::from(!reject),
                "{label}"
            );
            let CpuState::Aarch32(state) = vcpu.get_state().unwrap() else {
                panic!("expected AArch32 CPU");
            };
            if reject {
                assert_eq!(state.regs.cpsr & 0x3f, 0x1b, "{label}");
                assert_eq!(state.regs.r[2], seed.r[2], "{label}");
                assert_eq!(state.regs.fpscr, seed.fpscr, "{label}");
                assert_eq!(state.regs.s, seed.s, "{label}");
                let context = vcpu.capture_backend_context().unwrap().unwrap();
                assert_eq!(profile_cpu(&context).1.regs_svc[0], seed.sp, "{label}");
            } else if skip {
                assert_eq!(state.regs.r[2], seed.r[2], "{label}");
                assert_eq!(state.regs.sp, seed.sp, "{label}");
                assert_eq!(state.regs.fpscr, seed.fpscr, "{label}");
                assert_eq!(state.regs.s, seed.s, "{label}");
            } else {
                assert_ne!(
                    (
                        state.regs.r[2],
                        state.regs.sp,
                        state.regs.fpscr,
                        state.regs.s
                    ),
                    (seed.r[2], seed.sp, seed.fpscr, seed.s),
                    "{label}"
                );
            }
        }
    };

    for isa in [Aarch32Isa::V7A, Aarch32Isa::V8A32] {
        let fixture = Fixture::new();
        let mut config = fixture.config(1);
        config.aarch32_isa = isa;
        let mut source = Vmm::new_resume(config).unwrap();
        let legacy = isa == Aarch32Isa::V7A;
        check(&mut source, true, legacy);
        check(&mut source, false, legacy);

        let bundle = source
            .take_snapshot_bundle(source.vcpus[0].instruction_count())
            .unwrap();
        bundle.save(&fixture.checkpoint).unwrap();
        source.restore_snapshot_bundle(&bundle).unwrap();
        check(&mut source, true, legacy);
        check(&mut source, false, legacy);
        drop(source);
        std::fs::remove_file(&fixture.kernel).unwrap();
        let file = SnapshotBundle::load(&fixture.checkpoint).unwrap();
        let config = VmConfig::from_checkpoint_bundle(&file, CliConfig::default()).unwrap();
        assert_eq!(config.aarch32_isa, isa);
        let mut restored = Vmm::new_resume_bundle(config, &file).unwrap();
        check(&mut restored, true, legacy);
        check(&mut restored, false, legacy);
    }
}

fn select_profile(vm: &mut Vmm, index: usize, enabled: bool) {
    let vcpu = &mut vm.vcpus[index];
    let mut context = vcpu.capture_backend_context().unwrap().unwrap();
    let (id, mut cpu, end) = profile_cpu(&context);
    assert_eq!(id as usize, index);
    cpu.vfp.mvfr1 = 0x0211_1111 | if enabled { 1 << 28 } else { 0 };
    cpu.vfp.mvfr2 = if enabled { 0x43 } else { 0 };
    cpu.cp15.id_isar6 = 0;
    cpu.cp15.cpacr = rax_isa_arm::aarch32::system::cp15::Cpacr::from_bits(0x00f0_0000);
    cpu.vfp.fpexc = 1 << 30;
    let mut data = context.data[..8].to_vec();
    data.extend(rax_core::codec::serialize(&(id, cpu)).unwrap());
    data.extend_from_slice(&context.data[end..]);
    context.data = data;
    vcpu.restore_checkpoint_context(
        &vcpu.get_state().unwrap(),
        &vcpu.get_emulator_state().unwrap_or_default(),
        Some(&context),
    )
    .unwrap();
}

#[test]
fn miscellaneous_and_fused_profiles_survive_multicpu_rxc_file_continuation() {
    let mut fixture = Fixture::new();
    fixture.checkpoint.set_extension("rxc");
    for count in [2, 4] {
        for fused in [false, true] {
            for enabled_parity in [0, 1] {
                let mut source = Vmm::new_resume(fixture.config(count)).unwrap();
                for id in 0..usize::from(count) {
                    let code = CODE + 0x100 * id as u64;
                    let thumb = id & 1 != 0;
                    // VFMA.F32 S0,S1,S2 / VMAXNM.F32 Q0,Q1,Q2.
                    let raw = if fused {
                        0xeea0_0a81u32
                    } else if thumb {
                        0xff02_0f54
                    } else {
                        0xf302_0f54
                    };
                    let bytes = if thumb {
                        let high = ((raw >> 16) as u16).to_le_bytes();
                        let low = (raw as u16).to_le_bytes();
                        [high[0], high[1], low[0], low[1]]
                    } else {
                        raw.to_le_bytes()
                    };
                    source
                        .guest_mem
                        .memory()
                        .write_slice(&bytes, GuestAddress(code))
                        .unwrap();
                    let wfi = if thumb {
                        vec![0x30, 0xbf]
                    } else {
                        0xe320_f003u32.to_le_bytes().to_vec()
                    };
                    source
                        .guest_mem
                        .memory()
                        .write_slice(&wfi, GuestAddress(code + 4))
                        .unwrap();
                    let CpuState::Aarch32(mut state) = source.vcpus[id].get_state().unwrap() else {
                        panic!()
                    };
                    state.regs.pc = code as u32;
                    state.regs.cpsr = (state.regs.cpsr & !32) | if thumb { 32 } else { 0 };
                    source.vcpus[id]
                        .set_state(&CpuState::Aarch32(state))
                        .unwrap();
                    select_profile(&mut source, id, id & 1 == enabled_parity);
                }
                // These are explicitly prepared software execution contexts.
                // AP firmware/startup is a separate architectural requirement;
                // construction alone leaves all secondary CPUs offline.
                source.coordinator.online.fill(true);
                let before = contexts(&source);
                let bundle = source.take_snapshot_bundle(0).unwrap();
                bundle.save(&fixture.checkpoint).unwrap();
                let loaded = SnapshotBundle::load(&fixture.checkpoint).unwrap();
                assert_eq!(loaded.backend_contexts().unwrap().entries(), before);
                let mut restored = Vmm::new_resume_bundle(fixture.config(count), &loaded).unwrap();
                assert_eq!(contexts(&restored), before);
                for vm in [&mut source, &mut restored] {
                    for id in 0..usize::from(count) {
                        let enabled = id & 1 == enabled_parity;
                        assert!(vm.vcpus[id].supports_stepping());
                        let context = vm.vcpus[id].capture_backend_context().unwrap().unwrap();
                        let (_, private, _) = profile_cpu(&context);
                        assert!(
                            !private.is_halted,
                            "count={count} fused={fused} parity={enabled_parity} CPU{id} already halted"
                        );
                        assert_eq!(private.vfp.mvfr2, if enabled { 0x43 } else { 0 });
                        let turn = vm.execute_turn().unwrap();
                        if enabled {
                            let turn = turn.expect("enabled instruction followed by WFI");
                            assert_eq!(turn.cpu_index, id);
                            assert!(matches!(turn.exit, VcpuExit::Hlt));
                        } else {
                            assert!(
                                turn.is_none(),
                                "count={count} fused={fused} parity={enabled_parity} CPU{id} PC={:#x} retired={} exit={:?}",
                                vm.vcpus[id].current_pc(),
                                vm.vcpus[id].instruction_count(),
                                turn.as_ref().map(|t| &t.exit)
                            );
                        }
                        let cpu = &vm.vcpus[id];
                        assert_eq!(cpu.instruction_count(), if enabled { 2 } else { 0 });
                        assert_eq!(
                            cpu.current_pc(),
                            if enabled {
                                CODE + 0x100 * id as u64 + if id & 1 != 0 { 6 } else { 8 }
                            } else {
                                4
                            }
                        );
                        let context = cpu.capture_backend_context().unwrap().unwrap();
                        let (_, private, _) = profile_cpu(&context);
                        assert_eq!(private.vfp.mvfr2, if enabled { 0x43 } else { 0 });
                        assert_eq!(private.vfp.mvfr1 >> 28, u32::from(enabled));
                    }
                    assert_eq!(vm.coordinator.cursor, 0);
                    assert_eq!(vm.coordinator.retired, u64::from(count));
                }
                assert_eq!(contexts(&restored), contexts(&source));
                std::fs::remove_file(&fixture.checkpoint).unwrap();
            }
        }
    }
}

// Coordinated S3C shared-owner admission and failure publication regressions.
struct S3cFinalRestoreFailure(Box<dyn VCpu>);
impl VCpu for S3cFinalRestoreFailure {
    fn id(&self) -> u32 {
        self.0.id()
    }
    fn run(&mut self) -> Result<VcpuExit> {
        self.0.run()
    }
    fn get_state(&self) -> Result<CpuState> {
        self.0.get_state()
    }
    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        self.0.set_state(state)
    }
    fn complete_io_in(&mut self, data: &[u8]) {
        self.0.complete_io_in(data)
    }
    fn capture_backend_context(&self) -> Result<Option<BackendContext>> {
        self.0.capture_backend_context()
    }
    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &crate::snapshot::EmulatorState,
        context: Option<&BackendContext>,
    ) -> Result<()> {
        self.0.validate_checkpoint_context(state, emulator, context)
    }
    fn restore_checkpoint_context(
        &mut self,
        _: &CpuState,
        _: &crate::snapshot::EmulatorState,
        _: Option<&BackendContext>,
    ) -> Result<()> {
        Err(Error::Emulator("injected final S3C restore failure".into()))
    }
}
#[test]
fn final_s3c_setter_failure_keeps_earlier_cpu_and_shared_uart_unchanged() {
    let fixture = Fixture::new();
    let source = fixture.source(2);
    let bundle = source.take_snapshot_bundle(14).unwrap();
    let mut target = Vmm::new_resume(fixture.config(2)).unwrap();
    target
        .s3c_uart
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .queue_input(&[0x77]);
    let before = contexts(&target);
    let memory = target.guest_mem.try_read_all().unwrap();
    let old = target.vcpus.remove(1);
    target.vcpus.push(Box::new(S3cFinalRestoreFailure(old)));
    let error = target
        .restore_snapshot_bundle(&bundle)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("injected final S3C restore failure"),
        "{error}"
    );
    assert_eq!(
        contexts(&target),
        before,
        "rejected restore published a CPU/UART prefix"
    );
    assert_eq!(target.guest_mem.try_read_all().unwrap(), memory);
}
#[test]
fn conflicting_s3c_shared_uart_images_reject_before_target_mutation() {
    let fixture = Fixture::new();
    let source = fixture.source(2);
    let first = source.vcpus[0].capture_backend_context().unwrap();
    {
        let mut uart = source.s3c_uart.as_ref().unwrap().lock().unwrap();
        while uart.read(0x10) & 1 != 0 {
            uart.read(0x24);
        }
        uart.queue_input(&[0x5b]);
    }
    let second = source.vcpus[1].capture_backend_context().unwrap();
    let bundle = SnapshotBundle::new(source.take_snapshot(14).unwrap())
        .with_cpus(source.capture_cpu_states().unwrap())
        .unwrap()
        .with_backend_contexts(vec![first, second])
        .unwrap();
    let mut target = Vmm::new_resume(fixture.config(2)).unwrap();
    target
        .s3c_uart
        .as_ref()
        .unwrap()
        .lock()
        .unwrap()
        .queue_input(&[0x77]);
    for (index, entry) in bundle.cpus().unwrap().entries().iter().enumerate() {
        target.vcpus[index]
            .validate_checkpoint_context(
                &entry.state,
                &entry.emulator,
                bundle.backend_contexts().unwrap().entries()[index].as_ref(),
            )
            .unwrap();
    }
    let before = contexts(&target);
    let memory = target.guest_mem.try_read_all().unwrap();
    let error = target
        .restore_snapshot_bundle(&bundle)
        .unwrap_err()
        .to_string()
        .to_ascii_lowercase();
    assert!(
        error.contains("uart") && error.contains("conflict"),
        "{error}"
    );
    assert_eq!(contexts(&target), before);
    assert_eq!(target.guest_mem.try_read_all().unwrap(), memory);
}
struct S3cCaptureBarrier {
    inner: Box<dyn VCpu>,
    entered: std::sync::mpsc::Sender<()>,
    resume: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
}
impl VCpu for S3cCaptureBarrier {
    fn id(&self) -> u32 {
        self.inner.id()
    }
    fn run(&mut self) -> Result<VcpuExit> {
        self.inner.run()
    }
    fn get_state(&self) -> Result<CpuState> {
        self.inner.get_state()
    }
    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        self.inner.set_state(state)
    }
    fn complete_io_in(&mut self, data: &[u8]) {
        self.inner.complete_io_in(data)
    }
    fn capture_checkpoint_record(
        &self,
        boundary: &rax_contracts::CheckpointBoundary<'_>,
        scope: Option<&crate::memory::checkpoint::CheckpointPublication<'_>>,
    ) -> Result<(crate::snapshot::CpuSnapshot, Option<BackendContext>)> {
        self.entered
            .send(())
            .map_err(|e| Error::Emulator(e.to_string()))?;
        self.resume
            .lock()
            .map_err(|_| Error::Emulator("test barrier lock poisoned".into()))?
            .recv()
            .map_err(|e| Error::Emulator(e.to_string()))?;
        self.inner.capture_checkpoint_record(boundary, scope)
    }
}
#[test]
fn complete_s3c_capture_excludes_the_shared_uart_writer() {
    let fixture = Fixture::new();
    let mut source = fixture.source(2);
    let uart = source.s3c_uart.as_ref().unwrap().clone();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel();
    let first = source.vcpus.remove(0);
    source.vcpus.insert(
        0,
        Box::new(S3cCaptureBarrier {
            inner: first,
            entered: entered_tx,
            resume: std::sync::Mutex::new(resume_rx),
        }),
    );
    let worker = std::thread::spawn(move || source.take_snapshot_bundle(14));
    let entered = entered_rx.recv_timeout(std::time::Duration::from_secs(15));
    let excluded = matches!(uart.try_lock(), Err(std::sync::TryLockError::WouldBlock));
    // Release and join before assertions, including failure paths.
    let released = resume_tx.send(());
    let result = worker.join();
    assert!(
        entered.is_ok(),
        "capture did not reach the CPU boundary: {entered:?}"
    );
    assert!(released.is_ok());
    assert!(result.unwrap().is_ok());
    assert!(
        excluded,
        "complete capture admitted a shared UART writer inside its boundary"
    );
}

#[test]
fn present_private_context_set_rejects_a_missing_s3c_cpu_before_target_mutation() {
    let fixture = Fixture::new();
    for count in [2, 4] {
        let source = fixture.source(count);
        let mut bundle = source.take_snapshot_bundle(7 * u64::from(count)).unwrap();
        let mut entries = bundle.take_backend_contexts().unwrap().entries().to_vec();
        let source_cpacr = profile_cpu(entries[0].as_ref().unwrap())
            .1
            .cp15
            .cpacr
            .bits();
        assert_ne!(source_cpacr, 0x00f0_0000);
        entries[0] = None;
        let bundle = bundle.with_backend_contexts(entries).unwrap();
        assert!(bundle.execution().is_some());
        bundle.save(&fixture.checkpoint).unwrap();
        let loaded = SnapshotBundle::load(&fixture.checkpoint).unwrap();
        let mut target = Vmm::new_resume(fixture.config(count)).unwrap();
        target
            .s3c_uart
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .queue_input(&[0x77]);
        let before = contexts(&target);
        let memory = target.guest_mem.try_read_all().unwrap();
        let result = target.restore_snapshot_bundle(&loaded);
        if result.is_ok() {
            let actual = contexts(&target);
            let observed = profile_cpu(actual[0].as_ref().unwrap()).1.cp15.cpacr.bits();
            panic!(
                "accepted incomplete private set: CPU0 CPACR={observed:#010x}, source={source_cpacr:#010x}"
            );
        }
        let error = result.unwrap_err().to_string().to_ascii_lowercase();
        assert!(
            error.contains("private") && error.contains("missing"),
            "{error}"
        );
        assert_eq!(contexts(&target), before);
        assert_eq!(target.guest_mem.try_read_all().unwrap(), memory);
        assert!(Vmm::new_resume_bundle(fixture.config(count), &loaded).is_err());
        std::fs::remove_file(&fixture.checkpoint).unwrap();
    }
}

#[test]
fn absent_private_context_section_retains_explicit_s3c_projection_compatibility() {
    let fixture = Fixture::new();
    for count in [2, 4] {
        let source = fixture.source(count);
        let bundle = SnapshotBundle::new(source.take_snapshot(7 * u64::from(count)).unwrap())
            .with_cpus(source.capture_cpu_states().unwrap())
            .unwrap();
        assert!(bundle.backend_contexts().is_none());
        bundle.save(&fixture.checkpoint).unwrap();
        let loaded = SnapshotBundle::load(&fixture.checkpoint).unwrap();
        let mut target = Vmm::new_resume(fixture.config(count)).unwrap();
        target
            .s3c_uart
            .as_ref()
            .unwrap()
            .lock()
            .unwrap()
            .queue_input(&[0x77]);
        target.restore_snapshot_bundle(&loaded).unwrap();
        for (id, cpu) in target.vcpus.iter().enumerate() {
            assert_eq!(
                rax_core::codec::serialize(&cpu.get_state().unwrap()).unwrap(),
                rax_core::codec::serialize(&loaded.cpus().unwrap().entries()[id].state).unwrap()
            );
            let private = cpu.capture_backend_context().unwrap().unwrap();
            assert_eq!(profile_cpu(&private).1.cp15.cpacr.bits(), 0x00f0_0000);
        }
        assert_eq!(
            target.s3c_uart.as_ref().unwrap().lock().unwrap().read(0x24),
            0x77
        );
        std::fs::remove_file(&fixture.checkpoint).unwrap();
    }
}

#[test]
fn legacy_aarch32_s3c_checkpoint_preserves_guest_wait() {
    let fixture = Fixture::new();
    let mut source = Vmm::new_resume(fixture.config(1)).unwrap();
    let bytes: Vec<u8> = [0xe320_f003u32, 0xe3a0_0007] // WFI; MOV r0, #7.
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    source
        .guest_mem
        .memory()
        .write_slice(&bytes, GuestAddress(CODE))
        .unwrap();
    source.vcpus[0].set_current_pc(CODE + 4).unwrap();
    let runnable = source.take_snapshot(0).unwrap();
    source.vcpus[0].set_current_pc(CODE).unwrap();
    assert!(matches!(
        source.vcpus[0].step_insn().unwrap(),
        Some(VcpuExit::Hlt)
    ));
    assert_eq!(source.vcpus[0].current_pc(), CODE + 4);
    let stopped = source.take_snapshot(1).unwrap();
    stopped.save(&fixture.checkpoint).unwrap();
    let base = Snapshot::load(&fixture.checkpoint).unwrap();
    let projected = SnapshotBundle::new(stopped)
        .with_cpus(source.capture_cpu_states().unwrap())
        .unwrap()
        .with_physical_memory(
            crate::snapshot::PhysicalMemorySnapshot::capture(source.guest_mem.memory()).unwrap(),
        )
        .unwrap();
    projected.save(&fixture.checkpoint).unwrap();
    let projected = SnapshotBundle::load(&fixture.checkpoint).unwrap();

    let verify_halted = |cpu: &mut dyn VCpu| {
        assert_eq!(cpu.current_pc(), CODE + 4);
        let retired = cpu.instruction_count();
        assert!(matches!(cpu.step_insn().unwrap(), Some(VcpuExit::Hlt)));
        assert_eq!(cpu.current_pc(), CODE + 4);
        assert_eq!(cpu.instruction_count(), retired);
    };
    let verify_running = |cpu: &mut dyn VCpu| {
        assert!(cpu.step_insn().unwrap().is_none());
        let CpuState::Aarch32(state) = cpu.get_state().unwrap() else {
            panic!("expected AArch32 state");
        };
        assert_eq!(state.regs.r[0], 7);
        assert_eq!(cpu.current_pc(), CODE + 8);
    };
    let mut target = Vmm::new_resume(fixture.config(1)).unwrap();
    // The base record covers the zero-based RAM prefix. S3C executes
    // from its separately mapped high RAM, which must already be present.
    target
        .guest_mem
        .memory()
        .write_slice(&bytes, GuestAddress(CODE))
        .unwrap();
    target.restore_snapshot(&base).unwrap();
    verify_halted(target.vcpus[0].as_mut());
    target.restore_snapshot(&runnable).unwrap();
    verify_running(target.vcpus[0].as_mut());
    target.restore_snapshot_bundle(&projected).unwrap();
    verify_halted(target.vcpus[0].as_mut());
    target.vcpus[0].wake();
    verify_running(target.vcpus[0].as_mut());

    let mut fresh = Vmm::new_resume_bundle(fixture.config(1), &projected).unwrap();
    verify_halted(fresh.vcpus[0].as_mut());
    fresh.vcpus[0].wake();
    verify_running(fresh.vcpus[0].as_mut());
}

#[test]
fn legacy_aarch32_s3c_checkpoint_discards_target_reservation() {
    const DATA: u64 = CODE + 0x80;
    const WORD: u32 = 0x1234_5678;
    let fixture = Fixture::new();
    let mut vm = Vmm::new_resume(fixture.config(1)).unwrap();
    let bytes: Vec<u8> = [0xe192_1f9fu32, 0xe182_3f91] // LDREX r1, [r2]; STREX r3, r1, [r2].
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let memory = vm.guest_mem.memory().clone();
    memory.write_slice(&bytes, GuestAddress(CODE)).unwrap();
    memory.write_obj(WORD.to_le(), GuestAddress(DATA)).unwrap();
    let CpuState::Aarch32(mut state) = vm.vcpus[0].get_state().unwrap() else {
        panic!("expected AArch32 state");
    };
    state.regs.pc = (CODE + 4) as u32;
    state.regs.r[1] = 0xa5a5_a5a5;
    state.regs.r[2] = DATA as u32;
    vm.vcpus[0].set_state(&CpuState::Aarch32(state)).unwrap();
    let projected = SnapshotBundle::new(vm.take_snapshot(0).unwrap())
        .with_cpus(vm.capture_cpu_states().unwrap())
        .unwrap();
    projected.save(&fixture.checkpoint).unwrap();
    let projected = SnapshotBundle::load(&fixture.checkpoint).unwrap();

    let acquire = |vm: &mut Vmm| {
        vm.vcpus[0].set_current_pc(CODE).unwrap();
        assert!(vm.vcpus[0].step_insn().unwrap().is_none());
        assert_eq!(vm.vcpus[0].current_pc(), CODE + 4);
    };
    let store_status = |vm: &mut Vmm| {
        assert!(vm.vcpus[0].step_insn().unwrap().is_none());
        let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
            panic!("expected AArch32 state");
        };
        assert_eq!(vm.vcpus[0].current_pc(), CODE + 8);
        state.regs.r[3]
    };
    acquire(&mut vm);
    let complete = vm.take_snapshot_bundle(1).unwrap();
    vm.restore_snapshot(projected.base()).unwrap();
    assert_eq!(
        store_status(&mut vm),
        1,
        "base restore inherited target LDREX"
    );
    assert_eq!(
        memory.read_obj::<u32>(GuestAddress(DATA)).unwrap().to_le(),
        WORD
    );

    acquire(&mut vm);
    vm.restore_snapshot_bundle(&projected).unwrap();
    assert_eq!(
        store_status(&mut vm),
        1,
        "projected restore inherited target LDREX"
    );
    assert_eq!(
        memory.read_obj::<u32>(GuestAddress(DATA)).unwrap().to_le(),
        WORD
    );

    vm.restore_snapshot_bundle(&complete).unwrap();
    assert_eq!(
        store_status(&mut vm),
        0,
        "complete restore lost the saved LDREX"
    );
}

struct PrivateComparison {
    records: Vec<Option<BackendContext>>,
    heartbeat_epochs: Vec<Option<(rax_core::time::Instant, rax_core::time::Instant)>>,
}

fn private_comparison(vm: &Vmm) -> PrivateComparison {
    let begin = rax_core::time::Instant::now();
    let mut records = contexts(vm);
    let end = rax_core::time::Instant::now();
    let mut heartbeat_epochs = Vec::new();
    for record in &mut records {
        let Some(record) = record
            .as_mut()
            .filter(|r| r.kind == crate::snapshot::AARCH64_CONTEXT)
        else {
            heartbeat_epochs.push(None);
            continue;
        };
        assert!(record.data.starts_with(b"RAXA6404"));
        // Schema 04 prefixes the unchanged context body with the clock mode
        // and fixed counter frequency (one byte plus eight little-endian bytes).
        let body_start = 17;
        let mut cursor = std::io::Cursor::new(&record.data[body_start..]);
        let prefix: (u32, rax_isa_arm::aarch64::cpu::CoreCheckpoint, u64, u64) =
            rax_core::codec::deserialize_from(&mut cursor).unwrap();
        let start = body_start + cursor.position() as usize;
        assert_eq!(
            rax_core::codec::serialize(&prefix).unwrap(),
            record.data[body_start..start]
        );
        let age: std::time::Duration = rax_core::codec::deserialize_from(&mut cursor).unwrap();
        let finish = body_start + cursor.position() as usize;
        assert_eq!(
            rax_core::codec::serialize(&age).unwrap(),
            record.data[start..finish]
        );
        // Age advances during pure capture. Preserve every other byte and
        // separately require that both observations imply the same epoch.
        record.data[start..finish]
            .copy_from_slice(&rax_core::codec::serialize(&std::time::Duration::ZERO).unwrap());
        heartbeat_epochs.push(Some((
            begin.checked_sub(age).unwrap(),
            end.checked_sub(age).unwrap(),
        )));
    }
    PrivateComparison {
        records,
        heartbeat_epochs,
    }
}

fn assert_present_private_set_admits_no_missing_required_cpu(arch: ArchKind) {
    let fixture = Fixture::new();
    let mut config = fixture.config(2);
    config.arch = arch;
    let source = Vmm::new_resume(config.clone()).unwrap();
    let mut bundle = source.take_snapshot_bundle(0).unwrap();
    let mut entries = bundle.take_backend_contexts().unwrap().entries().to_vec();
    assert_eq!(entries.len(), 2);
    assert!(
        entries.iter().all(Option::is_some),
        "{arch:?} fixture lacks its producer records"
    );
    entries[0] = None;
    let incomplete = bundle.with_backend_contexts(entries).unwrap();
    let mut target = Vmm::new_resume(config).unwrap();
    let before = private_comparison(&target);
    let memory = target.guest_mem.try_read_all().unwrap();
    let error = target
        .restore_snapshot_bundle(&incomplete)
        .expect_err("accepted a missing CPU record in the present private producer set")
        .to_string()
        .to_ascii_lowercase();
    assert!(
        error.contains("private") && error.contains("missing"),
        "{arch:?}: {error}"
    );
    let after = private_comparison(&target);
    assert_eq!(after.records, before.records);
    for (id, (before, after)) in before
        .heartbeat_epochs
        .iter()
        .zip(&after.heartbeat_epochs)
        .enumerate()
    {
        match (before, after) {
            (Some((b0, b1)), Some((a0, a1))) => {
                assert!(b0 <= a1 && a0 <= b1, "heartbeat epoch changed for CPU{id}");
            }
            (None, None) => {}
            _ => panic!("heartbeat producer changed for CPU{id}"),
        }
    }
    assert_eq!(target.guest_mem.try_read_all().unwrap(), memory);
}

#[test]
fn present_private_context_set_rejects_a_missing_software_aarch64_cpu() {
    assert_present_private_set_admits_no_missing_required_cpu(ArchKind::Aarch64);
}

#[test]
fn present_private_context_set_rejects_a_missing_software_riscv_cpu() {
    assert_present_private_set_admits_no_missing_required_cpu(ArchKind::Riscv64);
}

#[test]
fn present_private_context_set_rejects_a_missing_software_x86_cpu() {
    assert_present_private_set_admits_no_missing_required_cpu(ArchKind::X86_64);
}

mod short_vectors;
