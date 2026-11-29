use super::*;
use crate::vm::snapshot::SnapshotBundle;

const FIRST_COMPARE: u64 = 16;
const PERIOD_NANOS: u64 = 16; // 62.5 MHz platform counter.
const IDLE_CLOCK: ClockMode = ClockMode::RetiredWithIdle;

fn prepare(count: u8, mode: ClockMode, masked: bool) -> Vmm {
    let mut vm = machine(count, &[WFI], mode);
    for id in 0..usize::from(count) {
        let target = usize::from(count) - 1;
        let virtual_timer = id == target;
        let program = [
            0xb900_014b, // STR W11,[X10]: distributor control.
            0xb900_01ac, // STR W12,[X13]: private interrupt group.
            0xb900_01cc, // STR W12,[X14]: private interrupt enable.
            0xd518_460f, // MSR ICC_PMR_EL1,X15.
            0xd518_ccf0, // MSR ICC_IGRPEN1_EL1,X16.
            if virtual_timer {
                0xd51b_e346
            } else {
                0xd51b_e246
            }, // CVAL, X6.
            if virtual_timer {
                0xd51b_e327
            } else {
                0xd51b_e227
            }, // CTL, X7.
            WFI,
            CNTPCT_X0,
            if virtual_timer {
                0xd51b_e33f
            } else {
                0xd51b_e23f
            }, // CTL, XZR.
            WFI,
        ];
        let CpuState::Aarch64(mut state) = vm.vcpus[id].get_state().unwrap() else {
            panic!("expected an AArch64 state");
        };
        vm.guest_mem
            .memory()
            .write_slice(
                &program
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
                GuestAddress(state.regs.pc),
            )
            .unwrap();
        state.regs.x[6] = FIRST_COMPARE + (target - id) as u64 * 8;
        state.regs.x[7] = if masked { 3 } else { 1 };
        state.regs.x[10] = 0x0800_0000;
        state.regs.x[11] = 2;
        state.regs.x[12] = 1 << if virtual_timer { 27 } else { 30 };
        state.regs.x[13] = 0x080a_0000 + id as u64 * 0x20000 + 0x10080;
        state.regs.x[14] = 0x080a_0000 + id as u64 * 0x20000 + 0x10100;
        state.regs.x[15] = 0xff;
        state.regs.x[16] = 1;
        vm.vcpus[id]
            .update_state(&CpuState::Aarch64(state))
            .unwrap();
    }
    for id in 0..usize::from(count) {
        let turn = vm.execute_turn().unwrap().unwrap();
        assert_eq!(turn.cpu_index, id);
        assert!(matches!(turn.exit, VcpuExit::Hlt));
        // Timer deadlines cannot jump while any peer is still running.
        assert_eq!(vm.coordinator.retired, (id as u64 + 1) * 8);
        assert_eq!(expected(&vm), 0);
    }
    vm
}

fn resume_timer_sequence(vm: &mut Vmm, count: u8) -> Vec<(usize, u64)> {
    let mut wakes = Vec::new();
    let mut seen = vec![false; usize::from(count)];
    let first = vm.coordinator.retired;
    for _ in 0..usize::from(count).pow(2) {
        let turn = vm.execute_turn().unwrap().unwrap();
        assert!(matches!(turn.exit, VcpuExit::Hlt));
        let id = turn.cpu_index;
        let CpuState::Aarch64(state) = vm.vcpus[id].get_state().unwrap() else {
            panic!("expected an AArch64 state");
        };
        if state.regs.x[0] != 0 && !seen[id] {
            seen[id] = true;
            wakes.push((id, state.regs.x[0]));
        }
        if wakes.len() == usize::from(count) {
            break;
        }
    }
    assert_eq!(
        wakes,
        (0..usize::from(count))
            .rev()
            .enumerate()
            .map(|(order, id)| (id, FIRST_COMPARE + order as u64 * 8))
            .collect::<Vec<_>>()
    );
    let last = FIRST_COMPARE + u64::from(count - 1) * 8;
    let clock = vm.timing_context.checkpoint_state();
    assert_eq!(clock.elapsed_nanos, last * PERIOD_NANOS + 1);
    assert_eq!(clock.subnanosecond_quanta, 0);
    assert_eq!(clock.retired_units, first + u64::from(count) * 3);
    assert_eq!(clock.retired_units, vm.coordinator.retired);
    wakes
}

#[test]
fn all_waiting_pes_wake_in_timer_order_without_fabricated_retirements() {
    for count in [1, 2, 4] {
        let mut vm = prepare(count, IDLE_CLOCK, false);
        resume_timer_sequence(&mut vm, count);
    }
}

#[test]
fn source_free_checkpoint_resumes_the_same_idle_wakes() {
    let mut vm = prepare(4, IDLE_CLOCK, false);
    let mut clock = vm.timing_context.checkpoint_state();
    clock.subnanosecond_quanta = 2;
    vm.timing_context.restore_checkpoint_state(&clock).unwrap();
    let path = std::env::temp_dir().join(format!("rax-idle-wait-{}.rxc", std::process::id()));
    vm.take_snapshot_bundle(vm.coordinator.retired)
        .unwrap()
        .save(&path)
        .unwrap();
    let bundle = SnapshotBundle::load(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(bundle.clock(), Some(&clock));
    assert!(!vm.checkpoint_config.kernel.exists());
    let original_wakes = resume_timer_sequence(&mut vm, 4);
    let original_clock = vm.timing_context.checkpoint_state();
    let original_cpu_table: Vec<_> = vm
        .vcpus
        .iter()
        .map(|cpu| cpu.get_state().unwrap())
        .collect();
    drop(vm);

    let config = VmConfig::from_checkpoint_bundle(&bundle, CliConfig::default()).unwrap();
    let mut resumed = Vmm::new_resume_bundle(config, &bundle).unwrap();
    assert_eq!(resumed.timing_context.checkpoint_state(), clock);
    assert_eq!(resume_timer_sequence(&mut resumed, 4), original_wakes);
    assert_eq!(resumed.timing_context.checkpoint_state(), original_clock);
    for (cpu, state) in resumed.vcpus.iter().zip(original_cpu_table) {
        let (CpuState::Aarch64(actual), CpuState::Aarch64(expected)) =
            (cpu.get_state().unwrap(), state)
        else {
            panic!("expected AArch64 states");
        };
        assert_eq!(actual, expected);
    }
}

#[test]
fn psci_powerdown_replays_a_timer_wake_from_a_source_free_bundle() {
    const RESUME: u64 = CODE + 0x1000;
    const CONTEXT: u64 = 0xa123_4567_89ab_cdef;
    const SCTLR_EE: u64 = 1 << 25;
    for count in [2, 4] {
        let mut source = machine(count, &[WFI], IDLE_CLOCK);
        let target = usize::from(count) - 1;
        let mut state = match source.vcpus[target].get_state().unwrap() {
            CpuState::Aarch64(state) => state,
            _ => panic!("expected an AArch64 secondary"),
        };
        let write_program = |pc, program: &[u32]| {
            source
                .guest_mem
                .memory()
                .write_slice(
                    &program
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .collect::<Vec<_>>(),
                    GuestAddress(pc),
                )
                .unwrap();
        };
        let program = [
            0xb900_014b, // STR W11,[X10]: distributor control.
            0xb900_01ac, // STR W12,[X13]: private interrupt group.
            0xb900_01cc, // STR W12,[X14]: private interrupt enable.
            0xd518_460f, // MSR ICC_PMR_EL1,X15.
            0xd518_ccf0, // MSR ICC_IGRPEN1_EL1,X16.
            0xd51b_e246, // MSR CNTP_CVAL_EL0,X6.
            0xd51b_e227, // MSR CNTP_CTL_EL0,X7.
            0xd518_1011, // MSR SCTLR_EL1,X17.
            0xd400_0002, // HVC #0.
        ];
        write_program(state.regs.pc, &program);
        write_program(RESUME, &[0x9100_0404, 0xd53b_e029, WFI]); // ADD X4,X0,#1; MRS X9,CNTPCT_EL0.
        state.regs.x[..4].copy_from_slice(&[0xc400_0001, 1 << 16, RESUME, CONTEXT]);
        state.regs.x[6] = FIRST_COMPARE;
        state.regs.x[7] = 1;
        state.regs.x[10] = 0x0800_0000;
        state.regs.x[11] = 2;
        state.regs.x[12] = 1 << 30;
        state.regs.x[13] = 0x080a_0000 + target as u64 * 0x20000 + 0x10080;
        state.regs.x[14] = 0x080a_0000 + target as u64 * 0x20000 + 0x10100;
        state.regs.x[15] = 0xff;
        state.regs.x[16] = 1;
        state.regs.x[17] = state.sregs.sctlr_el1 | SCTLR_EE;
        source.vcpus[target]
            .update_state(&CpuState::Aarch64(state))
            .unwrap();
        for id in 0..=target {
            let turn = source.execute_turn().unwrap().unwrap();
            assert_eq!(turn.cpu_index, id);
            assert!(matches!(turn.exit, VcpuExit::Hlt));
        }

        let parked_pc = CODE + target as u64 * 0x100 + program.len() as u64 * 4;
        assert_eq!(source.vcpus[target].current_pc(), parked_pc);
        assert_eq!(expected(&source), 0);
        assert!(
            source.vcpus[target]
                .validate_legacy_checkpoint_frontier()
                .is_err()
        );
        let path = std::env::temp_dir().join(format!(
            "rax-psci-powerdown-{}-{count}.rxc",
            std::process::id()
        ));
        source
            .take_snapshot_bundle(source.coordinator.retired)
            .unwrap()
            .save(&path)
            .unwrap();
        assert!(!source.checkpoint_config.kernel.exists());
        let bundle = SnapshotBundle::load(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        let config = VmConfig::from_checkpoint_bundle(&bundle, CliConfig::default()).unwrap();
        let mut restored = Vmm::new_resume_bundle(config, &bundle).unwrap();
        assert_eq!(restored.vcpus[target].current_pc(), parked_pc);

        for vm in [&mut source, &mut restored] {
            let retired = vm.coordinator.retired;
            for id in 0..=target {
                let turn = vm.execute_turn().unwrap().unwrap();
                assert_eq!(turn.cpu_index, id);
                assert!(matches!(turn.exit, VcpuExit::Hlt));
                assert_eq!(
                    vm.coordinator.retired,
                    retired + if id == target { 3 } else { 0 }
                );
            }
            let state = vm.vcpus[target].get_state().unwrap();
            let state = state.as_aarch64().unwrap();
            assert_eq!(state.regs.pc, RESUME + 12);
            assert_eq!(state.regs.x[0], CONTEXT);
            assert_eq!(state.regs.x[4], CONTEXT + 1);
            assert_eq!(state.regs.x[9], FIRST_COMPARE);
            assert_eq!(state.sregs.sctlr_el1 & (SCTLR_EE | 0x1005), SCTLR_EE);
            assert_eq!(state.sregs.cntp_ctl_el0, 0);
            assert_eq!(
                vm.vcpus[target].instruction_count(),
                program.len() as u64 + 3
            );
        }
        assert_eq!(
            source.timing_context.checkpoint_state(),
            restored.timing_context.checkpoint_state()
        );
        assert_eq!(cpu_image(&source), cpu_image(&restored));
    }
}

#[test]
fn masked_timers_and_legacy_retirement_keep_the_clock_frozen() {
    for (mode, masked) in [(ClockMode::Retired, false), (IDLE_CLOCK, true)] {
        let mut vm = prepare(2, mode, masked);
        let clock = vm.timing_context.checkpoint_state();
        for _ in 0..6 {
            assert!(matches!(
                vm.execute_turn().unwrap().unwrap().exit,
                VcpuExit::Hlt
            ));
        }
        assert_eq!(vm.timing_context.checkpoint_state(), clock);
    }
}

#[cfg(feature = "debug")]
#[test]
fn paused_debugger_keeps_a_waiting_cluster_at_its_current_time() {
    let mut vm = prepare(2, IDLE_CLOCK, false);
    let clock = vm.timing_context.checkpoint_state();
    vm.gdb_stopped = true;
    assert!(vm.execute_turn().unwrap().is_none());
    assert_eq!(vm.timing_context.checkpoint_state(), clock);
    vm.gdb_stopped = false;
    resume_timer_sequence(&mut vm, 2);
}

#[cfg(feature = "debug")]
#[test]
fn debugger_can_resume_a_waiting_secondary_with_other_pes_stopped() {
    use crate::debug::gdb::threads::parse_resume;

    for (count, runnable_boot_cpu) in [(2, true), (4, false)] {
        let mut vm = prepare(count, IDLE_CLOCK, false);
        if runnable_boot_cpu {
            vm.vcpus[0].wake();
        }
        let pcs: Vec<_> = vm.vcpus.iter().map(|cpu| cpu.current_pc()).collect();
        let retired = vm.coordinator.retired;
        assert_eq!(
            vm.resume_debugger(&parse_resume("c:2").unwrap()).unwrap(),
            Some(true)
        );

        let turn = vm.execute_turn().unwrap().unwrap();
        assert_eq!(turn.cpu_index, 1);
        assert!(matches!(turn.exit, VcpuExit::Hlt));
        let deadline = FIRST_COMPARE + u64::from(count - 2) * 8;
        let CpuState::Aarch64(state) = vm.vcpus[1].get_state().unwrap() else {
            panic!("expected an AArch64 state");
        };
        assert_eq!(state.regs.x[0], deadline);
        assert_eq!(state.regs.pc, pcs[1] + 12);
        for (index, pc) in pcs.into_iter().enumerate().filter(|(index, _)| *index != 1) {
            assert_eq!(vm.vcpus[index].current_pc(), pc);
        }
        let clock = vm.timing_context.checkpoint_state();
        assert_eq!(clock.elapsed_nanos, deadline * PERIOD_NANOS + 1);
        assert_eq!(clock.retired_units, retired + 3);
        assert_eq!(clock.retired_units, vm.coordinator.retired);
    }
}

#[test]
fn idle_mode_rejects_unimplemented_architectures_and_native_backends_at_admission() {
    let vm = machine(1, &[WFI], IDLE_CLOCK);
    let config = VmConfig::from_checkpoint(
        vm.checkpoint_config.clone(),
        CliConfig::default(),
        vm.guest_mem.size(),
    )
    .unwrap();
    let mut other_arch = config.clone();
    other_arch.arch = crate::config::ArchKind::X86_64;
    assert!(
        matches!(Vmm::new_with_clock(other_arch, IDLE_CLOCK), Err(error)
        if error.to_string().contains("idle-enabled VM clock requires software AArch64"))
    );
    for backend in [
        crate::config::BackendKind::Kvm,
        crate::config::BackendKind::Hvf,
    ] {
        let mut native = config.clone();
        native.backend = backend;
        assert!(matches!(Vmm::new_with_clock(native, IDLE_CLOCK), Err(error)
            if error.to_string().contains("retired VM clock requires the software backend")));
    }
}
