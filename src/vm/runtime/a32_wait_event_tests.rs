//! Guest WFE and SEV across stopped vCPUs and complete file restoration.
use super::*;

const WFE: u32 = 0xe320_f002;
const WFI: u32 = 0xe320_f003;
const SEV: u32 = 0xe320_f004;

#[test]
fn s3c_peer_sev_resumes_a_saved_wfe_once() {
    check_peer_events(CODE);
}

#[test]
fn s5l_peer_sev_resumes_a_saved_wfe_once() {
    const CHILD: &str = "RAX_S5L_PEER_EVENT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        check_peer_events(0x1000);
    } else {
        run_s5l_child(
            "vm::runtime::backend_context_tests::el2_profile::wait_event::s5l_peer_sev_resumes_a_saved_wfe_once",
            CHILD,
        );
    }
}

#[test]
fn legacy_checkpoint_rejects_aarch32_wait_and_event_latch() {
    let fixture = Fixture::new();
    let mut config = fixture.config(1);
    config.aarch32_isa = Aarch32Isa::V7AVirt;
    let mut vm = Vmm::new_resume(config).unwrap();
    let base = vm.take_snapshot(0).unwrap();
    let projected = SnapshotBundle::new(base)
        .with_cpus(vm.capture_cpu_states().unwrap())
        .unwrap();
    let marker = GuestAddress(0x2000); // Inside the legacy RAM prefix.

    for instructions in [[WFE, WFI], [SEV, WFI]] {
        vm.restore_snapshot(projected.base()).unwrap();
        for (index, word) in instructions.into_iter().enumerate() {
            vm.guest_mem
                .memory()
                .write_obj(word, GuestAddress(CODE + 4 * index as u64))
                .unwrap();
        }
        vm.guest_mem.memory().write_obj(0xa5u8, marker).unwrap();
        vm.vcpus[0].set_current_pc(CODE).unwrap();
        assert!(matches!(
            vm.execute_turn().unwrap().unwrap().exit,
            VcpuExit::Hlt
        ));
        let frontier = vm.coordinator.clone();
        let before = vm.vcpus[0].capture_backend_context().unwrap();
        for error in [
            vm.take_snapshot(frontier.retired)
                .err()
                .expect("legacy capture must reject the event frontier"),
            vm.restore_snapshot(projected.base()).unwrap_err(),
            vm.restore_snapshot_bundle(&projected).unwrap_err(),
        ] {
            assert!(error.to_string().contains("AArch32 event state"), "{error}");
        }
        assert_eq!(vm.coordinator, frontier);
        assert_eq!(vm.vcpus[0].capture_backend_context().unwrap(), before);
        assert_eq!(vm.guest_mem.memory().read_obj::<u8>(marker).unwrap(), 0xa5);

        let complete = vm.take_snapshot_bundle(frontier.retired).unwrap();
        vm.restore_snapshot_bundle(&complete).unwrap();
        assert_eq!(vm.vcpus[0].capture_backend_context().unwrap(), before);
        vm.vcpus[0].wake();
        if instructions[0] == SEV {
            vm.vcpus[0].set_current_pc(CODE).unwrap();
            vm.guest_mem
                .memory()
                .write_obj(WFE, GuestAddress(CODE))
                .unwrap();
            assert!(vm.vcpus[0].step_insn().unwrap().is_none());
        }
    }
    vm.restore_snapshot_bundle(&projected).unwrap();
    assert_eq!(vm.guest_mem.memory().read_obj::<u8>(marker).unwrap(), 0);
}

fn check_peer_events(base: u64) {
    let fixture = Fixture::new();
    let mut config = fixture.config(2);
    config.aarch32_isa = Aarch32Isa::V7AVirt;
    let mut vm = Vmm::new_resume(config).unwrap();
    for (id, words) in [
        [WFE, 0xe3a0_0001, WFE, 0xe3a0_0002, WFI].as_slice(),
        [SEV, WFI, SEV, WFI].as_slice(),
    ]
    .into_iter()
    .enumerate()
    {
        let pc = base + 0x100 * id as u64;
        for (i, word) in words.iter().enumerate() {
            vm.guest_mem
                .memory()
                .write_obj(*word, GuestAddress(pc + 4 * i as u64))
                .unwrap();
        }
        let CpuState::Aarch32(mut state) = vm.vcpus[id].get_state().unwrap() else {
            panic!("expected AArch32 vCPU");
        };
        state.regs.pc = pc as u32;
        state.regs.cpsr = 0x1d3;
        state.regs.r[0] = 0;
        vm.vcpus[id].set_state(&CpuState::Aarch32(state)).unwrap();
    }
    vm.coordinator.online.fill(true);
    turn(&mut vm, 0, 1);
    turn(&mut vm, 1, 2);
    let captured = vm.take_snapshot_bundle(vm.coordinator.retired).unwrap();
    captured.save(&fixture.checkpoint).unwrap();

    continue_guest(&mut vm, base);
    vm.restore_snapshot_bundle(&captured).unwrap();
    continue_guest(&mut vm, base);
    drop(vm);
    drop(captured);

    std::fs::remove_file(&fixture.kernel).unwrap();
    let loaded = SnapshotBundle::load(&fixture.checkpoint).unwrap();
    let config = VmConfig::from_checkpoint_bundle(&loaded, CliConfig::default()).unwrap();
    let mut fresh = Vmm::new_resume_bundle(config, &loaded).unwrap();
    continue_guest(&mut fresh, base);
}

fn turn(vm: &mut Vmm, cpu: usize, count: u64) {
    let completed = vm.execute_turn().unwrap().unwrap();
    assert_eq!(completed.cpu_index, cpu);
    assert!(matches!(completed.exit, VcpuExit::Hlt));
    assert_eq!(vm.vcpus[cpu].instruction_count(), count);
}

fn continue_guest(vm: &mut Vmm, base: u64) {
    // The saved event releases the first WFE, and the next WFE parks again.
    turn(vm, 0, 3);
    let first = registers(vm);
    assert_eq!((first.pc, first.r[0]), (base as u32 + 12, 1));
    // A pending event does not release the sender's WFI.
    turn(vm, 1, 2);
    vm.vcpus[1].wake();
    turn(vm, 0, 3);
    turn(vm, 1, 4);
    turn(vm, 0, 5);
    let second = registers(vm);
    assert_eq!((second.pc, second.r[0]), (base as u32 + 20, 2));
}
