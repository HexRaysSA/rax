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
