//! The guest owns both entries and returns in the HVC-to-HSTR sequence.
use super::*;

fn write_words(vm: &Vmm, pc: u64, instructions: &[u32], thumb: bool) {
    for (index, raw) in instructions.iter().copied().enumerate() {
        let word = if thumb { raw.rotate_left(16) } else { raw };
        vm.guest_mem
            .memory()
            .write_slice(&word.to_le_bytes(), GuestAddress(pc + 4 * index as u64))
            .unwrap();
    }
}

fn step_current(vm: &mut Vmm, pc: u64, retired: bool) -> Aarch32Registers {
    let cpu = &mut vm.vcpus[0];
    assert_eq!(cpu.current_pc(), pc);
    let before = cpu.instruction_count();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(
        cpu.instruction_count(),
        before + u64::from(retired),
        "instruction at {pc:#x} left PC at {:#x}",
        cpu.current_pc()
    );
    registers(vm)
}

#[test]
fn guest_hvc_eret_and_hstr_through_live_warm_and_cold_execution() {
    for (guest_thumb, hyp_thumb) in [(false, true), (true, false)] {
        check_hvc_eret(CODE, guest_thumb, hyp_thumb);
    }
}

#[test]
fn s5l_guest_hvc_eret_and_hstr_resume_from_checkpoint() {
    const CHILD: &str = "RAX_GUEST_HYP_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        check_hvc_eret(0x1000, true, true);
        check_thumb_alias_without_el2();
        return;
    }
    run_s5l_child(
        "vm::runtime::backend_context_tests::el2_profile::guest_hyp::s5l_guest_hvc_eret_and_hstr_resume_from_checkpoint",
        CHILD,
    );
}

fn check_hvc_eret(reset: u64, guest_thumb: bool, hyp_thumb: bool) {
    let fixture = Fixture::new();
    let mut config = fixture.config(1);
    config.aarch32_isa = Aarch32Isa::V7AVirt;
    let mut vm = Vmm::new_resume(config).unwrap();
    let hvbar = reset + 0x20;
    let hyp = hvbar + 0x14;
    let guest = reset + 0x60;
    let saved = 0x4000_01d3 | (u32::from(guest_thumb) << 5);
    write_words(
        &vm,
        reset,
        &[
            0xee01_1f11,
            0xee8c_2f10,
            0xee81_3f10,
            0xe16f_f004,
            0xe1b0_f00e,
        ],
        false, // MCR SCR, MCR HVBAR, MCR HSCTLR, MSR SPSR, MOVS PC, LR
    );
    let lower = if guest_thumb {
        [0xf7ea_8529, 0xf04f_0000, 0xee11_7f50]
    } else {
        [0xe14a_5279, 0xe3a0_0000, 0xee11_7f50]
    };
    write_words(&vm, guest, &lower, guest_thumb); // HVC, MOV R0, #0, MRC CPACR
    let handler = [
        0xee95_5f12,                                       // MRC HSR to r5
        if hyp_thumb { 0xf3ff_8400 } else { 0xe14f_4000 }, // MRS r4, SPSR
        HSTR_WRITE,
        if hyp_thumb { 0xf3de_8f00 } else { 0xe160_006e },
    ];
    write_words(&vm, hyp, &handler, hyp_thumb);
    let CpuState::Aarch32(mut state) = vm.vcpus[0].get_state().unwrap() else {
        panic!("expected AArch32");
    };
    state.regs.pc = reset as u32;
    state.regs.cpsr = 0x1d6; // Boot in Monitor, then use only guest instructions.
    state.regs.lr = guest as u32;
    state.regs.r[0] = 2; // HSTR.T1
    state.regs.r[1] = 0x101; // SCR.HCE and SCR.NS
    state.regs.r[2] = hvbar as u32;
    state.regs.r[3] = u32::from(hyp_thumb) << 30; // HSCTLR.TE
    state.regs.r[4] = saved;
    state.regs.r[7] = u32::MAX;
    vm.vcpus[0].set_state(&CpuState::Aarch32(state)).unwrap();

    for index in 0..5 {
        step_current(&mut vm, reset + 4 * index, true);
    }
    assert_eq!(registers(&vm).cpsr, saved);
    let called = step_current(&mut vm, guest, true);
    assert_eq!(called.pc, hyp as u32);
    assert_eq!(called.cpsr & 0x3f, HYP | (u32::from(hyp_thumb) << 5));
    let bundle = vm
        .take_snapshot_bundle(vm.vcpus[0].instruction_count())
        .unwrap();
    bundle.save(&fixture.checkpoint).unwrap();

    let finish = |vm: &mut Vmm| {
        assert_eq!(step_current(vm, hyp, true).r[5], 0x4a00_a529);
        assert_eq!(step_current(vm, hyp + 4, true).r[4], saved);
        step_current(vm, hyp + 8, true);
        let returned = step_current(vm, hyp + 12, true);
        assert_eq!(returned.pc, guest as u32 + 4);
        assert_eq!(returned.cpsr, saved);
        step_current(vm, guest + 4, true);
        let trapped = step_current(vm, guest + 8, false);
        assert_eq!(trapped.r[7], u32::MAX);
        assert_eq!(trapped.pc, hyp as u32);
        assert_eq!(step_current(vm, hyp, true).r[5], 0x0fe4_04e1);
        assert_eq!(step_current(vm, hyp + 4, true).r[4], saved);
        step_current(vm, hyp + 8, true);
        let retry = step_current(vm, hyp + 12, true);
        assert_eq!(retry.pc, guest as u32 + 8);
        assert_eq!(retry.cpsr, saved);
        assert_eq!(step_current(vm, guest + 8, true).r[7], 0);
    };
    finish(&mut vm);
    vm.restore_snapshot_bundle(&bundle).unwrap();
    finish(&mut vm);
    drop(vm);
    std::fs::remove_file(&fixture.kernel).unwrap();
    let loaded = SnapshotBundle::load(&fixture.checkpoint).unwrap();
    let config = VmConfig::from_checkpoint_bundle(&loaded, CliConfig::default()).unwrap();
    finish(&mut Vmm::new_resume_bundle(config, &loaded).unwrap());
}

fn check_thumb_alias_without_el2() {
    let fixture = Fixture::new();
    let mut config = fixture.config(1);
    config.aarch32_isa = Aarch32Isa::V6T2;
    let mut vm = Vmm::new_resume(config).unwrap();
    let pc = 0x1000;
    write_words(&vm, pc, &[0xf3de_8f00], true); // SUBS PC, LR, #0.
    let CpuState::Aarch32(mut state) = vm.vcpus[0].get_state().unwrap() else {
        panic!("expected AArch32");
    };
    state.regs.pc = pc as u32;
    state.regs.lr = 0x1083;
    state.regs.cpsr = 0x4000_09f3; // Last instruction of IT EQ, with Z set.
    let saved = 0x4000_19f3; // Restore a distinct IT NE block.
    state.regs.spsr = saved;
    vm.vcpus[0].set_state(&CpuState::Aarch32(state)).unwrap();
    let returned = step_current(&mut vm, pc, true);
    assert_eq!(returned.pc, 0x1082);
    assert_eq!(returned.cpsr, saved);
}

#[test]
fn guest_restores_the_saved_it_state_after_thumb_exception_returns() {
    check_thumb_exception_it(CODE, 0xf3de_8f04);
    check_thumb_exception_it(CODE, 0xe9b0_c000);
}

fn check_thumb_exception_it(pc: u64, raw: u32) {
    let fixture = Fixture::new();
    let mut vm = Vmm::new_resume(fixture.config(1)).unwrap();
    // MSR SPSR_cxsf,r4 must run in the guest because the S3C public
    // register import does not load SPSR. Run it in A32 before Thumb entry.
    write_words(&vm, pc, &[0xe16f_f004, 0xe14f_5000, 0xe12f_ff11], false);
    write_words(&vm, pc + 16, &[raw], true);
    let dest = pc + 0x32;
    let frame = pc + 0x100;
    let saved = 0x4000_19f3; // Z=1, Thumb, IT NE, SVC.
    vm.guest_mem
        .memory()
        .write_slice(&(dest as u32 | 1).to_le_bytes(), GuestAddress(frame))
        .unwrap();
    vm.guest_mem
        .memory()
        .write_slice(&u32::to_le_bytes(saved), GuestAddress(frame + 4))
        .unwrap();
    vm.guest_mem
        .memory()
        .write_slice(&0xbf08u16.to_le_bytes(), GuestAddress(pc + 14))
        .unwrap(); // IT EQ
    vm.guest_mem
        .memory()
        .write_slice(&0x2200u16.to_le_bytes(), GuestAddress(dest))
        .unwrap(); // MOVS r2,#0, skipped by the restored IT NE.
    let CpuState::Aarch32(mut state) = vm.vcpus[0].get_state().unwrap() else {
        panic!("expected AArch32");
    };
    state.regs.pc = pc as u32;
    state.regs.lr = dest as u32 + 5; // SUBS #4 produces an odd saved PC.
    state.regs.cpsr = 0x4000_01d3;
    state.regs.r[0] = frame as u32;
    state.regs.r[1] = pc as u32 + 15;
    state.regs.r[2] = 0x91;
    state.regs.r[4] = saved;
    vm.vcpus[0].set_state(&CpuState::Aarch32(state)).unwrap();
    step_current(&mut vm, pc, true);
    assert_eq!(
        step_current(&mut vm, pc + 4, true).r[5],
        saved,
        "MSR/MRS SPSR"
    );
    step_current(&mut vm, pc + 8, true);
    step_current(&mut vm, pc + 14, true);
    let returned = step_current(&mut vm, pc + 16, true);
    assert_eq!(returned.pc, dest as u32, "{raw:#010x}");
    assert_eq!(returned.cpsr, saved, "{raw:#010x}");
    assert_eq!(
        returned.r[0],
        frame as u32 + if raw == 0xe9b0_c000 { 8 } else { 0 },
        "{raw:#010x}"
    );
    assert_eq!(step_current(&mut vm, dest, true).r[2], 0x91);
}
