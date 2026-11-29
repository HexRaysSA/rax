//! FP-related EL2 capability and stopped trap state through the standalone VMM.
use super::*;
use crate::config::Aarch32Isa;
use crate::vm::vcpu::state::Aarch32Registers;

const ID_PFR1: u32 = 0xee10_2f31;
const CPACR: u32 = 0xee11_2f50;
const HSR_READ: u32 = 0xee95_2f12;
const HSTR_WRITE: u32 = 0xee81_0f71;
const HSTR_READ: u32 = 0xee91_2f71;
const HCPTR_READ: u32 = 0xee91_2f51;
const HYP: u32 = 0x1a;
const SVC: u32 = 0x13;
const UNDEFINED: u32 = 0x1b;
const FRAME: u64 = CODE + 0x100;

#[path = "a32_guest_hyp_tests.rs"]
mod guest_hyp;
#[path = "a32_wait_event_tests.rs"]
mod wait_event;

fn registers(vm: &Vmm) -> Aarch32Registers {
    let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
        panic!("expected AArch32 state");
    };
    state.regs
}

fn set_mode(vm: &mut Vmm, mode: u32) -> Result<()> {
    let cpu = &mut vm.vcpus[0];
    let CpuState::Aarch32(mut state) = cpu.get_state()? else {
        panic!("expected AArch32 state");
    };
    state.regs.cpsr = 0xc0 | mode;
    cpu.set_state(&CpuState::Aarch32(state))
}

fn step(vm: &mut Vmm, raw: u32, thumb: bool, retired: bool) -> Aarch32Registers {
    step_at(vm, CODE, raw, thumb, retired)
}

fn step_at(vm: &mut Vmm, address: u64, raw: u32, thumb: bool, retired: bool) -> Aarch32Registers {
    let word = if thumb { raw.rotate_left(16) } else { raw };
    vm.guest_mem
        .memory()
        .write_slice(&word.to_le_bytes(), GuestAddress(address))
        .unwrap();
    let cpu = &mut vm.vcpus[0];
    let CpuState::Aarch32(mut state) = cpu.get_state().unwrap() else {
        panic!("expected AArch32 state");
    };
    state.regs.pc = address as u32;
    state.regs.cpsr = (state.regs.cpsr & !32) | (u32::from(thumb) << 5);
    state.regs.r[0] = 1 << 1;
    state.regs.r[2] = u32::MAX;
    state.regs.r[3] = HYP;
    state.regs.r[4] = FRAME as u32;
    cpu.set_state(&CpuState::Aarch32(state)).unwrap();
    let count = cpu.instruction_count();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(
        cpu.instruction_count(),
        count + u64::from(retired),
        "{raw:#010x} Thumb={thumb}"
    );
    registers(vm)
}

#[test]
fn configured_armv7_fp_profile_exposes_conversion_and_vfpv4() {
    let fixture = Fixture::new();
    for isa in [
        Aarch32Isa::V7A,
        Aarch32Isa::V7AVirt,
        Aarch32Isa::V7ALpae,
        Aarch32Isa::V8A32,
    ] {
        let mut config = fixture.config(1);
        config.aarch32_isa = isa;
        let mut vm = Vmm::new_resume(config).unwrap();
        let armv8 = isa == Aarch32Isa::V8A32;
        for thumb in [false, true] {
            set_mode(&mut vm, SVC).unwrap();
            assert_eq!(
                step(&mut vm, 0xeef6_2a10, thumb, true).r[2],
                if armv8 { 0x1321_1111 } else { 0x1111_1111 },
                "{isa:?}, Thumb={thumb}"
            ); // VMRS R2,MVFR1
            assert_eq!(
                step(&mut vm, 0xee10_2ff2, thumb, true).r[2],
                if armv8 { 1 << 8 } else { 0 },
            ); // MRC R2,ID_ISAR6
            let mvfr2 = step(&mut vm, 0xeef5_2a10, thumb, armv8);
            assert_eq!(mvfr2.r[2], if armv8 { 0x43 } else { u32::MAX });
            assert_eq!(mvfr2.cpsr & 0x1f, if armv8 { SVC } else { UNDEFINED });
            for (raw, accepted) in [
                (0xee31_0a02, true),  // VADD.F32 S0,S2,S4
                (0xeeb2_0a41, true),  // VCVTB.F32.F16 S0,S2
                (0xeea1_0a02, true),  // VFMA.F32 S0,S2,S4
                (0xee31_0902, armv8), // VADD.F16 S0,S2,S4
                (0xfe21_0a02, armv8), // VSELGE.F32 S0,S2,S4
                (0xfc22_0854, armv8), // VFMAL.F16 Q0,D2,D4
            ] {
                set_mode(&mut vm, SVC).unwrap();
                let before = registers(&vm);
                let after = step(&mut vm, raw, thumb, accepted);
                assert_eq!(after.cpsr & 0x1f, if accepted { SVC } else { UNDEFINED });
                if !accepted {
                    assert_eq!(
                        (after.s, after.d_high, after.fpscr),
                        (before.s, before.d_high, before.fpscr)
                    );
                }
            }
            set_mode(&mut vm, SVC).unwrap();
            step(&mut vm, 0xeee1_2a10, thumb, true); // VMSR FPSCR,R2 (all ones)
            let fpscr = step(&mut vm, 0xeef1_2a10, thumb, true).r[2];
            assert_eq!(fpscr & (1 << 19), u32::from(armv8) << 19);
        }
    }
}

#[test]
fn armv7_private_context_retains_its_saved_fp_capabilities() {
    let fixture = Fixture::new();
    let mut vm = Vmm::new_resume(fixture.config(1)).unwrap();
    let cpu = &mut vm.vcpus[0];
    let public = cpu.get_state().unwrap();
    let emulator = cpu.get_emulator_state().unwrap_or_default();
    let mut private = cpu.capture_backend_context().unwrap().unwrap();
    let (id, mut saved, end) = profile_cpu(&private);
    // Pre-profile owners saved the full synthetic FP capabilities even
    // when the outer VM reported Armv7-A.
    saved.vfp.mvfr1 = 0x1321_1111;
    saved.vfp.mvfr2 = 0x43;
    saved.cp15.id_isar6 = 1 << 8;
    private
        .data
        .splice(8..end, crate::codec::serialize(&(id, &saved)).unwrap());
    cpu.restore_checkpoint_context(&public, &emulator, Some(&private))
        .unwrap();
    assert_eq!(step(&mut vm, 0xeef6_2a10, false, true).r[2], 0x1321_1111);
    step(&mut vm, 0xee31_0902, true, true); // VADD.F16 S0,S2,S4
}

#[test]
fn configured_armv8_tid3_intercepts_extended_id_reads() {
    const TID3: u32 = 1 << 18;
    let fixture = Fixture::new();
    let encodings = [(1, 0), (2, 6)] // ID_PFR0 and ID_MMFR4.
        .into_iter()
        .chain((3..=7).flat_map(|crm| [(crm, 0), (crm, 1)]))
        .chain([(3, 2), (5, 4), (5, 5)])
        .chain([(0, 0)]); // MIDR is outside the identification group.

    for isa in [Aarch32Isa::V7AVirt, Aarch32Isa::V8A32] {
        let mut config = fixture.config(1);
        config.aarch32_isa = isa;
        let mut vm = Vmm::new_resume(config).unwrap();
        for tid3 in [false, true] {
            set_mode(&mut vm, HYP).unwrap();
            let mov = if tid3 { 0xe3a0_1701 } else { 0xe3a0_1000 }; // MOV r1,#TID3 or #0.
            assert_eq!(
                step(&mut vm, mov, false, true).r[1],
                if tid3 { TID3 } else { 0 }
            );
            step(&mut vm, 0xee81_1f11, false, true); // MCR HCR,r1.
            for (crm, op2) in encodings.clone() {
                let raw = 0xee10_2f10 | (op2 << 5) | crm;
                for thumb in [false, true] {
                    set_mode(&mut vm, SVC).unwrap();
                    let trap = tid3 && crm != 0 && (crm == 1 || isa == Aarch32Isa::V8A32);
                    let observed = step(&mut vm, raw, thumb, !trap);
                    if trap {
                        assert_eq!(
                            (observed.pc, observed.cpsr & 31, observed.r[2]),
                            (0x14, HYP, u32::MAX)
                        );
                        let record = contexts(&vm).remove(0).unwrap();
                        assert_eq!(profile_cpu(&record).1.cp15.elr_hyp, CODE as u32);
                        let expected_hsr = 0x0fe0_0041 | (op2 << 17) | (crm << 1);
                        assert_eq!(step(&mut vm, HSR_READ, false, true).r[2], expected_hsr);
                    } else {
                        assert_eq!((observed.pc, observed.cpsr & 31), (CODE as u32 + 4, SVC));
                    }
                }
            }
        }
    }
}

#[test]
fn aarch32_tid1_and_tid2_route_through_the_vmm_hyp_boundary() {
    let fixture = Fixture::new();
    for isa in [Aarch32Isa::V7AVirt, Aarch32Isa::V8A32] {
        let mut config = fixture.config(1);
        config.aarch32_isa = isa;
        let mut vm = Vmm::new_resume(config).unwrap();
        for (control, insns) in [
            (1, [0xee10_2f50, 0xee30_2ff0]), // TCMTR and AIDR reads.
            (2, [0xee10_2f30, 0xee40_2f10]), // CTR read and CSSELR write.
        ] {
            set_mode(&mut vm, HYP).unwrap();
            assert_eq!(
                step(&mut vm, 0xe3a0_1800 | control, false, true).r[1],
                control << 16
            );
            step(&mut vm, 0xee81_1f11, false, true); // MCR HCR,r1.
            set_mode(&mut vm, SVC).unwrap();
            let skipped = step(&mut vm, insns[0] & 0x0fff_ffff, false, true); // EQ with Z clear.
            assert_eq!(
                (skipped.pc, skipped.cpsr & 31, skipped.r[2]),
                (CODE as u32 + 4, SVC, u32::MAX)
            );
            for thumb in [false, true] {
                for raw in insns {
                    set_mode(&mut vm, SVC).unwrap();
                    let state = step(&mut vm, raw, thumb, false);
                    assert_eq!(
                        (state.pc, state.cpsr & 31, state.r[2]),
                        (0x14, HYP, u32::MAX)
                    );
                    let record = contexts(&vm).remove(0).unwrap();
                    assert_eq!(profile_cpu(&record).1.cp15.elr_hyp, CODE as u32);
                    let op1 = (raw >> 21) & 7;
                    let op2 = (raw >> 5) & 7;
                    let read = (raw >> 20) & 1;
                    let hsr = 0x0fe0_0040 | (op1 << 14) | (op2 << 17) | read;
                    assert_eq!(step(&mut vm, HSR_READ, false, true).r[2], hsr);

                    // The identification group is privileged. At EL0, the
                    // normal Undefined instruction entry precedes the trap.
                    set_mode(&mut vm, 0x10).unwrap();
                    let state = step(&mut vm, raw, thumb, false);
                    assert_eq!(
                        (state.pc, state.cpsr & 31, state.r[2]),
                        (4, UNDEFINED, u32::MAX)
                    );
                }
            }
        }
    }
}

#[test]
fn aarch32_tidcp_remains_active_across_checkpoint_restore() {
    const TIDCP: u32 = 1 << 20;
    const MOV_TIDCP: u32 = 0xe3a0_1601; // MOV R1,#TIDCP.
    const WRITE_HCR: u32 = 0xee81_1f11; // MCR HCR,R1.
    const READ_C9: u32 = 0xee19_2f10; // MRC p15,0,R2,c9,c0,0.
    let fixture = Fixture::new();
    let mut config = fixture.config(1);
    config.aarch32_isa = Aarch32Isa::V7AVirt;
    let mut vm = Vmm::new_resume(config).unwrap();
    set_mode(&mut vm, HYP).unwrap();
    assert_eq!(step(&mut vm, MOV_TIDCP, false, true).r[1], TIDCP);
    step(&mut vm, WRITE_HCR, false, true);
    set_mode(&mut vm, SVC).unwrap();
    let saved = vm.take_snapshot_bundle(0).unwrap();
    saved.save(&fixture.checkpoint).unwrap();

    let check = |vm: &mut Vmm| {
        let skipped = step(vm, READ_C9 & 0x0fff_ffff, false, true);
        assert_eq!((skipped.pc, skipped.cpsr & 31), (CODE as u32 + 4, SVC));
        for thumb in [false, true] {
            set_mode(vm, SVC).unwrap();
            let trap = step(vm, READ_C9, thumb, false);
            assert_eq!((trap.pc, trap.cpsr & 31, trap.r[2]), (0x14, HYP, u32::MAX));
            let record = contexts(vm).remove(0).unwrap();
            assert_eq!(profile_cpu(&record).1.cp15.elr_hyp, CODE as u32);
            assert_eq!(step(vm, HSR_READ, false, true).r[2], 0x0fe0_2441);

            set_mode(vm, 0x10).unwrap();
            let fault = step(vm, READ_C9, thumb, false);
            assert_eq!(
                (fault.pc, fault.cpsr & 31, fault.r[2]),
                (4, UNDEFINED, u32::MAX)
            );
        }
    };
    check(&mut vm);

    set_mode(&mut vm, HYP).unwrap();
    step(&mut vm, 0xe3a0_1000, false, true); // MOV R1,#0.
    step(&mut vm, WRITE_HCR, false, true);
    vm.restore_snapshot_bundle(&saved).unwrap();
    check(&mut vm);
    drop(vm);
    drop(saved);

    std::fs::remove_file(&fixture.kernel).unwrap();
    let saved = SnapshotBundle::load(&fixture.checkpoint).unwrap();
    let config = VmConfig::from_checkpoint_bundle(&saved, CliConfig::default()).unwrap();
    let mut fresh = Vmm::new_resume_bundle(config, &saved).unwrap();
    check(&mut fresh);
}

#[test]
fn configured_armv7_a_disables_el2_fp_controls_and_hyp_admission() {
    let fixture = Fixture::new();
    let mut vm = Vmm::new_resume(fixture.config(1)).unwrap();
    for thumb in [false, true] {
        set_mode(&mut vm, SVC).unwrap();
        assert_eq!(step(&mut vm, ID_PFR1, thumb, true).r[2] & 0xf000, 0);
        for raw in [HSTR_READ, HCPTR_READ] {
            set_mode(&mut vm, SVC).unwrap();
            let state = step(&mut vm, raw, thumb, false);
            assert_eq!(state.cpsr & 0x1f, UNDEFINED);
            assert_eq!(state.pc, 4);
            assert_eq!(state.r[2], u32::MAX);
        }
        let mode_writes = if thumb {
            [0xf3af_811a, 0xf383_8100] // CPS #Hyp; MSR CPSR_c,R3
        } else {
            [0xf102_001a, 0xe121_f003]
        };
        for raw in mode_writes {
            set_mode(&mut vm, SVC).unwrap();
            assert_eq!(step(&mut vm, raw, thumb, false).cpsr & 0x1f, UNDEFINED);
        }
    }
    assert!(set_mode(&mut vm, HYP).is_err());
    assert_eq!(registers(&vm).cpsr & 0x1f, UNDEFINED);
    let mem = vm.guest_mem.memory();
    mem.write_slice(&(CODE as u32).to_le_bytes(), GuestAddress(FRAME))
        .unwrap();
    mem.write_slice(&HYP.to_le_bytes(), GuestAddress(FRAME + 4))
        .unwrap();
    set_mode(&mut vm, SVC).unwrap();
    let state = step(&mut vm, 0xf8b4_0a00, false, false); // RFEIA R4!
    assert_eq!(state.cpsr & 0x1f, UNDEFINED);
    assert_eq!(state.r[4], FRAME as u32);

    // The old default profile put a read-only EL2 bit in every private CPU
    // record. It is importable only when no live Hyp state would be hidden.
    let public = vm.vcpus[0].get_state().unwrap();
    let mut old = contexts(&vm).remove(0).unwrap();
    let (id, mut saved, end) = profile_cpu(&old);
    saved.cp15.id_pfr1 |= 1 << 12;
    old.data
        .splice(8..end, crate::codec::serialize(&(id, &saved)).unwrap());
    vm.vcpus[0]
        .restore_checkpoint_context(&public, &Default::default(), Some(&old))
        .unwrap();
    assert_eq!(
        profile_cpu(&contexts(&vm)[0].clone().unwrap())
            .1
            .cp15
            .id_pfr1
            & 0xf000,
        0
    );
    let before = contexts(&vm);
    saved.cp15.hcr = 1 << 27;
    old.data
        .splice(8..end, crate::codec::serialize(&(id, &saved)).unwrap());
    assert!(
        vm.vcpus[0]
            .restore_checkpoint_context(&public, &Default::default(), Some(&old))
            .is_err()
    );
    assert_eq!(contexts(&vm), before);
}

#[test]
fn configured_hstr_trap_survives_warm_and_source_free_cold_restore() {
    let fixture = Fixture::new();
    for isa in [Aarch32Isa::V7ALpae, Aarch32Isa::V8A32] {
        let mut config = fixture.config(1);
        config.aarch32_isa = isa;
        let mut vm = Vmm::new_resume(config).unwrap();
        set_mode(&mut vm, HYP).unwrap();
        assert_eq!(step(&mut vm, ID_PFR1, false, true).r[2] & 0xf000, 0x1000);
        for raw in [HSTR_READ, HCPTR_READ] {
            assert_eq!(step(&mut vm, raw, true, true).cpsr & 0x1f, HYP);
        }
    }
    check_hstr(&fixture, CODE);
}

fn check_hstr(fixture: &Fixture, address: u64) {
    let mut config = fixture.config(1);
    config.aarch32_isa = Aarch32Isa::V7AVirt;
    let mut vm = Vmm::new_resume(config).unwrap();
    set_mode(&mut vm, HYP).unwrap();
    assert_eq!(
        step_at(&mut vm, address, ID_PFR1, false, true).r[2] & 0xf000,
        0x1000
    );
    let idle = (address == CODE).then(|| {
        let public = vm.vcpus[0].get_state().unwrap();
        let context = contexts(&vm).remove(0).unwrap();
        assert!(context.data.starts_with(b"RAXS3C08"));
        assert_eq!(&context.data[context.data.len() - 4..], &0u32.to_le_bytes());
        (public, context)
    });
    step_at(&mut vm, address, HSTR_WRITE, false, true);
    assert_eq!(
        step_at(&mut vm, address, HSTR_READ, true, true).r[2],
        1 << 1
    );
    if let Some((public, idle_context)) = idle {
        let before = contexts(&vm);
        let mut malformed = before[0].clone().unwrap();
        let field = malformed.data.len() - 4;
        malformed.data[field..].copy_from_slice(&(1u32 << 4).to_le_bytes());
        let armed_state = vm.vcpus[0].get_state().unwrap();
        assert!(
            vm.vcpus[0]
                .restore_checkpoint_context(&armed_state, &Default::default(), Some(&malformed))
                .is_err()
        );
        assert_eq!(contexts(&vm), before);
        vm.vcpus[0]
            .restore_checkpoint_context(&public, &Default::default(), Some(&idle_context))
            .unwrap();
        assert_eq!(step_at(&mut vm, address, HSTR_READ, false, true).r[2], 0);
        step_at(&mut vm, address, HSTR_WRITE, false, true);
    }
    set_mode(&mut vm, SVC).unwrap();
    let bundle = vm
        .take_snapshot_bundle(vm.vcpus[0].instruction_count())
        .unwrap();
    bundle.save(&fixture.checkpoint).unwrap();
    let assert_trap = |vm: &mut Vmm, thumb: bool| {
        let trapped = step_at(vm, address, CPACR, thumb, false);
        assert_eq!(trapped.pc, 0x14);
        assert_eq!(trapped.cpsr & 0x1f, HYP);
        assert_eq!(trapped.r[2], u32::MAX);
        if address == CODE {
            let context = contexts(vm).remove(0).unwrap();
            assert!(context.data.starts_with(b"RAXS3C08"));
            assert_eq!(&context.data[context.data.len() - 4..], &2u32.to_le_bytes());
            let (_, cpu, _) = profile_cpu(&context);
            assert_eq!(cpu.cp15.elr_hyp, address as u32);
        }
        assert_eq!(
            step_at(vm, address, HSR_READ, false, true).r[2],
            0x0fe4_0441
        );
    };
    assert_trap(&mut vm, false);
    vm.restore_snapshot_bundle(&bundle).unwrap();
    assert_trap(&mut vm, true);
    drop(vm);
    std::fs::remove_file(&fixture.kernel).unwrap();
    let file = SnapshotBundle::load(&fixture.checkpoint).unwrap();
    let config = VmConfig::from_checkpoint_bundle(&file, CliConfig::default()).unwrap();
    let mut restored = Vmm::new_resume_bundle(config, &file).unwrap();
    assert_trap(&mut restored, false);
}

#[test]
fn s5l8900_hstr_trap_survives_warm_and_source_free_cold_restore() {
    const CHILD: &str = "RAX_EL2_PROFILE_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        check_hstr(&Fixture::new(), 0x1000);
        return;
    }
    run_s5l_child(
        "vm::runtime::backend_context_tests::el2_profile::s5l8900_hstr_trap_survives_warm_and_source_free_cold_restore",
        CHILD,
    );
}

fn run_s5l_child(test_name: &str, child: &str) {
    let fixture = Fixture::new();
    let mut run = std::process::Command::new(std::env::current_exe().unwrap());
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("RAX_") {
            run.env_remove(key);
        }
    }
    let output = run
        .args(["--exact", test_name, "--nocapture"])
        .env("RAX_MACHINE", "s5l8900")
        .env("RAX_S5L_NAND", fixture.kernel.with_extension("no-nand"))
        .env("RAX_S5L_NO_SECURITY_SEED", "1")
        .env(child, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"));
}

#[test]
fn configured_v8_illegal_execution_preempts_arm_and_thumb_instructions() {
    check_illegal_execution(CODE);
}

#[test]
fn s5l_v8_illegal_execution_preempts_arm_and_thumb_instructions() {
    const CHILD: &str = "RAX_S5L_ILLEGAL_EXECUTION_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        check_illegal_execution(0x1000);
        return;
    }
    run_s5l_child(
        "vm::runtime::backend_context_tests::el2_profile::s5l_v8_illegal_execution_preempts_arm_and_thumb_instructions",
        CHILD,
    );
}

fn check_illegal_execution(pc: u64) {
    const IL: u32 = 1 << 20;
    let fixture = Fixture::new();
    let mut config = fixture.config(1);
    config.aarch32_isa = Aarch32Isa::V8A32;
    let mut vm = Vmm::new_resume(config).unwrap();
    for thumb in [false, true] {
        let raw = if thumb { 0xf04f_022a } else { 0xe3a0_202a }; // MOV r2, #42.
        for mode in [SVC, HYP] {
            let saved = 0x1c0 | mode | IL | (u32::from(thumb) << 5);
            set_mode(&mut vm, saved).unwrap();
            let trapped = step_at(&mut vm, pc, raw, thumb, false);
            assert_eq!(trapped.pc, 4);
            assert_eq!(
                trapped.cpsr & (IL | 31),
                if mode == HYP { HYP } else { UNDEFINED }
            );
            assert_eq!(trapped.r[2], u32::MAX);
            // MRS r2, SPSR reads the live bank on either platform.
            assert_eq!(step_at(&mut vm, pc, 0xe14f_2000, false, true).r[2], saved);
            if mode == HYP {
                assert_eq!(
                    step_at(&mut vm, pc, HSR_READ, false, true).r[2],
                    0x3a00_0000
                );
            } else {
                assert_eq!(trapped.lr, pc as u32 + if thumb { 2 } else { 4 });
            }
        }
        let legal = 0x1c0 | SVC;
        set_mode(&mut vm, legal).unwrap();
        assert_eq!(step_at(&mut vm, pc, raw, thumb, true).r[2], 42);
    }
}
