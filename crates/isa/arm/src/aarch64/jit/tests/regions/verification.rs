//! Runs of regions as with `RAX_JIT_VERIFY`, which repeats each one in the interpreter
//! and stops the test if the results differ.

use super::encodings::permit_vectors;
use super::*;

/// Runs the region at the PC once with verification and takes the fault that ends it.
/// Returns the instructions that the interpreter has to execute for the same state.
fn run_verified(cpu: &mut AArch64Cpu) -> u64 {
    compile_here(cpu);
    let mode = cpu.jit_mode_tag();
    let region = cpu.jit_lookup_multi(cpu.get_pc(), mode, false).unwrap();
    let run = cpu.jit_run_region_verified(&region, false);
    match run.fallback_exit {
        Some(outcome) => {
            cpu.deliver_fault(outcome.unwrap_err()).unwrap();
            run.attempts + 1
        }
        // The region has refused its first instruction.
        None if run.attempts == 0 => {
            cpu.step_system().unwrap();
            1
        }
        None => run.attempts,
    }
}

/// Compares a verified run of the region at the start of `program` with the
/// interpreter. Returns the CPU with native code.
#[track_caller]
fn compare_verified(
    context: &str,
    setup: Setup,
    program: &[u32],
    configure: impl Fn(&mut AArch64Cpu),
) -> AArch64Cpu {
    let [mut native, mut direct] = [true, false].map(|jit| {
        let mut cpu = setup.cpu(program, jit);
        configure(&mut cpu);
        cpu
    });
    for _ in 0..run_verified(&mut native) {
        direct.step_system().unwrap();
    }
    assert_same_state(&native, &direct, context);
    assert_eq!(native.btype, direct.btype, "{context}: BTYPE");
    native
}

/// The type of the branch at the end of a region is only for its target.
#[test]
fn a_repeated_region_starts_with_the_branch_type_in_front_of_it() {
    const BR_X6: u32 = 0xd61f_00c0;
    for guarded in [false, true] {
        let setup = Setup {
            features: ArmFeatures::BTI | Setup::at(1).features,
            guarded,
            ..Setup::at(1)
        };
        let program = [ADD_X0_1, BR_X6, NOP];
        let context = format!("guarded {guarded}");
        let cpu = compare_verified(&context, setup, &program, |cpu| cpu.set_x(6, CODE + 8));
        assert_eq!((cpu.get_x(0), cpu.get_pc()), (1, CODE + 8), "{context}");
        assert_ne!(cpu.btype, 0, "{context}");
    }
}

/// Some instructions change registers before they fault.
#[test]
fn a_fault_of_the_first_instruction_leaves_the_registers_of_the_interpreter() {
    for (word, name) in [
        (0x4c40_7822, "ld1 {v2.4s}, [x1]"),
        (0x4c40_2022, "ld1 {v2.16b-v5.16b}, [x1]"),
        (0xad40_0c22, "ldp q2, q3, [x1]"),
        (0xa940_0c22, "ldp x2, x3, [x1]"),
    ] {
        // The second address is in the last page before the hole.
        for address in [UNMAPPED, UNMAPPED - 0x1000, UNMAPPED - 0x1008] {
            let context = format!("{name} at {address:#x}");
            let cpu = compare_verified(&context, Setup::at(1), &[word, ADD_X0_1], |cpu| {
                permit_vectors(cpu);
                cpu.set_x(1, address);
            });
            assert!(took_exception(&cpu), "{context}");
        }
    }
}

/// The interpreter cannot repeat a change of a field that is not compared.
#[test]
fn a_region_that_changes_the_streaming_mode_keeps_its_result() {
    const WRITE_X4: u32 = 0xd51b_4244; // msr svcr, x4
    const SMSTART: u32 = 0xd503_477f;
    let setup = Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(1)
    };
    for word in [WRITE_X4, SMSTART] {
        for before in 0..4 {
            let context = format!("{word:#010x} with SVCR = {before}");
            compare_verified(&context, setup, &[ADD_X0_1, word], |cpu| {
                permit_vectors(cpu);
                cpu.restore_streaming_state(before, [7; 16]);
                cpu.sve_p = [5; 16];
                cpu.set_x(4, 1);
            });
        }
    }
}
