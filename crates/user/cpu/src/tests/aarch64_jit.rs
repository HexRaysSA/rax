//! AArch64 user-mode native bursts, including the direct retry at a memory exit.

use super::{CODE, DATA, RODATA, UNMAPPED, a64};
use crate::aarch64::A64Exit;
use crate::{AccessFault, AccessFaultKind};
use rax_core::error::MemoryAccessKind;
use rax_model_arm::common::cpu::ArmCpu;

#[test]
fn selected_guest_x28_feeds_the_vector_load() {
    let program = [
        0xf100_401f, // CMP X0, #16
        0x9a9b_3008, // CSEL X8, X0, X27, LO
        0xf100_031f, // CMP X24, #0
        0x9a9c_0349, // CSEL X9, X26, X28, EQ
        0xa900_23f6, // STP X22, X8, [SP]
        0x3dc0_0120, // LDR Q0, [X9]
        0x17ff_fffa, // B CODE
    ];
    let mut jit = a64(&program);
    let mut direct = a64(&program);
    direct.core_mut().set_jit_enabled(false);
    let first = jit.sp() + 0x60;
    let second = first + 16;
    let value = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
    for cpu in [&mut jit, &mut direct] {
        cpu.space().write(first, &value.to_le_bytes()).unwrap();
        cpu.space().write(second, &(!value).to_le_bytes()).unwrap();
        let core = cpu.core_mut();
        core.set_x(0, 15);
        core.set_x(22, 0x1234);
        core.set_x(26, second);
        core.set_x(27, 16);
        core.set_x(28, first);
    }

    for (x24, address, expected) in [(6, first, value), (0, second, !value)] {
        let runs = jit.core().bounded_native_runs();
        for cpu in [&mut direct, &mut jit] {
            cpu.core_mut().set_x(24, x24);
            assert_eq!(cpu.run_retired(700), (A64Exit::Yield, 700));
            assert_eq!(cpu.pc(), CODE);
            assert_eq!(cpu.core().get_x(9), address);
            assert_eq!(cpu.core().get_x(28), first);
            assert_eq!(cpu.core().get_simd(0), expected);
            let mut pair = [0; 16];
            cpu.space().read(cpu.sp(), &mut pair).unwrap();
            assert_eq!(u128::from_le_bytes(pair), (15 << 64) | 0x1234);
        }
        assert!(jit.core().bounded_native_runs() > runs);
        assert_eq!(jit.core().nzcv_bits(), direct.core().nzcv_bits());
        assert_eq!(
            jit.core().instruction_count(),
            direct.core().instruction_count()
        );
    }
}

#[test]
fn vector_load_writeback_feeds_the_minimum_and_loop_condition() {
    let program = [
        0x3cc1_0c20, // LDR Q0, [X1, #16]!
        0x6e31_a801, // UMINV B1, V0.16B
        0x1e26_0022, // FMOV W2, S1
        0x35ff_ffa2, // CBNZ W2, CODE
    ];
    let mut jit = a64(&program);
    let mut direct = a64(&program);
    direct.core_mut().set_jit_enabled(false);
    let mut first = [0x41; 16];
    first[13] = 0x30;
    let mut last = first;
    last[15] = 0;
    for cpu in [&mut direct, &mut jit] {
        cpu.core_mut().set_x(1, DATA);
        cpu.space().write(DATA + 16, &first.repeat(100)).unwrap();
        cpu.space().write(DATA + 16 * 101, &last).unwrap();
        assert_eq!(cpu.run_retired(400), (A64Exit::Yield, 400));
        assert_eq!(cpu.pc(), CODE);
        assert_eq!(cpu.core().get_x(1), DATA + 16 * 100);
        assert_eq!(cpu.core().get_x(2), 0x30);
        assert_eq!(cpu.core().get_simd(0), u128::from_le_bytes(first));
        assert_eq!(cpu.core().get_simd(1), 0x30);
        assert_eq!(cpu.run_retired(4), (A64Exit::Yield, 4));
        assert_eq!(cpu.pc(), CODE + 16);
        assert_eq!(cpu.core().get_x(1), DATA + 16 * 101);
        assert_eq!(cpu.core().get_x(2), 0);
        assert_eq!(cpu.core().get_simd(0), u128::from_le_bytes(last));
        assert_eq!(cpu.core().get_simd(1), 0);
    }
    assert!(jit.core().bounded_native_runs() > 0);
    assert_eq!(jit.core().nzcv_bits(), direct.core().nzcv_bits());
    assert_eq!(jit.core().cycle_count(), direct.core().cycle_count());
}

#[test]
fn memory_exit_retires_the_prefix_once_and_retries_the_faulting_instruction() {
    for (word, addr, access, kind) in [
        (
            0xf940_0120,
            UNMAPPED,
            MemoryAccessKind::Read,
            AccessFaultKind::Unmapped,
        ),
        (
            0x3dc0_0120,
            UNMAPPED,
            MemoryAccessKind::Read,
            AccessFaultKind::Unmapped,
        ),
        (
            0xf900_0120,
            RODATA,
            MemoryAccessKind::Write,
            AccessFaultKind::Permission,
        ),
        (
            0x3d80_0120,
            RODATA,
            MemoryAccessKind::Write,
            AccessFaultKind::Permission,
        ),
    ] {
        // ADD X2, X2, #1 / LDR or STR X0 or Q0, [X9] / B CODE.
        let program = [0x9100_0442, word, 0x17ff_fffe];
        let mut jit = a64(&program);
        let mut direct = a64(&program);
        direct.core_mut().set_jit_enabled(false);
        for (cpu, native) in [(&mut direct, false), (&mut jit, true)] {
            cpu.core_mut().set_x(9, DATA);
            assert_eq!(cpu.run_retired(300), (A64Exit::Yield, 300));
            assert_eq!(cpu.pc(), CODE);
            cpu.core_mut().set_x(0, 0x1234);
            cpu.core_mut().set_simd(0, u128::MAX);
            cpu.core_mut().set_x(9, addr);
            let fault = AccessFault {
                addr,
                access,
                kind,
                pc: CODE + 4,
            };
            let runs = cpu.core().bounded_native_runs();
            assert_eq!(
                cpu.run_retired(24),
                (A64Exit::Fault(fault), 1),
                "{word:#010x}"
            );
            assert_eq!(
                cpu.core().bounded_native_runs() > runs,
                native,
                "{word:#010x}"
            );
            assert_eq!(cpu.pc(), CODE + 4);
            assert_eq!(cpu.core().get_x(2), 101);
            assert_eq!(cpu.core().instruction_count(), 301);
            assert_eq!(cpu.core().get_x(0), 0x1234);
            assert_eq!(cpu.core().get_simd(0), u128::MAX);

            // A second fault at the same PC cannot re-execute the ADD.
            assert_eq!(cpu.run_retired(24), (A64Exit::Fault(fault), 0));
            assert_eq!(cpu.core().get_x(2), 101);
            cpu.core_mut().set_x(9, DATA);
            assert_eq!(cpu.run_retired(2), (A64Exit::Yield, 2));
            assert_eq!(cpu.pc(), CODE);
            assert_eq!(cpu.core().instruction_count(), 303);
        }
        assert_eq!(jit.core().cycle_count(), direct.core().cycle_count());
    }
}

#[test]
fn the_code_between_two_system_calls_is_native() {
    // No jump goes to the code behind the calls.
    let program = [
        0x9100_0400, // ADD X0, X0, #1
        0xd400_0001, // SVC #0
        0x8b00_0021, // ADD X1, X1, X0
        0xf100_045f, // CMP X2, #1
        0xd400_0021, // SVC #1
        0x8b02_0022, // ADD X2, X1, X2
        0x17ff_fffa, // B CODE
    ];
    let mut jit = a64(&program);
    let mut direct = a64(&program);
    direct.core_mut().set_jit_enabled(false);
    let mut runs = 0;
    for round in 0..200 {
        for (imm, call) in [(0, CODE + 4), (1, CODE + 16)] {
            for cpu in [&mut direct, &mut jit] {
                assert_eq!(cpu.run(1000), A64Exit::Svc { imm, pc: call });
                assert_eq!(cpu.pc(), call + 4, "round {round}");
                // The system call returns a value.
                cpu.core_mut().set_x(0, round);
            }
            for register in 0..3 {
                let (value, expected) = (jit.core().get_x(register), direct.core().get_x(register));
                assert_eq!(value, expected, "round {round}: X{register}");
            }
            assert_eq!(jit.core().nzcv_bits(), direct.core().nzcv_bits());
            let counts = [&jit, &direct].map(|cpu| cpu.core().instruction_count());
            assert_eq!(counts[0], counts[1], "round {round}");
        }
        if round == 99 {
            runs = jit.core().bounded_native_runs();
        }
    }
    let runs = jit.core().bounded_native_runs() - runs;
    if std::env::var_os("RAX_JIT_VERIFY").is_some() {
        // Native code stops where the interpreter repeats it.
        assert!(runs >= 200, "{runs} runs");
    } else {
        assert_eq!(runs, 200);
    }

    // The budget can end in front of the call and behind it.
    for budget in [1, 2, 3] {
        for cpu in [&mut direct, &mut jit] {
            cpu.core_mut().set_pc(CODE);
            let call = A64Exit::Svc {
                imm: 0,
                pc: CODE + 4,
            };
            let expected = if budget == 1 { A64Exit::Yield } else { call };
            assert_eq!(cpu.run(budget), expected, "budget {budget}");
            assert_eq!(cpu.pc(), CODE + 4 * budget.min(2), "budget {budget}");
        }
    }
}

/// The interpreter would execute the rest of the slice, and in the next one the rest of
/// the pass.
#[test]
fn a_slice_ends_in_front_of_a_pass_that_is_longer_than_the_rest() {
    const PASS: u64 = 100;
    let mut program = vec![0x9100_0400; 99]; // ADD X0, X0, #1
    program.push(0x17ff_ff9d); // B CODE
    for bounds in [None, Some((CODE, CODE + 4 * PASS))] {
        let mut cpu = a64(&program);
        cpu.core_mut().set_pc_bounds(bounds);
        let mut total = 0;
        while total < 200 * PASS {
            total += cpu.run_retired(1000).1;
        }
        let start = cpu.core().get_x(0);
        let first = total;
        // The last slices have not used half of their budgets where the rest is short.
        for (budget, expected, is_early) in [
            (1000, 1000, false),
            (150, 100, true),
            (199, 100, true),
            (32_768, 32_700, true),
            (99, 99, false),
            (1, 1, false),
            (60, 60, false),
            (130, 130, false),
            (110, 110, false),
        ] {
            let context = format!("budget {budget} within {bounds:x?}");
            let run = cpu.run_retired(budget);
            assert_eq!(run, (A64Exit::Yield, expected), "{context}");
            assert_eq!(cpu.ended_early(), is_early, "{context}");
            total += expected;
            assert_eq!(cpu.pc(), CODE + 4 * (total % PASS), "{context}");
            let sum = (total - first) / PASS * 99 + total % PASS;
            assert_eq!(cpu.core().get_x(0) - start, sum, "{context}");
        }

        // The loop is longer than this range, so its region cannot run there.
        cpu.core_mut().set_pc(CODE);
        cpu.core_mut().set_pc_bounds(Some((CODE, CODE + 4 * 60)));
        for (budget, expected) in [(99, 60), (99, 0)] {
            assert_eq!(cpu.run_retired(budget), (A64Exit::Yield, expected));
            assert!(!cpu.ended_early());
        }
        assert_eq!(cpu.pc(), CODE + 4 * 60);
    }
}

#[test]
fn discard_native_code_releases_reusable_translations_before_child_execution() {
    // ADD X0,X0,#1; B CODE. Keep only a weak observer of the compiled region.
    let mut cpu = a64(&[0x9100_0400, 0x17ff_ffff]);
    let region_is_live = cpu.core_mut().observe_test_region().unwrap();
    assert!(region_is_live());

    cpu.discard_native_code();
    assert!(!region_is_live());

    assert_eq!(cpu.run_retired(800), (A64Exit::Yield, 800));
    assert_eq!(cpu.core().get_x(0), 400);
    assert!(cpu.core().bounded_native_runs() > 0);
}
