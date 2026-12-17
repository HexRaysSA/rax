//! AArch64 user-mode native bursts, including the direct retry at a memory exit.

use super::{CODE, DATA, RODATA, UNMAPPED, a64};
use crate::error::MemoryAccessKind;
use crate::isa::arm::common::cpu::ArmCpu;
use crate::user::cpu::aarch64::A64Exit;
use crate::user::cpu::{AccessFault, AccessFaultKind};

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
fn discard_native_code_releases_reusable_translations_before_child_execution() {
    // ADD X0,X0,#1; B CODE. Keep only a weak observer of the compiled region.
    let mut cpu = a64(&[0x9100_0400, 0x17ff_ffff]);
    let region = cpu.core_mut().jit_compile_multi_block().unwrap();
    let observed = std::sync::Arc::downgrade(&region);
    drop(region);
    assert!(observed.upgrade().is_some());
    cpu.discard_native_code();
    assert!(observed.upgrade().is_none());
    assert_eq!(cpu.run_retired(800), (A64Exit::Yield, 800));
    assert_eq!(cpu.core().get_x(0), 400);
    assert!(cpu.core().bounded_native_runs() > 0);
}
