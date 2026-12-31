//! What native code knows about the alignment of SP, compared with what the
//! interpreter does to it.

use super::encodings::Side;
use super::*;
use crate::aarch64::jit::stack::StackState::{Aligned, Unknown};
use crate::aarch64::jit::tests::walker::{Random, a64_encodings};

/// Runs `program` in native code and returns the CPU. `native` is the number of
/// instructions that native code executes.
#[track_caller]
fn runs_in_native_code(context: &str, program: &[u32], native: u64, x4: u64) -> AArch64Cpu {
    let cpu = compare(context, Setup::at(1), program, |cpu| cpu.set_x(4, x4));
    assert_eq!(native_instructions(&cpu), native, "{context}: native");
    cpu
}

/// Every word that completes in the interpreter leaves an SP that the state
/// describes.
#[test]
fn the_state_of_sp_is_right_after_every_encoding() {
    const WORDS: usize = 16;
    let new_side = || Side::with_every_extension(Setup::at(1).sctlr, false);
    let mut side = new_side();
    let mut random = Random(0x5);
    let mut writes = 0;
    for encoding in a64_encodings() {
        for index in 0..WORDS {
            let mut word = encoding.word(&mut random);
            // The base or the result is SP in most words.
            for shift in [0, 5] {
                if random.below(3) != 0 && encoding.matches(word | 31 << shift) {
                    word |= 31 << shift;
                }
            }
            let is_misaligned = index % 4 == 0;
            let before = STACK + 0x800 + 8 * u64::from(is_misaligned);
            side.prepare(word, 1, random.next());
            side.cpu.set_current_sp(before);
            let completes = side.cpu.step_system().is_ok()
                && side.cpu.get_pc() == CODE + 4
                && side.cpu.current_el == 1;
            if !completes || !side.cpu.sp_sel {
                side = new_side();
                continue;
            }
            let after = side.cpu.current_sp();
            writes += u32::from(after != before);
            let known = if is_misaligned { Unknown } else { Aligned };
            let state = known.after(word, false);
            assert!(
                state == Unknown || after & 15 == 0,
                "{} {word:#010x}: SP {before:#x} became {after:#x}, {state:?}",
                encoding.name
            );
        }
    }
    assert!(writes > 300, "only {writes} words wrote SP");
}

/// The start of a Linux exception vector: it adds SP and X0 to look for a stack
/// overflow, while SP is misaligned.
#[test]
fn an_exception_vector_that_calculates_with_sp_stays_native() {
    let program = [
        0xd105_03ff, // sub sp, sp, #320
        0x8b20_63ff, // add sp, sp, x0
        0xcb20_63e0, // sub x0, sp, x0
        0x3770_0080, // tbnz w0, #14, .+16
        0xcb20_63e0, // sub x0, sp, x0
        0xcb20_63ff, // sub sp, sp, x0
        0x1400_0002, // b .+8
        UDF,
        0xa900_07e0, // stp x0, x1, [sp]
        ADD_X0_1,
    ];
    for x0 in [0, 1, 0xffff_0000_1234_5677] {
        let context = format!("X0 {x0:#x}");
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            // Bit 14 of the stack pointer is set on an overflow.
            cpu.set_current_sp(0x3a00);
            cpu.set_x(0, x0);
        });
        assert!(!took_exception(&cpu), "{context}: exception");
        assert_eq!(native_instructions(&cpu), 9, "{context}: native");
        assert_eq!(cpu.jit.multi_cache.len(), 1, "{context}: regions");
    }
}

#[test]
fn an_access_at_the_start_of_a_loop_sees_the_sp_of_every_iteration() {
    let program = [
        LOAD_SP_8,
        0x8b24_63ff, // add sp, sp, x4
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_ffb4, // cbnz x20, .-12
    ];
    for (step, start, retired) in [(16, 0, 12), (8, 0, 4), (8, 8, 0), (16, 8, 0)] {
        let context = format!("SP + {start}, {step} per iteration");
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            cpu.set_current_sp(STACK + 0x400 + start);
            cpu.set_x(4, step);
            cpu.set_x(20, 3);
        });
        assert_eq!(took_exception(&cpu), retired != 12, "{context}: exception");
        if took_exception(&cpu) {
            assert_eq!(exception_class(&cpu), EC_SP_ALIGNMENT, "{context}");
            assert_eq!(cpu.sysregs.el1.elr, CODE, "{context}: ELR");
        }
        assert_eq!(native_instructions(&cpu), retired, "{context}: native");
    }
}

#[test]
fn a_caller_checks_the_sp_that_a_function_returns_with() {
    let program = [
        0x9400_0004, // bl .+16
        LOAD_SP_8,
        ADD_X0_1,
        0x1400_0003, // b .+12
        0x8b24_63ff, // add sp, sp, x4
        RET,
    ];
    for x4 in [0, 8, 16] {
        let context = format!("X4 {x4}");
        let faults = x4 == 8;
        let cpu = runs_in_native_code(&context, &program, if faults { 3 } else { 6 }, x4);
        assert_eq!(took_exception(&cpu), faults, "{context}: exception");
        if faults {
            assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{context}: ELR");
        }
    }
}

#[test]
fn a_misaligned_sp_between_two_aligned_ones_stays_in_the_region() {
    for (away, back, name) in [
        (0xf840_87e9, 0xd100_23ff, "ldr x9, [sp], #8; sub sp, sp, #8"),
        (
            0xf81f_8fe9,
            0x9100_23ff,
            "str x9, [sp, #-8]!; add sp, sp, #8",
        ),
        (
            0xa8c0_a7e8,
            0xcb24_63ff,
            "ldp x8, x9, [sp], #8; sub sp, sp, x4",
        ),
        (
            0x0cdf_73e2,
            0xd100_23ff,
            "ld1 {v2.8b}, [sp], #8; sub sp, sp, #8",
        ),
        (
            0x0c84_7be2,
            0xcb24_63ff,
            "st1 {v2.2s}, [sp], x4; sub sp, sp, x4",
        ),
        (0x9100_23ff, 0x927c_efff, "add sp, sp, #8; and sp, sp, #-16"),
    ] {
        // The first accesses put the page in the fast TLB, which `ld1` and `st1`
        // need to complete in native code.
        let program = [LOAD_SP_8, STORE_SP_16, away, 0x9100_03e5, back, LOAD_SP_8];
        let cpu = runs_in_native_code(name, &program, 6, 8);
        assert!(!took_exception(&cpu), "{name}: exception");
        assert_eq!(cpu.get_x(5) & 15, 8, "{name}: mov x5, sp");
        assert_eq!(cpu.jit.multi_cache.len(), 1, "{name}: regions");
    }
}

#[test]
fn multiples_of_the_vector_length_can_misalign_sp() {
    let setup = Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(1)
    };
    for (program, sp, faults, name) in [
        (
            [0x047f_509f, 0xd100_23ff, LOAD_SP_8, ADD_X0_1],
            STACK + 0x400,
            false,
            "addpl sp, sp, #4; sub sp, sp, #8",
        ),
        (
            [0x047f_509f, ADD_X0_1, LOAD_SP_8, ADD_X0_1],
            STACK + 0x408,
            true,
            "addpl sp, sp, #4",
        ),
        (
            [0x0424_503f, ADD_X0_1, LOAD_SP_8, ADD_X0_1],
            STACK + 0x410,
            false,
            "addvl sp, x4, #1 with an aligned x4",
        ),
        (
            [0x0425_503f, ADD_X0_1, LOAD_SP_8, ADD_X0_1],
            STACK + 0x418,
            true,
            "addvl sp, x5, #1 with a misaligned x5",
        ),
    ] {
        let cpu = compare(name, setup, &program, |cpu| {
            super::encodings::permit_vectors(cpu);
            cpu.set_current_sp(STACK + 0x400);
            cpu.set_x(4, STACK + 0x400);
            cpu.set_x(5, STACK + 0x408);
        });
        assert_eq!(took_exception(&cpu), faults, "{name}: exception");
        assert_eq!(cpu.current_sp(), sp, "{name}: SP");
        let native = if faults { 2 } else { 4 };
        assert_eq!(native_instructions(&cpu), native, "{name}: native");
        let stats = cpu.jit.stats.as_ref().unwrap();
        assert_eq!(stats.fallback_instructions, 0, "{name}: interpreted");
    }
}

#[test]
fn a_prefetch_with_a_misaligned_sp_does_not_fault() {
    let program = [
        0x8b24_63ff, // add sp, sp, x4
        0xf980_03e0, // prfm pldl1keep, [sp]
        0xf8a0_6be0, // prfm pldl1keep, [sp, x0]
        ADD_X0_1,
    ];
    let cpu = runs_in_native_code("prfm", &program, 4, 8);
    assert!(!took_exception(&cpu), "exception");
}
