//! Rounding modes and floating-point exceptions of regions that branch to each other.
//! On x86-64 hosts, such a region can leave its MXCSR to the next one.

use super::*;

/// `fdiv d0, d1, d2`, which is inexact.
const DIVIDE: u32 = 0x1e62_1820;
/// `fsqrt d4, d5` of a negative number.
const INVALID_ROOT: u32 = 0x1e61_c0a4;
/// `fadd d6, d6, d7`, whose sum depends on the rounding mode.
const ADD: u32 = 0x1e67_28c6;
/// `fmul d16, d17, d18`, which underflows.
const UNDERFLOW: u32 = 0x1e72_0a30;
const MRS_X5_FPSR: u32 = 0xd53b_4425;
const MSR_FPSR_XZR: u32 = 0xd51b_443f;
const MSR_FPCR_X4: u32 = 0xd51b_4404;
const EOR_X4_X8: u32 = 0xca08_0084;
const SUBS_X3_1: u32 = 0xf100_0463;

const ROUNDS: u64 = 60;
const FLUSH: u32 = 1 << 24;
const DEFAULT_NAN: u32 = 1 << 25;

/// Another round of a loop with `count` instructions in front of these two.
fn repeat(count: usize) -> [u32; 2] {
    let distance = -(count as i32 + 1);
    [
        SUBS_X3_1,
        0x5400_0001 | (distance as u32 & 0x7_ffff) << 5, // b.ne
    ]
}

/// `body` in a loop.
fn repeated(body: &[u32]) -> Vec<u32> {
    let mut program = body.to_vec();
    program.extend(repeat(body.len()));
    program
}

fn configure(cpu: &mut AArch64Cpu, callee: &[u32], fpcr: u32) {
    for (index, &word) in callee.iter().enumerate() {
        let address = PHYSICAL + TARGET + 4 * index as u64;
        cpu.memory.write_u32(address, word).unwrap();
    }
    (cpu.fpcr, cpu.fpsr) = (fpcr, 0);
    cpu.set_x(1, USER_DATA + 0x100);
    cpu.set_x(3, ROUNDS);
    cpu.set_x(4, fpcr.into());
    cpu.set_x(6, TARGET);
    cpu.set_x(8, 1 << 22);
    for (register, value) in [
        (1, 1.0),
        (2, 3.0),
        (5, -1.0),
        (6, 1.0),
        (7, 1e-17),
        (17, 1e-300),
        (18, 1e-300),
    ] {
        cpu.set_simd(register, f64::to_bits(value).into());
    }
}

/// Everything in MXCSR but the exceptions. The host has none of these controls set
/// outside of native code.
#[cfg(target_arch = "x86_64")]
fn host_controls() -> u32 {
    let mut value = 0u32;
    // SAFETY: the instruction writes 32 bits to the variable.
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &raw mut value, options(nostack, preserves_flags));
    }
    value & 0xFFC0
}

#[cfg(not(target_arch = "x86_64"))]
fn host_controls() -> u32 {
    0
}

/// Run the program in steps with every budget up to a few rounds, and compare the
/// state behind each of them with that of the interpreter. Returns the CPU with
/// compiled code.
#[track_caller]
fn compare_steps(context: &str, program: &[u32], callee: &[u32], fpcr: u32) -> AArch64Cpu {
    let [mut native, mut direct] = [true, false].map(|jit| {
        let mut cpu = Setup::at(1).cpu(program, jit);
        configure(&mut cpu, callee, fpcr);
        cpu
    });
    let stop = CODE + 4 * program.len() as u64;
    let host = host_controls();
    let mut budgets = (1..60).cycle();
    while native.get_pc() != stop && !took_exception(&native) {
        let budget = budgets.next().unwrap();
        compile_here(&mut native);
        native.jit.next_entry = NextEntry::At(native.get_pc());
        native.step_system_accelerated(budget).0.unwrap();
        assert_eq!(host_controls(), host, "{context}: MXCSR of the host");
        while direct.instruction_count() < native.instruction_count() {
            direct.step_system().unwrap();
        }
        if took_exception(&native) {
            // This does not count as an instruction.
            direct.step_system().unwrap();
        }
        assert_same_state(&native, &direct, &format!("{context}, budget {budget}"));
    }
    native
}

/// The callees of the tests. The second one has no floating-point instruction, and
/// the third one reads and clears the exceptions.
const CALLEES: [(&str, &[u32]); 4] = [
    ("computes", &[ADD, RET]),
    ("integers", &[ADD_X0_1, RET]),
    (
        "reads FPSR",
        &[MRS_X5_FPSR, 0x8b05_0000, MSR_FPSR_XZR, RET], // add x0, x0, x5
    ),
    ("underflows", &[UNDERFLOW, ADD_X0_1, RET]),
];

#[test]
fn every_region_adds_its_exceptions_and_rounds_like_the_program() {
    let callers = [
        repeated(&[DIVIDE, BLR_X6, ADD_X0_1]),
        repeated(&[DIVIDE, BLR_X6, INVALID_ROOT]),
        repeated(&[ADD_X0_1, BLR_X6, INVALID_ROOT, MRS_X5_FPSR]),
        repeated(&[ADD_X0_1, BLR_X6, ADD_X0_16]),
    ];
    for (index, caller) in callers.iter().enumerate() {
        for (name, callee) in CALLEES {
            for controls in [0, DEFAULT_NAN, FLUSH] {
                for mode in 0..4 {
                    let fpcr = controls | mode << 22;
                    let context = format!("caller {index}, callee {name}, FPCR {fpcr:#x}");
                    let cpu = compare_steps(&context, caller, callee, fpcr);
                    assert!(!took_exception(&cpu), "{context}: exception");
                    let whole = cpu.instruction_count();
                    let native = native_instructions(&cpu);
                    assert!(native * 10 > whole * 9, "{context}: {native} of {whole}");
                }
            }
        }
    }
}

/// Native code with one FPCR does not leave its MXCSR to code with another one.
#[test]
fn a_change_of_fpcr_between_two_regions_takes_effect() {
    let caller = repeated(&[DIVIDE, BLR_X6, ADD]);
    let callee = [EOR_X4_X8, MSR_FPCR_X4, INVALID_ROOT, ADD, RET];
    for fpcr in [0, FLUSH, 2 << 22] {
        let context = format!("FPCR {fpcr:#x}");
        let cpu = compare_steps(&context, &caller, &callee, fpcr);
        assert_eq!(cpu.fpcr, fpcr, "{context}");
    }
}

/// An entry that refuses to start its region returns with all exceptions.
#[test]
fn an_entry_with_a_misaligned_stack_pointer_keeps_the_exceptions() {
    // The stack pointer is misaligned in the last round.
    let caller = repeated(&[
        DIVIDE,
        0xf100_047f, // cmp x3, #1
        0x9a9f_17e9, // cset x9, eq
        0x8b29_6fff, // add sp, sp, x9, lsl #3
        BLR_X6,
    ]);
    let callee = [LOAD_SP_8, INVALID_ROOT, RET];
    for fpcr in [0, 1 << 22] {
        let context = format!("FPCR {fpcr:#x}");
        let cpu = compare_steps(&context, &caller, &callee, fpcr);
        assert!(took_exception(&cpu), "{context}");
        assert_eq!(exception_class(&cpu), EC_SP_ALIGNMENT, "{context}");
        assert_eq!(cpu.fpsr, 1 << 4 | 1, "{context}: IXC and IOC");
    }
}

/// The runtime takes over the monitor where the first region ends.
#[test]
fn an_armed_monitor_does_not_lose_exceptions() {
    let caller = repeated(&[
        0x885f_fc29, // ldaxr w9, [x1]
        DIVIDE,
        BLR_X6,
    ]);
    let callee = [
        ADD,
        0x1100_0529, // add w9, w9, #1
        0x880a_fc29, // stlxr w10, w9, [x1]
        INVALID_ROOT,
        RET,
    ];
    for fpcr in [0, 1 << 22] {
        let context = format!("FPCR {fpcr:#x}");
        let [native, direct] = [true, false].map(|jit| {
            let mut cpu = Setup::at(1).cpu(&caller, jit);
            configure(&mut cpu, &callee, fpcr);
            run_until(&mut cpu, CODE + 4 * caller.len() as u64, &context);
            cpu
        });
        assert_same_state(&native, &direct, &context);
        assert_eq!(native.fpsr, 1 << 4 | 1, "{context}");
    }
}
