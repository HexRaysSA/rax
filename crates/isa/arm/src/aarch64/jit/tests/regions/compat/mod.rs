//! Programs in AArch32 state at EL0 below a kernel at EL1 in AArch64 state, compared
//! with the interpreter.

use super::exceptions::{ERET, ROUNDS, compare_calls, write_handler};
use super::*;
use rax_model_arm::aarch64::control::vector_offsets;

mod borders;
mod measurements;
mod programs;

/// `SPSR_EL1` of a program in A32 state.
const A32: u64 = 0x10;
/// `SPSR_EL1` of a program in T32 state.
const T32: u64 = 0x30;
/// Handler of synchronous exceptions from AArch32 state.
const FROM_LOWER: u64 = vector_offsets::LOWER_EL_A32_SYNC;

/// Copies the page at `USER_DATA` (R1) to the one at `OTHER_DATA` (R6), without an end.
const COPY_A32: [u32; 5] = [
    0xe791_3002, // ldr r3, [r1, r2]
    0xe786_3002, // str r3, [r6, r2]
    0xe282_2004, // add r2, r2, #4
    0xe7eb_2052, // ubfx r2, r2, #0, #12
    0xeaff_fffa, // b .-16
];

fn write_program(cpu: &mut AArch64Cpu, address: u64, bytes: &[u8]) {
    cpu.memory.write(PHYSICAL + address, bytes).unwrap();
}

/// `set_jit_mem` is for regions of one instruction. A virtual machine does not call it.
#[test]
fn native_code_accesses_the_memory_of_a_new_cpu() {
    let mut cpu = Setup::at(1).cpu(&[ERET], true);
    cpu.set_jit_mem(false);
    write_program(&mut cpu, TARGET, &COPY_A32.map(u32::to_le_bytes).concat());
    cpu.sysregs.el1.elr = TARGET;
    cpu.sysregs.el1.spsr = A32;
    for (register, value) in [(1, USER_DATA), (2, 0), (6, OTHER_DATA)] {
        cpu.set_x(register, value);
    }
    while cpu.instruction_count() < 100_000 {
        cpu.step_system_accelerated(4096).0.unwrap();
    }
    let mut pages = [[0; 0x1000]; 2];
    for (page, address) in pages.iter_mut().zip([USER_DATA, OTHER_DATA]) {
        cpu.memory.read(PHYSICAL + address, page).unwrap();
    }
    assert!(pages[0] == pages[1], "the copy");
    let stats = &cpu.jit.stats.as_ref().unwrap().compat;
    assert!(stats.native_instructions > 90_000, "{stats:?}");
    // The first access of each page.
    assert!((2..=4).contains(&stats.fills), "{stats:?}");
    let through_the_runtime = stats.system + stats.accesses + stats.callouts;
    assert!(through_the_runtime <= 4, "{stats:?}");
}

/// The interpreter would execute the rest of the budget, and then the rest of the block.
#[test]
fn a_stay_ends_in_front_of_a_block_that_is_longer_than_the_rest() {
    let mut program = vec![0xe280_0001_u32; 19]; // add r0, r0, #1
    program.push(0xeaff_ffeb); // b .-76
    let bytes: Vec<u8> = program.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut cpu = Setup::at(1).cpu(&[ERET], true);
    write_program(&mut cpu, TARGET, &bytes);
    cpu.sysregs.el1.elr = TARGET;
    cpu.sysregs.el1.spsr = A32;
    cpu.set_x(0, 0);
    let mut total = 0;
    while total < 100_000 {
        let (outcome, attempts) = cpu.step_system_accelerated(4096);
        outcome.unwrap();
        total += attempts;
    }
    let is_short = |cpu: &AArch64Cpu, left| cpu.jit_turn_is_short(left);
    for budget in [20, 33, 39, 100, 1010, 4096] {
        assert_eq!(cpu.pc, TARGET, "budget {budget}");
        let (outcome, attempts) = cpu.step_system_accelerated(budget);
        outcome.unwrap();
        let left = budget - attempts;
        assert!(left < 20 && attempts % 20 == 0, "{attempts} of {budget}");
        assert_eq!(is_short(&cpu, left), left != 0, "{left} of {budget}");
        assert!(!is_short(&cpu, 4096), "a new turn");
        total += attempts;
    }
    // A stay that has executed nothing uses its budget.
    for (budget, end) in [(12, 12), (8, 0)] {
        let (outcome, attempts) = cpu.step_system_accelerated(budget);
        outcome.unwrap();
        assert_eq!(attempts, budget);
        assert_eq!(cpu.pc, TARGET + 4 * end);
        total += attempts;
    }
    // The return from EL1 was the first instruction.
    assert_eq!(cpu.instruction_count(), total);
    assert_eq!(cpu.get_x(0), (total - 1) / 20 * 19);
}

#[test]
fn an_exception_return_leaves_the_stack_pointer_of_a_32_bit_program() {
    let kernel = [
        0xaa03_03ed, // mov x13, x3
        ERET,
    ];
    // R13 of the program is X13 of the kernel.
    let handler = [
        0x8b0d_0000, // add x0, x0, x13
        0x9100_41ad, // add x13, x13, #16
        0xd100_0694, // sub x20, x20, #1
        0xb400_0054, // cbz x20, .+8
        ERET,
    ];
    let a32 = [
        0xe08d_1001_u32, // add r1, sp, r1
        0xe28d_d004,     // add sp, sp, #4
        0xef00_0000,     // svc #0
        0xeaff_fffb,     // b .-12
    ];
    // add r1, sp; nop; add sp, #4; svc #0; b .-8
    let t32 = [0x4469_u16, 0xbf00, 0xb001, 0xdf00, 0xe7fa];
    let a32 = a32.map(u32::to_le_bytes).concat();
    let t32 = t32.map(u16::to_le_bytes).concat();
    for (spsr, program) in [(A32, &a32), (T32, &t32)] {
        let context = format!("SPSR = {spsr:#x}");
        let stop = VECTORS + FROM_LOWER + 4 * handler.len() as u64;
        let setup = Setup::at(1);
        let budgets = [2, 3, 5, 7, 11, 400];
        let cpu = compare_calls(&context, setup, &kernel, stop, &budgets, |cpu| {
            write_handler(cpu, FROM_LOWER, &handler);
            write_program(cpu, TARGET, program);
            cpu.sysregs.el1.elr = TARGET;
            cpu.sysregs.el1.spsr = spsr;
            cpu.set_x(0, 0);
            cpu.set_x(3, 0x5_0000_6000);
        });
        let last = 0x6000 + 20 * ROUNDS;
        assert_eq!(cpu.get_x(13), 0x5_0000_0000 | last, "{context}: R13");
        let sum: u64 = (0..ROUNDS).map(|round| 0x6000 + 20 * round).sum();
        assert_eq!(cpu.get_x(1), sum, "{context}: what the program has read");
        let stats = cpu.jit.stats.as_ref().unwrap();
        assert!(stats.level_changes > 0, "{context}: returns in native code");
    }
}
