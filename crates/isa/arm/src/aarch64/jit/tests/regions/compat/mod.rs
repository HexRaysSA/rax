//! Programs in AArch32 state at EL0 below a kernel at EL1 in AArch64 state, compared
//! with the interpreter.

use super::exceptions::{ERET, ROUNDS, compare_calls, write_handler};
use super::*;
use rax_model_arm::aarch64::control::vector_offsets;

/// `SPSR_EL1` of a program in A32 state.
const A32: u64 = 0x10;
/// `SPSR_EL1` of a program in T32 state.
const T32: u64 = 0x30;
/// Handler of synchronous exceptions from AArch32 state.
const FROM_LOWER: u64 = vector_offsets::LOWER_EL_A32_SYNC;

fn write_program(cpu: &mut AArch64Cpu, address: u64, bytes: &[u8]) {
    cpu.memory.write(PHYSICAL + address, bytes).unwrap();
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
