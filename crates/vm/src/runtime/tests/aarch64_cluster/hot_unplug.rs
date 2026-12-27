//! CPUs that a guest turns off and on again with PSCI while the other CPUs stay
//! in native loops. The loop of a CPU changes while the CPU is off, and writes a
//! number that is part of its own code, so that code from before a change shows.
//!
//! Instruction words were produced with LLVM's assembler.
use super::*;
use vm_memory::Bytes;

const CPUS: u64 = 4;
const ROUNDS: u32 = 30;
/// The number in the loop of each CPU, the number that stops each CPU, and the
/// iterations of each loop, as 32-bit values.
const NUMBERS: u64 = 0x4009_0000;
const COUNTERS: u64 = NUMBERS + 0x40;
/// Written by a CPU that continues behind CPU_OFF.
const RETURNED: u64 = NUMBERS - 4;

/// The program of CPU 0. It ends the VM with SYSTEM_OFF, and writes the number of
/// the round that would follow to `NUMBERS` if every request was answered.
const CONTROL: [u32; 53] = [
    0xd2a8_0129, // mov x9, #NUMBERS
    0xd2a8_010d, // mov x13, #CODE
    0x5280_0033, // mov w19, #1
    // round:
    0x5280_0034, // mov w20, #1
    // cpu:
    0x52a8_0016, // mov w22, #0x40000000
    0x8b14_092a, // add x10, x9, x20, lsl #2
    0x5100_066b, // sub w11, w19, #1
    0xb900_214b, // str w11, [x10, #0x20]: stop the loop of the last round
    // off:
    0x7100_06d6, // subs w22, w22, #1
    0x5400_0500, // b.eq end
    0xd280_0080, // mov x0, #4
    0xf2b8_8000, // movk x0, #0xc400, lsl #16: AFFINITY_INFO64
    0xaa14_03e1, // mov x1, x20
    0xd280_0002, // mov x2, #0
    0xd400_0002, // hvc #0
    0xf100_041f, // cmp x0, #1: OFF
    0x54ff_ff01, // b.ne off
    0x8b14_31ac, // add x12, x13, x20, lsl #12
    0x52aa_500e, // mov w14, #0x52800000
    0x0b13_15ce, // add w14, w14, w19, lsl #5
    0x3200_01ce, // orr w14, w14, #1: mov w1, #round
    0x9100_518f, // add x15, x12, #0x14
    0xb900_01ee, // str w14, [x15]
    0xd50b_7b2f, // dc cvau, x15
    0xd503_3b9f, // dsb ish
    0xd50b_752f, // ic ivau, x15
    0xd503_3b9f, // dsb ish
    0xd280_0060, // mov x0, #3
    0xf2b8_8000, // movk x0, #0xc400, lsl #16: CPU_ON64
    0xaa0c_03e2, // mov x2, x12
    0xaa14_03e3, // mov x3, x20
    0xd400_0002, // hvc #0
    0xb500_0220, // cbnz x0, end
    // wait:
    0x7100_06d6, // subs w22, w22, #1
    0x5400_01e0, // b.eq end
    0xb940_0144, // ldr w4, [x10]
    0x6b13_009f, // cmp w4, w19
    0x54ff_ff81, // b.ne wait
    0xd503_39bf, // dmb ishld
    0xb940_4144, // ldr w4, [x10, #0x40]
    0x530e_7c84, // lsr w4, w4, #14
    0x34ff_ff04, // cbz w4, wait
    0x1100_0694, // add w20, w20, #1
    0x7100_129f, // cmp w20, #CPUS
    0x54ff_fb03, // b.lo cpu
    0x1100_0673, // add w19, w19, #1
    0x7100_7a7f, // cmp w19, #ROUNDS
    0x54ff_fa89, // b.ls round
    0xb900_0133, // str w19, [x9]
    // end:
    0xd280_0100, // mov x0, #8
    0xf2b0_8000, // movk x0, #0x8400, lsl #16: SYSTEM_OFF
    0xd400_0002, // hvc #0
    0x1400_0000, // b .
];

/// The program of the other CPUs, which start with their number in X0.
const LOOP: [u32; 18] = [
    0xd2a8_0129, // mov x9, #NUMBERS
    0x8b00_092a, // add x10, x9, x0, lsl #2
    0xb900_415f, // str wzr, [x10, #0x40]
    0xd503_3bbf, // dmb ish
    0xd503_201f, // nop
    // loop:
    0x5280_0001, // mov w1, #0: CPU 0 writes the number of the round
    0xb900_0141, // str w1, [x10]
    0xb940_4142, // ldr w2, [x10, #0x40]
    0x1100_0442, // add w2, w2, #1
    0xb900_4142, // str w2, [x10, #0x40]
    0xb940_2143, // ldr w3, [x10, #0x20]
    0x6b01_007f, // cmp w3, w1
    0x54ff_ff21, // b.ne loop
    0xd280_0040, // mov x0, #2
    0xf2b0_8000, // movk x0, #0x8400, lsl #16: CPU_OFF
    0xd400_0002, // hvc #0
    0xb81f_c121, // stur w1, [x9, #-4]: RETURNED
    0x1400_0000, // b .
];

/// Each CPU goes off when its loop is told to, comes back with the code of the
/// new round, and no request is lost while the others never leave their loops.
#[test]
fn a_cpu_is_unplugged_and_plugged_again_while_the_others_run() {
    let mut fixture = Fixture::new(CPUS as u8);
    write_words(&fixture.vm, CODE, &CONTROL);
    for cpu in 1..CPUS {
        write_words(&fixture.vm, CODE + 0x1000 * cpu, &LOOP);
    }
    fixture.vm.run().unwrap();
    let memory = fixture.vm.guest_mem.memory();
    let read = |address: u64| -> u32 { memory.read_obj(GuestAddress(address)).unwrap() };
    let numbers: Vec<u32> = (0..CPUS).map(|cpu| read(NUMBERS + 4 * cpu)).collect();
    let counters: Vec<u32> = (1..CPUS).map(|cpu| read(COUNTERS + 4 * cpu)).collect();
    assert_eq!(
        numbers,
        [ROUNDS + 1, ROUNDS, ROUNDS, ROUNDS],
        "iterations {counters:?}"
    );
    assert_eq!(read(RETURNED), 0, "a CPU continued behind CPU_OFF");
}

fn write_words(vm: &Vmm, address: u64, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    vm.guest_mem
        .memory()
        .write_slice(&bytes, GuestAddress(address))
        .unwrap();
}
