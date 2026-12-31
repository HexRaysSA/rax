//! Loops that move addresses through several pages.
//!
//! Native code translates the addresses of such a loop once and uses the result
//! until an access can leave its page. These programs have accesses on some
//! paths only, steps of both signs, indices, tables, addresses that memory
//! replaces, and pages without permissions.

use super::programs::{BASES, compare_programs_with};
use super::*;
use crate::aarch64::jit::tests::walker::Random;

/// Counts the iterations of a loop.
const COUNT: u32 = 22;
const INDEX: u32 = 17;
const OFFSET: u32 = 16;
const STEPS: [i32; 14] = [0, 0, 1, -1, 2, 4, 4, -4, 8, 8, -8, 24, -40, 255];

fn base(random: &mut Random) -> u32 {
    BASES.start() + random.below(4) as u32
}

fn value(random: &mut Random) -> u32 {
    random.below(12) as u32
}

/// ADD or SUB of an immediate.
fn move_register(register: u32, step: i32) -> u32 {
    let operation = if step < 0 { 0xd100_0000 } else { 0x9100_0000 };
    operation | step.unsigned_abs() << 10 | register << 5 | register
}

/// A load or store at a constant distance from `base`.
fn access(random: &mut Random, base: u32) -> u32 {
    let load = random.below(2) as u32;
    let register = value(random);
    let pair = (register + 1) << 10 | register;
    let operands = base << 5 | register;
    let distance = random.below(160) as i32 - 64;
    let near = random.below(16) as u32;
    let scaled = ((distance / 8) as u32 & 0x7f) << 15;
    match random.below(15) {
        // LDR and STR of B, H and S registers.
        12 | 13 => {
            let size = random.below(3) as u32;
            0x3d00_0000 | size << 30 | load << 22 | near << 10 | operands
        }
        14 => structures(random, base),
        // LDR, LDRS and STR of all sizes, with a scaled and an unscaled offset.
        form @ 0..=5 => {
            let size = random.pick(&[0, 1, 2, 2, 3, 3, 3]);
            let operations = [4, 4, 3, 2][size as usize];
            let operation = random.below(operations) as u32;
            let word = size << 30 | operation << 22;
            // An address from memory rarely has steps.
            let from_memory = operation == 1 && size == 3 && random.below(40) == 0;
            let target = if from_memory { base } else { register };
            let word = word | base << 5 | target;
            if form < 5 {
                word | 0x3900_0000 | near << 10
            } else {
                word | 0x3800_0000 | (distance as u32 & 0x1ff) << 12
            }
        }
        // LDP and STP of W, X, S, D and Q registers.
        6 => 0x2900_0000 | load << 22 | scaled | base << 5 | pair,
        7 | 8 => 0xa900_0000 | load << 22 | scaled | base << 5 | pair,
        9 => {
            let size = random.below(3) as u32;
            0x2d00_0000 | size << 30 | load << 22 | scaled | base << 5 | pair
        }
        10 => 0xfd00_0000 | load << 22 | near << 10 | operands, // d register
        _ => 0x3d80_0000 | load << 22 | near << 10 | operands,  // q register
    }
}

/// LD1 to LD4 or ST1 to ST4 at `base`, which can move behind the access.
fn structures(random: &mut Random, base: u32) -> u32 {
    let transfer = random.pick(&[
        0x4c00_7000, // st1 {16b}
        0x0c00_7000, // st1 {8b}
        0x4c00_a000, // st1 {16b, 16b}
        0x4c00_2000, // st1 {16b, 16b, 16b, 16b}
        0x0c00_8000, // st2 {8b, 8b}
        0x4c00_0800, // st4 {4s, 4s, 4s, 4s}
        0x0d00_8000, // st1 {s}[0]
    ]);
    let load = random.below(2) as u32;
    // The size of the access, or the constant that X17 counts.
    let moves = random.pick(&[0, 0, 1 << 23 | 31 << 16, 1 << 23 | INDEX << 16]);
    transfer | load << 22 | moves | base << 5 | value(random)
}

/// A load or store with a register offset, `option` being UXTW, LSL or SXTW.
fn indexed(random: &mut Random, index: u32, option: u32) -> u32 {
    let size = random.pick(&[0, 1, 2, 2, 3, 3]);
    let load = random.below(2) as u32;
    let shift = random.below(2) as u32;
    let base = base(random);
    let register = value(random);
    let vector = u32::from(random.below(4) == 0);
    size << 30
        | 0x3820_0800
        | vector << 26
        | load << 22
        | index << 16
        | option << 13
        | shift << 12
        | base << 5
        | register
}

/// One or a few instructions of a loop body.
fn item(random: &mut Random, body: &mut Vec<u32>) {
    match random.below(22) {
        0..=7 => {
            let base = base(random);
            body.push(access(random, base));
        }
        // LDR and STR of an X register that move the address behind or in front
        // of the access.
        8 | 9 => {
            let step = random.pick(&STEPS) as u32 & 0x1ff;
            let form = random.pick(&[0xf800_0400, 0xf840_0400, 0xf840_0c00, 0x3840_0400]);
            body.push(form | step << 12 | base(random) << 5 | value(random));
        }
        10..=12 => {
            let option = random.pick(&[2, 3, 3, 6]);
            body.push(indexed(random, INDEX, option));
        }
        // An element of a table, which can lie in two pages.
        13..=15 => {
            let bits = random.pick(&[2, 4, 6, 7, 8, 8, 9]);
            // and w16, value, #(1 << bits) - 1
            body.push(0x1200_0000 | (bits - 1) << 10 | value(random) << 5 | OFFSET);
            body.push(indexed(random, OFFSET, 2));
        }
        // Accesses that not every iteration performs.
        16 | 17 => {
            let mut skipped = Vec::new();
            for _ in 0..1 + random.below(3) {
                let base = base(random);
                skipped.push(if random.below(6) == 0 {
                    move_register(base, random.pick(&STEPS))
                } else {
                    access(random, base)
                });
            }
            let distance = skipped.len() as u32 + 1;
            let bit = random.below(8) as u32;
            // tbz value, #bit, <behind>
            body.push(0x3600_0000 | bit << 19 | distance << 5 | value(random));
            body.append(&mut skipped);
        }
        // Operations that take registers and flags, and others.
        18 => {
            let operands = value(random) << 16 | value(random) << 5 | value(random);
            let operation = random.pick(&[
                0x8b00_0000, // add
                0xeb00_0000, // subs
                0xfa00_0000, // sbcs
                0x9ac0_0800, // udiv
                0x1e60_2800, // fadd of D registers
                0x1e60_1800, // fdiv of D registers
            ]);
            body.push(operation | operands);
        }
        // An address that goes through memory, with accesses before and after.
        20 | 21 => {
            let place = base(random) << 5 | (random.below(16) as u32) << 10;
            let replaced = base(random);
            body.push(0xf900_0000 | place | base(random)); // str <base>, [<object>]
            body.push(access(random, replaced));
            body.push(0xf940_0000 | place | replaced); // ldr <replaced>, [<object>]
            body.push(access(random, replaced));
        }
        _ => {
            let register = base(random);
            body.push(move_register(register, random.pick(&STEPS)));
        }
    }
}

/// A loop with up to 600 iterations and a random end.
fn add_loop(random: &mut Random, body: &mut Vec<u32>) {
    // mov x17, #index and mov x22, #count
    body.push(0xd280_0000 | (random.below(256) as u32) << 5 | INDEX);
    body.push(0xd280_0000 | (1 + random.below(600) as u32) << 5 | COUNT);
    let head = body.len();
    for _ in 0..1 + random.below(6) {
        item(random, body);
    }
    if random.below(12) == 0 {
        // LDADD, whose callback can take translations back.
        body.push(0xb820_0000 | value(random) << 16 | base(random) << 5 | value(random));
    }
    for register in BASES {
        if random.below(2) == 0 {
            body.push(move_register(register, random.pick(&STEPS)));
        }
    }
    body.push(move_register(INDEX, random.pick(&[1, 1, -1, 4])));
    let back = |body: &Vec<u32>| (head as u32).wrapping_sub(body.len() as u32) & 0x7_ffff;
    match random.below(4) {
        0 | 1 => {
            body.push(0xf100_0400 | COUNT << 5 | COUNT); // subs x22, x22, #1
            body.push(0x5400_0001 | back(body) << 5); // b.ne <head>
        }
        2 => {
            body.push(0xd100_0400 | COUNT << 5 | COUNT); // sub x22, x22, #1
            body.push(0xb500_0000 | back(body) << 5 | COUNT); // cbnz x22, <head>
        }
        _ => {
            body.push(0xd100_0400 | COUNT << 5 | COUNT);
            body.push(0xb400_0040 | COUNT); // cbz x22, .+8
            body.push(0x1400_0000 | back(body) | 0x3f8_0000); // b <head>
        }
    }
}

/// The lists of a kernel: the loop takes the address of the next element from an
/// object that stays where it is, and stores through the address before and after.
#[test]
fn an_address_from_the_page_of_a_loop_is_another_one() {
    const STORE_X12_X11: u32 = 0xf900_016c; // str x12, [x11]
    const STORE_X10_X11: u32 = 0xf900_016a; // str x10, [x11]
    const LOAD_X11_X20_80: u32 = 0xf940_2a8b; // ldr x11, [x20, #80]
    const ADD_X10_1: u32 = 0x9100_054a; // add x10, x10, #1
    const SUBS_X22_1: u32 = 0xf100_06d6; // subs x22, x22, #1
    const LOOP: u32 = 0x5400_0001 | (0x7_ffff - 5) << 5; // b.ne .-24
    for (load, name) in [
        (0xf940_268b, "ldr x11, [x20, #72]"),
        (0xa944_b68b, "ldp x11, x13, [x20, #72]"),
    ] {
        let program = [
            STORE_X12_X11,
            load,
            STORE_X10_X11,
            LOAD_X11_X20_80,
            ADD_X10_1,
            SUBS_X22_1,
            LOOP,
        ];
        let elements = [0x100, 0x200, 0x300].map(|offset| OTHER_DATA + offset);
        let cpu = compare(name, Setup::at(1), &program, |cpu| {
            cpu.set_x(10, 0);
            cpu.set_x(11, elements[2]);
            cpu.set_x(12, 0x1234);
            cpu.set_x(20, USER_DATA);
            cpu.set_x(22, 100);
            for (address, element) in [(72, elements[0]), (80, elements[1])] {
                let address = PHYSICAL + USER_DATA + address;
                cpu.memory.write_u64(address, element).unwrap();
            }
        });
        assert!(!took_exception(&cpu), "{name}: exception");
        let stored = elements.map(|element| cpu.memory.read_u64(PHYSICAL + element).unwrap());
        assert_eq!(stored, [99, 0x1234, 0x1234], "{name}");
    }
}

#[test]
fn loops_over_pages_match_the_interpreter() {
    let change = |random: &mut Random, body: &mut Vec<u32>| {
        body.clear();
        for _ in 0..1 + random.below(3) {
            add_loop(random, body);
        }
    };
    compare_programs_with(Setup::at(1).sctlr, |_| {}, change);
}
