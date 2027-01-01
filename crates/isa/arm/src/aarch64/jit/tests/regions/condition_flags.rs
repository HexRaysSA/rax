//! Comparisons whose NZCV has uses far away, or only where a region ends.
//!
//! Native code for x86-64 hosts leaves out many stores of NZCV and repeats the
//! comparison in the code of an exit. These programs compare registers that other
//! instructions change afterwards, by constants and in other ways, and they have
//! accesses that fault, conditional comparisons, loops with different flags on entry
//! and after an iteration, and budgets that end between any two instructions.

use super::programs::{BASES, compare_programs_with};
use super::*;
use crate::aarch64::jit::tests::walker::Random;

/// Counts the iterations of a loop.
const COUNT: u32 = 22;
/// Rises up to the value of `LIMIT`.
const INDEX: u32 = 17;
const LIMIT: u32 = 16;
const ZERO: u32 = 31;
/// X0 to X5 take part in comparisons.
const VALUES: u64 = 6;
/// Set for operations on X registers.
const WIDE: u32 = 1 << 31;

fn value(random: &mut Random) -> u32 {
    random.below(VALUES) as u32
}

fn base(random: &mut Random) -> u32 {
    BASES.start() + random.below(4) as u32
}

/// A register to compare: a value, an address, a part of a loop end, or XZR.
fn operand(random: &mut Random) -> u32 {
    match random.below(12) {
        0..=6 => value(random),
        7 | 8 => base(random),
        9 => INDEX,
        10 => random.pick(&[LIMIT, COUNT]),
        _ => ZERO,
    }
}

fn condition(random: &mut Random) -> u32 {
    random.below(14) as u32
}

fn width(random: &mut Random) -> u32 {
    random.pick(&[0, WIDE, WIDE])
}

/// ADD or SUB of an immediate, without an effect on NZCV.
fn move_register(random: &mut Random, register: u32, amount: u32) -> u32 {
    let operation = random.pick(&[0x9100_0000, 0xd100_0000, 0x9100_0000, 0x1100_0000]);
    let is_address = BASES.contains(&register);
    let operation = if is_address {
        operation | WIDE
    } else {
        operation
    };
    operation | amount << 10 | register << 5 | register
}

/// An instruction that sets NZCV.
fn comparison(random: &mut Random) -> u32 {
    let (first, second) = (operand(random), operand(random));
    // Most results are not needed. The others can replace an operand.
    let result = match random.below(6) {
        0 | 1 => value(random),
        2 if first < VALUES as u32 => first,
        _ => ZERO,
    };
    let operands = width(random) | first << 5 | result;
    let registers = operands | second << 16;
    let constant = random.pick(&[0, 1, 1, 2, 7, 16, 0xff, 0xfff]);
    let shifted = (random.below(3) as u32) << 22 | (random.below(8) as u32) << 10;
    match random.below(18) {
        // SUBS and ADDS, with SP instead of XZR as the first operand of a constant.
        0..=4 => 0x7100_0000 | constant << 10 | (random.below(8) / 7) as u32 * (1 << 22) | operands,
        5 => 0x3100_0000 | constant << 10 | operands,
        6..=8 => 0x6b00_0000 | registers,
        9 => 0x2b00_0000 | registers,
        10 => random.pick(&[0x6b00_0000, 0x2b00_0000]) | shifted | registers,
        // subs result, first, second, sxtw or uxtb
        11 => 0x6b20_0000 | random.pick(&[0b110, 0b000]) << 13 | registers,
        // ANDS and BICS.
        12 | 13 => 0x6a00_0000 | registers,
        14 => 0x6a20_0000 | shifted | registers,
        15 => 0x7200_0000 | (random.below(8) as u32) << 10 | operands,
        // ADCS and SBCS, which depend on the flags before.
        16 => random.pick(&[0x3a00_0000, 0x7a00_0000]) | registers,
        // fcmp s, s and fcmp d, d
        _ => {
            let vectors = (random.below(4) as u32) << 16 | (random.below(4) as u32) << 5;
            random.pick(&[0x1e20_2000, 0x1e60_2000]) | vectors
        }
    }
}

/// CCMP, CCMN or FCCMP.
fn conditional_comparison(random: &mut Random) -> u32 {
    let otherwise = random.below(16) as u32;
    let fields = condition(random) << 12 | otherwise;
    if random.below(8) == 0 {
        let vectors = (random.below(4) as u32) << 16 | (random.below(4) as u32) << 5;
        return random.pick(&[0x1e20_0400, 0x1e60_0400]) | vectors | fields;
    }
    let operation = random.pick(&[0x7a40_0000, 0x7a40_0000, 0x3a40_0000]);
    let second = match random.below(2) {
        0 => 1 << 11 | (random.pick(&[0, 1, 4, 31])) << 16,
        _ => operand(random) << 16,
    };
    operation | width(random) | second | operand(random) << 5 | fields
}

/// An instruction that reads NZCV.
fn use_of_flags(random: &mut Random) -> u32 {
    let registers = operand(random) << 16 | operand(random) << 5 | value(random);
    let select = random.pick(&[
        0x1a80_0000, // csel
        0x1a80_0400, // csinc
        0x5a80_0000, // csinv
        0x5a80_0400, // csneg
    ]);
    match random.below(12) {
        0 => 0x1a00_0000 | width(random) | registers, // adc
        1 => 0xd53b_4200 | value(random),             // mrs value, nzcv
        2 => 0xd51b_4200 | value(random),             // msr nzcv, value
        3 => 0x1e60_0c00 | condition(random) << 12 | 1 << 16 | 2 << 5, // fcsel d0, d2, d1
        _ => select | width(random) | condition(random) << 12 | registers,
    }
}

/// A load or store, which faults where an address is at the end of its pages.
fn access(random: &mut Random) -> u32 {
    let (base, register) = (base(random), value(random));
    let operands = base << 5 | register;
    let pair = base << 5 | 9 << 10 | register;
    let near = (random.below(16) as u32) << 10;
    match random.below(12) {
        0..=3 => 0xf940_0000 | near | operands, // ldr x
        4 | 5 => 0xb940_0000 | near | operands, // ldr w
        6 => 0x3940_0000 | near | operands,     // ldrb
        7 => 0xf900_0000 | near | operands,     // str x
        // LDR, LDP and STR that move the address, which is the operand of comparisons.
        8 => 0xf840_0400 | (random.below(128) as u32) << 12 | operands,
        9 => 0xa8c0_0000 | (random.below(16) as u32) << 15 | pair,
        10 => 0xf800_0c00 | 0x1f8 << 12 | operands, // str x, [base, #-8]!
        // An address that is a value, which seldom is one.
        _ => 0xf940_0000 | value(random) << 5 | register,
    }
}

/// A branch over the next instructions.
fn branch(random: &mut Random) -> u32 {
    let distance = (2 + random.below(4) as u32) << 5;
    match random.below(8) {
        0..=5 => 0x5400_0000 | distance | condition(random),
        // cbz and cbnz of a value
        _ => random.pick(&[0xb400_0000, 0x3500_0000]) | distance | value(random),
    }
}

fn item(random: &mut Random, body: &mut Vec<u32>) {
    let word = match random.below(20) {
        0..=3 => comparison(random),
        4 | 5 => conditional_comparison(random),
        6..=8 => use_of_flags(random),
        9 | 10 => branch(random),
        11..=14 => access(random),
        // The flags differ with the distance of an operand only if the values are close.
        15..=17 => {
            let registers = [value(random), value(random), base(random)];
            let register = random.pick(&registers);
            let amount = random.pick(&[1, 1, 2, 3, 8, 63]);
            move_register(random, register, amount)
        }
        18 => small_value(random),
        _ => 0xaa00_03e0 | operand(random) << 16 | value(random), // mov value, operand
    };
    body.push(word);
}

/// mov value, #0 to #3
fn small_value(random: &mut Random) -> u32 {
    0xd280_0000 | (random.below(4) as u32) << 5 | value(random)
}

/// A loop that ends with a comparison of a counter, sometimes early.
fn add_loop(random: &mut Random, body: &mut Vec<u32>) {
    let count = 1 + random.below(120) as u32;
    for (register, value) in [(COUNT, count), (INDEX, 0), (LIMIT, count)] {
        body.push(0xd280_0000 | value << 5 | register); // mov register, #value
    }
    for _ in 0..random.below(4) {
        body.push(small_value(random));
    }
    if random.below(2) == 0 {
        body.push(comparison(random));
    }
    let head = body.len();
    for _ in 0..random.below(7) {
        item(random, body);
    }
    let back = |body: &Vec<u32>| ((head as u32).wrapping_sub(body.len() as u32) & 0x7_ffff) << 5;
    let count_down = 0xd100_0400 | COUNT << 5 | COUNT; // sub x22, x22, #1
    let count_up = 0x9100_0400 | INDEX << 5 | INDEX; // add x17, x17, #1
    match random.below(6) {
        0 | 1 => {
            body.push(count_down | 1 << 29); // subs
            body.push(0x5400_0001 | back(body)); // b.ne <head>
        }
        2 => {
            let compare = 0xeb00_001f | LIMIT << 16 | INDEX << 5; // cmp x17, x16
            body.extend([count_up, compare]);
            let less = random.pick(&[0b0001, 0b0011, 0b1011, 0b0100]); // ne, lo, lt, mi
            body.push(0x5400_0000 | less | back(body));
        }
        // The comparison is in front of the change of its operand.
        3 => {
            body.extend([0xf100_041f | COUNT << 5, count_down]); // cmp x22, #1
            body.push(0x5400_0008 | back(body)); // b.hi <head>
        }
        // The loop also ends when a value is equal to another one.
        4 => {
            let last = 0xfa40_1004 | LIMIT << 16 | INDEX << 5; // ccmp x17, x16, #4, ne
            body.extend([count_up, comparison(random), last]);
            body.push(0x5400_0001 | back(body));
        }
        _ => {
            body.push(count_down);
            body.push(0xb500_0000 | back(body) | COUNT); // cbnz x22, <head>
        }
    }
}

/// Loops with other instructions between them.
fn flag_programs(random: &mut Random, body: &mut Vec<u32>) {
    body.clear();
    for _ in 0..1 + random.below(3) {
        for _ in 0..random.below(8) {
            item(random, body);
        }
        add_loop(random, body);
    }
}

#[test]
fn programs_that_compare_and_branch_match_the_interpreter() {
    compare_programs_with(Setup::at(1).sctlr, |_| {}, flag_programs);
}

/// Let X28 point to the first of `count` elements. The load behind the last one faults.
fn place_elements(cpu: &mut AArch64Cpu, is_list: bool, count: u64) {
    if !is_list {
        cpu.set_x(28, MAPPED_END - 0x100 * count);
        return;
    }
    cpu.set_x(28, OTHER_DATA);
    for index in 0..count {
        let element = OTHER_DATA + 16 * index;
        let is_last = index + 1 == count;
        let next = if is_last { UNMAPPED } else { element + 16 };
        cpu.memory.write_u64(PHYSICAL + element, next).unwrap();
    }
}

/// Comparisons in front of a loop and at its end lead to a load that faults in one of the
/// iterations. The loop has changed their operands before. It walks through a list, or
/// through pages of which native code translates each only once.
#[test]
fn a_loop_leaves_with_the_flags_from_the_way_that_led_to_its_head() {
    const CMP_X1_4: u32 = 0xf100_103f;
    const CMP_X1_X2: u32 = 0xeb02_003f;
    const CCMP_X1_X4_0_NE: u32 = 0xfa44_1020;
    const ADD_X1_3: u32 = 0x9100_0c21;
    const ADD_X5_3: u32 = 0x9100_0ca5;
    const MOV_X1_X5: u32 = 0xaa05_03e1;
    const SUBS_X7_X7_X6: u32 = 0xeb06_00e7;
    const LIST: &[u32] = &[0xf940_039c]; // ldr x28, [x28]
    const ARRAY: &[u32] = &[0xf940_0383, 0x9104_039c]; // ldr x3, [x28]; add x28, x28, #0x100

    // The instruction in front of a loop, and those around its access.
    let loops: [(u32, u32, &[u32]); 4] = [
        (CMP_X1_4, ADD_X1_3, &[CMP_X1_X2]),
        (CMP_X1_4, ADD_X1_3, &[CMP_X1_X2, CCMP_X1_X4_0_NE]),
        (CMP_X1_4, ADD_X1_3, &[SUBS_X7_X7_X6]),
        (CMP_X1_X2, MOV_X1_X5, &[ADD_X5_3, CMP_X1_X2]),
    ];
    // Most of the values pass each other without being equal, so that NZCV changes while
    // the loop runs.
    let mut values = Vec::new();
    for (start, last) in (2..=4).flat_map(|start| (4..=18).map(move |last| (start, last))) {
        for (count, other) in (1..=6).flat_map(|count| [(count, 6), (count, 99)]) {
            values.push((start, last, other, count));
        }
    }
    for (number, (before, first, end)) in loops.into_iter().enumerate() {
        for (accesses, name) in [(LIST, "list"), (ARRAY, "array")] {
            let mut program = vec![before, first];
            program.extend([accesses, end].concat());
            let distance = program.len() as u32 - 1;
            program.push(0x5400_0001 | (distance.wrapping_neg() & 0x7_ffff) << 5); // b.ne
            for &(start, last, other, count) in &values {
                let context = format!(
                    "loop {number}, {name} of {count}, x1 = {start}, x2 = {last}, x4 = {other}"
                );
                compare(&context, Setup::at(1), &program, |cpu| {
                    let compared = [(1, start), (2, last), (4, other), (5, start)];
                    for (register, value) in compared.into_iter().chain([(6, 3), (7, last)]) {
                        cpu.set_x(register, value);
                    }
                    place_elements(cpu, accesses == LIST, count);
                });
            }
        }
    }
}

/// The operands of the comparison move before each place where the region can end.
#[test]
fn an_exit_finds_the_flags_of_a_comparison_whose_operands_have_moved() {
    const CMP_X1_X2: u32 = 0xeb02_003f;
    const CMN_X1_5: u32 = 0xb100_143f;
    const ADDS_W1_W1_0XFFF: u32 = 0x313f_fc21;
    const ADD_X1_8: u32 = 0x9100_2021;
    const SUB_X2_3: u32 = 0xd100_0c42;
    const LDR_X3_X29: u32 = 0xf940_03a3;
    const LDR_X3_X1_16: u32 = 0xf841_0423; // ldr x3, [x1], #16
    for (compare_word, name) in [
        (CMP_X1_X2, "cmp x1, x2"),
        (CMN_X1_5, "cmn x1, #5"),
        (ADDS_W1_W1_0XFFF, "adds w1, w1, #0xfff"),
    ] {
        for (first, second) in [
            (USER_DATA, USER_DATA),
            (USER_DATA, USER_DATA + 1),
            (USER_DATA + 1, USER_DATA),
        ] {
            // The last load faults.
            let program = [
                compare_word,
                ADD_X1_8,
                SUB_X2_3,
                LDR_X3_X1_16,
                LDR_X3_X29,
                0xf940_0383, // ldr x3, [x28]
            ];
            let cpu = compare(name, Setup::at(1), &program, |cpu| {
                cpu.set_x(1, first);
                cpu.set_x(2, second);
                cpu.set_x(29, OTHER_DATA);
                cpu.set_x(28, UNMAPPED);
            });
            assert!(took_exception(&cpu), "{name}: no exception");
        }
    }
}
