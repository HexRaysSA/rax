//! Tests of conditional instructions in native code.
//!
//! The programs consist of comparisons and short rows of conditional instructions
//! with one condition or two opposite ones. A few registers, some of which
//! have no host register on x86-64, are all operands and destinations. Some of
//! the instructions are accesses, which can fault.

use super::differential::{Random, check, profiles, start};
use super::env::{CODE, RAM_BASE, READ_ONLY};

const SELF: u32 = 0xeaff_fffe; // b .

/// The base of all accesses.
const BASE: u32 = 10;

fn register(random: &mut Random) -> u32 {
    random.pick(&[0, 1, 2, 8, 9])
}

/// The second operand of a data-processing instruction, with its I bit.
fn operand(random: &mut Random) -> u32 {
    let rm = register(random);
    match random.below(8) {
        // Constants that a select can make itself, and others.
        0 | 1 => 0x0200_0000 | random.below(2),
        2 => 0x0200_0000 | random.below(0x1000),
        // A register shifted by a constant or by another register.
        3 => rm | random.below(32) << 7 | random.below(4) << 5,
        4 => rm | register(random) << 8 | random.below(4) << 5 | 0x10,
        5 => rm | random.below(4) << 7,
        _ => rm,
    }
}

/// An instruction that sets the flags.
fn comparison(random: &mut Random) -> u32 {
    let sources = register(random) << 16 | operand(random);
    if random.one_in(3) {
        // Any operation with flags and a result, but none of the comparisons.
        let opcode = random.pick(&[0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15]);
        return opcode << 21 | 1 << 20 | register(random) << 12 | sources;
    }
    random.pick(&[8, 9, 10, 10, 10, 11]) << 21 | 1 << 20 | sources
}

/// An instruction that leaves the flags alone.
fn operation(random: &mut Random) -> u32 {
    let rd = register(random);
    if random.one_in(10) {
        // ldr or str rd, [r10, #offset]
        return 0x0580_0000 | random.below(2) << 20 | BASE << 16 | rd << 12 | random.below(64) << 2;
    }
    let opcode = match random.below(3) {
        0 => random.pick(&[13, 15]),
        1 => random.pick(&[2, 3, 4]),
        _ => random.pick(&[0, 1, 5, 6, 7, 12, 14]),
    };
    opcode << 21 | register(random) << 16 | rd << 12 | operand(random)
}

/// A comparison and a row of conditional instructions.
fn row(random: &mut Random) -> Vec<u32> {
    let condition = random.below(14);
    let mut code = vec![0xe000_0000 | comparison(random)];
    for _ in 0..1 + random.below(4) {
        let condition = condition ^ random.below(4) / 2;
        let word = if random.one_in(12) {
            comparison(random)
        } else {
            operation(random)
        };
        code.push(condition << 28 | word);
    }
    code
}

#[test]
fn rows_of_conditional_instructions_match_the_interpreter() {
    const SEED: u64 = 0xa32_5e1e;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut native = 0;
    for case in 0..20_000 {
        let profile = random.pick(&profiles()[..4]);
        let mut env = start(profile, &mut random);
        for register in [0, 1, 2, 8, 9] {
            if random.one_in(2) {
                let simple = [0, 1, 2, 31, 32, 33, u32::MAX, 1 << 31];
                env.cpu.regs[register] = random.pick(&simple);
            }
        }
        env.cpu.regs[BASE as usize] = match random.below(8) {
            // The first accesses are in the RAM below the page.
            0 => READ_ONLY - random.below(8) * 4,
            1 => 0xffff_0000,
            _ => RAM_BASE + 0x2000,
        };
        let mut code = Vec::new();
        for _ in 0..1 + random.below(5) {
            code.extend(row(&mut random));
        }
        code.push(SELF);
        env.load_words(CODE, &code);
        // Without the budget for a block, none of it runs natively.
        let count = code.len() as u32;
        let budget = if random.one_in(8) {
            1 + random.below(count)
        } else {
            count + random.below(3)
        };
        let stats = check(&env, budget, &|| {
            format!(
                "case {case}: {:?} budget {budget} {code:#010x?}",
                profile.isa
            )
        });
        native += stats.native_instructions;
    }
    println!("{native} instructions ran natively");
    assert!(native > 100_000, "{native}");
}
