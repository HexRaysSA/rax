//! Tests of loads that expect the distance between guest and host addresses.
//!
//! The programs search through linked objects: they load pointers and keys, and
//! branches depend on them. The objects lie in several pages, whose host memory is
//! in order in some cases and without order in others, and some of the pointers
//! lead to a page without memory.

use super::differential::{Random, profiles, start};
use super::env::{CODE, RAM_BASE, RAM_SIZE};
use super::sessions::Session;

/// Registers with addresses of objects. LDRD loads R4 and R5 or R6 and R7.
const POINTERS: [u32; 5] = [4, 5, 6, 7, 8];
/// Registers with keys.
const KEYS: [u32; 4] = [0, 1, 2, 3];
/// Has the offset of the first key.
const KEY_OFFSET: u32 = 9;

const OBJECTS: u32 = RAM_BASE + 0x1000;
const OBJECT_SIZE: u32 = 32;
const OBJECT_COUNT: u32 = 5 * 0x1000 / OBJECT_SIZE;

/// The address of an object. A few are not in RAM.
fn object(random: &mut Random) -> u32 {
    if random.one_in(2_000) {
        RAM_BASE + RAM_SIZE
    } else {
        OBJECTS + random.below(OBJECT_COUNT) * OBJECT_SIZE
    }
}

/// The words of an object: two pointers, four keys and two more pointers.
fn object_words(random: &mut Random) -> [u32; 8] {
    std::array::from_fn(|index| match index {
        2..6 => random.below(16),
        _ => object(random),
    })
}

/// A load of pointers or keys, or another instruction, under `condition`.
fn instruction(random: &mut Random, condition: u32) -> Vec<u32> {
    let base = random.pick(&POINTERS) << 16;
    let pointer = random.pick(&POINTERS) << 12;
    let key = random.pick(&KEYS) << 12;
    let words = match random.below(12) {
        // ldr pointer, [base, #0 or #4]
        0..3 => vec![0x0590_0000 | base | pointer | random.below(2) << 2],
        // ldr key, [base, #8 to #20]
        3 | 4 => vec![0x0590_0000 | base | key | 8 + 4 * random.below(4)],
        // ldrb key, [base, #8 to #11] or ldrh key, [base, #8]
        5 if random.one_in(2) => vec![0x05d0_0008 | base | key | random.below(4)],
        5 => vec![0x01d0_00b8 | base | key],
        // ldr key, [base, r9]
        6 => vec![0x0790_0000 | base | key | KEY_OFFSET],
        // ldrd r4 or r6, [base]
        7 => vec![0x01c0_00d0 | base | random.pick(&[4, 6]) << 12],
        // ldm base, {r4, r5}
        8 => vec![0x0890_0030 | base],
        // ldr key, [base, #8]!; sub base, base, #8
        9 => vec![0x05b0_0008 | base | key, 0x0240_0008 | base | base >> 4],
        // str key, [base, #12]
        10 => vec![0x0580_000c | base | key],
        // add key, key, #1
        _ => vec![0x0280_0001 | key << 4 | key],
    };
    words.iter().map(|word| condition << 28 | word).collect()
}

/// A loop of searches. Comparisons of keys and pointers lead over some of the
/// instructions.
fn program(random: &mut Random) -> Vec<u32> {
    let mut code = Vec::new();
    for _ in 0..2 + random.below(4) {
        for _ in 0..1 + random.below(4) {
            code.extend(instruction(random, 14));
        }
        let register = |random: &mut Random| {
            let registers: &[u32] = if random.one_in(3) { &POINTERS } else { &KEYS };
            random.pick(registers)
        };
        let (one, other) = (register(random), register(random));
        code.push(0xe150_0000 | one << 16 | other); // cmp one, other
        let condition = random.below(14);
        if random.one_in(4) {
            code.extend(instruction(random, condition));
            continue;
        }
        let skipped: Vec<u32> = (0..1 + random.below(3))
            .flat_map(|_| instruction(random, 14))
            .collect();
        let offset = skipped.len() as u32 - 1;
        code.push(condition << 28 | 0x0a00_0000 | offset);
        code.extend(skipped);
    }
    let offset = (code.len() as u32 + 2).wrapping_neg() & 0x00ff_ffff;
    code.push(0xea00_0000 | offset);
    code
}

#[test]
fn searches_through_objects_match_the_interpreter() {
    const SEED: u64 = 0xa32_d157;
    const CASES: u32 = 1_500;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut native, mut changes) = (0, 0);
    for case in 0..CASES {
        let profile = random.pick(&profiles()[..4]);
        let mut env = start(profile, &mut random);
        env.cpu.cpsr.e = false;
        for index in 0..OBJECT_COUNT {
            let words = object_words(&mut random);
            env.load_words(OBJECTS + index * OBJECT_SIZE, &words);
        }
        for pointer in POINTERS {
            env.cpu.regs[pointer as usize] = object(&mut random);
        }
        env.cpu.regs[KEY_OFFSET as usize] = 8;
        let code = program(&mut random);
        env.load_words(CODE, &code);
        let mut session = Session::new(env);
        // Only loads that look into the table expect a distance.
        if random.one_in(2) {
            let code = CODE..CODE + 4 * code.len() as u32;
            session.jit.scatter(code.step_by(4));
        }
        for slice in 0..6 {
            let budget = 1 + random.below(600);
            let before = session.jit.distances();
            session.run(budget, &|| {
                format!(
                    "case {case}, slice {slice} of {budget} on {:?}: {code:#010x?}",
                    profile.isa
                )
            });
            changes += u32::from(session.jit.distances() != before);
        }
        native += session.jit.stats().native_instructions;
    }
    println!("{native} instructions ran natively, and {changes} slices changed a distance");
    assert!(native > 1_000_000, "{native}");
    // On x86-64 hosts no load expects a distance.
    let least = if cfg!(target_arch = "aarch64") {
        CASES
    } else {
        0
    };
    assert!(changes >= least, "{changes}");
}
