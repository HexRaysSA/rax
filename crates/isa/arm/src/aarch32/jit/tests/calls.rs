//! Tests of calls and returns in native code.
//!
//! The programs consist of a few functions that call each other and themselves.
//! They return in every way that programs use, some of them to another place than
//! the caller expects, and some go on in another function. The functions and
//! the places behind the calls share slots of the jump cache.
//!
//! In other programs, one function calls itself in a loop. On x86-64 hosts, the
//! registers of such a loop can have other places than those that the call and the
//! return leave them in, and the flags in front of the call can be missing in memory.

use super::differential::{Random, check, profiles, start};
use super::env::{CODE, RAM_BASE, TestEnv};
use super::flags::{self, Item, a32, access, comparison, operation, reader, t16, t32};
use super::page_loops::Set;
use super::placement::{count, return_from_function};

const FUNCTIONS: usize = 6;
/// Functions this far from each other have the same slot in the first part of the
/// jump cache and different ones in the second part.
const SPACING: u32 = 0x2004;
/// The most words of a function.
const LENGTH: usize = 40;

/// The register of the first function address in registers.
const POINTERS: u32 = 5;
/// The register with the lowest stack address for another call.
const LIMIT: u32 = 11;

fn address_of(function: usize) -> u32 {
    CODE + (function % 3) as u32 * SPACING + (function / 3) as u32 * 0x200
}

/// B or BL from `from` to `to`.
fn branch(link: bool, from: u32, to: u32) -> u32 {
    let offset = to.wrapping_sub(from + 8) as i32 >> 2;
    0x0a00_0000 | u32::from(link) << 24 | offset as u32 & 0x00ff_ffff
}

/// How a function keeps its return address.
#[derive(Clone, Copy)]
enum Frame {
    /// push {r4, lr}
    Pair,
    /// str lr, [sp, #-4]!
    Single,
    /// The function does not call others.
    Leaf,
}

fn condition(random: &mut Random) -> u32 {
    if random.one_in(3) {
        random.below(14) << 28
    } else {
        0xe000_0000
    }
}

/// The end of a function, which begins at the address `at`.
fn end(random: &mut Random, frame: Frame, at: u32) -> Vec<u32> {
    let tail = |at: u32, random: &mut Random| {
        let next = address_of(random.below(FUNCTIONS as u32) as usize);
        0xe000_0000 | branch(false, at, next)
    };
    let from_register = |random: &mut Random| match random.below(4) {
        0 => vec![0xe1a0_f00e], // mov pc, lr
        1 => {
            // add lr, lr, #4; bx lr
            vec![0xe28e_e004, 0xe12f_ff1e]
        }
        _ => vec![0xe12f_ff1e], // bx lr
    };
    match (frame, random.below(4)) {
        (Frame::Pair, 0) => {
            // pop {r4, lr}
            let mut code = vec![0xe8bd_4010];
            code.extend(from_register(random));
            code
        }
        (Frame::Pair, 1) => vec![0xe8bd_4010, tail(at + 4, random)],
        (Frame::Pair, _) => vec![0xe8bd_8010], // pop {r4, pc}
        (Frame::Single, 0) => {
            // ldr lr, [sp], #4
            let mut code = vec![0xe49d_e004];
            code.extend(from_register(random));
            code
        }
        (Frame::Single, 1) => vec![0xe49d_e004, tail(at + 4, random)],
        (Frame::Single, _) => vec![0xe49d_f004], // ldr pc, [sp], #4
        (Frame::Leaf, _) => from_register(random),
    }
}

/// The code of a function at `address`.
fn function(random: &mut Random, address: u32) -> Vec<u32> {
    let frame = random.pick(&[Frame::Pair, Frame::Pair, Frame::Single, Frame::Leaf]);
    let mut code = match frame {
        Frame::Leaf => Vec::new(),
        // cmp sp, r11; bxls lr
        _ => vec![0xe15d_0000 | LIMIT, 0x912f_ff1e],
    };
    match frame {
        Frame::Pair => code.push(0xe92d_4010),
        Frame::Single => code.push(0xe52d_e004),
        Frame::Leaf => {}
    }
    for _ in 0..1 + random.below(8) {
        let at = address + 4 * code.len() as u32;
        let next = address_of(random.below(FUNCTIONS as u32) as usize);
        match random.below(8) {
            0..3 if !matches!(frame, Frame::Leaf) => {
                code.push(condition(random) | branch(true, at, next));
            }
            // blx r5 to blx r8
            3 if !matches!(frame, Frame::Leaf) => {
                code.push(condition(random) | 0x012f_ff30 | POINTERS + random.below(4));
            }
            4 => code.push(0xe250_0001), // subs r0, r0, #1
            5 => code.push(0xe031_1000), // eors r1, r1, r0
            6 => code.push(0xe082_2004 | random.below(8) << 7), // add r2, r2, r4, lsl #n
            _ => code.push(condition(random) | 0x0280_4003), // add r4, r0, #3
        }
    }
    let at = address + 4 * code.len() as u32;
    code.extend(end(random, frame, at));
    assert!(code.len() <= LENGTH);
    code
}

#[test]
fn functions_that_call_each_other_match_the_interpreter() {
    const SEED: u64 = 0xa32_ca11;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut native, mut finds) = (0, 0);
    for case in 0..2_000 {
        let profile = random.pick(&profiles()[..4]);
        let mut env = start(profile, &mut random);
        let mut listing = Vec::new();
        for index in 0..FUNCTIONS {
            let address = address_of(index);
            let code = function(&mut random, address);
            env.load_words(address, &code);
            listing.push((address, code));
        }
        // The program: bl to each function; b back
        let start = CODE + 0x400;
        let mut code: Vec<u32> = (0..FUNCTIONS)
            .map(|index| {
                let at = start + 4 * index as u32;
                0xe000_0000 | branch(true, at, address_of(index))
            })
            .collect();
        code.push(0xe000_0000 | branch(false, start + 4 * FUNCTIONS as u32, start));
        env.load_words(start, &code);
        env.cpu.regs[15] = start;
        for pointer in POINTERS..POINTERS + 4 {
            let function = random.below(FUNCTIONS as u32) as usize;
            env.cpu.regs[pointer as usize] = address_of(function);
        }
        let stack = RAM_BASE + 0x7000 - 0x100 * random.below(4);
        env.cpu.regs[13] = stack;
        env.cpu.regs[LIMIT as usize] = stack - 8 * random.below(12);
        let budget = 1 + random.below(1_500);
        let stats = check(&env, budget, &|| {
            format!(
                "case {case}: {:?} budget {budget} {listing:#010x?}",
                profile.isa
            )
        });
        native += stats.native_instructions;
        finds += stats.finds;
    }
    println!("{native} instructions ran natively, {finds} targets came from the runtime");
    assert!(native > 1_000_000, "{native}");
    assert!(finds < native / 20, "{finds}");
}

/// The counters of the loops in the recursive function and in its caller.
const INNER: u32 = 4;
const OUTER: u32 = 5;
/// The register with the number of further calls of a recursive function in itself.
const DEPTH: u32 = 6;
/// The counter of a loop that starts directly behind a call.
const BEHIND_CALL: u32 = 7;

/// A few instructions that use R8 and R9 more often than most others and that set or read
/// flags.
fn work(random: &mut Random, set: Set) -> impl Iterator<Item = Item> {
    (0..1 + random.below(4)).map(move |_| {
        Item::Code(match random.below(8) {
            0 | 1 => comparison(random, set),
            2 | 3 => {
                let has_flags = random.one_in(2);
                operation(random, set, has_flags)
            }
            4 => access(random, set),
            _ => reader(random, set),
        })
    })
}

/// A loop that calls the function at the item `function`, in some programs only in those
/// rounds in which a condition does not hold. Some functions return to another loop in it.
fn loop_with_call(
    (random, set): (&mut Random, Set),
    (counter, function): (u32, usize),
    items: &mut Vec<Item>,
) {
    items.push(count(set, counter, 1 + random.below(3), false));
    let start = items.len();
    items.extend(work(random, set));
    let returns_to_loop = random.one_in(3);
    if returns_to_loop {
        items.push(count(set, BEHIND_CALL, 1 + random.below(3), false));
    }
    if random.one_in(2) {
        items.push(Item::Branch {
            condition: random.below(14),
            target: items.len() + 2,
        });
    }
    items.push(Item::Call { target: function });
    let behind_call = items.len();
    items.extend(work(random, set));
    if returns_to_loop {
        // The function can leave zero or less in the counter.
        items.push(count(set, BEHIND_CALL, 1, true));
        items.push(Item::Branch {
            condition: 0b1100,
            target: behind_call,
        });
        items.extend(work(random, set));
    }
    items.push(count(set, counter, 1, true));
    items.push(Item::Branch {
        condition: 0b0001,
        target: start,
    });
}

/// A function that calls itself, and a loop that calls it.
fn recursive_program(random: &mut Random, set: Set) -> Vec<Item> {
    const FUNCTION: usize = 1;
    let [push, pop, pop_to_link, leave] = match set {
        Set::A32 => [0xe92d_4010, 0xe8bd_8010, 0xe8bd_4010, 0xe286_6001].map(a32),
        Set::T32 => [
            t16(0xb510),
            t16(0xbd10),
            t32(0xe8bd, 0x4010),
            t32(0xf106, 0x0601),
        ],
    };
    // The targets of the first two branches are not known yet.
    let branch = |condition| Item::Branch {
        condition,
        target: 0,
    };
    let mut items = vec![branch(14), count(set, DEPTH, 1, true), branch(0b0100)];
    items.push(Item::Code(push));
    loop_with_call((random, set), (INNER, FUNCTION), &mut items);
    // add r6, r6, #1
    items.push(Item::Code(leave.clone()));
    if random.one_in(2) {
        items.push(Item::Code(pop)); // pop {r4, pc}
    } else {
        items.push(Item::Code(pop_to_link)); // pop {r4, lr}
        items.push(return_from_function(set));
    }
    let exit = items.len();
    items.push(Item::Code(leave));
    items.push(return_from_function(set));
    let main = items.len();
    loop_with_call((random, set), (OUTER, FUNCTION), &mut items);
    items.push(Item::Branch {
        condition: 14,
        target: main,
    });
    for (branch, to) in [(0, main), (2, exit)] {
        if let Item::Branch { target, .. } = &mut items[branch] {
            *target = to;
        }
    }
    items
}

fn prepare(env: &mut TestEnv, random: &mut Random) {
    env.cpu.regs[13] = RAM_BASE + 0x7000;
    env.cpu.regs[DEPTH as usize] = random.below(3);
}

#[test]
fn recursive_a32_functions_keep_registers_and_flags() {
    let programs = (Set::A32, 0xa32_4ec5, 8_000);
    let native = flags::run_programs(programs, recursive_program, prepare);
    assert!(native > 1_000_000, "{native}");
}

#[test]
fn recursive_t32_functions_keep_registers_and_flags() {
    let programs = (Set::T32, 0x732_4ec5, 8_000);
    let native = flags::run_programs(programs, recursive_program, prepare);
    assert!(native > 1_000_000, "{native}");
}
