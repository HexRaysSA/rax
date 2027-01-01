//! Tests of loops that exchange the places of guest registers.
//!
//! On x86-64 hosts, R8 to R11 have no host register outside of loops. The instructions of
//! the programs name R8, R9 and R10 more often than most of the others, so nearly all loops
//! have exchanges. Every program has two loops in a loop, with branches inside of them and
//! out of them, calls, exclusive pairs, moves from and to the extension registers, and
//! accesses to a device or outside of the RAM, which the runtime makes. It runs in slices of
//! random length, so that the budget ends at any instruction and the code also starts there.

use super::differential::Random;
use super::env::{CODE, DEVICE, RAM_BASE, TestEnv};
use super::flags::{
    self, BASE, Item, a32, access, comparison, coprocessor, operation, reader, register, t16, t32,
};
use super::page_loops::Set;
use super::sessions::Session;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

/// The counters of the two loops.
const INNER: u32 = 4;
const OUTER: u32 = 5;
/// The base of a few accesses, mostly the address of the device.
const OTHER_BASE: u32 = 6;
/// The instructions of a function with its return.
const FUNCTION_LENGTH: usize = 4;

/// Where the parts of a program start, as numbers of items.
struct Plan {
    inner: [InnerLoop; 2],
    /// The branch that ends the program.
    end: usize,
    functions: [usize; 2],
}

struct InnerLoop {
    /// The move to the counter.
    counter: usize,
    start: usize,
    /// The branch to the start, behind a subtraction.
    back: usize,
}

impl InnerLoop {
    fn new(random: &mut Random, counter: usize) -> Self {
        let start = counter + 1 + random.below(3) as usize;
        InnerLoop {
            counter,
            start,
            back: start + 3 + random.below(8) as usize,
        }
    }
}

impl Plan {
    fn new(random: &mut Random) -> Self {
        let first = InnerLoop::new(random, 0);
        let second = InnerLoop::new(random, first.back + 1);
        // A subtraction and a branch end the outer loop, too.
        let end = second.back + 3 + random.below(4) as usize;
        Plan {
            inner: [first, second],
            end,
            functions: [end + 1, end + 1 + FUNCTION_LENGTH],
        }
    }

    /// The instruction at `index` if it counts iterations of a loop.
    fn count(&self, random: &mut Random, set: Set, index: usize) -> Option<Item> {
        const NE: u32 = 0b0001;
        for inner in &self.inner {
            if index == inner.counter {
                return Some(count(set, INNER, 1 + random.below(5), false));
            }
            if index + 1 == inner.back {
                return Some(count(set, INNER, 1, true));
            }
            if index == inner.back {
                return Some(Item::Branch {
                    condition: NE,
                    target: inner.start,
                });
            }
        }
        if index + 2 == self.end {
            return Some(count(set, OUTER, 1, true));
        }
        (index + 1 == self.end).then_some(Item::Branch {
            condition: NE,
            target: 0,
        })
    }
}

/// mov or subs register, #value
pub(super) fn count(set: Set, register: u32, value: u32, subtract: bool) -> Item {
    Item::Code(match (set, subtract) {
        (Set::A32, false) => a32(0xe3a0_0000 | register << 12 | value),
        (Set::A32, true) => a32(0xe250_0000 | register << 16 | register << 12 | value),
        (Set::T32, false) => t16(0x2000 | register << 8 | value),
        (Set::T32, true) => t16(0x3800 | register << 8 | value),
    })
}

/// bx lr
pub(super) fn return_from_function(set: Set) -> Item {
    Item::Code(match set {
        Set::A32 => a32(0xe12f_ff1e),
        Set::T32 => t16(0x4770),
    })
}

/// An exclusive load and the store to the same word, with a branch between them that can
/// leave out the store.
fn exclusive_pair(random: &mut Random, set: Set) -> Vec<u8> {
    let rt = random.pick(&[0, 8, 9]);
    let (source, rd) = (register(random), random.pick(&[3, 11]));
    let condition = random.one_in(2).then(|| random.below(14));
    match set {
        Set::A32 => {
            let mut code = a32(0xe190_0f9f | BASE << 16 | rt << 12);
            code.extend(condition.into_iter().flat_map(|condition| {
                // b<c> to the instruction behind the next one
                a32(condition << 28 | 0x0a00_0000)
            }));
            code.extend(a32(0xe180_0f90 | BASE << 16 | rd << 12 | source));
            code
        }
        Set::T32 => {
            let mut code = t32(0xe850 | BASE, 0x0f00 | rt << 12);
            let skip = condition.map(|condition| t16(0xd001 | condition << 8));
            code.extend(skip.into_iter().flatten());
            code.extend(t32(0xe840 | BASE, source << 12 | rd << 8));
            code
        }
    }
}

/// An instruction that other registers or the runtime take part in.
fn special(random: &mut Random, set: Set) -> Vec<u8> {
    let rt = register(random);
    match random.below(8) {
        // vmov s0, rt and vmov rt, s0
        0 => coprocessor(set, 0x0e00_0a10 | rt << 12),
        1 => coprocessor(set, 0x0e10_0a10 | rt << 12),
        // vadd.f32 d0, d0, d1, which the runtime executes for some rounding modes
        2 => match set {
            Set::A32 => a32(0xf200_0d01),
            Set::T32 => t32(0xef00, 0x0d01),
        },
        3 | 4 => {
            // ldr or str rt, [other, #offset]
            let (load, offset) = (random.below(2), random.below(8) << 2);
            match set {
                Set::A32 => a32(0xe580_0000 | load << 20 | OTHER_BASE << 16 | rt << 12 | offset),
                Set::T32 => t32(0xf8c0 | load << 4 | OTHER_BASE, rt << 12 | offset),
            }
        }
        _ => exclusive_pair(random, set),
    }
}

/// One of the instructions in the loops. The branches lead to any item up to the end of the
/// program.
fn item(random: &mut Random, set: Set, index: usize, plan: &Plan) -> Item {
    match random.below(16) {
        0..=2 => Item::Code(comparison(random, set)),
        3..=5 => {
            let has_flags = random.one_in(2);
            Item::Code(operation(random, set, has_flags))
        }
        6 | 7 => Item::Code(reader(random, set)),
        8..=10 => Item::Code(access(random, set)),
        11 | 12 => Item::Code(special(random, set)),
        13 => {
            let target = random.pick(&plan.functions);
            if random.one_in(2) {
                Item::Call { target }
            } else {
                Item::CallRegister { target }
            }
        }
        _ => Item::Branch {
            condition: random.below(14),
            target: if random.one_in(4) {
                random.below(index as u32 + 1) as usize
            } else {
                index + 1 + random.below((plan.end - index) as u32) as usize
            },
        },
    }
}

fn program(random: &mut Random, set: Set) -> Vec<Item> {
    let plan = Plan::new(random);
    let mut items = Vec::new();
    for index in 0..plan.end {
        let counting = plan.count(random, set, index);
        items.push(counting.unwrap_or_else(|| item(random, set, index, &plan)));
    }
    items.push(Item::Branch {
        condition: 14,
        target: if random.one_in(2) { 0 } else { plan.end },
    });
    for first in plan.functions {
        assert_eq!(items.len(), first);
        for _ in 1..FUNCTION_LENGTH {
            let has_flags = random.one_in(2);
            items.push(Item::Code(operation(random, set, has_flags)));
        }
        items.push(return_from_function(set));
    }
    items
}

fn prepare(env: &mut TestEnv, random: &mut Random) {
    env.cpu.regs[OUTER as usize] = 1 + random.below(6);
    env.cpu.regs[OTHER_BASE as usize] = match random.below(4) {
        0 => RAM_BASE + 0x3000,
        // No access there is possible.
        1 => 0xffff_0000,
        _ => DEVICE,
    };
    env.shared = random.one_in(2);
    env.exchanges = random.one_in(2);
}

#[test]
fn placement_in_a32_loops_keeps_every_register() {
    let native = flags::run_programs((Set::A32, 0xa32_91ace, 15_000), program, prepare);
    assert!(native > 1_000_000, "{native}");
}

#[test]
fn placement_in_t32_loops_keeps_every_register() {
    let native = flags::run_programs((Set::T32, 0x732_91ace, 15_000), program, prepare);
    assert!(native > 1_000_000, "{native}");
}

/// The budget ends at every instruction of a loop whose counter, sum and base have
/// exchanged their places, and the code goes on there.
#[test]
fn placement_survives_a_budget_that_ends_anywhere() {
    const WORDS: [u32; 9] = [
        0xe3a0_8007, // mov r8, #7
        0xe59a_b000, // loop: ldr r11, [r10]
        0xe089_900b, // add r9, r9, r11
        0xe58a_9004, // str r9, [r10, #4]
        0xe319_0001, // tst r9, #1
        0x1289_9003, // addne r9, r9, #3
        0xe258_8001, // subs r8, r8, #1
        0x1aff_fff8, // bne loop
        0xeaff_fff6, // b to the first instruction
    ];
    const ROUND: u32 = 7;
    for budget in 1..=3 * ROUND {
        let mut env = TestEnv::with_profile(Aarch32CoreProfile::cortex_a32_v8a32());
        env.load_words(CODE, &WORDS);
        for register in 0..13 {
            env.cpu.regs[register] = 0x0101_0101 * (register as u32 + 1);
        }
        env.cpu.regs[BASE as usize] = RAM_BASE + 0x2000;
        env.memory.write_word_at(RAM_BASE + 0x2000, 5);
        let mut session = Session::new(env);
        for slice in 0..4 * ROUND {
            session.run(budget, &|| format!("slice {slice} of {budget}"));
        }
    }
}
