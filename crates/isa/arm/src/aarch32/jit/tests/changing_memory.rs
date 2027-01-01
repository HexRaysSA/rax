//! Tests of loops while their memory changes.
//!
//! Each program has two loops in a loop, which walk through a few pages, branch and call
//! functions that access memory as well. Two pages exchange their host memory between the
//! slices of a run, as a kernel does it with TLB maintenance, or in the middle of a loop,
//! as another CPU does it. All that native code knows about the two pages has to end then:
//! the entries of the tables, the recent pages of the base registers, and the translations
//! that the guard of a loop has made for its copy without checks. An instruction can get
//! another one in its place, and the exclusive monitor can watch a page.

use super::differential::{Random, profiles, start};
use super::env::{CODE, DEVICE_EXCHANGE, RAM_BASE, RAM_PAGES, TestEnv};
use super::flags::{self, Item, a32, comparison, t32};
use super::page_loops::{self, BASES, COUNT, INDEX, Set, TABLE_OFFSET};
use super::placement::return_from_function;
use super::sessions::Session;
use super::windows::base_address;
use crate::aarch32::jit::PAGE_SIZE;
use crate::aarch32::memory::tlb::EndedTranslations;

/// Counts the iterations of the outer loop.
const OUTER_COUNT: u32 = 6;
/// Has the address of [`DEVICE_EXCHANGE`].
const EXCHANGER: u32 = 11;
/// Each of the bases starts at a constant distance from it.
const SP: usize = 13;

const NE: u32 = 0b0001;
const ALWAYS: u32 = 0b1110;

/// The instructions of a function with its return.
const FUNCTION_LENGTH: usize = 4;
const FUNCTIONS: usize = 2;

/// mov count, #value
fn set_count(set: Set, value: u32) -> Item {
    Item::Code(match set {
        Set::A32 => a32(0xe3a0_0000 | COUNT << 12 | value),
        Set::T32 => t32(0xf04f, COUNT << 8 | value),
    })
}

/// subs register, register, #1
fn decrement(set: Set, register: u32) -> Item {
    Item::Code(match set {
        Set::A32 => a32(0xe250_0001 | register << 16 | register << 12),
        Set::T32 => t32(0xf1b0 | register, register << 8 | 1),
    })
}

/// add base, sp, #(256 * distance), with a distance below 16
fn restart(set: Set, base: u32, distance: u32) -> Item {
    Item::Code(match set {
        // The constant is rotated right by 24.
        Set::A32 => a32(0xe28d_0c00 | base << 12 | distance),
        Set::T32 => t32(
            0xf20d | (distance >> 3) << 10,
            (distance & 7) << 12 | base << 8,
        ),
    })
}

/// str data, [exchanger]
fn exchange(set: Set, data: u32) -> Item {
    Item::Code(match set {
        Set::A32 => a32(0xe580_0000 | EXCHANGER << 16 | data << 12),
        Set::T32 => t32(0xf8c0 | EXCHANGER, data << 12),
    })
}

fn instruction(random: &mut Random, set: Set) -> Item {
    Item::Code(if random.one_in(6) {
        comparison(random, set)
    } else {
        page_loops::instruction(random, set)
    })
}

/// A loop that `items` get, with the number of a function as the target of each call.
fn add_loop(random: &mut Random, set: Set, items: &mut Vec<Item>) {
    for base in BASES {
        if random.one_in(2) {
            items.push(restart(set, base, random.below(16)));
        }
    }
    items.push(set_count(set, 1 + random.below(200)));
    let first = items.len();
    for _ in 0..1 + random.below(8) {
        match random.below(16) {
            0 => {
                let target = random.below(FUNCTIONS as u32) as usize;
                items.push(Item::Call { target });
            }
            // A branch over the next item.
            1 | 2 => {
                let target = items.len() + 2;
                items.push(Item::Branch {
                    condition: random.below(14),
                    target,
                });
                items.push(if random.one_in(6) {
                    exchange(set, random.below(5))
                } else {
                    instruction(random, set)
                });
            }
            _ => items.push(instruction(random, set)),
        }
    }
    items.push(decrement(set, COUNT));
    items.push(Item::Branch {
        condition: NE,
        target: first,
    });
}

fn program(random: &mut Random, set: Set) -> Vec<Item> {
    let mut items = Vec::new();
    for _ in 0..2 {
        add_loop(random, set, &mut items);
        if random.one_in(2) {
            items.push(exchange(set, random.below(5)));
        }
    }
    items.push(decrement(set, OUTER_COUNT));
    for condition in [NE, ALWAYS] {
        items.push(Item::Branch {
            condition,
            target: 0,
        });
    }
    let functions = items.len();
    for item in &mut items {
        if let Item::Call { target } = item {
            *target = functions + *target * FUNCTION_LENGTH;
        }
    }
    for _ in 0..FUNCTIONS {
        items.extend((1..FUNCTION_LENGTH).map(|_| instruction(random, set)));
        items.push(return_from_function(set));
    }
    items
}

/// Gives the registers of the program other values, and starts it again.
fn restart_program(random: &mut Random, session: &mut Session) {
    let bases = BASES.map(|base| (base, base_address(random)));
    let others = [
        (INDEX, random.below(64)),
        (TABLE_OFFSET, random.below(256)),
        (COUNT, 1 + random.below(200)),
        (OUTER_COUNT, 1 + random.below(8)),
        (EXCHANGER, DEVICE_EXCHANGE),
    ];
    // Most walks are in the middle of the RAM.
    let stack = RAM_BASE + 0x1000 + random.below(0x5000 / 8) * 8;
    session.each(|env| {
        for (register, value) in bases.into_iter().chain(others) {
            env.cpu.regs[register as usize] = value;
        }
        env.cpu.regs[SP] = stack;
        env.cpu.regs[15] = CODE;
        env.cpu.cpsr.it_state = 0;
        env.event = None;
    });
}

/// Exchanges the memory of two pages behind the code, and ends their translations.
fn exchange_pages(random: &mut Random, session: &mut Session) {
    let [first, second] = [(); 2].map(|()| 1 + random.below(RAM_PAGES - 1) as usize);
    session.each(|env| env.exchange_pages(first, second));
    match random.below(4) {
        0 => session.jit.flush_data(),
        1 => session.jit.flush_translations(),
        _ => {
            for page in [first, second] {
                let address = RAM_BASE + (page * PAGE_SIZE) as u32 + random.below(0x1000);
                let ended = EndedTranslations::Address(address);
                session.jit.end_translations(ended);
            }
        }
    }
}

/// Replaces an instruction of the program by another one of the same length.
fn replace_code(random: &mut Random, session: &mut Session, set: Set, program: &mut [Item]) {
    let index = random.below(program.len() as u32) as usize;
    let Item::Code(previous) = &program[index] else {
        return;
    };
    let Item::Code(code) = instruction(random, set) else {
        return;
    };
    if code.len() != previous.len() {
        return;
    }
    let before = program[..index].iter().map(|item| item.size(set));
    let address = CODE + before.sum::<u32>();
    session.each(|env| env.store_code(address, &code));
    program[index] = Item::Code(code);
}

fn watch_page(random: &mut Random, session: &mut Session) {
    let address = RAM_BASE + 0x1000 + random.below(0x6000 / 4) * 4;
    let is_open = random.one_in(2);
    session.each(|env| {
        if is_open {
            env.monitor.mark_exclusive(address, 4);
        } else {
            env.monitor.clear();
        }
    });
}

/// Runs programs of the set. Returns in how many slices a copy without checks ran.
fn run_programs(set: Set, seed: u64, cases: u32) -> u32 {
    const SLICES: u32 = 16;
    println!("seed {seed:#x}");
    let mut random = Random::new(seed);
    let mut fast = 0;
    let mut native = 0;
    for case in 0..cases {
        let profile = match set {
            Set::A32 => random.pick(&profiles()),
            Set::T32 => random.pick(&profiles()[..2]),
        };
        let mut env: TestEnv = start(profile, &mut random);
        env.cpu.cpsr.t = set == Set::T32;
        env.shared = random.one_in(4);
        env.has_small_pages = random.one_in(2);
        let mut program = program(&mut random, set);
        env.load(CODE, &flags::assemble(set, &program));

        let mut session = Session::new(env);
        if random.one_in(4) {
            session.jit.set_baseline_host();
        }
        restart_program(&mut random, &mut session);
        for slice in 0..SLICES {
            let most = random.pick(&[1, 40, 600, 4000]);
            let budget = 1 + random.below(most);
            session.run(budget, &|| {
                let code = flags::assemble(set, &program);
                format!(
                    "case {case}, slice {slice} of {budget}: {set:?} on {:?} {code:02x?}",
                    profile.isa
                )
            });
            fast += u32::from(session.jit.reserved_budget() != 0);
            if session.expected.event.is_some() || random.one_in(8) {
                restart_program(&mut random, &mut session);
            }
            match random.below(8) {
                0..=3 => exchange_pages(&mut random, &mut session),
                4 | 5 => replace_code(&mut random, &mut session, set, &mut program),
                6 => watch_page(&mut random, &mut session),
                _ => {}
            }
        }
        native += session.jit.stats().native_instructions;
    }
    let slices = cases * SLICES;
    println!("{native} native instructions, {fast} of {slices} slices ran without checks");
    fast
}

#[test]
fn a32_loops_follow_changes_of_their_memory() {
    let fast = run_programs(Set::A32, 0xa32_c4a6, 3_000);
    assert!(fast > 3_000, "{fast}");
}

#[test]
fn t32_loops_follow_changes_of_their_memory() {
    let fast = run_programs(Set::T32, 0x732_c4a6, 3_000);
    assert!(fast > 3_000, "{fast}");
}
