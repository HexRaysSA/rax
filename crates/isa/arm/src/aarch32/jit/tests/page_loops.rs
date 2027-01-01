//! Tests of loops with a second copy that has no checks.
//!
//! The loops here walk through a few pages with one to three bases, forwards or
//! backwards, and read tables. Their bodies branch, and they end after a count, at
//! a value or in a fault. The bases lie next to page boundaries, read-only and
//! unmapped pages and the code. Each loop runs in slices of random length, so
//! that the budget ends at any instruction and the loop also starts in its middle.

use super::differential::{Random, profiles, randomize, start};
use super::env::{CODE, RAM_BASE, RAM_SIZE, READ_ONLY, TestEnv};
use super::sessions::Session;
use super::windows::base_address;
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

const SELF_A32: u32 = 0xeaff_fffe; // b .
const SELF_T16: u16 = 0xe7fe; // b .

/// Registers with addresses, the index, the offset into a table and the count.
/// R0-R4 are data.
pub(super) const BASES: [u32; 3] = [8, 9, 10];
pub(super) const INDEX: u32 = 7;
pub(super) const TABLE_OFFSET: u32 = 5;
pub(super) const COUNT: u32 = 12;

/// The instruction set of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Set {
    A32,
    T32,
}

/// A part of a loop. Every instruction has 4 bytes, except those that follow an
/// IT instruction with it.
enum Part {
    Code(Vec<u8>),
    /// A conditional branch over the next parts.
    Skip {
        condition: u32,
        parts: usize,
    },
    /// A conditional branch out of the loop, with a link or without one.
    Leave {
        condition: u32,
        links: bool,
    },
}

impl Part {
    fn size(&self) -> u32 {
        match self {
            Part::Code(bytes) => bytes.len() as u32,
            Part::Skip { .. } | Part::Leave { .. } => 4,
        }
    }
}

fn a32(word: u32) -> Vec<u8> {
    word.to_le_bytes().to_vec()
}

fn t32(first: u32, second: u32) -> Vec<u8> {
    (first | second << 16).to_le_bytes().to_vec()
}

/// An instruction with the same fields in both sets, up to bits 31:28.
fn coprocessor(word: u32, set: Set) -> Vec<u8> {
    match set {
        Set::A32 => a32(0xe000_0000 | word),
        Set::T32 => t32(0xe000 | word >> 16, word & 0xffff),
    }
}

/// A conditional branch from `from` to `to`.
pub(super) fn branch(set: Set, condition: u32, from: u32, to: u32) -> Vec<u8> {
    match set {
        Set::A32 => {
            let offset = to.wrapping_sub(from + 8) >> 2 & 0x00ff_ffff;
            a32(condition << 28 | 0x0a00_0000 | offset)
        }
        Set::T32 => {
            let offset = (to.wrapping_sub(from + 4) as i32 >> 1) as u32;
            let sign = offset >> 31;
            t32(
                0xf000 | sign << 10 | condition << 6 | offset >> 11 & 0x3f,
                0x8000 | sign << 13 | sign << 11 | offset & 0x7ff,
            )
        }
    }
}

/// A distance that a base moves in an iteration, mostly a small one.
fn step(random: &mut Random) -> u32 {
    match random.below(6) {
        0 => random.below(255),
        1 => random.below(64) * 4,
        _ => random.pick(&[1, 2, 4, 4, 8, 8, 12, 16]),
    }
}

/// A load or a store of a core register at `base` with an immediate. The base
/// changes with it unless `kind` is 0.
fn immediate_access(random: &mut Random, set: Set, base: u32) -> Vec<u8> {
    let load = random.below(2);
    let rt = random.below(5);
    let up = u32::from(!random.one_in(3));
    // Offset, pre-indexed or post-indexed.
    let kind = random.pick(&[0, 1, 2, 2, 2]);
    let (pre, write) = [(1, 0), (1, 1), (0, 1)][kind];
    let size = random.pick(&[0, 1, 2, 2, 2]);
    let offset = step(random);
    match set {
        Set::A32 => {
            // The post-indexed form has W = 0.
            let index = pre << 24 | up << 23 | (pre & write) << 21;
            let registers = base << 16 | rt << 12;
            let word = if size == 1 {
                // LDRH, LDRSH, STRH
                let signed = load & random.below(2);
                let offset = (offset & 0xf0) << 4 | offset & 15;
                0x0040_00b0 | signed << 6 | load << 20 | index | registers | offset
            } else {
                0x0400_0000 | index | u32::from(size == 0) << 22 | load << 20 | registers | offset
            };
            a32(0xe000_0000 | word)
        }
        Set::T32 => {
            let signed = load & u32::from(size != 2) & random.below(2);
            t32(
                0xf800 | signed << 8 | size << 5 | load << 4 | base,
                rt << 12 | 0x0800 | pre << 10 | up << 9 | write << 8 | offset,
            )
        }
    }
}

/// A load or a store at `base` plus a shifted register.
fn indexed_access(random: &mut Random, set: Set, base: u32, index: u32) -> Vec<u8> {
    let load = random.below(2);
    let rt = random.below(5);
    let is_byte = random.below(2);
    let shift = random.below(4);
    match set {
        Set::A32 => {
            let up = u32::from(!random.one_in(4));
            // Some move the base by the index afterwards.
            let pre = u32::from(!random.one_in(5));
            a32(0xe600_0000
                | pre << 24
                | up << 23
                | is_byte << 22
                | load << 20
                | base << 16
                | rt << 12
                | shift << 7
                | index)
        }
        Set::T32 => t32(
            0xf800 | (1 - is_byte) << 6 | load << 4 | base,
            rt << 12 | shift << 4 | index,
        ),
    }
}

/// A transfer of several registers.
fn wide_access(random: &mut Random, set: Set, base: u32) -> Vec<u8> {
    let load = random.below(2) << 20;
    let write = random.below(2) << 21;
    match random.below(6) {
        // LDM and STM, IA and DB.
        0 | 1 => {
            let mode = random.pick(&[1 << 23, 1 << 24]);
            let list = random.pick(&[3, 7, 6, 0x1f, 0x12, 0x15]);
            coprocessor(0x0800_0000 | mode | write | load | base << 16 | list, set)
        }
        // LDRD and STRD, post-indexed or with an offset.
        2 => {
            let up = random.below(2) << 23;
            let offset = random.pick(&[0, 8, 16, 24]);
            let pair = random.below(2) * 2;
            match set {
                Set::A32 => {
                    let kind = if load == 0 { 0xf0 } else { 0xd0 };
                    let pre = random.below(2) << 24;
                    let fields = (offset & 0xf0) << 4 | offset & 15;
                    a32(0xe040_0000 | pre | up | base << 16 | pair << 12 | kind | fields)
                }
                Set::T32 => {
                    let index = random.pick(&[1 << 24, 1 << 24 | 1 << 21, 1 << 21]);
                    let word = 0xe840_0000 | index | up | load | base << 16;
                    t32(word >> 16, pair << 12 | (pair + 1) << 8 | offset >> 2)
                }
            }
        }
        // VLDM and VSTM of up to four D registers, VLDR and VSTR.
        3 => {
            let count = 1 + random.below(4);
            let first = random.below(4) << 12;
            coprocessor(
                0x0c80_0b00 | write | load | base << 16 | first | count << 1,
                set,
            )
        }
        4 => {
            let double = random.below(2) << 8;
            let up = random.below(2) << 23;
            let first = random.below(8) << 12;
            let offset = random.below(8);
            coprocessor(
                0x0d00_0a00 | up | load | base << 16 | first | double | offset,
                set,
            )
        }
        // VLD1 and VST1 of one or two D registers, with writeback.
        _ => {
            let registers = random.pick(&[0b0111, 0b1010]) << 8;
            let first = random.below(4) << 13;
            let word = 0x0400_000d | load << 1 | base << 16 | first | registers | 2 << 6;
            match set {
                Set::A32 => a32(0xf000_0000 | word),
                Set::T32 => t32(0xf900 | word >> 16 & 0xff, word & 0xffff),
            }
        }
    }
}

/// `add rd, rn, #value`, or `sub` if `subtract` is 1.
fn add(set: Set, rd: u32, rn: u32, value: u32, subtract: u32) -> Vec<u8> {
    match set {
        Set::A32 => {
            let op = [0x0280_0000, 0x0240_0000][subtract as usize];
            a32(0xe000_0000 | op | rn << 16 | rd << 12 | value)
        }
        Set::T32 => t32([0xf100, 0xf1a0][subtract as usize] | rn, rd << 8 | value),
    }
}

/// A calculation: a step of a base or of the index, the offset for a table, the
/// flags, or data.
fn calculation(random: &mut Random, set: Set) -> Vec<u8> {
    let data = random.below(5);
    let other = random.below(5);
    match random.below(10) {
        0 | 1 => {
            let base = random.pick(&BASES);
            add(set, base, base, step(random), random.below(2))
        }
        2 | 3 => add(set, INDEX, INDEX, random.below(9), random.below(2)),
        // and r5, data, #255
        4 | 5 => match set {
            Set::A32 => a32(0xe200_00ff | data << 16 | TABLE_OFFSET << 12),
            Set::T32 => t32(0xf000 | data, TABLE_OFFSET << 8 | 255),
        },
        // adds data, data, other
        6 => match set {
            Set::A32 => a32(0xe090_0000 | data << 16 | data << 12 | other),
            Set::T32 => t32(0xeb10 | data, data << 8 | other),
        },
        // cmp data, #1
        7 => match set {
            Set::A32 => a32(0xe350_0001 | data << 16),
            Set::T32 => t32(0xf1b0 | data, 0x0f01),
        },
        // vadd.f32 s0, s1, s2
        8 => coprocessor(0x0e30_0a81, set),
        // add base, base, index
        _ => {
            let base = random.pick(&BASES);
            match set {
                Set::A32 => a32(0xe080_0000 | base << 16 | base << 12 | INDEX),
                Set::T32 => t32(0xeb00 | base, base << 8 | INDEX),
            }
        }
    }
}

pub(super) fn instruction(random: &mut Random, set: Set) -> Vec<u8> {
    let base = random.pick(&BASES);
    let mut code = match random.below(8) {
        0..=2 => immediate_access(random, set, base),
        3 => {
            let index = random.pick(&[INDEX, TABLE_OFFSET]);
            indexed_access(random, set, base, index)
        }
        4 | 5 => wide_access(random, set, base),
        _ => calculation(random, set),
    };
    if !random.one_in(6) {
        return code;
    }
    let condition = random.below(14);
    match set {
        // Advanced SIMD instructions have no condition.
        Set::A32 => {
            if code[3] >> 4 == 0xe {
                code[3] = code[3] & 0xf | (condition as u8) << 4;
            }
            code
        }
        // An IT block with this instruction.
        Set::T32 => {
            let mut block = (0xbf08 | (condition as u16) << 4).to_le_bytes().to_vec();
            block.extend(code);
            block
        }
    }
}

/// A counted loop with a random body. It ends with the instruction at the third
/// address from the end, and other ways out lead to the one before the last.
fn random_loop(random: &mut Random, set: Set) -> Vec<u8> {
    let mut parts = Vec::new();
    for _ in 0..2 + random.below(9) {
        let condition = random.below(14);
        let parts_after = 1 + random.below(3) as usize;
        parts.push(match random.below(14) {
            0 => Part::Skip {
                condition,
                parts: parts_after,
            },
            1 => Part::Leave {
                condition,
                links: random.one_in(3),
            },
            _ => Part::Code(instruction(random, set)),
        });
    }
    let mut starts = vec![CODE];
    for part in &parts {
        starts.push(starts[starts.len() - 1] + part.size());
    }
    let end = starts[parts.len()];
    // subs r12, r12, #1; b<condition> loop; b .; add r11, r11, #1; b .
    let left = end + 8 + if set == Set::A32 { 4 } else { 2 };
    let mut code = Vec::new();
    for (index, part) in parts.iter().enumerate() {
        code.extend(match *part {
            Part::Code(ref bytes) => bytes.clone(),
            Part::Skip { condition, parts } => {
                let target = starts[(index + 1 + parts).min(starts.len() - 1)];
                branch(set, condition, starts[index], target)
            }
            Part::Leave { condition, links } => {
                let mut branch = branch(set, condition, starts[index], left);
                if links && set == Set::A32 {
                    branch[3] |= 1;
                }
                branch
            }
        });
    }
    // bne, bgt or bcs
    let condition = random.pick(&[1, 1, 12, 2]);
    match set {
        Set::A32 => {
            code.extend(a32(0xe250_0001 | COUNT << 16 | COUNT << 12));
            code.extend(branch(set, condition, end + 4, CODE));
            code.extend(a32(SELF_A32));
            code.extend(a32(0xe28b_b001));
            code.extend(a32(SELF_A32));
        }
        Set::T32 => {
            code.extend(t32(0xf1b0 | COUNT, COUNT << 8 | 1));
            code.extend(branch(set, condition, end + 4, CODE));
            code.extend(SELF_T16.to_le_bytes());
            code.extend(t32(0xf10b, 0x0b01));
            code.extend(SELF_T16.to_le_bytes());
        }
    }
    code
}

/// Runs loops in slices. Returns in how many the copy without checks ran.
fn run_random_loops(set: Set, seed: u64, cases: u32) -> u32 {
    println!("seed {seed:#x}");
    let mut random = Random::new(seed);
    let mut fast = 0;
    for case in 0..cases {
        let profile = match set {
            Set::A32 => random.pick(&profiles()),
            Set::T32 => random.pick(&profiles()[..2]),
        };
        let mut env = start(profile, &mut random);
        env.shared = random.one_in(4);
        env.cpu.cpsr.t = set == Set::T32;
        for base in BASES {
            env.cpu.regs[base as usize] = if random.one_in(3) {
                base_address(&mut random)
            } else {
                RAM_BASE + 0x2000 + random.below(0x3000 / 4) * 4
            };
        }
        env.cpu.regs[INDEX as usize] = random.below(64);
        env.cpu.regs[TABLE_OFFSET as usize] = random.below(256);
        env.cpu.regs[COUNT as usize] = 1 + random.below(300);
        let code = random_loop(&mut random, set);
        env.load(CODE, &code);

        let mut session = Session::new(env);
        if random.one_in(4) {
            session.jit.set_baseline_host();
        }
        let slices = 1 + random.below(4);
        for slice in 0..slices {
            let most = random.pick(&[40, 400, 3000]);
            let budget = 1 + random.below(most);
            session.run(budget, &|| {
                format!(
                    "case {case}, slice {slice} of {budget}: {set:?} on {:?} {:02x?}",
                    profile.isa, code
                )
            });
        }
        fast += u32::from(session.jit.reserved_budget() != 0);
    }
    println!("{fast} of {cases} loops ran without checks");
    fast
}

#[test]
fn random_a32_loops_match_the_interpreter() {
    assert!(run_random_loops(Set::A32, 0xa32_1009, 12_000) > 3_000);
}

#[test]
fn random_t32_loops_match_the_interpreter() {
    assert!(run_random_loops(Set::T32, 0x732_1009, 12_000) > 3_000);
}

/// A run of one loop of A32 instructions.
struct Walk {
    session: Session,
}

impl Walk {
    fn new(words: &[u32], registers: &[(usize, u32)]) -> Self {
        let mut env = TestEnv::with_profile(Aarch32CoreProfile::for_isa(Aarch32Isa::V7A));
        randomize(&mut env, &mut Random::new(0xa32_100a));
        env.cpu.cpsr.e = false;
        env.load_words(CODE, words);
        for &(register, value) in registers {
            env.cpu.regs[register] = value;
        }
        Walk {
            session: Session::new(env),
        }
    }

    /// Runs `budget` instructions in both ways. Tells whether the copy without
    /// checks ran.
    fn run(&mut self, budget: u32) -> bool {
        self.session.run(budget, &|| format!("a walk of {budget}"));
        self.session.jit.reserved_budget() != 0
    }
}

/// The accesses of a page need one translation, and each of the pages is filled
/// once. No instruction needs the runtime otherwise.
#[test]
fn a_walk_translates_each_page_once() {
    const COPY: [u32; 5] = [
        0xe498_1004, // loop: ldr r1, [r8], #4
        0xe489_1004, // str r1, [r9], #4
        0xe25c_c001, // subs r12, r12, #1
        0x1aff_fffb, // bne loop
        SELF_A32,
    ];
    let mut walk = Walk::new(
        &COPY,
        &[
            (8, RAM_BASE + 0x1000),
            (9, RAM_BASE + 0x4000),
            (12, 3 * 1024),
        ],
    );
    assert!(walk.run(4 * 3 * 1024 + 1));
    let stats = walk.session.jit.stats();
    // The code page has none.
    assert_eq!(stats.fills, 6, "{stats:?}");
    assert_eq!((stats.system, stats.callouts), (0, 0), "{stats:?}");
}

/// An access that crosses a page boundary has its own translation, in the slow
/// copy.
#[test]
fn a_misaligned_walk_crosses_pages() {
    let mut walk = Walk::new(
        &[
            0xe498_1004, // loop: ldr r1, [r8], #4
            0xe080_0001, // add r0, r0, r1
            0xe25c_c001, // subs r12, r12, #1
            0x1aff_fffb, // bne loop
            SELF_A32,
        ],
        &[(8, RAM_BASE + 0x1002), (12, 5 * 1024)],
    );
    assert!(walk.run(4 * 5 * 1024 + 1));
    let stats = walk.session.jit.stats();
    assert_eq!(stats.system, 5, "{stats:?}");
}

/// A stream that leaves the RAM or reaches a read-only page has its fault at the
/// right instruction.
#[test]
fn a_walk_ends_in_a_fault() {
    for (store, end) in [
        (0xe5a8_1008u32, READ_ONLY),        // str r1, [r8, #8]!
        (0xe5b8_1008, RAM_BASE + RAM_SIZE), // ldr r1, [r8, #8]!
        (0xe8a8_0003, READ_ONLY),           // stm r8!, {r0, r1}
        (0xe8b8_0003, RAM_BASE + RAM_SIZE), // ldm r8!, {r0, r1}
        (0xecb8_1b02, RAM_BASE + RAM_SIZE), // vldm r8!, {d1}
        (0xe0c8_00f8, READ_ONLY),           // strd r0, r1, [r8], #8
    ] {
        let mut walk = Walk::new(
            &[
                store,       // loop:
                0xe282_2001, // add r2, r2, #1
                0xe25c_c001, // subs r12, r12, #1
                0x1aff_fffb, // bne loop
                SELF_A32,
            ],
            &[(8, end - 0x1808), (12, 0x1000)],
        );
        assert!(walk.run(0x4000), "{store:#010x}");
        let event = &walk.session.expected.event;
        assert!(event.is_some(), "{store:#010x} reached {end:#x}");
    }
}

/// A table that crosses into a page with other host memory behind it, or that the
/// guard cannot translate, is read by the slow copy.
#[test]
fn a_table_can_lie_in_two_pages() {
    for (table, fast) in [
        // In one page, and in two pages that follow each other in the host.
        (RAM_BASE + 0x3000, true),
        (RAM_BASE + 0x3f80, true),
        // The last page is not mapped.
        (RAM_BASE + RAM_SIZE - 0x100, true),
        (RAM_BASE + RAM_SIZE - 0x80, false),
    ] {
        let mut walk = Walk::new(
            &[
                0xe4d8_1001, // loop: ldrb r1, [r8], #1
                0xe221_1080, // eor r1, r1, #0x80
                0xe201_107f, // and r1, r1, #0x7f
                0xe7da_1001, // ldrb r1, [r10, r1]
                0xe25c_c001, // subs r12, r12, #1
                0x1aff_fff9, // bne loop
                SELF_A32,
            ],
            &[(8, RAM_BASE + 0x1000), (10, table), (12, 0x1800)],
        );
        // The offset stays below 128.
        let _ = walk.run(400);
        let ran = walk.run(6 * 0x1800);
        assert!(ran || !fast, "a table at {table:#x}");
        assert_eq!(walk.session.expected.event, None, "a table at {table:#x}");
    }
}

/// The count is exact at each end of a slice, and the loop goes on in its middle.
#[test]
fn a_budget_ends_at_every_instruction() {
    let words = [
        0xe498_1004, // loop: ldr r1, [r8], #4
        0xe311_0001, // tst r1, #1
        0x0a00_0001, // beq even
        0xe280_0001, // add r0, r0, #1
        0xe489_1004, // str r1, [r9], #4
        0xe25c_c001, // even: subs r12, r12, #1
        0x1aff_fff8, // bne loop
        SELF_A32,
    ];
    for budget in 1..160 {
        let mut walk = Walk::new(
            &words,
            &[(8, RAM_BASE + 0x2f80), (9, RAM_BASE + 0x4fc0), (12, 120)],
        );
        for _ in 0..6 {
            walk.run(budget);
        }
    }
}

/// The fast copy has four iterations of this loop. It leaves each of them in its middle
/// or at its end, and starts in each where the page or the budget does not last for
/// four.
#[test]
fn a_loop_ends_in_every_round() {
    let words = [
        0xe4d8_1001, // loop: ldrb r1, [r8], #1
        0xe080_0001, // add r0, r0, r1
        0xe351_0000, // cmp r1, #0
        0x0a00_0002, // beq out
        0xe25c_c001, // subs r12, r12, #1
        0x1aff_fff9, // bne loop
        SELF_A32,
        0xe28b_b001, // out: add r11, r11, #1
        SELF_A32,
    ];
    let start = RAM_BASE + 0x2fe0;
    for iterations in 1..48 {
        for count in [iterations, 0x1000] {
            // The count ends the loop, or a zero does.
            let mut walk = Walk::new(&words, &[(8, start), (12, count)]);
            walk.session.each(|env| {
                env.load(start, &[1; 64]);
                env.load(start + iterations - 1, &[0]);
            });
            // The first runs translate the pages.
            walk.run(3 + iterations);
            walk.run(6 * iterations + 5);
            walk.run(20);
        }
    }
    let mut ran = 0;
    for budget in 1..120 {
        let mut walk = Walk::new(&words, &[(8, start), (12, 0x1000)]);
        walk.session.each(|env| env.load(start, &[1; 512]));
        for _ in 0..8 {
            ran += u32::from(walk.run(budget));
        }
    }
    assert!(ran > 400, "{ran}");
}
