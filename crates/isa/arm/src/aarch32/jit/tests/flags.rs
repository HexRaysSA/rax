//! Tests of the condition flags between the instructions that set and read them.
//!
//! The programs consist of comparisons, sums and moves with flags, instructions that read
//! the carry or a condition, accesses that can fault, and conditional branches to earlier
//! and later instructions. A few registers, two of which have no host register on x86-64,
//! are all operands and destinations, so that the operands of a comparison often change
//! before something reads its flags. Each program runs in slices of random length, so that
//! the budget ends at any instruction and the code also starts there.

use super::differential::{Random, profiles, start};
use super::env::{CODE, RAM_BASE, READ_ONLY, TestEnv};
use super::page_loops::{Set, branch};
use super::sessions::Session;

/// The base of all accesses.
pub(super) const BASE: u32 = 10;

/// An instruction, or a branch to another item of the program.
pub(super) enum Item {
    Code(Vec<u8>),
    Branch {
        condition: u32,
        target: usize,
    },
    Call {
        target: usize,
    },
    /// A call of a later item whose address the code computes in R12.
    CallRegister {
        target: usize,
    },
}

impl Item {
    pub(super) fn size(&self, set: Set) -> u32 {
        match self {
            Item::Code(bytes) => bytes.len() as u32,
            Item::Branch { .. } | Item::Call { .. } => 4,
            Item::CallRegister { .. } => match set {
                Set::A32 => 8,
                Set::T32 => 6,
            },
        }
    }
}

pub(super) fn register(random: &mut Random) -> u32 {
    random.pick(&[0, 1, 2, 8, 9])
}

/// A register of the instructions with 16 bits.
fn low(random: &mut Random) -> u32 {
    random.below(3)
}

pub(super) fn a32(word: u32) -> Vec<u8> {
    word.to_le_bytes().to_vec()
}

pub(super) fn t16(halfword: u32) -> Vec<u8> {
    (halfword as u16).to_le_bytes().to_vec()
}

pub(super) fn t32(first: u32, second: u32) -> Vec<u8> {
    (first | second << 16).to_le_bytes().to_vec()
}

/// An instruction with the same fields in both sets.
pub(super) fn coprocessor(set: Set, word: u32) -> Vec<u8> {
    match set {
        Set::A32 => a32(0xe000_0000 | word),
        Set::T32 => t32(0xe000 | word >> 16, word & 0xffff),
    }
}

/// The second operand of an A32 instruction, with its I bit.
fn operand(random: &mut Random) -> u32 {
    let rm = register(random);
    match random.below(8) {
        0..=2 => 0x0200_0000 | random.below(3),
        // Constants with a rotation, whose highest bit is the carry of a logical operation.
        3 => 0x0200_0000 | random.pick(&[0x0102, 0x0106, 0x02ff, 0x0480, 0x0101]),
        4 => rm | random.below(32) << 7 | random.below(4) << 5,
        5 => rm | register(random) << 8 | random.below(4) << 5 | 0x10,
        _ => rm,
    }
}

/// A data-processing instruction, with flags if `flags` is set.
pub(super) fn operation(random: &mut Random, set: Set, flags: bool) -> Vec<u8> {
    let (rd, rn) = (register(random), register(random));
    let flag_bit = u32::from(flags);
    match set {
        Set::A32 => {
            if random.one_in(12) {
                // mul rd, rn, rm
                return a32(0xe000_0090 | flag_bit << 20 | rd << 16 | low(random) << 8 | rn);
            }
            let opcode = random.pick(&[0, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6, 7, 12, 13, 13, 14, 15]);
            let fields = opcode << 21 | flag_bit << 20 | rn << 16 | rd << 12;
            a32(0xe000_0000 | fields | operand(random))
        }
        Set::T32 if flags && random.one_in(2) => {
            let (rd, rn, rm) = (low(random), low(random), low(random));
            t16(match random.below(8) {
                // movs, adds and subs with a constant
                0 => 0x2000 | rd << 8 | random.below(3),
                1 => 0x3000 | rd << 8 | random.below(3),
                2 => 0x3800 | rd << 8 | random.below(3),
                // adds and subs with three registers or a short constant
                3 => 0x1800 | random.below(4) << 9 | rm << 6 | rn << 3 | rd,
                // lsls, lsrs and asrs with a constant
                4 => random.below(3) << 11 | random.pick(&[0, 1, 31]) << 6 | rn << 3 | rd,
                // The others have the first operand as their destination.
                _ => {
                    let opcode = random.pick(&[0, 1, 2, 3, 4, 5, 5, 6, 6, 7, 9, 12, 13, 14, 15]);
                    0x4000 | opcode << 6 | rn << 3 | rd
                }
            })
        }
        Set::T32 => {
            let opcode = random.pick(&[0, 1, 2, 3, 4, 8, 8, 10, 10, 11, 11, 13, 13, 14]);
            // orr and orn without a first operand are mov and mvn.
            let rn = if matches!(opcode, 2 | 3) && random.one_in(2) {
                15
            } else {
                rn
            };
            wide_operation(random, opcode, flag_bit, (rd, rn))
        }
    }
}

/// A data-processing instruction with 32 bits.
fn wide_operation(
    random: &mut Random,
    opcode: u32,
    flag_bit: u32,
    (rd, rn): (u32, u32),
) -> Vec<u8> {
    let first = opcode << 5 | flag_bit << 4 | rn;
    if random.one_in(3) {
        return t32(0xf000 | first, rd << 8 | random.below(3));
    }
    let shift = if random.one_in(3) {
        random.below(8) << 12 | random.below(16) << 4
    } else {
        0
    };
    t32(0xea00 | first, shift | rd << 8 | register(random))
}

/// tst, teq, cmp or cmn, mostly without a shift.
pub(super) fn comparison(random: &mut Random, set: Set) -> Vec<u8> {
    let rn = register(random);
    if random.one_in(12) {
        // vcmp.f32 s0, s1 or s0; vmrs apsr_nzcv, fpscr
        let mut code = coprocessor(set, 0x0eb4_0a40 | random.below(2) << 5);
        code.extend(coprocessor(set, 0x0ef1_fa10));
        return code;
    }
    match set {
        Set::A32 => {
            let opcode = random.pick(&[8, 8, 9, 10, 10, 10, 10, 11]);
            a32(0xe010_0000 | opcode << 21 | rn << 16 | operand(random))
        }
        Set::T32 if random.one_in(3) => {
            // cmp rn, #constant
            t16(0x2800 | low(random) << 8 | random.below(3))
        }
        Set::T32 => {
            // and, eor, sub and add with R15 as the destination
            let opcode = random.pick(&[0, 0, 4, 13, 13, 13, 13, 8]);
            wide_operation(random, opcode, 1, (15, rn))
        }
    }
}

/// An instruction that reads flags.
pub(super) fn reader(random: &mut Random, set: Set) -> Vec<u8> {
    let rd = register(random);
    match (random.below(4), set) {
        // mrs rd, apsr
        (0, Set::A32) => a32(0xe10f_0000 | rd << 12),
        (0, Set::T32) => t32(0xf3ef, 0x8000 | rd << 8),
        // adc, sbc or rsc
        (1, Set::A32) => {
            let opcode = random.pick(&[5, 6, 7]);
            a32(0xe000_0000 | opcode << 21 | register(random) << 16 | rd << 12 | operand(random))
        }
        (1, Set::T32) => {
            let opcode = random.pick(&[10, 11]);
            let rn = register(random);
            wide_operation(random, opcode, 0, (rd, rn))
        }
        (_, Set::A32) => {
            let condition = random.below(14);
            let mut code = if random.one_in(6) {
                access(random, set)
            } else {
                let flags = random.one_in(6);
                operation(random, set, flags)
            };
            code[3] = code[3] & 0x0f | (condition << 4) as u8;
            code
        }
        (_, Set::T32) => {
            // it, and an instruction that sets flags outside of the block only
            let condition = random.below(14);
            let mut code = t16(0xbf08 | condition << 4);
            code.extend(match random.below(4) {
                0 => access(random, set),
                1 => t16(0x2800 | low(random) << 8 | random.below(3)),
                2 => t16(0x3000 | low(random) << 8 | random.below(3)),
                _ => operation(random, set, false),
            });
            code
        }
    }
}

/// ldr or str rd, [base, #offset]
pub(super) fn access(random: &mut Random, set: Set) -> Vec<u8> {
    let (load, rd, offset) = (random.below(2), register(random), random.below(64) << 2);
    match set {
        Set::A32 => a32(0xe580_0000 | load << 20 | BASE << 16 | rd << 12 | offset),
        Set::T32 => t32(0xf8c0 | load << 4 | BASE, rd << 12 | offset),
    }
}

fn program(random: &mut Random, set: Set) -> Vec<Item> {
    let length = 3 + random.below(16) as usize;
    let items = (0..length).map(|index| match random.below(12) {
        0..=3 => Item::Code(comparison(random, set)),
        4 | 5 => Item::Code(operation(random, set, true)),
        6 | 7 => Item::Code(reader(random, set)),
        8 => Item::Code(operation(random, set, false)),
        9 if random.one_in(2) => Item::Code(access(random, set)),
        _ => Item::Branch {
            condition: random.below(14),
            // Every second branch closes a loop.
            target: if random.one_in(2) {
                random.below(index as u32 + 1) as usize
            } else {
                index + 1 + random.below((length - index) as u32) as usize
            },
        },
    });
    let mut items: Vec<Item> = items.collect();
    // The last branch of the program leads back to its first instruction or to itself.
    let target = if random.one_in(2) { 0 } else { length };
    items.push(Item::Branch {
        condition: 14,
        target,
    });
    items
}

pub(super) fn assemble(set: Set, items: &[Item]) -> Vec<u8> {
    let mut starts = vec![CODE];
    for item in items {
        starts.push(starts[starts.len() - 1] + item.size(set));
    }
    let mut code = Vec::new();
    for (item, &at) in items.iter().zip(&starts) {
        match item {
            Item::Code(bytes) => code.extend(bytes),
            Item::Branch { condition, target } if set == Set::T32 && *condition == 14 => {
                code.extend(long_branch(at, starts[*target], false));
            }
            Item::Branch { condition, target } => {
                code.extend(branch(set, *condition, at, starts[*target]));
            }
            Item::Call { target } if set == Set::T32 => {
                code.extend(long_branch(at, starts[*target], true));
            }
            Item::Call { target } => {
                let mut call = branch(set, 14, at, starts[*target]);
                call[3] |= 1;
                code.extend(call);
            }
            Item::CallRegister { target } => {
                code.extend(call_through_register(set, at, starts[*target]));
            }
        }
    }
    code
}

/// add r12, pc, #distance; blx r12
fn call_through_register(set: Set, from: u32, to: u32) -> Vec<u8> {
    match set {
        Set::A32 => {
            // The constant has 8 bits, rotated right by 30.
            let words = (to - from - 8) / 4;
            assert!(words < 1 << 8);
            [a32(0xe28f_cf00 | words), a32(0xe12f_ff3c)].concat()
        }
        Set::T32 => {
            let pc = (from + 4) & !3;
            // Bit 0 selects the instruction set.
            let distance = (to | 1) - pc;
            assert!(distance < 1 << 11);
            // Bits 8 to 10 of the distance are in bits 12 to 14 of the instruction.
            let fields = (distance & 0x700) << 4 | distance & 0xff;
            [t32(0xf20f, 0x0c00 | fields), t16(0x47e0)].concat()
        }
    }
}

/// b.w or bl of the T32 set.
fn long_branch(from: u32, to: u32, is_call: bool) -> Vec<u8> {
    let offset = to.wrapping_sub(from + 4) >> 1;
    let sign = offset >> 23 & 1;
    let inner = |bit: u32| (offset >> bit ^ sign ^ 1) & 1;
    let link = u32::from(is_call) << 14;
    t32(
        0xf000 | sign << 10 | offset >> 11 & 0x3ff,
        0x9000 | link | inner(22) << 13 | inner(21) << 11 | offset & 0x7ff,
    )
}

/// Compares programs that `program` makes with the interpreter. `prepare` changes the
/// state in which they start. Returns the number of instructions that ran natively.
pub(super) fn run_programs(
    (set, seed, cases): (Set, u64, u32),
    program: impl Fn(&mut Random, Set) -> Vec<Item>,
    prepare: impl Fn(&mut TestEnv, &mut Random),
) -> u64 {
    const VALUES: [u32; 8] = [0, 1, 2, 3, u32::MAX, 1 << 31, i32::MAX as u32, 0x4000_0000];
    println!("seed {seed:#x}");
    let mut random = Random::new(seed);
    let mut native = 0;
    for case in 0..cases {
        let profile = match set {
            Set::A32 => random.pick(&profiles()[..4]),
            Set::T32 => random.pick(&profiles()[..2]),
        };
        let mut env = start(profile, &mut random);
        env.cpu.cpsr.t = set == Set::T32;
        for register in [0, 1, 2, 8, 9] {
            if !random.one_in(4) {
                env.cpu.regs[register] = random.pick(&VALUES);
            }
        }
        env.cpu.regs[BASE as usize] = match random.below(8) {
            // The first accesses are in the RAM below the page.
            0 => READ_ONLY - random.below(16) * 4,
            1 => 0xffff_0000,
            _ => RAM_BASE + 0x2000,
        };
        prepare(&mut env, &mut random);
        let code = assemble(set, &program(&mut random, set));
        env.load(CODE, &code);
        let mut session = Session::new(env);
        if random.one_in(4) {
            session.jit.set_baseline_host();
        }
        for slice in 0..4 {
            let most = random.pick(&[8, 40, 40, 300]);
            let budget = 1 + random.below(most);
            // A conditional store does not fault each time, and native code keeps the event.
            session.each(|env| env.event = None);
            session.run(budget, &|| {
                format!(
                    "case {case}, slice {slice} of {budget}: {set:?} on {:?} {code:02x?}",
                    profile.isa
                )
            });
        }
        native += session.jit.stats().native_instructions;
    }
    println!("{native} instructions ran natively");
    native
}

#[test]
fn flags_of_a32_programs_match_the_interpreter() {
    let native = run_programs((Set::A32, 0xa32_f1a6, 15_000), program, |_, _| {});
    assert!(native > 1_000_000, "{native}");
}

#[test]
fn flags_of_t32_programs_match_the_interpreter() {
    let native = run_programs((Set::T32, 0x732_f1a6, 15_000), program, |_, _| {});
    assert!(native > 1_000_000, "{native}");
}
