//! Random programs in which the special cases of the compiler meet.
//!
//! The other random tests look at one part of the compiler at a time. The
//! programs here have accesses with common bases, exclusive pairs, IT blocks,
//! calls, table branches, loops, changes of the interrupt masks and of the
//! data order, and callouts next to each other, in A32 and in T32 code. They
//! run as [`Session`]s: one runtime for many budgets, with changes of the
//! state and of the code between them.

use super::differential::{Random, profiles, randomize};
use super::env::{RAM_BASE, RAM_SIZE, TestEnv};
use super::sessions::{PROGRAM, PROGRAM_SIZE, Session, handle_event, is_in_program};
use super::windows::{BASES, base_address, instruction as a32_instruction};
use crate::aarch32::cpu::ProcessorMode;
use crate::aarch32::jit::RegionStats;
use rax_core::guest::Aarch32Isa;

const IRQ_AND_FIQ: u32 = 0xc0;
/// The base register of 16-bit accesses.
const LOW_BASE: u32 = 7;
/// Core registers for data.
const DATA_REGISTERS: u32 = 7;
/// Most instructions of an IT block.
const IT_LIMIT: u32 = 4;

/// Consecutive instructions that no branch of the program goes into.
enum Item {
    Code(Vec<u16>),
    /// A branch to the start of an item, with a condition or `None` for BL.
    Branch {
        condition: Option<u32>,
        target: usize,
    },
    /// CBZ or CBNZ over a few of the following items.
    CompareBranch {
        register: u32,
        target: usize,
    },
    /// TBB or TBH with four targets after it.
    Table {
        half: bool,
        targets: [usize; 4],
    },
}

impl Item {
    fn size(&self, thumb: bool) -> u32 {
        match self {
            Item::Code(halfwords) => halfwords.len() as u32 * 2,
            Item::Branch { condition, .. } if thumb && condition.is_some() => 2,
            Item::Branch { .. } => 4,
            Item::CompareBranch { .. } => 2,
            // AND, the branch and its table
            Item::Table { half, .. } => 8 + if *half { 8 } else { 4 },
        }
    }
}

fn wide(first: u32, second: u32) -> Vec<u16> {
    vec![first as u16, second as u16]
}

fn a32(word: u32) -> Vec<u16> {
    vec![word as u16, (word >> 16) as u16]
}

/// The offset of an access of `size` bytes, below `limit`.
fn offset(random: &mut Random, size: u32, limit: u32) -> u32 {
    let range = if random.one_in(5) { limit } else { 96 };
    let offset = random.below(range);
    if random.one_in(8) {
        offset
    } else {
        offset & !(size - 1)
    }
}

/// A 16-bit access of one or more registers.
fn t16_access(random: &mut Random) -> Vec<u16> {
    let load = random.below(2) << 11;
    let rt = random.below(DATA_REGISTERS);
    let base = LOW_BASE << 3;
    let halfword = match random.below(7) {
        // LDR and STR with an immediate offset, of a word, byte and halfword
        0 => 0x6000 | load | random.below(32) << 6 | base | rt,
        1 => 0x7000 | load | random.below(32) << 6 | base | rt,
        2 => 0x8000 | load | random.below(32) << 6 | base | rt,
        // from the stack pointer
        3 => 0x9000 | load | rt << 8 | random.below(48),
        // with a register offset: all eight kinds
        4 => 0x5000 | random.below(8) << 9 | random.below(DATA_REGISTERS) << 6 | base | rt,
        // PUSH and POP
        5 => 0xb400 | load | 1 + random.below(127),
        // LDM and STM
        _ => 0xc000 | load | LOW_BASE << 8 | 1 + random.below(127),
    };
    vec![halfword as u16]
}

/// A 32-bit access of a core register or of several.
fn t32_access(random: &mut Random) -> Vec<u16> {
    let rn = random.pick(&BASES);
    let load = random.below(2) << 4;
    let rt = random.below(DATA_REGISTERS);
    // The size field and the sign bit of the first halfword.
    let (size, bytes) = random.pick(&[(2 << 5, 4), (2 << 5, 4), (1 << 5, 2), (0, 1)]);
    let is_signed = load != 0 && bytes != 4 && random.one_in(2);
    let kind = 0xf800 | size | load | u32::from(is_signed) << 8 | rn;
    match random.below(7) {
        0 | 1 => wide(kind | 1 << 7, rt << 12 | offset(random, bytes, 1024)),
        2 => {
            // Offset, unprivileged, pre-indexed and post-indexed.
            let mode = random.pick(&[0b1100, 0b1110, 0b1111, 0b1101, 0b1011, 0b1001]);
            wide(kind, rt << 12 | mode << 8 | offset(random, bytes, 256))
        }
        3 => {
            let rm = random.below(DATA_REGISTERS);
            wide(kind, rt << 12 | random.below(4) << 4 | rm)
        }
        4 => {
            // LDRD and STRD
            let mode = random.pick(&[0b1100, 0b1000, 0b1110, 0b0110, 0b0010]);
            let first = 0xe840 | (mode & 0b1100) << 5 | (mode & 0b10) << 4 | load | rn;
            let second = rt << 12 | (rt + 1) % DATA_REGISTERS << 8;
            wide(first, second | offset(random, 4, 256) >> 2)
        }
        _ => {
            // LDM and STM, up and down
            let direction = random.pick(&[0xe880, 0xe900]);
            let list = 3 | random.below(1 << DATA_REGISTERS);
            wide(direction | random.below(2) << 5 | load | rn, list)
        }
    }
}

/// Data processing that changes a base, the data or the flags.
fn thumb_data(random: &mut Random) -> Vec<u16> {
    let base = random.pick(&BASES);
    let [rd, rn, rm] = [(); 3].map(|()| random.below(DATA_REGISTERS));
    let halfword = match random.below(12) {
        // add.w and sub.w base, base, #imm
        0 => {
            let operation = random.pick(&[0xf100, 0xf1a0]);
            return wide(operation | base, base << 8 | random.below(128));
        }
        // adds and subs of the low base
        1 => random.pick(&[0x3000, 0x3800]) | LOW_BASE << 8 | random.below(64),
        // mov between the bases
        2 => {
            let source = random.pick(&[LOW_BASE, BASES[0], BASES[3]]);
            let target = random.pick(&[LOW_BASE, base]);
            0x4600 | (target & 8) << 4 | source << 3 | target & 7
        }
        // movw and movt
        3 => {
            let address = RAM_BASE + 0x2000 + random.below(0x1100);
            let first = 0xf240 | (address >> 11 & 1) << 10 | address >> 12 & 15;
            let second = (address & 0xff) | (address >> 8 & 7) << 12 | base << 8;
            return wide(first, second);
        }
        4 => return wide(0xf2c0, base << 8 | RAM_BASE >> 16),
        // adds and subs of registers
        5 => random.pick(&[0x1800, 0x1a00]) | rm << 6 | rn << 3 | rd,
        // cmp rn, #imm
        6 => 0x2800 | rn << 8 | random.below(4),
        // The sixteen operations with two low registers, some with the carry.
        7 | 8 => 0x4000 | random.below(16) << 6 | rn << 3 | rd,
        // add base, rm
        9 => 0x4400 | (base & 8) << 4 | rm << 3 | base & 7,
        // lsls, lsrs and asrs by a constant
        10 => random.below(3) << 11 | random.below(32) << 6 | rn << 3 | rd,
        // bfi rd, rn, #lsb, #width
        _ => {
            let lsb = random.below(24);
            let msb = lsb + random.below(8);
            let fields = (lsb & 0x1c) << 10 | rd << 8 | (lsb & 3) << 6 | msb;
            return wide(0xf360 | rn, fields);
        }
    };
    vec![halfword as u16]
}

/// A load or store of extension registers, or an operation on them. The
/// words are those of the A32 generator, whose T32 forms differ in the first
/// byte.
fn thumb_vector_access(random: &mut Random) -> Vec<u16> {
    loop {
        let word = a32_instruction(random);
        let is_simd = matches!(word >> 24, 0xf2 | 0xf4);
        let is_vfp = word >> 26 & 3 == 3 && word >> 9 & 7 == 5;
        if !is_simd && !is_vfp {
            continue;
        }
        let word = match word >> 24 {
            0xf2 => word & 0x00ff_ffff | 0xef00_0000,
            0xf4 => word & 0x00ff_ffff | 0xf900_0000,
            _ => word & 0x0fff_ffff | 0xe000_0000,
        };
        return wide(word >> 16, word);
    }
}

/// An exclusive load, up to three instructions on registers, and the store of
/// the same bytes. CLREX follows if the store might not run.
fn exclusive_pair(random: &mut Random, thumb: bool) -> Vec<u16> {
    let rn = random.pick(&BASES);
    let size = random.below(4);
    let rt = 2 * random.below(3);
    let value = 2 * random.below(3);
    let rd = (value + 3) % DATA_REGISTERS;
    let between = random.below(3);
    let condition = random.one_in(4).then(|| random.below(14));
    let mut code = Vec::new();
    if !thumb {
        code.extend(a32(0xe190_0f9f | rn << 16 | rt << 12 | size << 21));
        for _ in 0..between {
            // add rt, rt, #imm
            code.extend(a32(0xe280_0000 | rt << 16 | rt << 12 | random.below(9)));
        }
        let store = 0x0180_0f90 | rn << 16 | rd << 12 | value | size << 21;
        code.extend(a32(condition.unwrap_or(14) << 28 | store));
        if condition.is_some() {
            code.extend(a32(0xf57f_f01f));
        }
        return code;
    }
    let word_offset = random.below(8);
    // Halfword, byte and doubleword have the same order as in A32.
    let (load, store) = match size {
        0 => (
            (0xe850 | rn, 0x0f00 | rt << 12 | word_offset),
            (0xe840 | rn, value << 12 | rd << 8 | word_offset),
        ),
        1 => (
            (0xe8d0 | rn, 0x007f | rt << 12 | (rt + 1) << 8),
            (0xe8c0 | rn, 0x0070 | value << 12 | (value + 1) << 8 | rd),
        ),
        _ => {
            let kind = if size == 2 { 4 } else { 5 };
            (
                (0xe8d0 | rn, 0x0f0f | rt << 12 | kind << 4),
                (0xe8c0 | rn, 0x0f00 | value << 12 | kind << 4 | rd),
            )
        }
    };
    code.extend(wide(load.0, load.1));
    for _ in 0..between {
        // adds rt, #imm
        code.push((0x3000 | rt << 8 | random.below(9)) as u16);
    }
    if let Some(condition) = condition {
        code.push((0xbf08 | condition << 4) as u16);
    }
    code.extend(wide(store.0, store.1));
    if condition.is_some() {
        code.extend(wide(0xf3bf, 0x8f2f));
    }
    code
}

/// An instruction that the interpreter runs for some states or always.
fn system(random: &mut Random, thumb: bool, exclusives: bool) -> Vec<u16> {
    let rt = random.below(DATA_REGISTERS);
    let rn = random.pick(&BASES);
    if !thumb {
        let word = match random.below(8) {
            // mcr and mrc p15, 0, rt, c13, c0, 2
            0 => 0xee0d_0f50 | rt << 12,
            1 => 0xee1d_0f50 | rt << 12,
            // cpsie and cpsid
            2 => 0xf108_0000 | random.below(2) << 18 | random.below(8) << 6,
            // mrs rt, cpsr
            3 => 0xe10f_0000 | rt << 12,
            // msr cpsr_f, rt
            4 => 0xe128_f000 | rt,
            // setend
            5 => 0xf101_0000 | random.below(2) << 9,
            6 if exclusives => 0xe190_0f9f | rn << 16 | rt << 12,
            7 if exclusives => 0xe180_0f90 | rn << 16 | rt << 12 | (rt + 1) % DATA_REGISTERS,
            _ => 0xf57f_f01f,
        };
        return a32(word);
    }
    match random.below(8) {
        0 => wide(0xee0d, 0x0f50 | rt << 12),
        1 => wide(0xee1d, 0x0f50 | rt << 12),
        2 => vec![(0xb660 | random.below(2) << 4 | random.below(8)) as u16],
        3 => wide(0xf3ef, 0x8000 | rt << 8),
        4 => wide(0xf380 | rt, 0x8800),
        5 => vec![(0xb650 | random.below(2) << 3) as u16],
        6 if exclusives => wide(0xe850 | rn, 0x0f00 | rt << 12 | random.below(4)),
        7 if exclusives => {
            let rd = (rt + 1) % DATA_REGISTERS;
            wide(0xe840 | rn, rt << 12 | rd << 8 | random.below(4))
        }
        _ => wide(0xf3bf, 0x8f2f),
    }
}

/// IT and the instructions of its block.
fn it_block(random: &mut Random, has_vectors: bool) -> Vec<u16> {
    let count = 1 + random.below(IT_LIMIT);
    let condition = random.below(16);
    // The low bits of the conditions after the first one, a one and zeros.
    let mask = (random.below(8) << 1 | 1) << (IT_LIMIT - count) & 15;
    let mut code = vec![(0xbf00 | condition << 4 | mask) as u16];
    for _ in 0..count {
        code.extend(match random.below(6) {
            0 | 1 => t16_access(random),
            2 => t32_access(random),
            3 if has_vectors => thumb_vector_access(random),
            _ => thumb_data(random),
        });
    }
    code
}

/// What the program of a session can use.
#[derive(Clone, Copy, Debug)]
struct Kind {
    thumb: bool,
    /// The core has Advanced SIMD.
    vectors: bool,
    /// Exclusive accesses that are not in pairs. In shared memory a store
    /// without its load can fail once in native code and not in the
    /// interpreter.
    exclusives: bool,
}

fn item(random: &mut Random, kind: Kind, index: usize, count: usize) -> Item {
    let later = |random: &mut Random| index + 1 + random.below(4) as usize;
    let anywhere = |random: &mut Random| random.below(count as u32) as usize;
    match random.below(24) {
        0 | 1 => Item::Branch {
            condition: Some(random.below(15)),
            target: anywhere(random),
        },
        2 => Item::Branch {
            condition: Some(random.below(14)),
            target: later(random),
        },
        3 => Item::Branch {
            condition: None,
            target: anywhere(random),
        },
        // bx lr
        4 if kind.thumb => Item::Code(vec![0x4770]),
        4 => Item::Code(a32(0xe12f_ff1e)),
        5 | 6 if kind.thumb => Item::CompareBranch {
            register: random.below(8),
            target: later(random),
        },
        7 if kind.thumb => Item::Table {
            half: random.one_in(2),
            targets: [(); 4].map(|()| later(random)),
        },
        8 | 9 => Item::Code(exclusive_pair(random, kind.thumb)),
        10 | 11 => Item::Code(system(random, kind.thumb, kind.exclusives)),
        12..=14 if kind.thumb => Item::Code(it_block(random, kind.vectors)),
        15 if kind.thumb && kind.vectors => Item::Code(thumb_vector_access(random)),
        16..=18 if kind.thumb => Item::Code(t16_access(random)),
        19..=21 if kind.thumb => Item::Code(t32_access(random)),
        _ if kind.thumb => Item::Code(thumb_data(random)),
        _ => loop {
            let word = a32_instruction(random);
            let is_exclusive = word >> 28 != 15 && word & 0x0f80_00f0 == 0x0180_0090;
            if kind.exclusives || !is_exclusive {
                break Item::Code(a32(word));
            }
        },
    }
}

/// The bytes of a program that starts at [`PROGRAM`].
fn assemble(items: &[Item], thumb: bool, random: &mut Random) -> Vec<u8> {
    let mut addresses = vec![PROGRAM];
    for item in items {
        addresses.push(addresses[addresses.len() - 1] + item.size(thumb));
    }
    let mut halfwords: Vec<u16> = Vec::new();
    for (item, &address) in items.iter().zip(&addresses) {
        let distance = |target: usize| {
            let pc = address + if thumb { 4 } else { 8 };
            let target = addresses[target.min(items.len() - 1)];
            target.wrapping_sub(pc)
        };
        match *item {
            Item::Code(ref code) => halfwords.extend(code),
            Item::Branch { condition, target } if !thumb => {
                let opcode = match condition {
                    Some(condition) => condition << 28 | 0x0a00_0000,
                    None => 0xeb00_0000,
                };
                halfwords.extend(a32(opcode | distance(target) >> 2 & 0x00ff_ffff));
            }
            Item::Branch {
                condition: None,
                target,
            } => {
                let halves = distance(target) >> 1;
                let sign = halves >> 31;
                let first = 0xf000 | sign << 10 | halves >> 11 & 0x3ff;
                halfwords.extend(wide(first, 0xf800 | halves & 0x7ff));
            }
            Item::Branch {
                condition: Some(14),
                target,
            } => halfwords.push((0xe000 | distance(target) >> 1 & 0x7ff) as u16),
            Item::Branch {
                condition: Some(condition),
                target,
            } => {
                let halves = distance(target) >> 1 & 0xff;
                halfwords.push((0xd000 | condition << 8 | halves) as u16);
            }
            Item::CompareBranch { register, target } => {
                // The branch reaches from 4 to 130 bytes ahead.
                let halves = (distance(target) as i32).clamp(0, 126) as u32 >> 1;
                let opcode = 0xb100 | random.below(2) << 11;
                let fields = (halves & 0x20) << 4 | (halves & 0x1f) << 3 | register;
                halfwords.push((opcode | fields) as u16);
            }
            Item::Table { half, targets } => {
                let register = random.below(DATA_REGISTERS);
                // and.w r6, register, #3
                halfwords.extend(wide(0xf000 | register, 0x0603));
                halfwords.extend(wide(0xe8df, 0xf006 | u32::from(half) << 4));
                // The entries count from the end of the branch, which is
                // four bytes after the start of the item.
                let entry = |target| (distance(target).wrapping_sub(4) >> 1) as u16;
                if half {
                    halfwords.extend(targets.map(entry));
                } else {
                    let [first, second, third, fourth] = targets.map(entry);
                    halfwords.extend([second << 8 | first & 0xff, fourth << 8 | third & 0xff]);
                }
            }
        }
    }
    halfwords
        .iter()
        .flat_map(|halfword| halfword.to_le_bytes())
        .collect()
}

/// A program that fills the space for it.
fn program(random: &mut Random, kind: Kind) -> Vec<u8> {
    let count = 40;
    let mut items: Vec<Item> = Vec::new();
    let mut size = 0;
    while items.len() < count {
        let item = item(random, kind, items.len(), count);
        size += item.size(kind.thumb);
        if size > PROGRAM_SIZE - 8 {
            break;
        }
        items.push(item);
    }
    let last = items.len();
    for item in &mut items {
        if let Item::Branch { target, .. } = item {
            *target %= last;
        }
    }
    items.push(Item::Branch {
        condition: Some(14),
        target: 0,
    });
    assemble(&items, kind.thumb, random)
}

/// These programs for the tests of another CPU that runs them in its AArch32 state.
/// It has RAM where [`TestEnv`] has it.
pub(crate) struct Programs(Random);

impl Programs {
    /// The address and the size of the RAM, whose last page is for reading only.
    pub(crate) const RAM: (u32, u32) = (RAM_BASE, RAM_SIZE);
    /// The address and the size of the space for a program.
    pub(crate) const SPACE: (u32, u32) = (PROGRAM, PROGRAM_SIZE);

    pub(crate) fn new(seed: u64) -> Self {
        Programs(Random::fixed(seed))
    }

    pub(crate) fn program(&mut self, thumb: bool) -> Vec<u8> {
        let kind = Kind {
            thumb,
            vectors: true,
            exclusives: true,
        };
        program(&mut self.0, kind)
    }

    pub(crate) fn registers(&mut self) -> [u32; 15] {
        new_registers(&mut self.0)
    }
}

/// Values for all registers: addresses in the bases, small numbers in most of the
/// others.
fn new_registers(random: &mut Random) -> [u32; 15] {
    let mut registers = [0; 15];
    for (index, register) in registers.iter_mut().enumerate() {
        *register = if random.one_in(6) {
            random.operand()
        } else {
            random.below(64)
        };
        if BASES.contains(&(index as u32)) || index as u32 == LOW_BASE {
            *register = base_address(random);
        }
    }
    registers[13] &= !3;
    registers
}

/// Gives all registers new values.
fn refresh_registers(session: &mut Session, random: &mut Random) {
    let registers = new_registers(random);
    session.each(|env| env.cpu.regs[..15].copy_from_slice(&registers));
}

fn change_state(session: &mut Session, random: &mut Random, kind: Kind) {
    match random.below(8) {
        0 => {
            let big_endian = random.one_in(3);
            session.each(|env| env.cpu.cpsr.e = big_endian);
        }
        1 => {
            // Interrupts that the CPU masks are pending from now on.
            let masked = session.expected.cpu.cpsr.to_u32() & IRQ_AND_FIQ;
            let pending = masked & random.word();
            session.each(|env| env.interrupts = pending);
        }
        2 => {
            let strict = random.one_in(3);
            session.each(|env| env.cpu.cp15.sctlr.set_a(strict));
        }
        3 => {
            let mode = random.pick(&[
                ProcessorMode::User,
                ProcessorMode::Supervisor,
                ProcessorMode::System,
                ProcessorMode::Irq,
            ]);
            session.each(|env| {
                env.interrupts = 0;
                env.set_mode(mode);
            });
        }
        4 => {
            let bytes = program(random, kind);
            session.each(|env| env.store_code(PROGRAM, &bytes));
        }
        5 => {
            // One instruction becomes a NOP.
            let address = PROGRAM + random.below(PROGRAM_SIZE / 4) * 4;
            let nops: u32 = if kind.thumb { 0xbf00_bf00 } else { 0xe320_f000 };
            session.each(|env| env.store_code(address, &nops.to_le_bytes()));
        }
        _ => refresh_registers(session, random),
    }
}

fn run_session(random: &mut Random, label: &str) -> RegionStats {
    let thumb = random.one_in(2);
    let profile = random.pick(&profiles()[..if thumb { 2 } else { 5 }]);
    let shared = random.one_in(3);
    let kind = Kind {
        thumb,
        vectors: matches!(profile.isa, Aarch32Isa::V7A | Aarch32Isa::V8A32),
        exclusives: !shared,
    };
    let mut env = TestEnv::with_profile(profile);
    randomize(&mut env, random);
    env.shared = shared;
    env.exchanges = random.one_in(2);
    env.set_fixup(random.one_in(4));
    if random.one_in(2) {
        env.set_mode(ProcessorMode::Supervisor);
    }
    env.cpu.cpsr.t = thumb;
    env.load(PROGRAM, &program(random, kind));
    env.cpu.regs[15] = PROGRAM;

    let mut session = Session::new(env);
    // The runtime's own comparison must accept each of these programs, too.
    session.jit.set_verify(random.one_in(4));
    refresh_registers(&mut session, random);
    for step in 0..60 {
        let budget = match random.below(4) {
            0 => 1 + random.below(4),
            _ => 1 + random.below(300),
        };
        session.run(budget, &|| {
            let isa = profile.isa;
            format!("{label} step {step} budget {budget}: {isa:?} {kind:?}")
        });
        if session.expected.event.is_some() {
            session.each(|env| {
                handle_event(env);
                // The handler runs with the interrupts masked.
                env.cpu.cpsr.i = true;
                env.cpu.cpsr.f = true;
            });
            refresh_registers(&mut session, random);
        }
        if random.one_in(3) {
            change_state(&mut session, random, kind);
        }
        let is_lost = !is_in_program(&session.expected) || session.expected.cpu.cpsr.t != thumb;
        if is_lost || random.one_in(6) {
            session.each(|env| {
                env.cpu.regs[15] = PROGRAM;
                env.cpu.cpsr.it_state = 0;
                env.cpu.cpsr.t = thumb;
            });
        }
    }
    session.jit.stats()
}

#[test]
fn mixed_programs_match_the_interpreter() {
    const SEED: u64 = 0xa32_3143;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut total = RegionStats::default();
    for case in 0..400 {
        let stats = run_session(&mut random, &format!("seed {SEED:#x} case {case}"));
        total.native_instructions += stats.native_instructions;
        total.callouts += stats.callouts;
        total.compiled += stats.compiled;
        total.invalidated += stats.invalidated;
        total.verified_instructions += stats.verified_instructions;
    }
    println!("{total:?}");
    assert!(total.native_instructions > 100_000, "{total:?}");
    assert!(total.verified_instructions > 20_000, "{total:?}");
    assert!(total.callouts > 1_000, "{total:?}");
    assert!(total.invalidated > 500, "{total:?}");
}
