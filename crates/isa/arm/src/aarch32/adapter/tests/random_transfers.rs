//! Random loads and stores around the ends of pages, in native regions against
//! the interpreter.
//!
//! The pages are apart in physical memory, and some of them are read-only,
//! privileged, unmapped or hold the code. The encodings include UNPREDICTABLE
//! ones. A fault ends a batch, and the program goes on after the instruction.

use super::native::{
    FIRST_LEVEL, RAM_SIZE, READ_ONLY_PAGE, SECOND_LEVEL, SMALL_PAGE, memory, write_tables,
    write_words,
};
use super::*;
use crate::aarch32::jit::RegionJit;
use crate::aarch32::system::cp15::Cpacr;

/// AP[2:0] = 0b001: no access in User mode.
const PRIVILEGED_PAGE: u32 = 0x12;
/// The descriptors of the virtual pages from [`FIRST_PAGE`] on.
const DESCRIPTORS: [u32; 7] = [
    0x1_9000 | SMALL_PAGE,
    0x1_6000 | SMALL_PAGE,
    0x1_c000 | READ_ONLY_PAGE,
    0x1_9000 | SMALL_PAGE,
    0x1_a000 | PRIVILEGED_PAGE,
    0,
    0x1_6000 | SMALL_PAGE,
];
const FIRST_PAGE: u32 = 0x1_2000;
/// The code follows words that stores over the start of its page can reach.
const START: u32 = CODE as u32 + 0x100;
/// Accesses of one program, each at an address of its own.
const SITES: usize = 5;
/// Passes of the loop, each at the next address.
const PASSES: u32 = 72;
/// Instructions of a program at most, for one that branches backwards.
const LONGEST: u64 = 6_000;

const COUNT: u32 = 10;
const BASE: u32 = 4;
const INDEX: u32 = 9;

/// xorshift64*.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn word(&mut self) -> u32 {
        (self.next() >> 32) as u32
    }

    fn below(&mut self, limit: u32) -> u32 {
        ((u64::from(self.word()) * u64::from(limit)) >> 32) as u32
    }

    fn one_in(&mut self, count: u32) -> bool {
        self.below(count) == 0
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len() as u32) as usize]
    }

    /// A register that an access may change.
    fn data(&mut self) -> u32 {
        self.pick(&[0, 1, 2, 3, 5, 6, 7, 8, BASE, 11])
    }
}

/// An A32 load or store at [`BASE`].
fn a32_transfer(random: &mut Random) -> u32 {
    let word = random.word();
    let condition = match random.below(4) {
        0 => word >> 28 << 28,
        _ => 0xe000_0000,
    };
    // 0b1111 is another set of encodings.
    let condition = condition.min(0xe000_0000);
    let (rt, rn) = (random.data() << 12, BASE << 16);
    let small = random.below(16);
    match random.below(9) {
        // LDR, STR, LDRB, STRB and the unprivileged ones.
        0 | 1 => {
            let offset = match random.one_in(2) {
                true => small,
                false => 1 << 25 | random.below(4) << 7 | INDEX,
            };
            // A load to the PC would leave the program.
            let is_store = word >> 20 & 1 == 0;
            let rt = if is_store && random.one_in(8) {
                0xf000
            } else {
                rt
            };
            condition | 0x0400_0000 | word & 0x01f0_0000 | rn | rt | offset
        }
        // Halfwords, signed bytes and pairs.
        2 | 3 => {
            let operation = random.pick(&[0xb0, 0xd0, 0xf0]);
            let offset = match word >> 22 & 1 {
                1 => small,
                _ => INDEX,
            };
            condition | word & 0x01f0_0000 | rn | rt | operation | offset
        }
        4 | 5 => {
            let is_load = word >> 20 & 1 == 1;
            let excluded = 1 << COUNT | 1 << INDEX | u32::from(is_load) << 15;
            // Banked registers only once in a while.
            let user = u32::from(random.one_in(8)) << 22;
            condition | 0x0800_0000 | word & 0x01b0_ffff & !excluded | user | rn
        }
        6 => {
            let size = random.below(4) << 21;
            match random.below(5) {
                0 | 1 => condition | 0x0190_0f9f | size | rn | rt,
                2 | 3 => condition | 0x0180_0f90 | size | rn | rt | random.data(),
                _ => condition | 0x0100_0090 | word & 1 << 22 | rn | rt | random.data(),
            }
        }
        7 => {
            let count = 1 + random.below(8);
            condition | 0x0c00_0a00 | word & 0x01f0_f100 | rn | count
        }
        _ => {
            let rm = random.pick(&[15, 13, INDEX]);
            0xf400_0000 | word & 0x00e0_fff0 | rn | rm
        }
    }
}

/// A T32 or T16 load or store at [`BASE`], in the order of its halfwords.
fn thumb_transfer(random: &mut Random) -> Vec<u16> {
    let word = random.word();
    let rt = random.data() << 12;
    let small = random.below(16);
    let is_load = word >> 20 & 1 == 1;
    let excluded = 1 << COUNT | 1 << INDEX | u32::from(is_load) << 15 | 1 << 13;
    let word = match random.below(8) {
        0 | 1 => {
            // Signed or unsigned bytes and halfwords, and words.
            let kind = word & 0x0170_0000 | BASE << 16 | rt;
            let kind = if kind >> 21 & 3 == 2 {
                kind & !(1 << 24)
            } else {
                kind
            };
            let offset = match random.below(3) {
                0 => 0x0080_0000 | small,
                1 => random.below(4) << 4 | INDEX,
                _ => 0x800 | word >> 8 & 7 << 8 | small,
            };
            0xf800_0000 | kind | offset
        }
        2 => {
            // P or W select the pairs.
            let mode = word & 0x01b0_0000 | 1 << (21 + 3 * random.below(2));
            0xe840_0000 | mode | BASE << 16 | rt | random.data() << 8 | small / 4
        }
        3 => {
            let direction = 1 << (23 + random.below(2));
            0xe800_0000 | word & 0x0030_ffff & !excluded | direction | BASE << 16
        }
        4 => {
            // LDREX and STREX, and those of the other sizes.
            let (rt2, rd) = (random.data() << 8, random.data());
            match (random.one_in(2), is_load) {
                (true, true) => 0xe850_0f00 | BASE << 16 | rt | small / 4,
                (true, false) => 0xe840_0000 | BASE << 16 | rt | rt2 | small / 4,
                (false, true) => {
                    let size = random.pick(&[0xf4f, 0xf5f, 0x07f | rt2]);
                    0xe8d0_0000 | BASE << 16 | rt | size
                }
                (false, false) => {
                    let size = random.pick(&[0xf40, 0xf50, 0x070 | rt2]);
                    0xe8c0_0000 | BASE << 16 | rt | size | rd
                }
            }
        }
        5 => 0xec00_0a00 | word & 0x01f0_f100 | BASE << 16 | 1 + random.below(8),
        6 => {
            let rm = random.pick(&[15, 13, INDEX]);
            0xf900_0000 | word & 0x00e0_fff0 | BASE << 16 | rm
        }
        _ => {
            let halfword = match random.below(3) {
                // Immediate offsets of words, bytes and halfwords.
                0 => 0x6000 | word & 0x3800 | (small & 3) << 6 | BASE << 3 | word & 3,
                // Register offsets.
                1 => 0x5000 | word & 0x0e00 | 7 << 6 | BASE << 3 | word & 3,
                _ => 0xc000 | word & 0x08ef | BASE << 8,
            };
            return vec![halfword as u16];
        }
    };
    vec![(word >> 16) as u16, word as u16]
}

/// An address near the end of a page.
fn page_end(random: &mut Random) -> u32 {
    let page = match random.below(8) {
        // The page after it holds the code.
        0 => CODE as u32,
        1 | 2 => FIRST_PAGE + random.below(DESCRIPTORS.len() as u32 + 1) * 0x1000,
        // Everything is accessible.
        _ => FIRST_PAGE + 0x1000,
    };
    page - PASSES / 2 - 8
}

/// MOVW or MOVT with the fields of the A32 encoding.
fn move_half(high: bool, value: u32) -> u32 {
    0xe300_0000 | u32::from(high) << 22 | (value & 0xf000) << 4 | BASE << 12 | value & 0xfff
}

/// The same in T32.
fn thumb_move_half(high: bool, value: u32) -> [u16; 2] {
    let first = 0xf240 | u32::from(high) << 7 | value >> 12 | (value >> 11 & 1) << 10;
    let second = (value >> 8 & 7) << 12 | BASE << 8 | value & 0xff;
    [first as u16, second as u16]
}

fn a32_program(random: &mut Random) -> Vec<u8> {
    let mut words = Vec::new();
    for _ in 0..SITES {
        let base = page_end(random);
        words.push(move_half(false, base & 0xffff));
        words.push(move_half(true, base >> 16));
        words.push(0xe084_400a); // add r4, r4, r10
        if random.one_in(6) {
            words.push(0xf101_0000 | random.below(2) << 9); // setend
        }
        words.push(a32_transfer(random));
        words.push(0xe027_7268); // eor r7, r7, r8, ror #4
    }
    words.push(0xe25a_a001); // subs r10, r10, #1
    let distance = words.len() as u32 + 2;
    words.push(0x1a00_0000 | distance.wrapping_neg() & 0x00ff_ffff);
    words.push(WFI);
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn thumb_program(random: &mut Random) -> Vec<u8> {
    let mut code: Vec<u16> = Vec::new();
    for _ in 0..SITES {
        let base = page_end(random);
        code.extend(thumb_move_half(false, base & 0xffff));
        code.extend(thumb_move_half(true, base >> 16));
        code.push(0x4454); // add r4, r10
        if random.one_in(6) {
            code.push(0xb650 | (random.below(2) << 3) as u16); // setend
        }
        if random.one_in(4) {
            // IT with one instruction.
            code.push(0xbf08 | (random.below(14) << 4) as u16);
        }
        code.extend(thumb_transfer(random));
        code.push(0x4047); // eors r7, r0
    }
    code.extend([0xf1ba, 0x0a01]); // subs.w r10, r10, #1
    let distance = (code.len() as u32 + 2).wrapping_neg();
    code.push(0xd100 | (distance & 0xff) as u16);
    code.push(0xbf30); // wfi
    code.into_iter().flat_map(u16::to_le_bytes).collect()
}

/// The registers and controls that a program starts with.
#[derive(Clone, Debug)]
struct Setup {
    code: Vec<u8>,
    is_thumb: bool,
    is_user: bool,
    checks_alignment: bool,
    /// Another CPU can access the memory.
    is_shared: bool,
    registers: [u32; 12],
}

impl Setup {
    fn random(random: &mut Random) -> Self {
        let is_thumb = random.one_in(2);
        let mut registers = std::array::from_fn(|_| random.word());
        registers[INDEX as usize] = random.below(9);
        registers[COUNT as usize] = PASSES;
        Setup {
            code: if is_thumb {
                thumb_program(random)
            } else {
                a32_program(random)
            },
            is_thumb,
            is_user: random.one_in(2),
            checks_alignment: random.one_in(8),
            is_shared: random.one_in(3),
            registers,
        }
    }

    /// The CPU, and another one that may keep its memory shared.
    fn vcpus(&self, native: bool) -> Vec<Aarch32Vcpu> {
        let mem = memory(&[]);
        let address = GuestAddress(u64::from(START));
        mem.write_slice(&self.code, address).unwrap();
        write_tables(&mem);
        write_words(&mem, SECOND_LEVEL + (FIRST_PAGE >> 12) * 4, &DESCRIPTORS);
        let mut number = 0x9e37_79b9_u32;
        for address in (0x1_6000..RAM_SIZE as u32).step_by(4) {
            number = number.wrapping_mul(0x915f_77f5).wrapping_add(1);
            write_words(&mem, address, &[number.rotate_left(11)]);
        }
        let mut vcpus: Vec<_> = (0..1 + u32::from(self.is_shared))
            .map(|id| Aarch32Vcpu::new(id, mem.clone()))
            .collect();
        let vcpu = &mut vcpus[0];
        vcpu.set_jit_enabled(native);
        vcpu.native.compile_at_once();
        let mut st = state(vcpu);
        st.sregs.ttbr0 = FIRST_LEVEL;
        st.sregs.dacr = 1;
        st.sregs.sctlr |= 1 | u32::from(self.checks_alignment) << 1;
        st.regs.cpsr = if self.is_user { USER_MODE } else { SVC_MODE };
        st.regs.cpsr |= u32::from(self.is_thumb) << 5;
        st.regs.pc = START;
        st.regs.sp = FIRST_PAGE + 0x800;
        st.regs.r[..12].copy_from_slice(&self.registers);
        vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
        vcpu.cpu.cp15.cpacr = Cpacr::from_bits(0xf << 20);
        vcpu.cpu.vfp.fpexc = 1 << 30;
        vcpus
    }
}

/// What a batch leaves behind.
#[derive(PartialEq)]
struct Outcome {
    exit: String,
    pc: u64,
    instructions: u64,
    context: Vec<u8>,
    memory: Vec<u8>,
}

fn run_batch(vcpu: &mut Aarch32Vcpu, budget: u64) -> Outcome {
    let mut attempted = 0;
    let exit = format!("{:?}", vcpu.step_insns(budget, None, &mut attempted));
    // Only the interpreter keeps the size of the last instruction.
    vcpu.cpu.instruction_size = 4;
    let mut memory = vec![0; RAM_SIZE];
    let guest = &vcpu.bridge.mem;
    guest.read_slice(&mut memory, GuestAddress(0)).unwrap();
    Outcome {
        exit,
        pc: vcpu.current_pc(),
        instructions: vcpu.instruction_count(),
        context: vcpu.save_context().unwrap(),
        memory,
    }
}

/// How often the runs of all programs did something.
#[derive(Debug, Default)]
struct Coverage {
    faults: u64,
    finished: u64,
    native: u64,
    system: u64,
    callouts: u64,
    instructions: u64,
}

/// How a batch ended.
enum End {
    Budget,
    /// The program waits for an interrupt.
    Finished,
    /// A branch left the program.
    Left,
    /// The next batch starts after the instruction that failed.
    Fault,
}

/// One program in the interpreter and in native code. The first CPUs run it.
struct Pair<'a> {
    setup: &'a Setup,
    interpreted: Vec<Aarch32Vcpu>,
    native: Vec<Aarch32Vcpu>,
}

impl<'a> Pair<'a> {
    fn new(setup: &'a Setup) -> Self {
        Pair {
            setup,
            interpreted: setup.vcpus(false),
            native: setup.vcpus(true),
        }
    }

    /// Runs the next batch, or describes how the CPUs differ after it.
    fn run(&mut self, budget: u64) -> std::result::Result<End, String> {
        let (interpreted, native) = (&mut self.interpreted[0], &mut self.native[0]);
        let expected = run_batch(interpreted, budget);
        let actual = run_batch(native, budget);
        if expected != actual {
            let bytes = expected.memory.iter().zip(&actual.memory);
            let bytes = bytes.enumerate().filter(|(_, (left, right))| left != right);
            let bytes: Vec<_> = bytes.take(16).collect();
            return Err(format!(
                "interpreter: {} at {:#x} after {}, {:x?}\nnative: {} at {:#x} after {}, {:x?}\n\
                 memory: {bytes:x?}",
                expected.exit,
                expected.pc,
                expected.instructions,
                state(interpreted),
                actual.exit,
                actual.pc,
                actual.instructions,
                state(native),
            ));
        }
        if expected.exit == "Ok(None)" {
            return Ok(End::Budget);
        }
        if expected.exit.contains("Hlt") {
            return Ok(End::Finished);
        }
        let code = &self.setup.code;
        let offset = expected.pc.wrapping_sub(u64::from(START)) as usize;
        if offset >= code.len() {
            return Ok(End::Left);
        }
        let first = u16::from_le_bytes([code[offset], code[offset + 1]]);
        let is_short = self.setup.is_thumb && first < 0xe800;
        let size = if is_short { 2 } else { 4 };
        for cpu in [interpreted, native] {
            // The instruction may be the one of an IT block.
            let mut st = state(cpu);
            st.regs.cpsr &= !0x0600_fc00;
            st.regs.pc = expected.pc as u32 + size;
            cpu.set_state(&CpuState::Aarch32(st)).unwrap();
        }
        Ok(End::Fault)
    }
}

/// The first difference in the last one of these batches.
fn explain(setup: &Setup, budgets: &[u64]) -> String {
    let (last, before) = budgets.split_last().unwrap();
    let difference = (1..=*last).find_map(|budget| {
        let mut pair = Pair::new(setup);
        for &budget in before {
            pair.run(budget).ok()?;
        }
        let difference = pair.run(budget).err()?;
        Some(format!("budgets {before:?} and {budget}: {difference}"))
    });
    difference.unwrap_or_else(|| "only in some runs".into())
}

fn check(case: usize, setup: &Setup, random: &mut Random, coverage: &mut Coverage) {
    let mut pair = Pair::new(setup);
    let mut budgets = Vec::new();
    let mut faults = 0;
    loop {
        let before = pair.interpreted[0].instruction_count();
        if before + faults >= LONGEST {
            break;
        }
        // A shorter batch than these is interpreted.
        let budget = random.pick(&[1, 24, 25, 26, 31, 100, LONGEST, LONGEST, LONGEST]);
        budgets.push(budget);
        match pair.run(budget) {
            Ok(End::Budget) => {
                // An undefined instruction at the vector of these takes one
                // exception after the other, and none retires.
                let is_stuck = pair.interpreted[0].instruction_count() == before;
                if is_stuck && budget == LONGEST {
                    break;
                }
            }
            Ok(End::Fault) => faults += 1,
            Ok(End::Finished) => {
                coverage.finished += 1;
                break;
            }
            Ok(End::Left) => break,
            Err(_) => panic!("case {case}: {}\n{setup:x?}", explain(setup, &budgets)),
        }
    }
    let native = &pair.native[0];
    let stats = native.native.stats();
    coverage.faults += faults;
    coverage.native += stats.native_instructions;
    coverage.system += stats.system;
    coverage.callouts += stats.callouts;
    coverage.instructions += native.instruction_count();
}

/// `RAX_A32_JIT_SEED` and `RAX_A32_JIT_PROGRAMS` replace the seed and the number
/// of programs.
#[test]
fn random_transfers_at_page_ends_match_the_interpreter() {
    let setting = |name: &str, default: u64| {
        std::env::var(name).map_or(default, |value| value.parse().unwrap())
    };
    let seed = setting("RAX_A32_JIT_SEED", 0x9a6e_e4d5);
    let programs = setting("RAX_A32_JIT_PROGRAMS", 250) as usize;
    let mut coverage = Coverage::default();
    for case in 0..programs {
        let number = seed.wrapping_add(case as u64);
        let mut random = Random(number.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let setup = Setup::random(&mut random);
        check(case, &setup, &mut random, &mut coverage);
    }
    println!("seed {seed:#x}: {coverage:?}");
    assert!(coverage.faults > 10 * programs as u64, "{coverage:?}");
    assert!(coverage.finished > programs as u64 / 2, "{coverage:?}");
    if RegionJit::supported() {
        assert!(coverage.native * 2 > coverage.instructions, "{coverage:?}");
    }
}
