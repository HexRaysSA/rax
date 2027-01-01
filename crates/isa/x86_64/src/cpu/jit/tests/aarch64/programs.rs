//! Random programs in native code and in the interpreter.
//!
//! Single instructions agree in the census. Programs add what lies between
//! instructions: flags that a later instruction overwrites, renamed registers,
//! cached operands, branches, and native code that continues behind a call of
//! the interpreter. Every flag has to agree, also the undefined ones.
//!
//! `RAX_PROGRAM_SEED` and `RAX_PROGRAM_COUNT` replace the defaults.

use vm_memory::{Bytes, GuestAddress};

use super::super::census::differential::{Random, prepare};
use super::super::census::encodings::{Map, generate};
use super::super::census::machine::{Direct, Machine, Mode};
use super::{Pair, Stop};
use crate::cpu::X86_64Vcpu;

const SEED: u64 = 0x5EED_2026;
/// Programs per seed. The debug profile of the tests runs them in seconds.
const SCALAR_PROGRAMS: u64 = 1000;
const MIXED_PROGRAMS: u64 = 500;
/// Backward branches do not occur, so this only bounds broken programs.
const LIMIT: u64 = 1000;
/// Distance between two programs. No program reaches this size.
const SPACING: u64 = 0x100;

pub(in super::super) fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |text| {
        text.parse().expect("the setting is a decimal number")
    })
}

/// Code addresses of `mode` and one behind the last. Compilation reads up to a
/// page ahead, which marks the translation of the page behind the window as
/// accessed.
pub(super) fn code_window(mode: Mode) -> (u64, u64) {
    match mode {
        Mode::Long | Mode::Protected32 => (0x10_0000, 0x1F_F000),
        Mode::Real16 | Mode::Virtual8086 => (0x4000, 0x8000),
    }
}

impl Random {
    pub(super) fn below(&mut self, count: usize) -> usize {
        (self.next() % count as u64) as usize
    }

    pub(super) fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len())]
    }

    pub(super) fn one_in(&mut self, count: usize) -> bool {
        self.below(count) == 0
    }
}

/// Generator of scalar instructions with arbitrary operands.
pub(super) struct Scalar {
    pub(super) mode: Mode,
    pub(super) random: Random,
}

impl Scalar {
    /// ModR/M operand with the bytes that belong to it. Bases point to mapped
    /// memory unless the program has changed them.
    fn operand(&mut self, reg: u8, memory: bool) -> Vec<u8> {
        let reg = (reg & 7) << 3;
        if !memory {
            return vec![0xC0 | reg | self.random.below(8) as u8];
        }
        let displacement = (self.random.next() as u8) & 0x7F;
        if self.mode.is_16_bit() {
            // [bx+si], [bp+di], [si], [di], [bx], each with a displacement.
            let rm = self.random.pick(&[4, 5, 7]);
            return vec![0x40 | reg | rm, displacement];
        }
        match self.random.below(4) {
            0 => vec![0x40 | reg | self.random.pick(&[3, 5, 6, 7]), displacement],
            1 => vec![reg | self.random.pick(&[3, 6, 7])],
            // Stack pointer with a displacement.
            2 => vec![0x44 | reg, 0x24, displacement],
            // Absolute address inside the data page.
            _ if self.mode == Mode::Protected32 => {
                let mut bytes = vec![reg | 5];
                let address = self.mode.data() as u32 + u32::from(displacement);
                bytes.extend_from_slice(&address.to_le_bytes());
                bytes
            }
            _ => vec![0x44 | reg, 0x23, displacement & 0x3F],
        }
    }

    fn bytes(&mut self, count: usize) -> Vec<u8> {
        let value = self.random.operand();
        value.to_le_bytes()[..count].to_vec()
    }

    /// An instruction with a VEX or XOP prefix: CMPccXADD, BMI1, BMI2 or TBM.
    fn extension(&mut self, memory: bool) -> Vec<u8> {
        let wide = self.mode == Mode::Long && self.random.one_in(2);
        // The third operand is one of EAX to EDI.
        let third = !self.random.next() as u8 & 0x38 | 0x40;
        let payload = u8::from(wide) << 7 | third;
        let reg = self.random.next() as u8;
        let (map, prefix, opcode, reg) = match self.random.below(6) {
            0 | 1 if self.mode == Mode::Long => {
                let condition = self.random.below(16) as u8;
                let mut code = vec![0xC4, 0xE2, payload | 1, 0xE0 | condition];
                code.extend(self.operand(reg, true));
                return code;
            }
            // BLSR, BLSMSK and BLSI.
            2 => (0xE2, 0, 0xF3, 1 + self.random.below(3) as u8),
            // ANDN; BZHI, PEXT and PDEP; BEXTR, SHLX, SARX and SHRX.
            3 => (0xE2, 0, 0xF2, reg),
            4 => (0xE2, self.random.pick(&[0, 2, 3]), 0xF5, reg),
            5 => (0xE2, self.random.below(4) as u8, 0xF7, reg),
            _ => {
                let (opcode, reg) = match self.random.below(9) as u8 {
                    7 => (0x02, 1),
                    8 => (0x02, 6),
                    index => (0x01, 1 + index),
                };
                let mut code = vec![0x8F, 0xE9, payload, opcode];
                code.extend(self.operand(reg, memory));
                return code;
            }
        };
        let mut code = vec![0xC4, map, payload | prefix, opcode];
        code.extend(self.operand(reg, memory));
        code
    }

    /// One instruction, sometimes with an undefined encoding.
    pub(super) fn instruction(&mut self) -> Vec<u8> {
        let word = self.random.one_in(5);
        let rex = if self.mode == Mode::Long && !self.random.one_in(3) {
            // Bases keep REX.B clear so that they stay pointers.
            Some(0x40 | self.random.pick(&[0u8, 0, 4, 8, 8, 0xC, 1, 9, 5]))
        } else {
            None
        };
        let memory = self.random.one_in(3) && rex.is_none_or(|rex| rex & 1 == 0);
        let wide = rex.is_some_and(|rex| rex & 8 != 0);
        // The prefix selects the size that is not the default of the mode.
        let immediate = if wide || self.mode.is_16_bit() == word {
            4
        } else {
            2
        };
        let mut code = Vec::new();
        let reg = self.random.next() as u8;
        let lock = memory && self.random.one_in(6);
        let mut lockable = false;
        if !self.mode.is_16_bit() && self.random.one_in(24) {
            return self.extension(memory);
        }
        match self.random.below(24) {
            0..=4 => {
                // ADD, OR, ADC, SBB, AND, SUB, XOR, CMP.
                let operation = self.random.below(8) as u8;
                let form = self.random.below(6) as u8;
                code.push((operation << 3) | form);
                match form {
                    0..=3 => code.extend(self.operand(reg, memory)),
                    4 => code.extend(self.bytes(1)),
                    _ => code.extend(self.bytes(immediate)),
                }
                lockable = form < 2 && operation != 7;
            }
            5 | 6 => {
                let form = self.random.pick(&[0x80, 0x81, 0x83]);
                code.push(form);
                code.extend(self.operand(reg, memory));
                code.extend(self.bytes(if form == 0x81 { immediate } else { 1 }));
                lockable = reg & 7 != 7;
            }
            7..=9 => {
                // Rotates and shifts by an immediate, one or CL.
                let form = self.random.pick(&[0xC0, 0xC1, 0xD0, 0xD1, 0xD2, 0xD3]);
                code.push(form);
                code.extend(self.operand(reg, memory));
                if form < 0xD0 {
                    code.push(self.random.next() as u8);
                }
            }
            10 => {
                // TEST, NOT, NEG, MUL, IMUL, DIV, IDIV.
                let form = 0xF6 + self.random.below(2) as u8;
                code.push(form);
                code.extend(self.operand(reg, memory));
                if reg & 7 < 2 {
                    code.extend(self.bytes(if form == 0xF7 { immediate } else { 1 }));
                }
                lockable = matches!(reg & 7, 2 | 3);
            }
            11 => {
                // INC, DEC and PUSH.
                let form = 0xFE + self.random.below(2) as u8;
                let reg = self.random.pick(&[0, 1, if form == 0xFF { 6 } else { 0 }]);
                code.push(form);
                code.extend(self.operand(reg, memory));
                lockable = reg < 2;
            }
            12 | 13 => {
                // TEST, XCHG, MOV.
                code.push(0x84 + self.random.below(8) as u8);
                code.extend(self.operand(reg, memory));
            }
            14 => {
                if self.random.one_in(2) {
                    code.push(self.random.pick(&[0x69, 0x6B]));
                    code.extend(self.operand(reg, memory));
                    let size = if code[0] == 0x69 { immediate } else { 1 };
                    code.extend(self.bytes(size));
                } else {
                    // LEA needs a memory operand.
                    code.push(0x8D);
                    code.extend(self.operand(reg, true));
                }
            }
            15 => code.push(self.random.pick(&[
                0x90, 0x91, 0x95, 0x98, 0x99, 0x9C, 0x9D, 0x9E, 0x9F, 0xF5, 0xF8, 0xF9, 0xFC, 0x50,
                0x51, 0x55, 0x58, 0x59, 0x5A,
            ])),
            16 => {
                // String instructions with a small count.
                if self.random.one_in(2) {
                    code.push(self.random.pick(&[0xF2, 0xF3]));
                }
                code.push(
                    self.random
                        .pick(&[0xA4, 0xA5, 0xA6, 0xA7, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF]),
                );
                // The repeat prefix precedes REX.
                let count = (self.random.next() as u32 & 0xF).to_le_bytes();
                let size = if self.mode.is_16_bit() { 2 } else { 4 };
                let mut all = vec![0xB9];
                all.extend(&count[..size]);
                all.append(&mut code);
                return all;
            }
            17 => {
                // SETcc, CMOVcc.
                let form = self.random.pick(&[0x40, 0x90]) | self.random.below(16) as u8;
                code.extend([0x0F, form]);
                code.extend(self.operand(reg, memory));
            }
            18 => {
                // MOVZX, MOVSX, IMUL, BSF, BSR, TZCNT, LZCNT, POPCNT.
                let form = self
                    .random
                    .pick(&[0xB6, 0xB7, 0xBE, 0xBF, 0xAF, 0xBC, 0xBD, 0xB8, 0xBC, 0xBD]);
                let mut all = Vec::new();
                if form == 0xB8 || (matches!(form, 0xBC | 0xBD) && self.random.one_in(2)) {
                    all.push(0xF3);
                }
                all.extend(rex);
                all.extend([0x0F, form]);
                all.extend(self.operand(reg, memory));
                return all;
            }
            19 => {
                // BT, BTS, BTR, BTC.
                if self.random.one_in(2) {
                    code.extend([0x0F, self.random.pick(&[0xA3, 0xAB, 0xB3, 0xBB])]);
                    code.extend(self.operand(reg, false));
                } else {
                    let reg = 4 + self.random.below(4) as u8;
                    code.extend([0x0F, 0xBA]);
                    code.extend(self.operand(reg, memory));
                    code.push(self.random.next() as u8);
                    lockable = reg != 4;
                }
            }
            20 => {
                // SHLD, SHRD.
                let form = self.random.pick(&[0xA4, 0xA5, 0xAC, 0xAD]);
                code.extend([0x0F, form]);
                code.extend(self.operand(reg, memory));
                if form & 1 == 0 {
                    code.push(self.random.next() as u8);
                }
            }
            21 => {
                // CMPXCHG, XADD, CMPXCHG8B and CMPXCHG16B.
                let form = self.random.pick(&[0xB0, 0xB1, 0xC0, 0xC1, 0xC7]);
                code.extend([0x0F, form]);
                if form == 0xC7 {
                    code.extend(self.operand(1, true));
                } else {
                    code.extend(self.operand(reg, memory));
                }
                lockable = true;
            }
            22 => {
                // MOV immediates and BSWAP.
                match self.random.below(3) {
                    0 => {
                        code.push(0xB0 | self.random.below(3) as u8);
                        code.extend(self.bytes(1));
                    }
                    1 => {
                        code.push(0xC7);
                        code.extend(self.operand(0, memory));
                        code.extend(self.bytes(immediate));
                    }
                    _ => code.extend([0x0F, 0xC8 | self.random.below(3) as u8]),
                }
            }
            _ => {
                // Short forward branches, also into the middle of the next
                // instruction.
                code.push(0x70 | self.random.below(16) as u8);
                code.push(self.random.below(7) as u8);
                return code;
            }
        }
        let mut all = Vec::new();
        if lock && lockable {
            all.push(0xF0);
        }
        if word {
            all.push(0x66);
        }
        all.extend(rex);
        all.append(&mut code);
        all
    }
}

/// Encodings of the census, restricted to those that continue behind
/// themselves.
pub(super) struct Mixed {
    scout: Machine,
    maps: Vec<Vec<Vec<u8>>>,
    random: Random,
}

/// Whether two executions of `insn` can give different results, or change the
/// execution environment of the rest of the program.
fn is_unsuitable(insn: &[u8]) -> bool {
    let skip = insn
        .iter()
        .take_while(|byte| matches!(byte, 0x66 | 0xF2 | 0xF3 | 0x48))
        .count();
    let (map1, opcode, modrm) = match insn[skip..] {
        [0x0F, opcode, modrm, ..] => (true, opcode, modrm),
        // REX2 selects the second map with its highest payload bit.
        [0xD5, payload, opcode, modrm, ..] => (payload & 0x80 != 0, opcode, modrm),
        [opcode, modrm, ..] => (false, opcode, modrm),
        _ => return true,
    };
    if map1 {
        // Descriptor tables, control registers, MSRs, time and random numbers.
        matches!(
            opcode,
            0x00 | 0x01 | 0x06 | 0x20..=0x23 | 0x30..=0x37 | 0xA1 | 0xA9 | 0xAE | 0xB2 | 0xB4 | 0xB5
        ) || opcode == 0xC7 && modrm >> 3 & 7 != 1
    } else {
        // Segment registers, far transfers and the interrupt flag.
        matches!(
            opcode,
            0x07 | 0x17 | 0x1F | 0x8E | 0x9D | 0xC4 | 0xC5 | 0xCA..=0xCF | 0xF4 | 0xFA | 0xFB
        ) || opcode == 0xFF && matches!(modrm >> 3 & 7, 2..=5)
    }
}

impl Mixed {
    pub(super) fn new(mode: Mode, seed: u64) -> Self {
        let maps = Map::ALL
            .into_iter()
            // The interpreter is no reference for some EVEX encodings, which
            // only the census knows.
            .filter(|map| *map != Map::Evex)
            .map(|map| generate(map, mode))
            .filter(|encodings| !encodings.is_empty())
            .collect();
        Self {
            scout: Machine::new(mode),
            maps,
            random: Random(seed),
        }
    }

    /// Continue with the instructions for `seed`.
    pub(super) fn restart(&mut self, seed: u64) {
        self.random = Random(seed);
    }

    pub(super) fn instruction(&mut self) -> Vec<u8> {
        loop {
            let map = self.random.below(self.maps.len());
            let encoding = self.random.below(self.maps[map].len());
            let insn = &self.maps[map][encoding];
            if is_unsuitable(insn) {
                continue;
            }
            if let Direct::Retired(length @ 1..=15) = self.scout.step(insn)
                && (length as usize) <= insn.len()
            {
                return insn[..length as usize].to_vec();
            }
        }
    }
}

/// Prints its program if that panics, as `RAX_JIT_VERIFY` does.
struct Running<'a> {
    pc: u64,
    state: u64,
    instructions: &'a [Vec<u8>],
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let (pc, state) = (self.pc, self.state);
            println!(
                "program state={state} pc={pc:#x}\n{}",
                hex(self.instructions)
            );
        }
    }
}

/// Run `count` programs from `instruction` and compare the machines.
pub(super) fn compare(
    mode: Mode,
    seed: u64,
    count: u64,
    configure: fn(&mut X86_64Vcpu),
    mut instruction: impl FnMut() -> Vec<u8>,
) {
    let mut pair = machines(mode, configure);
    let mut random = Random(seed ^ 0xC0DE);
    let (first, last) = code_window(mode);
    let mut pc = first;
    let mut retired = 0;
    for program in 0..count {
        let length = 3 + random.below(14);
        let instructions: Vec<_> = (0..length).map(|_| instruction()).collect();
        if pc + SPACING > last {
            pair = machines(mode, configure);
            pc = first;
        }
        let state = random.next() & 0xFF;
        let running = Running {
            pc,
            state,
            instructions: &instructions,
        };
        let (stop, found) = run_program(&mut pair, pc, state, configure, &instructions);
        drop(running);
        if !found.is_empty() {
            let shorter = minimize(mode, pc, state, configure, instructions.clone());
            panic!(
                "{} seed={seed} program={program} state={state} pc={pc:#x} {stop:?}\n\
                 {found:#?}\n{}\nshortest program that differs:\n{}",
                mode.name(),
                hex(&instructions),
                hex(&shorter)
            );
        }
        retired += stop.retired;
        pc += SPACING;
        if stop.reason != "end" {
            // A fault can leave different translations behind.
            pair = machines(mode, configure);
        }
    }
    println!(
        "[programs] {} seed={seed} programs={count} retired={retired}",
        mode.name()
    );
    assert!(retired > count);
}

/// Run one program at `pc` in both machines. NOPs separate it from the HLT
/// behind it, because branches can go into the middle of an instruction.
///
/// Results do not count if the program overwrites itself, because it then has
/// no end, or if it changes page tables without an invalidation, because each
/// machine may then use the old translations for as long as it likes.
fn run_program(
    pair: &mut Pair,
    pc: u64,
    state: u64,
    configure: fn(&mut X86_64Vcpu),
    instructions: &[Vec<u8>],
) -> (Stop, Vec<String>) {
    let mut code = instructions.concat();
    code.extend([0x90; 8]);
    assert!(code.len() < SPACING as usize);
    pair.load_random(pc, &code);
    pair.both(|machine| {
        prepare(machine, pc, state);
        configure(&mut machine.cpu);
    });
    let tables = page_tables(&pair.direct);
    let (mut stop, mut found) = pair.run(LIMIT);
    let mut after = vec![0; code.len()];
    pair.direct
        .memory
        .read_slice(&mut after, GuestAddress(pc))
        .expect("the code is mapped");
    if after != code || page_tables(&pair.direct) != tables {
        stop.reason = "overwritten".to_string();
        found.clear();
    }
    (stop, found)
}

const PAGE_TABLES: std::ops::Range<u64> = 0x1000..0x4000;
const PRESENT: u64 = 1;
const ACCESSED: u64 = 0x20;
const DIRTY: u64 = 0x40;

/// Two new machines for programs that run after `configure`.
///
/// `RAX_JIT_VERIFY` copies the page of an operand before the instruction can
/// fault, which may mark its translation as accessed. It restores the pages that
/// a run has written to, and one of them can be a page table whose entries the
/// run has marked. All of them are accessed and dirty from the beginning then.
pub(super) fn machines(mode: Mode, configure: fn(&mut X86_64Vcpu)) -> Pair {
    let mut pair = Pair::new(mode);
    configure(&mut pair.native.cpu);
    if mode == Mode::Long && pair.native.cpu.jit_host.verify {
        pair.both(|machine| {
            for address in PAGE_TABLES.step_by(8).map(GuestAddress) {
                let entry: u64 = machine.memory.read_obj(address).expect("a mapped table");
                if entry & PRESENT != 0 {
                    machine
                        .memory
                        .write_obj(entry | ACCESSED | DIRTY, address)
                        .expect("a mapped table");
                }
            }
        });
    }
    pair
}

/// Entries of the page tables without their accessed and dirty bits. Only
/// 64-bit code uses paging.
pub(super) fn page_tables(machine: &Machine) -> Vec<u64> {
    if machine.mode != Mode::Long {
        return Vec::new();
    }
    let entry = |address| -> u64 {
        let entry: u64 = machine
            .memory
            .read_obj(GuestAddress(address))
            .expect("a mapped table");
        entry & !(ACCESSED | DIRTY)
    };
    PAGE_TABLES.step_by(8).map(entry).collect()
}

/// Remove instructions as long as the machines still disagree. The result is
/// the whole program if it only fails after the ones before it.
fn minimize(
    mode: Mode,
    pc: u64,
    state: u64,
    configure: fn(&mut X86_64Vcpu),
    mut instructions: Vec<Vec<u8>>,
) -> Vec<Vec<u8>> {
    let mut index = 0;
    while index < instructions.len() {
        let removed = instructions.remove(index);
        let mut pair = machines(mode, configure);
        let (_, found) = run_program(&mut pair, pc, state, configure, &instructions);
        if found.is_empty() {
            instructions.insert(index, removed);
            index += 1;
        }
    }
    instructions
}

/// One line per instruction.
pub(super) fn hex(instructions: &[Vec<u8>]) -> String {
    let line = |bytes: &Vec<u8>| {
        let bytes: Vec<_> = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        format!("    {}\n", bytes.join(" "))
    };
    instructions.iter().map(line).collect()
}

/// Compare scalar programs on CPUs that `configure` has changed.
pub(super) fn compare_scalar(mode: Mode, count: u64, configure: fn(&mut X86_64Vcpu)) {
    let seed = setting("RAX_PROGRAM_SEED", SEED);
    let mut generator = Scalar {
        mode,
        random: Random(seed),
    };
    let count = setting("RAX_PROGRAM_COUNT", count);
    compare(mode, seed, count, configure, || generator.instruction());
}

fn compare_mixed(mode: Mode) {
    let seed = setting("RAX_PROGRAM_SEED", SEED);
    let mut generator = Mixed::new(mode, seed);
    let count = setting("RAX_PROGRAM_COUNT", MIXED_PROGRAMS);
    compare(mode, seed, count, |_| {}, || generator.instruction());
}

#[test]
fn mode64_scalar_programs_match_the_interpreter() {
    compare_scalar(Mode::Long, SCALAR_PROGRAMS, |_| {});
}

#[test]
fn mode32_scalar_programs_match_the_interpreter() {
    compare_scalar(Mode::Protected32, SCALAR_PROGRAMS, |_| {});
}

#[test]
fn mode16_scalar_programs_match_the_interpreter() {
    compare_scalar(Mode::Real16, SCALAR_PROGRAMS, |_| {});
}

#[test]
fn mode64_mixed_programs_match_the_interpreter() {
    compare_mixed(Mode::Long);
}

#[test]
fn mode32_mixed_programs_match_the_interpreter() {
    compare_mixed(Mode::Protected32);
}

#[test]
fn mode16_mixed_programs_match_the_interpreter() {
    compare_mixed(Mode::Real16);
}
