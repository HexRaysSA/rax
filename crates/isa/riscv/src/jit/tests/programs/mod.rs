//! Random programs with traps, privilege changes and translation compared with
//! the interpreter after budgets of random size.

mod loops;
mod mixtures;
mod recursion;

use std::sync::Arc;
use std::sync::atomic::Ordering;

use rax_model_riscv::csr::SATP;
use rax_model_riscv::decode::{decode, decode_compressed};
use rax_model_riscv::{Isa, Op, Priv, RiscVConfig, RiscVExit, Xlen, cause};
use rax_smir::optimize::OptLevel;

use super::super::SliceOptions;
use super::super::runtime::{NativeOutcome, Policy, TimeSource};
use super::asm::*;
use super::board::{Board, Controls, DEVICE};
use super::walker::{
    DATA, RAM, RAM_LEN, Random, State, WINDOW, WINDOW_LEN, instructions, seed_or, setting,
};
use super::{config, scatter_accesses};
use crate::cpu::RiscVCpu;
use crate::cpu::checkpoint::CoreContext;
use crate::memory::SATP_MODE_SV39;

const MTVEC: u32 = 0x305;
const MSTATUS: u32 = 0x300;
const MEPC: u32 = 0x341;
const MCAUSE: u32 = 0x342;
const MIP: u32 = 0x344;

/// Machine-mode trap handler. The constants that it loads follow its code.
const HANDLER: u64 = RAM + 0x1000;
const CONSTANTS: i32 = 0x100;
const PROGRAM: u64 = RAM + 0x2000;
const PROGRAM_LEN: usize = 96;
/// Bytes at the program that are compared after every slice.
const CODE_LEN: usize = 0x2000;
/// Budgets that one program runs for. A slice also ends at a trap.
const SLICES: usize = 100;
const EXECUTABLE: std::ops::Range<u64> = RAM..RAM + 0x1_0000;
const PAGE_TABLES: u64 = RAM + 0x30_0000;
const PAGE_TABLES_LEN: usize = 0x5000;

/// Register that holds [`DATA`] when a program starts.
const POINTER: u32 = 14;

const MPP_SHIFT: u32 = 11;
const SUM: u64 = 1 << 18;
const MXR: u64 = 1 << 19;
const PTE_V: u64 = 1;
const PTE_R: u64 = 1 << 1;
const PTE_W: u64 = 1 << 2;
const PTE_X: u64 = 1 << 3;
const PTE_U: u64 = 1 << 4;
const PTE_A: u64 = 1 << 6;
const PTE_D: u64 = 1 << 7;

/// Which driver runs the native hart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Driver {
    /// `run_jit`, which compiles code on its first arrival.
    Run,
    /// `run_native_slice` with single steps in between, as a machine does.
    Slices,
    /// `run_jit` that also compares every region with the interpreter.
    Verified,
}

#[derive(Clone, Copy, Debug)]
struct Setup {
    config: RiscVConfig,
    /// Privilege of the program. Traps always go to machine mode.
    privilege: Priv,
    sv39: bool,
    driver: Driver,
    level: OptLevel,
    /// Let the program store to its own instructions, without `fence.i`.
    modifies_code: bool,
}

/// Skips the trapped instruction. After a failed fetch or an interrupt it
/// restores the initial translation and `mstatus` or drops the interrupt.
fn handler(xlen: Xlen) -> Vec<u32> {
    let load = |rd, base, offset| match xlen {
        Xlen::Rv32 => lw(rd, base, offset),
        Xlen::Rv64 => ld(rd, base, offset),
    };
    let restart = 17;
    let interrupt = 25;
    let branch_to = |from: i32, to: i32| 4 * (to - from);
    let code = vec![
        csrr(31, MCAUSE),
        blt(31, 0, branch_to(1, interrupt)),
        addi(30, 31, -(cause::INSTR_ACCESS_FAULT as i32)),
        beq(30, 0, branch_to(3, restart)),
        addi(30, 31, -(cause::INSTR_PAGE_FAULT as i32)),
        beq(30, 0, branch_to(5, restart)),
        csrr(31, MEPC),
        lhu(30, 31, 0),
        andi(30, 30, 3),
        addi(30, 30, -3),
        sltiu(30, 30, 1),
        slli(30, 30, 1),
        addi(30, 30, 2),
        add(31, 31, 30),
        csrrw(0, MEPC, 31),
        MRET,
        NOP,
        // restart
        auipc(31, 0),
        load(30, 31, CONSTANTS - 4 * restart),
        csrrw(0, MEPC, 30),
        load(30, 31, CONSTANTS + 8 - 4 * restart),
        csrrw(0, u32::from(SATP), 30),
        load(30, 31, CONSTANTS + 16 - 4 * restart),
        csrrw(0, MSTATUS, 30),
        MRET,
        // interrupt
        csrrw(0, MIP, 0),
        MRET,
    ];
    assert_eq!(code[restart as usize], auipc(31, 0));
    assert_eq!(code[interrupt as usize], csrrw(0, MIP, 0));
    code
}

/// Instructions that would disconnect the program from its trap handler.
fn is_excluded(name: &str) -> bool {
    matches!(name, "Csr mtvec" | "Csr medeleg" | "Csr mideleg")
}

/// Encodings to choose from: every instruction, and the common ones again.
struct Pool {
    all: Vec<(u32, u8)>,
    common: Vec<(u32, u8)>,
    /// Start with floating-point numbers around one in registers and memory.
    typical: bool,
    /// Where the programs come from instead, and the XLEN that they are for.
    generator: Option<(Generator, Xlen)>,
}

type Generator = fn(&mut Random, Xlen) -> Vec<u8>;

impl Pool {
    fn new(config: &RiscVConfig) -> Self {
        const COMMON: &[&str] = &[
            "Addi", "Add", "Sub", "Lui", "Auipc", "Andi", "Slli", "Srai", "Mul", "Divu", "Lw",
            "Lbu", "Lh", "Ld", "Sw", "Sb", "Sd", "Flw", "Fld", "Fsd", "FaddD", "FmulS", "Vle",
            "Vse", "Vadd", "Vsetvli", "AmoaddW", "LrW", "ScW", "CmPush", "CmPop",
        ];
        let mut pool = Self {
            all: Vec::new(),
            common: Vec::new(),
            typical: false,
            generator: None,
        };
        for (name, samples) in instructions(config.xlen) {
            if is_excluded(name) {
                continue;
            }
            for sample in samples {
                let insn = &sample.insn;
                let decoded = if insn.len == 2 {
                    decode_compressed(insn.raw as u16, config.xlen, &config.isa)
                } else {
                    decode(insn.raw, config.xlen, &config.isa)
                };
                if decoded.op != insn.op {
                    continue;
                }
                pool.all.push((insn.raw, insn.len));
                if COMMON.contains(&name.as_str()) {
                    pool.common.push((insn.raw, insn.len));
                }
            }
        }
        pool
    }

    /// Integer instructions over four registers with boundary immediates. Most
    /// operands then come from a chain of earlier instructions, which the
    /// optimizer looks through.
    fn integer_chains(config: &RiscVConfig, random: &mut Random) -> Self {
        Self::generated(config, random, integer_word)
    }

    /// Loads and stores close to four addresses, so that several of them share
    /// one translation in native code.
    fn near_accesses(config: &RiscVConfig, random: &mut Random) -> Self {
        Self::generated(config, random, access_word)
    }

    fn generated(
        config: &RiscVConfig,
        random: &mut Random,
        encode: fn(&mut Random) -> u32,
    ) -> Self {
        const WORDS: usize = 600;
        let mut words = Vec::with_capacity(WORDS);
        while words.len() < WORDS {
            let word = encode(random);
            if decode(word, config.xlen, &config.isa).op != Op::Illegal {
                words.push((word, 4));
            }
        }
        Self {
            all: words.clone(),
            common: words,
            typical: false,
            generator: None,
        }
    }

    /// Programs that `generator` makes for `xlen`. They use the data window.
    fn programs(generator: Generator, xlen: Xlen) -> Self {
        Self {
            all: Vec::new(),
            common: Vec::new(),
            typical: false,
            generator: Some((generator, xlen)),
        }
    }

    /// Registers for a program that changes its instructions: more of them hold
    /// encodings and addresses of code.
    fn install_code_values(&self, random: &mut Random, state: &mut State) {
        for value in &mut state.x[1..30] {
            match random.below(4) {
                0 => *value = PROGRAM + (random.below(PROGRAM_LEN as u64) << 2),
                1 => *value = u64::from(self.any(random).0),
                _ => {}
            }
        }
    }

    fn any(&self, random: &mut Random) -> (u32, u8) {
        let pool = if random.one_in(3) {
            &self.all
        } else {
            &self.common
        };
        pool[random.below(pool.len() as u64) as usize]
    }

    /// A program that continues at its start.
    fn program(&self, random: &mut Random, modifies_code: bool) -> Vec<u8> {
        if let Some((generate, xlen)) = self.generator {
            return generate(random, xlen);
        }
        let mut code = Vec::new();
        let mut starts = Vec::new();
        for _ in 0..PROGRAM_LEN {
            let position = code.len() as i32;
            starts.push(position);
            if random.one_in(8) {
                let target = starts[random.below(starts.len() as u64) as usize];
                let (left, right) = (random.below(32) as u32, random.below(32) as u32);
                let word = match random.below(4) {
                    0 => jal(1, 4),
                    1 => beq(left, right, target - position),
                    2 => bne(left, right, 8),
                    _ => blt(left, right, target - position),
                };
                code.extend(word.to_le_bytes());
                continue;
            }
            if random.one_in(6) {
                // Arithmetic destroys pointers, so make new ones.
                let register = 1 + random.below(29) as u32;
                let distance = if modifies_code && random.one_in(2) {
                    0
                } else {
                    DATA - PROGRAM
                };
                code.extend(auipc(register, distance as u32).to_le_bytes());
                continue;
            }
            let (raw, length) = self.any(random);
            code.extend(&raw.to_le_bytes()[..usize::from(length)]);
        }
        let position = code.len() as i32;
        code.extend(jal(0, -position).to_le_bytes());
        code
    }
}

/// An encoding of the integer extensions, which may be reserved. Loads and
/// stores use [`POINTER`].
fn integer_word(random: &mut Random) -> u32 {
    const AMOUNTS: [u32; 12] = [0, 1, 7, 8, 15, 16, 24, 31, 32, 48, 56, 63];
    const IMMEDIATES: [i32; 12] = [
        0, 1, -1, -2, 7, 8, 0xff, -0x100, 0x3ff, 0x7ff, -0x800, -0x400,
    ];
    // funct7 of the base, M, Zba, Zbb, Zbs and Zicond operations.
    const FUNCTIONS: [u32; 12] = [0, 0, 0x20, 0x20, 1, 1, 0x04, 0x05, 0x07, 0x10, 0x30, 0x24];
    // CLZ, CTZ, CPOP, SEXT.B and SEXT.H, then ORC.B, REV8 and BREV8.
    const UNARY: [(u32, u32); 9] = [
        (0x600, 1),
        (0x601, 1),
        (0x602, 1),
        (0x604, 1),
        (0x605, 1),
        (0x287, 5),
        (0x6b8, 5),
        (0x698, 5),
        (0x687, 5),
    ];
    let mut register = || {
        if random.one_in(12) {
            0
        } else {
            10 + random.below(4) as u32
        }
    };
    let (rd, rs1, rs2) = (register(), register(), register());
    let operands = rs1 << 15 | rd << 7;
    let funct3 = random.below(8) as u32;
    let is_word = u32::from(random.one_in(3)) << 3;
    match random.below(12) {
        0..=4 => {
            let funct7 = FUNCTIONS[random.below(12) as usize];
            0x33 | is_word | funct7 << 25 | rs2 << 20 | funct3 << 12 | operands
        }
        5 | 6 => {
            let amount = AMOUNTS[random.below(12) as usize];
            let funct6 = [0, 0, 0x10, 0x18, 0x02, 0x12][random.below(6) as usize];
            let direction = [1, 5][random.below(2) as usize];
            0x13 | is_word | funct6 << 26 | amount << 20 | direction << 12 | operands
        }
        7 | 8 => {
            let immediate = IMMEDIATES[random.below(12) as usize] as u32;
            0x13 | is_word | immediate << 20 | funct3 << 12 | operands
        }
        9 => {
            let (function, funct3) = UNARY[random.below(9) as usize];
            0x13 | function << 20 | funct3 << 12 | operands
        }
        10 => {
            let value = [0x1000, 0x7fff_f000, 0x8000_0000, 0xffff_f000][random.below(4) as usize];
            lui(rd, value)
        }
        _ => {
            let offset = random.below(32) as i32 * 8;
            if random.one_in(2) {
                sw(rs2, POINTER, offset)
            } else {
                0x03 | (offset as u32) << 20 | POINTER << 15 | funct3 << 12 | rd << 7
            }
        }
    }
}

/// An access through [`POINTER`] or one of the three registers behind it, or an
/// instruction that uses its registers. The pointers move in small steps, so
/// ranges start to cross a page and stop doing so.
fn access_word(random: &mut Random) -> u32 {
    const BASES: u64 = 4;
    let base = POINTER + random.below(BASES) as u32;
    let value = 5 + random.below(5) as u32;
    let other = 5 + random.below(5) as u32;
    let mut offset = 8 * (random.below(24) as i32 - 12);
    if random.one_in(8) {
        offset += random.below(8) as i32;
    }
    if random.one_in(12) {
        offset *= 16;
    }
    let immediate = offset as u32;
    let stored = (immediate >> 5 & 0x7f) << 25 | (immediate & 0x1f) << 7;
    match random.below(20) {
        0..=6 => {
            // One load in 16 replaces its own base.
            let rd = if random.one_in(16) { base } else { value };
            let funct3 = random.below(7) as u32;
            0x03 | immediate << 20 | base << 15 | funct3 << 12 | rd << 7
        }
        7..=11 => {
            let funct3 = random.below(4) as u32;
            0x23 | stored | value << 20 | base << 15 | funct3 << 12
        }
        12 | 13 => {
            let funct3 = 2 + random.below(2) as u32;
            0x07 | immediate << 20 | base << 15 | funct3 << 12 | value << 7
        }
        14 | 15 => {
            let funct3 = 2 + random.below(2) as u32;
            0x27 | stored | value << 20 | base << 15 | funct3 << 12
        }
        16 | 17 => addi(base, POINTER, offset / 4),
        18 => {
            // FADD.S or FADD.D with the dynamic rounding mode.
            let format = random.below(2) as u32;
            0x53 | format << 25 | other << 20 | value << 15 | 7 << 12 | value << 7
        }
        _ => match random.below(4) {
            // AMOADD.W, CBO.ZERO, FENCE and DIVU.
            0 => 0x2f | value << 20 | base << 15 | 2 << 12 | other << 7,
            1 => 0x0f | 4 << 20 | base << 15 | 2 << 12,
            2 => 0x0ff0_000f,
            _ => 0x33 | 1 << 25 | other << 20 | value << 15 | 5 << 12 | value << 7,
        },
    }
}

/// Three-level tables that map RAM. Code is identity mapped. The pages of the
/// data window are permuted and have random permissions.
fn page_tables(random: &mut Random, privilege: Priv) -> Vec<u8> {
    let pointer = |table: u64| ((PAGE_TABLES + table * 0x1000) >> 12 << 10) | PTE_V;
    let mut tables = vec![0u64; PAGE_TABLES_LEN / 8];
    tables[(RAM >> 30) as usize] = pointer(1);
    tables[512] = pointer(2);
    tables[512 + 1] = pointer(3);
    let user = if privilege == Priv::User { PTE_U } else { 0 };
    let window = WINDOW >> 12;
    let pages = WINDOW_LEN as u64 >> 12;
    for index in 0..1024u64 {
        let page = (RAM >> 12) + index;
        let entry = if (window..window + pages).contains(&page) {
            let mut flags = PTE_V | PTE_R | PTE_W | user;
            if random.one_in(2) {
                flags |= PTE_A | PTE_D;
            }
            match random.below(16) {
                0 => flags &= !PTE_W,
                1 => flags = (flags | PTE_X) & !(PTE_R | PTE_W),
                2 => flags ^= PTE_U,
                3 => flags = 0,
                _ => {}
            }
            let physical = window + (pages - 1 - (page - window));
            (physical << 10) | flags
        } else {
            (page << 10) | PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | user
        };
        tables[1024 + index as usize] = entry;
    }
    tables
        .iter()
        .flat_map(|entry| entry.to_le_bytes())
        .collect()
}

struct Hart {
    cpu: RiscVCpu,
    controls: Arc<Controls>,
}

impl Hart {
    fn new(setup: &Setup) -> Self {
        let board = Board::new(RAM, RAM_LEN, EXECUTABLE, setup.sv39);
        let controls = board.controls();
        Self {
            cpu: RiscVCpu::new(setup.config, Box::new(board)),
            controls,
        }
    }

    fn load(&mut self, setup: &Setup, program: &[u8], state: &State, tables: &[u8], window: &[u8]) {
        let cpu = &mut self.cpu;
        let satp = if setup.sv39 {
            (SATP_MODE_SV39 << 60) | (PAGE_TABLES >> 12)
        } else {
            0
        };
        let mpp = match setup.privilege {
            Priv::User => 0,
            Priv::Supervisor => 1,
            Priv::Machine => 3,
        };
        let mstatus = (mpp << MPP_SHIFT) | if state.vcsr & 1 != 0 { SUM | MXR } else { 0 };
        self.controls.protected_end.store(0, Ordering::Relaxed);
        cpu.write_memory(HANDLER, &assemble(&handler(setup.config.xlen)))
            .unwrap();
        for (index, constant) in [PROGRAM, satp, mstatus].into_iter().enumerate() {
            let address = HANDLER + CONSTANTS as u64 + 8 * index as u64;
            cpu.write_memory(address, &constant.to_le_bytes()).unwrap();
        }
        cpu.write_memory(PROGRAM, program).unwrap();
        cpu.write_memory(PAGE_TABLES, tables).unwrap();
        cpu.write_memory(WINDOW, window).unwrap();
        let protected_end = if setup.modifies_code {
            PROGRAM
        } else {
            EXECUTABLE.end
        };
        self.controls
            .protected_end
            .store(protected_end, Ordering::Relaxed);
        cpu.csr_write(MTVEC as u16, HANDLER).unwrap();
        cpu.csr_write(MSTATUS as u16, mstatus).unwrap();
        cpu.write_satp(satp);
        cpu.set_privilege(setup.privilege);
        state.install(cpu);
        cpu.set_pc(PROGRAM);
    }

    fn run(&mut self, driver: Driver, level: OptLevel, budget: u64) -> RiscVExit {
        if driver != Driver::Slices {
            let policy = Policy {
                level,
                eager: true,
                verify: driver == Driver::Verified,
                defers_devices: false,
                time: TimeSource::Hart,
                continues_in_handlers: false,
                deliver: RiscVCpu::deliver_trap,
            };
            return self.cpu.run_regions(budget, &policy);
        }
        self.controls
            .admits
            .store(budget % 2 == 0, Ordering::Relaxed);
        let mut remaining = budget;
        while remaining != 0 {
            let run = self
                .cpu
                .run_native_slice(remaining, &SliceOptions::default());
            assert!(run.consumed <= remaining);
            remaining -= run.consumed;
            match run.outcome {
                NativeOutcome::Boundary | NativeOutcome::Device(_) => {}
                NativeOutcome::Exit(exit) => return exit,
                NativeOutcome::Interpret if remaining == 0 => break,
                NativeOutcome::Interpret => {
                    remaining -= 1;
                    let exit = self.cpu.step();
                    if exit != RiscVExit::Continue {
                        return exit;
                    }
                }
            }
        }
        RiscVExit::Continue
    }

    fn bytes(&self, address: u64, length: usize) -> Vec<u8> {
        let mut bytes = vec![0; length];
        self.cpu.read_memory(address, &mut bytes).unwrap();
        bytes
    }

    fn observe(&self, exit: RiscVExit) -> Observation {
        Observation {
            exit,
            state: self.cpu.checkpoint_state(),
            code: self.bytes(PROGRAM, CODE_LEN),
            window: self.bytes(WINDOW, WINDOW_LEN),
            tables: self.bytes(PAGE_TABLES, PAGE_TABLES_LEN),
            device_writes: self.controls.device_writes.lock().unwrap().len(),
            device_reads: self.controls.device_reads.load(Ordering::Relaxed),
        }
    }

    fn restore(&mut self, before: &Observation) {
        before.state.clone().install_architectural(&mut self.cpu);
        let protected_end = self.controls.protected_end.swap(0, Ordering::Relaxed);
        self.cpu.write_memory(PROGRAM, &before.code).unwrap();
        self.controls
            .protected_end
            .store(protected_end, Ordering::Relaxed);
        self.cpu.write_memory(WINDOW, &before.window).unwrap();
        self.cpu.write_memory(PAGE_TABLES, &before.tables).unwrap();
        self.controls
            .device_reads
            .store(before.device_reads, Ordering::Relaxed);
        self.controls
            .device_writes
            .lock()
            .unwrap()
            .truncate(before.device_writes);
        self.cpu.invalidate_jit_fast_tlb();
    }
}

/// Everything that both harts must agree on.
#[derive(PartialEq)]
struct Observation {
    exit: RiscVExit,
    state: CoreContext,
    code: Vec<u8>,
    window: Vec<u8>,
    tables: Vec<u8>,
    device_writes: usize,
    device_reads: u64,
}

impl Observation {
    fn differences(&self, direct: &Self) -> String {
        let (left, right) = (
            format!("{:#x?}", self.state),
            format!("{:#x?}", direct.state),
        );
        let mut lines = vec![format!(
            "exit {:x?} / {:x?}, code equal {}, window equal {}, tables equal {}, \
             device {:?} / {:?}",
            self.exit,
            direct.exit,
            self.code == direct.code,
            self.window == direct.window,
            self.tables == direct.tables,
            (self.device_writes, self.device_reads),
            (direct.device_writes, direct.device_reads),
        )];
        let differing = left
            .lines()
            .zip(right.lines())
            .enumerate()
            .filter(|(_, (left, right))| left != right)
            .take(12)
            .map(|(line, (left, right))| format!("{line}: {} / {}", left.trim(), right.trim()));
        lines.extend(differing);
        lines.join("\n")
    }
}

/// Repeat a failing slice with growing budgets and describe the first one that
/// differs, with the instructions that lead to it.
fn explain(
    setup: &Setup,
    native: &mut Hart,
    direct: &mut Hart,
    before: &Observation,
    budget: u64,
) -> String {
    for length in 1..=budget {
        native.restore(before);
        direct.restore(before);
        let native_exit = native.run(setup.driver, setup.level, length);
        let direct_exit = direct.cpu.run(length);
        let (left, right) = (native.observe(native_exit), direct.observe(direct_exit));
        if left == right {
            continue;
        }
        direct.restore(before);
        let trace: Vec<_> = (0..length)
            .map(|_| {
                let line = format!("{:#x} {}", direct.cpu.pc(), direct.cpu.disasm_pc());
                direct.cpu.step();
                line
            })
            .collect();
        let start = trace.len().saturating_sub(12);
        return format!(
            "after {length} instructions: {}\n{}",
            left.differences(&right),
            trace[start..].join("\n")
        );
    }
    "the slice alone does not differ".to_string()
}

fn compare_programs(setup: Setup, seed: u64, programs: usize) {
    compare_programs_of(&Pool::new(&setup.config), setup, seed_or(seed), programs);
}

/// Compare programs of the instructions in `pool`. `RAX_RISCV_JIT_PROGRAMS`
/// replaces their number.
fn compare_programs_of(pool: &Pool, setup: Setup, seed: u64, programs: usize) {
    let programs = setting("RAX_RISCV_JIT_PROGRAMS", programs as u64) as usize;
    // A slice of a loop reaches the end of a page.
    let longest = if pool.generator.is_some() { 8000 } else { 400 };
    let mut random = Random::new(seed);
    let mut native = Hart::new(&setup);
    let mut direct = Hart::new(&setup);
    for program_index in 0..programs {
        let program = pool.program(&mut random, setup.modifies_code);
        let mut state = if pool.typical {
            State::typical(&mut random)
        } else {
            State::random(&mut random, true)
        };
        for register in 1..30 {
            if random.one_in(16) {
                state.x[register] = DEVICE + (random.below(64) << 2);
            }
        }
        state.x[POINTER as usize] = DATA;
        if setup.modifies_code {
            pool.install_code_values(&mut random, &mut state);
        }
        let tables = page_tables(&mut random, setup.privilege);
        let window: Vec<u8> = (0..WINDOW_LEN / 8)
            .flat_map(|_| {
                let lane = random.next();
                let lane = if pool.typical {
                    mixtures::typical_lane(lane)
                } else {
                    lane
                };
                lane.to_le_bytes()
            })
            .collect();
        for hart in [&mut native, &mut direct] {
            hart.load(&setup, &program, &state, &tables, &window);
        }
        native.cpu.invalidate_jit_fast_tlb();
        // The accesses of every other program look into the whole fast TLB at once.
        let looks_at_last_page = program_index % 2 == 0;
        let scattered = if looks_at_last_page { 0 } else { program.len() };
        scatter_accesses(&mut native.cpu, PROGRAM..PROGRAM + scattered as u64);
        let mut before = direct.observe(RiscVExit::Continue);
        for slice in 0..SLICES {
            let budget = match random.below(3) {
                0 => 1 + random.below(4),
                1 => 1 + random.below(40),
                _ => 1 + random.below(longest),
            };
            let native_exit = native.run(setup.driver, setup.level, budget);
            let direct_exit = direct.cpu.run(budget);
            let (left, right) = (native.observe(native_exit), direct.observe(direct_exit));
            if left != right {
                panic!(
                    "{setup:?} seed {seed:#x} program {program_index} slice {slice} of {budget} \
                     instructions, native / direct: {}\n{}",
                    left.differences(&right),
                    explain(&setup, &mut native, &mut direct, &before, budget)
                );
            }
            before = right;
        }
    }
    let stats = native.cpu.jit_stats();
    println!(
        "{:?} {:?} sv39={} {:?} {:?}: {} retired, {stats:?}",
        setup.config.xlen,
        setup.privilege,
        setup.sv39,
        setup.driver,
        setup.level,
        native.cpu.instret()
    );
    assert!(stats.native_executions > 0);
}

fn full_isa(zcmp: bool) -> Isa {
    Isa {
        zcmp,
        zcmt: zcmp,
        ..Isa::rv64gc()
    }
}

#[test]
fn machine_mode_programs_match_direct_execution() {
    for (index, xlen) in [Xlen::Rv64, Xlen::Rv32].into_iter().enumerate() {
        for zcmp in [false, true] {
            for (driver, level) in [
                (Driver::Run, OptLevel::O2),
                (Driver::Run, OptLevel::O0),
                (Driver::Slices, OptLevel::O2),
            ] {
                let setup = Setup {
                    config: config(xlen, full_isa(zcmp)),
                    privilege: Priv::Machine,
                    sv39: false,
                    driver,
                    level,
                    modifies_code: false,
                };
                compare_programs(setup, 0x1_0001 + index as u64, 12);
            }
        }
    }
}

#[test]
fn integer_chains_match_direct_execution() {
    let seed = seed_or(0x7_0007);
    for xlen in [Xlen::Rv64, Xlen::Rv32] {
        let setup = Setup {
            config: config(xlen, full_isa(false)),
            privilege: Priv::Machine,
            sv39: false,
            driver: Driver::Run,
            level: OptLevel::O2,
            modifies_code: false,
        };
        let pool = Pool::integer_chains(&setup.config, &mut Random::new(seed));
        compare_programs_of(&pool, setup, seed, 40);
    }
}

#[test]
fn near_accesses_match_direct_execution() {
    let seed = seed_or(0x8_0008);
    for (xlen, privilege, sv39, modifies_code) in [
        (Xlen::Rv64, Priv::Machine, false, false),
        (Xlen::Rv64, Priv::Machine, false, true),
        (Xlen::Rv32, Priv::Machine, false, false),
        (Xlen::Rv64, Priv::Supervisor, true, false),
        (Xlen::Rv64, Priv::User, true, false),
    ] {
        for driver in [Driver::Run, Driver::Slices, Driver::Verified] {
            let setup = Setup {
                config: config(xlen, full_isa(false)),
                privilege,
                sv39,
                driver,
                level: OptLevel::O2,
                modifies_code,
            };
            let pool = Pool::near_accesses(&setup.config, &mut Random::new(seed));
            compare_programs_of(&pool, setup, seed, 10);
        }
    }
}

#[test]
fn user_mode_programs_match_direct_execution() {
    for xlen in [Xlen::Rv64, Xlen::Rv32] {
        for driver in [Driver::Run, Driver::Slices] {
            let setup = Setup {
                config: config(xlen, full_isa(false)),
                privilege: Priv::User,
                sv39: false,
                driver,
                level: OptLevel::O2,
                modifies_code: false,
            };
            compare_programs(setup, 0x2_0002, 12);
        }
    }
}

#[test]
fn vendor_extension_programs_match_direct_execution() {
    let standard = full_isa(false);
    let isas = [
        Isa {
            xthead: true,
            ..standard
        },
        Isa {
            xandes: true,
            ..standard
        },
        Isa {
            xhazard3: true,
            zilsd: true,
            zclsd: true,
            ..standard
        },
        Isa {
            xida_sltw: true,
            q: true,
            ..standard
        },
        Isa::ti50(),
    ];
    for (index, isa) in isas.into_iter().enumerate() {
        for xlen in [Xlen::Rv64, Xlen::Rv32] {
            let setup = Setup {
                config: config(xlen, isa),
                privilege: Priv::Machine,
                sv39: false,
                driver: Driver::Slices,
                level: OptLevel::O2,
                modifies_code: false,
            };
            compare_programs(setup, 0x5_0005 + index as u64, 12);
        }
    }
}

#[test]
fn programs_that_modify_themselves_match_direct_execution() {
    for (xlen, privilege, sv39) in [
        (Xlen::Rv64, Priv::Machine, false),
        (Xlen::Rv32, Priv::Machine, false),
        (Xlen::Rv64, Priv::Supervisor, true),
    ] {
        for driver in [Driver::Run, Driver::Slices, Driver::Verified] {
            let setup = Setup {
                config: config(xlen, full_isa(false)),
                privilege,
                sv39,
                driver,
                level: OptLevel::O2,
                modifies_code: true,
            };
            compare_programs(setup, 0x6_0006, 24);
        }
    }
}

#[test]
fn verified_programs_match_direct_execution() {
    for (xlen, privilege, sv39) in [
        (Xlen::Rv64, Priv::Machine, false),
        (Xlen::Rv32, Priv::Machine, false),
        (Xlen::Rv64, Priv::Supervisor, true),
    ] {
        let setup = Setup {
            config: config(xlen, full_isa(true)),
            privilege,
            sv39,
            driver: Driver::Verified,
            level: OptLevel::O2,
            modifies_code: false,
        };
        compare_programs(setup, 0x4_0004, 10);
    }
}

#[test]
fn translated_programs_match_direct_execution() {
    for privilege in [Priv::Supervisor, Priv::User] {
        for zcmp in [false, true] {
            for driver in [Driver::Run, Driver::Slices] {
                let setup = Setup {
                    config: config(Xlen::Rv64, full_isa(zcmp)),
                    privilege,
                    sv39: true,
                    driver,
                    level: OptLevel::O2,
                    modifies_code: false,
                };
                compare_programs(setup, 0x3_0003, 16);
            }
        }
    }
}
