//! Random programs that change privilege, address space, page tables, access
//! rules and their own code, compared with the interpreter.
//!
//! The translated programs of `programs` keep one address space and one
//! privilege. These use two address spaces, aliases, superpages, trap handlers
//! in both privileged modes, delegation and interrupts. A store to a page table
//! entry is always followed by a fence that covers it, because nothing else
//! orders the two.

use std::collections::BTreeMap;

use rax_model_riscv::{Priv, RiscVConfig, RiscVExit, cause};
use rax_smir::optimize::OptLevel;

use super::super::runtime::{NativeOutcome, Policy, TimeSource};
use super::super::{SliceOptions, SliceTime};
use super::asm::*;
use super::board::Board;
use super::walker::Random;
use crate::cpu::RiscVCpu;
use crate::cpu::checkpoint::CoreContext;
use crate::memory::SATP_MODE_SV39;

const SEED: u64 = 0x9_0009;
const PROGRAMS: u64 = 120;
const SLICES: u64 = 60;

const RAM: u64 = 0x8000_0000;
const RAM_LEN: usize = 0x2_0000;
/// Two pages with the program. The handlers and the functions follow.
const PROGRAM: u64 = RAM + 0x1000;
const MACHINE_HANDLER: u64 = RAM + 0x3000;
const SUPERVISOR_HANDLER: u64 = RAM + 0x3800;
const FUNCTIONS: u64 = RAM + 0x4000;
const DATA_PAGES: u64 = RAM + 0x8000;
/// Tables of two address spaces. Each has a root, a middle and a leaf table.
const TABLES: [u64; 2] = [RAM + 0x1_0000, RAM + 0x1_3000];

/// Virtual pages of both address spaces. RAM is also mapped onto itself for
/// supervisor mode.
const USER_PROGRAM: u64 = 0x1000;
const KERNEL_PROGRAM: u64 = 0x5000;
/// Four pages of data. User mode has the last two.
const DATA: u64 = 0x8000;
/// One page for supervisor mode and one for user mode.
const FUNCTION: u64 = 0xc000;
const SUPERPAGE: u64 = 0x20_0000;

const V: u64 = 1;
const R: u64 = 1 << 1;
const W: u64 = 1 << 2;
const X: u64 = 1 << 3;
const U: u64 = 1 << 4;
const A: u64 = 1 << 6;
const D: u64 = 1 << 7;
const KERNEL: u64 = V | R | W | X | A | D;

const FFLAGS: u32 = 0x001;
const FRM: u32 = 0x002;
const FCSR: u32 = 0x003;
const SSTATUS: u32 = 0x100;
const SIE: u32 = 0x104;
const STVEC: u32 = 0x105;
const SCOUNTEREN: u32 = 0x106;
const SSCRATCH: u32 = 0x140;
const SEPC: u32 = 0x141;
const SCAUSE: u32 = 0x142;
const SIP: u32 = 0x144;
const SATP: u32 = 0x180;
const MSTATUS: u32 = 0x300;
const MEDELEG: u32 = 0x302;
const MIDELEG: u32 = 0x303;
const MIE: u32 = 0x304;
const MTVEC: u32 = 0x305;
const MCOUNTEREN: u32 = 0x306;
const MSCRATCH: u32 = 0x340;
const MEPC: u32 = 0x341;
const MCAUSE: u32 = 0x342;
const MIP: u32 = 0x344;

/// Turns CSRRS into CSRRC.
const CLEARS: u32 = 1 << 12;
/// The number of the source register becomes the operand of a CSR instruction.
const IMMEDIATE: u32 = 1 << 14;
/// Turns loads and stores of 2, 4 or 8 bytes into those of the floating-point
/// registers.
const FLOAT_ACCESS: u32 = 1 << 2;
/// Causes that a table of a vectored handler covers.
const VECTORS: i32 = 16;
/// A word that no instruction has.
const UNKNOWN: u32 = 0xffff_ffff;
/// Software, timer and external interrupts of both privileged modes.
const INTERRUPTS: u64 = 0xaaa;
const MPP: u64 = 3 << 11;
const MPP_SUPERVISOR: u64 = 1 << 11;
const SPP: u64 = 1 << 8;
/// Bits of `mstatus` that programs change: enables, unit states and access
/// rules, and rarely the traps of supervisor instructions.
const STATUS_BITS: [u64; 14] = [
    1 << 18,
    1 << 18,
    1 << 19,
    3 << 18,
    1 << 17,
    1 << 17 | MPP_SUPERVISOR,
    1 << 17 | 1 << 18 | MPP_SUPERVISOR,
    1 << 1,
    1 << 3 | 1 << 1,
    1 << 5 | 1 << 7,
    3 << 13,
    3 << 9,
    2 << 11,
    7 << 20,
];

// Registers with a fixed role. x5 to x8 are scratch registers, x9 counts loops
// and the handlers use x30 and x31.
const STATUSES: [u32; 3] = [17, 18, 19];
const POINTERS: [u32; 3] = [10, 11, 15];
const ENABLES: u32 = 2;
const FENCED_SPACE: u32 = 3;
const ENTRY_VALUES: [u32; 2] = [4, 14];
const ENTRY_POINTER: u32 = 13;
const FENCED_ADDRESS: u32 = 16;
const FUNCTION_POINTER: u32 = 12;
const SUPERVISOR_TARGET: u32 = 20;
const USER_TARGET: u32 = 21;
const OTHER_SATP: u32 = 22;
const SPP_BIT: u32 = 23;
const PATCH_POINTER: u32 = 24;
const PATCH: u32 = 25;
const FIRST_SATP: u32 = 26;
const PHYSICAL_TARGET: u32 = 27;
const MPP_LOW_BIT: u32 = 28;
const MPP_BITS: u32 = 29;

const fn entry(physical: u64, flags: u64) -> u64 {
    physical >> 12 << 10 | flags
}

fn satp(space: usize, identifier: u64) -> u64 {
    (SATP_MODE_SV39 << 60) | (identifier << 44) | (TABLES[space] >> 12)
}

/// Address of the leaf entry that maps `address` in `space`.
fn leaf(space: usize, address: u64) -> u64 {
    TABLES[space] + 0x2000 + (address >> 12) * 8
}

fn sll(rd: u32, rs1: u32, rs2: u32) -> u32 {
    (rs2 << 20) | (rs1 << 15) | (1 << 12) | (rd << 7) | 0x33
}

/// `amoadd` (`0`), `amoswap` (`1`), `lr` (`2`) or `sc` (`3`).
fn atomic(funct5: u32, width: u32, rd: u32, rs1: u32, rs2: u32) -> u32 {
    (funct5 << 27) | (rs2 << 20) | (rs1 << 15) | (width << 12) | (rd << 7) | 0x2f
}

/// `handler` behind a table that leads to it, so that programs can select
/// vectored interrupts.
fn vectored(handler: Vec<u32>) -> Vec<u32> {
    let mut code: Vec<u32> = (0..VECTORS)
        .map(|cause| jal(0, 4 * (VECTORS - cause)))
        .collect();
    code.extend(handler);
    code
}

/// Handler of a program that starts in `initial` mode, and again after a failed
/// fetch.
fn machine_handler(initial: Priv) -> Vec<u32> {
    const RAISE: i32 = 17;
    const RESTART: i32 = 20;
    const INTERRUPT: i32 = 25;
    let to = |from: i32, target: i32| 4 * (target - from);
    let (target, mode) = if initial == Priv::User {
        (USER_TARGET, 0)
    } else {
        (PHYSICAL_TARGET, MPP_LOW_BIT)
    };
    let code = vec![
        csrr(30, MCAUSE),
        blt(30, 0, to(1, INTERRUPT)),
        addi(31, 30, -(cause::INSTR_ACCESS_FAULT as i32)),
        beq(31, 0, to(3, RESTART)),
        addi(31, 30, -(cause::INSTR_PAGE_FAULT as i32)),
        beq(31, 0, to(5, RESTART)),
        addi(31, 30, -(cause::ECALL_U as i32)),
        beq(31, 0, to(7, RAISE)),
        addi(31, 30, -(cause::ECALL_S as i32)),
        beq(31, 0, to(9, RAISE)),
        // Skip the instruction. A fence that trapped takes effect here, and
        // supervisor instructions no longer trap.
        sfence_vma(0, 0),
        lui(31, 7 << 20),
        csrrs(0, MSTATUS, 31) | CLEARS,
        csrr(31, MEPC),
        addi(31, 31, 4),
        csrrw(0, MEPC, 31),
        MRET,
        // Continue in machine mode.
        csrrw(0, MEPC, PHYSICAL_TARGET),
        csrrs(0, MSTATUS, MPP_BITS),
        MRET,
        // Continue in the first mode with a mapped program.
        csrrw(0, SATP, FIRST_SATP),
        csrrw(0, MEPC, target),
        csrrs(0, MSTATUS, MPP_BITS) | CLEARS,
        csrrs(0, MSTATUS, mode),
        MRET,
        // Disable the interrupt.
        addi(31, 0, 1),
        sll(31, 31, 30),
        csrrs(0, MIE, 31) | CLEARS,
        MRET,
    ];
    assert_eq!(code[RAISE as usize], csrrw(0, MEPC, PHYSICAL_TARGET));
    assert_eq!(code[RESTART as usize], csrrw(0, SATP, FIRST_SATP));
    assert_eq!(code[INTERRUPT as usize], addi(31, 0, 1));
    code
}

fn supervisor_handler() -> Vec<u32> {
    const RAISE: i32 = 8;
    const INTERRUPT: i32 = 11;
    let to = |from: i32, target: i32| 4 * (target - from);
    let code = vec![
        csrr(30, SCAUSE),
        blt(30, 0, to(1, INTERRUPT)),
        addi(31, 30, -(cause::ECALL_U as i32)),
        beq(31, 0, to(3, RAISE)),
        csrr(31, SEPC),
        addi(31, 31, 4),
        csrrw(0, SEPC, 31),
        SRET,
        csrrw(0, SEPC, SUPERVISOR_TARGET),
        csrrs(0, SSTATUS, SPP_BIT),
        SRET,
        addi(31, 0, 1),
        sll(31, 31, 30),
        csrrs(0, SIE, 31) | CLEARS,
        SRET,
        // Reached when the first one trapped.
        SRET,
    ];
    assert_eq!(code[RAISE as usize], csrrw(0, SEPC, SUPERVISOR_TARGET));
    assert_eq!(code[INTERRUPT as usize], addi(31, 0, 1));
    code
}

/// Consecutive instructions, or a branch to the start of others.
enum Item {
    Code(Vec<u32>),
    /// Skips up to this number of items when a scratch register is zero.
    Forward(u32, usize),
    /// Repeats up to this number of items while the loop counter is positive.
    Backward(usize),
}

impl Item {
    fn len(&self) -> usize {
        match self {
            Self::Code(words) => words.len(),
            Self::Forward(..) => 1,
            Self::Backward(_) => 2,
        }
    }
}

/// The page table entry that a program changes, and the fences that cover it.
#[derive(Clone, Copy)]
struct Change {
    /// First address of a page that the entry maps.
    page: u64,
    /// Both values of the entry are leaves, so that a fence for the address
    /// covers it.
    by_address: bool,
    /// Every address space with the entry has the identifier in
    /// [`FENCED_SPACE`].
    by_space: bool,
}

fn scratch(random: &mut Random) -> u32 {
    5 + random.below(4) as u32
}

fn pick<T: Copy>(random: &mut Random, choices: &[T]) -> T {
    choices[random.below(choices.len() as u64) as usize]
}

fn data_access(random: &mut Random) -> u32 {
    let pointer = pick(random, &POINTERS);
    let value = scratch(random);
    let offset = random.below(33) as i32 - 16;
    let width = 2 + random.below(2) as u32;
    match random.below(12) {
        0 | 1 => ld(value, pointer, offset),
        2 => lw(value, pointer, offset),
        3 => lhu(value, pointer, offset),
        4 | 5 => sd(value, pointer, offset),
        6 => sw(value, pointer, offset),
        7 => atomic(random.below(2) as u32, width, value, pointer, 5),
        8 | 9 => atomic(2, width, value, pointer, 0),
        10 => atomic(3, width, value, pointer, 6),
        // cbo.inval, cbo.clean, cbo.flush or cbo.zero
        _ => (pick(random, &[0, 1, 2, 4]) << 20) | (pointer << 15) | (2 << 12) | 0x0f,
    }
}

/// `vsetvli` for 16 bytes, and a unit-stride load or store of them.
fn vector_access(random: &mut Random) -> Vec<u32> {
    let pointer = pick(random, &POINTERS);
    let opcode = pick(random, &[0x07, 0x27]);
    let masked = random.below(2) as u32;
    let access = (masked << 25) | (pointer << 15) | (8 << 7) | opcode;
    vec![vsetvli(5, 0, 0), vadd_vi(8, 8, 1), access]
}

/// Scalar or vector operations that raise flags, in every rounding mode.
fn float_operation(random: &mut Random) -> Vec<u32> {
    // The dynamic mode, the static ones and a reserved one.
    let mode = pick(random, &[7, 7, 7, 7, 0, 1, 2, 3, 4, 5]);
    // Binary32, binary64 or binary16.
    let format = pick(random, &[0, 1, 1, 2]);
    let [rd, rs1, rs2, rs3] = [0; 4].map(|_| random.below(8) as u32);
    let integer = scratch(random);
    let scalar = |funct5: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32| {
        (funct5 << 27)
            | (format << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | (rd << 7)
            | 0x53
    };
    let integer_format = random.below(4) as u32;
    let word = match random.below(12) {
        // Sum, difference, product and quotient.
        0..=3 => scalar(random.below(4) as u32, rs2, rs1, mode, rd),
        4 => scalar(0b01011, 0, rs1, mode, rd),
        5 => {
            let opcode = pick(random, &[0x43, 0x47, 0x4b, 0x4f]);
            (rs3 << 27)
                | (format << 25)
                | (rs2 << 20)
                | (rs1 << 15)
                | (mode << 12)
                | (rd << 7)
                | opcode
        }
        // Conversion from the next format.
        6 => scalar(0b01000, (format + 1) % 3, rs1, mode, rd),
        7 => scalar(0b11000, integer_format, rs1, mode, integer),
        8 => scalar(0b11010, integer_format, integer, mode, rd),
        9 => scalar(0b10100, rs2, rs1, random.below(3) as u32, integer),
        10 => scalar(0b11110, 0, integer, 0, rd),
        _ => {
            // Sum, quotient, square root or fused operation of 16 bytes.
            let [low, high] = [0, 1].map(|_| 8 + random.below(3) as u32);
            let (funct6, vs1) = pick(random, &[(0x00, low), (0x20, low), (0x13, 0), (0x2c, low)]);
            let vtype = pick(random, &[1 << 3, 2 << 3, 3 << 3]);
            let operation = (funct6 << 26)
                | (1 << 25)
                | (high << 20)
                | (vs1 << 15)
                | (1 << 12)
                | (8 << 7)
                | 0x57;
            return vec![vsetvli(5, 0, vtype), operation];
        }
    };
    vec![word]
}

/// An access to the flags or the rounding mode, or a transfer between memory and
/// a floating-point register.
fn float_state(random: &mut Random) -> u32 {
    let value = scratch(random);
    let csr = pick(random, &[FFLAGS, FFLAGS, FRM, FCSR]);
    let number = random.below(8) as u32;
    let pointer = pick(random, &POINTERS);
    let offset = 8 * (random.below(5) as i32 - 2);
    match random.below(8) {
        0 | 1 => csrr(value, csr),
        2 => csrrw(value, csr, 5),
        3 => csrrs(value, csr, 6) | CLEARS,
        // A valid rounding mode.
        4 => csrrw(0, FRM, random.below(5) as u32) | IMMEDIATE,
        5 => csrrw(value, FFLAGS, random.below(32) as u32) | IMMEDIATE,
        6 => ld(number, pointer, offset) | FLOAT_ACCESS,
        _ => sd(number, pointer, offset) | FLOAT_ACCESS,
    }
}

/// Changes who handles traps and interrupts and how, and who reads counters.
fn trap_control(random: &mut Random) -> u32 {
    let value = scratch(random);
    let clears = pick(random, &[0, CLEARS]);
    match random.below(8) {
        0 | 1 => csrrs(value, MIDELEG, ENABLES) | clears,
        2 => csrrs(value, MIP, ENABLES) | clears,
        3 => csrrw(value, MIP, ENABLES),
        // The lowest bit selects vectored interrupts.
        4 => csrrs(0, pick(random, &[MTVEC, STVEC]), 1) | clears | IMMEDIATE,
        5 => {
            let counters = pick(random, &[MCOUNTEREN, SCOUNTEREN]);
            csrrs(value, counters, random.below(8) as u32) | clears | IMMEDIATE
        }
        6 => csrrs(value, MEDELEG, 1 << cause::LOAD_MISALIGNED) | clears | IMMEDIATE,
        // misa, mvendorid, mtinst, mtval2 or the pending interrupts
        _ => csrr(
            value,
            pick(
                random,
                &[0x301, 0xf11, 0x34a, 0x34b, MIP, SIP, MTVEC, STVEC],
            ),
        ),
    }
}

fn status_change(random: &mut Random) -> u32 {
    let csr = pick(random, &[SSTATUS, SSTATUS, MSTATUS]);
    let rd = if random.one_in(2) { scratch(random) } else { 0 };
    let bits = pick(random, &STATUSES);
    match random.below(5) {
        0 | 1 => csrrs(rd, csr, bits),
        2 | 3 => csrrs(rd, csr, bits) | CLEARS,
        _ => csrrw(rd, csr, bits),
    }
}

fn entry_change(random: &mut Random, change: Change) -> Vec<u32> {
    let address = if change.by_address && random.one_in(2) {
        FENCED_ADDRESS
    } else {
        0
    };
    let space = if change.by_space && random.one_in(2) {
        FENCED_SPACE
    } else {
        0
    };
    vec![
        sd(pick(random, &ENTRY_VALUES), ENTRY_POINTER, 0),
        sfence_vma(address, space),
    ]
}

/// One item of a kind that has its bit set in `kinds`.
fn item(random: &mut Random, change: Change, kinds: u64) -> Item {
    let value = scratch(random);
    let kind = loop {
        let kind = random.below(38);
        if kinds >> kind & 1 != 0 {
            break kind;
        }
    };
    Item::Code(match kind {
        0..=8 => vec![data_access(random)],
        9 | 10 => vec![addi(value, value, random.below(64) as i32 - 32)],
        11 => vec![add(value, scratch(random), scratch(random))],
        12 | 13 => return Item::Forward(value, 1 + random.below(5) as usize),
        14 => return Item::Backward(1 + random.below(6) as usize),
        15..=17 => vec![status_change(random)],
        18 | 19 => entry_change(random, change),
        20 => vec![csrrw(value, SATP, OTHER_SATP)],
        21 => vec![csrrw(0, SATP, FIRST_SATP)],
        22 | 23 => vec![jalr(1, FUNCTION_POINTER, 0)],
        24 => vec![sw(PATCH, PATCH_POINTER, 0)],
        25 => vec![
            csrrs(0, MSTATUS, MPP_BITS) | CLEARS,
            csrrw(0, MEPC, USER_TARGET),
            MRET,
        ],
        26 => vec![
            csrrs(0, SSTATUS, SPP_BIT) | CLEARS,
            csrrw(0, SEPC, USER_TARGET),
            SRET,
        ],
        27 => vec![
            csrrs(0, MSTATUS, MPP_BITS) | CLEARS,
            csrrs(0, MSTATUS, MPP_LOW_BIT),
            csrrw(0, MEPC, SUPERVISOR_TARGET),
            MRET,
        ],
        28 => vec![pick(
            random,
            &[ECALL, ECALL, WFI, FENCE_I, 0x0ff0_000f, UNKNOWN],
        )],
        29 => vec![pick(
            random,
            &[
                csrrs(value, SIE, ENABLES),
                csrrs(0, MIE, ENABLES),
                csrrw(0, SIE, ENABLES),
                csrrs(value, SIP, ENABLES),
                csrrs(0, MIP, ENABLES) | CLEARS,
            ],
        )],
        30 => vec![pick(
            random,
            &[
                csrrw(value, SSCRATCH, 6),
                csrrw(value, MSCRATCH, 7),
                csrr(value, SEPC),
                csrr(value, 0xc00),
                csrr(value, 0xc01),
                csrr(value, 0xc02),
                csrr(value, MSTATUS),
            ],
        )],
        31 => vector_access(random),
        32..=34 => float_operation(random),
        35 | 36 => vec![float_state(random)],
        _ => vec![trap_control(random)],
    })
}

/// A program with the offset of each item.
struct Program {
    words: Vec<u32>,
    starts: Vec<usize>,
}

impl Program {
    fn new(random: &mut Random, change: Change) -> Self {
        /// Data accesses, branches and changes of the entry.
        const FREQUENT: u64 = 0b1111 | 0b11 << 12 | 1 << 18;
        let mut items = vec![Item::Code(vec![addi(9, 0, 12)])];
        let length = 12 + random.below(36);
        // A program without most kinds stays longer in one mode and in regions.
        let mut kinds = FREQUENT | random.next();
        if random.one_in(2) {
            kinds &= FREQUENT | random.next();
        }
        items.extend((0..length).map(|_| item(random, change, kinds)));
        let mut starts = Vec::new();
        let mut offset = 0;
        for item in &items {
            starts.push(offset);
            offset += 4 * item.len();
        }
        // The jump that repeats the program.
        starts.push(offset);
        let mut words = Vec::new();
        for (index, item) in items.iter().enumerate() {
            let here = 4 * words.len();
            let distance = |target: usize, from: usize| starts[target] as i32 - from as i32;
            match item {
                Item::Code(code) => words.extend(code),
                Item::Forward(register, count) => {
                    let target = (index + 1 + count).min(items.len());
                    words.push(beq(*register, 0, distance(target, here)));
                }
                Item::Backward(count) => {
                    let target = index.saturating_sub(*count);
                    words.push(addi(9, 9, -1));
                    words.push(blt(0, 9, distance(target, here + 4)));
                }
            }
        }
        words.push(jal(0, -(4 * words.len() as i32)));
        Self { words, starts }
    }

    fn any_start(&self, random: &mut Random) -> u64 {
        pick(random, &self.starts) as u64
    }
}

/// Physical memory of a program and the registers that it needs.
struct System {
    initial: Priv,
    memory: Vec<u8>,
    registers: Vec<(u32, u64)>,
    control: Vec<(u32, u64)>,
}

impl System {
    fn random(random: &mut Random) -> Self {
        let mut system = Self {
            initial: pick(random, &[Priv::User, Priv::Supervisor]),
            memory: vec![0; RAM_LEN],
            registers: Vec::new(),
            control: Vec::new(),
        };
        for page in 0..2 {
            for lane in 0..512 {
                system.double(DATA_PAGES + page * 0x1000 + lane * 8, random.next());
            }
        }
        let handlers = [
            (MACHINE_HANDLER, machine_handler(system.initial)),
            (SUPERVISOR_HANDLER, supervisor_handler()),
        ];
        for (address, handler) in handlers {
            system.words(address, &vectored(handler));
        }
        for index in 0..4 {
            let pointer = pick(random, &POINTERS);
            let body = [
                addi(7, 7, index as i32 + 1),
                pick(
                    random,
                    &[ld(8, pointer, 0), sd(7, pointer, 8), add(6, 6, 7)],
                ),
                jalr(0, 1, 0),
            ];
            system.words(FUNCTIONS + index * 0x1000, &body);
        }
        let change = system.map(random);
        system.fill_registers(random, change);
        system
    }

    fn write(&mut self, address: u64, bytes: &[u8]) {
        let offset = (address - RAM) as usize;
        self.memory[offset..][..bytes.len()].copy_from_slice(bytes);
    }

    fn words(&mut self, address: u64, words: &[u32]) {
        self.write(address, &assemble(words));
    }

    fn double(&mut self, address: u64, value: u64) {
        self.write(address, &value.to_le_bytes());
    }

    fn data_entry(random: &mut Random, user: u64) -> u64 {
        let flags = pick(
            random,
            &[
                KERNEL,
                KERNEL,
                KERNEL,
                V | R | W,
                V | R | W | A,
                V | R | A,
                V | X | A,
                0,
            ],
        );
        entry(DATA_PAGES + random.below(4) * 0x1000, flags | user)
    }

    fn function_entry(random: &mut Random, user: u64) -> u64 {
        let flags = pick(random, &[KERNEL, KERNEL, V | X, V | R | W | A, 0]);
        entry(FUNCTIONS + random.below(4) * 0x1000, flags | user)
    }

    /// Set up both address spaces and choose the entry that the program changes.
    fn map(&mut self, random: &mut Random) -> Change {
        for (space, root) in TABLES.into_iter().enumerate() {
            self.double(root, entry(root + 0x1000, V));
            self.double(root + (RAM >> 30) * 8, entry(RAM, KERNEL));
            self.double(root + 0x1000, entry(root + 0x2000, V));
            self.double(root + 0x1008, entry(RAM, KERNEL));
            for page in [0, 0x1000] {
                let program = PROGRAM + page;
                self.double(leaf(space, USER_PROGRAM + page), entry(program, KERNEL | U));
                self.double(leaf(space, KERNEL_PROGRAM + page), entry(program, KERNEL));
                let user = if page == 0 { 0 } else { U };
                let function = Self::function_entry(random, user);
                self.double(leaf(space, FUNCTION + page), function);
            }
            for page in 0..4u64 {
                let user = if page < 2 { 0 } else { U };
                let data = Self::data_entry(random, user);
                self.double(leaf(space, DATA + page * 0x1000), data);
            }
        }

        let shares_space = random.one_in(2);
        let space = if shares_space || random.one_in(2) {
            0
        } else {
            1
        };
        let mut by_address = true;
        let (address, values) = match random.below(8) {
            0..=3 => {
                let address = DATA + random.below(4) * 0x1000;
                let user = if address < DATA + 0x2000 { 0 } else { U };
                let values = [0, 1].map(|_| Self::data_entry(random, user));
                (address, values)
            }
            4 | 5 => {
                let page = random.below(2);
                let values = [0, 1].map(|_| Self::function_entry(random, page * U));
                (FUNCTION + page * 0x1000, values)
            }
            _ => {
                let flags = pick(random, &[V | R | A, V | R | W, 0]);
                let mut values = [entry(RAM, KERNEL), entry(RAM, flags)];
                if random.one_in(3) {
                    // The addresses of the superpage become those of the pages.
                    values[1] = entry(TABLES[space] + 0x2000, V);
                    by_address = false;
                }
                (SUPERPAGE + random.below(512) * 0x1000, values)
            }
        };
        let location = if address >= SUPERPAGE {
            TABLES[space] + 0x1008
        } else {
            leaf(space, address)
        };
        // Space 0 has the identifiers 1 and 3 in some programs.
        let other = if shares_space { satp(0, 3) } else { satp(1, 2) };
        let other = if random.one_in(6) { 0 } else { other };
        self.registers.extend([
            (ENTRY_POINTER, location),
            (ENTRY_VALUES[0], values[0]),
            (ENTRY_VALUES[1], values[1]),
            (FENCED_ADDRESS, address + random.below(0x1000)),
            (FENCED_SPACE, space as u64 + 1),
            (FIRST_SATP, satp(0, 1)),
            (OTHER_SATP, other),
        ]);
        Change {
            page: address,
            by_address,
            by_space: !shares_space,
        }
    }

    fn fill_registers(&mut self, random: &mut Random, change: Change) {
        let changes_superpage = change.page >= SUPERPAGE;
        let changes_function = (FUNCTION..FUNCTION + 0x2000).contains(&change.page);
        let program = Program::new(random, change);
        self.words(PROGRAM, &program.words);
        let patched = program.any_start(random);
        let aliases = [PROGRAM, KERNEL_PROGRAM, SUPERPAGE + (PROGRAM - RAM)];
        // A fence must not be fetched through the entry that it follows.
        let executable = &aliases[..if changes_superpage { 2 } else { 3 }];
        let target = pick(random, executable) + program.any_start(random);
        self.registers.extend([
            (SUPERVISOR_TARGET, target),
            (USER_TARGET, USER_PROGRAM + program.any_start(random)),
            (PHYSICAL_TARGET, PROGRAM + program.any_start(random)),
            (PATCH_POINTER, pick(random, &aliases) + patched),
            (PATCH, u64::from(addi(6, 6, random.below(8) as i32))),
            (MPP_LOW_BIT, MPP_SUPERVISOR),
            (MPP_BITS, MPP),
            (SPP_BIT, SPP),
            (ENABLES, random.next() & INTERRUPTS),
        ]);
        for register in STATUSES {
            self.registers.push((register, pick(random, &STATUS_BITS)));
        }
        // Most programs use what the changed entry maps.
        for (index, register) in POINTERS.into_iter().enumerate() {
            let bases = [DATA, DATA, DATA, DATA_PAGES, SUPERPAGE + (DATA_PAGES - RAM)];
            let mut page = pick(random, &bases) + random.below(4) * 0x1000;
            if index == 0 && !changes_function && !random.one_in(4) {
                page = if changes_superpage {
                    SUPERPAGE + (DATA_PAGES - RAM)
                } else {
                    change.page
                };
            }
            let offset = pick(random, &[0, 0x10, 0x7f8, 0xff0, 0xff8, 0xffc, 0xffe]);
            self.registers.push((register, page + offset));
        }
        let functions = [
            FUNCTION,
            FUNCTION + 0x1000,
            FUNCTIONS,
            SUPERPAGE + (FUNCTIONS - RAM),
        ];
        let mut function = pick(random, &functions);
        if changes_function && !random.one_in(4) {
            function = change.page;
        }
        self.registers.push((FUNCTION_POINTER, function));

        // The fetch faults and illegal instructions stay in machine mode, whose
        // handler continues after them in every state.
        let delegated = random.next()
            & (1 << cause::LOAD_PAGE_FAULT
                | 1 << cause::STORE_PAGE_FAULT
                | 1 << cause::LOAD_ACCESS_FAULT
                | 1 << cause::ECALL_U
                | 1 << cause::LOAD_MISALIGNED
                | 1 << cause::STORE_MISALIGNED);
        self.control = vec![
            (MTVEC, MACHINE_HANDLER),
            (STVEC, SUPERVISOR_HANDLER),
            (MEDELEG, delegated),
            (MIDELEG, random.next() & INTERRUPTS),
            (MIE, random.next() & INTERRUPTS),
            (MCOUNTEREN, random.next() & 7),
            (SCOUNTEREN, random.next() & 7),
        ];
    }

    fn hart(&self) -> RiscVCpu {
        let board = Board::new(RAM, RAM_LEN, RAM..RAM + RAM_LEN as u64, true);
        let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(board));
        self.install(&mut cpu);
        cpu
    }

    fn install(&self, cpu: &mut RiscVCpu) {
        cpu.write_memory(RAM, &self.memory).unwrap();
        for &(register, value) in &self.registers {
            cpu.set_x(register as u8, value);
        }
        for &(csr, value) in &self.control {
            cpu.csr_write(csr as u16, value).unwrap();
        }
        cpu.write_satp(satp(0, 1));
        cpu.set_privilege(self.initial);
        cpu.set_pc(if self.initial == Priv::User {
            USER_PROGRAM
        } else {
            PROGRAM
        });
    }
}

/// Which driver runs the native hart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Driver {
    /// Code is compiled at its first arrival.
    Eager,
    /// The profile decides what is compiled.
    Profiled,
    /// Each region is also compared by `RAX_JIT_VERIFY`.
    Verified,
    /// Slices that continue in the guest's handlers, as a machine runs them.
    Machine,
}

const DRIVERS: [Driver; 4] = [
    Driver::Eager,
    Driver::Profiled,
    Driver::Verified,
    Driver::Machine,
];

/// Execute one step and enter the handler of a call.
fn step(cpu: &mut RiscVCpu) -> RiscVExit {
    let exit = cpu.step();
    if exit == RiscVExit::Ecall {
        cpu.deliver_ecall_trap();
    }
    exit
}

/// Execute `budget` steps natively. The drivers of the hart alone also end at an
/// exit, which is returned.
fn run_native(cpu: &mut RiscVCpu, driver: Driver, budget: u64) -> RiscVExit {
    if driver != Driver::Machine {
        let policy = Policy {
            level: OptLevel::O2,
            eager: driver != Driver::Profiled,
            verify: driver == Driver::Verified,
            defers_devices: false,
            time: TimeSource::Hart,
            continues_in_handlers: false,
            deliver: RiscVCpu::deliver_trap,
        };
        return cpu.run_regions(budget, &policy);
    }
    let options = SliceOptions {
        process: false,
        continues_in_handlers: true,
        time: SliceTime::Fixed,
    };
    let mut remaining = budget;
    while remaining != 0 {
        let run = cpu.run_native_slice(remaining, &options);
        assert!(run.consumed <= remaining);
        remaining -= run.consumed;
        if run.outcome == NativeOutcome::Interpret && remaining != 0 {
            step(cpu);
            remaining -= 1;
        }
    }
    RiscVExit::Continue
}

fn run_direct(cpu: &mut RiscVCpu, driver: Driver, budget: u64) -> RiscVExit {
    if driver != Driver::Machine {
        return cpu.run(budget);
    }
    for _ in 0..budget {
        step(cpu);
    }
    RiscVExit::Continue
}

fn memory(cpu: &RiscVCpu) -> Vec<u8> {
    let mut bytes = vec![0; RAM_LEN];
    cpu.read_memory(RAM, &mut bytes).unwrap();
    bytes
}

/// Describe the first difference of the harts, if there is one.
fn difference(native: &RiscVCpu, direct: &RiscVCpu) -> Option<String> {
    let (left, right) = (native.checkpoint_state(), direct.checkpoint_state());
    if left != right {
        let (left, right) = (format!("{left:#x?}"), format!("{right:#x?}"));
        let lines: Vec<_> = left
            .lines()
            .zip(right.lines())
            .enumerate()
            .filter(|(_, (left, right))| left != right)
            .take(12)
            .map(|(line, (left, right))| format!("{line}: {} / {}", left.trim(), right.trim()))
            .collect();
        return Some(lines.join("\n"));
    }
    let (left, right) = (memory(native), memory(direct));
    if left == right {
        return None;
    }
    let offset = left.iter().zip(&right).position(|(a, b)| a != b)?;
    Some(format!(
        "memory at {:#x}: {:#04x} / {:#04x}",
        RAM + offset as u64,
        left[offset],
        right[offset]
    ))
}

/// The last instructions before a difference, executed again by an interpreter.
fn trace(before: &CoreContext, memory: &[u8], driver: Driver, budget: u64) -> String {
    let board = Board::new(RAM, RAM_LEN, RAM..RAM + RAM_LEN as u64, true);
    let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(board));
    cpu.write_memory(RAM, memory).unwrap();
    before.clone().install_architectural(&mut cpu);
    let mut lines = Vec::new();
    for _ in 0..budget {
        lines.push(format!(
            "{:?} {:#x} {}",
            cpu.privilege(),
            cpu.pc(),
            cpu.disasm_pc()
        ));
        if step(&mut cpu) != RiscVExit::Continue && driver != Driver::Machine {
            break;
        }
    }
    lines[lines.len().saturating_sub(40)..].join("\n")
}

/// What the programs reached, by name.
type Coverage = BTreeMap<String, u64>;

fn note(coverage: &mut Coverage, cpu: &RiscVCpu, exit: RiscVExit) {
    let name = match exit {
        RiscVExit::Trap(trap) => format!("cause {}", trap.cause),
        RiscVExit::Continue => format!("{:?}", cpu.privilege()),
        exit => format!("{exit:?}"),
    };
    *coverage.entry(name).or_default() += 1;
    let mode = cpu.fcsr() >> 5;
    if cpu.fcsr() & 0x1f != 0 {
        *coverage.entry(format!("flags in mode {mode}")).or_default() += 1;
    }
}

fn compare(system: &System, driver: Driver, seed: u64, coverage: &mut Coverage) {
    // Budgets and interrupts of the slices.
    let mut random = Random::new(seed);
    let (mut native, mut direct) = (system.hart(), system.hart());
    for slice in 0..SLICES {
        // An interrupt between a store to a page table and its fence is no
        // problem: the handlers access no memory.
        if random.one_in(6) {
            let line = 1 << pick(&mut random, &[1, 3, 5, 7, 9, 11]);
            let pending = random.one_in(2);
            for cpu in [&mut native, &mut direct] {
                cpu.set_interrupt_pending(line, pending);
            }
        }
        let budget = match random.below(4) {
            0 => 1,
            1 => 1 + random.below(8),
            2 => 1 + random.below(60),
            _ => 1 + random.below(600),
        };
        let before = (direct.checkpoint_state(), memory(&direct));
        let left = run_native(&mut native, driver, budget);
        let right = run_direct(&mut direct, driver, budget);
        let differs = difference(&native, &direct);
        if left != right || differs.is_some() {
            panic!(
                "{driver:?} seed {seed:#x} slice {slice} of {budget} steps, native / direct: \
                 {left:x?} / {right:x?}\n{}\n{}",
                differs.unwrap_or_default(),
                trace(&before.0, &before.1, driver, budget)
            );
        }
        note(coverage, &direct, right);
        if driver != Driver::Machine {
            for cpu in [&mut native, &mut direct] {
                if right == RiscVExit::Ecall {
                    cpu.deliver_ecall_trap();
                }
            }
        }
    }
    let stats = native.jit_stats();
    let entries = [
        ("native executions", stats.native_executions),
        ("interpreted", stats.interpreter_fallbacks),
        ("instructions", native.instret()),
    ];
    for (name, count) in entries {
        *coverage.entry(name.to_string()).or_default() += count;
    }
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// `RAX_RISCV_JIT_SEED` and `RAX_RISCV_JIT_PROGRAMS` replace the first seed and
/// the number of programs. Each program has a seed of its own.
#[test]
fn programs_that_change_the_system_match_direct_execution() {
    let first = setting("RAX_RISCV_JIT_SEED", SEED);
    let mut coverage = Coverage::new();
    for index in 0..setting("RAX_RISCV_JIT_PROGRAMS", PROGRAMS) {
        let seed = first
            .wrapping_add(index)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            | 1;
        let system = System::random(&mut Random::new(seed));
        for driver in DRIVERS {
            compare(&system, driver, seed, &mut coverage);
        }
    }
    println!("seed {first:#x}: {coverage:?}");
    for name in [
        "User",
        "Supervisor",
        "Machine",
        "cause 2",
        "cause 12",
        "cause 13",
        "cause 15",
        "Ecall",
        "Wfi",
        "flags in mode 0",
        "flags in mode 1",
        "flags in mode 2",
        "flags in mode 3",
        "flags in mode 4",
    ] {
        // The same number of other programs can miss a rare one.
        let is_reached = coverage.contains_key(name) || first != SEED;
        assert!(is_reached, "{name} in {coverage:?}");
    }
    assert!(coverage["native executions"] > coverage["instructions"] / 100);
}
