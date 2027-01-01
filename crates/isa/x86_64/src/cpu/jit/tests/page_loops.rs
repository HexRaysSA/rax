//! Loops that move addresses through several pages.
//!
//! Native code translates the addresses of such a loop once and uses the result
//! until an access can leave its page. The random loops have accesses on some
//! paths only, steps of both signs, indices, tables, addresses from memory and
//! instructions of the interpreter. They start near pages with other frames,
//! without permissions or without a translation. Native code runs in regions with
//! any number of iterations, in chains and under an instruction budget. Between
//! two slices the pages can change, and the CPU can lose its translations or
//! receive a request. The interpreter then runs the same number of instructions,
//! and all registers, flags and the memory have to agree.
//!
//! `RAX_PAGE_LOOP_SEED` replaces the seed and `RAX_PAGE_LOOP_PROGRAMS` the number
//! of programs.

use std::sync::Arc;

use rax_contracts::{RetirementStop, VcpuExit};
use rax_core::sync::kick::kick_bits;
use rax_memory::ordering::HostOrdering;
use vm_memory::{Bytes, GuestAddress, GuestMemory};

use super::super::JitRegion;
use super::census::differential::{Random, differences, prepare};
use super::census::machine::{Machine, Mode};
use super::host::{compile_region, forget_regions, run_regions, scatter_accesses};
use super::random_operands::{randomize, setting};
use super::source_changes::{PAGE_TABLE, map_small_pages};
use crate::cpu::X86_64Vcpu;

const SEED: u64 = 0x7061_6765;
const PROGRAMS: u64 = 250;
/// Distance between two programs. No program reaches this size.
pub(super) const SPACING: u64 = 0x800;
/// Instructions that a program may retire.
const LIMIT: u64 = 40_000;
/// Slices that end a program early if they are short.
const SLICES: u64 = 60;
const HLT: u8 = 0xF4;
const NOP: u8 = 0x90;

pub(super) const RAX: u8 = 0;
pub(super) const RCX: u8 = 1;
pub(super) const RDX: u8 = 2;
pub(super) const RSP: u8 = 4;
pub(super) const RSI: u8 = 6;
pub(super) const RDI: u8 = 7;
/// Registers that hold values.
pub(super) const VALUES: [u8; 6] = [RAX, RCX, RDX, 8, 9, 10];
/// RBX, RBP, RSI, RSP and R16 are addresses.
pub(super) const BASES: [u8; 5] = [3, 5, RSI, RSP, 16];
/// Holds an element of a table.
pub(super) const ELEMENT: u8 = 11;
/// Base of an address that needs the index.
const FAR_BASE: u8 = 12;
/// Counts elements.
pub(super) const INDEX: u8 = 13;
/// Counts the iterations.
pub(super) const COUNT: u8 = 15;
const STEPS: [i32; 14] = [0, 0, 1, -1, 2, 4, 4, -4, 8, 8, -8, 24, -40, 200];

pub(super) const CODE: u64 = 0x10_0000;

/// Pages of the operands, and the memory behind two of them.
pub(super) const DATA: u64 = 0x18_0000;
const DATA_SIZE: usize = 0x1_0000;
pub(super) const MOVED: u64 = DATA + 0x1000;
pub(super) const MOVED_TO: u64 = 0x1A_0000;
pub(super) const ABSENT: u64 = DATA + 0x3000;
pub(super) const READ_ONLY: u64 = DATA + 0x6000;

/// Starts of the pages where runs change from one page to another.
pub(super) const BOUNDARIES: [(&str, u64); 5] = [
    ("two frames", MOVED),
    ("no page behind", ABSENT),
    ("no page in front", ABSENT + 0x1000),
    ("read-only page behind", READ_ONLY),
    ("read-only page in front", READ_ONLY + 0x1000),
];

const PRESENT: u64 = 1;
const WRITABLE: u64 = 2;
/// Present, writable, accessed and dirty.
pub(super) const PAGE_FLAGS: u64 = 0x63;
const CR0_WP: u64 = 1 << 16;

/// Map pages of 4 KiB with operands at [`BOUNDARIES`].
pub(super) fn map_operands(machine: &mut Machine) {
    map_small_pages(machine, false);
    let memory = &machine.memory;
    let map = |page: u64, entry: u64| {
        let address = GuestAddress(PAGE_TABLE + (page >> 12) * 8);
        memory.write_obj(entry, address).unwrap();
    };
    map(MOVED, MOVED_TO | PAGE_FLAGS);
    map(MOVED_TO, MOVED | PAGE_FLAGS);
    map(ABSENT, (ABSENT | PAGE_FLAGS) & !PRESENT);
    map(READ_ONLY, (READ_ONLY | PAGE_FLAGS) & !WRITABLE);
    let mut random = Random(0x5EED);
    let data: Vec<u8> = (0..DATA_SIZE).map(|_| random.next() as u8).collect();
    memory.write_slice(&data, GuestAddress(DATA)).unwrap();
    memory.write_slice(&data, GuestAddress(MOVED_TO)).unwrap();
}

/// Registers for a program at `pc` with the pointer `base` in RBX, RSP and R12.
/// The TLB is empty.
pub(super) fn start(machine: &mut Machine, pc: u64, base: u64, state: u64) {
    prepare(machine, pc, state);
    let regs = &mut machine.cpu.regs;
    (regs.rbx, regs.rsp, regs.r12) = (base, base, base);
    (regs.rsi, regs.rdi) = (DATA + 0x8000, DATA + 0x9000);
    machine.cpu.sregs.cr0 |= CR0_WP;
    machine.cpu.mmu.flush_tlb();
}

/// A source of random choices.
pub(super) struct Choices(Random);

impl Choices {
    pub(super) fn below(&mut self, count: usize) -> usize {
        ((self.0.next() >> 8) % count as u64) as usize
    }

    pub(super) fn pick<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.below(choices.len())]
    }

    pub(super) fn one_in(&mut self, count: usize) -> bool {
        self.below(count) == 0
    }
}

#[derive(Clone, Copy)]
pub(super) struct Operand {
    pub(super) base: Option<u8>,
    /// A register and the binary logarithm of its scale.
    pub(super) index: Option<(u8, u8)>,
    pub(super) displacement: i32,
}

impl Operand {
    pub(super) fn at(base: u8, displacement: i32) -> Self {
        Self {
            base: Some(base),
            index: None,
            displacement,
        }
    }

    /// The ModR/M byte, the SIB byte and the displacement.
    fn bytes(self, reg: u8) -> Vec<u8> {
        let (index, scale) = self.index.unwrap_or((RSP, 0));
        let (mode, base) = match self.base {
            Some(base) => (0x80, base & 7),
            // An absolute address.
            None => (0, 5),
        };
        let mut bytes = vec![
            mode | (reg & 7) << 3 | 4,
            scale << 6 | (index & 7) << 3 | base,
        ];
        bytes.extend(self.displacement.to_le_bytes());
        bytes
    }

    fn registers(self) -> (u8, u8) {
        (
            self.base.unwrap_or(0),
            self.index.map_or(0, |index| index.0),
        )
    }
}

/// An instruction with an operand in memory, `reg` and a mandatory or size
/// prefix. `opcode` can start with 0x0F. All forms have a REX or REX2 prefix, so
/// that registers of bytes are the lowest ones.
pub(super) fn insn(
    prefix: Option<u8>,
    is_wide: bool,
    opcode: &[u8],
    reg: u8,
    operand: Operand,
) -> Vec<u8> {
    let (base, index) = operand.registers();
    let bit = |register: u8, bit: u8| register >> bit & 1;
    let low = u8::from(is_wide) << 3 | bit(reg, 3) << 2 | bit(index, 3) << 1 | bit(base, 3);
    let high = bit(reg, 4) << 2 | bit(index, 4) << 1 | bit(base, 4);
    let mut code: Vec<u8> = prefix.into_iter().collect();
    if high == 0 {
        code.push(0x40 | low);
        code.extend(opcode);
    } else {
        let (map, opcode) = match opcode {
            [0x0F, rest @ ..] => (1 << 7, rest),
            opcode => (0, opcode),
        };
        code.extend([0xD5, map | high << 4 | low]);
        code.extend(opcode);
    }
    code.extend(operand.bytes(reg));
    code
}

/// An instruction with the registers `reg` and `rm`, the latter possibly R16.
pub(super) fn registers(is_wide: bool, opcode: &[u8], reg: u8, rm: u8) -> Vec<u8> {
    let low = u8::from(is_wide) << 3 | (reg >> 3 & 1) << 2 | rm >> 3 & 1;
    let mut code = match rm {
        16.. => vec![0xD5, 0x10 | low],
        _ => vec![0x40 | low],
    };
    code.extend(opcode);
    code.push(0xC0 | (reg & 7) << 3 | rm & 7);
    code
}

/// ADD r64, imm32.
pub(super) fn move_register(register: u8, step: i32) -> Vec<u8> {
    let mut code = registers(true, &[0x81], 0, register);
    code.extend(step.to_le_bytes());
    code
}

/// MOV r32, imm32.
pub(super) fn set_register(register: u8, value: u32) -> Vec<u8> {
    let mut code = registers(false, &[0xC7], 0, register);
    code.extend(value.to_le_bytes());
    code
}

/// A load, store or operation of the registers `VALUES` or a vector register.
pub(super) fn access(random: &mut Choices, operand: Operand) -> Vec<u8> {
    let value = random.pick(&VALUES);
    let vector = random.below(4) as u8;
    let wide = random.one_in(2);
    match random.below(16) {
        // MOV of a doubleword or quadword.
        0..=3 => insn(None, wide, &[random.pick(&[0x89, 0x8B])], value, operand),
        // MOV of a byte or a word.
        4 => insn(None, false, &[random.pick(&[0x88, 0x8A])], value, operand),
        5 => insn(
            Some(0x66),
            false,
            &[random.pick(&[0x89, 0x8B])],
            value,
            operand,
        ),
        // MOVZX and MOVSX.
        6 => {
            let opcode = random.pick(&[0xB6, 0xB7, 0xBE, 0xBF]);
            insn(None, wide, &[0x0F, opcode], value, operand)
        }
        // ADD, SUB, XOR and CMP, with the destination in memory or not.
        7 | 8 => {
            let opcode = random.pick(&[0x01, 0x03, 0x29, 0x2B, 0x31, 0x33, 0x39, 0x3B]);
            insn(None, wide, &[opcode], value, operand)
        }
        // INC and DEC.
        9 => insn(None, wide, &[0xFF], random.below(2) as u8, operand),
        // ADC, SBB, IMUL, BT, XADD and CMOVBE.
        14 => {
            let opcode = random.pick(&[0x11, 0x13, 0x19, 0x1B]);
            insn(None, wide, &[opcode], value, operand)
        }
        15 => {
            // IMUL and BT leave flags undefined. Those of an x86-64 host need not
            // be the ones of the interpreter.
            const OPCODES: [u8; 4] = [0xC1, 0x46, 0xAF, 0xA3];
            let count = if cfg!(target_arch = "x86_64") { 2 } else { 4 };
            let opcode = random.pick(&OPCODES[..count]);
            insn(None, wide, &[0x0F, opcode], value, operand)
        }
        // MOVUPS, MOVAPS, PADDD, MOVSS, MOVSD, ADDSD and MOVQ.
        10..=12 => {
            let (prefix, opcode) = random.pick(&[
                (None, 0x10),
                (None, 0x11),
                (None, 0x28),
                (Some(0x66), 0xFE),
                (Some(0x66), 0xD6),
                (Some(0xF3), 0x7E),
                (Some(0xF3), 0x10),
                (Some(0xF3), 0x11),
                (Some(0xF2), 0x10),
                (Some(0xF2), 0x11),
                (Some(0xF2), 0x58),
            ]);
            insn(prefix, false, &[0x0F, opcode], vector, operand)
        }
        // VMOVUPS and VPADDD of YMM registers.
        _ => {
            let (base, index) = operand.registers();
            if base >= 16 {
                return vec![NOP];
            }
            let inverted = !(vector >> 3 << 2 | (index >> 3) << 1 | base >> 3) << 5;
            let (prefix, opcode) = random.pick(&[(0, 0x10), (0, 0x11), (1, 0xFE)]);
            let source = if opcode == 0xFE { vector } else { 0 };
            let fields = (!source & 15) << 3 | 1 << 2 | prefix;
            let mut code = vec![0xC4, inverted | 1, fields, opcode];
            code.extend(operand.bytes(vector));
            code
        }
    }
}

pub(super) fn displacement(random: &mut Choices) -> i32 {
    random.below(160) as i32 - 64
}

/// One or a few instructions of a loop body.
fn item(random: &mut Choices, body: &mut Vec<Vec<u8>>) {
    let base = random.pick(&BASES);
    let value = random.pick(&VALUES);
    match random.below(26) {
        // A load of every iteration, and an instruction for some of them that can
        // write into the same page. Its flags may have a use.
        24 | 25 => {
            let near = Operand::at(base, displacement(random));
            body.push(insn(None, true, &[0x8B], value, near));
            let operand = Operand::at(base, near.displacement + 8 * random.below(4) as i32);
            // ADD, XOR, MOV, INC and DEC, NOT and NEG.
            let (opcode, digit) = random.pick(&[
                (0x01, None),
                (0x31, None),
                (0x89, None),
                (0xFF, Some(0)),
                (0xFF, Some(1)),
                (0xF7, Some(2)),
                (0xF7, Some(3)),
            ]);
            let wide = random.one_in(2);
            let mut update = insn(None, wide, &[opcode], digit.unwrap_or(value), operand);
            if random.one_in(2) {
                // SETB
                update.extend(registers(false, &[0x0F, 0x92], 0, random.pick(&VALUES)));
            }
            // TEST r32, imm32 and JZ rel8.
            let mut test = registers(false, &[0xF7], 0, COUNT);
            test.extend((1u32 << random.below(8)).to_le_bytes());
            test.extend([0x74, update.len() as u8]);
            body.push(test);
            body.push(update);
        }
        0..=8 => {
            let operand = Operand::at(base, displacement(random));
            body.push(access(random, operand));
        }
        9..=12 => {
            let operand = Operand {
                index: Some((INDEX, random.below(4) as u8)),
                ..Operand::at(base, displacement(random))
            };
            body.push(access(random, operand));
        }
        // An element of a table, which can lie in two pages. The table has a base
        // or an absolute address.
        13..=16 => {
            let mut select = registers(false, &[0x81], 4, ELEMENT);
            let bits = random.pick(&[2, 4, 6, 7, 8, 8, 9]);
            select.extend(((1u32 << bits) - 1).to_le_bytes());
            body.push(registers(false, &[0x89], value, ELEMENT));
            body.push(select);
            let (_, boundary) = random.pick(&BOUNDARIES);
            let absolute = Operand {
                base: None,
                index: None,
                displacement: boundary as i32 - 4 * random.below(0x300) as i32,
            };
            let near = Operand::at(base, displacement(random));
            let operand = Operand {
                index: Some((ELEMENT, random.below(4) as u8)),
                ..random.pick(&[absolute, near])
            };
            body.push(access(random, operand));
        }
        17 => {
            let operand = Operand {
                base: None,
                index: None,
                displacement: DATA as i32 + 8 * random.below(0x200) as i32,
            };
            body.push(access(random, operand));
        }
        // Accesses that not every iteration performs.
        18 | 19 => {
            let mut skipped = Vec::new();
            for _ in 0..1 + random.below(3) {
                skipped.push(if random.one_in(6) {
                    move_register(base, random.pick(&STEPS))
                } else {
                    let operand = Operand::at(random.pick(&BASES), displacement(random));
                    access(random, operand)
                });
            }
            // TEST r32, imm32 and JZ rel8.
            let mut test = registers(false, &[0xF7], 0, value);
            test.extend((1u32 << random.below(8)).to_le_bytes());
            let length = skipped.iter().map(Vec::len).sum::<usize>();
            body.push([test, vec![0x74, length as u8]].concat());
            body.append(&mut skipped);
        }
        // An address that memory replaces, mostly with a valid one.
        20 if random.one_in(3) => {
            let slot = Operand::at(base, displacement(random));
            let other = random.pick(&BASES);
            body.push(insn(None, true, &[0x89], other, slot));
            body.push(insn(None, true, &[0x8B], other, slot));
        }
        // PUSH RAX and POP RCX.
        20 | 21 => body.push(vec![0x50]),
        22 => body.push(vec![0x59]),
        // A vector register goes to memory and comes back.
        23 if random.one_in(2) => {
            let [stored, loaded, other] = [(); 3].map(|()| random.below(4) as u8);
            let slot = Operand::at(base, displacement(random) & !15);
            // MOVUPS and MOVAPS.
            let store = random.pick(&[0x11, 0x11, 0x29]);
            body.push(insn(None, false, &[0x0F, store], stored, slot));
            match random.below(5) {
                // XORPS of registers.
                0 | 1 => body.push(registers(false, &[0x0F, 0x57], other, loaded)),
                2 => {
                    let near = Operand::at(base, displacement(random));
                    body.push(access(random, near));
                }
                _ => {}
            }
            let shift = if random.one_in(4) { 8 } else { 0 };
            let place = Operand::at(base, slot.displacement + shift);
            let load = random.pick(&[0x10, 0x10, 0x28]);
            body.push(insn(None, false, &[0x0F, load], loaded, place));
        }
        _ => body.push(move_register(base, random.pick(&STEPS))),
    }
}

/// Instructions that change translations, use the interpreter or both.
const SPECIAL: &[&[u8]] = &[
    &[0x0F, 0x01, 0x3B],                         // invlpg [rbx]
    &[0x9C, 0x9D],                               // pushfq; popfq
    &[0xF0, 0x48, 0x0F, 0xC1, 0x03],             // lock xadd [rbx], rax
    &[0x87, 0x0B],                               // xchg [rbx], ecx
    &[0x31, 0xD2, 0x49, 0xF7, 0xF7],             // xor edx, edx; div r15
    &[0xF3, 0x0F, 0xB8, 0xC1],                   // popcnt eax, ecx
    &[0xE8, 0, 0, 0, 0, 0x5A],                   // call .+5; pop rdx
    &[0x48, 0x8D, 0x3B, 0x51, 0xB9, 9, 0, 0, 0], // lea rdi, [rbx]; push rcx; mov ecx, 9
    &[0xF3, 0xAA, 0x59],                         // rep stosb; pop rcx
];

/// A loop with up to 600 iterations and a random end.
fn add_loop(random: &mut Choices, program: &mut Vec<Vec<u8>>) {
    let index = random.below(256) as u32;
    // The step of a narrow index can wrap at 2^32.
    let is_narrow = random.one_in(4);
    let is_high = is_narrow && random.one_in(2);
    let index = if is_high { index.wrapping_neg() } else { index };
    program.push(set_register(INDEX, index));
    program.push(set_register(COUNT, 1 + random.below(600) as u32));
    let far = random.one_in(4).then(|| {
        // With a high index, the address is valid until the index wraps.
        let scale = random.below(4) as u8;
        let distance = u64::from(is_high) << (32 + scale);
        let base = (DATA + 0x8000).wrapping_sub(distance);
        program.push([&[0x49, 0xBC][..], &base.to_le_bytes()].concat()); // mov r12, base
        scale
    });
    let head = program.len();
    if let Some(scale) = far {
        let operand = Operand {
            index: Some((INDEX, scale)),
            ..Operand::at(FAR_BASE, displacement(random))
        };
        let opcode = random.pick(&[0x89, 0x8B, 0x01, 0x03, 0x39]);
        // With this prefix, the address has 32 bits.
        let prefix = random.one_in(3).then_some(0x67);
        let value = random.pick(&VALUES);
        program.push(insn(prefix, random.one_in(2), &[opcode], value, operand));
    }
    for _ in 0..1 + random.below(6) {
        item(random, program);
    }
    if random.one_in(6) {
        let special = random.pick(SPECIAL);
        if special[0] == 0xF3 && special[1] == 0xAA {
            program.push(SPECIAL[SPECIAL.len() - 2].to_vec());
        }
        program.push(special.to_vec());
    }
    for register in BASES {
        if random.one_in(2) {
            program.push(move_register(register, random.pick(&STEPS)));
        }
    }
    let mut step = registers(!is_narrow, &[0x81], 0, INDEX);
    step.extend(random.pick(&[1i32, 1, -1, 4]).to_le_bytes());
    program.push(step);
    // DEC R15D, SUB R15, 1, or one of them in front of instructions that keep the
    // flags. The other end has a count of its own in R14 and compares it.
    match random.below(5) {
        0 => program.push(registers(false, &[0xFF], 1, COUNT)),
        1 => program.push(move_register(COUNT, -1)),
        2 => {
            program.push(registers(true, &[0xFF], 1, COUNT));
            // LEA RCX, [RCX + 8]
            let next = Operand::at(RCX, 8);
            program.push(insn(None, true, &[0x8D], RCX, next));
        }
        3 => {
            program.push(move_register(COUNT, -1));
            program.push(registers(true, &[0x85], COUNT, COUNT));
        }
        _ => {
            program.push(move_register(COUNT, -1));
            let mut compare = registers(false, &[0x81], 7, COUNT);
            compare.extend(0u32.to_le_bytes());
            program.push(compare);
        }
    }
    let (branch, conditional): (Vec<u8>, Option<Vec<u8>>) = match random.below(3) {
        // JNZ rel32, or JZ over a JMP rel32.
        0 | 1 => (vec![0x0F, 0x85], None),
        _ => (vec![0xE9], Some(vec![0x74, 5])),
    };
    program.extend(conditional);
    let body: usize = program[head..].iter().map(Vec::len).sum();
    let distance = (body + branch.len() + 4) as i32;
    program.push([branch, (-distance).to_le_bytes().to_vec()].concat());
}

/// The same machine twice. One of them has no native code.
pub(super) struct Pair {
    pub(super) native: Machine,
    direct: Machine,
}

/// Two machines with the operands of [`map_operands`].
pub(super) fn machines() -> Pair {
    let mut pair = Pair {
        native: Machine::new(Mode::Long),
        direct: Machine::new(Mode::Long),
    };
    pair.both(map_operands);
    pair.direct.cpu.jit_disabled_by_embedder = true;
    pair
}

impl Pair {
    pub(super) fn both(&mut self, change: impl Fn(&mut Machine)) {
        change(&mut self.native);
        change(&mut self.direct);
    }

    /// Put `code` at `pc`, and a HLT behind it.
    pub(super) fn load(&mut self, pc: u64, code: &[u8]) {
        assert!(code.len() < SPACING as usize, "{}", code.len());
        self.both(|machine| {
            let code = [code, &[HLT]].concat();
            machine.memory.write_slice(&code, GuestAddress(pc)).unwrap();
        });
        // Another program was at this address.
        self.both(|machine| forget_regions(&mut machine.cpu));
    }

    /// The registers of [`start`]. Native code can access memory and call.
    pub(super) fn start(&mut self, pc: u64, base: u64, state: u64) {
        self.both(|machine| {
            start(machine, pc, base, state);
            machine.cpu.set_jit_mem(true);
            machine.cpu.set_jit_call(true);
        });
    }

    /// Differences of registers and of the complete memory.
    fn differences(&self) -> Vec<String> {
        let mut found = differences(&self.native, &self.direct, 0, &[]);
        // SAFETY: no vCPU runs, so nothing writes to the memory while the slices
        // exist.
        let (native, direct) = unsafe { (image(&self.native), image(&self.direct)) };
        if native != direct {
            let offset = (0..native.len())
                .find(|&offset| native[offset] != direct[offset])
                .unwrap_or_default();
            found.push(format!(
                "memory at {offset:#x}: native={:02x?} interpreter={:02x?}",
                &native[offset..(offset + 16).min(native.len())],
                &direct[offset..(offset + 16).min(direct.len())]
            ));
        }
        found
    }

    /// Let the interpreter follow a slice of native code that retired `count`
    /// instructions and ended with `stop`.
    fn follow(&mut self, count: u64, stop: &RetirementStop) -> Vec<String> {
        let is_done = matches!(stop, RetirementStop::BudgetExhausted);
        // The attempt that stops the CPU does not retire if it faults.
        let budget = if is_done { count } else { count + 1 };
        let cpu = &mut self.direct.cpu;
        let mut direct = cpu.run_retirement_budget_inner(budget).unwrap();
        if !is_done && direct.retired == budget {
            // HLT retires, and is the last instruction of `count`.
            direct.stop = RetirementStop::BudgetExhausted;
        }
        let mut found = self.differences();
        let (native, interpreted) = (format!("{stop:?}"), format!("{:?}", direct.stop));
        if native != interpreted || count != direct.retired {
            found.push(format!(
                "native ends with {native} after {count}, interpreter with {interpreted} after {}",
                direct.retired
            ));
        }
        found
    }

    /// Run exactly `budget` instructions, or up to the end of the program.
    pub(super) fn assert_agrees(&mut self, budget: u64, label: &str) -> (u64, RetirementStop) {
        let cpu = &mut self.native.cpu;
        cpu.drain_smc();
        region_at_rip(cpu);
        let run = cpu.run_retirement_budget_inner(budget).unwrap();
        let found = self.follow(run.retired, &run.stop);
        assert!(found.is_empty(), "{label} {}: {found:#?}", run.retired);
        (run.retired, run.stop)
    }
}

/// The guest memory.
///
/// # Safety
///
/// Nothing may write to the memory while the slice exists.
unsafe fn image(machine: &Machine) -> &[u8] {
    let len = machine.memory.last_addr().0 as usize + 1;
    let slice = machine.memory.get_slice(GuestAddress(0), len).unwrap();
    // SAFETY: the mapping holds `len` bytes, lives as long as `machine`, and the
    // caller excludes writes.
    unsafe { std::slice::from_raw_parts(slice.ptr_guard().as_ptr(), len) }
}

/// Region at RIP, from the region table or compiled now. The regions of every
/// other program are optimized.
fn region_at_rip(cpu: &mut X86_64Vcpu) -> Option<Arc<JitRegion>> {
    let rip = cpu.regs.rip;
    let key = cpu.jit_cache_key(rip);
    if !cpu.jit_cache.contains_key(&key) {
        let is_optimized = (rip - CODE) / SPACING % 2 == 1;
        let region = compile_region(cpu, true, is_optimized);
        cpu.jit_cache.insert(key, region);
    }
    let region = cpu.jit_cache.get(&key).cloned().flatten();
    region.filter(|region| cpu.jit_source_pages_accessible(region))
}

/// Whether a loop of `region` has a second copy, which a guard enters.
fn has_copies(region: &JitRegion) -> bool {
    let (base, len) = region.exec.mapping_bounds();
    // SAFETY: the mapping belongs to the region and is readable.
    let code = unsafe { std::slice::from_raw_parts(base, len) };
    #[cfg(target_arch = "x86_64")]
    {
        // LAHF; SETO AL; PUSH RAX, and shortly behind it the largest number of
        // iterations as an immediate.
        const PARKS_FLAGS: [u8; 5] = [0x9F, 0x0F, 0x90, 0xC0, 0x50];
        const MOST_ITERATIONS: [u8; 4] = 1023u32.to_le_bytes();
        code.windows(24).any(|bytes| {
            bytes.starts_with(&PARKS_FLAGS) && bytes.windows(4).any(|word| word == MOST_ITERATIONS)
        })
    }
    #[cfg(target_arch = "aarch64")]
    {
        use rax_smir::abi::aarch64::Aarch64GuestRegs;

        // STR X<t>, [X28, #PAGE_LOOP_OFFSET + 8]
        let pin = (Aarch64GuestRegs::PAGE_LOOP_OFFSET as u32 / 8 + 1) << 10 | 28 << 5;
        code.chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .any(|word| word & !31 == 0xF900_0000 | pin)
    }
}

fn has_successors(region: &JitRegion) -> bool {
    #[cfg(target_arch = "x86_64")]
    return region.fast_chainable;
    #[cfg(target_arch = "aarch64")]
    return region.max_slice_insns.is_some();
}

/// How a program runs.
#[derive(Clone, Copy, Debug)]
struct Run {
    pc: u64,
    seed: u64,
    ordering: HostOrdering,
    /// Whether the slices are short.
    is_short: bool,
    /// Exchange the frames of two pages between slices.
    moves_pages: bool,
}

impl Run {
    /// Whether native code does not look at the last page of an access.
    fn has_scattered_accesses(self) -> bool {
        self.seed & 1 != 0
    }
}

/// Choose addresses in front of and behind [`BOUNDARIES`], or in pages that can
/// be read and written.
fn set_addresses(pair: &mut Pair, run: Run) {
    let mut random = Choices(Random(run.seed));
    let is_mapped = random.below(4) != 0;
    let addresses = BASES.map(|register| {
        let boundary = if is_mapped {
            DATA + 0x1000 * (0x20 + random.below(4) as u64)
        } else {
            random.pick(&BOUNDARIES).1
        };
        let distance = random.below(0x1800) as i64 - 0xC00;
        let aligned = if random.one_in(4) { -1 } else { -16 };
        let address = boundary.wrapping_add_signed(distance & aligned);
        (register, address)
    });
    let vectors = random.0.next();
    pair.start(run.pc, DATA, run.seed & 0xFF);
    pair.both(|machine| {
        randomize(machine, vectors);
        for (register, address) in addresses {
            machine.cpu.set_reg(register, address, 8);
        }
    });
}

/// Exchange the frames behind two pages of operands.
fn move_pages(pair: &mut Pair) {
    pair.both(|machine| {
        let [first, second] =
            [0x20, 0x22].map(|page| GuestAddress(PAGE_TABLE + ((DATA >> 12) + page) * 8));
        let memory = &machine.memory;
        let [one, other]: [u64; 2] = [first, second].map(|entry| memory.read_obj(entry).unwrap());
        memory.write_obj(other, first).unwrap();
        memory.write_obj(one, second).unwrap();
        machine.cpu.mmu.flush_tlb();
    });
}

/// Run a slice of native code. Returns the retired instructions and the reason
/// for the end.
fn run_slice(cpu: &mut X86_64Vcpu, random: &mut Choices, run: Run) -> (u64, RetirementStop) {
    let before = cpu.insn_count;
    #[cfg(target_arch = "aarch64")]
    cpu.mmu.set_host_ordering(run.ordering);
    match random.below(24) {
        0 => cpu.mmu.flush_tlb(),
        1 => cpu.kick.raise(kick_bits::TLB),
        2 => cpu.kick.raise(kick_bits::TLB | kick_bits::SMC),
        3 => cpu.kick.raise(kick_bits::IRQ),
        _ => {}
    }
    cpu.drain_smc();
    let region = region_at_rip(cpu);
    match (random.below(4), region) {
        (0, Some(region)) => {
            let iterations = match random.below(if run.is_short { 2 } else { 4 }) {
                0 => 1 + random.below(4),
                1 => 1 + random.below(60),
                _ => 1 + random.below(3000),
            };
            cpu.jit_run_region_native_with_budget(&region, iterations as u64);
        }
        (1 | 2, Some(region)) if has_successors(&region) => {
            let hops = random.pick(&[1, 3, 128]);
            let limits = [1, 7, 64, 1000, 6000, LIMIT];
            let choices = if run.is_short { 4 } else { limits.len() };
            run_regions(cpu, &region, hops, random.pick(&limits[..choices]));
        }
        _ => {
            let limits = [1, 2, 3, 7, 20, 50, 200, 1000, 6000, LIMIT];
            let choices = if run.is_short { 8 } else { limits.len() };
            let budget = random.pick(&limits[..choices]);
            let run = cpu.run_retirement_budget_inner(budget).unwrap();
            assert!(run.retired <= budget, "{} > {budget}", run.retired);
            cpu.kick.take(kick_bits::IRQ);
            return (run.retired, run.stop);
        }
    }
    cpu.kick.take(kick_bits::IRQ);
    let exit = cpu.jit_callout_exit.take();
    let count = cpu.insn_count - before;
    // The helper of a CALL yields to the VMM after 1 ms with this exit.
    let exit = exit.filter(|exit| !matches!(exit, VcpuExit::Hlt) || cpu.halted);
    if let Some(exit) = exit {
        return (count, RetirementStop::Exit(exit));
    }
    if count == 0 || cpu.jit_has_fault() {
        // The interpreter executes the instruction, which may fault.
        let run = cpu.run_retirement_budget_inner(1).unwrap();
        return (count + run.retired, run.stop);
    }
    (count, RetirementStop::BudgetExhausted)
}

struct Outcome {
    retired: u64,
    reached_end: bool,
}

/// Run a program in both machines until it ends or its slices are used up.
fn run(pair: &mut Pair, run: Run, program: &[Vec<u8>]) -> Result<Outcome, Vec<String>> {
    pair.load(run.pc, &program.concat());
    if run.has_scattered_accesses() {
        scatter_accesses(&mut pair.native.cpu, run.pc..run.pc + SPACING);
    }
    set_addresses(pair, run);
    let mut random = Choices(Random(run.seed ^ 0x51_1CE5));
    let mut retired = 0;
    for _ in 0..SLICES {
        let from = pair.native.cpu.regs.rip;
        let (count, stop) = run_slice(&mut pair.native.cpu, &mut random, run);
        let mut found = pair.follow(count, &stop);
        retired += count;
        if !found.is_empty() {
            found.push(format!(
                "slice of {count} from offset {:#x} up to instruction {retired}",
                from.wrapping_sub(run.pc)
            ));
            return Err(found);
        }
        if !matches!(stop, RetirementStop::BudgetExhausted) {
            let reached_end = matches!(stop, RetirementStop::Exit(VcpuExit::Hlt));
            return Ok(Outcome {
                retired,
                reached_end,
            });
        }
        if retired >= LIMIT {
            break;
        }
        if run.moves_pages {
            move_pages(pair);
        }
    }
    Ok(Outcome {
        retired,
        reached_end: false,
    })
}

/// Replace instructions by NOPs as long as the machines still disagree.
fn minimize(settings: Run, mut program: Vec<Vec<u8>>) -> (Vec<Vec<u8>>, Vec<String>) {
    let mut message = vec!["fails only in sequence".into()];
    for index in 0..program.len() {
        let nops = vec![NOP; program[index].len()];
        let original = std::mem::replace(&mut program[index], nops);
        match run(&mut machines(), settings, &program) {
            Ok(_) => program[index] = original,
            Err(found) => message = found,
        }
    }
    (program, message)
}

/// What the programs of [`compare`] have done.
pub(super) struct Totals {
    pub(super) retired: u64,
    /// Programs that reached their end.
    pub(super) complete: u64,
    /// Programs whose first region has the form that the test looks for.
    pub(super) with_form: u64,
}

/// Run `count` programs of `generate` in slices of native code, and let the
/// interpreter follow. A difference panics with a short program that has it.
pub(super) fn compare(
    seed: u64,
    count: u64,
    generate: impl Fn(&mut Choices) -> Vec<Vec<u8>>,
    has_form: impl Fn(&JitRegion) -> bool,
) -> Totals {
    let mut random = Choices(Random(seed));
    let mut pair = machines();
    let mut pc = CODE;
    let mut totals = Totals {
        retired: 0,
        complete: 0,
        with_form: 0,
    };
    for index in 0..count {
        if pc + SPACING > DATA {
            (pair, pc) = (machines(), CODE);
        }
        let program = generate(&mut random);
        let settings = Run {
            pc,
            seed: random.0.next(),
            ordering: random.pick(&[
                HostOrdering::Relaxed,
                HostOrdering::AcquireRelease,
                HostOrdering::Barriers,
            ]),
            is_short: random.one_in(2),
            moves_pages: random.one_in(3),
        };
        let outcome = match run(&mut pair, settings, &program) {
            Ok(outcome) => outcome,
            Err(found) => {
                let (shortest, message) = minimize(settings, program.clone());
                panic!(
                    "seed={seed} program={index} {settings:?}\n{found:#?}\n{program:02x?}\n\
                     shortest program that differs:\n{shortest:02x?}\n{message:#?}"
                );
            }
        };
        pair.native.cpu.regs.rip = pc;
        let region = region_at_rip(&mut pair.native.cpu);
        totals.with_form += u64::from(region.is_some_and(|region| has_form(&region)));
        totals.retired += outcome.retired;
        totals.complete += u64::from(outcome.reached_end);
        pc += SPACING;
        if !outcome.reached_end {
            // The last slice can have exchanged pages, and a fault can leave
            // different translations behind.
            (pair, pc) = (machines(), CODE);
        }
    }
    totals
}

#[test]
fn loops_over_pages_match_the_interpreter() {
    let seed = setting("RAX_PAGE_LOOP_SEED", SEED);
    let count = setting("RAX_PAGE_LOOP_PROGRAMS", PROGRAMS);
    let loops = |random: &mut Choices| {
        let mut program = Vec::new();
        for _ in 0..1 + random.below(3) {
            add_loop(random, &mut program);
        }
        program
    };
    let Totals {
        retired,
        complete,
        with_form: with_copies,
    } = compare(seed, count, loops, has_copies);
    println!(
        "[page loops] seed={seed} programs={count} complete={complete} \
         with copies={with_copies} retired={retired}"
    );
    assert!(complete > count / 8, "{complete} programs ended");
    assert!(
        with_copies > count / 4,
        "{with_copies} programs with a copy"
    );
    assert!(retired > 200 * count, "{retired} instructions");
}

/// MOV ECX, 0; L: `body`; INC RCX; CMP RCX, `count`; JNE L.
pub(super) fn counted_loop(body: &[Vec<u8>], count: u32) -> Vec<u8> {
    let mut code = set_register(RCX, 0);
    let body = body.concat();
    code.extend(&body);
    code.extend([0x48, 0xFF, 0xC1, 0x48, 0x81, 0xF9]);
    code.extend(count.to_le_bytes());
    let distance = body.len() as i32 + 10 + 6;
    code.extend([0x0F, 0x85]);
    code.extend((-distance).to_le_bytes());
    code
}

/// Whether the region at RIP has a loop with two copies.
fn starts_with_copies(pair: &mut Pair) -> bool {
    let region = region_at_rip(&mut pair.native.cpu).expect("the program has a region");
    has_copies(&region)
}

/// An instruction that can change translations or access rights.
#[test]
fn loops_that_change_translations_have_one_copy() {
    let load = insn(None, true, &[0x8B], RAX, Operand::at(RSI, 0));
    // An x86-64 host counts the instructions in front of the locked one.
    let copies_atomics = cfg!(target_arch = "aarch64");
    let changes: [(&str, &[u8], bool); 5] = [
        ("nop", &[NOP], true),
        (
            "lock xadd [rdi], rax",
            &[0xF0, 0x48, 0x0F, 0xC1, 0x07],
            copies_atomics,
        ),
        ("invlpg [rdi]", &[0x0F, 0x01, 0x3F], false),
        ("pushfq; popfq", &[0x9C, 0x9D], false),
        (
            "mov rdx, cr3; mov cr3, rdx",
            &[0x0F, 0x20, 0xDA, 0x0F, 0x22, 0xDA],
            false,
        ),
    ];
    for ((name, change, expected), pc) in changes.into_iter().zip((CODE..).step_by(0x100)) {
        let mut pair = machines();
        pair.load(pc, &counted_loop(&[load.clone(), change.to_vec()], 100));
        pair.start(pc, DATA + 0x8000, 0);
        assert_eq!(starts_with_copies(&mut pair), expected, "{name}");
        let (_, stop) = pair.assert_agrees(1000, name);
        assert!(
            matches!(stop, RetirementStop::Exit(VcpuExit::Hlt)),
            "{name} {stop:?}"
        );
    }
}

/// A run ends after any number of instructions, whichever copy executes it.
#[test]
fn budgets_end_a_copied_loop_exactly() {
    let step = |register: u8| move_register(register, 0x90);
    let body = [
        insn(None, true, &[0x8B], RAX, Operand::at(RSI, 0)),
        insn(None, true, &[0x01], RAX, Operand::at(RDI, 8)),
        step(RSI),
        step(RDI),
    ];
    let mut pair = machines();
    pair.load(CODE, &counted_loop(&body, 200));
    pair.start(CODE, DATA, 0);
    assert!(starts_with_copies(&mut pair));
    for slice in (1..40).chain([63, 64, 65, 127, 200, 333, 700]) {
        pair.start(CODE, DATA, slice);
        let instructions = 60 * slice.min(20);
        let mut retired = 0;
        while retired < instructions {
            let (count, _) = pair.assert_agrees(slice, "a slice");
            assert_eq!(count, slice);
            retired += count;
            if retired + slice > 1 + 7 * 200 {
                break;
            }
        }
    }
}

/// The guard can check the alignment for all iterations. An address that is not
/// aligned faults at the first access that needs it, in any iteration.
#[test]
fn unaligned_operands_fault_where_the_interpreter_does() {
    let vector = |prefix, opcode, operand| insn(prefix, false, &[0x0F, opcode], 0, operand);
    let far = Operand {
        index: Some((RDX, 1)),
        ..Operand::at(RDI, -0x20)
    };
    let mut pc = CODE;
    for step in [16, 8, 4] {
        let body = [
            vector(None, 0x28, Operand::at(RSI, 0x30)), // movaps xmm0, [rsi + 30h]
            vector(Some(0x66), 0xFE, far),              // paddd xmm0, [rdi + rdx * 2 - 20h]
            vector(None, 0x11, Operand::at(RDI, 4)),    // movups [rdi + 4], xmm0
            move_register(RSI, 16),
            move_register(RDX, step),
        ];
        let mut pair = machines();
        for (rsi, rdi, rdx) in [
            (0, 0, 0),
            (8, 0, 0),
            (0, 8, 0),
            (0, 1, 0),
            (0, 0, 4),
            (4, 4, 2),
        ] {
            // The guard finds translations of the first pages.
            let first = [
                insn(None, true, &[0x8B], RAX, Operand::at(RSI, 0x30)),
                insn(None, true, &[0x8B], RAX, far),
                insn(None, true, &[0x89], RAX, Operand::at(RDI, 4)),
            ];
            let code = [first.concat(), counted_loop(&body, 700)].concat();
            pair.load(pc, &code);
            pair.start(pc, DATA + 0x20_000, 0);
            assert!(starts_with_copies(&mut pair));
            pair.both(|machine| {
                let regs = &mut machine.cpu.regs;
                regs.rsi = DATA + 0x20_FC0 + rsi;
                regs.rdi = DATA + 0x24_FE0 + rdi;
                regs.rdx = rdx;
            });
            let starts_aligned = rsi % 16 == 0 && (rdi + 2 * rdx) % 16 == 0;
            let stays_aligned = starts_aligned && step % 8 == 0;
            let label = format!("step {step} from {rsi} {rdi} {rdx}");
            let (retired, stop) = pair.assert_agrees(LIMIT, &label);
            let reached_end = matches!(stop, RetirementStop::Exit(VcpuExit::Hlt));
            assert_eq!(reached_end, stays_aligned, "{label}: {stop:?}");
            // Four instructions are in front of the loop, and eight in an iteration.
            assert_eq!(retired > 4 + 8, starts_aligned, "{label}: {retired}");
            pc += 0x80;
        }
    }
}

/// An instruction that loads and stores its operand in some iterations only, next to
/// loads of every iteration: a translation for loads does not serve it. The page is
/// read-only, so that the store faults in the first iteration that has it.
#[test]
fn a_store_of_some_iterations_does_not_use_a_translation_for_loads() {
    /// Iteration with the first store.
    const FIRST: u32 = 64;
    let slot = Operand::at(RSI, 8);
    // Native code can differ when nothing reads the flags.
    let set_if_below = registers(false, &[0x0F, 0x92], 0, RDX);
    let add = insn(None, true, &[0x01], RAX, slot);
    let decrement = insn(None, false, &[0xFF], 1, slot);
    let stores = [
        ("add [rsi + 8], rax", add.clone()),
        (
            "add [rsi + 8], rax; setb dl",
            [add, set_if_below.clone()].concat(),
        ),
        (
            "dec dword [rsi + 8]; setb dl",
            [decrement, set_if_below].concat(),
        ),
        ("not qword [rsi + 8]", insn(None, true, &[0xF7], 2, slot)),
        ("xor [rsi + 8], al", insn(None, false, &[0x30], RAX, slot)),
        (
            "xadd [rsi + 8], rax",
            insn(None, true, &[0x0F, 0xC1], RAX, slot),
        ),
    ];
    // Regions at the second address are optimized.
    let places = [CODE, CODE + SPACING];
    let cases = stores
        .into_iter()
        .flat_map(|store| places.map(|pc| (store.clone(), pc)));
    for ((name, store), pc) in cases {
        // An x86-64 host counts the instructions in front of this one.
        let is_copied = cfg!(target_arch = "aarch64") || !name.starts_with("xadd");
        // TEST ECX, imm32 and JZ rel8.
        let mut test = registers(false, &[0xF7], 0, RCX);
        test.extend(FIRST.to_le_bytes());
        test.extend([0x74, store.len() as u8]);
        let load = insn(None, true, &[0x8B], RAX, Operand::at(RSI, 0));
        let mut pair = machines();
        pair.load(pc, &counted_loop(&[load, test, store], 200));
        for (page, faults) in [(READ_ONLY, true), (DATA + 0x8000, false)] {
            pair.start(pc, DATA, 0);
            pair.both(|machine| machine.cpu.regs.rsi = page + 0x40);
            assert_eq!(starts_with_copies(&mut pair), is_copied, "{name}");
            let (retired, stop) = pair.assert_agrees(LIMIT, name);
            let reached_end = matches!(stop, RetirementStop::Exit(VcpuExit::Hlt));
            assert_eq!(reached_end, !faults, "{name}: {stop:?}");
            // MOV ECX, 6 instructions in an iteration without the store, and 3 in
            // front of it.
            let expected = 1 + 6 * u64::from(FIRST) + 3;
            assert_eq!(retired == expected, faults, "{name}: {retired}");
        }
    }
}

/// An access without a translation from in front of the loop crosses into another
/// page, so that the interpreter executes it in the fast copy.
#[test]
fn a_fast_copy_continues_behind_the_interpreter() {
    // The operand of the second load is the sum of two registers that change.
    let sum = Operand {
        index: Some((RDX, 0)),
        ..Operand::at(RDI, 0)
    };
    let body = [
        insn(None, true, &[0x8B], RAX, Operand::at(RSI, 0)), // mov rax, [rsi]
        insn(None, true, &[0x03], RAX, sum),                 // add rax, [rdi + rdx]
        registers(true, &[0x31], RAX, RDX),                  // xor rdx, rax
        registers(false, &[0x81], 4, RDX),                   // and edx, 0x7ff
        0x7FFu32.to_le_bytes().to_vec(),
        insn(None, true, &[0x01], RAX, Operand::at(RSI, 8)), // add [rsi + 8], rax
        move_register(RSI, 8),
    ];
    let mut pair = machines();
    pair.load(CODE, &counted_loop(&body, 600));
    pair.start(CODE, DATA, 0);
    pair.both(|machine| machine.cpu.regs.rdi = DATA + 0x8C01);
    assert!(starts_with_copies(&mut pair));
    let (_, stop) = pair.assert_agrees(LIMIT, "pages with a crossing");
    assert!(
        matches!(stop, RetirementStop::Exit(VcpuExit::Hlt)),
        "{stop:?}"
    );
}
