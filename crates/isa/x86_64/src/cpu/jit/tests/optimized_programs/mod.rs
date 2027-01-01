//! Random loops in native code and in the interpreter.
//!
//! Regions pass through the SMIR optimizer. It removes writes, flag updates and
//! comparisons that nothing observes, across the blocks of a loop, and the
//! lowerer has to keep what then stays live for longer. The programs consist of
//! integer instructions with short forward branches inside a counted loop.
//! Native code stops after a random number of iterations and at refused
//! accesses. At every stop, the registers, flags and memory have to match those
//! of the interpreter after the same number of instructions.
//!
//! Only instructions with defined flags occur, apart from AF after a logical
//! operation. Nothing reads AF, and the comparison leaves it out.
//!
//! `RAX_PROGRAM_SEED` and `RAX_PROGRAM_COUNT` replace the defaults.

pub(super) mod chains;
mod fixtures;

use std::collections::HashMap;

use super::super::JitRegion;
use super::census::differential::{Random, differences, prepare};
use super::census::machine::{Machine, Mode};
use super::host::{compile_region, with_optimized_regions};
use crate::cpu::X86_64Vcpu;
use crate::flags::bits;
use vm_memory::{Bytes, GuestAddress};

const SEED: u64 = 0x0D71_2026;
const PROGRAMS: u64 = 1500;
/// Instructions after which a program counts as endless.
const LIMIT: u64 = 2000;
const CODE: u64 = 0x10_0000;
/// Distance between two programs. No program reaches this size.
const SPACING: u64 = 0x200;
/// Programs that share the code pages of one machine.
const PROGRAMS_PER_MACHINE: u64 = 64;
/// Address without guest memory.
const UNMAPPED: u64 = 0x4000_0000;

/// Encodings of the registers that hold data: RAX, RCX, RDX, R8 and R9.
const DATA_REGISTERS: [u8; 5] = [0, 1, 2, 8, 9];
const RSI: u8 = 6;
const RDI: u8 = 7;
/// R15 counts the iterations.
const COUNTER: u8 = 15;
/// Every program ends in front of this instruction.
const HLT: u8 = 0xF4;

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |text| {
        text.parse().expect("the setting is a decimal number")
    })
}

#[derive(Clone, Debug)]
pub(super) enum Item {
    Instruction(Vec<u8>),
    /// A conditional branch over the next instructions.
    Skip {
        condition: u8,
        instructions: usize,
    },
    /// CALL of the code at this distance from the first item.
    Call(i32),
}

pub(super) struct Generator {
    pub(super) random: Random,
    /// Encodings of the registers with data.
    pub(super) registers: &'static [u8],
}

impl Generator {
    pub(super) fn below(&mut self, count: usize) -> usize {
        ((self.random.next() >> 8) % count as u64) as usize
    }

    fn register(&mut self) -> u8 {
        self.registers[self.below(self.registers.len())]
    }

    /// `opcode` with a register field and a register or memory operand.
    /// `opcode` has its lowest bit clear; the operand size selects the bit.
    fn encode(&mut self, escape: &[u8], opcode: u8, register: u8, memory: bool) -> Vec<u8> {
        let size = self.below(4);
        let mut bytes = Vec::new();
        if size == 1 {
            bytes.push(0x66);
        }
        let operand = match (memory, self.below(12)) {
            (false, _) => self.register(),
            (true, 0) => RDI,
            (true, _) => RSI,
        };
        let wide = u8::from(size == 3) << 3;
        bytes.push(0x40 | wide | (register >> 3) << 2 | operand >> 3);
        bytes.extend(escape);
        bytes.push(opcode | u8::from(size != 0));
        let mode = if memory { 0x40 } else { 0xC0 };
        bytes.push(mode | (register & 7) << 3 | operand & 7);
        if memory {
            bytes.push(self.random.next() as u8 & 0x38);
        }
        bytes
    }

    fn item(&mut self) -> Item {
        let memory = self.below(4) == 0;
        let register = self.register();
        let immediate = self.random.operand();
        let condition = self.below(16) as u8;
        Item::Instruction(match self.below(16) {
            // ADD, OR, ADC, SBB, AND, SUB, XOR and CMP in both directions.
            0..=3 => {
                let operation = (self.below(8) as u8) << 3 | (self.below(2) as u8) << 1;
                self.encode(&[], operation, register, memory)
            }
            // The same operations with an immediate byte, CMP more often.
            4..=6 => {
                let operation = if self.below(2) == 0 { 7 } else { condition & 7 };
                let mut bytes = self.encode(&[], 0x80, operation, memory);
                // Opcode 0x83 extends the byte to the operand size.
                for byte in &mut bytes {
                    if *byte == 0x81 {
                        *byte = 0x83;
                        break;
                    }
                }
                bytes.push(immediate as u8);
                bytes
            }
            7 => self.encode(&[], 0x84, register, memory),
            // NOT and NEG.
            8 => {
                let operation = 2 + self.below(2) as u8;
                self.encode(&[], 0xF6, operation, memory)
            }
            // INC and DEC.
            9 => {
                let operation = self.below(2) as u8;
                self.encode(&[], 0xFE, operation, memory)
            }
            // MOV in both directions.
            10 => {
                let direction = (self.below(2) as u8) << 1;
                self.encode(&[], 0x88 | direction, register, memory)
            }
            // MOV of a sign-extended 32-bit immediate.
            11 => {
                let mut bytes = vec![0x48 | register >> 3, 0xC7, 0xC0 | register & 7];
                bytes.extend((immediate as u32).to_le_bytes());
                bytes
            }
            // Shifts and rotates by one.
            12 => {
                let operation = [0, 1, 4, 5, 7][self.below(5)];
                self.encode(&[], 0xD0, operation, memory)
            }
            // SETcc writes a byte, and CMOVcc reads all of its operand.
            13 => vec![
                0x40 | register >> 3,
                0x0F,
                0x90 | condition,
                0xC0 | register & 7,
            ],
            14 => {
                let source = self.register();
                let prefix = 0x48 | (register >> 3) << 2 | source >> 3;
                let operands = 0xC0 | (register & 7) << 3 | source & 7;
                vec![prefix, 0x0F, 0x40 | condition, operands]
            }
            _ => {
                return Item::Skip {
                    condition,
                    instructions: 1 + self.below(4),
                };
            }
        })
    }

    fn items(&mut self) -> Vec<Item> {
        (0..3 + self.below(14)).map(|_| self.item()).collect()
    }
}

/// The code of `items`.
pub(super) fn assemble(items: &[Item]) -> Vec<u8> {
    let size = |item: &Item| match item {
        Item::Instruction(bytes) => bytes.len(),
        Item::Skip { .. } => 2,
        Item::Call(_) => 5,
    };
    let mut code = Vec::new();
    for (index, item) in items.iter().enumerate() {
        match item {
            Item::Instruction(bytes) => code.extend(bytes),
            Item::Skip {
                condition,
                instructions,
            } => {
                let skipped = items[index + 1..].iter().take(*instructions);
                let distance: usize = skipped.map(size).sum();
                assert!(distance < 0x80, "the branch has a short form");
                code.extend([0x70 | condition, distance as u8]);
            }
            Item::Call(target) => {
                let distance = target - (code.len() as i32 + 5);
                code.push(0xE8);
                code.extend(distance.to_le_bytes());
            }
        }
    }
    code
}

/// A loop over `items`. The counter starts with the number of iterations.
pub(super) fn counted_loop(items: &[Item]) -> Vec<u8> {
    let mut code = assemble(items);
    // DEC R15 and JNZ to the start.
    code.extend([0x49, 0xFF, 0xC8 | COUNTER & 7, 0x0F, 0x85]);
    let back = -(code.len() as i32 + 4);
    code.extend(back.to_le_bytes());
    code.push(HLT);
    code
}

/// Run the loaded program in both machines up to `end` and compare them at
/// every stop, without the flags in `undefined`. Returns the number of
/// instructions that native code has executed.
fn compare(
    native: &mut Machine,
    direct: &mut Machine,
    end: u64,
    undefined: u64,
    random: &mut Random,
) -> Result<u64, String> {
    let mut regions: HashMap<u64, Option<JitRegion>> = HashMap::new();
    let run = |cpu: &mut X86_64Vcpu| {
        let pc = cpu.regs.rip;
        if !regions.contains_key(&pc) {
            let region =
                with_optimized_regions(|| cpu.jit_compile_region_with_options(true, true, None));
            regions.insert(pc, region.map_err(|error| format!("{error:?}"))?);
        }
        if let Some(Some(region)) = regions.get(&pc) {
            let iterations = 1 + random.next() % 4;
            cpu.jit_run_region_native_with_budget(region, iterations);
        }
        Ok(())
    };
    compare_runs(native, direct, end, undefined, run)
}

/// The same where `run` executes native code from RIP on, if it can.
pub(super) fn compare_runs(
    native: &mut Machine,
    direct: &mut Machine,
    end: u64,
    undefined: u64,
    mut run: impl FnMut(&mut X86_64Vcpu) -> Result<(), String>,
) -> Result<u64, String> {
    let data = [(Mode::Long.data(), 0xA00)];
    let mut in_regions = 0;
    let mut executed = 0;
    while native.cpu.regs.rip != end && executed < LIMIT {
        let pc = native.cpu.regs.rip;
        let before = native.cpu.insn_count;
        run(&mut native.cpu)?;
        let retired = native.cpu.insn_count - before;
        in_regions += retired;
        executed += retired.max(1);

        for index in 0..retired {
            let step = direct.cpu.step();
            if !matches!(step, Ok(None)) {
                return Err(format!(
                    "the interpreter stops {index} instructions after {pc:#x}: {step:?}"
                ));
            }
        }
        let found = differences(native, direct, undefined, &data);
        if !found.is_empty() {
            return Err(format!("{retired} instructions after {pc:#x}: {found:#?}"));
        }
        if retired == 0 {
            // The interpreter handles the instruction, which may fault.
            let steps = [native.cpu.step(), direct.cpu.step()].map(|step| format!("{step:?}"));
            if steps[0] != steps[1] {
                return Err(format!("the steps at {pc:#x} differ: {steps:?}"));
            }
            if steps[0] != "Ok(None)" {
                return Ok(in_regions);
            }
        }
    }
    Ok(in_regions)
}

/// Write `code` to `pc` in both machines and give them the same random state.
fn start(machines: [&mut Machine; 2], pc: u64, code: &[u8], state: u64, iterations: u64) {
    assert!(code.len() < SPACING as usize);
    for machine in machines {
        machine
            .memory
            .write_slice(code, GuestAddress(pc))
            .expect("the code fits into memory");
        prepare(machine, pc, state);
        machine.cpu.regs.rdi = UNMAPPED;
        machine.cpu.regs.r11 = 0;
        machine.cpu.regs.r15 = iterations;
    }
}

/// Instructions that write status flags. They leave R8 and R9 alone, and their
/// memory operands start at RSI + 8.
fn flag_writers() -> Vec<Vec<u8>> {
    let mut list = Vec::new();
    // Prefixes of the four operand sizes. A REX prefix selects BPL and SIL.
    let sizes: [&[u8]; 4] = [&[0x40], &[0x66, 0x40], &[0x40], &[0x48]];
    // RAX, RCX and RBP as destinations: accumulator, plain and frame register.
    let destinations = [0u8, 1, 5];
    for (size, prefix) in sizes.into_iter().enumerate() {
        let wide = u8::from(size != 0);
        let mut push = |parts: &[&[u8]]| list.push([&[prefix], parts].concat().concat());
        let immediate = |value: u8| match size {
            0 => vec![value],
            1 => vec![value, 1],
            _ => vec![value, 1, 0, 0],
        };
        for operation in 0..8u8 {
            let opcode = operation << 3 | wide;
            for register in destinations {
                push(&[&[opcode, 0xC0 | 2 << 3 | register]]);
                push(&[&[opcode | 2, 0xC0 | register << 3 | 2]]);
                push(&[&[opcode | 2, 0x46 | register << 3, 8]]);
                let extended = if size == 0 { 0x80 } else { 0x83 };
                push(&[&[extended, 0xC0 | operation << 3 | register, 0x85]]);
                push(&[
                    &[0x80 | wide, 0xC0 | operation << 3 | register],
                    &immediate(0x7F),
                ]);
                // The destination is also the source.
                push(&[&[opcode, 0xC0 | register << 3 | register]]);
            }
            push(&[&[opcode, 0x56, 8]]);
            push(&[&[0x80 | wide, 0x46 | operation << 3, 8], &immediate(0x7F)]);
            push(&[&[opcode | 4], &immediate(0x81)]);
        }
        for register in destinations {
            push(&[&[0x84 | wide, 0xC0 | 2 << 3 | register]]);
            // NEG, INC and DEC.
            push(&[&[0xF6 | wide, 0xD8 | register]]);
            push(&[&[0xFE | wide, 0xC0 | register]]);
            push(&[&[0xFE | wide, 0xC8 | register]]);
            // XADD and CMPXCHG.
            push(&[&[0x0F, 0xC0 | wide, 0xC0 | 2 << 3 | register]]);
            push(&[&[0x0F, 0xB0 | wide, 0xC0 | 2 << 3 | register]]);
            // Rotates, rotates through carry and shifts. Counts are one, an
            // immediate and CL.
            for operation in [0u8, 1, 2, 3, 4, 5, 7] {
                let operands = 0xC0 | operation << 3 | register;
                push(&[&[0xD0 | wide, operands]]);
                push(&[&[0xC0 | wide, operands, 5]]);
                push(&[&[0xD2 | wide, operands]]);
            }
        }
        push(&[&[0xF6 | wide, 0x5E, 8]]);
        push(&[&[0xFE | wide, 0x46, 8]]);
        push(&[&[0xFE | wide, 0x4E, 8]]);
        push(&[&[0x0F, 0xC0 | wide, 0x56, 8]]);
        push(&[&[0x0F, 0xB0 | wide, 0x56, 8]]);
        for operation in [0u8, 1, 2, 3, 4, 5, 7] {
            push(&[&[0xD0 | wide, 0x46 | operation << 3, 8]]);
            push(&[&[0xC0 | wide, 0x46 | operation << 3, 8, 3]]);
            push(&[&[0xD2 | wide, 0x46 | operation << 3, 8]]);
        }
        // MUL and IMUL with the accumulator.
        push(&[&[0xF6 | wide, 0xE2]]);
        push(&[&[0xF6 | wide, 0xEA]]);
        push(&[&[0xF6 | wide, 0x66, 8]]);
        if size == 0 {
            continue;
        }
        for register in destinations {
            let operands = 0xC0 | register << 3 | 2;
            // IMUL with two and three operands.
            push(&[&[0x0F, 0xAF, operands]]);
            push(&[&[0x6B, operands, 0x83]]);
            // BSF and BSR.
            push(&[&[0x0F, 0xBC, operands]]);
            push(&[&[0x0F, 0xBD, operands]]);
            // SHLD and SHRD.
            for opcode in [0xA4u8, 0xAC] {
                push(&[&[0x0F, opcode, 0xC0 | 2 << 3 | register, 9]]);
                push(&[&[0x0F, opcode | 1, 0xC0 | 2 << 3 | register]]);
            }
            // BT, BTS, BTR and BTC.
            for operation in 0..4u8 {
                let opcode = 0xA3 | operation << 3;
                push(&[&[0x0F, opcode, 0xC0 | 2 << 3 | register]]);
                push(&[&[0x0F, 0xBA, 0xE0 | operation << 3 | register, 11]]);
            }
        }
        for operation in 0..4u8 {
            push(&[&[0x0F, 0xBA, 0x66 | operation << 3, 8, 11]]);
        }
        // TZCNT, LZCNT and POPCNT need their prefix in front of REX.
        for opcode in [0xBCu8, 0xBD, 0xB8] {
            let mut bytes = prefix.to_vec();
            bytes.insert(prefix.len() - 1, 0xF3);
            bytes.extend([0x0F, opcode, 0xC2]);
            list.push(bytes);
        }
    }
    // AH and CH as destinations. Without a prefix, numbers from 4 on name the
    // high bytes.
    for high in [4u8, 5] {
        for operation in 0..8u8 {
            list.push(vec![operation << 3, 0xC0 | 2 << 3 | high]);
            list.push(vec![operation << 3 | 2, 0xC0 | high << 3 | 2]);
            list.push(vec![0x80, 0xC0 | operation << 3 | high, 0x85]);
        }
        // TEST, NEG, INC, DEC, MUL and IMUL.
        list.push(vec![0x84, 0xC0 | 2 << 3 | high]);
        list.push(vec![0xF6, 0xC0 | high, 0x85]);
        for operation in [3u8, 4, 5] {
            list.push(vec![0xF6, 0xC0 | operation << 3 | high]);
        }
        list.push(vec![0xFE, 0xC0 | high]);
        list.push(vec![0xFE, 0xC8 | high]);
        // XADD and CMPXCHG.
        list.push(vec![0x0F, 0xC0, 0xC0 | 2 << 3 | high]);
        list.push(vec![0x0F, 0xB0, 0xC0 | 2 << 3 | high]);
        for operation in [0u8, 1, 2, 3, 4, 5, 7] {
            let operands = 0xC0 | operation << 3 | high;
            list.push(vec![0xD0, operands]);
            list.push(vec![0xC0, operands, 5]);
            list.push(vec![0xD2, operands]);
        }
    }
    // ADCX and ADOX.
    list.push(vec![0x66, 0x48, 0x0F, 0x38, 0xF6, 0xC2]);
    list.push(vec![0xF3, 0x48, 0x0F, 0x38, 0xF6, 0xC2]);
    for wide in [0u8, 0x80] {
        // ANDN EAX, EDX, ECX.
        list.push(vec![0xC4, 0xE2, wide | 0x68, 0xF2, 0xC1]);
        // BLSR, BLSMSK and BLSI EAX, EDX.
        for operation in 1..4u8 {
            list.push(vec![0xC4, 0xE2, wide | 0x78, 0xF3, 0xC2 | operation << 3]);
        }
        // BZHI and BEXTR EAX, EDX, ECX.
        list.push(vec![0xC4, 0xE2, wide | 0x70, 0xF5, 0xC2]);
        list.push(vec![0xC4, 0xE2, wide | 0x70, 0xF7, 0xC2]);
    }
    // UCOMISS, COMISD and PTEST.
    list.push(vec![0x0F, 0x2E, 0xC1]);
    list.push(vec![0x66, 0x0F, 0x2F, 0xC1]);
    list.push(vec![0x66, 0x0F, 0x38, 0x17, 0xC1]);
    // CMC, CLC, STC and SAHF.
    list.extend([0xF5, 0xF8, 0xF9, 0x9E].map(|opcode| vec![opcode]));
    list
}

/// Where the interpreter observes the flags of a comparison.
#[derive(Clone, Copy, Debug)]
enum Observer {
    /// The end of the region.
    End,
    /// A backward edge on which native code yields. The code at its target
    /// overwrites the flags.
    Edge,
    /// A refused access. The code after it overwrites the flags.
    Access,
    /// The end of the region, behind a shift that writes all flags unless its
    /// count is zero, which it is.
    Shift,
    /// LAHF. The code after it overwrites the flags.
    Read,
}

/// `instruction` between two equal comparisons, and the offset of the end of
/// the program.
fn between_comparisons(
    instruction: &[u8],
    is_first_read: bool,
    observer: Observer,
) -> (Vec<u8>, u64) {
    // CMP R8, R9.
    let comparison = [0x4D, 0x39, 0xC8];
    let mut code = Vec::new();
    if matches!(observer, Observer::Edge) {
        // NOP. The loop starts behind it, where the program ends.
        code.push(0x90);
    }
    let head = code.len();
    code.extend(comparison);
    if is_first_read {
        // SETC R10B.
        code.extend([0x41, 0x0F, 0x92, 0xC2]);
    }
    code.extend(instruction);
    code.extend(comparison);
    match observer {
        Observer::End => {}
        Observer::Edge => {
            // JMP to the first comparison.
            let distance = code.len() + 2 - head;
            code.extend([0xEB, (distance as u8).wrapping_neg()]);
        }
        // MOV R10, [RDI] and TEST EDX, EDX.
        Observer::Access => code.extend([0x4C, 0x8B, 0x17, 0x85, 0xD2]),
        // MOV ECX, R11D and SHL R10D, CL.
        Observer::Shift => code.extend([0x44, 0x89, 0xD9, 0x41, 0xD3, 0xE2]),
        // LAHF and TEST EDX, EDX.
        Observer::Read => code.extend([0x9F, 0x85, 0xD2]),
    }
    let end = match observer {
        Observer::Edge => head,
        _ => code.len(),
    };
    code.push(HLT);
    (code, end as u64)
}

/// The second of two equal comparisons goes away together with the flag update
/// of the instruction between them. Native code then has to run that
/// instruction without touching the flags, which it may still read. The first
/// comparison goes away instead if nothing reads its flags, so every
/// instruction also runs behind one that does.
#[test]
fn instructions_between_equal_comparisons_leave_the_flags() {
    let instructions = flag_writers();
    let mut random = Random(SEED);
    let mut machines = None;
    let mut in_regions = 0;
    let mut count = 0;
    let mut wrong = Vec::new();
    let observers = [
        Observer::End,
        Observer::Edge,
        Observer::Access,
        Observer::Shift,
        Observer::Read,
    ];
    let programs = [false, true].into_iter().flat_map(|is_first_read| {
        instructions.iter().flat_map(move |instruction| {
            observers.map(|observer| {
                let program = between_comparisons(instruction, is_first_read, observer);
                (observer, program)
            })
        })
    });
    for (index, (observer, (code, length))) in programs.enumerate() {
        let slot = index as u64 % PROGRAMS_PER_MACHINE;
        if slot == 0 {
            machines = Some((Machine::new(Mode::Long), Machine::new(Mode::Long)));
        }
        let (native, direct) = machines.as_mut().expect("the first program has slot zero");
        let pc = CODE + slot * SPACING;
        let end = pc + length;
        for state in [0, 2] {
            start([&mut *native, &mut *direct], pc, &code, state, 0);
            count += 1;
            match compare(native, direct, end, 0, &mut random) {
                Ok(retired) => in_regions += retired,
                Err(message) => {
                    wrong.push(format!("{observer:?} {code:02x?} state={state}: {message}"));
                    break;
                }
            }
        }
    }
    println!("[programs] comparison pairs={count} native instructions={in_regions}");
    assert!(wrong.is_empty(), "{}: {wrong:#?}", wrong.len());
    // Programs that only the interpreter runs compare nothing.
    assert!(in_regions > count * 2, "native code retired {in_regions}");
}

/// A loop with its initial state.
#[derive(Clone)]
struct Program {
    items: Vec<Item>,
    pc: u64,
    state: u64,
    iterations: u64,
    /// Seed of the loop budgets.
    stops: u64,
}

impl Program {
    fn compare(&self, native: &mut Machine, direct: &mut Machine) -> Result<u64, String> {
        let code = counted_loop(&self.items);
        let machines = [&mut *native, &mut *direct];
        start(machines, self.pc, &code, self.state, self.iterations);
        let end = self.pc + code.len() as u64 - 1;
        compare(native, direct, end, bits::AF, &mut Random(self.stops))
    }

    /// The optimized region at the start of the program.
    fn region(&self) -> String {
        let mut machine = Machine::new(Mode::Long);
        let code = counted_loop(&self.items);
        machine
            .memory
            .write_slice(&code, GuestAddress(self.pc))
            .expect("the code fits into memory");
        prepare(&mut machine, self.pc, self.state);
        machine.cpu.jit_dump_region(self.pc)
    }

    /// The program without the items that its failure does not need, and the
    /// failure that is left.
    fn reduced(mut self, mut message: String) -> (Self, String) {
        let mut index = 0;
        while index < self.items.len() {
            let mut smaller = self.clone();
            smaller.items.remove(index);
            let mut machines = [(); 2].map(|()| Machine::new(Mode::Long));
            let [native, direct] = &mut machines;
            match smaller.compare(native, direct) {
                Ok(_) => index += 1,
                Err(left) => {
                    self = smaller;
                    message = left;
                    index = 0;
                }
            }
        }
        (self, message)
    }
}

/// Run the loops that `generate` returns in native code and in the interpreter.
/// `registers` have the data.
fn compare_loops(name: &str, registers: &'static [u8], generate: fn(&mut Generator) -> Vec<Item>) {
    let seed = setting("RAX_PROGRAM_SEED", SEED);
    let count = setting("RAX_PROGRAM_COUNT", PROGRAMS);
    let mut in_regions = 0;
    let mut machines = None;
    for index in 0..count {
        let mut generator = Generator {
            random: Random(seed.wrapping_add(index).wrapping_mul(0x9E37_79B9)),
            registers,
        };
        let slot = index % PROGRAMS_PER_MACHINE;
        if slot == 0 {
            machines = Some((Machine::new(Mode::Long), Machine::new(Mode::Long)));
        }
        let (native, direct) = machines.as_mut().expect("the first program has slot zero");
        let program = Program {
            items: generate(&mut generator),
            pc: CODE + slot * SPACING,
            state: generator.random.next() & 0x7E,
            iterations: 1 + generator.random.next() % 6,
            stops: generator.random.0,
        };
        match program.compare(native, direct) {
            Ok(retired) => in_regions += retired,
            Err(message) => {
                let (reduced, reduced_message) = program.reduced(message.clone());
                panic!(
                    "seed={seed} program={index}: {message}\n\
                     reduced to state={} iterations={} {:02x?}\n{reduced_message}\n{}",
                    reduced.state,
                    reduced.iterations,
                    reduced.items,
                    reduced.region()
                );
            }
        }
    }
    println!("[programs] {name}={count} native instructions={in_regions}");
    // Programs that only the interpreter runs compare nothing.
    assert!(in_regions > count * 10, "native code retired {in_regions}");
}

#[test]
fn optimized_loops_match_the_interpreter() {
    compare_loops("optimized loops", &DATA_REGISTERS, Generator::items);
}

/// The lowerer recognizes the operations that the lifter makes of one instruction.
/// The optimizer removes the dead flags of the ADD, which gives other native code.
#[test]
fn every_mode_lowers_the_graph_of_the_lifter_first() {
    // ADD [RDI], EDX; XOR EDX, ECX; DEC ECX and JNZ to the start. With 16-bit
    // addresses, the operand is at BX.
    let code = [0x01, 0x17, 0x31, 0xCA, 0xFF, 0xC9, 0x75, 0xF8, HLT];
    for mode in [
        Mode::Long,
        Mode::Protected32,
        Mode::Real16,
        Mode::Virtual8086,
    ] {
        let mut machine = Machine::new(mode);
        machine.load(&code);
        let mut size = |is_optimized| {
            let region = compile_region(&mut machine.cpu, true, is_optimized);
            fixtures::code(&region.expect("the loop has native code")).len()
        };
        assert_ne!(size(false), size(true), "{}", mode.name());
    }
}
