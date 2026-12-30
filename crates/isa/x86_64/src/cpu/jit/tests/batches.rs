//! Batches of [`VCpu::step_insns`] against single steps.
//!
//! Endless random loops store, call, branch, exchange data with ports, halt and
//! take page faults. The same number of instructions runs in both CPUs, up to an
//! address that can be the start of any instruction. Exits, their instructions,
//! all registers and the memory have to agree.

use std::sync::Arc;

use rax_contracts::{RetirementStop, StopRanges, VCpu, VcpuExit};
use rax_state::snapshot::CpuState;
use vm_memory::{Bytes, GuestAddress};

use super::census::differential::Random;
use super::census::machine::{Machine, Mode};

const CODE: u64 = 0x10_0000;
const HANDLER: u64 = CODE + 0x8000;
const GDT: u64 = 0x5000;
const IDT: u64 = 0x6000;
const INVALID_OPCODE: u64 = 6;
const PAGE_FAULT: u64 = 14;
/// Address behind the memory of the machine.
const END: u64 = 0x40_0000;
const PROGRAMS: u64 = 40;
/// Instructions of a program.
const LIMIT: u64 = 12_000;
/// Accesses of the programs stay in this part of the operand data.
const DATA: usize = 0x100;

/// Returns behind the instruction of three bytes that has faulted.
const HANDLER_CODE: [u8; 14] = [
    0x49, 0xFF, 0xC0, // INC R8
    0x48, 0x83, 0xC4, 0x08, // ADD RSP, 8
    0x48, 0x83, 0x04, 0x24, 0x03, // ADD QWORD [RSP], 3
    0x48, 0xCF, // IRETQ
];

struct Program {
    code: Vec<u8>,
    /// Address of each instruction.
    starts: Vec<u64>,
}

impl Program {
    fn push(&mut self, insn: &[u8]) {
        self.starts.push(CODE + self.code.len() as u64);
        self.code.extend(insn);
    }

    /// Append `opcode` with the relative address of the offset `target`.
    fn push_branch(&mut self, opcode: &[u8], target: usize) {
        let next = self.code.len() + opcode.len() + 4;
        let distance = target as i32 - next as i32;
        self.push(&[opcode, &distance.to_le_bytes()].concat());
    }

    /// One instruction that leaves no flag undefined.
    fn push_random(&mut self, random: &mut Random, mode: Mode, with_events: bool) {
        let choice = random.next();
        // EAX, ECX or EDX.
        let register = |shift: u32| ((choice >> shift) % 3) as u8;
        let (source, target) = (register(8), register(16));
        let offset = (choice >> 24) as u8 & 0x7C;
        let memory = 0x43 | target << 3;
        match choice % if with_events { 16 } else { 12 } {
            0 => self.push(&[0x01, 0xC0 | source << 3 | target]), // ADD
            1 => self.push(&[0x19, 0xC0 | source << 3 | target]), // SBB
            2 => self.push(&[0x11, 0xC0 | source << 3 | target]), // ADC
            3 => self.push(&[0x39, 0xC0 | source << 3 | target]), // CMP
            4 => self.push(&[0x8D, memory, offset]),              // LEA
            5 | 6 => self.push(&[0x89, memory, offset]),          // MOV to memory
            7 => self.push(&[0x8B, memory, offset]),              // MOV from memory
            8 => self.push(&[0x01, memory, offset]),              // ADD to memory
            9 => {
                self.push(&[0x50 | source]); // PUSH
                self.push(&[0x58 | target]); // POP
            }
            10 => self.push(&[0x0F, 0xC8 | target]), // BSWAP
            11 => {
                // A conditional branch over an ADD.
                self.push(&[0x70 | (choice >> 40) as u8 & 0xF, 3]);
                self.push(&[0x83, 0xC0 | target, offset]);
            }
            12 => self.push(&[0xE6, 0x80]), // OUT 0x80, AL
            13 => self.push(&[0xE5, 0x81]), // IN EAX, 0x81
            14 => self.push(&[0xF4]),       // HLT
            // MOV RAX, [RSI] faults.
            _ if mode == Mode::Long => self.push(&[0x48, 0x8B, 0x06]),
            _ => self.push(&[0x90]),
        }
    }

    fn random(random: &mut Random, mode: Mode) -> Self {
        let mut program = Self {
            code: Vec::new(),
            starts: Vec::new(),
        };
        // Exits every few instructions would leave no time for native code.
        let with_events = random.next() % 4 == 0;
        // JMP over a function.
        program.push(&[0xE9, 0, 0, 0, 0]);
        for _ in 0..1 + random.next() % 5 {
            program.push_random(random, mode, with_events);
        }
        program.push(&[0xC3]);
        let start = program.code.len();
        program.code[1..5].copy_from_slice(&(start as u32 - 5).to_le_bytes());

        program.push(&[0xBF, 200, 0, 0, 0]); // MOV EDI, 200
        let head = program.code.len();
        for index in 0..4 + random.next() % 12 {
            if random.next() % 8 == 0 {
                program.push_branch(&[0xE8], 5);
            } else {
                // One rare event in the other programs.
                let is_rare = index == 0 && !with_events;
                program.push_random(random, mode, with_events);
                if is_rare {
                    program.push(&[0x83, 0xFF, 7]); // CMP EDI, 7
                    program.push(&[0x75, 2]); // JNE
                    program.push(&[0xE6, 0x82]); // OUT 0x82, AL
                }
            }
        }
        program.push(&[0xFF, 0xCF]); // DEC EDI
        program.push_branch(&[0x0F, 0x85], head); // JNZ
        program.push_branch(&[0xE9], start); // JMP
        program
    }

    fn machine(&self, mode: Mode) -> Machine {
        let mut machine = Machine::new(mode);
        let memory = &machine.memory;
        for (index, descriptor) in [0u64, 0x00AF_9B00_0000_FFFF, 0x00CF_9300_0000_FFFF]
            .into_iter()
            .enumerate()
        {
            let address = GuestAddress(GDT + index as u64 * 8);
            memory.write_obj(descriptor, address).unwrap();
        }
        // Present interrupt gate for selector 8.
        let gate = (HANDLER & 0xFFFF) | (8 << 16) | (0x8E << 40) | ((HANDLER >> 16) << 48);
        for vector in [INVALID_OPCODE, PAGE_FAULT] {
            let address = GuestAddress(IDT + vector * 16);
            memory.write_obj(gate, address).unwrap();
        }
        memory.write_slice(&self.code, GuestAddress(CODE)).unwrap();
        memory
            .write_slice(&HANDLER_CODE, GuestAddress(HANDLER))
            .unwrap();
        machine.reset_cpu();
        let sregs = &mut machine.cpu.sregs;
        (sregs.gdt.base, sregs.gdt.limit) = (GDT, 23);
        (sregs.idt.base, sregs.idt.limit) = (IDT, 0xFFF);
        let regs = &mut machine.cpu.regs;
        (regs.rip, regs.rsi) = (CODE, END);
        machine
    }
}

/// Where a run ends besides its number of instructions.
#[derive(Debug, Default)]
struct Limits {
    until: Option<u64>,
    /// The first instruction of the run does not count.
    stops: Arc<StopRanges>,
}

impl Limits {
    fn random(program: &Program, random: &mut Random) -> Self {
        let choice = random.next();
        let start = |shift: u32| {
            let position = (choice >> shift) as usize % program.starts.len();
            program.starts[position]
        };
        let until = (choice & 3 == 0).then(|| start(8));
        let stops = match choice >> 2 & 7 {
            0 => vec![(start(16), start(16))],
            1 => vec![(start(16), start(16)), (start(24), start(24))],
            2 => vec![(start(16), start(24)), (start(32), start(32))],
            _ => Vec::new(),
        };
        let stops = Arc::new(StopRanges::new(stops));
        Self { until, stops }
    }
}

/// Run until `count` instructions have retired, `limits` end the run in front of
/// the next one or one has ended with an exit, and answer the exit. Returns a
/// description of the exit and of its instruction.
fn run(machine: &mut Machine, count: u64, limits: &Limits, in_batches: bool) -> String {
    let until = limits.until;
    let cpu = &mut machine.cpu;
    assert!(cpu.set_stop_ranges(&limits.stops));
    let start = cpu.insn_count;
    let end = start + count;
    while cpu.insn_count < end && until != Some(cpu.regs.rip) {
        let is_first = cpu.insn_count == start;
        if !is_first && limits.stops.contains(cpu.regs.rip) {
            break;
        }
        let left = end - cpu.insn_count;
        let mut attempted = 0;
        let result = match (in_batches, is_first) {
            (false, _) => cpu.step_insns(1, until, &mut attempted),
            (true, true) => cpu.step_insns(left.min(40), until, &mut attempted),
            // Nothing has changed since the first batch.
            (true, false) => cpu.continue_insns(left, until, &mut attempted),
        };
        let Some(exit) = result.unwrap() else {
            continue;
        };
        let description = format!("{exit:?} at {attempted:#x}");
        match exit {
            VcpuExit::IoIn { size, .. } => {
                cpu.complete_io_in(&[0x5A, 0xC3, 0x7E, 0x81][..usize::from(size)]);
            }
            VcpuExit::Hlt => cpu.wake(),
            _ => {}
        }
        return description;
    }
    String::new()
}

/// Whether the interpreter repeats native code. It then counts the instructions
/// of both, so that their number does not tell what has run natively.
pub(super) fn repeats_native_code() -> bool {
    std::env::var_os("RAX_JIT_VERIFY").is_some()
}

fn state(machine: &Machine) -> String {
    let regs = machine.cpu.get_regs().unwrap();
    let stack = GuestAddress(regs.rsp - 0x40);
    let stack: [u64; 8] = machine.memory.read_obj(stack).unwrap();
    let data = machine.data(DATA);
    format!("{regs:x?}\n{stack:x?}\n{data:x?}")
}

fn compare(mode: Mode, seed: u64) {
    let (mut retired, mut interpreted) = (0, 0);
    for index in 0..PROGRAMS {
        let mut random = Random(seed + index);
        let program = Program::random(&mut random, mode);
        let [mut stepped, mut batched] = [(); 2].map(|()| program.machine(mode));
        while stepped.cpu.insn_count < LIMIT {
            let choice = random.next();
            let count = 1 + (choice >> 8) % [3, 200, 5000][(choice % 3) as usize];
            let limits = Limits::random(&program, &mut random);
            let context = format!(
                "{} program {index} {:02x?} from {:#x}, {count} with {limits:x?}",
                mode.name(),
                program.code,
                stepped.cpu.regs.rip,
            );
            if limits.until == Some(stepped.cpu.regs.rip) {
                // Leave the address behind.
                for machine in [&mut stepped, &mut batched] {
                    run(machine, 1, &Limits::default(), false);
                }
                continue;
            }
            let expected = run(&mut stepped, count, &limits, false);
            let actual = run(&mut batched, count, &limits, true);
            assert_eq!(actual, expected, "{context}");
            assert_eq!(
                batched.cpu.insn_count, stepped.cpu.insn_count,
                "count of {context}"
            );
            assert_eq!(state(&batched), state(&stepped), "{context}");
        }
        assert_eq!(stepped.cpu.interpreted.min(LIMIT), LIMIT);
        retired += batched.cpu.insn_count;
        interpreted += batched.cpu.interpreted;
    }
    let share = interpreted * 100 / retired;
    println!("[batches] {}: {share} % interpreted", mode.name());
    assert!(
        share < 60 || repeats_native_code(),
        "{interpreted} of {retired} instructions"
    );
}

#[test]
fn random_batches_agree_with_single_steps_in_64_bit_mode() {
    compare(Mode::Long, 0x5EED_0064);
}

#[test]
fn random_batches_agree_with_single_steps_in_32_bit_mode() {
    compare(Mode::Protected32, 0x5EED_0032);
}

/// A loop runs natively although an address limits it, and ends in front of the
/// instruction there even if a region for that code exists.
#[test]
fn native_loops_stop_in_front_of_an_address() {
    let mut program = Program {
        code: Vec::new(),
        starts: Vec::new(),
    };
    for insn in [
        &[0x01, 0xC8][..], // ADD EAX, ECX
        &[0x89, 0x43, 8],  // MOV [RBX + 8], EAX
        &[0xFF, 0xCF],     // DEC EDI
        &[0x75, 0xF7],     // JNZ to the ADD
        &[0xFF, 0xC2],     // INC EDX
        &[0xEB, 0xF3],     // JMP to the ADD
    ] {
        program.push(insn);
    }
    let behind_loop = program.starts[4];
    let mut machine = program.machine(Mode::Long);
    let cpu = &mut machine.cpu;
    (cpu.regs.rdi, cpu.regs.rdx) = (0, 0);

    // Without a limit, the region contains all instructions.
    let mut attempted = 0;
    cpu.regs.rdi = 3000;
    assert!(
        cpu.step_insns(20_000, None, &mut attempted)
            .unwrap()
            .is_none()
    );
    assert_ne!(cpu.jit_region_count(), 0);

    for pass in 0..3u64 {
        cpu.regs.rip = CODE;
        (cpu.regs.rdi, cpu.regs.rdx) = (10_000, 0);
        let (count, interpreted) = (cpu.insn_count, cpu.interpreted);
        while cpu.regs.rip != behind_loop {
            let exit = cpu.step_insns(1 << 20, Some(behind_loop), &mut attempted);
            assert!(exit.unwrap().is_none());
        }
        assert_eq!((cpu.regs.rdi as u32, cpu.regs.rdx), (0, 0), "{pass}");
        assert_eq!(cpu.insn_count - count, 40_000, "{pass}");
        let interpreted = cpu.interpreted - interpreted;
        assert!(
            interpreted < 2000 || repeats_native_code(),
            "{pass}: {interpreted} interpreted"
        );
    }

    // The same with a budget of retired instructions. A run that starts at a
    // stop executes the instruction there.
    let stops = Arc::new(StopRanges::of_addresses([behind_loop, END]));
    for pass in 0..3u64 {
        cpu.regs.rip = CODE;
        (cpu.regs.rdi, cpu.regs.rdx) = (10_000, 0);
        let interpreted = cpu.interpreted;
        let mut retired = 0;
        while cpu.regs.rip != behind_loop {
            let run = cpu.run_retirement_budget_until(1 << 20, &stops).unwrap();
            assert!(!matches!(run.stop, RetirementStop::Exit(_)), "{pass}");
            retired += run.retired;
        }
        assert_eq!((cpu.regs.rdi as u32, cpu.regs.rdx), (0, 0), "{pass}");
        assert_eq!(retired, 40_000, "{pass}");
        assert!(cpu.jit_pc_bounds.is_none(), "{pass}");
        let interpreted = cpu.interpreted - interpreted;
        assert!(
            interpreted < 2000 || repeats_native_code(),
            "{pass}: {interpreted} interpreted with a budget"
        );
        let run = cpu.run_retirement_budget_until(2, &stops).unwrap();
        assert_eq!((run.retired, cpu.regs.rip), (2, CODE), "{pass}");
        assert_eq!(cpu.regs.rdx, 1, "{pass}");
    }
}

/// The owner stores to the code between two batches, as it can between two
/// steps. [`VCpu::continue_insns`] promises that it has not.
#[test]
fn a_batch_compares_native_code_only_if_the_owner_can_have_changed_it() {
    let program = Program {
        code: vec![0x83, 0xC0, 0, 0xEB, 0xFB], // ADD EAX, 0; JMP to the ADD
        starts: Vec::new(),
    };
    let mut machine = program.machine(Mode::Long);
    let mut attempted = 0;
    let mut expected = machine.cpu.regs.rax as u32;
    for increment in 1..=20u8 {
        let immediate = GuestAddress(CODE + 2);
        machine.memory.write_obj(increment, immediate).unwrap();
        let cpu = &mut machine.cpu;
        cpu.step_insns(4000, None, &mut attempted).unwrap();
        expected += 2000 * u32::from(increment);
        assert_eq!(cpu.regs.rax as u32, expected, "ADD EAX, {increment}");
        let comparison = cpu.mmu.source_comparison();
        assert!(comparison.is_some());
        for budget in [2, 40, 400] {
            cpu.continue_insns(budget, None, &mut attempted).unwrap();
            expected += budget as u32 / 2 * u32::from(increment);
            assert_eq!(cpu.regs.rax as u32, expected, "{budget} instructions");
        }
        assert_eq!(cpu.mmu.source_comparison(), comparison);
    }
    assert_ne!(machine.cpu.jit_region_count(), 0);

    // A comparison takes longer than a few instructions in the interpreter.
    let cpu = &mut machine.cpu;
    let before = cpu.interpreted;
    cpu.step_insns(20, None, &mut attempted).unwrap();
    assert_eq!(cpu.interpreted - before, 20);
    cpu.step_insns(100, None, &mut attempted).unwrap();
    let before = cpu.interpreted;
    cpu.continue_insns(20, None, &mut attempted).unwrap();
    assert!(cpu.interpreted - before < 20 || repeats_native_code());
}

/// An embedder writes registers in front of each guest function that it calls.
#[test]
fn other_values_of_general_registers_keep_the_native_code() {
    let program = Program {
        code: vec![0x83, 0xC0, 1, 0xEB, 0xFB], // ADD EAX, 1; JMP to the ADD
        starts: Vec::new(),
    };
    let mut machine = program.machine(Mode::Long);
    let mut start = machine.cpu.regs.rax as u32;
    let mut keeps_code = false;
    for round in 0..12 {
        let mut attempted = 0;
        let cpu = &mut machine.cpu;
        let interpreted = cpu.interpreted;
        cpu.step_insns(4000, None, &mut attempted).unwrap();
        assert_eq!(cpu.regs.rax as u32, start.wrapping_add(2000));
        assert_ne!(cpu.jit_region_count(), 0);
        let interpreted = cpu.interpreted - interpreted;
        assert!(
            !keeps_code || interpreted < 40 || repeats_native_code(),
            "round {round}: {interpreted} interpreted"
        );
        start = 50 * round;

        // CR0.TS decides what vector instructions do.
        let changes_mode = round % 4 == 3;
        let CpuState::X86_64(mut state) = cpu.get_state().unwrap() else {
            panic!("expected x86-64 state");
        };
        state.regs.rax = u64::from(start);
        state.sregs.fs.base += 0x1000;
        state.sregs.cr0 ^= u64::from(changes_mode) << 3;
        cpu.update_state(&CpuState::X86_64(state)).unwrap();
        cpu.set_current_pc(CODE).unwrap();
        assert_eq!(cpu.jit_region_count() == 0, changes_mode, "round {round}");
        keeps_code = !changes_mode;
    }
}

/// The handler of invalid opcodes starts with one. No instruction completes, so
/// that only exceptions use up the batches, which all end at the same address.
#[test]
fn exceptions_without_an_instruction_use_up_a_batch() {
    // The frame of an exception and the padding in front of the next one.
    const FRAME: u64 = 40;
    const PADDING: u64 = 8;
    let program = Program {
        code: vec![0x0F, 0x0B], // UD2
        starts: Vec::new(),
    };
    let mut machine = program.machine(Mode::Long);
    machine
        .memory
        .write_slice(&program.code, GuestAddress(HANDLER))
        .unwrap();
    let cpu = &mut machine.cpu;
    let (stack, count) = (cpu.regs.rsp, cpu.insn_count);
    assert_eq!(stack % 16, 0);
    let (mut attempted, mut batches) = (0, 0);
    let mut expected = 0;
    for budget in [1, 2, 39, 64, 100, 1000].repeat(4) {
        expected += budget;
        // A request ends a batch earlier.
        while cpu.exception_entries < expected {
            let left = expected - cpu.exception_entries;
            let exit = cpu.step_insns(left, None, &mut attempted).unwrap();
            assert!(exit.is_none());
            batches += 1;
        }
        let frames = (stack + PADDING - cpu.regs.rsp) / (FRAME + PADDING);
        assert_eq!(frames, expected, "after {budget} exceptions");
        assert_eq!(cpu.exception_entries, expected);
        assert_eq!((cpu.regs.rip, cpu.insn_count), (HANDLER, count));
    }
    let interpreted = cpu.interpreted;
    println!("[batches] {expected} exceptions in {batches} batches, {interpreted} interpreted");
    // Only native code of AArch64 hosts delivers exceptions itself.
    assert!(
        cfg!(target_arch = "x86_64") || interpreted < expected / 4 || repeats_native_code(),
        "{interpreted} of {expected} exceptions"
    );
}

/// The limits hold for one batch only, and a batch ends at a request.
#[test]
fn a_batch_restores_the_limits_and_returns_at_a_request() {
    let program = Program {
        code: vec![0xFF, 0xC0, 0xEB, 0xFC], // INC EAX; JMP to the INC
        starts: Vec::new(),
    };
    let mut machine = program.machine(Mode::Long);
    let cpu = &mut machine.cpu;
    let mut attempted = 0;
    cpu.step_insns(5000, Some(CODE + 0x100), &mut attempted)
        .unwrap();
    assert_eq!((cpu.insn_count, cpu.jit_pc_bounds), (5000, None));

    let kick = cpu.kick_handle().unwrap();
    kick.raise(rax_core::sync::kick_bits::WAKE);
    let interpreted = cpu.interpreted;
    cpu.step_insns(50_000, None, &mut attempted).unwrap();
    assert_eq!(cpu.insn_count, 55_000);
    assert!(cpu.interpreted - interpreted < 1000 || repeats_native_code());
    assert!(!kick.is_pending());
}
