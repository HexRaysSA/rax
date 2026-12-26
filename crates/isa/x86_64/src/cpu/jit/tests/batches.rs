//! Batches of [`VCpu::step_insns`] against single steps.
//!
//! Endless random loops store, call, branch, exchange data with ports, halt and
//! take page faults. The same number of instructions runs in both CPUs, up to an
//! address that can be the start of any instruction. Exits, their instructions,
//! all registers and the memory have to agree.

use rax_contracts::{VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

use super::census::differential::Random;
use super::census::machine::{Machine, Mode};

const CODE: u64 = 0x10_0000;
const HANDLER: u64 = CODE + 0x8000;
const GDT: u64 = 0x5000;
const IDT: u64 = 0x6000;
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
        let address = GuestAddress(IDT + PAGE_FAULT * 16);
        memory.write_obj(gate, address).unwrap();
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

/// Run until `count` instructions have retired, the next one is at `until` or
/// one has ended with an exit, and answer the exit. Returns a description of
/// the exit and of its instruction.
fn run(machine: &mut Machine, count: u64, until: Option<u64>, in_batches: bool) -> String {
    let cpu = &mut machine.cpu;
    let end = cpu.insn_count + count;
    while cpu.insn_count < end && until != Some(cpu.regs.rip) {
        let budget = if in_batches { end - cpu.insn_count } else { 1 };
        let mut attempted = 0;
        let result = cpu.step_insns(budget, until, &mut attempted).unwrap();
        let Some(exit) = result else {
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
            let until = (choice >> 32 & 3 == 0).then(|| {
                let position = (choice >> 40) as usize % program.starts.len();
                program.starts[position]
            });
            let context = format!(
                "{} program {index} {:02x?} from {:#x}, {count} until {until:x?}",
                mode.name(),
                program.code,
                stepped.cpu.regs.rip,
            );
            if until == Some(stepped.cpu.regs.rip) {
                // Leave the address behind.
                for machine in [&mut stepped, &mut batched] {
                    run(machine, 1, None, false);
                }
                continue;
            }
            let expected = run(&mut stepped, count, until, false);
            let actual = run(&mut batched, count, until, true);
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
    assert!(share < 60, "{interpreted} of {retired} instructions");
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
        assert!(interpreted < 2000, "{pass}: {interpreted} interpreted");
    }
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
    assert!(cpu.interpreted - interpreted < 1000);
    assert!(!kick.is_pending());
}
