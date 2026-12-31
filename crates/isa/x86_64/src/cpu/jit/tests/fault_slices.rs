//! Programs whose instructions raise exceptions in every pass, in slices with a
//! number of steps and outside of 64-bit mode.
//!
//! A step is an instruction or an exception that the guest receives in its place.
//! Behind each slice, the interpreter follows with as many steps. The state has to
//! be the same, so native code can end neither in front of the last step nor behind
//! it, even between an instruction and its exception.

use rax_contracts::{RetirementStop, VCpu, VcpuExit};
use rax_model_x86_64::system::x86_real_mode_segment;
use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::differential::differences;
use super::census::machine::{Machine, Mode};
use super::fault_delivery::long_mode_programs;
use super::mode_changes::{
    DESCRIPTORS, GDT, IDT, KERNEL, KERNEL_DATA, NARROW_PROGRAM_CODE, PASSES, PROGRAM, PROGRAM_DATA,
    PROGRAM_STACK, run_to_halt, segment, write,
};
use crate::flags::bits;

const PAGE_DIRECTORY: u64 = 0x3000;
/// The memory once more, without the right to write.
const READ_ONLY: u64 = 0x40_0000;
const ABSENT: u64 = 0x80_0000;
const DATA: u64 = 0x20_0000;
const TSS: u64 = 0x7000;
const KERNEL_STACK: u64 = 0x30_0000;
/// Selector of the 32-bit code of the kernel, and the base of its segment.
const NARROW_KERNEL_CODE: u16 = 0x08;
const NARROW_BASE: u64 = 0x10_0000;

/// Table for the first 4 MiB with pages of 4 KiB, which code of 16 bits reaches.
const PAGE_TABLE: u64 = 0x3_0000;
/// Segment of the data of virtual-8086 code: an absent page, one without the right
/// to write, and usual ones.
const VIRTUAL_DATA: u16 = 0x2000;
const VIRTUAL_ABSENT: u64 = 0;
const VIRTUAL_READ_ONLY: u64 = 0x1000;
const VIRTUAL_USUAL: u64 = 0x2000;

const NARROW_PROGRAM: u64 = 0x4000;
const REAL_KERNEL: u64 = 0x5000;
const NARROW_STACK: u64 = 0xF000;
const REAL_DATA: u64 = 0x9000;

/// The used parts of all stacks.
const STACKS: [(u64, usize); 3] = [
    (KERNEL_STACK - 0x80, 0x80),
    (PROGRAM_STACK - 0x80, 0x80),
    (NARROW_STACK - 0x80, 0x80),
];

const CR0_TS: u64 = 1 << 3;
const CR0_AM: u64 = 1 << 18;
const CR0_PG: u64 = 1 << 31;
const CR4_PSE: u64 = 1 << 4;

const DIVIDE_ERROR: u8 = 0;
const BOUND_RANGE: u8 = 5;
const UNDEFINED_OPCODE: u8 = 6;
const NO_COPROCESSOR: u8 = 7;
const GENERAL_PROTECTION: u8 = 13;
const PAGE_FAULT: u8 = 14;
const ALIGNMENT_CHECK: u8 = 17;

/// An instruction with the exception that it raises.
#[derive(Clone, Copy)]
struct Fault {
    name: &'static str,
    instruction: &'static [u8],
    vector: u8,
    /// Value of RBX.
    address: u64,
}

const fn fault(name: &'static str, instruction: &'static [u8], vector: u8, address: u64) -> Fault {
    Fault {
        name,
        instruction,
        vector,
        address,
    }
}

const FETCH: &str = "CALL of an absent page";
const PUSH: &str = "PUSH to an absent page";

/// Instructions of a program at CPL 3 with 32-bit code.
const PROTECTED: [Fault; 18] = [
    fault("load", &[0x8B, 0x03], PAGE_FAULT, ABSENT),
    fault("store", &[0x89, 0x03], PAGE_FAULT, ABSENT),
    fault("read-only page", &[0x89, 0x03], PAGE_FAULT, READ_ONLY),
    fault("read-modify-write", &[0x01, 0x03], PAGE_FAULT, ABSENT),
    fault("LOCK ADD", &[0xF0, 0x01, 0x03], PAGE_FAULT, READ_ONLY),
    fault("page end", &[0x8B, 0x43, 0xFE], PAGE_FAULT, ABSENT),
    fault("PUSH of an absent page", &[0xFF, 0x33], PAGE_FAULT, ABSENT),
    fault(PUSH, &[0x50], PAGE_FAULT, 0),
    fault("vector load", &[0x0F, 0x10, 0x03], PAGE_FAULT, ABSENT),
    fault(FETCH, &[0xFF, 0xD3], PAGE_FAULT, ABSENT),
    fault("UD2", &[0x0F, 0x0B], UNDEFINED_OPCODE, 0),
    fault("DIV", &[0xF7, 0xF1], DIVIDE_ERROR, 0),
    fault("RDMSR", &[0x0F, 0x32], GENERAL_PROTECTION, 0),
    fault("INT without a gate", &[0xCD, 0x61], GENERAL_PROTECTION, 0),
    fault("MOV SS, 0", &[0x8E, 0xD1], GENERAL_PROTECTION, 0),
    fault("BOUND", &[0x62, 0x03], BOUND_RANGE, DATA),
    fault("FLD1", &[0xD9, 0xE8], NO_COPROCESSOR, 0),
    fault("unaligned load", &[0x8B, 0x03], ALIGNMENT_CHECK, DATA + 1),
];

/// Instructions of virtual-8086 code with an IOPL of 3.
const VIRTUAL: [Fault; 9] = [
    fault("load", &[0x8B, 0x07], PAGE_FAULT, VIRTUAL_ABSENT),
    fault("store", &[0x89, 0x07], PAGE_FAULT, VIRTUAL_READ_ONLY),
    fault("page end", &[0x89, 0x47, 0xFF], PAGE_FAULT, VIRTUAL_USUAL),
    fault("UD2", &[0x0F, 0x0B], UNDEFINED_OPCODE, 0),
    fault("DIV", &[0xF7, 0xF1], DIVIDE_ERROR, 0),
    fault("HLT", &[0xF4], GENERAL_PROTECTION, 0),
    fault("MOV EAX, CR0", &[0x0F, 0x20, 0xC0], GENERAL_PROTECTION, 0),
    fault("BOUND", &[0x62, 0x07], BOUND_RANGE, VIRTUAL_USUAL),
    fault("FLD1", &[0xD9, 0xE8], NO_COPROCESSOR, 0),
];

/// Instructions of real-mode code.
const REAL: [Fault; 4] = [
    fault("UD2", &[0x0F, 0x0B], UNDEFINED_OPCODE, 0),
    fault("DIV", &[0xF7, 0xF1], DIVIDE_ERROR, 0),
    fault("BOUND", &[0x62, 0x07], BOUND_RANGE, REAL_DATA),
    fault("FLD1", &[0xD9, 0xE8], NO_COPROCESSOR, 0),
];

/// The code of a program in 32-bit code, virtual-8086 mode or real mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Code {
    Protected,
    Virtual,
    Real,
}

impl Fault {
    /// ADD ESI, 1; the instruction; JMP to the start. 16-bit code changes SI.
    fn program(&self) -> Vec<u8> {
        let mut code = [&[0x83, 0xC6, 1], self.instruction].concat();
        let displacement = -(code.len() as i8 + 2);
        code.extend_from_slice(&[0xEB, displacement as u8]);
        code
    }

    /// 32-bit code: ADD ESI, 100, then the change of the return address, DEC EDI,
    /// and HLT at zero or IRETD otherwise.
    fn kernel(&self) -> Vec<u8> {
        let mut code = vec![0x83, 0xC6, 100];
        if matches!(self.vector, 8 | 10..=14 | 17) {
            // ADD ESP, 4
            code.extend_from_slice(&[0x83, 0xC4, 4]);
        }
        if self.name == FETCH {
            // The return address of the CALL: MOV ECX, [ESP + 12]; MOV ECX, [ECX];
            // MOV [ESP], ECX; ADD DWORD [ESP + 12], 4
            code.extend_from_slice(&[
                0x8B, 0x4C, 0x24, 12, 0x8B, 0x09, 0x89, 0x0C, 0x24, 0x83, 0x44, 0x24, 12, 4,
            ]);
        } else {
            // ADD DWORD [ESP], length
            let length = self.instruction.len() as u8;
            code.extend_from_slice(&[0x83, 0x04, 0x24, length]);
        }
        code.extend_from_slice(&[0xFF, 0xCF, 0x74, 1, 0xCF, 0xF4]);
        code
    }

    /// 16-bit code of the same kind: ADD SI, 100; POP AX; ADD AX, length; PUSH AX;
    /// DEC DI; JZ to the HLT; IRET; HLT.
    fn real_kernel(&self) -> Vec<u8> {
        let length = self.instruction.len() as u8;
        vec![
            0x83, 0xC6, 100, 0x58, 0x05, length, 0, 0x50, 0x4F, 0x74, 1, 0xCF, 0xF4,
        ]
    }

    fn machine(&self, code: Code) -> Machine {
        let mut machine = if code == Code::Real {
            self.real_machine()
        } else {
            self.protected_machine(code)
        };
        let cpu = &mut machine.cpu;
        cpu.regs.rbx = self.address;
        (cpu.regs.rcx, cpu.regs.rdx) = (0, 0);
        (cpu.regs.rsi, cpu.regs.rdi) = (0, PASSES);
        match self.vector {
            NO_COPROCESSOR => cpu.sregs.cr0 |= CR0_TS,
            ALIGNMENT_CHECK => {
                cpu.sregs.cr0 |= CR0_AM;
                cpu.regs.rflags |= bits::AC;
            }
            _ => {}
        }
        machine
    }

    fn real_machine(&self) -> Machine {
        let mut machine = Machine::new(Mode::Real16);
        write(&machine, NARROW_PROGRAM, &self.program());
        write(&machine, REAL_KERNEL, &self.real_kernel());
        let vector = 4 * u64::from(self.vector);
        write(&machine, vector, &(REAL_KERNEL as u32).to_le_bytes());
        let cpu = &mut machine.cpu;
        let flat = x86_real_mode_segment(0, false);
        let sregs = &mut cpu.sregs;
        for segment in [
            &mut sregs.cs,
            &mut sregs.ss,
            &mut sregs.ds,
            &mut sregs.es,
            &mut sregs.fs,
            &mut sregs.gs,
        ] {
            *segment = flat.clone();
        }
        (sregs.idt.base, sregs.idt.limit) = (0, 0x3FF);
        (cpu.regs.rip, cpu.regs.rsp) = (NARROW_PROGRAM, NARROW_STACK);
        machine
    }

    /// A machine with a 32-bit kernel and page tables with two levels.
    fn protected_machine(&self, code: Code) -> Machine {
        let mut machine = Machine::new(Mode::Protected32);
        for (index, descriptor) in (1..).zip(DESCRIPTORS) {
            write(&machine, GDT + 8 * index, &descriptor.to_le_bytes());
        }
        let offset = KERNEL - NARROW_BASE;
        assert!(offset < 0x1_0000);
        let gate = offset | u64::from(NARROW_KERNEL_CODE) << 16 | 0x8E << 40;
        let entry = IDT + 8 * u64::from(self.vector);
        write(&machine, entry, &gate.to_le_bytes());
        write(&machine, KERNEL, &self.kernel());
        write(&machine, TSS + 4, &(KERNEL_STACK as u32).to_le_bytes());
        write(&machine, TSS + 8, &KERNEL_DATA.to_le_bytes());

        let virtual_data = u64::from(VIRTUAL_DATA) << 4;
        for page in 0..1024u64 {
            let address = page * 0x1000;
            let rights = match address.wrapping_sub(virtual_data) {
                VIRTUAL_ABSENT => 0,
                VIRTUAL_READ_ONLY => 5,
                _ => 7,
            };
            let entry = (address | rights) as u32;
            write(&machine, PAGE_TABLE + 4 * page, &entry.to_le_bytes());
        }
        let directory = [PAGE_TABLE as u32 | 7, 0x85, 0];
        for (index, entry) in (0..).zip(directory) {
            write(&machine, PAGE_DIRECTORY + 4 * index, &entry.to_le_bytes());
        }

        let cpu = &mut machine.cpu;
        let sregs = &mut cpu.sregs;
        sregs.cr0 |= CR0_PG;
        sregs.cr4 |= CR4_PSE;
        sregs.cr3 = PAGE_DIRECTORY;
        (sregs.gdt.base, sregs.gdt.limit) = (GDT, 0x37);
        (sregs.idt.base, sregs.idt.limit) = (IDT, 0x7FF);
        // Nothing reads the descriptor again.
        sregs.tr.selector = 0x38;
        (sregs.tr.base, sregs.tr.limit) = (TSS, 0x67);
        let data = [
            &mut sregs.ss,
            &mut sregs.es,
            &mut sregs.fs,
            &mut sregs.gs,
            &mut sregs.ds,
        ];
        if code == Code::Virtual {
            for register in data {
                *register = x86_real_mode_segment(0, true);
            }
            sregs.cs = x86_real_mode_segment(0, true);
            sregs.ds = x86_real_mode_segment(VIRTUAL_DATA, true);
            cpu.regs.rflags |= bits::VM | bits::IOPL_MASK;
            (cpu.regs.rip, cpu.regs.rsp) = (NARROW_PROGRAM, NARROW_STACK);
        } else {
            for register in data {
                *register = segment(PROGRAM_DATA);
            }
            sregs.cs = segment(NARROW_PROGRAM_CODE);
            cpu.regs.rip = PROGRAM;
            cpu.regs.rsp = if self.name == PUSH {
                ABSENT + 0x100
            } else {
                PROGRAM_STACK
            };
        }
        let start = cpu.regs.rip;
        write(&machine, start, &self.program());
        machine
    }
}

/// Every program with its name.
fn narrow_programs() -> Vec<(String, Box<dyn Fn() -> Machine>)> {
    let mut programs = Vec::<(String, Box<dyn Fn() -> Machine>)>::new();
    let groups: [(Code, &[Fault]); 3] = [
        (Code::Protected, &PROTECTED),
        (Code::Virtual, &VIRTUAL),
        (Code::Real, &REAL),
    ];
    for (code, faults) in groups {
        for fault in faults {
            let name = format!("{code:?} {}", fault.name);
            programs.push((name, Box::new(move || fault.machine(code))));
        }
    }
    programs
}

/// Start the program of a halted machine again.
fn restart_at(machine: &mut Machine, fresh: Machine) {
    for (address, length) in STACKS {
        write(machine, address, &vec![0; length]);
    }
    let cpu = &mut machine.cpu;
    cpu.regs = fresh.cpu.regs.clone();
    cpu.sregs = fresh.cpu.sregs.clone();
    cpu.fpu = fresh.cpu.fpu.clone();
    cpu.halted = false;
}

/// Execute at most `budget` steps in the way with the number `way`, and return
/// their number.
fn run_slice(name: &str, machine: &mut Machine, way: usize, budget: u64) -> u64 {
    let cpu = &mut machine.cpu;
    let (count, entries) = (cpu.insn_count, cpu.exception_entries);
    let mut attempted = 0;
    // An exception of the interpreter that `exception_entries` does not count.
    let mut others = 0;
    let exit = match way {
        0 => cpu.step_insns(budget, None, &mut attempted).unwrap(),
        1 => cpu.continue_insns(budget, None, &mut attempted).unwrap(),
        _ => {
            let run = cpu.run_retirement_budget(budget).unwrap();
            assert_eq!(run.retired, cpu.insn_count - count, "{name}");
            match run.stop {
                RetirementStop::BudgetExhausted => None,
                RetirementStop::StateChange => {
                    others = 1;
                    None
                }
                RetirementStop::Exit(exit) => Some(exit),
                RetirementStop::Fault(error) => panic!("{name}: {error}"),
            }
        }
    };
    let steps = cpu.insn_count - count + cpu.exception_entries - entries + others;
    match exit {
        None if others == 0 => assert_eq!(steps, budget, "{name}"),
        None => assert!(steps <= budget, "{name}: {steps} steps"),
        Some(VcpuExit::Hlt) => assert!(cpu.halted && steps <= budget, "{name}: {steps} steps"),
        Some(exit) => panic!("{name}: {exit:?}"),
    }
    steps
}

/// Run the program in slices once more after it has halted, and compare each of
/// them with the interpreter.
fn compare_slices(name: &str, build: &dyn Fn() -> Machine) {
    /// Behind every part of the loops, with too few steps for native code and with
    /// many passes.
    const BUDGETS: [u64; 11] = [1, 2, 3, 5, 9, 17, 41, 42, 64, 101, 333];
    const WAYS: usize = 3;
    const SLICED_PASSES: u64 = 400;

    let (mut native, mut direct) = (build(), build());
    run_to_halt(name, &mut native);
    restart_at(&mut native, build());
    for machine in [&mut native, &mut direct] {
        machine.cpu.regs.rdi = SLICED_PASSES;
    }
    let first = native.cpu.insn_count;
    let mut slice = 0;
    while !native.cpu.halted {
        let budget = BUDGETS[slice % BUDGETS.len()];
        let case = format!("{name}, slice {slice} of {budget}");
        let steps = run_slice(&case, &mut native, slice % WAYS, budget);
        for _ in 0..steps {
            direct.cpu.step_with_faults().unwrap();
        }
        direct.cpu.materialize_flags();
        let found = differences(&native, &direct, 0, &STACKS);
        assert!(found.is_empty(), "{case}: {found:?}");
        assert_eq!(native.cpu.sregs, direct.cpu.sregs, "{case}");
        let retired = native.cpu.insn_count - first;
        assert_eq!(retired, direct.cpu.insn_count, "{case}");
        assert_eq!(native.cpu.halted, direct.cpu.halted, "{case}");
        slice += 1;
    }
    assert_eq!(native.cpu.regs.rdi as u16, 0, "{name}");
    assert!(slice > BUDGETS.len() * WAYS, "{name}: {slice} slices");
}

#[test]
fn slices_of_64_bit_code_end_at_the_same_step() {
    for (name, build) in long_mode_programs() {
        compare_slices(name, &build);
    }
}

#[test]
fn slices_of_other_code_end_at_the_same_step() {
    for (name, build) in narrow_programs() {
        compare_slices(&name, &build);
    }
}

/// The run loop needs the interpreter for a few instructions at the start and at
/// the end.
#[test]
fn exceptions_outside_of_64_bit_mode_stay_in_native_code() {
    const FEW: u64 = 8;
    for (name, build) in narrow_programs() {
        let mut machine = build();
        run_to_halt(&name, &mut machine);
        // Each pass adds 1 in the program and 100 in the kernel.
        let sum = machine.cpu.regs.rsi as u16;
        assert_eq!(sum, (PASSES * 101) as u16, "{name}");

        restart_at(&mut machine, build());
        let steps = machine.cpu.run_loop_steps;
        run_to_halt(&name, &mut machine);
        let steps = machine.cpu.run_loop_steps - steps;
        assert!(steps < FEW || repeats_native_code(), "{name}: {steps}");
    }
}

/// The page tables of a program are those that its comments describe.
#[test]
fn the_page_tables_have_an_absent_page_and_one_without_the_right_to_write() {
    let machine = VIRTUAL[0].machine(Code::Virtual);
    let entry = |address: u64| -> u32 {
        let entry = GuestAddress(PAGE_TABLE + address / 0x1000 * 4);
        machine.memory.read_obj(entry).unwrap()
    };
    let data = u64::from(VIRTUAL_DATA) << 4;
    assert_eq!(entry(data + VIRTUAL_ABSENT) & 7, 0);
    assert_eq!(entry(data + VIRTUAL_READ_ONLY) & 7, 5);
    assert_eq!(entry(data + VIRTUAL_USUAL) & 7, 7);
}
