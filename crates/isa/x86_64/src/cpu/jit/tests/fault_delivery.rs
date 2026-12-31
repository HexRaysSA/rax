//! Programs whose instructions raise exceptions in every pass. The kernel skips
//! the instruction and returns, and native code goes on through all of that.

use super::batches::repeats_native_code;
use super::census::machine::Machine;
use super::mode_changes::{
    IDT, KERNEL, KERNEL_CODE, PASSES, PROGRAM, PROGRAM_CODE, PROGRAM_DATA, PROGRAM_STACK,
    assert_same, kernel_machine, restart, run_to_halt, segment, write,
};
use crate::flags;

const PAGE_DIRECTORY: u64 = 0x3000;
/// The second large page once more, without the right to write.
const READ_ONLY: u64 = 0x40_0000;
const ABSENT: u64 = 0x60_0000;
const DATA: u64 = 0x20_0000;
const NON_CANONICAL: u64 = 1 << 63;

const CR0_TS: u64 = 1 << 3;
const CR0_AM: u64 = 1 << 18;

const DIVIDE_ERROR: u8 = 0;
const UNDEFINED_OPCODE: u8 = 6;
const NO_COPROCESSOR: u8 = 7;
const STACK_FAULT: u8 = 12;
const GENERAL_PROTECTION: u8 = 13;
const PAGE_FAULT: u8 = 14;
const ALIGNMENT_CHECK: u8 = 17;

/// An instruction of the program and the exception that it raises.
struct Fault {
    name: &'static str,
    instruction: &'static [u8],
    vector: u8,
    /// Address of the operand: RBX, or RSP for the stack.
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

const FAULTS: [Fault; 17] = [
    fault("load", &[0x8B, 0x03], PAGE_FAULT, ABSENT),
    fault("store", &[0x89, 0x03], PAGE_FAULT, ABSENT),
    fault("read-only page", &[0x89, 0x03], PAGE_FAULT, READ_ONLY),
    fault("read-modify-write", &[0x01, 0x03], PAGE_FAULT, ABSENT),
    fault("LOCK ADD", &[0xF0, 0x01, 0x03], PAGE_FAULT, READ_ONLY),
    fault("page end", &[0x48, 0x8B, 0x43, 0xFC], PAGE_FAULT, ABSENT),
    fault("PUSH", &[0xFF, 0x33], PAGE_FAULT, ABSENT),
    fault("vector load", &[0x0F, 0x10, 0x03], PAGE_FAULT, ABSENT),
    fault(FETCH, &[0xFF, 0xD3], PAGE_FAULT, ABSENT),
    fault("UD2", &[0x0F, 0x0B], UNDEFINED_OPCODE, 0),
    fault("DIV", &[0xF7, 0xF1], DIVIDE_ERROR, 0),
    fault("RDMSR", &[0x0F, 0x32], GENERAL_PROTECTION, 0),
    fault("INT without a gate", &[0xCD, 0x61], GENERAL_PROTECTION, 0),
    fault(
        "non-canonical load",
        &[0x8B, 0x03],
        GENERAL_PROTECTION,
        NON_CANONICAL,
    ),
    fault("PUSHF", &[0x9C], STACK_FAULT, NON_CANONICAL),
    fault("FLD1", &[0xD9, 0xE8], NO_COPROCESSOR, 0),
    fault("unaligned load", &[0x8B, 0x03], ALIGNMENT_CHECK, DATA + 1),
];

impl Fault {
    /// ADD ESI, 1; the instruction; JMP to the start.
    fn program(&self) -> Vec<u8> {
        let mut code = [&[0x83, 0xC6, 1], self.instruction].concat();
        let displacement = -(code.len() as i8 + 2);
        code.extend_from_slice(&[0xEB, displacement as u8]);
        code
    }

    /// ADD ESI, 100, then the change of the return address, DEC EDI, and HLT at
    /// zero or IRETQ otherwise.
    fn kernel(&self) -> Vec<u8> {
        let mut code = vec![0x83, 0xC6, 100];
        if matches!(self.vector, 8 | 10..=14 | 17) {
            // ADD RSP, 8
            code.extend_from_slice(&[0x48, 0x83, 0xC4, 8]);
        }
        if self.name == FETCH {
            // The return address of the CALL: MOV RCX, [RSP + 24];
            // MOV RCX, [RCX]; MOV [RSP], RCX; ADD QWORD [RSP + 24], 8
            code.extend_from_slice(&[
                0x48, 0x8B, 0x4C, 0x24, 24, 0x48, 0x8B, 0x09, 0x48, 0x89, 0x0C, 0x24, 0x48, 0x83,
                0x44, 0x24, 24, 8,
            ]);
        } else {
            // ADD QWORD [RSP], length
            let length = self.instruction.len() as u8;
            code.extend_from_slice(&[0x48, 0x83, 0x04, 0x24, length]);
        }
        code.extend_from_slice(&[0xFF, 0xCF, 0x74, 2, 0x48, 0xCF, 0xF4]);
        code
    }

    fn machine(&self) -> Machine {
        let mut machine = kernel_machine();
        write(&machine, PROGRAM, &self.program());
        write(&machine, KERNEL, &self.kernel());
        write(
            &machine,
            PAGE_DIRECTORY + 8 * (READ_ONLY >> 21),
            &(DATA | 0x85).to_le_bytes(),
        );
        // An interrupt gate that programs cannot use.
        let gate = KERNEL & 0xFFFF
            | u64::from(KERNEL_CODE) << 16
            | 0x8E << 40
            | (KERNEL >> 16 & 0xFFFF) << 48;
        let entry = IDT + 16 * u64::from(self.vector);
        write(&machine, entry, &gate.to_le_bytes());
        write(&machine, entry + 8, &(KERNEL >> 32).to_le_bytes());

        let cpu = &mut machine.cpu;
        cpu.sregs.cs = segment(PROGRAM_CODE);
        cpu.sregs.ss = segment(PROGRAM_DATA);
        cpu.regs.rsp = PROGRAM_STACK;
        cpu.regs.rbx = self.address;
        cpu.regs.rcx = 0;
        match self.vector {
            NO_COPROCESSOR => cpu.sregs.cr0 |= CR0_TS,
            STACK_FAULT => cpu.regs.rsp = self.address,
            ALIGNMENT_CHECK => {
                cpu.sregs.cr0 |= CR0_AM;
                cpu.regs.rflags |= flags::bits::AC;
            }
            _ => {}
        }
        machine
    }
}

/// The programs of this file with their names.
pub(super) fn long_mode_programs() -> impl Iterator<Item = (&'static str, impl Fn() -> Machine)> {
    FAULTS
        .into_iter()
        .map(|fault| (fault.name, move || fault.machine()))
}

pub(super) fn interpret_to_halt(name: &str, machine: &mut Machine) {
    let cpu = &mut machine.cpu;
    while !cpu.halted {
        cpu.step_with_faults()
            .unwrap_or_else(|error| panic!("{name}: {error}"));
    }
    cpu.materialize_flags();
}

/// The run loop needs the interpreter for a few instructions at the start and
/// at the end.
#[test]
fn exceptions_stay_in_native_code() {
    const FEW: u64 = 8;
    for fault in FAULTS {
        let name = fault.name;
        let build = || fault.machine();
        let (mut machine, mut direct) = (build(), build());
        run_to_halt(name, &mut machine);
        interpret_to_halt(name, &mut direct);
        assert_eq!(machine.cpu.regs.rsi, PASSES * 101, "{name}");
        assert_eq!(machine.cpu.insn_count, direct.cpu.insn_count, "{name}");
        assert_same(name, &machine, &direct);

        restart(&mut machine, &build);
        let steps = machine.cpu.run_loop_steps;
        run_to_halt(name, &mut machine);
        let steps = machine.cpu.run_loop_steps - steps;
        assert!(steps < FEW || repeats_native_code(), "{name}: {steps}");
    }
}

/// Time of one pass in the fastest of several runs.
#[test]
#[ignore = "measurement"]
fn measure_exceptions() {
    const RUNS: usize = 20;
    const COUNT: u64 = 50_000;
    for fault in FAULTS {
        let mut machine = fault.machine();
        run_to_halt(fault.name, &mut machine);
        let times = (0..RUNS).map(|_| {
            restart(&mut machine, &|| fault.machine());
            machine.cpu.regs.rdi = COUNT;
            let start = std::time::Instant::now();
            run_to_halt(fault.name, &mut machine);
            start.elapsed().as_nanos() / u128::from(COUNT)
        });
        let nanoseconds = times.min().unwrap();
        println!("[fault] {}: {nanoseconds} ns per pass", fault.name);
    }
}
