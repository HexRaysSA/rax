//! Instructions that read and write one operand whose page misses the fast TLB.

use rax_memory::ordering::HostOrdering;
use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::Machine;
use super::super::page_loops::ABSENT;
use super::super::source_changes::PAGE_TABLE;
use super::shared_lookups::{BOUNDARIES, CODE, DATA, SLOT, machines, start};
use super::{Pair, Stop};

/// When the runtime can translate the operand for native code.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Condition {
    /// The operand is in one page.
    SinglePage,
    /// It is also aligned.
    Aligned,
    /// Never, because another operand can fault.
    Never,
}
use Condition::{Aligned, Never, SinglePage};

struct Instruction {
    name: &'static str,
    code: &'static [u8],
    /// Size of the operand at RBX or below RSP.
    size: u64,
    condition: Condition,
}

const fn instruction(
    name: &'static str,
    code: &'static [u8],
    size: u64,
    condition: Condition,
) -> Instruction {
    Instruction {
        name,
        code,
        size,
        condition,
    }
}

const INSTRUCTIONS: [Instruction; 14] = [
    instruction("add [rbx], rax", &[0x48, 0x01, 0x03], 8, SinglePage),
    instruction("adc [rbx], al", &[0x10, 0x03], 1, SinglePage),
    instruction("neg dword [rbx]", &[0xF7, 0x1B], 4, SinglePage),
    instruction("shl dword [rbx], cl", &[0xD3, 0x23], 4, SinglePage),
    instruction(
        "shl word [rbx], 3",
        &[0x66, 0xC1, 0x23, 0x03],
        2,
        SinglePage,
    ),
    instruction(
        "bts dword [rbx], 5",
        &[0x0F, 0xBA, 0x2B, 0x05],
        4,
        SinglePage,
    ),
    instruction(
        "cmpxchg [rbx], rcx",
        &[0x48, 0x0F, 0xB1, 0x0B],
        8,
        SinglePage,
    ),
    instruction("lock inc byte [rbx]", &[0xF0, 0xFE, 0x03], 1, Aligned),
    instruction("lock sbb [rbx], cx", &[0xF0, 0x66, 0x19, 0x0B], 2, Aligned),
    instruction(
        "lock cmpxchg [rbx], rcx",
        &[0xF0, 0x48, 0x0F, 0xB1, 0x0B],
        8,
        Aligned,
    ),
    instruction(
        "lock xadd [rbx], ecx",
        &[0xF0, 0x0F, 0xC1, 0x0B],
        4,
        Aligned,
    ),
    instruction("xchg [rbx], rdx", &[0x48, 0x87, 0x13], 8, Aligned),
    instruction(
        "lock cmpxchg8b [rbx]",
        &[0xF0, 0x0F, 0xC7, 0x0B],
        8,
        Aligned,
    ),
    instruction("enter 16, 0", &[0xC8, 0x10, 0, 0], 8, Never),
];

const ACCESSED_AND_DIRTY: u64 = 0x60;

/// Let no page of the operands be accessed or dirty.
fn clean_pages(machine: &mut Machine) {
    for page in 0..16 {
        let entry = GuestAddress(PAGE_TABLE + ((DATA >> 12) + page) * 8);
        let value: u64 = machine.memory.read_obj(entry).unwrap();
        let value = value & !ACCESSED_AND_DIRTY;
        machine.memory.write_obj(value, entry).unwrap();
    }
}

/// Run `instruction` at `pc` with an operand at `operand`. Returns how it ended
/// and how many calls of the interpreter native code made.
fn run(pair: &mut Pair, instruction: &Instruction, pc: u64, operand: u64) -> (Stop, u64) {
    let is_stack = instruction.name.starts_with("enter");
    let base = operand + if is_stack { instruction.size } else { 0 };
    pair.both(|machine| {
        start(machine, pc, base, 1);
        // A shift by zero also writes its operand.
        machine.cpu.regs.rcx = 0x20;
        clean_pages(machine);
    });
    pair.native.cpu.jit_host.interpreter_calls = 0;
    let stop = pair.assert_agrees(8, &format!("{} at {operand:#x}", instruction.name));
    (stop, pair.native.cpu.jit_host.interpreter_calls)
}

/// The runtime translates the operand, and native code runs the instruction. An
/// operand that needs the interpreter gets it exactly once.
#[test]
fn an_operand_that_misses_needs_no_interpreter() {
    let places = [
        DATA + 0x8000,
        DATA + 0x8FF8,
        DATA + 0x9801,
        DATA + 0x9FFD,
        DATA + 0xAFFF,
    ];
    for ordering in [HostOrdering::Relaxed, HostOrdering::AcquireRelease] {
        let mut pair = machines();
        pair.native.cpu.jit_host.verify = false;
        pair.native.cpu.mmu.set_host_ordering(ordering);
        for (instruction, pc) in INSTRUCTIONS.iter().zip((CODE..).step_by(SLOT as usize)) {
            pair.load(pc, instruction.code);
            for operand in places {
                let is_aligned = operand % instruction.size == 0;
                let is_inside = (operand & 0xFFF) + instruction.size <= 0x1000;
                let is_native = match instruction.condition {
                    SinglePage => is_inside,
                    Aligned => is_aligned,
                    Never => false,
                };
                let (stop, calls) = run(&mut pair, instruction, pc, operand);
                let label = format!("{} at {operand:#x}, {ordering:?}", instruction.name);
                assert_eq!(stop.reason, "end", "{label}");
                assert_eq!(calls, u64::from(!is_native), "{label}");
            }
        }
    }
}

/// Neither a register nor a page changes if the access faults, whatever part of
/// the operand is in a page without permission.
#[test]
fn an_operand_that_misses_faults_precisely() {
    let mut pair = machines();
    let (mut ends, mut faults) = (0, 0);
    for (instruction, pc) in INSTRUCTIONS.iter().zip((CODE..).step_by(SLOT as usize)) {
        pair.load(pc, instruction.code);
        for (_, boundary) in BOUNDARIES {
            for split in [0, 1, 2, 4, 8, 16] {
                let (stop, _) = run(&mut pair, instruction, pc, boundary - split);
                match stop.reason.as_str() {
                    "end" => ends += 1,
                    _ => faults += 1,
                }
            }
        }
    }
    assert!(ends > 100 && faults > 100, "{ends} ends, {faults} faults");
}

/// ENTER writes to two pages and faults for the second one.
#[test]
fn enter_leaves_both_pages_clean_if_the_second_one_faults() {
    const ENTER: Instruction = instruction("enter 1000h, 0", &[0xC8, 0, 0x10, 0], 8, Never);
    let mut pair = machines();
    pair.load(CODE, ENTER.code);
    let (stop, _) = run(&mut pair, &ENTER, CODE, ABSENT + 0x1800);
    assert_ne!(stop.reason, "end");
}

/// A store to a page with native code changes that code.
#[test]
fn an_operand_with_native_code_changes_the_code() {
    // ADD BYTE [RBX], 1; NOP; NOP; MOV AL, 5, with RBX at the immediate.
    const PROGRAM: [u8; 7] = [0x80, 0x03, 0x01, 0x90, 0x90, 0xB0, 0x05];
    let mut pair = machines();
    pair.native.cpu.jit_host.verify = false;
    pair.load(CODE, &PROGRAM);
    for expected in 6..10 {
        pair.both(|machine| start(machine, CODE, CODE + 6, 1));
        let stop = pair.assert_agrees(8, "a program that changes itself");
        assert_eq!(stop.reason, "end");
        assert_eq!(pair.native.cpu.regs.rax & 0xFF, expected);
    }
}
