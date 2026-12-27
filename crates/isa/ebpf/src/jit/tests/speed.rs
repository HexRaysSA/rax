//! Guest instructions per second of the interpreter and of native code.
//!
//! ```text
//! cargo test -p rax-isa-ebpf --features smir-jit --lib -- --ignored --nocapture speed
//! ```
//!
//! A development build does not optimize the interpreter. Add
//! `--config 'profile.dev.package.rax-isa-ebpf.opt-level=3'`, and the same for
//! `rax-model-ebpf`, `rax-memory` and `vm-memory`, for a meaningful ratio.

use std::time::Instant;

use rax_state::ebpf::{MM_BYTECODE_START, MM_INPUT_START};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use crate::memory::smir::{SbpfMemoryMapping, SbpfMemoryRegion};

const DATA_BYTES: usize = 512;
/// Runs per measurement; the fastest one counts.
const REPETITIONS: usize = 9;
/// Iterations of a native run for each interpreted one.
const NATIVE_SCALE: i32 = 50;

/// A CPU at the start of a program, and its memory.
struct Machine {
    cpu: EbpfCpu,
    memory: Box<dyn EbpfMemory>,
    /// Keeps the store observers of shared RAM allocated, as `EbpfVcpu` does.
    _observers: Option<SharedRam>,
}

impl Machine {
    fn new(cpu: EbpfCpu, mut memory: Box<dyn EbpfMemory>) -> Self {
        Self {
            cpu,
            _observers: observers(memory.as_mut()),
            memory,
        }
    }
}

/// Seven instructions of arithmetic per iteration.
fn arithmetic(iterations: i32) -> Vec<u8> {
    [
        le(0xb7, 0, 0, 0, 0),
        le(0xb7, 2, 0, 0, iterations),
        // r0 += r2; r0 ^= r3; r3 = r0; r3 >>= 7; r3 *= 31
        le(0x0f, 0, 2, 0, 0),
        le(0xaf, 0, 3, 0, 0),
        le(0xbf, 3, 0, 0, 0),
        le(0x77, 3, 0, 0, 7),
        le(0x27, 3, 0, 0, 31),
        // if --r2 != 0 goto -7
        le(0x07, 2, 0, 0, -1),
        le(0x55, 2, 0, -7, 0),
        le(0x95, 0, 0, 0, 0),
    ]
    .concat()
}

/// Read, change and write 64 words of the buffer at `r1` per iteration.
fn memory_updates(iterations: i32) -> Vec<u8> {
    [
        le(0xb7, 4, 0, 0, iterations),
        le(0xbf, 2, 1, 0, 0),
        le(0xb7, 5, 0, 0, (DATA_BYTES / 8) as i32),
        // r3 = *(u64 *)r2; r3 += r5; *(u64 *)r2 = r3; r2 += 8
        le(0x79, 3, 2, 0, 0),
        le(0x0f, 3, 5, 0, 0),
        le(0x7b, 2, 3, 0, 0),
        le(0x07, 2, 0, 0, 8),
        // if --r5 != 0 goto -6
        le(0x07, 5, 0, 0, -1),
        le(0x55, 5, 0, -6, 0),
        // if --r4 != 0 goto -10
        le(0x07, 4, 0, 0, -1),
        le(0x55, 4, 0, -10, 0),
        le(0xbf, 0, 3, 0, 0),
        le(0x95, 0, 0, 0, 0),
    ]
    .concat()
}

/// Copy the eight words of one object at `r1` to another one per iteration, as
/// compiled code moves structures, and change one field of the copy.
fn fields(iterations: i32) -> Vec<u8> {
    let mut program = vec![
        le(0xb7, 4, 0, 0, iterations),
        // r2 = r1 + 128
        le(0xbf, 2, 1, 0, 0),
        le(0x07, 2, 0, 0, 128),
    ];
    let mut body = Vec::new();
    for field in (0..64).step_by(16) {
        body.push(le(0x79, 3, 1, field, 0));
        body.push(le(0x79, 5, 1, field + 8, 0));
        body.push(le(0x7b, 2, 3, field, 0));
        body.push(le(0x7b, 2, 5, field + 8, 0));
    }
    // r2->first += r5; if --r4 != 0 goto the first load
    body.push(le(0x79, 0, 2, 0, 0));
    body.push(le(0x0f, 0, 5, 0, 0));
    body.push(le(0x7b, 2, 0, 0, 0));
    body.push(le(0x07, 4, 0, 0, -1));
    let back = -(body.len() as i16) - 1;
    program.extend(body);
    program.push(le(0x55, 4, 0, back, 0));
    program.push(le(0x95, 0, 0, 0, 0));
    program.concat()
}

/// Call a function that spills its argument to the stack.
fn calls(iterations: i32) -> Vec<u8> {
    [
        le(0xb7, 6, 0, 0, iterations),
        // r1 = r6; call leaf; r7 += r0; if --r6 != 0 goto -5
        le(0xbf, 1, 6, 0, 0),
        le(0x85, 0, 1, 0, 4),
        le(0x0f, 7, 0, 0, 0),
        le(0x07, 6, 0, 0, -1),
        le(0x55, 6, 0, -5, 0),
        le(0x95, 0, 0, 0, 0),
        // leaf: *(u64 *)(r10 - 8) = r1; r0 = *(u64 *)(r10 - 8); r0 += 1
        le(0x7b, 10, 1, -8, 0),
        le(0x79, 0, 10, -8, 0),
        le(0x07, 0, 0, 0, 1),
        le(0x95, 0, 0, 0, 0),
    ]
    .concat()
}

/// An RFC 9669 program in shared guest RAM.
fn shared_ram(program: &[u8]) -> Machine {
    const DATA: u64 = 0x4000;
    const STACK_TOP: u64 = 0x1_0000;
    let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x1_0000)]).unwrap();
    memory.write_slice(program, GuestAddress(0)).unwrap();
    let mut cpu = EbpfCpu::rfc9669();
    cpu.regs.r[1] = DATA;
    cpu.regs.r[10] = STACK_TOP;
    Machine::new(cpu, Box::new(memory))
}

/// An SBPF V3 program in the segmented address space.
fn segments(program: &[u8]) -> Machine {
    const STACK_BYTES: usize = 0x4000;
    let mut cpu = EbpfCpu::solana(SbpfVersion::V3);
    cpu.regs.pc = MM_BYTECODE_START;
    cpu.regs.r[1] = MM_INPUT_START;
    cpu.regs.r[10] = MM_STACK_START + 0x1000;
    let memory = SbpfMemoryMapping::with_regions(vec![
        SbpfMemoryRegion::new_readonly(MM_BYTECODE_START, program.to_vec()),
        SbpfMemoryRegion::new_writable(MM_STACK_START, vec![0; STACK_BYTES]),
        SbpfMemoryRegion::new_writable(MM_INPUT_START, vec![0; DATA_BYTES]),
    ]);
    Machine::new(cpu, Box::new(memory))
}

/// Million guest instructions per second of the fastest of several runs that
/// all end with `expected`.
fn rate(
    expected: Observation,
    new: impl Fn() -> Machine,
    mut run: impl FnMut(&mut EbpfCpu, &mut dyn EbpfMemory) -> EbpfExit,
) -> f64 {
    (0..REPETITIONS)
        .map(|_| {
            let mut machine = new();
            let start = Instant::now();
            let exit = run(&mut machine.cpu, machine.memory.as_mut());
            let seconds = start.elapsed().as_secs_f64();
            assert_eq!(observe(exit, &machine.cpu), expected);
            machine.cpu.insn_count as f64 / seconds / 1e6
        })
        .fold(0.0, f64::max)
}

/// The state after an interpreted run.
fn interpret(mut machine: Machine) -> Observation {
    let exit = machine.cpu.run(machine.memory.as_mut());
    assert!(matches!(exit, EbpfExit::Exit { .. }), "{exit:?}");
    observe(exit, &machine.cpu)
}

#[test]
#[ignore = "measurement"]
fn measure_native_code_against_the_interpreter() {
    type Space = fn(&[u8]) -> Machine;
    type Program = fn(i32) -> Vec<u8>;
    let spaces: [(&str, Space); 2] = [("rfc9669/ram", shared_ram), ("sbpf-v3/segments", segments)];
    // Each program executes about 100 000 instructions in the interpreter.
    let programs: [(&str, Program, i32); 4] = [
        ("loop", arithmetic, 14_000),
        ("memory", memory_updates, 260),
        ("fields", fields, 4_800),
        ("calls", calls, 11_000),
    ];
    for (space, new) in spaces {
        for (name, program, iterations) in programs {
            let short = program(iterations);
            let interpreter = rate(
                interpret(new(&short)),
                || new(&short),
                |cpu, memory| cpu.run(memory),
            );
            let long = program(iterations * NATIVE_SCALE);
            let mut jit = EbpfJit::new(EAGER);
            let native = rate(
                interpret(new(&long)),
                || new(&long),
                |cpu, memory| jit.run(cpu, memory),
            );
            assert_eq!(jit.stats().interpreted_instructions, 0, "{space} {name}");
            println!(
                "[speed] host={} {space} {name}: interpreter {interpreter:.0} MIPS, \
                 native {native:.0} MIPS, ratio {:.0}",
                std::env::consts::ARCH,
                native / interpreter
            );
        }
    }
}
