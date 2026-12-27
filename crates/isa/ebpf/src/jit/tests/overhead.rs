//! Time per run of short programs and per helper call.
//!
//! Hosts run an eBPF program once per event, so the cost of entering and
//! leaving native code matters as much as the code itself. Run it as
//! [`super::speed`] describes:
//!
//! ```text
//! cargo test -p rax-isa-ebpf --features smir-jit --lib -- --ignored --nocapture overhead
//! ```

use std::time::Instant;

use rax_state::ebpf::{MM_BYTECODE_START, MM_INPUT_START};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use crate::memory::smir::{SbpfMemoryMapping, SbpfMemoryRegion};

/// Address of the packet and of the map value of the filter.
const PACKET: u64 = 0x4000;
const VALUE: u64 = 0x4800;
const STACK_TOP: u64 = 0x8000;

/// Runs per measurement and measurements per program; the fastest counts.
const RUNS: u32 = 20_000;
const REPETITIONS: u32 = 7;

/// A packet filter: check the length, parse the headers, hash the addresses
/// and ports, look the flow up and count it.
fn filter() -> Vec<u8> {
    [
        // r6 = data; r7 = data_end; if r6 + 54 > r7 goto pass
        le(0x79, 6, 1, 0, 0),
        le(0x79, 7, 1, 8, 0),
        le(0xbf, 2, 6, 0, 0),
        le(0x07, 2, 0, 0, 54),
        le(0x2d, 2, 7, 26, 0),
        // if the EtherType is not IPv4 or the protocol not TCP goto pass
        le(0x69, 3, 6, 12, 0),
        le(0x55, 3, 0, 24, 8),
        le(0x71, 4, 6, 23, 0),
        le(0x55, 4, 0, 22, 6),
        // Hash of the addresses and ports.
        le(0x61, 5, 6, 26, 0),
        le(0x61, 0, 6, 30, 0),
        le(0xaf, 5, 0, 0, 0),
        le(0x69, 3, 6, 34, 0),
        le(0x69, 4, 6, 36, 0),
        le(0x67, 3, 0, 0, 16),
        le(0x4f, 3, 4, 0, 0),
        le(0xaf, 5, 3, 0, 0),
        le(0x27, 5, 0, 0, 0x9e37_79b1u32 as i32),
        le(0x77, 5, 0, 0, 16),
        // Key on the stack; r0 = lookup(1, &key); if r0 == 0 goto pass
        le(0x7b, 10, 5, -8, 0),
        le(0xb7, 1, 0, 0, 1),
        le(0xbf, 2, 10, 0, 0),
        le(0x07, 2, 0, 0, -8),
        le(0x85, 0, 0, 0, 1),
        le(0x15, 0, 0, 6, 0),
        // Count packets and bytes.
        le(0x79, 1, 0, 0, 0),
        le(0x07, 1, 0, 0, 1),
        le(0x7b, 0, 1, 0, 0),
        le(0x79, 1, 0, 8, 0),
        le(0x0f, 1, 4, 0, 0),
        le(0x7b, 0, 1, 8, 0),
        // pass: return 2
        le(0xb7, 0, 0, 0, 2),
        le(0x95, 0, 0, 0, 0),
    ]
    .concat()
}

/// Call the helper `iterations` times in a program with `padding` further
/// instructions that never run.
fn helper_calls(iterations: i32, padding: usize) -> Vec<u8> {
    let mut program = [
        le(0xb7, 6, 0, 0, iterations),
        le(0xb7, 7, 0, 0, 0),
        // r1 = r6; call 1; r7 += r0; if --r6 != 0 goto -5
        le(0xbf, 1, 6, 0, 0),
        le(0x85, 0, 0, 0, 1),
        le(0x0f, 7, 0, 0, 0),
        le(0x07, 6, 0, 0, -1),
        le(0x55, 6, 0, -5, 0),
        le(0xb7, 0, 0, 0, 0),
        le(0x55, 6, 0, 1, 0),
        le(0x95, 0, 0, 0, 0),
    ]
    .concat();
    for _ in 0..padding {
        program.extend(le(0x07, 0, 0, 0, 1));
    }
    program.extend(le(0x95, 0, 0, 0, 0));
    program
}

/// Memory image with a TCP packet and the filter's context.
fn image(program: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 0x4_0000];
    let packet = PACKET as usize;
    bytes[packet..packet + 8].copy_from_slice(&(PACKET + 64).to_le_bytes());
    bytes[packet + 8..packet + 16].copy_from_slice(&(PACKET + 164).to_le_bytes());
    let data = packet + 64;
    bytes[data + 12] = 8;
    bytes[data + 23] = 6;
    bytes[data + 26..data + 38].fill(0x5a);
    let text = 0x1_0000;
    bytes[text..text + program.len()].copy_from_slice(program);
    bytes
}

const TEXT: u64 = 0x1_0000;

fn flat(program: &[u8]) -> Box<dyn EbpfMemory> {
    let mut memory = FlatMemory::new(0x4_0000);
    memory.load(0, &image(program));
    Box::new(memory)
}

fn shared(program: &[u8]) -> Box<dyn EbpfMemory> {
    let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4_0000)]).unwrap();
    memory
        .write_slice(&image(program), GuestAddress(0))
        .unwrap();
    Box::new(memory)
}

fn cpu() -> EbpfCpu {
    let mut cpu = EbpfCpu::rfc9669();
    cpu.register_syscall(1, |_, _| Ok(VALUE));
    cpu
}

fn restart(cpu: &mut EbpfCpu) {
    cpu.regs.pc = TEXT;
    cpu.regs.r[1] = PACKET;
    cpu.regs.r[10] = STACK_TOP;
}

/// Fastest time in nanoseconds of `runs` runs, divided by `divisor`.
fn nanoseconds(runs: u32, divisor: f64, mut run: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..REPETITIONS {
        let start = Instant::now();
        for _ in 0..runs {
            run();
        }
        best = best.min(start.elapsed().as_secs_f64());
    }
    best * 1e9 / divisor
}

#[test]
#[ignore = "measurement"]
fn measure_runs_and_helper_calls() {
    type Space = fn(&[u8]) -> Box<dyn EbpfMemory>;
    let host = std::env::consts::ARCH;
    let spaces: [(&str, Space); 2] = [("flat", flat), ("ram", shared)];
    for (space, new) in spaces {
        let mut memory = new(&filter());
        let _observers = observers(memory.as_mut());
        let mut cpu = cpu();
        let interpreted = nanoseconds(RUNS / 10, f64::from(RUNS / 10), || {
            restart(&mut cpu);
            let exit = cpu.run(memory.as_mut());
            assert_eq!(exit, EbpfExit::Exit { r0: 2 });
        });
        let mut jit = EbpfJit::new(EAGER);
        let native = nanoseconds(RUNS, f64::from(RUNS), || {
            restart(&mut cpu);
            let exit = jit.run(&mut cpu, memory.as_mut());
            assert_eq!(exit, EbpfExit::Exit { r0: 2 });
        });
        let stats = jit.stats();
        assert_eq!(stats.interpreted_instructions, 0, "{stats:?}");
        println!(
            "[overhead] host={host} {space} filter: interpreter {interpreted:.0} ns, \
             native {native:.0} ns per run"
        );

        for padding in [0, 512, 4096] {
            const CALLS: i32 = 2000;
            let mut memory = new(&helper_calls(CALLS, padding));
            let _observers = observers(memory.as_mut());
            let mut jit = EbpfJit::new(EAGER);
            let native = nanoseconds(5, 5.0 * f64::from(CALLS), || {
                restart(&mut cpu);
                let exit = jit.run(&mut cpu, memory.as_mut());
                assert_eq!(exit, EbpfExit::Exit { r0: 0 });
            });
            assert_eq!(jit.stats().interpreted_instructions, 0);
            println!(
                "[overhead] host={host} {space} helper, {} instructions: {native:.1} ns per call",
                padding + 11
            );
        }
    }
}

/// An SBPF V0 program with many registered functions, as a loaded ELF file
/// has them.
#[test]
#[ignore = "measurement"]
fn measure_runs_with_a_function_registry() {
    let program = [le(0xb7, 0, 0, 0, 1), le(0x95, 0, 0, 0, 0)].concat();
    for functions in [1u32, 100, 2000] {
        let mut memory = SbpfMemoryMapping::with_regions(vec![
            SbpfMemoryRegion::new_readonly(MM_BYTECODE_START, program.clone()),
            SbpfMemoryRegion::new_writable(MM_INPUT_START, vec![0; 64]),
        ]);
        let mut cpu = EbpfCpu::solana(SbpfVersion::V0);
        for key in 0..functions {
            cpu.register_function(key.wrapping_mul(0x9e37_79b1), MM_BYTECODE_START);
        }
        let mut jit = EbpfJit::new(EAGER);
        let native = nanoseconds(RUNS / 10, f64::from(RUNS / 10), || {
            cpu.regs.pc = MM_BYTECODE_START;
            let exit = jit.run(&mut cpu, &mut memory);
            assert_eq!(exit, EbpfExit::Exit { r0: 1 });
        });
        println!(
            "[overhead] host={} sbpf-v0, {functions} functions: {native:.0} ns per run",
            std::env::consts::ARCH
        );
    }
}
