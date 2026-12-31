//! Host instructions per guest instruction.
//!
//! ```text
//! cargo test --release -p rax-isa-ebpf --features smir-jit --lib -- \
//!     --ignored --nocapture --test-threads=1 lengths
//! ```
//!
//! The programs come from the file that `RAX_EBPF_PROGRAMS` names, in the
//! format of `tests/generated/ebpf/bpf_conformance.txt`, or from that corpus.
//! With `RAX_JIT_DUMP`, the test also prints how often each instruction runs
//! and how many pieces of native code belong to the program. Together with the
//! file this gives the length of the code that runs, also for a CPU that
//! another one emulates.

use std::collections::BTreeMap;
use std::fmt::Write;

use rax_state::ebpf::{MM_BYTECODE_START, MM_INPUT_START};

use super::*;
use crate::memory::smir::{SbpfMemoryMapping, SbpfMemoryRegion};

const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../tests/generated/ebpf/bpf_conformance.txt"
);

/// Guest instructions per measurement; the smallest one counts. A greater
/// number in `RAX_EBPF_REPETITIONS` gives a profiler something to look at.
const INSTRUCTIONS: u64 = 400_000;
const REPETITIONS: usize = 5;

const STACK_BYTES: usize = 0x4000;

/// Instructions and cycles that this process has used.
#[cfg(target_os = "macos")]
fn used() -> Option<[u64; 2]> {
    use std::ffi::c_int;

    /// `RUSAGE_INFO_V4` and the size of `struct rusage_info_v4` in cells of 64
    /// bits, from `<sys/resource.h>`.
    const FLAVOR: c_int = 4;
    const CELLS: usize = 37;
    const INSTRUCTIONS: usize = 31;
    const CYCLES: usize = 32;
    unsafe extern "C" {
        fn proc_pid_rusage(process: c_int, flavor: c_int, buffer: *mut u64) -> c_int;
    }
    let mut info = [0; CELLS];
    // SAFETY: The function writes one record of the requested flavor, which
    // has the size of `info` and only consists of integers.
    let status = unsafe { proc_pid_rusage(std::process::id() as c_int, FLAVOR, info.as_mut_ptr()) };
    (status == 0).then(|| [info[INSTRUCTIONS], info[CYCLES]])
}

#[cfg(not(target_os = "macos"))]
fn used() -> Option<[u64; 2]> {
    None
}

/// A program with its input and its result, if the file has a number there.
struct Program {
    name: String,
    text: Vec<u8>,
    input: Vec<u8>,
    result: Option<u64>,
}

fn bytes(digits: &str) -> Vec<u8> {
    if digits == "-" {
        return Vec::new();
    }
    let pairs = digits.as_bytes().chunks_exact(2);
    pairs
        .map(|pair| {
            let pair = std::str::from_utf8(pair).unwrap();
            u8::from_str_radix(pair, 16).unwrap()
        })
        .collect()
}

fn programs() -> Vec<Program> {
    let path = std::env::var_os("RAX_EBPF_PROGRAMS").unwrap_or_else(|| CORPUS.into());
    let Ok(text) = std::fs::read_to_string(&path) else {
        println!("[lengths] no file {}", path.display());
        return Vec::new();
    };
    let lines = text.lines().filter_map(|line| {
        let mut fields = line.strip_prefix("run ")?.split(' ');
        let mut next = || fields.next().expect("a field of the program");
        Some(Program {
            name: next().to_string(),
            text: bytes(next()),
            input: bytes(next()),
            result: u64::from_str_radix(next(), 16).ok(),
        })
    });
    // The entry and the exit of native code alone.
    let empty = Program {
        name: "empty".to_string(),
        text: [le(0xb7, 0, 0, 0, 1), le(0x95, 0, 0, 0, 0)].concat(),
        input: Vec::new(),
        result: Some(1),
    };
    [empty].into_iter().chain(lines).collect()
}

/// Kind of guest memory.
#[derive(Clone, Copy)]
struct Space {
    name: &'static str,
    dialect: EbpfDialect,
    text: u64,
    input: u64,
    /// End of the first frame.
    frame: u64,
}

const SPACES: [Space; 3] = [
    Space {
        name: "rfc9669/flat",
        dialect: EbpfDialect::Rfc9669,
        text: 0x1_0000,
        input: 0x2_0000,
        frame: 0x1_0000,
    },
    Space {
        name: "sbpf-v0/segments",
        dialect: EbpfDialect::Solana(SbpfVersion::V0),
        text: MM_BYTECODE_START,
        input: MM_INPUT_START,
        frame: MM_STACK_START + 0x1000,
    },
    Space {
        name: "sbpf-v3/segments",
        dialect: EbpfDialect::Solana(SbpfVersion::V3),
        text: MM_BYTECODE_START,
        input: MM_INPUT_START,
        frame: MM_STACK_START + 0x1000,
    },
];

impl Space {
    fn memory(self, program: &Program) -> Box<dyn EbpfMemory> {
        if self.dialect == EbpfDialect::Rfc9669 {
            let mut memory = FlatMemory::new(0x4_0000);
            memory.load(self.text as usize, &program.text);
            memory.load(self.input as usize, &program.input);
            return Box::new(memory);
        }
        let mut input = program.input.clone();
        input.resize(input.len().next_multiple_of(8).max(8), 0);
        Box::new(SbpfMemoryMapping::with_regions(vec![
            SbpfMemoryRegion::new_readonly(self.text, program.text.clone()),
            SbpfMemoryRegion::new_writable(MM_STACK_START, vec![0; STACK_BYTES]),
            SbpfMemoryRegion::new_writable(self.input, input),
        ]))
    }

    fn cpu(self) -> EbpfCpu {
        let mut cpu = EbpfCpu::new(EbpfConfig {
            dialect: self.dialect,
            ..EbpfConfig::default()
        });
        // The helper of the corpus.
        cpu.register_syscall(5, |registers, _| Ok(registers[1]));
        cpu
    }

    fn restart(self, cpu: &mut EbpfCpu, program: &Program) {
        cpu.regs.r = [0; 11];
        cpu.regs.r[1] = self.input;
        cpu.regs.r[2] = program.input.len() as u64;
        cpu.regs.r[10] = self.frame;
        cpu.regs.pc = self.text;
    }

    /// How often the interpreter executes each instruction, or None if the
    /// program is not one for this kind of memory.
    fn trace(self, program: &Program) -> Option<BTreeMap<u64, u64>> {
        let mut cpu = self.cpu();
        let mut memory = self.memory(program);
        let mut counts = BTreeMap::new();
        self.restart(&mut cpu, program);
        loop {
            *counts.entry(cpu.regs.pc).or_insert(0) += 1;
            match cpu.step(memory.as_mut()) {
                Ok(None) => {}
                Ok(Some(EbpfExit::Exit { r0 })) => {
                    let is_wanted = program.result.is_none_or(|result| result == r0);
                    return is_wanted.then_some(counts);
                }
                _ => return None,
            }
        }
    }
}

#[test]
#[ignore = "measurement"]
fn measure_lengths_of_programs() {
    let host = std::env::consts::ARCH;
    let dumps = std::env::var_os("RAX_JIT_DUMP").is_some();
    let repetitions = std::env::var("RAX_EBPF_REPETITIONS").ok();
    let repetitions = repetitions.and_then(|number| number.parse().ok());
    let repetitions = repetitions.unwrap_or(REPETITIONS);
    for program in programs() {
        for space in SPACES {
            let Some(counts) = space.trace(&program) else {
                continue;
            };
            let guest: u64 = counts.values().sum();
            let mut cpu = space.cpu();
            let mut memory = space.memory(&program);
            let mut jit = EbpfJit::new(EAGER);
            let mut run = |runs: u64| {
                let before = cpu.insn_count;
                for _ in 0..runs {
                    space.restart(&mut cpu, &program);
                    let exit = jit.run(&mut cpu, memory.as_mut());
                    assert!(matches!(exit, EbpfExit::Exit { .. }), "{exit:?}");
                }
                cpu.insn_count - before
            };
            run(1);
            let runs = (INSTRUCTIONS / guest).clamp(1, 20_000);
            let mut best = [f64::MAX; 2];
            for _ in 0..repetitions {
                let Some(before) = used() else {
                    println!("[lengths] the host does not count instructions");
                    return;
                };
                run(runs);
                let after = used().expect("the counter of the process");
                for (index, best) in best.iter_mut().enumerate() {
                    *best = best.min((after[index] - before[index]) as f64 / runs as f64);
                }
            }
            let stats = *jit.stats();
            let [instructions, cycles] = best;
            let mut line = format!(
                "[lengths] host={host} {} {}: {guest} instructions, {instructions:.1} of the \
                 host and {cycles:.1} cycles per run",
                space.name, program.name,
            );
            if stats.interpreted_instructions != 0 {
                let _ = write!(line, ", {} interpreted", stats.interpreted_instructions);
            }
            if dumps {
                let _ = write!(line, "; {} pieces;", stats.compilations);
                for (pc, count) in &counts {
                    let _ = write!(line, " {pc:x}*{count}");
                }
            }
            println!("{line}");
        }
    }
}
