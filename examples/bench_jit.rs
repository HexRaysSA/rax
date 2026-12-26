//! Throughput benchmark for the AArch64 user-mode SMIR JIT.
//!
//! Runs small AArch64 kernels through `A64UserCpu` with native code enabled and
//! reports sustained MIPS (million guest instructions per second) next to the
//! interpreter's rate. `bench_loop` and `bench_mem` call `step()`, so they
//! measure the interpreter.
//!
//! Every kernel first runs once natively and once in the interpreter from the
//! same state. A register, memory, or instruction-count difference is an error.
//!
//! Usage: cargo run --release --no-default-features \
//!            --features user,guest-arm,smir-jit --example bench_jit -- \
//!            [milliseconds-per-sample] [kernel-name-substring]
//!   milliseconds-per-sample defaults to 50. Samples are timed, not counted,
//!   because kernels that call memory helpers can be 1000 times slower.
//!
//! `RAX_NO_JIT=1` disables native code globally, so both columns then show the
//! interpreter.

use std::process::ExitCode;
use std::time::{Duration, Instant};

use rax::isa::arm::common::cpu::ArmCpu;
use rax::user::cpu::aarch64::{A64Exit, A64UserCpu};
use rax::user::mm::{AddressSpace, Mapping, PAGE_SIZE, Perms, SpaceConfig};

const CODE: u64 = 0x1_0000;
const SRC1: u64 = 0x10_0000;
const SRC2: u64 = 0x20_0000;
const DST: u64 = 0x30_0000;
const STACK: u64 = 0x40_0000;
/// Bytes in each source and destination buffer.
const BUFFER: u64 = 16 * 1024;
const SAMPLES: usize = 9;
const DEFAULT_MILLISECONDS: u64 = 50;

/// `mov x1, x10; mov x2, x11; mov x3, x12; mov x4, x13`.
const OUTER_HEAD: [u32; 4] = [0xaa0a_03e1, 0xaa0b_03e2, 0xaa0c_03e3, 0xaa0d_03e4];
const SUBS_X4_1: u32 = 0xf100_0484;
const SUBS_X9_1: u32 = 0xf100_0529;
const SVC_0: u32 = 0xd400_0001;
/// `add x5, x5, #1; ret`, the function at the address in `x14`.
const CALLEE: [u32; 2] = [0x9100_04a5, 0xd65f_03c0];
const CALLEE_ADDRESS: u64 = CODE + 0x800;

/// How a kernel's inner loop ends.
#[derive(Clone, Copy)]
enum LoopEnd {
    /// `subs x4, x4, #1; b.ne inner`.
    Count,
    /// `cbz x5, inner`: runs until the body finds a zero byte.
    ZeroX5,
}

/// One inner loop. `x1` and `x2` start at the sources, `x3` at the destination,
/// and `x4` at the number of iterations that covers the buffer.
struct Kernel {
    name: &'static str,
    description: &'static str,
    body: &'static [u32],
    end: LoopEnd,
    /// Bytes of `x1` consumed by one iteration.
    stride: u64,
}

const KERNELS: &[Kernel] = &[
    Kernel {
        name: "scalar",
        description: "LDR X / ADD / STR X",
        body: &[
            0xf840_8425, // ldr x5, [x1], #8
            0x9100_04a5, // add x5, x5, #1
            0xf800_8465, // str x5, [x3], #8
        ],
        end: LoopEnd::Count,
        stride: 8,
    },
    Kernel {
        name: "neon-add",
        description: "2x LDR Q / ADD 4S / STR Q",
        body: &[
            0x3cc1_0420, // ldr q0, [x1], #16
            0x3cc1_0441, // ldr q1, [x2], #16
            0x4ea1_8400, // add v0.4s, v0.4s, v1.4s
            0x3c81_0460, // str q0, [x3], #16
        ],
        end: LoopEnd::Count,
        stride: 16,
    },
    Kernel {
        name: "copy-ldp-x",
        description: "LDP X / STP X",
        body: &[
            0xa8c1_1825, // ldp x5, x6, [x1], #16
            0xa881_1865, // stp x5, x6, [x3], #16
        ],
        end: LoopEnd::Count,
        stride: 16,
    },
    Kernel {
        name: "copy-ldp-q",
        description: "LDP Q / STP Q",
        body: &[
            0xacc1_0420, // ldp q0, q1, [x1], #32
            0xac81_0460, // stp q0, q1, [x3], #32
        ],
        end: LoopEnd::Count,
        stride: 32,
    },
    Kernel {
        name: "strlen",
        description: "LDR Q / CMEQ / UMAXP / FMOV",
        body: &[
            0x3cc1_0420, // ldr q0, [x1], #16
            0x4e20_9801, // cmeq v1.16b, v0.16b, #0
            0x6e21_a421, // umaxp v1.16b, v1.16b, v1.16b
            0x9e66_0025, // fmov x5, d1
        ],
        end: LoopEnd::ZeroX5,
        stride: 16,
    },
    Kernel {
        name: "narrow-wide",
        description: "two 8-byte V writes, then STR Q",
        body: &[
            0xf840_8425, // ldr x5, [x1], #8
            0x4e08_1ca0, // mov v0.d[0], x5
            0x4e18_1ca0, // mov v0.d[1], x5
            0x3c81_0460, // str q0, [x3], #16
        ],
        end: LoopEnd::Count,
        // The destination advances 16 bytes, so half the source is read.
        stride: 16,
    },
    Kernel {
        name: "min-csel",
        description: "2x LDR X / CMP / CSEL / STR X",
        body: &[
            0xf840_8425, // ldr x5, [x1], #8
            0xf840_8446, // ldr x6, [x2], #8
            0xeb06_00bf, // cmp x5, x6
            0x9a86_30a5, // csel x5, x5, x6, lo
            0xf800_8465, // str x5, [x3], #8
        ],
        end: LoopEnd::Count,
        stride: 8,
    },
    Kernel {
        name: "fp-axpy",
        description: "2x LDR D / FMUL / FADD / STR D",
        body: &[
            0xfc40_8420, // ldr d0, [x1], #8
            0xfc40_8441, // ldr d1, [x2], #8
            0x1e62_0800, // fmul d0, d0, d2
            0x1e61_2800, // fadd d0, d0, d1
            0xfc00_8460, // str d0, [x3], #8
        ],
        end: LoopEnd::Count,
        stride: 8,
    },
    Kernel {
        name: "atomic-add",
        description: "LDR X / LDADD",
        body: &[
            0xf840_8425, // ldr x5, [x1], #8
            0xf825_0066, // ldadd x5, x6, [x3]
        ],
        end: LoopEnd::Count,
        stride: 8,
    },
    Kernel {
        name: "exclusive-add",
        description: "LDXR / ADD / STXR",
        body: &[
            0xc85f_7c66, // ldxr x6, [x3]
            0x9100_04c6, // add x6, x6, #1
            0xc807_7c66, // stxr w7, x6, [x3]
        ],
        end: LoopEnd::Count,
        stride: 8,
    },
    Kernel {
        name: "call-return",
        description: "LDR X / BLR / ADD / RET / STR X",
        body: &[
            0xf840_8425, // ldr x5, [x1], #8
            0xd63f_01c0, // blr x14, which adds 1 to x5
            0xf800_8465, // str x5, [x3], #8
        ],
        end: LoopEnd::Count,
        stride: 8,
    },
];

impl Kernel {
    fn iterations(&self) -> u64 {
        BUFFER / self.stride
    }

    fn program(&self) -> Vec<u32> {
        let mut words = OUTER_HEAD.to_vec();
        let inner = words.len();
        words.extend_from_slice(self.body);
        match self.end {
            LoopEnd::Count => {
                words.push(SUBS_X4_1);
                words.push(branch_not_equal(words.len(), inner));
            }
            LoopEnd::ZeroX5 => words.push(compare_branch_zero_x5(words.len(), inner)),
        }
        words.push(SUBS_X9_1);
        words.push(branch_not_equal(words.len(), 0));
        words.push(SVC_0);
        words
    }
}

/// The 19-bit word displacement from instruction `from` to `to`.
fn displacement19(from: usize, to: usize) -> u32 {
    let words = to as i32 - from as i32;
    (words as u32) & 0x7_ffff
}

/// `b.ne`.
fn branch_not_equal(from: usize, to: usize) -> u32 {
    0x5400_0001 | (displacement19(from, to) << 5)
}

/// `cbz x5`.
fn compare_branch_zero_x5(from: usize, to: usize) -> u32 {
    0xb400_0005 | (displacement19(from, to) << 5)
}

/// Registers and destination memory after a run.
#[derive(PartialEq, Eq)]
struct Outcome {
    x: Vec<u64>,
    sp: u64,
    v: Vec<u128>,
    destination: Vec<u8>,
    retired: u64,
}

struct Guest {
    space: AddressSpace,
    cpu: A64UserCpu,
}

impl Guest {
    fn new(kernel: &Kernel) -> Result<Self, String> {
        let space = AddressSpace::new(SpaceConfig {
            va_limit: 1 << 32,
            arena_bytes: 1024 * PAGE_SIZE,
            reserved_phys: Vec::new(),
        })
        .map_err(|error| format!("address space: {error:?}"))?;
        let map = |start: u64, length: u64, perms: Perms| {
            space
                .map(start, length, Mapping::anonymous(perms))
                .map_err(|error| format!("map {start:#x}: {error:?}"))
        };
        map(CODE, PAGE_SIZE, Perms::READ | Perms::EXEC)?;
        for buffer in [SRC1, SRC2, DST] {
            map(buffer, BUFFER, Perms::READ | Perms::WRITE)?;
        }
        map(STACK - PAGE_SIZE, PAGE_SIZE, Perms::READ | Perms::WRITE)?;

        let write = |address: u64, bytes: &[u8]| {
            space
                .write_raw(address, bytes)
                .map_err(|error| format!("write {address:#x}: {error:?}"))
        };
        let bytes =
            |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        write(CODE, &bytes(&kernel.program()))?;
        write(CALLEE_ADDRESS, &bytes(&CALLEE))?;
        // Every byte is nonzero except the last, which ends the `strlen` scan.
        let mut source: Vec<u8> = (0..BUFFER).map(|index| (index % 251) as u8 + 1).collect();
        source[BUFFER as usize - 1] = 0;
        write(SRC1, &source)?;
        source.reverse();
        write(SRC2, &source)?;

        let mut cpu = A64UserCpu::new(&space);
        cpu.set_sp(STACK);
        Ok(Guest { space, cpu })
    }

    /// Runs `passes` passes and returns the retired instruction count.
    fn run(&mut self, kernel: &Kernel, passes: u64, native: bool) -> Result<u64, String> {
        let core = self.cpu.core_mut();
        core.set_pc(CODE);
        core.set_x(9, passes);
        core.set_x(10, SRC1);
        core.set_x(11, SRC2);
        core.set_x(12, DST);
        core.set_x(13, kernel.iterations());
        core.set_x(14, CALLEE_ADDRESS);
        let before = self.cpu.core().instruction_count();
        match self.cpu.run_linux(u64::MAX, native) {
            A64Exit::Svc { imm: 0, .. } => {}
            other => return Err(format!("{}: unexpected exit {other:?}", kernel.name)),
        }
        Ok(self.cpu.core().instruction_count().wrapping_sub(before))
    }

    fn outcome(&self, retired: u64) -> Result<Outcome, String> {
        let core = self.cpu.core();
        let mut destination = vec![0; BUFFER as usize];
        self.space
            .read_raw(DST, &mut destination)
            .map_err(|error| format!("read {DST:#x}: {error:?}"))?;
        Ok(Outcome {
            x: (0..31).map(|index| core.get_x(index)).collect(),
            sp: self.cpu.sp(),
            v: (0..32).map(|index| core.get_simd(index)).collect(),
            destination,
            retired,
        })
    }
}

/// Runs the same passes natively and interpreted and compares the results.
fn check(kernel: &Kernel) -> Result<(), String> {
    const PASSES: u64 = 3;
    let mut outcomes = Vec::with_capacity(2);
    for native in [true, false] {
        let mut guest = Guest::new(kernel)?;
        let retired = guest.run(kernel, PASSES, native)?;
        outcomes.push(guest.outcome(retired)?);
    }
    if outcomes[0] != outcomes[1] {
        return Err(format!(
            "{}: native and interpreted results differ",
            kernel.name
        ));
    }
    Ok(())
}

/// Median, slowest, and fastest rate over the samples, in MIPS.
struct Rate {
    median: f64,
    slowest: f64,
    fastest: f64,
}

/// Finds how many passes take about `sample`, doubling from one pass. The
/// doubling also compiles the loop and populates its pages.
fn calibrate(
    kernel: &Kernel,
    guest: &mut Guest,
    sample: Duration,
    native: bool,
) -> Result<u64, String> {
    let mut passes = 1;
    loop {
        let start = Instant::now();
        guest.run(kernel, passes, native)?;
        let elapsed = start.elapsed();
        if elapsed * 4 >= sample {
            let scale = sample.as_secs_f64() / elapsed.as_secs_f64();
            return Ok(((passes as f64 * scale) as u64).max(1));
        }
        passes *= 2;
    }
}

fn measure(kernel: &Kernel, sample: Duration, native: bool) -> Result<Rate, String> {
    let mut guest = Guest::new(kernel)?;
    let passes = calibrate(kernel, &mut guest, sample, native)?;
    let mut rates = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let retired = guest.run(kernel, passes, native)?;
        rates.push(retired as f64 / start.elapsed().as_secs_f64() / 1.0e6);
    }
    rates.sort_by(f64::total_cmp);
    Ok(Rate {
        median: rates[SAMPLES / 2],
        slowest: rates[0],
        fastest: rates[SAMPLES - 1],
    })
}

fn run() -> Result<(), String> {
    let mut arguments = std::env::args().skip(1);
    let milliseconds = match arguments.next() {
        Some(text) => text
            .parse::<u64>()
            .ok()
            .filter(|&value| value > 0)
            .ok_or_else(|| format!("milliseconds-per-sample {text:?} is not a positive integer"))?,
        None => DEFAULT_MILLISECONDS,
    };
    let sample = Duration::from_millis(milliseconds);
    let filter = arguments.next().unwrap_or_default();
    let selected: Vec<&Kernel> = KERNELS
        .iter()
        .filter(|kernel| kernel.name.contains(&filter))
        .collect();
    if selected.is_empty() {
        return Err(format!("no kernel name contains {filter:?}"));
    }

    println!("MIPS, median of {SAMPLES} samples of about {milliseconds} ms, warm code cache");
    println!(
        "{:<12} {:>10} {:>10} {:>21} {:>8}  {}",
        "kernel", "interp", "native", "[slowest, fastest]", "ratio", "loop body"
    );
    for kernel in selected {
        check(kernel)?;
        let interpreted = measure(kernel, sample, false)?;
        let native = measure(kernel, sample, true)?;
        println!(
            "{:<12} {:>10.1} {:>10.1} {:>21} {:>7.1}x  {}",
            kernel.name,
            interpreted.median,
            native.median,
            format!("[{:.1}, {:.1}]", native.slowest, native.fastest),
            native.median / interpreted.median,
            kernel.description
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("[bench] {error}");
            ExitCode::FAILURE
        }
    }
}
