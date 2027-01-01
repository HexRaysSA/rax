//! Compiled C programs on the vCPU, for their results and for their speed.
//!
//! Every round of the kernels fills 1 KiB with xorshift32 numbers, computes
//! bitwise CRC-32 checksums, a fixed-point matrix product and a heap sort.
//! The second program is a recursive function, and the third one adds to
//! counters with exclusive accesses and barriers. [`kernels`], [`fibonacci`]
//! and [`atomics`] compute the expected results. The fourth program counts its
//! supervisor calls in their handler. The last one adds to random elements of a
//! table with four pages, and [`histogram`] has its result.

use std::sync::Arc;
use std::time::{Duration, Instant};

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use rax_state::snapshot::{CortexMRegisters, CortexMSystemRegisters};

const FLASH: u32 = 0x0800_0000;
const RAM: u32 = 0x2000_0000;
const RESULT: u32 = RAM + 0x1000;
const STACK: u32 = RAM + 0x8000;

/// `start(work, rounds, result)`, which ends with WFI. Compiled with
/// `clang --target=thumbv7em-none-eabi -mcpu=cortex-m4 -mfloat-abi=soft -O2
/// -ffreestanding -fno-unroll-loops` from:
///
/// ```c
/// typedef unsigned int u32;
/// typedef unsigned char u8;
///
/// __attribute__((noinline)) static u32 crc32(const u8 *data, u32 size) {
///     u32 crc = ~0u;
///     for (u32 i = 0; i < size; i++) {
///         crc ^= data[i];
///         for (int bit = 0; bit < 8; bit++)
///             crc = (crc >> 1) ^ (0xEDB88320u & -(crc & 1));
///     }
///     return ~crc;
/// }
///
/// __attribute__((noinline)) static void sift(u32 *a, u32 root, u32 end) {
///     for (;;) {
///         u32 child = 2 * root + 1;
///         if (child >= end)
///             return;
///         if (child + 1 < end && a[child] < a[child + 1])
///             child++;
///         if (a[root] >= a[child])
///             return;
///         u32 t = a[root];
///         a[root] = a[child];
///         a[child] = t;
///         root = child;
///     }
/// }
///
/// __attribute__((noinline)) static void sort(u32 *a, u32 n) {
///     for (u32 i = n / 2; i-- > 0;)
///         sift(a, i, n);
///     for (u32 i = n - 1; i > 0; i--) {
///         u32 t = a[0];
///         a[0] = a[i];
///         a[i] = t;
///         sift(a, 0, i);
///     }
/// }
///
/// __attribute__((noinline)) static void multiply(int *r, const int *a,
///                                                const int *b, int n) {
///     for (int i = 0; i < n; i++)
///         for (int j = 0; j < n; j++) {
///             long long sum = 0;
///             for (int k = 0; k < n; k++)
///                 sum += (long long)a[i * n + k] * b[k * n + j];
///             r[i * n + j] = (int)(sum >> 16);
///         }
/// }
///
/// void start(u8 *work, u32 rounds, u32 *result) {
///     u32 state = 0x12345678;
///     u32 total = 0;
///     while (rounds--) {
///         u32 *words = (u32 *)work;
///         for (u32 i = 0; i < 256; i++) {
///             state ^= state << 13;
///             state ^= state >> 17;
///             state ^= state << 5;
///             words[i] = state;
///         }
///         total += crc32(work, 256);
///         multiply((int *)(work + 0x400), (int *)work, (int *)(work + 0x100), 8);
///         sort(words, 256);
///         total += crc32(work + 0x380, 256);
///     }
///     *result = total;
///     __asm__ volatile("wfi");
///     __builtin_unreachable();
/// }
/// ```
const KERNELS: [u16; 198] = [
    0x4690, 0xB389, 0xF245, 0x6478, 0x460D, 0x4606, 0xF500, 0x6980, 0xF500, 0x7A80, 0xF500, 0x7B60,
    0xF2C1, 0x2434, 0x2700, 0xBF00, 0x2000, 0xBF00, 0xEA84, 0x3144, 0xEA81, 0x4151, 0xEA81, 0x1441,
    0xF846, 0x4020, 0x3001, 0xF5B0, 0x7F80, 0xD1F3, 0x4630, 0x3D01, 0xF000, 0xF816, 0x4407, 0x4648,
    0x4631, 0x4652, 0xF000, 0xF82E, 0x4630, 0xF000, 0xF857, 0x4658, 0xF000, 0xF80A, 0x2D00, 0x4407,
    0xD1DE, 0xF8C8, 0x7000, 0xBF30, 0x2700, 0xF8C8, 0x7000, 0xBF30, 0xB510, 0xF248, 0x3E20, 0xF04F,
    0x31FF, 0xF04F, 0x0C00, 0xF6CE, 0x5EB8, 0xBF00, 0xF810, 0x200C, 0x4051, 0x2208, 0x460B, 0xEA8E,
    0x0151, 0x07DC, 0xBF08, 0x0859, 0x3A01, 0xD1F7, 0xF10C, 0x0C01, 0xF5BC, 0x7F80, 0xD1EE, 0x43C8,
    0xBD10, 0xBF00, 0xE92D, 0x43F0, 0xF04F, 0x0C00, 0xEB00, 0x1E4C, 0xF04F, 0x0800, 0x4691, 0xBF00,
    0x2500, 0x2600, 0x2700, 0xBF00, 0x594B, 0xF859, 0x4035, 0x3504, 0x2D20, 0xFBC4, 0x6703, 0xD1F7,
    0x0C35, 0xEA45, 0x4507, 0xF84E, 0x5028, 0xF108, 0x0801, 0xF1B8, 0x0F08, 0xF109, 0x0904, 0xD1E7,
    0xF10C, 0x0C01, 0xF1BC, 0x0F08, 0xF101, 0x0120, 0xBF08, 0xE8BD, 0x83F0, 0xE7D7, 0xB5B0, 0x4604,
    0x257F, 0xBF00, 0x4620, 0x4629, 0xF44F, 0x7280, 0xF000, 0xF812, 0x3D01, 0x1C68, 0xD1F6, 0x25FF,
    0xF854, 0x0025, 0x6821, 0x6020, 0xF844, 0x1025, 0x4620, 0x2100, 0x462A, 0xF000, 0xF803, 0x3D01,
    0xD1F2, 0xBDB0, 0xEA4F, 0x0C41, 0xF10C, 0x0301, 0x4293, 0xBF28, 0x4770, 0xB510, 0xF10C, 0x0C02,
    0x4594, 0xD206, 0xF850, 0xE023, 0xF850, 0x402C, 0x45A6, 0xBF38, 0x4663, 0x469E, 0xF850, 0xC021,
    0xF850, 0x3023, 0x459C, 0xD20A, 0xF840, 0x3021, 0xF840, 0xC02E, 0xEA4F, 0x0C4E, 0xF10C, 0x0301,
    0x4293, 0x4671, 0xD3E2, 0xE8BD, 0x4010, 0x4770,
];

/// Compiled with the same options from:
///
/// ```c
/// typedef unsigned int u32;
///
/// __attribute__((noinline)) static u32 fib(u32 n) {
///     return n < 2 ? n : fib(n - 1) + fib(n - 2);
/// }
///
/// void start(u32 *work, u32 n, u32 *result) {
///     *result = fib(n);
///     __asm__ volatile("wfi");
///     __builtin_unreachable();
/// }
/// ```
const FIBONACCI: [u16; 21] = [
    0x4608, 0x4614, 0xF000, 0xF802, 0x6020, 0xBF30, 0xB5B0, 0x4604, 0x2500, 0x2802, 0xD307, 0xBF00,
    0x1E60, 0xF7FF, 0xFFF7, 0x3C02, 0x2C01, 0x4405, 0xD8F8, 0x1960, 0xBDB0,
];

fn fibonacci(n: u32) -> u32 {
    (0..n)
        .fold((0u32, 1u32), |(a, b), _| (b, a.wrapping_add(b)))
        .0
}

/// Compiled with the same options from:
///
/// ```c
/// typedef unsigned int u32;
///
/// __attribute__((noinline)) static void add(u32 *counter, u32 value) {
///     __atomic_fetch_add(counter, value, __ATOMIC_SEQ_CST);
/// }
///
/// void start(u32 *work, u32 rounds, u32 *result) {
///     for (u32 i = 0; i < rounds; i++) {
///         add(&work[i % 4], i);
///         add(&work[4], 1);
///     }
///     *result = work[0] + work[1] + work[2] + work[3] + work[4];
///     __asm__ volatile("wfi");
///     __builtin_unreachable();
/// }
/// ```
const ATOMICS: [u16; 44] = [
    0x4690, 0x4605, 0xB191, 0x460E, 0xF105, 0x0710, 0x2400, 0xBF00, 0xF004, 0x0003, 0xEB05, 0x0080,
    0x4621, 0xF000, 0xF811, 0x4638, 0x2101, 0xF000, 0xF80D, 0x3401, 0x42A6, 0xD1F1, 0xE895, 0x008F,
    0x4408, 0x4410, 0x4418, 0x4438, 0xF8C8, 0x0000, 0xBF30, 0xBF00, 0xF3BF, 0x8F5F, 0xE850, 0x2F00,
    0x440A, 0xE840, 0x2300, 0x2B00, 0xD1F8, 0xF3BF, 0x8F5F, 0x4770,
];

fn atomics(rounds: u32) -> u32 {
    (0..rounds).fold(rounds, u32::wrapping_add)
}

/// The offset of the vector table in [`SUPERVISOR_CALLS`].
const VECTORS: u32 = 0x80;

/// Assembled with `llvm-mc -triple=thumbv7em-none-eabi` from:
///
/// ```asm
/// loop:
///     svc #0
///     subs r1, #1
///     bne loop
///     ldr r0, [r0]
///     str r0, [r2]
///     wfi
///     .balign 64
/// handler:
///     ldr r0, [sp]
///     ldr r3, [r0]
///     adds r3, #1
///     str r3, [r0]
///     bx lr
///     .balign 128
///     .word 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x08000041
/// ```
const SUPERVISOR_CALLS: [u16; 88] = [
    0xDF00, 0x3901, 0xD1FC, 0x6800, 0x6010, 0xBF30, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00,
    0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00,
    0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0x9800, 0x6803, 0x3301, 0x6003,
    0x4770, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00,
    0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00, 0xBF00,
    0xBF00, 0xBF00, 0xBF00, 0xBF00, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
    0x0000, 0x0000, 0x0041, 0x0800,
];

/// Compiled with the options of [`KERNELS`] from:
///
/// ```c
/// typedef unsigned int u32;
///
/// void start(u32 *work, u32 rounds, u32 *result) {
///     u32 *table = work + 0x800;
///     u32 state = 0x12345678;
///     u32 total = 0;
///     while (rounds--) {
///         state ^= state << 13;
///         state ^= state >> 17;
///         state ^= state << 5;
///         u32 *entry = &table[state >> 20];
///         total = (total << 1) + *entry;
///         *entry += rounds;
///     }
///     *result = total;
///     __asm__ volatile("wfi");
///     __builtin_unreachable();
/// }
/// ```
const HISTOGRAM: [u16; 33] = [
    0xB1E1, 0xF245, 0x6378, 0xF500, 0x5C00, 0x3901, 0xF2C1, 0x2334, 0x2000, 0xBF00, 0xEA83, 0x3343,
    0xEA83, 0x4353, 0xEA83, 0x1343, 0xEA4F, 0x5E13, 0xF85C, 0x402E, 0xEB04, 0x0040, 0x440C, 0x3901,
    0x1C4D, 0xF84C, 0x402E, 0xD1ED, 0x6010, 0xBF30, 0x2000, 0x6010, 0xBF30,
];

fn histogram(rounds: u32) -> u32 {
    let mut table = [0u32; 1 << 12];
    let mut state = 0x1234_5678u32;
    let mut total = 0u32;
    for left in (0..rounds).rev() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let entry = &mut table[(state >> 20) as usize];
        total = (total << 1).wrapping_add(*entry);
        *entry = entry.wrapping_add(left);
    }
    total
}

/// A program that takes a number in R1 and stores a word at [`RESULT`].
struct Program {
    name: &'static str,
    code: &'static [u16],
    expected: fn(u32) -> u32,
}

const PROGRAMS: [Program; 5] = [
    Program {
        name: "kernels",
        code: &KERNELS,
        expected: kernels,
    },
    Program {
        name: "fibonacci",
        code: &FIBONACCI,
        expected: fibonacci,
    },
    Program {
        name: "atomics",
        code: &ATOMICS,
        expected: atomics,
    },
    Program {
        name: "supervisor calls",
        code: &SUPERVISOR_CALLS,
        expected: |calls| calls,
    },
    Program {
        name: "histogram",
        code: &HISTOGRAM,
        expected: histogram,
    },
];

fn crc32(words: &[u32]) -> u32 {
    let mut crc = u32::MAX;
    for byte in words.iter().flat_map(|word| word.to_le_bytes()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn kernels(rounds: u32) -> u32 {
    let mut state = 0x1234_5678u32;
    let mut total = 0u32;
    for _ in 0..rounds {
        let mut words = [0u32; 256];
        for word in &mut words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *word = state;
        }
        total = total.wrapping_add(crc32(&words[..64]));
        let mut product = [0u32; 64];
        for (index, element) in product.iter_mut().enumerate() {
            let (row, column) = (index / 8, index % 8);
            let sum = (0..8).fold(0i64, |sum, k| {
                let a = i64::from(words[8 * row + k] as i32);
                let b = i64::from(words[64 + 8 * k + column] as i32);
                sum.wrapping_add(a * b)
            });
            *element = (sum >> 16) as u32;
        }
        words.sort_unstable();
        let mut last = [0u32; 64];
        last[..32].copy_from_slice(&words[224..]);
        last[32..].copy_from_slice(&product[..32]);
        total = total.wrapping_add(crc32(&last));
    }
    total
}

/// Runs `program`, checks its result, and returns the instructions it took and the
/// time.
fn run(program: &Program, number: u32, native: bool) -> (u64, Duration) {
    let (result, instructions, time) = execute(program, number, native);
    let expected = (program.expected)(number);
    assert_eq!(result, expected, "{}, native: {native}", program.name);
    (instructions, time)
}

/// Runs `program` and returns its result, the instructions it took and the time.
fn execute(program: &Program, number: u32, native: bool) -> (u32, u64, Duration) {
    let memory = Arc::new(
        GuestMemoryMmap::<()>::from_ranges(&[
            (GuestAddress(FLASH.into()), 0x1000),
            (GuestAddress(RAM.into()), 0x1_0000),
        ])
        .unwrap(),
    );
    let bytes: Vec<u8> = program
        .code
        .iter()
        .flat_map(|half| half.to_le_bytes())
        .collect();
    memory
        .write_slice(&bytes, GuestAddress(FLASH.into()))
        .unwrap();
    let mut vcpu = CortexMVcpu::new(0, memory.clone());
    if !native {
        disable_native_code(&mut vcpu);
    }
    let mut regs = CortexMRegisters::default();
    regs.r[..3].copy_from_slice(&[RAM, number, RESULT]);
    regs.msp = STACK;
    regs.pc = FLASH;
    let sregs = CortexMSystemRegisters {
        vtor: FLASH + VECTORS,
        ..Default::default()
    };
    vcpu.set_state(&CpuState::cortex_m(regs, sregs)).unwrap();
    let start = Instant::now();
    assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
    let time = start.elapsed();
    let result = memory.read_obj(GuestAddress(RESULT.into())).unwrap();
    (result, vcpu.instruction_count(), time)
}

fn disable_native_code(_vcpu: &mut CortexMVcpu) {
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    {
        _vcpu.cpu.jit = None;
    }
}

#[test]
fn compiled_programs_compute_the_expected_results() {
    for (program, number) in PROGRAMS.iter().zip([5, 17, 1000, 1000, 10_000]) {
        let (interpreted, _) = run(program, number, false);
        let (native, _) = run(program, number, true);
        assert_eq!(native, interpreted, "{}", program.name);
    }
}

/// Runs the program with the name in `RAX_CORTEX_M_PROGRAM` as native code, with the
/// argument in `RAX_CORTEX_M_NUMBER`, so that a profiler can count what it takes.
#[test]
#[ignore = "runs one program for a profiler"]
fn run_one_compiled_program() {
    let Ok(name) = std::env::var("RAX_CORTEX_M_PROGRAM") else {
        return;
    };
    let number = std::env::var("RAX_CORTEX_M_NUMBER");
    let number = number.ok().and_then(|number| number.parse().ok());
    let program = PROGRAMS.iter().find(|program| program.name == name);
    let program = program.expect("a program with this name");
    let (result, instructions, _) = execute(program, number.unwrap_or(1), true);
    println!("[profile] result {result:#x} instructions {instructions}");
}

/// Prints the speed of the interpreter and of native code. Needs a build with
/// optimization.
#[test]
#[ignore = "measures speed"]
fn measure_compiled_programs() {
    let numbers = [
        [100, 2_000],
        [22, 30],
        [20_000, 200_000],
        [100_000, 200_000],
        [200_000, 20_000_000],
    ];
    for (program, numbers) in PROGRAMS.iter().zip(numbers) {
        for (native, number) in [false, true].into_iter().zip(numbers) {
            let mut speeds: Vec<f64> = (0..5)
                .map(|_| {
                    let (instructions, time) = run(program, number, native);
                    instructions as f64 / time.as_secs_f64() / 1e6
                })
                .collect();
            speeds.sort_by(f64::total_cmp);
            println!(
                "[speed] guest=cortex-m host={} program={} native={native}: \
                 median {:.1} MIPS, {:.1} to {:.1}",
                std::env::consts::ARCH,
                program.name,
                speeds[2],
                speeds[0],
                speeds[4],
            );
        }
    }
}
