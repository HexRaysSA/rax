//! EVEX instructions that native code runs in 128-bit and 256-bit pieces. A host
//! with AVX-512 executes those without a memory operand itself.

use super::super::profile::InsnClass;
use super::census::LEAD;
use super::census::differential::{
    Random, Reference, accept_host_exceptions, check_behind, check_from, differences, host_deviates,
};
use super::census::encodings::{Map, generate};
use super::census::machine::{Direct, Machine, Mode};
use super::host::{HostLevel, REDUCED};
use super::random_operands::{host_name, on_level, setting};
use std::collections::{BTreeMap, BTreeSet};
use vm_memory::Bytes;

/// Hosts for which native code is compiled: this one, and one without AVX or,
/// with AArch64, without the extensions of Armv8.0.
const LEVELS: [Option<HostLevel>; 2] = [None, Some(REDUCED)];

/// Run `body` with native code for each of the [`LEVELS`].
pub(super) fn on_every_level(body: impl Fn()) {
    for level in LEVELS {
        println!("[split-blocks] host={}", host_name(level));
        on_level(level, &body);
    }
}

const THREADS: usize = 4;
/// Variants of every encoding with other registers, masks and addresses.
const VARIANTS: u64 = 1;
const SEED: u64 = 0x5B11_7B10;

/// Seed of all operands. `RAX_SPLIT_SEED` replaces the default.
fn base_seed() -> u64 {
    static VALUE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| setting("RAX_SPLIT_SEED", SEED))
}

const F32_EDGES: [u32; 20] = [
    0,
    0x8000_0000,
    0x3F80_0000,
    0xBF80_0000,
    0x7F80_0000,
    0xFF80_0000,
    0x7FC0_0000,
    0xFFC1_2345,
    0x7F80_0001,
    0xFFA0_0000,
    0x0000_0001,
    0x807F_FFFF,
    0x0080_0000,
    0x7F7F_FFFF,
    0x4F00_0000,
    0xCF00_0000,
    0x4EFF_FFFF,
    0x5F00_0000,
    0x3F00_0000,
    0x4020_0000,
];

const F64_EDGES: [u64; 20] = [
    0,
    0x8000_0000_0000_0000,
    0x3FF0_0000_0000_0000,
    0xBFF0_0000_0000_0000,
    0x7FF0_0000_0000_0000,
    0xFFF0_0000_0000_0000,
    0x7FF8_0000_0000_0000,
    0xFFF8_0000_0001_2345,
    0x7FF0_0000_0000_0001,
    0xFFF4_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x800F_FFFF_FFFF_FFFF,
    0x0010_0000_0000_0000,
    0x7FEF_FFFF_FFFF_FFFF,
    0x41E0_0000_0000_0000,
    0xC1E0_0000_0020_0000,
    0x41DF_FFFF_FFE0_0000,
    0x43E0_0000_0000_0000,
    0x47EF_FFFF_F000_0000,
    0x3FE0_0000_0000_0000,
];

const F16_EDGES: [u16; 32] = [
    0, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00, 0xFE12, 0x7C01, 0xFD00, 0x0001, 0x8001,
    0x03FF, 0x83FF, 0x0400, 0x8400, 0x7BFF, 0xFBFF, 0x3800, 0xB800, 0x4100, 0xC100, 0x3BFF, 0x3C01,
    0x5BFF, 0x5C00, 0xDC00, 0x77FF, 0x7800, 0xF800, 0x0200, 0x1400,
];

/// Fill the vector and mask registers and the operand memory. One state in
/// four has integer boundaries, the others have floating-point boundaries.
pub(super) fn randomize(machine: &mut Machine, seed: u64) {
    let mut random = Random(seed ^ base_seed());
    match random.next() & 3 {
        0 => fill(machine, random, Random::operand),
        1 => fill(machine, random, |random| {
            F64_EDGES[random.next() as usize % F64_EDGES.len()]
        }),
        2 => fill(machine, random, |random| {
            let choice = random.next();
            let low = F32_EDGES[(choice & 0xFFFF) as usize % F32_EDGES.len()];
            let high = F32_EDGES[(choice >> 32) as usize % F32_EDGES.len()];
            u64::from(low) | (u64::from(high) << 32)
        }),
        // Normal numbers of moderate size.
        _ => fill(machine, random, |random| {
            (random.next() & 0x807F_FFFF_807F_FFFF) | 0x3F80_0000_4000_0000
        }),
    }
}

/// As [`randomize`], with FP16 boundaries, FP16 numbers of similar size or
/// arbitrary words. One state in two has another rounding mode, and one in four
/// has DAZ and FTZ.
fn randomize_half_precision(machine: &mut Machine, seed: u64) {
    let mut random = Random(seed ^ base_seed());
    let choice = random.next();
    if choice & 4 != 0 {
        machine.cpu.mxcsr = (machine.cpu.mxcsr & !0x6000) | (choice >> 3 & 3) as u32 * 0x2000;
    }
    if choice & 0x60 == 0 {
        // Denormals are zeros, and tiny results are flushed to zero.
        machine.cpu.mxcsr |= 0x8040;
    }
    match choice & 3 {
        0 => fill(machine, random, Random::next),
        1 => fill(machine, random, |random| {
            (random.next() & 0x8FFF_8FFF_8FFF_8FFF) | 0x3000_3000_3000_3000
        }),
        _ => fill(machine, random, |random| {
            let choice = random.next().to_le_bytes();
            let words = [0, 2, 4, 6].map(|index| {
                let edge = F16_EDGES[usize::from(choice[index]) % F16_EDGES.len()];
                // Some neighbors of the boundaries.
                edge ^ u16::from(choice[index + 1] & 7 == 0)
            });
            let mut lane = 0;
            for word in words {
                lane = lane << 16 | u64::from(word);
            }
            lane
        }),
    }
}

/// Fill the vector registers and the operand memory from `lane`, and the mask
/// registers with random bits.
fn fill(machine: &mut Machine, mut random: Random, value: fn(&mut Random) -> u64) {
    let mut lane = || value(&mut random);
    let regs = &mut machine.cpu.regs;
    for index in 0..16 {
        regs.xmm[index] = std::array::from_fn(|_| lane());
        regs.ymm_high[index] = std::array::from_fn(|_| lane());
        regs.zmm_high[index] = std::array::from_fn(|_| lane());
        regs.zmm_ext[index] = std::array::from_fn(|_| lane());
    }
    let data: Vec<u8> = (0..0x140).flat_map(|_| lane().to_le_bytes()).collect();
    let start = machine.mode.data();
    machine
        .memory
        .write_slice(&data, vm_memory::GuestAddress(start))
        .unwrap();
    for index in 0..8 {
        machine.cpu.regs.k[index] = random.next() & random.next().rotate_left(7);
    }
}

/// `encoding` with other registers, another opmask and another displacement.
fn variant(mode: Mode, encoding: &[u8], random: &mut Random) -> Vec<u8> {
    let mut insn = encoding.to_vec();
    let choice = random.next();
    if mode == Mode::Long {
        // R, X, B and R' extend the registers.
        insn[1] ^= (choice as u8) & 0xF0;
        insn[3] ^= ((choice >> 8) as u8) & 0x08;
    }
    let sources = if mode == Mode::Long { 0x78 } else { 0x38 };
    if choice >> 16 & 3 != 0 {
        insn[2] ^= ((choice >> 24) as u8) & sources;
    }
    if insn[3] & 7 != 0 {
        insn[3] = (insn[3] & !7) | (((choice >> 32) as u8) % 7 + 1);
    }
    let modrm = insn[5];
    if modrm >> 6 == 3 {
        insn[5] = 0xC0 | ((choice >> 40) as u8 & 0x3F);
    } else {
        // [rbx + disp8 * N]; B and X stay clear for the base register.
        insn[1] |= 0x60;
        insn[5] = 0x43 | ((choice >> 40) as u8 & 0x38);
        insn.insert(6, (choice >> 48) as u8 & 7);
    }
    insn
}

/// Encodings to compare, and the states to run them from.
#[derive(Clone, Copy)]
struct Sweep {
    mode: Mode,
    /// Code in front of the instruction.
    lead: &'static [u8],
    selects: fn(&[u8]) -> bool,
    variants: u64,
    adjust: fn(&mut Machine, u64),
}

/// UCOMISS of XMM0 with XMM1 up to XMM14 with XMM15. The native code of an
/// instruction behind them finds a guest value in every register of the host.
const EVERY_REGISTER: [u8; 28] = [
    0x0F, 0x2E, 0xC1, 0x0F, 0x2E, 0xD3, 0x0F, 0x2E, 0xE5, 0x0F, 0x2E, 0xF7, 0x45, 0x0F, 0x2E, 0xC1,
    0x45, 0x0F, 0x2E, 0xD3, 0x45, 0x0F, 0x2E, 0xE5, 0x45, 0x0F, 0x2E, 0xF7,
];

fn sweep(mode: Mode, lead: &'static [u8]) {
    run_sweep(Sweep {
        mode,
        lead,
        selects: |_| true,
        variants: VARIANTS,
        adjust: randomize,
    });
}

fn run_sweep(sweep: Sweep) {
    for level in LEVELS {
        run_sweep_on(level, sweep);
    }
}

fn run_sweep_on(level: Option<HostLevel>, sweep: Sweep) {
    let mode = sweep.mode;
    let encodings: BTreeSet<Vec<u8>> = generate(Map::Evex, mode).into_iter().collect();
    let encodings: Vec<_> = encodings
        .into_iter()
        .filter(|encoding| (sweep.selects)(encoding))
        .collect();
    let mut failures: BTreeMap<String, String> = BTreeMap::new();
    let mut compared = 0;
    std::thread::scope(|scope| {
        let workers: Vec<_> = encodings
            .chunks(encodings.len().div_ceil(THREADS))
            .map(|chunk| scope.spawn(move || on_level(level, || sweep_chunk(sweep, chunk))))
            .collect();
        for worker in workers {
            let (found, count) = worker.join().unwrap();
            compared += count;
            failures.extend(found);
        }
    });
    println!(
        "[split-blocks] {} host={} seed={} compared={compared} failing groups={}",
        mode.name(),
        host_name(level),
        base_seed(),
        failures.len()
    );
    for (group, example) in &failures {
        println!("{} differs {group}: {example}", mode.name());
    }
    assert!(failures.is_empty());
    assert!(compared > 1000);
}

fn sweep_chunk(sweep: Sweep, chunk: &[Vec<u8>]) -> (BTreeMap<String, String>, usize) {
    let mode = sweep.mode;
    let mut scout = Machine::new(mode);
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    let mut failures = BTreeMap::new();
    let mut compared = 0;
    for encoding in chunk {
        // Vector indices and encodings without an implementation are left out.
        if encoding[5] & 0xC7 == 0x04 || !matches!(scout.step(encoding), Direct::Retired(_)) {
            continue;
        }
        let bytes = u64::from_le_bytes(encoding[..8].try_into().unwrap());
        let mut random = Random(bytes ^ base_seed());
        for number in 0..sweep.variants {
            let mut insn = variant(mode, encoding, &mut random);
            let Direct::Retired(length) = scout.step(&insn) else {
                continue;
            };
            if insn[1] & 7 == 3 && number != 0 {
                // Another immediate operand. VRANGE reserves its upper half.
                let bits = if matches!(insn[4], 0x50 | 0x51) {
                    0x0F
                } else {
                    0xFF
                };
                insn[length as usize - 1] = random.next() as u8 & bits;
                if scout.step(&insn) != Direct::Retired(length) {
                    continue;
                }
            }
            let insn = &insn[..length as usize];
            let adjust = |machine: &mut Machine, state: u64| {
                (sweep.adjust)(machine, state ^ number << 40);
            };
            let reference = Reference::Interpreter;
            let Some(found) = check_behind(
                &mut native,
                &mut direct,
                sweep.lead,
                insn,
                &adjust,
                reference,
            ) else {
                continue;
            };
            compared += 1;
            if let Some(first) = found.first() {
                let group = format!("{:02x?}", &insn[..5]);
                failures
                    .entry(group)
                    .or_insert_with(|| format!("{insn:02x?} ({}) {first}", found.len()));
            }
        }
    }
    (failures, compared)
}

#[test]
fn mode64_registers_masks_and_aliases_match_the_interpreter() {
    sweep(Mode::Long, LEAD);
}

#[test]
fn mode32_registers_masks_and_aliases_match_the_interpreter() {
    sweep(Mode::Protected32, LEAD);
}

#[test]
fn registers_that_other_instructions_use_keep_their_values() {
    sweep(Mode::Long, &EVERY_REGISTER);
}

#[test]
fn half_precision_boundaries_match_the_interpreter() {
    run_sweep(Sweep {
        mode: Mode::Long,
        lead: LEAD,
        // Maps 5 and 6, and the FP16 forms of map 3.
        selects: |insn| match insn[1] & 7 {
            5 | 6 => true,
            3 => insn[2] & 3 != 1,
            _ => false,
        },
        variants: 6,
        adjust: randomize_half_precision,
    });
}

/// As [`randomize`], with integers and floating-point numbers around the limits
/// of the integer types, in every rounding mode.
fn randomize_near_limits(machine: &mut Machine, seed: u64) {
    let mut random = Random(seed ^ base_seed());
    let choice = random.next();
    machine.cpu.mxcsr = (machine.cpu.mxcsr & !0x6000) | (choice >> 3 & 3) as u32 * 0x2000;
    if choice & 0x60 == 0 {
        machine.cpu.mxcsr |= 0x8040;
    }
    /// A power of two or a small number, with a change in the last places.
    fn near_limit(random: &mut Random) -> f64 {
        let choice = random.next();
        let exponent = [0, 7, 8, 15, 16, 31, 32, 63, 64, 1, 10, 52, 53, 24, 23, 11];
        let limit = 2f64.powi(exponent[(choice & 15) as usize]);
        let distance = [0.0, 0.5, 1.0, 0.25, 0.75, 1.5, 0.499, 0.501][(choice >> 4 & 7) as usize];
        let magnitude = if choice & 0x80 == 0 {
            limit - distance
        } else {
            limit + distance
        };
        if choice & 0x100 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }
    match choice & 7 {
        0 | 1 => fill(machine, random, |random| {
            [near_limit(random), near_limit(random)]
                .map(|value| u64::from((value as f32).to_bits()))
                .into_iter()
                .fold(0, |lane, bits| lane << 32 | bits)
        }),
        2 | 3 => fill(machine, random, |random| near_limit(random).to_bits()),
        4 => fill(machine, random, |random| near_limit(random) as i64 as u64),
        5 => fill(machine, random, |random| near_limit(random) as u64),
        6 => fill(machine, random, |random| {
            let [low, high] = [near_limit(random), near_limit(random)];
            u64::from(low as i32 as u32) | u64::from(high as u32) << 32
        }),
        _ => randomize(machine, seed.rotate_left(17)),
    }
}

#[test]
fn conversions_near_integer_limits_match_the_interpreter() {
    run_sweep(Sweep {
        mode: Mode::Long,
        lead: LEAD,
        selects: |insn| match (insn[1] & 7, insn[4]) {
            (1, 0x78..=0x7B | 0xE6 | 0x5B | 0x5A) => true,
            (5, 0x5A | 0x5B | 0x1D | 0x68..=0x6D | 0x78..=0x7D | 0x2A | 0x2C | 0x2D) => true,
            (6, 0x13) => true,
            _ => false,
        },
        variants: 8,
        adjust: randomize_near_limits,
    });
}

/// Numbers of one format for the functions of exponents and significands, with
/// every rounding mode, and with DAZ and FTZ independent of each other.
fn randomize_special(machine: &mut Machine, seed: u64) {
    let mut random = Random(seed ^ base_seed());
    let choice = random.next();
    machine.cpu.mxcsr &= !0xE040;
    machine.cpu.mxcsr |= (choice >> 3 & 3) as u32 * 0x2000;
    machine.cpu.mxcsr |= if choice & 0x60 == 0 { 0x40 } else { 0 };
    machine.cpu.mxcsr |= if choice & 0x180 == 0 { 0x8000 } else { 0 };
    /// A boundary, a number with a small exponent of either sign, an integer or
    /// half of one, a tiny number, or arbitrary bits.
    fn number(random: &mut Random, fraction: u32, exponents: u32, edges: &[u64]) -> u64 {
        let choice = random.next();
        let bits = random.next();
        let width = 1 + exponents + fraction;
        let sign = (choice >> 8 & 1) << (width - 1);
        let digits = match choice >> 9 & 3 {
            0 => 0,
            1 => 1 << (fraction - 1),
            _ => bits & ((1 << fraction) - 1),
        };
        let bias = (1u64 << (exponents - 1)) - 1;
        let small = (choice >> 16 & 15) + bias - 7;
        match choice & 7 {
            0 | 1 => edges[(choice >> 24) as usize % edges.len()],
            2 | 3 => sign | small << fraction | digits,
            4 => {
                // A multiple of 1/2 with a magnitude below 2^k.
                let count = (choice >> 16 & 7) as u32;
                let kept = !0 << (fraction - count.min(fraction));
                sign | (bias + u64::from(count)) << fraction | digits & kept
            }
            5 => sign | (choice >> 16 & 3) << fraction | digits,
            6 => bits & (u64::MAX >> (64 - width)),
            _ => sign | (bias + (choice >> 16) % (bias + 1)) << fraction | digits,
        }
    }
    match choice & 7 {
        0..=2 => fill(machine, random, |random| {
            let edges = F16_EDGES.map(u64::from);
            (0..4).fold(0, |lane, _| lane << 16 | number(random, 10, 5, &edges))
        }),
        3 | 4 => fill(machine, random, |random| {
            let edges = F32_EDGES.map(u64::from);
            (0..2).fold(0, |lane, _| lane << 32 | number(random, 23, 8, &edges))
        }),
        _ => fill(machine, random, |random| number(random, 52, 11, &F64_EDGES)),
    }
}

/// Extreme and equal elements for sums of products, and arbitrary bits.
fn randomize_products(machine: &mut Machine, seed: u64) {
    /// Lane from four words of `values`.
    fn words(random: &mut Random, values: &[u16]) -> u64 {
        let choice = random.next().to_le_bytes();
        (0..4).fold(0, |lane, index| {
            lane << 16 | u64::from(values[usize::from(choice[index]) % values.len()])
        })
    }
    let mut random = Random(seed ^ base_seed());
    match random.next() & 7 {
        // Most sums exceed 32 bits.
        0 | 1 => fill(machine, random, |random| {
            words(random, &[0x8000, 0x7FFF, 0xFFFF, 0x8000, 0x8080, 0x7F7F])
        }),
        // Accumulators near the limits, and small products.
        2 => fill(machine, random, |random| {
            words(random, &[0x7FFF, 0xFFFF, 0x8000, 0x0000, 0x0001, 0x00FF])
        }),
        // Equal elements.
        3 => fill(machine, random, |random| {
            let choice = random.next();
            (choice & 3) << 32 | choice >> 8 & 3
        }),
        4 | 5 => fill(machine, random, Random::next),
        _ => randomize(machine, seed.rotate_left(23)),
    }
}

/// Dot products, 52-bit products, sums of absolute differences, bit matrices,
/// ciphers, conflicts, compression, and moves of single words.
#[test]
fn products_and_bit_operations_match_the_interpreter() {
    run_sweep(Sweep {
        mode: Mode::Long,
        lead: LEAD,
        selects: |insn| match (insn[1] & 7, insn[4]) {
            (2, 0x50..=0x53 | 0xD2 | 0xD3 | 0xB4 | 0xB5) => true,
            (2, 0x72) => insn[2] & 3 >= 2,
            // VP2INTERSECTD and VP2INTERSECTQ.
            (2, 0x68) => insn[2] & 3 == 3,
            (2, 0x83 | 0x8F | 0xC4 | 0xCF | 0xDC..=0xDF) => true,
            (2, 0x62 | 0x63 | 0x88..=0x8B) => true,
            (3, 0x42 | 0x44 | 0xCE | 0xCF) => true,
            (1, 0xE6) => insn[2] & 3 == 2,
            (5, 0x10 | 0x11 | 0x6E | 0x7E) => true,
            _ => false,
        },
        variants: 12,
        adjust: randomize_products,
    });
}

/// AVX512_4FMAPS with every block of four registers.
#[test]
fn four_fused_steps_match_the_interpreter() {
    let sweep = Sweep {
        mode: Mode::Long,
        lead: LEAD,
        selects: |insn| {
            let is_fused = matches!(insn[4], 0x9A | 0x9B | 0xAA | 0xAB);
            is_fused && (insn[1] & 7, insn[2] & 3) == (2, 3)
        },
        variants: 48,
        adjust: randomize,
    };
    run_sweep(sweep);
}

/// VGETEXP, VGETMANT, VRNDSCALE, VREDUCE, VSCALEF, VRANGE, VMINMAX, VFIXUPIMM,
/// VFPCLASS and VEXP2 with every kind of operand and immediate.
#[test]
fn special_functions_match_the_interpreter() {
    run_sweep(Sweep {
        mode: Mode::Long,
        lead: LEAD,
        selects: |insn| match (insn[1] & 7, insn[4]) {
            (2 | 6, 0x42 | 0x43 | 0x2C | 0x2D) | (2, 0xC8) => insn[2] & 3 == 1,
            (3, 0x08..=0x0B | 0x26 | 0x27 | 0x50..=0x57 | 0x66 | 0x67) => insn[2] & 3 < 2,
            _ => false,
        },
        variants: 12,
        adjust: randomize_special,
    });
}

/// Numbers for the estimates of reciprocals and square roots: any exponent, the
/// exponents at both ends, denormals of every size, and exact powers of two.
fn randomize_estimates(machine: &mut Machine, seed: u64) {
    fn number(random: &mut Random, fraction: u32, exponents: u32) -> u64 {
        let (choice, bits) = (random.next(), random.next());
        let largest = (1u64 << exponents) - 1;
        let digits = match choice >> 8 & 3 {
            0 => 0,
            _ => bits & ((1 << fraction) - 1),
        };
        // Only the root depends on the sign.
        let sign = u64::from(choice >> 16 & 7 == 0) << (exponents + fraction);
        let exponent = match choice & 7 {
            0..=2 => (choice >> 24) & largest,
            3 => largest - (choice >> 24 & 3),
            4 => choice >> 24 & 3,
            _ => {
                let small = (1u64 << fraction | digits) >> (1 + (choice >> 24) % 56);
                return sign | small;
            }
        };
        sign | exponent << fraction | digits
    }
    let mut random = Random(seed ^ base_seed());
    let choice = random.next();
    machine.cpu.mxcsr &= !0xE040;
    machine.cpu.mxcsr |= (choice >> 3 & 3) as u32 * 0x2000;
    machine.cpu.mxcsr |= if choice & 0x60 == 0 { 0x40 } else { 0 };
    machine.cpu.mxcsr |= if choice & 0x180 == 0 { 0x8000 } else { 0 };
    if choice & 1 == 0 {
        fill(machine, random, |random| {
            (0..2).fold(0, |lane, _| lane << 32 | number(random, 23, 8))
        });
    } else {
        fill(machine, random, |random| number(random, 52, 11));
    }
}

/// VRCP14, VRSQRT14, VRCP28 and VRSQRT28, which have exact results for every
/// operand.
#[test]
fn estimates_match_the_interpreter() {
    run_sweep(Sweep {
        mode: Mode::Long,
        lead: LEAD,
        selects: |insn| {
            (insn[1] & 7, insn[2] & 3) == (2, 1) && matches!(insn[4], 0x4C..=0x4F | 0xCA..=0xCD)
        },
        variants: 48,
        adjust: randomize_estimates,
    });
}

/// VEX and legacy instructions that share the code of split blocks, with
/// operands in registers (distinct and equal) and in memory.
fn narrow_encodings() -> Vec<Vec<u8>> {
    const OPERANDS: [u8; 3] = [0xCA, 0xC9, 0x0B];
    let mut encodings = Vec::new();
    let mut add = |parts: &[&[u8]]| encodings.push(parts.concat());
    let prefixes: [&[u8]; 4] = [&[], &[0x66], &[0xF3], &[0xF2]];
    for modrm in OPERANDS {
        for predicate in 0..32 {
            for (pp, prefix) in (0u8..).zip(prefixes) {
                // The legacy form reserves the predicates above 7.
                if predicate < 8 {
                    add(&[prefix, &[0x0F, 0xC2, modrm, predicate]]);
                }
                for payload in [0x68 | pp, 0x6C | pp] {
                    add(&[&[0xC5, payload, 0xC2, modrm, predicate]]);
                }
            }
        }
        // A redundant 66 in front of the mandatory prefix.
        for prefix in [[0x66, 0xF2], [0x66, 0xF3]] {
            for opcode in [
                0x10, 0x11, 0x12, 0x51, 0x58, 0x59, 0x5A, 0x5C, 0x5D, 0x5E, 0x5F, 0xE6, 0x2C, 0x2D,
            ] {
                add(&[&prefix, &[0x0F, opcode, modrm]]);
            }
            add(&[&prefix, &[0x0F, 0x70, modrm, 0x1B]]);
        }
        for opcode in [0x7C, 0x7D, 0xD0] {
            add(&[&[0x66, 0xF2, 0x0F, opcode, modrm]]);
        }
        add(&[&[0xF3, 0x0F, 0x5B, modrm]]);
        add(&[&[0x66, 0x0F, 0xE6, modrm]]);
        for opcode in 0xC8..=0xCD {
            add(&[&[0x0F, 0x38, opcode, modrm]]);
        }
        for immediate in 0..4 {
            add(&[&[0x0F, 0x3A, 0xCC, modrm, immediate]]);
        }
        add(&[&[0x66, 0x0F, 0x38, 0xCF, modrm]]);
        for opcode in [0xCE, 0xCF] {
            add(&[&[0x66, 0x0F, 0x3A, opcode, modrm, 0x63]]);
            add(&[&[0xC4, 0xE3, 0xED, opcode, modrm, 0x63]]);
        }
        for payload in [0x69, 0x6D] {
            for opcode in [0xCF, 0xDC, 0xDD, 0xDE, 0xDF, 0x50, 0x51, 0x52, 0x53] {
                add(&[&[0xC4, 0xE2, payload, opcode, modrm]]);
            }
            for immediate in [0x00, 0x01, 0x10, 0x11] {
                add(&[&[0xC4, 0xE3, payload, 0x44, modrm, immediate]]);
            }
        }
        for payload in [0x7A, 0x7E] {
            add(&[&[0xC5, payload, 0x5B, modrm]]);
            add(&[&[0xC5, payload ^ 3, 0xE6, modrm]]);
        }
        for payload in [0x79, 0x7D] {
            for immediate in 0..8 {
                add(&[&[0xC4, 0xE3, payload, 0x1D, modrm, immediate]]);
            }
            // VTESTPS, VTESTPD, VPTEST.
            for opcode in [0x0E, 0x0F, 0x17] {
                add(&[&[0xC4, 0xE2, payload, opcode, modrm]]);
            }
        }
        // VPCMPESTRM, VPCMPESTRI, VPCMPISTRM, VPCMPISTRI.
        for opcode in 0x60..=0x63 {
            for immediate in [0x00, 0x0D, 0x1A, 0x47, 0x7F] {
                add(&[&[0xC4, 0xE3, 0x79, opcode, modrm, immediate]]);
            }
        }
    }
    for payload in [0x69, 0x6D] {
        // VMASKMOVPS, VMASKMOVPD, VPMASKMOVD, VPMASKMOVQ.
        for opcode in [0x2C, 0x2D, 0x2E, 0x2F, 0x8C, 0x8E] {
            add(&[&[0xC4, 0xE2, payload, opcode, 0x0B]]);
        }
        for opcode in [0x8C, 0x8E] {
            add(&[&[0xC4, 0xE2, payload | 0x80, opcode, 0x0B]]);
        }
    }
    // VMOVMSKPS, VMOVMSKPD, VPMOVMSKB to EAX, ECX and EBP.
    for modrm in [0xC2, 0xCA, 0xEA] {
        for payload in [0x78, 0x7C] {
            add(&[&[0xC5, payload, 0x50, modrm]]);
            add(&[&[0xC5, payload | 1, 0x50, modrm]]);
            add(&[&[0xC5, payload | 1, 0xD7, modrm]]);
        }
    }
    // Moves between registers in both directions.
    for payload in [0x78, 0x79, 0x7C, 0x7D] {
        for opcode in [0x10, 0x11] {
            add(&[&[0xC5, payload, opcode, 0xCA]]);
        }
    }
    encodings
}

/// `encoding` with registers 8 to 15.
fn with_high_registers(encoding: &[u8]) -> Vec<u8> {
    let mut insn = encoding.to_vec();
    match encoding[0] {
        // R of the two-byte prefix, R and B of the three-byte prefix
        0xC5 => insn[1] ^= 0x80,
        0xC4 if encoding[4] >= 0xC0 => insn[1] ^= 0xA0,
        0xC4 => insn[1] ^= 0x80,
        _ => {
            let escape = encoding.iter().position(|&byte| byte == 0x0F).unwrap();
            let modrm = match encoding[escape + 1] {
                0x38 | 0x3A => encoding[escape + 3],
                _ => encoding[escape + 2],
            };
            insn.insert(escape, if modrm >= 0xC0 { 0x45 } else { 0x44 });
        }
    }
    insn
}

fn narrow_sweep(mode: Mode) {
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    let mut compared = 0;
    let mut failures = Vec::new();
    for encoding in narrow_encodings() {
        // 32-bit code reads a two-byte prefix without the R bit as LDS.
        let mut forms = vec![encoding.clone()];
        if mode == Mode::Long {
            forms.push(with_high_registers(&encoding));
        } else if encoding[0] == 0xC5 {
            forms[0][1] |= 0x80;
        }
        for insn in forms {
            let Some(found) = check_from(&mut native, &mut direct, &insn, &randomize) else {
                continue;
            };
            compared += 1;
            if let Some(first) = found.first() {
                failures.push(format!("{insn:02x?} ({}) {first}", found.len()));
            }
        }
    }
    println!(
        "[split-blocks] {} narrow seed={} compared={compared} failing={}",
        mode.name(),
        base_seed(),
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(compared > 1000);
}

#[test]
fn mode64_vex_and_legacy_forms_match_the_interpreter() {
    on_every_level(|| narrow_sweep(Mode::Long));
}

#[test]
fn mode32_vex_and_legacy_forms_match_the_interpreter() {
    on_every_level(|| narrow_sweep(Mode::Protected32));
}

/// Legacy instructions for SHA and GF(2^8) arithmetic, with every immediate that
/// selects another function of SHA-1. XMM0 is also an operand of SHA256RNDS2.
fn software_encodings() -> Vec<Vec<u8>> {
    let mut encodings = Vec::new();
    for modrm in [0xCA, 0xC9, 0xC1, 0xC8, 0xC0, 0x0B, 0x03] {
        for opcode in 0xC8..=0xCD {
            encodings.push(vec![0x0F, 0x38, opcode, modrm]);
        }
        for immediate in 0..5 {
            encodings.push(vec![0x0F, 0x3A, 0xCC, modrm, immediate]);
        }
        encodings.push(vec![0x66, 0x0F, 0x38, 0xCF, modrm]);
        for opcode in [0xCE, 0xCF] {
            for immediate in [0x00, 0x63, 0xFF] {
                encodings.push(vec![0x66, 0x0F, 0x3A, opcode, modrm, immediate]);
            }
        }
    }
    encodings
}

/// Native code replaces these instructions on a host that lacks them, also on
/// one without AVX.
#[test]
fn hash_and_field_instructions_match_the_interpreter_on_every_host() {
    on_every_level(|| {
        for mode in [Mode::Long, Mode::Protected32] {
            let mut native = Machine::new(mode);
            let mut direct = Machine::new(mode);
            for encoding in software_encodings() {
                let mut forms = vec![encoding.clone()];
                if mode == Mode::Long {
                    forms.push(with_high_registers(&encoding));
                }
                for insn in forms {
                    let mut code = insn.clone();
                    code.push(0xF4);
                    let pc = native.load(&code);
                    assert_eq!(direct.load(&code), pc);
                    let region = native.cpu.jit_compile_region().unwrap().unwrap();
                    let class = region.profile.class_at(pc);
                    assert_eq!(class, Some(InsnClass::Native), "{insn:02x?}");
                    let found = check_from(&mut native, &mut direct, &insn, &randomize);
                    let found = found.unwrap_or_else(|| panic!("{insn:02x?} has no region"));
                    assert!(found.is_empty(), "{insn:02x?}: {}", found[0]);
                }
            }
        }
    });
}

/// The variable shifts of AVX2 on registers. Half of the counts are below 64,
/// and the counts of both operands and all lanes differ.
#[test]
fn variable_shifts_of_registers_match_the_interpreter() {
    on_every_level(compare_variable_shifts);
}

fn compare_variable_shifts() {
    fn adjust(machine: &mut Machine, seed: u64) {
        fill(machine, Random(seed ^ base_seed()), |random| {
            let limit =
                [!0, 0x3F_0000_003F, 0xFFFF_FFFF_0000_003F, 0x3F][random.next() as usize & 3];
            random.next() & limit
        });
    }
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let mut compared = 0;
    for payload in [0x69, 0x6D, 0xE9, 0xED] {
        for opcode in 0x45..=0x47 {
            if payload & 0x80 != 0 && opcode == 0x46 {
                // VPSRAVQ exists as an EVEX instruction only.
                continue;
            }
            for modrm in [0xCA, 0xC9, 0xD2, 0xDC] {
                let low = vec![0xC4, 0xE2, payload, opcode, modrm];
                for insn in [with_high_registers(&low), low] {
                    let mut code = insn.clone();
                    code.push(0xF4);
                    let pc = native.load(&code);
                    assert_eq!(direct.load(&code), pc);
                    let region = native.cpu.jit_compile_region().unwrap().unwrap();
                    let class = region.profile.class_at(pc);
                    assert_eq!(class, Some(InsnClass::Native), "{insn:02x?}");
                    let Some(found) = check_from(&mut native, &mut direct, &insn, &adjust) else {
                        assert!(host_deviates(&insn), "{insn:02x?} has no region");
                        continue;
                    };
                    assert!(found.is_empty(), "{insn:02x?}: {}", found[0]);
                    compared += 1;
                }
            }
        }
    }
    assert!(compared >= 6 * 4 * 2, "{compared} instructions");
}

/// Vector registers, RBP and MXCSR after one instruction, for several seeds.
type Outcome = ([Vec<u64>; 4], u64, u32);

/// Run `insn` natively from the vector states of `seeds`. The instruction must
/// not leave its region.
fn run_native(
    machine: &mut Machine,
    insn: &[u8],
    seeds: std::ops::Range<u64>,
    mxcsr: u32,
) -> Vec<Outcome> {
    let mut code = insn.to_vec();
    code.push(0xF4);
    let pc = machine.load(&code);
    let region = machine
        .cpu
        .jit_compile_region_with_options(false, true, None)
        .unwrap()
        .unwrap();
    assert!(
        matches!(
            region.profile.class_at(pc),
            Some(InsnClass::Native | InsnClass::Helper)
        ),
        "{insn:02x?} is not native"
    );
    let run = |seed| {
        machine.reset_cpu();
        machine.cpu.regs.rip = pc;
        randomize(machine, seed);
        machine.cpu.mxcsr = mxcsr;
        machine.cpu.jit_run_region(&region);
        assert_eq!(machine.cpu.regs.rip, pc + insn.len() as u64, "{insn:02x?}");
        let regs = &machine.cpu.regs;
        let vectors = [
            regs.xmm.as_flattened().to_vec(),
            regs.ymm_high.as_flattened().to_vec(),
            regs.zmm_high.as_flattened().to_vec(),
            regs.zmm_ext.as_flattened().to_vec(),
        ];
        (vectors, regs.rbp, machine.cpu.mxcsr)
    };
    seeds.map(run).collect()
}

/// Instructions with static rounding: map, W and pp, opcode.
fn rounding_forms() -> Vec<(u8, u8, u8)> {
    const PS: u8 = 0x00;
    const PD: u8 = 0x81;
    const SS: u8 = 0x02;
    const SD: u8 = 0x83;
    let mut forms = Vec::new();
    for opcode in [0x51, 0x58, 0x59, 0x5C, 0x5E] {
        forms.extend([PS, PD, SS, SD].map(|payload| (1, payload, opcode)));
    }
    forms.extend([
        (1, PD, 0x5A),
        (1, SD, 0x5A),
        (1, PS, 0x5B),
        (1, 0x01, 0x5B),
        (1, SD, 0xE6),
        (1, SS, 0x2A),
        (1, 0x82, 0x2A),
        (1, SD, 0x2A),
        (1, SS, 0x2D),
        (1, 0x82, 0x2D),
        (1, 0x03, 0x2D),
        (1, SD, 0x2D),
        (1, SS, 0x7B),
        (1, 0x82, 0x7B),
        (1, SD, 0x7B),
    ]);
    for base in [0x90, 0xA0, 0xB0] {
        for low in 6..=0xFu8 {
            forms.extend([(2, 0x01, base | low), (2, 0x81, base | low)]);
        }
    }
    forms
}

#[test]
fn static_rounding_matches_the_same_mode_in_mxcsr() {
    on_every_level(compare_static_rounding);
}

fn compare_static_rounding() {
    const DEFAULT: u32 = 0x1F80;
    let mut fixed = Machine::new(Mode::Long);
    let mut dynamic = Machine::new(Mode::Long);
    let mut rounded_apart = 0;
    for (map, payload, opcode) in rounding_forms() {
        // zmm5{k3}, zmm6, zmm7 and the scalar and unary forms of it.
        let unary = matches!(opcode, 0x51 | 0x5A if payload & 2 == 0)
            || matches!(opcode, 0x5B | 0xE6 | 0x2D);
        let vvvv = if unary { 0x7C } else { 0x4C };
        let mask = if matches!(opcode, 0x2A | 0x2D | 0x7B) {
            0
        } else {
            3
        };
        let encode = |last: u8| {
            [
                0x62,
                0xF0 | map,
                payload | vvvv,
                last | mask | 0x08,
                opcode,
                0xEF,
            ]
        };
        let results = [0u8, 1, 2, 3].map(|mode| {
            let what = format!("map {map} {payload:02x} {opcode:02x} mode {mode}");
            let control = DEFAULT | (u32::from(mode) << 13);
            let fixed = run_native(&mut fixed, &encode((mode << 5) | 0x10), 0..12, DEFAULT);
            let dynamic = run_native(&mut dynamic, &encode(2 << 5), 0..12, control);
            for (seed, (f, d)) in fixed.iter().zip(&dynamic).enumerate() {
                assert_eq!((&f.0, f.1), (&d.0, d.1), "{what} seed {seed}");
                assert_eq!(f.2, DEFAULT, "{what} seed {seed}: no status is recorded");
                assert_eq!(d.2 & !0x3F, control, "{what} seed {seed}: control bits");
            }
            fixed
        });
        let apart = results[1].iter().zip(&results[2]);
        rounded_apart += apart.filter(|(down, up)| down != up).count();
    }
    println!("[split-blocks] results that differ between rounding down and up: {rounded_apart}");
    assert!(rounded_apart > 100);
}

#[test]
fn static_rounding_selects_the_neighbor_of_an_inexact_sum() {
    on_every_level(round_an_inexact_sum);
}

fn round_an_inexact_sum() {
    let mut machine = Machine::new(Mode::Long);
    for (mode, expected) in [0x3F80_0000u64, 0x3F80_0000, 0x3F80_0001, 0x3F80_0000]
        .into_iter()
        .enumerate()
    {
        // vaddps zmm5, zmm6, zmm7, {rounding}: 1 + 2^-30.
        let code = [0x62, 0xF1, 0x4C, 0x18 | (mode as u8) << 5, 0x58, 0xEF, 0xF4];
        let pc = machine.load(&code);
        let region = machine
            .cpu
            .jit_compile_region_with_options(false, true, None)
            .unwrap()
            .unwrap();
        for (register, value) in [(6, 0x3F80_0000_3F80_0000u64), (7, 0x3080_0000_3080_0000)] {
            machine.cpu.regs.xmm[register] = [value; 2];
            machine.cpu.regs.ymm_high[register] = [value; 2];
            machine.cpu.regs.zmm_high[register] = [value; 4];
        }
        machine.cpu.jit_run_region(&region);
        assert_eq!(machine.cpu.regs.rip, pc + 6);
        let expected = expected | (expected << 32);
        assert_eq!(machine.cpu.regs.xmm[5], [expected; 2], "mode {mode}");
        assert_eq!(machine.cpu.regs.ymm_high[5], [expected; 2], "mode {mode}");
        assert_eq!(machine.cpu.regs.zmm_high[5], [expected; 4], "mode {mode}");
    }
}

/// Memory forms with [rbx]: masked and unmasked loads, stores, broadcasts,
/// conversions and scalars.
const MEMORY_FORMS: &[(&str, &[u8])] = &[
    ("vmovups zmm1, [rbx]", &[0x62, 0xF1, 0x7C, 0x48, 0x10, 0x0B]),
    (
        "vmaskmovps xmm1, xmm2, [rbx]",
        &[0xC4, 0xE2, 0x69, 0x2C, 0x0B],
    ),
    (
        "vmaskmovpd ymm1, ymm2, [rbx]",
        &[0xC4, 0xE2, 0x6D, 0x2D, 0x0B],
    ),
    (
        "vmaskmovps [rbx], ymm2, ymm1",
        &[0xC4, 0xE2, 0x6D, 0x2E, 0x0B],
    ),
    (
        "vmaskmovpd [rbx], xmm2, xmm1",
        &[0xC4, 0xE2, 0x69, 0x2F, 0x0B],
    ),
    (
        "vpmaskmovd ymm1, ymm2, [rbx]",
        &[0xC4, 0xE2, 0x6D, 0x8C, 0x0B],
    ),
    (
        "vpmaskmovq [rbx], ymm2, ymm1",
        &[0xC4, 0xE2, 0xED, 0x8E, 0x0B],
    ),
    ("vtestps ymm1, [rbx]", &[0xC4, 0xE2, 0x7D, 0x0E, 0x0B]),
    ("vptest xmm1, [rbx]", &[0xC4, 0xE2, 0x79, 0x17, 0x0B]),
    (
        "vpcmpistri xmm1, [rbx], 0x1A",
        &[0xC4, 0xE3, 0x79, 0x63, 0x0B, 0x1A],
    ),
    (
        "vcvttss2sis eax, [rbx]",
        &[0x62, 0xF5, 0x7E, 0x08, 0x6D, 0x03],
    ),
    (
        "vcvttsd2usis rax, [rbx]",
        &[0x62, 0xF5, 0xFF, 0x08, 0x6C, 0x03],
    ),
    (
        "vmovups zmm1{k3}{z}, [rbx]",
        &[0x62, 0xF1, 0x7C, 0xCB, 0x10, 0x0B],
    ),
    (
        "vmovupd ymm17{k3}, [rbx]",
        &[0x62, 0xE1, 0xFD, 0x2B, 0x10, 0x0B],
    ),
    (
        "vmovdqu8 zmm1{k3}, [rbx]",
        &[0x62, 0xF1, 0x7F, 0x4B, 0x6F, 0x0B],
    ),
    (
        "vmovdqu16 xmm1{k3}, [rbx]",
        &[0x62, 0xF1, 0xFF, 0x0B, 0x6F, 0x0B],
    ),
    (
        "vmovups [rbx], zmm18",
        &[0x62, 0xE1, 0x7C, 0x48, 0x11, 0x13],
    ),
    (
        "vmovups [rbx]{k3}, zmm2",
        &[0x62, 0xF1, 0x7C, 0x4B, 0x11, 0x13],
    ),
    (
        "vmovupd [rbx]{k3}, ymm2",
        &[0x62, 0xF1, 0xFD, 0x2B, 0x11, 0x13],
    ),
    (
        "vmovdqu8 [rbx]{k3}, zmm2",
        &[0x62, 0xF1, 0x7F, 0x4B, 0x7F, 0x13],
    ),
    (
        "vmovdqu16 [rbx]{k3}, zmm2",
        &[0x62, 0xF1, 0xFF, 0x4B, 0x7F, 0x13],
    ),
    (
        "vpaddd zmm1{k3}, zmm2, [rbx]",
        &[0x62, 0xF1, 0x6D, 0x4B, 0xFE, 0x0B],
    ),
    (
        "vpaddd zmm1, zmm2, [rbx]{1to16}",
        &[0x62, 0xF1, 0x6D, 0x58, 0xFE, 0x0B],
    ),
    (
        "vpaddq zmm1{k3}, zmm2, [rbx]{1to8}",
        &[0x62, 0xF1, 0xED, 0x5B, 0xD4, 0x0B],
    ),
    (
        "vpmovzxbd zmm1{k3}, [rbx]",
        &[0x62, 0xF2, 0x7D, 0x4B, 0x31, 0x0B],
    ),
    (
        "vpmovdb [rbx]{k3}, zmm2",
        &[0x62, 0xF2, 0x7E, 0x4B, 0x31, 0x13],
    ),
    ("vpmovqw [rbx], zmm2", &[0x62, 0xF2, 0x7E, 0x48, 0x34, 0x13]),
    (
        "vextracti32x4 [rbx]{k3}, zmm2, 3",
        &[0x62, 0xF3, 0x7D, 0x4B, 0x39, 0x13, 3],
    ),
    (
        "vextractf32x8 [rbx]{k3}, zmm2, 1",
        &[0x62, 0xF3, 0x7D, 0x4B, 0x1B, 0x13, 1],
    ),
    (
        "vextractf64x2 [rbx]{k3}, ymm18, 1",
        &[0x62, 0xE3, 0xFD, 0x2B, 0x19, 0x13, 1],
    ),
    (
        "vextracti64x4 [rbx], zmm2, 1",
        &[0x62, 0xF3, 0xFD, 0x48, 0x3B, 0x13, 1],
    ),
    (
        "vbroadcasti32x4 zmm1{k3}, [rbx]",
        &[0x62, 0xF2, 0x7D, 0x4B, 0x5A, 0x0B],
    ),
    (
        "vmovss xmm1{k3}, [rbx]",
        &[0x62, 0xF1, 0x7E, 0x0B, 0x10, 0x0B],
    ),
    (
        "vmovsd [rbx]{k3}, xmm2",
        &[0x62, 0xF1, 0xFF, 0x0B, 0x11, 0x13],
    ),
    (
        "vaddss xmm1{k3}, xmm2, [rbx]",
        &[0x62, 0xF1, 0x6E, 0x0B, 0x58, 0x0B],
    ),
    (
        "vcvtps2ph [rbx]{k3}, zmm2, 0",
        &[0x62, 0xF3, 0x7D, 0x4B, 0x1D, 0x13, 0],
    ),
    (
        "vcvtps2ph [rbx], ymm2, 1",
        &[0xC4, 0xE3, 0x7D, 0x1D, 0x13, 1],
    ),
    (
        "vcvtps2ph [rbx], xmm2, 4",
        &[0xC4, 0xE3, 0x79, 0x1D, 0x13, 4],
    ),
    ("vmovsh xmm1, [rbx]", &[0x62, 0xF5, 0x7E, 0x08, 0x10, 0x0B]),
    (
        "vmovsh xmm1{k3}, [rbx]",
        &[0x62, 0xF5, 0x7E, 0x0B, 0x10, 0x0B],
    ),
    (
        "vmovsh xmm1{k3}{z}, [rbx]",
        &[0x62, 0xF5, 0x7E, 0x8B, 0x10, 0x0B],
    ),
    (
        "vmovsh [rbx]{k3}, xmm2",
        &[0x62, 0xF5, 0x7E, 0x0B, 0x11, 0x13],
    ),
    (
        "vpcompressb [rbx]{k3}, zmm2",
        &[0x62, 0xF2, 0x7D, 0x4B, 0x63, 0x13],
    ),
    (
        "vpcompressw [rbx]{k3}, ymm18",
        &[0x62, 0xE2, 0xFD, 0x2B, 0x63, 0x13],
    ),
    (
        "vpcompressd [rbx]{k3}, zmm2",
        &[0x62, 0xF2, 0x7D, 0x4B, 0x8B, 0x13],
    ),
    (
        "vcompresspd [rbx]{k3}, xmm2",
        &[0x62, 0xF2, 0xFD, 0x0B, 0x8A, 0x13],
    ),
    (
        "vcompressps [rbx], zmm18",
        &[0x62, 0xE2, 0x7D, 0x48, 0x8A, 0x13],
    ),
    (
        "vpexpandd zmm1{k3}, [rbx]",
        &[0x62, 0xF2, 0x7D, 0x4B, 0x89, 0x0B],
    ),
    (
        "vpexpandb zmm1{k3}{z}, [rbx]",
        &[0x62, 0xF2, 0x7D, 0xCB, 0x62, 0x0B],
    ),
    (
        "vmovdqu8 [rbx]{k3}, xmm2",
        &[0x62, 0xF1, 0x7F, 0x0B, 0x7F, 0x13],
    ),
    (
        "vmovdqu8 [rbx]{k3}, ymm18",
        &[0x62, 0xE1, 0x7F, 0x2B, 0x7F, 0x13],
    ),
    (
        "vmovss [rbx]{k3}, xmm2",
        &[0x62, 0xF1, 0x7E, 0x0B, 0x11, 0x13],
    ),
    (
        "vpmovqb [rbx]{k3}, zmm2",
        &[0x62, 0xF2, 0x7E, 0x4B, 0x32, 0x13],
    ),
    (
        "vpmovqb [rbx]{k3}, xmm2",
        &[0x62, 0xF2, 0x7E, 0x0B, 0x32, 0x13],
    ),
    (
        "vpmovqd [rbx]{k3}, xmm2",
        &[0x62, 0xF2, 0x7E, 0x0B, 0x35, 0x13],
    ),
    (
        "vpmovqd [rbx]{k3}, zmm2",
        &[0x62, 0xF2, 0x7E, 0x4B, 0x35, 0x13],
    ),
    (
        "vfmaddcph zmm1{k3}, zmm2, [rbx]",
        &[0x62, 0xF6, 0x6E, 0x4B, 0x56, 0x0B],
    ),
    (
        "vdpbf16ps zmm1{k3}, zmm2, [rbx]{1to16}",
        &[0x62, 0xF2, 0x6E, 0x5B, 0x52, 0x0B],
    ),
    (
        "vpmadd52huq zmm1{k3}, zmm2, [rbx]",
        &[0x62, 0xF2, 0xED, 0x4B, 0xB5, 0x0B],
    ),
    (
        "vp4dpwssds zmm1{k3}, zmm8+3, [rbx]",
        &[0x62, 0xF2, 0x3F, 0x4B, 0x53, 0x0B],
    ),
    (
        "v4fnmaddss xmm9{k3}, xmm4+3, [rbx]",
        &[0x62, 0x72, 0x5F, 0x0B, 0xAB, 0x0B],
    ),
    (
        "vrcp28sd xmm1{k3}, xmm2, [rbx]",
        &[0x62, 0xF2, 0xED, 0x0B, 0xCB, 0x0B],
    ),
    ("vmovw [rbx], xmm2", &[0x62, 0xF5, 0x7D, 0x08, 0x7E, 0x13]),
    (
        "vcmppd ymm1, ymm2, [rbx], 29",
        &[0xC5, 0xED, 0xC2, 0x0B, 0x1D],
    ),
    ("cmpps xmm1, [rbx], 5", &[0x0F, 0xC2, 0x0B, 5]),
    ("vaesenc ymm1, ymm2, [rbx]", &[0xC4, 0xE2, 0x6D, 0xDC, 0x0B]),
    (
        "vpshldvw zmm1{k3}, zmm2, [rbx]",
        &[0x62, 0xF2, 0xED, 0x4B, 0x70, 0x0B],
    ),
    (
        "vcvttps2qqs zmm1{k3}, [rbx]",
        &[0x62, 0xF5, 0x7D, 0x4B, 0x6D, 0x0B],
    ),
];

/// Native `VMASKMOVPS`, `VMASKMOVPD` and `VPMASKMOV` store element by element,
/// so elements in front of a fault are in memory (Intel SDM Vol. 3A, 10.1.1).
/// The interpreter finds the fault first. Take back what `insn` has stored of
/// register 1 at `address`, if register 2 selects it.
fn take_back_selected_elements(native: &Machine, direct: &Machine, insn: &[u8], address: u64) {
    let is_wide = insn[3] == 0x2F || insn[3] == 0x8E && insn[2] & 0x80 != 0;
    let element = if is_wide { 8 } else { 4 };
    let register = |index: usize| {
        let regs = &direct.cpu.regs;
        [regs.xmm[index], regs.ymm_high[index]].map(|half| half.map(u64::to_le_bytes))
    };
    let (data, mask) = (register(1), register(2));
    let (data, mask) = (data.as_flattened(), mask.as_flattened());
    let (data, mask) = (data.as_flattened(), mask.as_flattened());
    for (offset, &stored) in data.iter().enumerate() {
        let position = vm_memory::GuestAddress(address + offset as u64);
        let is_selected = mask[offset / element * element + element - 1] & 0x80 != 0;
        let (Ok(found), Ok(before)) = (
            native.memory.read_obj::<u8>(position),
            direct.memory.read_obj::<u8>(position),
        ) else {
            return;
        };
        if is_selected && found == stored {
            native.memory.write_obj(before, position).unwrap();
        }
    }
}

#[test]
fn memory_forms_match_the_interpreter_at_page_and_ram_boundaries() {
    on_every_level(compare_memory_forms);
}

fn compare_memory_forms() {
    /// End of the mapped guest memory.
    const LIMIT: u64 = 0x40_0000;
    let data = Mode::Long.data();
    let addresses = [
        data,
        data + 1,
        data + 0xFC0,
        data + 0xFD1,
        data + 0xFFC,
        data + 0xFFF,
        LIMIT - 0x40,
        LIMIT - 0x3F,
        LIMIT - 0x20,
        LIMIT - 8,
        LIMIT - 1,
    ];
    let masks = [
        0,
        1,
        0xF,
        0x8000_0001,
        0x5A5A,
        u64::MAX,
        0xFFFF_0000_0000,
        1 << 63,
    ];
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let windows = [(data, 0x1080), (LIMIT - 0x80, 0x80)];
    let mut retired_forms = 0;
    for (what, insn) in MEMORY_FORMS {
        let mut code = insn.to_vec();
        code.push(0xF4);
        let pc = native.load(&code);
        assert_eq!(direct.load(&code), pc);
        let region = native
            .cpu
            .jit_compile_region_with_options(false, true, None)
            .unwrap()
            .unwrap();
        assert!(
            matches!(
                region.profile.class_at(pc),
                Some(InsnClass::Native | InsnClass::Helper)
            ),
            "{what} is not native"
        );
        let stores_elements = matches!(insn, [0xC4, 0xE2, _, 0x2E | 0x2F | 0x8E, ..]);
        for address in addresses {
            for mask in masks {
                // The first run may miss the inline TLB.
                for run in 0..2 {
                    for machine in [&mut native, &mut direct] {
                        machine.reset_cpu();
                        randomize(machine, address ^ mask);
                        machine.cpu.regs.rip = pc;
                        machine.cpu.regs.rbx = address;
                        machine.cpu.regs.k[3] = mask;
                        let fill: Vec<u8> = (0..0x80u32).map(|n| (n * 13 + 5) as u8).collect();
                        for (start, len) in windows {
                            let end = start + len as u64 - 0x80;
                            let end = vm_memory::GuestAddress(end);
                            machine.memory.write_slice(&fill, end).unwrap();
                        }
                    }
                    let before = native.cpu.insn_count;
                    native.cpu.jit_run_region(&region);
                    let retired = native.cpu.insn_count - before;
                    for _ in 0..retired {
                        let result = direct.cpu.step();
                        assert!(
                            matches!(result, Ok(None)),
                            "{what} at {address:#x}: {result:?}"
                        );
                    }
                    retired_forms += retired;
                    accept_host_exceptions(&mut native, &direct, insn);
                    if stores_elements && retired == 0 {
                        take_back_selected_elements(&native, &direct, insn, address);
                    }
                    let found = differences(&native, &direct, 0, &windows);
                    assert!(
                        found.is_empty(),
                        "{what} at {address:#x}, mask {mask:#x}, run {run}: {found:?}"
                    );
                }
            }
        }
    }
    let runs = MEMORY_FORMS.len() * addresses.len() * masks.len() * 2;
    println!("[split-blocks] memory forms: {retired_forms} of {runs} runs retired natively");
    assert!(retired_forms as usize > runs * 6 / 10);
}
