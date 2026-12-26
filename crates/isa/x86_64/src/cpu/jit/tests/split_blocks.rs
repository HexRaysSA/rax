//! EVEX instructions that native code runs in 128-bit and 256-bit pieces. A host
//! with AVX-512 executes those without a memory operand itself.

use super::super::profile::InsnClass;
use super::census::differential::{Random, accept_host_exceptions, check_from, differences};
use super::census::encodings::{Map, generate};
use super::census::machine::{Direct, Machine, Mode};
use std::collections::{BTreeMap, BTreeSet};
use vm_memory::Bytes;

const THREADS: usize = 4;
/// Variants of every encoding with other registers, masks and addresses.
const VARIANTS: u64 = 1;
const SEED: u64 = 0x5B11_7B10;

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

/// Fill the vector and mask registers and the operand memory. One state in
/// four has integer boundaries, the others have floating-point boundaries.
fn randomize(machine: &mut Machine, seed: u64) {
    let mut random = Random(seed ^ SEED);
    let kind = random.next() & 3;
    let mut lane = || match kind {
        0 => random.operand(),
        1 => F64_EDGES[random.next() as usize % F64_EDGES.len()],
        2 => {
            let choice = random.next();
            let low = F32_EDGES[(choice & 0xFFFF) as usize % F32_EDGES.len()];
            let high = F32_EDGES[(choice >> 32) as usize % F32_EDGES.len()];
            u64::from(low) | (u64::from(high) << 32)
        }
        // Normal numbers of moderate size.
        _ => (random.next() & 0x807F_FFFF_807F_FFFF) | 0x3F80_0000_4000_0000,
    };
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

fn sweep(mode: Mode) {
    let encodings: BTreeSet<Vec<u8>> = generate(Map::Evex, mode).into_iter().collect();
    let encodings: Vec<_> = encodings.into_iter().collect();
    let mut failures: BTreeMap<String, String> = BTreeMap::new();
    let mut compared = 0;
    std::thread::scope(|scope| {
        let workers: Vec<_> = encodings
            .chunks(encodings.len().div_ceil(THREADS))
            .map(|chunk| scope.spawn(move || sweep_chunk(mode, chunk)))
            .collect();
        for worker in workers {
            let (found, count) = worker.join().unwrap();
            compared += count;
            failures.extend(found);
        }
    });
    println!(
        "[split-blocks] {} seed={SEED:#x} compared={compared} failing groups={}",
        mode.name(),
        failures.len()
    );
    for (group, example) in &failures {
        println!("{} differs {group}: {example}", mode.name());
    }
    assert!(failures.is_empty());
    assert!(compared > 1000);
}

fn sweep_chunk(mode: Mode, chunk: &[Vec<u8>]) -> (BTreeMap<String, String>, usize) {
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
        let mut random = Random(bytes ^ SEED);
        for _ in 0..VARIANTS {
            let insn = variant(mode, encoding, &mut random);
            let Direct::Retired(length) = scout.step(&insn) else {
                continue;
            };
            let insn = &insn[..length as usize];
            let Some(found) = check_from(&mut native, &mut direct, insn, &randomize) else {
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
    sweep(Mode::Long);
}

#[test]
fn mode32_registers_masks_and_aliases_match_the_interpreter() {
    sweep(Mode::Protected32);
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
        "[split-blocks] {} narrow seed={SEED:#x} compared={compared} failing={}",
        mode.name(),
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(compared > 1000);
}

#[test]
fn mode64_vex_and_legacy_forms_match_the_interpreter() {
    narrow_sweep(Mode::Long);
}

#[test]
fn mode32_vex_and_legacy_forms_match_the_interpreter() {
    narrow_sweep(Mode::Protected32);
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

#[test]
fn memory_forms_match_the_interpreter_at_page_and_ram_boundaries() {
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
