//! Every opcode with random registers, operand values and rounding control.
//!
//! The census runs each encoding with fixed registers, with vector registers
//! that hold small integers and with the reset value of MXCSR. Here the ModR/M
//! byte selects random registers, so that operands also alias. All register
//! files hold boundary values of the integer and floating-point formats, and
//! MXCSR and the x87 control word select a random rounding mode, denormal
//! handling and x87 precision. The data segments of 16-bit and 32-bit code can
//! have bases. In front of each instruction runs another one that keeps vector,
//! MMX or x87 registers in host registers.
//!
//! The reference is the interpreter, and also the direct handler where the
//! interpreter runs the operations that native code is made from.
//!
//! `RAX_OPERAND_SEED` and `RAX_OPERAND_STRIDE` replace the defaults. The stride
//! selects one of so many encodings.

use std::collections::BTreeMap;

use vm_memory::{Bytes, GuestAddress};

use super::census::differential::{
    HANDED_OVER, Random, Reference, check_behind, fill_x87_stack, handler_ignores_fields,
    host_deviates, unreliable_exceptions,
};
use super::census::encodings::{Map, generate, has_relative_target, locked_modrm};
use super::census::group;
use super::census::machine::{Direct, Machine, Mode};
use super::host::{HostLevel, REDUCED, with_host_level};
use crate::execute::simd::lifted;

const SEED: u64 = 0x0FE2_A2D5;
const STRIDE: u64 = 16;
const THREADS: usize = 4;
/// Bytes of the operand data that hold floating-point boundaries.
const DATA: usize = 0xA00;
/// Reported encodings per opcode.
const EXAMPLES: usize = 2;

const F16_EDGES: [u16; 16] = [
    0x0000, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7E00, 0xFE01, 0x7C01, 0xFD00, 0x0001, 0x83FF,
    0x0400, 0x7BFF, 0x3800, 0x4500,
];

const F32_EDGES: [u32; 24] = [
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
    0x3FC0_0000,
    0x3380_0000,
    0x477F_E000,
    0x3300_0000,
];

const F64_EDGES: [u64; 24] = [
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
    0x4004_0000_0000_0000,
    0x36A0_0000_0000_0000,
    0x3810_0000_0000_0000,
    0x3CA0_0000_0000_0000,
];

/// Register pairs of ST(i): sign and exponent, significand.
const F80_EDGES: [(u16, u64); 14] = [
    (0x0000, 0),
    (0x8000, 0),
    (0x3FFF, 1 << 63),
    (0xBFFF, 1 << 63),
    (0x7FFF, 1 << 63),
    (0xFFFF, 1 << 63),
    (0x7FFF, 3 << 62),
    (0xFFFF, 0xC000_0000_0001_2345),
    (0x7FFF, 0xA000_0000_0000_0000),
    (0x0000, 1),
    (0x8000, 1 << 63),
    (0x0001, 1 << 63),
    (0x7FFE, u64::MAX),
    (0x403E, u64::MAX),
];

fn choose<T: Copy>(random: &mut Random, choices: &[T]) -> T {
    choices[(random.next() >> 8) as usize % choices.len()]
}

/// Formats that [`lane`] distinguishes.
const LANE_KINDS: u64 = 11;

/// 64 bits of vector data. `kind` selects the format of the lanes.
fn lane(random: &mut Random, kind: u64) -> u64 {
    match kind {
        0 => random.operand(),
        1 => choose(random, &F64_EDGES),
        2 => (0..2).fold(0, |lanes, _| {
            lanes << 32 | u64::from(choose(random, &F32_EDGES))
        }),
        3 => (0..4).fold(0, |lanes, _| {
            lanes << 16 | u64::from(choose(random, &F16_EDGES))
        }),
        // Normal numbers of moderate size: single, double and half precision.
        4 => (random.next() & 0x81FF_FFFF_81FF_FFFF) | 0x3E00_0000_4000_0000,
        5 => (random.next() & 0x807F_FFFF_FFFF_FFFF) | 0x3F80_0000_0000_0000,
        6 => (random.next() & 0x8FFF_8FFF_8FFF_8FFF) | 0x3000_3000_4000_3000,
        // Integers at the limits of bytes, words and doublewords.
        7 => u64::from_le_bytes(std::array::from_fn(|_| {
            choose(random, &[0x80, 0x7F, 0xFF, 0, 1])
        })),
        8 => (0..4).fold(0, |lanes, _| {
            let word: u16 = choose(random, &[0x8000, 0x7FFF, 0xFFFF, 0x8001, 0, 1]);
            lanes << 16 | u64::from(word)
        }),
        9 => (0..2).fold(0, |lanes, _| {
            let doubleword: u32 = choose(random, &[1 << 31, i32::MAX as u32, u32::MAX, 0, 1]);
            lanes << 32 | u64::from(doubleword)
        }),
        _ => random.next(),
    }
}

/// Fill the vector, opmask, MMX and x87 registers and the operand memory, and
/// choose the control bits of MXCSR and the x87 control word. All exceptions
/// stay masked.
pub(super) fn randomize(machine: &mut Machine, seed: u64) {
    let mut random = Random(seed ^ SEED);
    let kind = (random.next() >> 32) % LANE_KINDS;
    let regs = &mut machine.cpu.regs;
    for index in 0..16 {
        regs.xmm[index] = std::array::from_fn(|_| lane(&mut random, kind));
        regs.ymm_high[index] = std::array::from_fn(|_| lane(&mut random, kind));
        regs.zmm_high[index] = std::array::from_fn(|_| lane(&mut random, kind));
        regs.zmm_ext[index] = std::array::from_fn(|_| lane(&mut random, kind));
    }
    regs.mm = std::array::from_fn(|_| lane(&mut random, kind));
    for mask in &mut regs.k {
        *mask = random.next() & random.next().rotate_left(7);
    }
    let data: Vec<u8> = (0..DATA / 8)
        .flat_map(|_| lane(&mut random, kind).to_le_bytes())
        .collect();
    let start = GuestAddress(machine.mode.data());
    machine.memory.write_slice(&data, start).unwrap();

    let control = random.next() as u32;
    // DAZ, the rounding mode and FTZ.
    machine.cpu.mxcsr = 0x1F80 | (control & 0xE040);
    if control >> 16 & 3 != 0 {
        fill_x87_stack(&mut machine.cpu, &mut random);
        for register in 4..8 {
            if random.next() >> 20 & 1 == 0 {
                continue;
            }
            let (exponent, significand) = choose(&mut random, &F80_EDGES);
            let value = &mut machine.cpu.fpu.st[register];
            value[..8].copy_from_slice(&significand.to_le_bytes());
            value[8..].copy_from_slice(&exponent.to_le_bytes());
        }
        // Precision and rounding control. The precision 01 is reserved.
        let precision = choose(&mut random, &[0u16, 2, 3]);
        let rounding = (control >> 20 & 3) as u16;
        machine.cpu.fpu.control_word = 0x003F | precision << 8 | rounding << 10;
    }
}

/// Give half of the states of 16-bit and 32-bit code random bases of the data
/// segments. A quarter of the states of 16-bit code also has set bits above the
/// 16-bit offsets in the pointer registers.
fn randomize_segments(machine: &mut Machine, seed: u64) {
    let bases: &[u64] = match machine.mode {
        Mode::Long => return,
        Mode::Protected32 => &[0, 0x10, 0x100, 0x801],
        Mode::Real16 | Mode::Virtual8086 => &[0, 0x10, 0x100, 0xFF0],
    };
    let mut random = Random(seed.rotate_left(23));
    let choice = random.next() >> 40;
    let sregs = &mut machine.cpu.sregs;
    if choice & 1 != 0 {
        for segment in [
            &mut sregs.ds,
            &mut sregs.es,
            &mut sregs.ss,
            &mut sregs.fs,
            &mut sregs.gs,
        ] {
            segment.base = choose(&mut random, bases);
        }
    }
    if machine.mode.is_16_bit() && choice & 6 == 0 {
        for register in [3, 4, 5, 6, 7] {
            let value = machine.cpu.get_reg(register, 8) & 0xFFFF;
            let above = random.next() & 0xFFFF_0000;
            machine.cpu.set_reg(register, value | above, 8);
        }
    }
}

/// Permit some of the SIMD floating-point exceptions in an eighth of the states.
fn unmask_exceptions(machine: &mut Machine, seed: u64) {
    const EXCEPTION_MASKS: u32 = 0x1F80;

    let choice = Random(seed.rotate_left(41)).next() >> 32;
    if choice & 7 == 0 {
        machine.cpu.mxcsr &= !(choice as u32 >> 3 & EXCEPTION_MASKS);
    }
}

/// Offset of the ModR/M byte of a census encoding, if it has one.
fn modrm_offset(map: Map, insn: &[u8]) -> Option<usize> {
    let offset = match map {
        Map::Vex | Map::Xop => 4,
        Map::Evex | Map::ApxMap4 => 5,
        Map::X87 => 1,
        Map::ThreeDNow => 2,
        Map::Locked => locked_modrm(insn),
        Map::Rex2 => insn.iter().position(|&byte| byte == 0xD5)? + 3,
        Map::OneByte | Map::TwoByte | Map::ThreeByte38 | Map::ThreeByte3A => {
            let prefixes = insn
                .iter()
                .take_while(|byte| matches!(byte, 0x66 | 0xF2 | 0xF3 | 0x48))
                .count();
            prefixes
                + match map {
                    Map::OneByte => 1,
                    Map::TwoByte => 2,
                    _ => 3,
                }
        }
    };
    (offset < insn.len()).then_some(offset)
}

/// `encoding` with random registers in the ModR/M byte and in `vvvv`. A relative
/// branch has no registers and keeps its target.
pub(super) fn with_random_registers(
    map: Map,
    encoding: &[u8],
    random: &mut Random,
) -> Option<Vec<u8>> {
    let offset = modrm_offset(map, encoding)?;
    let mut insn = encoding.to_vec();
    let choice = random.next();
    if has_relative_target(encoding) {
        return Some(insn);
    }
    let modrm = &mut insn[offset];
    if *modrm >> 6 == 3 {
        *modrm = 0xC0 | choice as u8 & 0x3F;
    } else if *modrm & 7 != 4 {
        *modrm ^= choice as u8 & 0x38;
    }
    let source = choice >> 16;
    match map {
        Map::Vex | Map::Xop if source & 3 != 0 => insn[2] ^= (source >> 8) as u8 & 0x38,
        Map::Evex | Map::ApxMap4 if source & 3 != 0 => insn[2] ^= (source >> 8) as u8 & 0x38,
        _ => {}
    }
    Some(insn)
}

/// One to three prefixes in front of an instruction. The census has only the
/// mandatory ones. These here override the segment or the address size, repeat
/// another prefix, or have no effect, like REX in front of a further prefix.
fn random_prefixes(mode: Mode, map: Map, random: &mut Random) -> Vec<u8> {
    const SEGMENTS: [u8; 6] = [0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65];
    const ADDRESS_SIZE: u8 = 0x67;
    const SIZES: [u8; 4] = [0x66, ADDRESS_SIZE, 0xF2, 0xF3];
    const REX: u8 = 0x40;
    // These encodings contain the other prefixes.
    let has_payload = matches!(map, Map::Vex | Map::Xop | Map::Evex | Map::ApxMap4);
    let count = 1 + random.next() % 3;
    (0..count)
        .map(|_| match random.next() % 4 {
            0 | 1 => choose(random, &SEGMENTS),
            2 if has_payload => ADDRESS_SIZE,
            2 => choose(random, &SIZES),
            _ if mode != Mode::Long || has_payload => choose(random, &SEGMENTS),
            _ => REX | random.next() as u8 & 0xF,
        })
        .collect()
}

/// The environment variable `name` as a decimal number, or `default`.
pub(super) fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |text| {
        text.parse().expect("the setting is a decimal number")
    })
}

/// Whether the interpreter runs `insn` as one instruction that can be repeated.
pub(super) fn retires(scout: &mut Machine, insn: &[u8]) -> Option<usize> {
    match scout.step(insn) {
        Direct::Retired(length @ 1..=15) => Some((length as usize).min(insn.len())),
        _ => None,
    }
}

/// Instructions in front of the tested one. Each keeps another part of the
/// guest state in host registers, which the tested instruction has to preserve:
/// status flags, XMM, YMM, ZMM with an opmask, MMX, x87 and general registers.
/// Behind a change of RBX, which most memory operands use, the state of the
/// region has an old value of it. A load can leave the status flags in a slot of
/// the stack.
fn leads(mode: Mode) -> Vec<&'static [u8]> {
    // CLC; PADDD XMM6, XMM7; PADDD MM6, MM7; FADD ST(0), ST(1).
    let mut leads: Vec<&[u8]> = vec![
        &[0xF8],
        &[0x66, 0x0F, 0xFE, 0xF7],
        &[0x0F, 0xFE, 0xF7],
        &[0xD8, 0xC1],
    ];
    // LEA RBX, [RBX + 0x40], in the other modes LEA EBX, [EBX + 0x40].
    leads.push(match mode {
        Mode::Long => &[0x48, 0x8D, 0x5B, 0x40],
        Mode::Protected32 => &[0x8D, 0x5B, 0x40],
        Mode::Real16 | Mode::Virtual8086 => &[0x67, 0x66, 0x8D, 0x5B, 0x40],
    });
    // MOV AL, [RBX], in 16-bit code MOV AL, [BX].
    leads.push(match mode {
        Mode::Long | Mode::Protected32 => &[0x8A, 0x03],
        Mode::Real16 | Mode::Virtual8086 => &[0x8A, 0x07],
    });
    if !mode.is_16_bit() {
        // VPADDD YMM6, YMM6, YMM7; VPADDD ZMM6{K1}, ZMM6, ZMM7.
        leads.push(&[0xC5, 0xCD, 0xFE, 0xF7]);
        leads.push(&[0x62, 0xF1, 0x4D, 0x49, 0xFE, 0xF7]);
    }
    leads
}

/// Whether the random state can keep `insn` behind `lead` out of native code:
/// the x87 stack can be empty or full, and an operand can unmask exceptions of
/// MXCSR or leave an x87 exception pending.
fn may_leave(map: Map, lead: &[u8], insn: &[u8]) -> bool {
    let is_x87 = |opcode: u8| matches!(opcode, 0xD8..=0xDF);
    let has_x87_state = match map {
        Map::X87 => true,
        Map::Rex2 => modrm_offset(map, insn).is_some_and(|offset| is_x87(insn[offset - 1])),
        _ => is_x87(lead[0]),
    };
    let loads_mxcsr = matches!(map, Map::TwoByte | Map::Vex | Map::Rex2)
        && modrm_offset(map, insn).is_some_and(|offset| insn[offset - 1] == 0xAE);
    has_x87_state || loads_mxcsr
}

/// Examples of differing encodings per opcode.
pub(super) type Failures = BTreeMap<String, Vec<String>>;

/// What a sweep changes in the encodings of the census.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Change {
    Registers,
    RegistersAndPrefixes,
}

/// The first difference in the memory that 16-bit addresses reach, where the
/// comparison of the registers and the operands does not look. The machines have
/// the same memory afterwards, so that one difference does not reach the loads
/// of other instructions.
fn low_memory_difference(native: &Machine, direct: &Machine) -> Option<String> {
    /// 64 KiB behind the highest segment base, and the longest operand.
    const LEN: usize = 0x1_1000;

    let [found, expected] = [native, direct].map(|machine| {
        let mut bytes = vec![0; LEN];
        machine
            .memory
            .read_slice(&mut bytes, GuestAddress(0))
            .unwrap();
        bytes
    });
    if found == expected {
        return None;
    }
    let address = (0..LEN).find(|&address| found[address] != expected[address])?;
    let end = (address + 16).min(LEN);
    native
        .memory
        .write_slice(&expected, GuestAddress(0))
        .unwrap();
    Some(format!(
        "memory at {address:#x}: native={:02x?} interpreter={:02x?}",
        &found[address..end],
        &expected[address..end]
    ))
}

fn sweep_chunk(
    mode: Mode,
    change: Change,
    seed: u64,
    work: &[(Map, Vec<u8>)],
) -> (Failures, usize) {
    let leads = leads(mode);
    let mut scout = Machine::new(mode);
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    let mut failures = Failures::new();
    let mut compared = 0;
    for (index, (map, encoding)) in work.iter().enumerate() {
        let mut random = Random(seed ^ (index as u64) << 20 ^ u64::from(encoding[0]));
        let Some(unprefixed) = with_random_registers(*map, encoding, &mut random) else {
            continue;
        };
        let prefixes = match change {
            Change::Registers => Vec::new(),
            Change::RegistersAndPrefixes => random_prefixes(mode, *map, &mut random),
        };
        let has_prefixes = !prefixes.is_empty();
        // The comparison looks for these properties behind known prefixes only.
        if has_prefixes
            && (is_string(&unprefixed)
                || host_deviates(&unprefixed)
                || unreliable_exceptions(&unprefixed) != 0)
        {
            continue;
        }
        let start = prefixes.len();
        let insn = [prefixes, unprefixed].concat();
        let Some(length) = retires(&mut scout, &insn).filter(|&length| length > start) else {
            continue;
        };
        let insn = &insn[..length];
        let operation = &insn[start..];
        let adjust = |machine: &mut Machine, state| {
            randomize(machine, state ^ seed);
            randomize_segments(machine, state ^ seed);
            unmask_exceptions(machine, state ^ seed);
        };
        let lead = choose(&mut random, &leads);
        let evaluated = lifted::evaluations();
        let interpreter = Reference::Interpreter;
        let Some(mut found) =
            check_behind(&mut native, &mut direct, lead, insn, &adjust, interpreter)
        else {
            continue;
        };
        compared += 1;
        let ran_operations = lifted::evaluations() != evaluated;
        if mode != Mode::Long {
            found.extend(low_memory_difference(&native, &direct));
        }
        if found.is_empty() && ran_operations && !handler_ignores_fields(operation) {
            // The interpreter ran the operations that native code comes from.
            // The handlers do not, but ignore the control bits of MXCSR.
            let adjust = |machine: &mut Machine, state| {
                adjust(machine, state);
                machine.cpu.mxcsr = 0x1F80;
            };
            let handlers = Reference::Handlers;
            found = check_behind(&mut native, &mut direct, lead, insn, &adjust, handlers)
                .unwrap_or_default();
            // Only native code has run an instruction that has no handler.
            low_memory_difference(&native, &direct);
        }
        if may_leave(*map, lead, operation) {
            found.retain(|text| !text.ends_with(HANDED_OVER));
        }
        if !found.is_empty() && found.iter().all(|text| text.ends_with(HANDED_OVER)) {
            // A store into a page that held code earlier exits.
            let mut machines = [Machine::new(mode), Machine::new(mode)];
            let [native, direct] = &mut machines;
            found =
                check_behind(native, direct, lead, insn, &adjust, interpreter).unwrap_or_default();
        }
        if !found.is_empty() {
            let examples = failures.entry(group(*map, operation)).or_default();
            if examples.len() < EXAMPLES {
                found.truncate(4);
                let found = found.join("; ");
                examples.push(format!("{insn:02x?} behind {lead:02x?}: {found}"));
            }
        }
    }
    (failures, compared)
}

/// Run `body` with native code for a processor of `level`, or for this host.
/// The host must have the extensions of `level`.
pub(super) fn on_level<R>(level: Option<HostLevel>, body: impl FnOnce() -> R) -> R {
    match level {
        Some(level) => with_host_level(level, body),
        None => body(),
    }
}

pub(super) fn host_name(level: Option<HostLevel>) -> String {
    level.map_or("this".into(), |level| format!("{level:?}"))
}

/// Whether `insn` of the census is a string instruction.
fn is_string(insn: &[u8]) -> bool {
    insn.iter()
        .find(|byte| !matches!(byte, 0x66 | 0x48 | 0xF2 | 0xF3))
        .is_some_and(|opcode| matches!(opcode, 0xA4..=0xA7 | 0xAA..=0xAF))
}

fn sweep(mode: Mode, change: Change, level: Option<HostLevel>) {
    let seed = setting("RAX_OPERAND_SEED", SEED);
    let stride = setting("RAX_OPERAND_STRIDE", STRIDE).max(1);
    let mut selection = Random(seed);
    let work: Vec<_> = Map::ALL
        .into_iter()
        .flat_map(|map| {
            generate(map, mode)
                .into_iter()
                .map(move |bytes| (map, bytes))
        })
        .filter(|_| selection.next() % stride == 0)
        .collect();
    let mut failures = Failures::new();
    let mut compared = 0;
    std::thread::scope(|scope| {
        let workers: Vec<_> = work
            .chunks(work.len().div_ceil(THREADS))
            .map(|chunk| {
                scope.spawn(move || on_level(level, || sweep_chunk(mode, change, seed, chunk)))
            })
            .collect();
        for worker in workers {
            let (found, count) = worker.join().unwrap();
            compared += count;
            for (name, examples) in found {
                failures.entry(name).or_default().extend(examples);
            }
        }
    });
    let name = match change {
        Change::Registers => "random-operands",
        Change::RegistersAndPrefixes => "random-prefixes",
    };
    println!(
        "[{name}] {} host={} seed={seed} stride={stride} compared={compared} failing groups={}",
        mode.name(),
        host_name(level),
        failures.len()
    );
    for (name, examples) in &failures {
        for example in examples {
            println!("{} differs {name}: {example}", mode.name());
        }
    }
    assert!(failures.is_empty());
    assert!(compared > 500, "{compared}");
}

/// Make the memory at RBX a valid operand of FXRSTOR, XRSTOR and LDMXCSR. The
/// rest of the image keeps its random content.
fn write_state_image(machine: &mut Machine, seed: u64) {
    /// Offsets of MXCSR and of the XSAVE header.
    const MXCSR: u64 = 24;
    const HEADER: u64 = 512;
    /// x87, SSE, AVX, the three AVX-512 components and PKRU.
    const COMPONENTS: u64 = 0x2E7;
    /// Masked and unmasked exceptions, with other rounding modes.
    const CONTROLS: [u32; 6] = [0x1F80, 0xFFC0, 0x7F81, 0x0000, 0x1F00, 0x1FBF];

    let mut random = Random(seed);
    let base = machine.mode.data();
    let mxcsr = choose(&mut random, &CONTROLS);
    let components = random.next() & COMPONENTS;
    let mut header = [0u8; 64];
    header[..8].copy_from_slice(&components.to_le_bytes());
    let memory = &machine.memory;
    memory.write_obj(mxcsr, GuestAddress(base)).unwrap();
    memory.write_obj(mxcsr, GuestAddress(base + MXCSR)).unwrap();
    memory
        .write_slice(&header, GuestAddress(base + HEADER))
        .unwrap();
}

/// Instructions that load whole register files, behind each of the [`leads`].
fn restore_state(mode: Mode) {
    const SEEDS: u64 = 24;
    // The operand is [RBX], in 16-bit code [BX].
    let base = if mode.is_16_bit() { 7 } else { 3 };
    let mut insns = vec![
        vec![0x0F, 0xAE, 0x08 | base], // FXRSTOR
        vec![0x0F, 0xAE, 0x10 | base], // LDMXCSR
        vec![0x0F, 0xAE, 0x28 | base], // XRSTOR
        vec![0xDD, 0x20 | base],       // FRSTOR
        vec![0xD9, 0x20 | base],       // FLDENV
    ];
    if mode == Mode::Long {
        insns.push(vec![0x48, 0x0F, 0xAE, 0x08 | base]); // FXRSTOR64
        insns.push(vec![0x48, 0x0F, 0xAE, 0x28 | base]); // XRSTOR64
    }
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    let mut failures = Vec::new();
    for lead in leads(mode) {
        for insn in &insns {
            let mut found = Vec::new();
            for seed in 0..SEEDS {
                let adjust = |machine: &mut Machine, state| {
                    randomize(machine, state ^ seed);
                    machine.cpu.regs.rax = u64::MAX;
                    machine.cpu.regs.rdx = 0;
                    write_state_image(machine, state ^ seed);
                };
                let interpreter = Reference::Interpreter;
                let compared =
                    check_behind(&mut native, &mut direct, lead, insn, &adjust, interpreter);
                found.extend(compared.expect("the loop compiles"));
            }
            // An operand that unmasks exceptions leaves native code.
            found.retain(|text| !text.ends_with(HANDED_OVER));
            if !found.is_empty() {
                let count = found.len();
                found.truncate(4);
                failures.push(format!(
                    "{insn:02x?} behind {lead:02x?}, {count} findings: {}",
                    found.join("; ")
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn restored_state_images_match_the_interpreter() {
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        restore_state(mode);
    }
}

#[test]
fn mode64_random_operands_match_the_interpreter() {
    sweep(Mode::Long, Change::Registers, None);
}

#[test]
fn mode32_random_operands_match_the_interpreter() {
    sweep(Mode::Protected32, Change::Registers, None);
}

#[test]
fn mode16_random_operands_match_the_interpreter() {
    sweep(Mode::Real16, Change::Registers, None);
}

#[test]
fn mode64_instructions_behind_random_prefixes_match_the_interpreter() {
    sweep(Mode::Long, Change::RegistersAndPrefixes, None);
}

#[test]
fn mode32_instructions_behind_random_prefixes_match_the_interpreter() {
    sweep(Mode::Protected32, Change::RegistersAndPrefixes, None);
}

#[test]
fn mode16_instructions_behind_random_prefixes_match_the_interpreter() {
    sweep(Mode::Real16, Change::RegistersAndPrefixes, None);
}

/// An access that hits the inline TLB stores no general register to the state.
/// The instructions here compute in host registers behind such an access, and
/// must not take the other guest registers from the state.
#[test]
fn scalar_memory_operands_keep_changed_registers() {
    let insns: [(&str, &[u8]); 18] = [
        ("andn rdx, rcx, [rbx]", &[0xC4, 0xE2, 0xF0, 0xF2, 0x13]),
        ("blsr rcx, [rbx]", &[0xC4, 0xE2, 0xF0, 0xF3, 0x0B]),
        ("blsmsk ebp, [rbx]", &[0xC4, 0xE2, 0x50, 0xF3, 0x13]),
        ("blsi rax, [rbx]", &[0xC4, 0xE2, 0xF8, 0xF3, 0x1B]),
        ("bzhi rdi, [rbx], rcx", &[0xC4, 0xE2, 0xF0, 0xF5, 0x3B]),
        ("bextr rbp, [rbx], rdx", &[0xC4, 0xE2, 0xE8, 0xF7, 0x2B]),
        ("pdep rsi, rcx, [rbx]", &[0xC4, 0xE2, 0xF3, 0xF5, 0x33]),
        ("pext rdx, rax, [rbx]", &[0xC4, 0xE2, 0xFA, 0xF5, 0x13]),
        ("rorx rcx, [rbx], 5", &[0xC4, 0xE3, 0xFB, 0xF0, 0x0B, 5]),
        ("mulx rbp, rcx, [rbx]", &[0xC4, 0xE2, 0xF3, 0xF6, 0x2B]),
        ("mulx rdi, rcx, [rbx]", &[0xC4, 0xE2, 0xF3, 0xF6, 0x3B]),
        ("shlx rbp, [rbx], rcx", &[0xC4, 0xE2, 0xF1, 0xF7, 0x2B]),
        ("sarx rax, [rbx], rbp", &[0xC4, 0xE2, 0xD2, 0xF7, 0x03]),
        ("shrx edx, [rbx], edi", &[0xC4, 0xE2, 0x43, 0xF7, 0x13]),
        ("blcfill rbp, [rbx]", &[0x8F, 0xE9, 0xD0, 0x01, 0x0B]),
        (
            "bextr rbp, [rbx], 0x804",
            &[0x8F, 0xEA, 0xF8, 0x10, 0x2B, 4, 8, 0, 0],
        ),
        ("movrs rbp, [rbx]", &[0x48, 0x0F, 0x38, 0x8B, 0x2B]),
        (
            "{nf} ror rax, [rbx], 1",
            &[0x62, 0xF4, 0xFC, 0x1C, 0xC1, 0x0B, 1],
        ),
    ];
    let change_rbx = leads(Mode::Long)
        .into_iter()
        .find(|lead| lead.starts_with(&[0x48, 0x8D]))
        .expect("one of the leads is LEA");
    let mut failures = Vec::new();
    // The host has the instructions, or native code computes the results.
    for level in [None, Some(REDUCED)] {
        on_level(level, || {
            let mut native = Machine::new(Mode::Long);
            let mut direct = Machine::new(Mode::Long);
            for (name, insn) in insns {
                let found = check_behind(
                    &mut native,
                    &mut direct,
                    change_rbx,
                    insn,
                    &randomize,
                    Reference::Interpreter,
                );
                let found = found.expect("the loop compiles");
                if let Some(first) = found.first() {
                    failures.push(format!("{name} on {}: {first}", host_name(level)));
                }
            }
        });
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A callout in front of MOV CR3 returns to native code, although the CR3 of the
/// previous run had other translations.
#[test]
fn a_control_register_write_runs_behind_a_callout() {
    const MOV_CR3_RBX: [u8; 3] = [0x0F, 0x22, 0xDB];

    with_host_level(REDUCED, || {
        for lead in leads(Mode::Long) {
            let mut native = Machine::new(Mode::Long);
            let mut direct = Machine::new(Mode::Long);
            let interpreter = Reference::Interpreter;
            let found = check_behind(
                &mut native,
                &mut direct,
                lead,
                &MOV_CR3_RBX,
                &|_, _| {},
                interpreter,
            );
            assert_eq!(found, Some(Vec::new()), "behind {lead:02x?}");
        }
    });
}

const REGISTER_PAIRS: [(&str, [u8; 6]); 4] = [
    ("push2 rax, rcx", [0x62, 0xF4, 0x7C, 0x18, 0xFF, 0xF1]),
    ("push2p rax, rcx", [0x62, 0xF4, 0xFC, 0x18, 0xFF, 0xF1]),
    ("pop2 rax, rcx", [0x62, 0xF4, 0x7C, 0x18, 0x8F, 0xC1]),
    ("pop2p rax, rcx", [0x62, 0xF4, 0xFC, 0x18, 0x8F, 0xC1]),
];

/// PUSH2 and POP2 raise #GP(0) for a stack that is not aligned to 16 bytes.
#[test]
fn a_register_pair_needs_an_aligned_stack() {
    const NOP: &[u8] = &[0x90];
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let mut failures = Vec::new();
    for (name, insn) in REGISTER_PAIRS {
        for distance in 0..=16 {
            let misalign = |machine: &mut Machine, _| {
                machine.cpu.regs.rsp = machine.mode.data() + 0x100 + distance;
            };
            let interpreter = Reference::Interpreter;
            let found = check_behind(&mut native, &mut direct, NOP, &insn, &misalign, interpreter);
            let found = found.expect("the loop compiles");
            if let Some(first) = found.first() {
                failures.push(format!("{name} with RSP + {distance}: {first}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// An access can leave the guest flags in a slot of the stack for the next one.
/// The first PUSH2 or POP2 on a page calls a helper that takes them from the
/// host.
#[test]
fn a_register_pair_on_the_stack_keeps_the_flags_behind_an_access() {
    // MOV AL, [RBX]; MOV [RBX], AL; POP RCX, POP RCX.
    let accesses: [&[u8]; 3] = [&[0x8A, 0x03], &[0x88, 0x03], &[0x59, 0x59]];
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let mut failures = Vec::new();
    for (name, insn) in REGISTER_PAIRS {
        for lead in accesses {
            let interpreter = Reference::Interpreter;
            let found = check_behind(
                &mut native,
                &mut direct,
                lead,
                &insn,
                &|_, _| {},
                interpreter,
            );
            let found = found.expect("the loop compiles");
            if let Some(first) = found.first() {
                failures.push(format!("{name} behind {lead:02x?}: {first}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Processors without AVX run VEX, XOP and EVEX instructions as sequences of SSE
/// instructions, and have other code for the instructions of BMI1, BMI2 and
/// LZCNT.
#[cfg(target_arch = "x86_64")]
#[test]
fn mode64_random_operands_match_the_interpreter_without_avx() {
    sweep(Mode::Long, Change::Registers, Some(REDUCED));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn mode32_random_operands_match_the_interpreter_without_avx() {
    sweep(Mode::Protected32, Change::Registers, Some(REDUCED));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn mode16_random_operands_match_the_interpreter_without_avx() {
    sweep(Mode::Real16, Change::Registers, Some(REDUCED));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn mode64_instructions_behind_random_prefixes_match_the_interpreter_without_avx() {
    sweep(Mode::Long, Change::RegistersAndPrefixes, Some(REDUCED));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn mode32_instructions_behind_random_prefixes_match_the_interpreter_without_avx() {
    let change = Change::RegistersAndPrefixes;
    sweep(Mode::Protected32, change, Some(REDUCED));
}

#[cfg(target_arch = "aarch64")]
#[test]
fn mode64_random_operands_match_the_interpreter_without_afp() {
    sweep(Mode::Long, Change::Registers, Some(REDUCED));
}
