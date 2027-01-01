//! Vector, floating-point, MMX and x87 instructions with arbitrary operands.
//!
//! The census starts every instruction from the same small integers in the vector
//! registers, from the reset value of MXCSR and with an empty x87 stack. Here
//! the registers hold floating-point boundary values and random bits, MXCSR
//! selects any rounding and flushing mode, and the x87 stack is filled. Register
//! numbers vary as well, so that operands alias.
//!
//! The tests check every [`DEFAULT_STRIDE`]th encoding. `RAX_VECTOR_STRIDE=1`
//! checks all of them, and `RAX_VECTOR_SEED` replaces the seed. `RAX_VECTOR_MAP`
//! limits a run to one opcode map.

use std::collections::BTreeMap;

use rax_core::extensions::aarch64::{Extensions, without};
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::x86_64::{X86_64Lifter, X86LiftMode};
use rax_smir::lift::{LiftContext, SmirLifter};
use rax_smir::lower::aarch64::{is_x86_vector_op, without_afp_for_test};
use vm_memory::{Bytes, GuestAddress};

use super::super::census::differential::{Random, check_from};
use super::super::census::encodings::{Map, generate};
use super::super::census::group;
use super::super::census::machine::{Direct, Machine, Mode};

pub(super) const SEED: u64 = 0x7665_6374_6f72;
/// Operand forms repeat with even distances, so an odd stride meets each group.
const DEFAULT_STRIDE: usize = 23;
const THREADS: usize = 4;
/// Exception masks of MXCSR.
const MXCSR_MASKS: u32 = 0x1F80;
/// Rounding control, FTZ and DAZ.
const MXCSR_MODES: u32 = 0xE040;
/// Exception flags of the x87 status word, and their masks in the control word.
const X87_EXCEPTIONS: u16 = 0x3F;
/// ES and B, which are set while an unmasked x87 exception is pending.
const X87_ERROR_SUMMARY: u16 = 1 << 7;
const X87_BUSY: u16 = 1 << 15;

const SINGLES: [u32; 24] = [
    0,
    0x8000_0000,
    0x3F80_0000,
    0xBF80_0000,
    0x7F80_0000,
    0xFF80_0000,
    0x7FC0_1234,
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
    0x3380_0000,
    0x4B00_0001,
    0x477F_E000,
    0x3880_0000,
];

const DOUBLES: [u64; 24] = [
    0,
    0x8000_0000_0000_0000,
    0x3FF0_0000_0000_0000,
    0xBFF0_0000_0000_0000,
    0x7FF0_0000_0000_0000,
    0xFFF0_0000_0000_0000,
    0x7FF8_0000_0000_1234,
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
    0x3810_0000_0000_0000,
    0x36A0_0000_0000_0000,
    0x4330_0000_0000_0001,
    0x4004_0000_0000_0000,
];

pub(super) fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |text| {
        text.parse().expect("the setting is a decimal number")
    })
}

/// How native code gets the results of x86 floating-point instructions.
#[derive(Clone, Copy, Debug)]
pub(super) enum Arithmetic {
    /// With all features of the host.
    Host,
    /// As on a host without FEAT_AFP, where native code checks the operands and
    /// the results.
    WithoutAfp,
    /// As on an Armv8.0 host, which also lacks the instructions that round to the
    /// integers of a certain size.
    Armv8,
}

impl Arithmetic {
    /// Compile and run regions in `test`, which must not start threads.
    pub(super) fn run<T>(self, test: impl FnOnce() -> T) -> T {
        match self {
            Self::Host => test(),
            Self::WithoutAfp => without_afp_for_test(test),
            Self::Armv8 => without(Extensions::OPTIONAL, test),
        }
    }
}

/// Content of one register or of a part of the memory.
#[derive(Clone, Copy)]
enum Lanes {
    Random,
    Integers,
    Single,
    Double,
    /// Numbers of moderate size.
    Ordinary,
    /// In-range indexes of gathers and scatters.
    Small,
}

impl Lanes {
    fn choose(random: &mut Random) -> Self {
        match random.next() % 8 {
            0 => Self::Random,
            1 => Self::Integers,
            2 | 3 => Self::Single,
            4 | 5 => Self::Double,
            6 => Self::Ordinary,
            _ => Self::Small,
        }
    }

    fn word(self, random: &mut Random) -> u64 {
        match self {
            Self::Random => random.next(),
            Self::Integers => random.operand(),
            Self::Single => {
                let choice = random.next();
                let lane = |bits: u64| u64::from(SINGLES[bits as usize % SINGLES.len()]);
                lane(choice & 0xFFFF) | lane(choice >> 32 & 0xFFFF) << 32
            }
            Self::Double => DOUBLES[random.next() as usize % DOUBLES.len()],
            Self::Ordinary => (random.next() & 0x83FF_FFFF_83FF_FFFF) | 0x3C00_0000_3C00_0000,
            Self::Small => random.next() & 0x0000_003F_0000_003F,
        }
    }

    fn array<const N: usize>(random: &mut Random) -> [u64; N] {
        let lanes = Self::choose(random);
        std::array::from_fn(|_| lanes.word(random))
    }
}

/// Fill everything that a vector or x87 instruction reads besides the
/// general-purpose registers. MXCSR selects any mode, and one value in eight
/// leaves some of the exceptions unmasked.
pub(super) fn randomize(machine: &mut Machine, seed: u64) {
    let mut random = Random(seed ^ setting("RAX_VECTOR_SEED", SEED));
    let random = &mut random;
    let data: Vec<u8> = (0..0x20)
        .flat_map(|_| Lanes::array::<8>(random))
        .flat_map(u64::to_le_bytes)
        .collect();
    let start = GuestAddress(machine.mode.data());
    machine.memory.write_slice(&data, start).unwrap();

    let cpu = &mut machine.cpu;
    let regs = &mut cpu.regs;
    for index in 0..16 {
        let value: [u64; 8] = Lanes::array(random);
        regs.xmm[index].copy_from_slice(&value[..2]);
        regs.ymm_high[index].copy_from_slice(&value[2..4]);
        regs.zmm_high[index].copy_from_slice(&value[4..]);
        regs.zmm_ext[index] = Lanes::array(random);
    }
    regs.k = std::array::from_fn(|_| match random.next() % 4 {
        0 => 0,
        1 => u64::MAX,
        _ => random.next(),
    });
    for value in &mut regs.mm {
        [*value] = Lanes::array(random);
    }
    cpu.mxcsr = MXCSR_MASKS | (random.next() as u32 & (MXCSR_MODES | 0x3F));
    let choice = random.next();
    if choice % 2 == 0 {
        cpu.mxcsr &= !0x8040;
    }
    if choice >> 8 & 7 == 0 {
        cpu.mxcsr &= !((choice >> 16) as u32 & MXCSR_MASKS);
    }
    randomize_x87(machine, random);
    if random.next() % 8 == 0 {
        disable_state(machine, random.next());
    }
}

/// [`randomize`] without an enable bit, which is another one for each of the
/// four states of an instruction and for consecutive instructions.
fn randomize_without_registers(machine: &mut Machine, seed: u64) {
    randomize(machine, seed);
    let (pc, state) = (seed & 0xFFFF_FFFF, seed >> 48);
    disable_state(machine, pc / 64 * 4 + state);
}

/// Take away an enable bit of vector registers or of the x87.
fn disable_state(machine: &mut Machine, choice: u64) {
    const MP: u64 = 1 << 1;
    const EM: u64 = 1 << 2;
    const TS: u64 = 1 << 3;
    const OSFXSR: u64 = 1 << 9;
    const OSXSAVE: u64 = 1 << 18;
    let cpu = &mut machine.cpu;
    match choice % 8 {
        0 => cpu.sregs.cr0 |= TS,
        1 => cpu.sregs.cr0 |= EM,
        2 => cpu.sregs.cr0 |= TS | EM,
        3 => cpu.sregs.cr0 = (cpu.sregs.cr0 | TS) & !MP,
        4 => cpu.sregs.cr4 &= !OSFXSR,
        5 => cpu.sregs.cr4 &= !OSXSAVE,
        6 => cpu.xcr0 = 0b011,
        _ => cpu.xcr0 = 0b111,
    }
}

fn randomize_x87(machine: &mut Machine, random: &mut Random) {
    let fpu = &mut machine.cpu.fpu;
    // Precision and rounding control. One value in eight leaves some of the
    // exceptions unmasked, and those of them that are set are then pending.
    let precision = [0x300, 0x300, 0x200, 0][random.next() as usize % 4];
    let rounding = [0, 0, 0, 0x400, 0x800, 0xC00][random.next() as usize % 6];
    fpu.control_word = 0x7F | precision | rounding;
    fpu.status_word = random.next() as u16 & 0x7F7F;
    let choice = random.next();
    if choice % 8 == 0 {
        let unmasked = (choice >> 8) as u16 & X87_EXCEPTIONS;
        fpu.control_word &= !unmasked;
        if choice >> 16 & 1 == 0 {
            fpu.status_word &= !unmasked;
        }
        if fpu.status_word & unmasked != 0 {
            fpu.status_word |= X87_ERROR_SUMMARY | X87_BUSY;
        }
    }
    fpu.top = (fpu.status_word >> 11) as u8 & 7;
    fpu.instr_ptr = random.next() & 0xFFFF_FFFF;
    fpu.data_ptr = random.next() & 0xFFFF_FFFF;
    fpu.last_opcode = random.next() as u16 & 0x7FF;
    let empty = match random.next() % 4 {
        0 => random.next() as u8,
        1 | 2 => 1 << (fpu.top.wrapping_sub(1) & 7),
        _ => 0,
    };
    fpu.tag_word = 0;
    for (index, register) in fpu.st.iter_mut().enumerate() {
        let choice = random.next();
        let exponent = match choice % 8 {
            0 => [0, 0x7FFF, 0x4000, 0x401E, 0x403E, 0x3FBF][(choice >> 8) as usize % 6],
            1 => (choice >> 16) as u16 & 0x7FFF,
            _ => 0x3FFF - 20 + (choice >> 8) as u16 % 40,
        };
        let sign = (choice >> 48) as u16 & 0x8000;
        let mut significand = random.next();
        if choice >> 32 & 3 == 0 {
            significand = 1 << 62;
        }
        if exponent != 0 {
            significand |= 1 << 63;
        } else {
            significand &= !(1 << 63);
        }
        register[..8].copy_from_slice(&significand.to_le_bytes());
        register[8..].copy_from_slice(&(exponent | sign).to_le_bytes());
        let tag = match (empty >> index & 1, exponent) {
            (1, _) => 3,
            (_, 0) if significand == 0 => 1,
            (_, 0 | 0x7FFF) => 2,
            _ => 0,
        };
        fpu.tag_word |= tag << (2 * index);
    }
}

fn lift_mode(mode: Mode) -> X86LiftMode {
    match mode {
        Mode::Long => X86LiftMode::Mode64,
        Mode::Protected32 => X86LiftMode::Mode32,
        Mode::Real16 | Mode::Virtual8086 => X86LiftMode::Mode16,
    }
}

pub(super) fn is_vector_instruction(mode: Mode, bytes: &[u8]) -> bool {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(lift_mode(mode));
    lifter.set_interpreter_frontiers(true);
    let mut context = LiftContext::new(SourceArch::X86_64);
    lifter
        .lift_insn(0x1000, bytes, &mut context)
        .is_ok_and(|lifted| lifted.ops.iter().any(is_x86_vector_op))
}

/// Position of ModR/M in an encoding of the census.
pub(super) fn modrm_index(map: Map, insn: &[u8]) -> Option<usize> {
    let escape = || insn.iter().position(|byte| *byte == 0x0F);
    match map {
        Map::TwoByte => escape().map(|index| index + 2),
        Map::ThreeByte38 | Map::ThreeByte3A => escape().map(|index| index + 3),
        Map::X87 => Some(1),
        Map::ThreeDNow => Some(2),
        Map::Rex2 => Some(3),
        Map::Vex | Map::Xop => Some(4),
        Map::Evex => Some(5),
        _ => None,
    }
}

/// `encoding` with other registers, another opmask and another rounding mode,
/// as far as the prefix has fields for them.
pub(super) fn variant(mode: Mode, map: Map, encoding: &[u8], random: &mut Random) -> Vec<u8> {
    let mut insn = encoding.to_vec();
    let choice = random.next();
    let Some(modrm) = modrm_index(map, &insn) else {
        return insn;
    };
    match map {
        Map::Vex | Map::Xop => {
            if mode == Mode::Long {
                insn[1] ^= choice as u8 & 0x80;
            }
            if choice >> 16 & 1 != 0 {
                insn[2] ^= (choice >> 24) as u8 & if mode == Mode::Long { 0x78 } else { 0x38 };
            }
        }
        Map::Evex => {
            if mode == Mode::Long {
                // R and R', and V' for the first source.
                insn[1] ^= choice as u8 & 0x90;
                insn[3] ^= (choice >> 8) as u8 & 0x08;
            }
            if choice >> 16 & 1 != 0 {
                insn[2] ^= (choice >> 24) as u8 & if mode == Mode::Long { 0x78 } else { 0x38 };
            }
            if insn[3] & 7 != 0 {
                insn[3] = (insn[3] & !7) | ((choice >> 32) as u8 % 7 + 1);
            }
            if insn[3] & 0x10 != 0 && insn[modrm] >> 6 == 3 && choice >> 52 & 3 == 0 {
                // {rz-sae}, which has the reserved vector length.
                insn[3] |= 0x60;
            }
        }
        // ModR/M is a part of the opcode.
        Map::X87 => return insn,
        _ => {}
    }
    if insn[modrm] >> 6 == 3 {
        // The reg field can be a part of the opcode, so only r/m changes.
        insn[modrm] = (insn[modrm] & !7) | ((choice >> 40) as u8 & 7);
        if choice >> 44 & 3 == 0 {
            insn[modrm] = 0xC0 | (choice >> 48) as u8 & 0x3F;
        }
    }
    insn
}

pub(super) fn maps() -> Vec<Map> {
    let wanted = std::env::var("RAX_VECTOR_MAP").ok();
    [
        Map::TwoByte,
        Map::ThreeByte38,
        Map::ThreeByte3A,
        Map::X87,
        Map::ThreeDNow,
        Map::Vex,
        Map::Xop,
        Map::Evex,
        Map::Rex2,
    ]
    .into_iter()
    .filter(|map| wanted.as_ref().is_none_or(|name| name == map.name()))
    .collect()
}

type Failures = BTreeMap<String, (usize, String)>;

/// Change of the state in front of an instruction, with a seed.
type Adjustment = fn(&mut Machine, u64);

fn sweep_chunk(mode: Mode, chunk: &[(Map, Vec<u8>)], adjustment: Adjustment) -> (Failures, usize) {
    let mut scout = Machine::new(mode);
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    let mut failures = Failures::new();
    let mut compared = 0;
    let seed = setting("RAX_VECTOR_SEED", SEED);
    for (map, encoding) in chunk {
        if !is_vector_instruction(mode, encoding) {
            continue;
        }
        let bytes = u64::from_le_bytes(encoding[..8].try_into().unwrap());
        let mut random = Random(bytes ^ seed);
        for variation in 0..2 {
            let insn = if variation == 0 {
                encoding.clone()
            } else {
                variant(mode, *map, encoding, &mut random)
            };
            let Direct::Retired(length @ 1..=15) = scout.step(&insn) else {
                continue;
            };
            let insn = &insn[..(length as usize).min(insn.len())];
            let Some(found) = check_from(&mut native, &mut direct, insn, &adjustment) else {
                continue;
            };
            compared += 1;
            if let Some(first) = found.first() {
                let entry = failures
                    .entry(group(*map, insn))
                    .or_insert_with(|| (0, format!("{insn:02x?} {first}")));
                entry.0 += found.len();
            }
        }
    }
    (failures, compared)
}

fn sweep(mode: Mode, arithmetic: Arithmetic, adjustment: Adjustment) {
    let stride = setting("RAX_VECTOR_STRIDE", DEFAULT_STRIDE as u64) as usize;
    let work: Vec<(Map, Vec<u8>)> = maps()
        .into_iter()
        .flat_map(|map| {
            generate(map, mode)
                .into_iter()
                .step_by(stride)
                .map(move |bytes| (map, bytes))
        })
        .collect();
    let mut failures = Failures::new();
    let mut compared = 0;
    std::thread::scope(|scope| {
        let workers: Vec<_> = work
            .chunks(work.len().div_ceil(THREADS).max(1))
            .map(|chunk| {
                scope.spawn(move || arithmetic.run(|| sweep_chunk(mode, chunk, adjustment)))
            })
            .collect();
        for worker in workers {
            let (found, count) = worker.join().unwrap();
            compared += count;
            failures.extend(found);
        }
    });
    println!(
        "[vectors] {} {arithmetic:?} stride={stride} seed={:#x} compared={compared} \
         failing groups={}",
        mode.name(),
        setting("RAX_VECTOR_SEED", SEED),
        failures.len()
    );
    for (group, (count, example)) in &failures {
        println!(
            "{} differs {group} ({count} differences): {example}",
            mode.name()
        );
    }
    assert!(failures.is_empty());
    assert!(compared > 0);
}

#[test]
fn mode64_vector_operands_match_the_interpreter() {
    sweep(Mode::Long, Arithmetic::Host, randomize);
}

#[test]
fn mode32_vector_operands_match_the_interpreter() {
    sweep(Mode::Protected32, Arithmetic::Host, randomize);
}

#[test]
fn mode16_vector_operands_match_the_interpreter() {
    sweep(Mode::Real16, Arithmetic::Host, randomize);
}

#[test]
fn mode64_vector_operands_match_the_interpreter_without_afp() {
    sweep(Mode::Long, Arithmetic::WithoutAfp, randomize);
}

#[test]
fn mode64_vector_operands_match_the_interpreter_on_armv8() {
    sweep(Mode::Long, Arithmetic::Armv8, randomize);
}

/// Native code has to leave an instruction to the interpreter if a control
/// register makes it raise #UD or #NM.
#[test]
fn mode64_unavailable_registers_match_the_interpreter() {
    sweep(Mode::Long, Arithmetic::Host, randomize_without_registers);
}

#[test]
fn mode32_unavailable_registers_match_the_interpreter() {
    sweep(
        Mode::Protected32,
        Arithmetic::Host,
        randomize_without_registers,
    );
}
