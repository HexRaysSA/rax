//! Every A64 encoding with generated operands: what native code does with one
//! instruction must be what the interpreter does with it.
//!
//! The bit patterns come from the `__opcode` lines of Arm's ASL. Native code
//! that retires nothing must leave the CPU and its memory unchanged.

use std::collections::BTreeMap;

use super::*;
use crate::aarch64::execute::math::{mask_fpcr, mask_fpsr};
use crate::aarch64::jit::A64_JIT_HOT_THRESHOLD;

const ASL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../docs/architecture/arm/asl/arm_instrs.asl"
);
/// Words per encoding, unless `RAX_A64_JIT_SWEEP_WORDS` is set.
const WORDS_PER_ENCODING: u64 = 6;
/// Upper limit of the instructions that one native run retires.
const BUDGET: u64 = 64;
/// PSTATE.BTYPE as `pstate_bits` reports it. It has no effect without FEAT_BTI,
/// and native code leaves it zero.
const BTYPE: u64 = 0b11 << 10;

/// SplitMix64, so that a seed gives the same words everywhere.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len() as u64) as usize]
    }
}

/// The fixed bits of one A64 encoding.
struct Encoding {
    name: String,
    mask: u32,
    value: u32,
}

impl Encoding {
    /// A word of this encoding. Register fields often hold 31 or repeat another
    /// one. Some words have a wrong fixed bit, which mostly makes them
    /// unallocated.
    fn word(&self, random: &mut Random) -> u32 {
        let mut word = random.next() as u32;
        for shift in [0, 5, 16] {
            match random.below(8) {
                0 => word |= 31 << shift,
                1 | 2 => {
                    let other = word >> random.pick(&[0, 5, 10, 16]) & 31;
                    word = word & !(31 << shift) | other << shift;
                }
                _ => {}
            }
        }
        word = word & !self.mask | self.value;
        if random.below(8) == 0 {
            word ^= 1 << random.below(32);
        }
        word
    }
}

fn a64_encodings() -> Vec<Encoding> {
    let source = std::fs::read_to_string(ASL).unwrap();
    let mut encodings = Vec::new();
    let mut name = "";
    let mut a64 = false;
    for line in source.lines().map(str::trim) {
        if let Some(value) = line.strip_prefix("__encoding ") {
            name = value;
        } else if let Some(value) = line.strip_prefix("__instruction_set ") {
            a64 = value == "A64";
        } else if let Some(pattern) = line.strip_prefix("__opcode ")
            && a64
        {
            let (mut mask, mut value) = (0, 0);
            for bit in pattern.bytes().filter(|bit| b"01x".contains(bit)) {
                mask = mask << 1 | u32::from(bit != b'x');
                value = value << 1 | u32::from(bit == b'1');
            }
            encodings.push(Encoding {
                name: name.to_string(),
                mask,
                value,
            });
        }
    }
    encodings
}

fn general_register(random: &mut Random) -> u64 {
    const PAGES: [u64; 5] = [
        USER_DATA,
        KERNEL_DATA,
        USER_READ_ONLY,
        STACK + 0x800,
        OTHER_DATA,
    ];
    match random.below(8) {
        0..=2 => random.pick(&PAGES) + random.below(0x100) * 16,
        3 => random.pick(&PAGES) + random.below(0x1000),
        4 => random.below(80),
        5 => random.below(80).wrapping_neg(),
        6 => random.pick(&[
            0,
            u64::MAX,
            1 << 63,
            i64::MAX as u64,
            1 << 31,
            0x7fff_ffff,
            0xffff_ffff,
            0x5555_5555_5555_5555,
        ]),
        _ => random.next(),
    }
}

/// One floating-point value of `bits` bits, mostly a special one.
fn element(random: &mut Random, bits: u32) -> u64 {
    let (exponent, fraction) = match bits {
        16 => (5, 10),
        32 => (8, 23),
        _ => (11, 52),
    };
    let ones = (1u64 << exponent) - 1;
    let sign = random.below(2) << (bits - 1);
    let small = random.below(1 << 8);
    let quiet = 1u64 << (fraction - 1);
    sign | match random.below(10) {
        0 => 0,
        1 => ones << fraction,
        2 => ones << fraction | quiet | small,
        3 => ones << fraction | small.max(1),
        4 => small,
        5 => (1 << fraction) - 1,
        6 => (ones - 1) << fraction | ((1 << fraction) - 1),
        7 => (ones >> 1) << fraction,
        8 => ((ones >> 1) + random.below(8)) << fraction | random.next() & ((1 << fraction) - 1),
        _ => random.next() & (u64::MAX >> (64 - bits)) & !(1 << (bits - 1)),
    }
}

fn vector_register(random: &mut Random) -> u128 {
    let bits = random.pick(&[16, 32, 64, 64]);
    let mut value = 0;
    for shift in (0..128).step_by(bits as usize) {
        value |= u128::from(element(random, bits)) << shift;
    }
    value
}

/// A CPU that runs native code or only the interpreter, and its data memory.
struct Side {
    cpu: AArch64Cpu,
    pages: Vec<u8>,
}

impl Side {
    fn new(setup: Setup, jit: bool) -> Self {
        let cpu = setup.cpu(&[], jit);
        let mut pages = vec![0; (VECTORS - USER_DATA) as usize];
        cpu.memory.read(PHYSICAL + USER_DATA, &mut pages).unwrap();
        Self { cpu, pages }
    }

    /// Put `word` at the PC and fill the registers from `seed`.
    fn prepare(&mut self, word: u32, el: u8, seed: u64) {
        let random = &mut Random(seed);
        let cpu = &mut self.cpu;
        cpu.memory.write(PHYSICAL + USER_DATA, &self.pages).unwrap();
        cpu.memory.write_u32(PHYSICAL + CODE, word).unwrap();
        cpu.clear_jit_cache();
        cpu.clear_exclusive_monitor();
        cpu.current_el = el;
        cpu.sp_sel = el != 0;
        cpu.btype = 0;
        cpu.nzcv = random.below(16) as u8;
        for index in 0..31 {
            cpu.set_x(index, general_register(random));
        }
        for index in 0..32 {
            cpu.set_simd(index, vector_register(random));
        }
        // Only FZ and FZ16. Native code follows the other controls, but the
        // interpreter ignores DN, and AHP in some conversions, and rounds twice
        // in the directed modes.
        let flush = [0, 1 << 19, 1 << 24, 1 << 24 | 1 << 19];
        cpu.fpcr = mask_fpcr(flush[random.below(4) as usize]);
        cpu.fpsr = mask_fpsr(if random.below(2) == 0 { 0 } else { 1 << 27 });
        cpu.set_current_sp(STACK + 0x800);
        cpu.set_pc(CODE);
    }

    fn state(&self) -> Vec<(String, u128)> {
        let cpu = &self.cpu;
        let mut state = vec![
            ("PC".to_string(), cpu.get_pc().into()),
            ("SP".to_string(), cpu.current_sp().into()),
            ("EL".to_string(), cpu.current_el.into()),
            ("PSTATE".to_string(), (cpu.pstate_bits() & !BTYPE).into()),
            ("ESR".to_string(), cpu.sysregs.el1.esr.into()),
            ("FPCR".to_string(), cpu.fpcr.into()),
            ("FPSR".to_string(), cpu.fpsr.into()),
        ];
        let general = cpu.x.iter().enumerate();
        state.extend(general.map(|(index, &value)| (format!("X{index}"), value.into())));
        let vector = cpu.v.iter().enumerate();
        state.extend(vector.map(|(index, &value)| (format!("V{index}"), value)));
        state
    }

    fn memory(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.pages.len()];
        self.cpu
            .memory
            .read(PHYSICAL + USER_DATA, &mut bytes)
            .unwrap();
        bytes
    }
}

/// What differs between the two CPUs, or `None` if nothing does.
fn difference(native: &Side, direct: &Side) -> Option<String> {
    let mut parts = Vec::new();
    for ((name, native), (_, direct)) in native.state().into_iter().zip(direct.state()) {
        if native != direct {
            parts.push(format!("{name} {native:#x} instead of {direct:#x}"));
        }
    }
    let (native, direct) = (native.memory(), direct.memory());
    if let Some(offset) = (0..native.len()).find(|&at| native[at] != direct[at]) {
        parts.push(format!("memory at {:#x}", USER_DATA + offset as u64));
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

#[test]
fn native_code_matches_the_interpreter_for_every_encoding() {
    let covered = sweep(Setup::at(1).sctlr, |cpu| cpu.jit_try_multi_block(BUDGET));
    assert!(covered >= 400, "only {covered} encodings ran natively");
}

#[test]
fn the_instruction_sized_tier_matches_the_interpreter_for_every_encoding() {
    // This tier compiles no memory access while SP is checked.
    let covered = sweep(SCTLR_M, |cpu| {
        cpu.jit.hot.insert(CODE, A64_JIT_HOT_THRESHOLD - 1);
        let ran = cpu.jit_step_bounded();
        if let Some(fault) = cpu.execution.native_fault.take() {
            cpu.deliver_fault(fault).unwrap();
        }
        u64::from(ran)
    });
    assert!(covered >= 400, "only {covered} encodings ran natively");
}

/// Compare `run_native`, which returns the number of instructions that it
/// attempted, with the interpreter. Returns how many encodings ran natively.
fn sweep(sctlr: u64, run_native: impl Fn(&mut AArch64Cpu) -> u64) -> u64 {
    let encodings = a64_encodings();
    assert_eq!(encodings.len(), 1652);
    let words = setting("RAX_A64_JIT_SWEEP_WORDS", WORDS_PER_ENCODING);
    let seed = setting("RAX_A64_JIT_SWEEP_SEED", 0);

    let setups = [
        AArch64Config::v8_0(),
        AArch64Config::v8_2(),
        AArch64Config::v9_0(),
    ]
    .map(|config| Setup {
        features: config.features,
        sctlr,
        ..Setup::at(1)
    });
    let mut sides = setups.map(|setup| [true, false].map(|jit| Side::new(setup, jit)));

    let mut random = Random(seed);
    let mut compared = 0;
    let mut covered = 0;
    let mut failures = BTreeMap::<&str, (u64, String)>::new();
    for encoding in &encodings {
        let mut ran = false;
        for index in 0..words {
            let word = encoding.word(&mut random);
            let state_seed = random.next();
            let el = random.below(2) as u8;
            let config = index as usize % setups.len();
            let [native, direct] = &mut sides[config];
            native.prepare(word, el, state_seed);
            let attempts = run_native(&mut native.cpu);
            direct.prepare(word, el, state_seed);
            for _ in 0..attempts {
                direct.cpu.step_system().unwrap();
            }
            compared += u64::from(attempts != 0);
            ran |= attempts != 0;
            if let Some(difference) = difference(native, direct) {
                let failure = failures.entry(&encoding.name).or_insert_with(|| {
                    direct.prepare(word, el, state_seed);
                    let [n, m] = [5, 16].map(|field| direct.cpu.v[(word >> field) as usize & 31]);
                    let first = format!(
                        "{word:#010x} at EL{el}, configuration {config}, \
                         {attempts} instructions, FPCR {:#x}, Vn {n:#x}, Vm {m:#x}: {difference}",
                        direct.cpu.fpcr
                    );
                    (0, first)
                });
                failure.0 += 1;
                let setup = setups[config];
                sides[config] = [true, false].map(|jit| Side::new(setup, jit));
            }
        }
        covered += u64::from(ran);
    }
    println!("{compared} words of {covered} encodings ran in native code");
    let report: Vec<_> = failures
        .iter()
        .map(|(name, (count, first))| format!("{name}: {count} words, first {first}"))
        .collect();
    assert!(report.is_empty(), "{}", report.join("\n"));
    covered
}
