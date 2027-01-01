//! Randomised comparison of native code with the interpreter.
//!
//! Each case runs the same code from the same state in both and compares the
//! registers, the memory, the event that ended the run and the number of
//! instructions. The seeds are fixed, so a failure is reproducible.
//! `RAX_A32_JIT_SEED=n` chooses other ones for all tests with random numbers
//! except the census.

use super::env::{CODE, RAM_BASE, RAM_SIZE, READ_ONLY, TestEnv};
use crate::aarch32::cpu::ProcessorMode;
use crate::aarch32::jit::cache::Start;
use crate::aarch32::jit::config::region_config;
use crate::aarch32::jit::discover::{KnownCode, discover};
use crate::aarch32::jit::{RegionEnv, RegionJit, RegionStats, RunExit, Step};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::aarch32::xscale::sign_extend_40;
use rax_model_arm::common::vfp::Fpscr;
use rax_model_arm::decoder::{Decoder, ThumbDecoder};
use rax_smir::lower::cross::arm::aarch32::region::op::Op;

/// xorshift64*.
pub(super) struct Random(u64);

impl Random {
    /// The generator for `seed`, or another one with `RAX_A32_JIT_SEED`.
    pub(super) fn new(seed: u64) -> Self {
        let offset = std::env::var("RAX_A32_JIT_SEED")
            .map_or(0, |offset| offset.parse::<u64>().expect("a decimal number"));
        Self::fixed(seed ^ offset << 32)
    }

    /// The generator for `seed`, for a test that knows its numbers.
    pub(super) fn fixed(seed: u64) -> Self {
        Random(seed | 1)
    }

    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    pub(super) fn word(&mut self) -> u32 {
        (self.next() >> 32) as u32
    }

    pub(super) fn below(&mut self, limit: u32) -> u32 {
        ((u64::from(self.word()) * u64::from(limit)) >> 32) as u32
    }

    pub(super) fn one_in(&mut self, count: u32) -> bool {
        self.below(count) == 0
    }

    pub(super) fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len() as u32) as usize]
    }

    /// An operand value: a boundary value, any word, or a RAM address.
    pub(super) fn operand(&mut self) -> u32 {
        const BOUNDARIES: [u32; 14] = [
            0,
            1,
            2,
            31,
            32,
            33,
            255,
            0x7fff,
            0x8000,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_7fff,
            0xffff_8000,
            0xffff_ffff,
        ];
        match self.below(4) {
            0 => self.pick(&BOUNDARIES),
            1 => self.word(),
            _ => self.address(),
        }
    }

    /// An address in or next to RAM, mostly aligned.
    fn address(&mut self) -> u32 {
        let address = match self.below(8) {
            0 => READ_ONLY - 16 + self.below(32),
            1 => RAM_BASE + RAM_SIZE - 16 + self.below(32),
            2 => RAM_BASE + self.below(8) * 4096 - 8 + self.below(16),
            _ => RAM_BASE + 0x1000 + self.below(RAM_SIZE - 0x2000),
        };
        if self.one_in(4) {
            address
        } else {
            address & !7
        }
    }

    /// A double-precision or two single-precision bit patterns.
    fn vector(&mut self) -> u64 {
        const PATTERNS: [u64; 12] = [
            0,
            0x8000_0000_0000_0000,
            0x3ff0_0000_0000_0000,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff8_0000_0000_0001,
            0x7ff4_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x3f80_0000_bf80_0000,
            0x7f80_0000_ff80_0000,
            0x7fa0_0001_7fc0_0001,
            0x0000_0001_8080_0000,
        ];
        if self.one_in(2) {
            self.pick(&PATTERNS)
        } else {
            self.next()
        }
    }
}

/// Fills the registers, flags and RAM outside the code page.
pub(super) fn randomize(env: &mut TestEnv, random: &mut Random) {
    for register in 0..13 {
        env.cpu.regs[register] = random.operand();
    }
    env.cpu.regs[13] = random.address() & !3;
    env.cpu.regs[14] = match random.below(3) {
        0 => CODE + 0x100 + random.below(2),
        _ => random.operand(),
    };
    let flags = random.word();
    env.cpu.cpsr.n = flags & 1 != 0;
    env.cpu.cpsr.z = flags & 2 != 0;
    env.cpu.cpsr.c = flags & 4 != 0;
    env.cpu.cpsr.v = flags & 8 != 0;
    env.cpu.cpsr.q = flags & 16 != 0;
    env.cpu.cpsr.ge = (flags >> 8 & 15) as u8;
    env.cpu.cpsr.e = flags >> 12 & 3 == 0;
    let doubles = if env.cpu.vfp.mvfr0 & 15 == 2 { 32 } else { 16 };
    for register in &mut env.cpu.vfp.dregs[..doubles] {
        *register = random.vector();
    }
    let control = match random.below(4) {
        0 => random.word() & 0x07c0_0000,
        _ => 0,
    };
    let status = random.word() & 0xf800_009f;
    env.cpu.vfp.write_fpscr(control | status);
    env.cpu.cp15.tpidrurw = random.word();
    env.cpu.cp15.tpidruro = random.word();
    randomize_accumulators(env, random);
    for chunk in env.memory.bytes[0x1000..].chunks_exact_mut(8) {
        chunk.copy_from_slice(&random.vector().to_le_bytes());
    }
}

/// Enables and fills the registers of the XScale coprocessors on a core that
/// has them.
fn randomize_accumulators(env: &mut TestEnv, random: &mut Random) {
    let profile = env.cpu.core_profile();
    if !profile.has_xscale_acc0() {
        return;
    }
    let xscale = &mut env.cpu.xscale;
    xscale.cpar = 3;
    if profile.has_iwmmxt() {
        xscale.wr = std::array::from_fn(|_| random.next());
        xscale.wcgr = std::array::from_fn(|_| random.operand());
        xscale.wcon = random.below(4);
    } else {
        xscale.wr[0] = sign_extend_40(random.next());
    }
}

/// Runs `budget` instructions in the interpreter.
pub(super) fn interpret(env: &mut TestEnv, budget: u32) -> RunExit {
    for _ in 0..budget {
        if env.step() != Step::Continue {
            return RunExit::Stop;
        }
    }
    RunExit::Budget
}

/// A number for the registers of a CPU, with its best bits at the top.
fn digest(env: &TestEnv) -> u32 {
    env.cpu.regs.iter().fold(0u32, |digest, register| {
        (digest ^ register).wrapping_mul(0x9e37_79b1)
    })
}

/// Has all accesses of the code around the PC look into the table at once in one case of
/// four, and some of them in another one. Accesses do so when they often change their
/// page, which takes much longer than a test.
pub(super) fn scatter_accesses(jit: &mut RegionJit, env: &TestEnv) {
    let start = env.cpu.regs[15].wrapping_sub(0x100);
    let code = (0..0x500)
        .step_by(2)
        .map(|offset| start.wrapping_add(offset));
    match digest(env) >> 26 & 3 {
        0 => jit.scatter(code),
        1 => jit.scatter(code.filter(|pc| pc >> 2 & 1 != pc >> 5 & 1)),
        _ => {}
    }
}

/// Runs `env` both ways and compares. Returns the native counters.
///
/// One case in four also runs the code for a host without optional
/// instructions.
pub(super) fn check(env: &TestEnv, budget: u32, label: &dyn Fn() -> String) -> RegionStats {
    if digest(env) >> 30 == 0 {
        let mut jit = RegionJit::new();
        jit.set_baseline_host();
        check_with(jit, env, budget, &|| format!("baseline host, {}", label()));
    }
    check_with(RegionJit::new(), env, budget, label)
}

fn check_with(
    mut jit: RegionJit,
    env: &TestEnv,
    budget: u32,
    label: &dyn Fn() -> String,
) -> RegionStats {
    let mut expected = env.clone();
    let expected_exit = interpret(&mut expected, budget);

    let mut actual = env.clone();
    jit.set_threshold(1);
    jit.set_verify(false);
    scatter_accesses(&mut jit, env);
    let actual_exit = actual.run(&mut jit, budget);

    let (expected_state, actual_state) = (expected.observe(), actual.observe());
    assert!(
        expected_state == actual_state && expected_exit == actual_exit,
        "{}\n  before:      {:x?}\n  interpreter: {expected_exit:?} {expected_state:x?}\n  \
         native:      {actual_exit:?} {actual_state:x?}",
        label(),
        env.observe().state,
    );
    if let Some(offset) = expected
        .memory
        .bytes
        .iter()
        .zip(&actual.memory.bytes)
        .position(|(expected, actual)| expected != actual)
    {
        panic!(
            "{}: memory at {:#x} differs: interpreter {:#x}, native {:#x}\n  before: {:x?}",
            label(),
            RAM_BASE + offset as u32,
            expected.memory.bytes[offset],
            actual.memory.bytes[offset],
            env.observe().state,
        );
    }
    let stats = jit.stats();
    if stats.system != 0 {
        // These instructions can write every register of the CPU.
        let [expected, actual] = [&mut expected, &mut actual].map(|env| {
            env.cpu.instruction_size = 4;
            serde_json::to_string(&env.cpu).unwrap()
        });
        assert!(
            expected == actual,
            "{}\n  interpreter: {expected}\n  native:      {actual}",
            label()
        );
    }
    stats
}

/// A random A32 word, weighted towards the classes with small encoding
/// spaces.
pub(super) fn a32_word(random: &mut Random) -> u32 {
    let word = random.word();
    let condition = match random.below(4) {
        0 => word & 0xf000_0000,
        _ => 0xe000_0000,
    };
    let fields = word & 0x0fff_ffff;
    match random.below(16) {
        // Multiplies and extra loads and stores.
        0 | 1 => condition | fields & 0x01ff_ff0f | 0x90 | word >> 8 & 0x60,
        // Miscellaneous and halfword multiplies.
        2 => condition | fields & 0x006f_ffff | 0x0100_0000,
        // Media.
        3 | 4 => condition | fields & 0x01ff_ffff | 0x0600_0010,
        // VFP data processing and transfers.
        5 | 6 => condition | fields & 0x01ff_f1ff | 0x0e00_0a00,
        7 => condition | fields & 0x01ff_f1ff | 0x0c00_0a00,
        // Advanced SIMD.
        8 => 0xf200_0000 | word & 0x01ff_ffff,
        9 => 0xf400_0000 | word & 0x00ff_ffff,
        // Single and multiple transfers.
        10 | 11 => condition | fields & 0x01ff_ffff | 0x0400_0000,
        12 => condition | fields & 0x01ff_ffff | 0x0800_0000,
        // Data processing.
        13 | 14 => condition | fields & 0x03ff_ffff,
        _ => condition | fields,
    }
}

/// A random 32-bit T32 instruction as its two halfwords.
pub(super) fn t32_words(random: &mut Random) -> [u16; 2] {
    let word = random.word();
    let first = 0xe800 | (word >> 16) as u16 & 0x17ff;
    let first = match random.below(4) {
        0 => 0xfa00 | first & 0x01ff,
        1 => 0xea00 | first & 0x01ff,
        2 => 0xee00 | first & 0x11ff,
        _ => first,
    };
    let second = word as u16;
    [first, second]
}

/// The state a class of cases starts from.
pub(super) fn start(profile: Aarch32CoreProfile, random: &mut Random) -> TestEnv {
    let mut env = TestEnv::with_profile(profile);
    randomize(&mut env, random);
    env.cpu.cp15.sctlr.set_a(random.one_in(8));
    env.set_fixup(random.one_in(4));
    if random.one_in(2) {
        env.scatter_pages(random);
    }
    if random.one_in(8) {
        let mode = random.pick(&[
            ProcessorMode::Supervisor,
            ProcessorMode::System,
            ProcessorMode::Irq,
        ]);
        env.cpu.change_mode(mode);
        env.cpu.cpsr.mode = mode as u8;
    }
    env
}

pub(super) fn profiles() -> [Aarch32CoreProfile; 5] {
    [
        Aarch32CoreProfile::cortex_a32_v8a32(),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V7A),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V6K),
        Aarch32CoreProfile::arm926ejs(true),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V4T),
    ]
}

const NOP: u32 = 0xe1a0_0000; // mov r0, r0
const SELF: u32 = 0xeaff_fffe; // b .

#[test]
fn single_a32_instructions_match_the_interpreter() {
    const SEED: u64 = 0xa32_0001;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    for case in 0..60_000 {
        let profile = random.pick(&profiles());
        let mut env = start(profile, &mut random);
        let word = a32_word(&mut random);
        env.load_words(CODE, &[word, NOP, NOP, SELF]);
        check(&env, 4, &|| {
            let decoded = Decoder::new_arm().decode_for_isa(&word.to_le_bytes(), profile.isa);
            format!(
                "case {case}: A32 {word:#010x} on {:?}: {decoded:?}",
                profile.isa
            )
        });
    }
}

#[test]
fn single_t16_instructions_match_the_interpreter() {
    const SEED: u64 = 0x716_0001;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    for halfword in 0..0xe800u32 {
        for profile in [profiles()[1], random.pick(&profiles())] {
            let halfword = halfword as u16;
            let mut env = start(profile, &mut random);
            env.cpu.cpsr.t = true;
            // One case in four puts the instruction in an IT block.
            let mut code = Vec::new();
            if profile.has_thumb2() && random.one_in(4) {
                code.push(0xbf08 | (random.below(16) as u16) << 4);
            }
            // The pair 0x46c0 is NOP in every Thumb version.
            code.extend([halfword, 0x46c0, 0x46c0, 0x46c0, 0xe7fe]);
            env.load_halfwords(CODE, &code);
            check(&env, code.len() as u32, &|| {
                let decoded =
                    Decoder::new_thumb().decode_for_isa(&halfword.to_le_bytes(), profile.isa);
                format!(
                    "T16 {code:#06x?} with {halfword:#06x} on {:?}: {decoded:?}",
                    profile.isa
                )
            });
        }
    }
}

#[test]
fn single_t32_instructions_match_the_interpreter() {
    const SEED: u64 = 0x732_0001;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    for case in 0..60_000 {
        let profile = random.pick(&profiles()[..2]);
        let mut env = start(profile, &mut random);
        env.cpu.cpsr.t = true;
        let [first, second] = t32_words(&mut random);
        if !ThumbDecoder::is_32bit_instruction(first) {
            continue;
        }
        // One case in four puts the instruction in an IT block.
        let mut code = Vec::new();
        if random.one_in(4) {
            code.push(0xbf08 | (random.below(16) as u16) << 4);
        }
        code.extend([first, second, 0x46c0, 0x46c0, 0xe7fe]);
        env.load_halfwords(CODE, &code);
        check(&env, code.len() as u32 - 1, &|| {
            let bytes = (u32::from(second) << 16 | u32::from(first)).to_le_bytes();
            let decoded = Decoder::new_thumb().decode_for_isa(&bytes, profile.isa);
            format!(
                "case {case}: T32 {first:#06x} {second:#06x} on {:?}: {decoded:?}",
                profile.isa
            )
        });
    }
}

/// The compiler relies on [`Op::registers_written`] to know which values an
/// instruction keeps.
#[test]
fn operations_name_every_register_they_change() {
    const SEED: u64 = 0xa32_0002;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut compared = 0;
    for case in 0..60_000 {
        let profile = random.pick(&profiles()[..2]);
        let mut env = start(profile, &mut random);
        env.enable_extensions();
        env.cpu.cpsr.t = random.one_in(2);
        let thumb = env.cpu.cpsr.t;
        let bytes = if thumb {
            thumb_bytes(&mut random)
        } else {
            a32_word(&mut random).to_le_bytes().to_vec()
        };
        env.load(CODE, &bytes);
        let config = region_config(&mut env);
        let known = KnownCode {
            is_compiled: |_, _| false,
            is_unpairable: |_| false,
        };
        let start = Start::of_jump(u64::from(CODE | u32::from(thumb)));
        let Some(discovery) = discover(&mut env, &config, start, known) else {
            continue;
        };
        let op = discovery.region.blocks[0].insns[0].op.clone();
        let before = env.cpu.regs;
        if matches!(op, Op::Callout(_)) || env.step() != Step::Continue {
            continue;
        }
        let changed = (0..15).filter(|&register| env.cpu.regs[register] != before[register]);
        let mask = changed.fold(0, |mask, register| mask | 1 << register);
        let written = op.registers_written();
        assert_eq!(
            mask & !written,
            0,
            "case {case}: {bytes:02x?} is {op:?}, changed {mask:#06x}, names {written:#06x}"
        );
        compared += 1;
    }
    println!("{compared} instructions compared");
    assert!(compared > 20_000);
}

/// Code of up to `count` instructions for the PC of `env`. Each one completes
/// and falls through in the state that the ones before it leave, so a run gets
/// to the end of the block at least once.
///
/// The block ends early in a state that lets no candidate complete, for example
/// after an exception return with an illegal state.
pub(super) fn grow_block(
    env: &TestEnv,
    count: usize,
    mut candidate: impl FnMut() -> Vec<u8>,
) -> Vec<u8> {
    const ATTEMPTS: usize = 5_000;
    let mut trial = env.clone();
    let mut code = Vec::new();
    for _ in 0..count {
        let pc = trial.cpu.regs[15];
        let grown = (0..ATTEMPTS).find_map(|_| {
            let bytes = candidate();
            let mut next = trial.clone();
            next.load(pc, &bytes);
            let is_complete =
                next.step() == Step::Continue && next.cpu.regs[15] == pc + bytes.len() as u32;
            is_complete.then_some((next, bytes))
        });
        let Some((next, bytes)) = grown else {
            break;
        };
        trial = next;
        code.extend(bytes);
    }
    code
}

#[test]
fn random_a32_blocks_match_the_interpreter() {
    const SEED: u64 = 0xa32_b10c;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut native = 0;
    for case in 0..4_000 {
        let profile = random.pick(&profiles());
        let mut env = start(profile, &mut random);
        let mut code = grow_block(&env, 14, || a32_word(&mut random).to_le_bytes().to_vec());
        // A counted loop: subs r12, r12, #1; bne start.
        for word in [0xe25c_c001u32, 0x1aff_ffef, SELF] {
            code.extend(word.to_le_bytes());
        }
        env.load(CODE, &code);
        let budget = 1 + random.below(64);
        let stats = check(&env, budget, &|| {
            let words: Vec<u32> = code
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                .collect();
            format!(
                "case {case}: {:?} budget {budget} {words:#010x?}",
                profile.isa
            )
        });
        native += stats.native_instructions;
    }
    println!("{native} instructions ran natively");
    assert!(native > 40_000);
}

/// The bytes of a random T16 or T32 instruction.
pub(super) fn thumb_bytes(random: &mut Random) -> Vec<u8> {
    if random.one_in(2) {
        let [first, second] = t32_words(random);
        let word = u32::from(second) << 16 | u32::from(first);
        return word.to_le_bytes().to_vec();
    }
    (random.below(0xe800) as u16).to_le_bytes().to_vec()
}

#[test]
fn random_thumb_blocks_match_the_interpreter() {
    const SEED: u64 = 0x732_b10c;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut native = 0;
    for case in 0..4_000 {
        let profile = random.pick(&profiles()[..2]);
        let mut env = start(profile, &mut random);
        env.cpu.cpsr.t = true;
        let mut code = grow_block(&env, 18, || thumb_bytes(&mut random));
        // A branch back to the start, unless an IT block is open.
        let distance = code.len() as u16 / 2 + 2;
        for halfword in [0xe000 | distance.wrapping_neg() & 0x7ff, 0xe7fe] {
            code.extend(halfword.to_le_bytes());
        }
        env.load(CODE, &code);
        let budget = 1 + random.below(64);
        let stats = check(&env, budget, &|| {
            let halfwords: Vec<u16> = code
                .chunks_exact(2)
                .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
                .collect();
            format!(
                "case {case}: {:?} budget {budget} {halfwords:#06x?}",
                profile.isa
            )
        });
        native += stats.native_instructions;
    }
    println!("{native} instructions ran natively");
    assert!(native > 40_000);
}

#[test]
fn rounding_and_flush_modes_do_not_leak_into_the_host() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.cpu.vfp.fpscr = Fpscr::from_bits(0x01c0_0000);
    env.load_words(CODE, &[NOP, NOP, SELF]);
    check(&env, 16, &|| "NOP loop with FZ and RZ".into());
    let third = std::hint::black_box(1.0f32) / std::hint::black_box(3.0f32);
    assert_eq!(third.to_bits(), 0x3eaa_aaab);
    let tiny = std::hint::black_box(f32::MIN_POSITIVE) / std::hint::black_box(2.0);
    assert_ne!(tiny.to_bits(), 0);
}
