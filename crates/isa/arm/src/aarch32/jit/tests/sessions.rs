//! Long random runs of one runtime against the interpreter.
//!
//! The other tests start each case with an empty cache. Here one
//! [`RegionJit`] runs a changing program for many short budgets, so that its
//! regions, inline translations and contexts have to follow every change of
//! the CPU state and of the code. The code lies across a page boundary, its
//! own stores change it, and an instruction that takes an exception is
//! skipped as a handler would do it.

use super::differential::{Random, a32_word, interpret, randomize, scatter_accesses, t32_words};
use super::env::{CODE, RAM_BASE, TestEnv};
use super::vector;
use crate::aarch32::cpu::ProcessorMode;
use crate::aarch32::jit::{RegionJit, RegionStats};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::ThumbDecoder;

const SEED: u64 = 0x5e55_1015;
const CASES: u32 = 150;

/// The program: words on both sides of the first page boundary.
pub(super) const PROGRAM: u32 = CODE + 0x0f80;
pub(super) const PROGRAM_SIZE: u32 = 0x100;

/// The interpreter and native code in the same state.
pub(super) struct Session {
    pub(super) expected: TestEnv,
    actual: TestEnv,
    pub(super) jit: RegionJit,
}

impl Session {
    /// Some of the accesses can look into the table at once, see [`scatter_accesses`].
    pub(super) fn new(env: TestEnv) -> Self {
        let mut session = Self::comparing_pages(env);
        scatter_accesses(&mut session.jit, &session.expected);
        session
    }

    /// All accesses look at the last page of their base register first.
    pub(super) fn comparing_pages(env: TestEnv) -> Self {
        let mut jit = RegionJit::new();
        jit.set_enabled(true);
        jit.set_threshold(1);
        jit.set_verify(false);
        Session {
            expected: env.clone(),
            actual: env,
            jit,
        }
    }

    pub(super) fn each(&mut self, mut change: impl FnMut(&mut TestEnv)) {
        change(&mut self.expected);
        change(&mut self.actual);
    }

    /// Runs `budget` instructions both ways and compares the results.
    pub(super) fn run(&mut self, budget: u32, label: &dyn Fn() -> String) {
        let before = self.expected.observe();
        let expected_exit = interpret(&mut self.expected, budget);
        let actual_exit = self.actual.run(&mut self.jit, budget);
        let (expected, actual) = (self.expected.observe(), self.actual.observe());
        assert!(
            expected == actual && expected_exit == actual_exit,
            "{}\n  before:      {before:x?}\n  interpreter: {expected_exit:?} {expected:x?}\n  \
             native:      {actual_exit:?} {actual:x?}",
            label(),
        );
        assert_eq!(
            format!("{:?}", self.expected.cpu.cp15),
            format!("{:?}", self.actual.cpu.cp15),
            "{}",
            label()
        );
        let differs = |(expected, actual): (&u8, &u8)| expected != actual;
        let memory = self.expected.memory.bytes.iter();
        if let Some(offset) = memory.zip(&self.actual.memory.bytes).position(differs) {
            panic!(
                "{}: memory at {:#x} differs\n  before: {before:x?}",
                label(),
                RAM_BASE + offset as u32
            );
        }
    }
}

/// What the words of a program are.
#[derive(Clone, Copy)]
struct Kind {
    thumb: bool,
    /// Some of the instructions are VFP and Advanced SIMD data processing.
    vectors: bool,
}

/// One word of code: an A32 instruction, a T32 one or two T16 ones.
fn code_word(random: &mut Random, kind: Kind) -> u32 {
    let Kind { thumb, vectors } = kind;
    if vectors && random.one_in(3) {
        let word = vector::word(random);
        return if thumb {
            vector::thumb_vector(word)
        } else {
            word
        };
    }
    if !thumb {
        // One word in eight is a branch inside the program.
        return if random.one_in(8) {
            let offset = random.below(48).wrapping_sub(24) & 0x00ff_ffff;
            let condition = if random.one_in(2) {
                14
            } else {
                random.below(15)
            };
            condition << 28 | 0x0a00_0000 | offset
        } else {
            a32_word(random)
        };
    }
    if random.one_in(2) {
        let [first, second] = t32_words(random);
        return u32::from(second) << 16 | u32::from(first);
    }
    let mut halfword = || match random.below(8) {
        0 => 0xd000 | random.below(14) << 8 | random.below(32).wrapping_sub(16) & 0xff,
        1 => 0xbf00 | random.below(256),
        _ => random.below(0xe800),
    };
    halfword() << 16 | halfword()
}

/// Whether the PC is in the program and aligned.
pub(super) fn is_in_program(env: &TestEnv) -> bool {
    let pc = env.cpu.regs[15];
    pc.wrapping_sub(PROGRAM) < PROGRAM_SIZE && (env.cpu.cpsr.t || pc & 3 == 0)
}

/// Skips the instruction that ended the run and leaves every state that
/// only a handler can leave.
pub(super) fn handle_event(env: &mut TestEnv) {
    env.event = None;
    env.cpu.is_halted = false;
    env.cpu.cpsr.j = false;
    env.cpu.cpsr.il = false;
    env.cpu.cpsr.it_state = 0;
    let pc = env.cpu.regs[15];
    let is_wide = !env.cpu.cpsr.t
        || env
            .memory
            .halfword_at(pc)
            .is_some_and(ThumbDecoder::is_32bit_instruction);
    env.cpu.regs[15] = pc.wrapping_add(if is_wide { 4 } else { 2 });
}

/// Changes something that a handler, another device or a debugger can
/// change between two runs.
fn disturb(session: &mut Session, random: &mut Random, kind: Kind) {
    match random.below(11) {
        0 => {
            let strict = random.one_in(2);
            session.each(|env| env.cpu.cp15.sctlr.set_a(strict));
        }
        1 => {
            let fpscr = random.word() & 0xffff_9f9f;
            let fpscr = if random.one_in(2) {
                fpscr & 0xffc0_009f
            } else {
                fpscr
            };
            session.each(|env| env.cpu.vfp.write_fpscr(fpscr));
        }
        2 => {
            let mode = random.pick(&[
                ProcessorMode::User,
                ProcessorMode::Supervisor,
                ProcessorMode::Irq,
                ProcessorMode::System,
            ]);
            session.each(|env| {
                env.cpu.change_mode(mode);
                env.cpu.cpsr.mode = mode as u8;
            });
        }
        3 => {
            let big_endian = random.one_in(4);
            session.each(|env| env.cpu.cpsr.e = big_endian);
        }
        4 | 5 => {
            let address = PROGRAM + random.below(PROGRAM_SIZE / 4) * 4;
            let word = code_word(random, kind);
            session.each(|env| env.memory.write_word_at(address, word));
        }
        7 if kind.vectors => {
            let doublewords: [u64; 32] = std::array::from_fn(|_| vector::elements(random));
            session.each(|env| env.cpu.vfp.dregs = doublewords);
        }
        6 => {
            let hook = (random.one_in(2)).then(|| PROGRAM + random.below(PROGRAM_SIZE / 2) * 2);
            if session.actual.hook != hook {
                if let Some(address) = hook {
                    session.jit.exclude(address);
                }
                session.each(|env| env.hook = hook);
            }
        }
        _ => {
            for _ in 0..4 {
                let register = random.below(15) as usize;
                let value = match random.below(4) {
                    0 => PROGRAM + random.below(PROGRAM_SIZE + 64) - 32,
                    _ => random.operand(),
                };
                session.each(|env| env.cpu.regs[register] = value);
            }
        }
    }
}

fn run_session(random: &mut Random, case: u32) -> RegionStats {
    let profile = random.pick(&[
        Aarch32CoreProfile::cortex_a32_v8a32(),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V7A),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V6K),
        Aarch32CoreProfile::arm926ejs(true),
        Aarch32CoreProfile::for_isa(Aarch32Isa::V4T),
    ]);
    let thumb = profile.has_thumb1() && random.one_in(2);
    let has_simd = matches!(profile.isa, Aarch32Isa::V7A | Aarch32Isa::V8A32);
    let kind = Kind {
        thumb,
        vectors: has_simd && random.one_in(2),
    };
    let mut env = TestEnv::with_profile(profile);
    if profile.isa == Aarch32Isa::V8A32 {
        env.enable_extensions();
    }
    randomize(&mut env, random);
    env.set_fixup(random.one_in(4));
    env.cpu.cpsr.t = thumb;
    let words: Vec<u32> = (0..PROGRAM_SIZE / 4)
        .map(|_| code_word(random, kind))
        .collect();
    env.load_words(PROGRAM, &words);
    env.cpu.regs[15] = PROGRAM;

    let mut session = Session::new(env);
    for step in 0..200 {
        let budget = match random.below(4) {
            0 => 1,
            1 => 1 + random.below(8),
            _ => 1 + random.below(100),
        };
        session.run(budget, &|| {
            format!(
                "seed {SEED:#x} case {case} step {step} budget {budget}: {:?} thumb {thumb}",
                profile.isa
            )
        });
        if session.expected.event.is_some() {
            session.each(handle_event);
        }
        if random.one_in(4) {
            disturb(&mut session, random, kind);
        }
        if !is_in_program(&session.expected) {
            let offset = random.below(PROGRAM_SIZE / 4) * 4;
            // Interworking is left to the branches of the program.
            let returns = random.one_in(4);
            session.each(|env| {
                env.cpu.regs[15] = PROGRAM + offset;
                env.cpu.cpsr.it_state = 0;
                if returns {
                    env.cpu.cpsr.t = thumb;
                }
            });
        }
    }
    session.jit.stats()
}

#[test]
fn random_sessions_match_the_interpreter() {
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut native, mut invalidated) = (0, 0);
    for case in 0..CASES {
        let stats = run_session(&mut random, case);
        native += stats.native_instructions;
        invalidated += stats.invalidated;
    }
    println!("{native} instructions ran natively, {invalidated} regions were invalidated");
    assert!(native > 20_000);
    assert!(invalidated > 100);
}
