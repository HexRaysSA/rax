//! Regions that start inside an IT block, where an exception has returned to,
//! and instructions before the last one of an IT block that branch.

use super::differential::{Random, check, grow_block, profiles, start, t32_words, thumb_bytes};
use super::env::{CODE, RAM_BASE, RAM_SIZE, TestEnv};
use super::kernel::{HANDLER, PROGRAM, calling_supervisor};
use super::sync::v7;
use crate::aarch32::cpu::{ProcessorMode, Psr};
use crate::aarch32::jit::cache::Start;
use crate::aarch32::jit::config::region_config;
use crate::aarch32::jit::discover::{KnownCode, discover};
use crate::aarch32::jit::{RegionJit, RegionStats, RunExit};
use rax_model_arm::decoder::ThumbDecoder;
use rax_smir::lower::cross::arm::aarch32::region::op::{ItState, Op};
use std::time::Instant;

/// Thumb code that ends each case: b .
const SELF: u16 = 0xe7fe;

/// CPSR.IT with one to four instructions left.
fn it_state(random: &mut Random) -> u8 {
    (random.below(15) as u8 + 1) | (random.below(16) as u8) << 4
}

/// Runs `body` from the state of an IT block both ways.
fn check_inside(random: &mut Random, body: &[u16], label: &str) {
    let profile = random.pick(&profiles()[..2]);
    let mut env = start(profile, random);
    env.cpu.cpsr.t = true;
    env.cpu.cpsr.it_state = it_state(random);
    let mut code = body.to_vec();
    // adds r1, #1; adds r2, #2; adds r3, #3, whose flags depend on the state
    code.extend([0x3101, 0x3202, 0x3303, 0x46c0, SELF]);
    env.load_halfwords(CODE, &code);
    let budget = 1 + random.below(6);
    check(&env, budget, &|| {
        format!(
            "{label} on {:?}, budget {budget}, IT {:#04x}: {code:#06x?}",
            profile.isa, env.cpu.cpsr.it_state
        )
    });
}

#[test]
fn t16_instructions_inside_a_block_match_the_interpreter() {
    const SEED: u64 = 0x716_0017;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    for halfword in 0..0xe800 {
        check_inside(&mut random, &[halfword], "T16");
    }
}

#[test]
fn t32_instructions_inside_a_block_match_the_interpreter() {
    const SEED: u64 = 0x732_0017;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    for case in 0..40_000 {
        let words = t32_words(&mut random);
        if ThumbDecoder::is_32bit_instruction(words[0]) {
            check_inside(&mut random, &words, &format!("case {case}"));
        }
    }
}

#[test]
fn random_code_that_starts_inside_a_block_matches_the_interpreter() {
    const SEED: u64 = 0x732_b117;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut native = 0;
    for case in 0..2_000 {
        let profile = random.pick(&profiles()[..2]);
        let mut env = start(profile, &mut random);
        env.cpu.cpsr.t = true;
        env.cpu.cpsr.it_state = it_state(&mut random);
        let mut code = grow_block(&env, 18, || thumb_bytes(&mut random));
        // A branch back to the start, where no IT block is open any more.
        let distance = code.len() as u16 / 2 + 2;
        for halfword in [0xe000 | distance.wrapping_neg() & 0x7ff, SELF] {
            code.extend(halfword.to_le_bytes());
        }
        env.load(CODE, &code);
        let budget = 1 + random.below(64);
        let stats = check(&env, budget, &|| {
            format!(
                "case {case}: {:?} budget {budget} IT {:#04x} {code:02x?}",
                profile.isa, env.cpu.cpsr.it_state
            )
        });
        native += stats.native_instructions;
    }
    println!("{native} instructions ran natively");
    assert!(native > 20_000);
}

/// No instruction needs the interpreter only because of its position.
#[test]
fn a_position_inside_a_block_adds_no_callout() {
    const SEED: u64 = 0x732_ca11;
    let mut random = Random::fixed(SEED);
    let mut env = start(v7(), &mut random);
    env.cpu.cpsr.t = true;
    let config = region_config(&mut env);
    let mut first_op = |bytes: &[u8], it: u8| {
        env.load(CODE, bytes);
        let known = KnownCode {
            is_compiled: |_, _| false,
            is_unpairable: |_| false,
        };
        let start = Start {
            target: CODE | 1,
            it: ItState(it),
        };
        let discovery = discover(&mut env, &config, start, known).expect("a region");
        discovery.region.blocks[0].insns[0].op.clone()
    };
    let mut compare = |bytes: Vec<u8>| {
        let mut is_callout = |it| matches!(first_op(&bytes, it), Op::Callout(_));
        // Two instructions are left, which always execute.
        let inside = 0xe4;
        assert!(!is_callout(inside) || is_callout(0), "{bytes:02x?}");
    };
    for halfword in 0..0xe800u16 {
        let next = 0x46c0u16; // nop
        compare([halfword.to_le_bytes(), next.to_le_bytes()].concat());
    }
    for _ in 0..40_000 {
        let [first, second] = t32_words(&mut random);
        let next = 0x46c0u16;
        compare([first, second, next].map(u16::to_le_bytes).concat());
    }
}

/// Checks that nearly all of `budget` instructions run natively, and that
/// every smaller budget ends in the same state as in the interpreter.
fn check_native(env: &TestEnv, budget: u32, label: &str) -> RegionStats {
    let stats = check(env, budget, &|| label.into());
    let interpreted = stats.interpreted_instructions;
    assert!(interpreted < 60, "{label}: {stats:?}");
    for budget in 1..60 {
        check(env, budget, &|| format!("{label}, budget {budget}"));
    }
    stats
}

/// A program that calls the supervisor inside an IT block 100 times.
fn calls_inside_a_block() -> TestEnv {
    // movs pc, lr
    let mut env = calling_supervisor(v7(), &[0xe1b0_f00e]);
    env.cpu.cpsr.t = true;
    let program = [
        0x4280, // cmp r0, r0
        0xbf01, // itttt eq
        0xdf00, // svceq #0
        0x3101, // addeq r1, #1
        0x3201, // addeq r2, #1
        0x3301, // addeq r3, #1
        0x3e01, // subs r6, #1
        0xd1f7, // bne program
        SELF,
    ];
    env.load_halfwords(PROGRAM, &program);
    env
}

/// A loop of 100 rounds with a branch before the end of an IT block.
fn early_branches() -> TestEnv {
    let mut env = start(v7(), &mut Random::fixed(0xb1));
    env.cpu.cpsr = Psr::from_u32(env.cpu.cpsr.mode.into());
    env.cpu.cpsr.t = true;
    env.cpu.regs[6] = 100;
    let program = [
        0x4280, // cmp r0, r0
        0xbf04, // itt eq
        0xe000, // beq over the next instruction
        0x3101, // addeq r1, #1
        0x3201, // add r2, #1, for which the state is still open
        0x3e01, // subs r6, #1
        0xd1f8, // bne program
        SELF,
    ];
    env.load_halfwords(CODE, &program);
    env
}

/// `cargo test --release -- --ignored measure_it_blocks --nocapture`
#[test]
#[ignore = "measures time"]
fn measure_it_blocks() {
    const ROUNDS: u32 = 3_000_000;
    // itttt eq; add r1 to r4, #1
    let across = block_across_sections(0xbf01, &[0x3101, 0x3201, 0x3301, 0x3401], 8);
    for (name, mut env, instructions) in [
        ("returns into", calls_inside_a_block(), 10),
        ("branches out of", early_branches(), 6),
        ("the border of a section in", across, 9),
    ] {
        env.cpu.regs[6] = ROUNDS;
        let budget = (ROUNDS - 1) * instructions;
        let time = |is_native: bool| {
            let run = || {
                let mut jit = RegionJit::new();
                jit.set_enabled(is_native);
                let mut env = env.clone();
                let start = Instant::now();
                assert_eq!(env.run(&mut jit, budget), RunExit::Budget);
                start.elapsed().as_nanos() as f64 / f64::from(budget)
            };
            (0..3).map(|_| run()).fold(f64::INFINITY, f64::min)
        };
        let host = std::env::consts::ARCH;
        let [native, interpreted] = [true, false].map(time);
        println!(
            "[speed] guest=t32 host={host} {name} IT blocks: {native:.1} ns native, \
             {interpreted:.1} ns interpreted"
        );
    }
}

#[test]
fn exception_returns_into_a_block_stay_in_native_code() {
    let env = calls_inside_a_block();
    // The vector and the handler have one instruction each.
    let stats = check_native(&env, 90 * 10, "a call inside a block");
    assert_eq!(stats.callouts, 0, "{stats:?}");
    // The runtime does the first call and the first return.
    assert!(calls_of_runtime(&stats) <= 8, "{stats:?}");
}

/// How often native code has asked the runtime where to go on.
fn calls_of_runtime(stats: &RegionStats) -> u64 {
    stats.system + stats.links + stats.finds
}

/// A handler can return to another state of the block than that of the call,
/// or to one that no IT instruction makes.
#[test]
fn random_exception_returns_into_a_block_match_the_interpreter() {
    const SEED: u64 = 0x732_e4e7;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let handler = [
        0xe14f_c000, // mrs r12, spsr
        0xe02c_c00b, // eor r12, r12, r11
        0xe16f_f00c, // msr spsr_fsxc, r12
        0xe1b0_f00e, // movs pc, lr
    ];
    let mut native = 0;
    let mut calls = 0;
    for case in 0..2_000 {
        let mut env = calling_supervisor(v7(), &handler);
        env.cpu.cpsr.t = true;
        let mut body = [0x3101, 0x3201, 0x3301, 0x3401]; // add r1 to r4, #1
        body[random.below(4) as usize] = 0xdf00; // svc #0
        let it = 0xbf00 | (random.below(14) << 4) | (random.below(15) + 1);
        let mut program = vec![0x4291, it as u16]; // cmp r1, r2
        program.extend(body);
        program.extend([0x3e01, 0xd1f7, SELF]); // subs r6, #1; bne program
        env.load_halfwords(PROGRAM, &program);
        // CPSR.IT, and the T bit in some cases.
        let mut changed = random.word() & 0x0600_fc00;
        if random.one_in(4) {
            changed = 0;
        }
        if random.one_in(8) {
            changed |= 1 << 5;
        }
        env.cpu.regs[11] = changed;
        let budget = 1 + random.below(300);
        let stats = check(&env, budget, &|| {
            format!("case {case}: {program:#06x?} budget {budget} changed {changed:#x}")
        });
        native += stats.native_instructions;
        calls += calls_of_runtime(&stats);
    }
    println!("{native} instructions ran natively, {calls} calls of the runtime");
    assert!(native > 200_000);
    assert!(calls * 20 < native);
}

/// A write of a register of the address translation ends its block, and native
/// code goes on inside the IT block with the other translations.
#[test]
fn translation_changes_inside_a_block_stay_in_native_code() {
    let registers: [(&str, [u16; 2]); 3] = [
        ("DACR", [0xee03, 0x0f10]),
        ("TTBR0", [0xee02, 0x0f10]),
        ("CONTEXTIDR", [0xee0d, 0x0f30]),
    ];
    for (name, [first, second]) in registers {
        for it in [0xbf01, 0xbf1f] {
            let mut env = start(v7(), &mut Random::fixed(0xdac));
            env.takes_exceptions = true;
            env.set_mode(ProcessorMode::Supervisor);
            env.cpu.cpsr = Psr::from_u32(env.cpu.cpsr.mode.into());
            env.cpu.cpsr.t = true;
            env.cpu.regs[3] = 0x0002_4001;
            env.cpu.regs[4] = 0x0002_8002;
            env.cpu.regs[6] = 100;
            let program = [
                0x4280, // cmp r0, r0
                it,     // itttt eq, or one that skips the four
                first,
                second | 3 << 12, // mcreq p15, 0, r3, …
                0x3101,           // addeq r1, #1
                first,
                second | 4 << 12, // mcreq p15, 0, r4, …
                0x3201,           // addeq r2, #1
                0x3e01,           // subs r6, #1
                0xd1f5,           // bne program
                SELF,
            ];
            env.load_halfwords(CODE, &program);
            let label = format!("{name}, {it:#x}");
            let stats = check_native(&env, 90 * 8, &label);
            assert_eq!(stats.callouts, 0, "{label}: {stats:?}");
            assert!(calls_of_runtime(&stats) <= 8, "{label}: {stats:?}");
        }
    }
}

/// An abort of an instruction in the block returns to the same instruction.
#[test]
fn a_retried_instruction_inside_a_block_stays_in_native_code() {
    let mut env = calling_supervisor(v7(), &[]);
    env.cpu.cpsr.t = true;
    let program = [
        0x4280, // cmp r0, r0
        0xbf02, // ittt eq
        0x3101, // addeq r1, #1
        0x683a, // ldreq r2, [r7]
        0x3301, // addeq r3, #1
        0x2700, // movs r7, #0
        0x43ff, // mvns r7, r7
        0x043f, // lsls r7, r7, #16
        0x3e01, // subs r6, #1
        0xd1f5, // bne program
        SELF,
    ];
    env.load_halfwords(PROGRAM, &program);
    env.cpu.regs[7] = 0xffff_0000;
    // The vector of data aborts: b HANDLER + 0x40
    let handler = HANDLER + 0x40;
    env.load_words(0x10, &[0xea00_0000 | (handler - 0x18) >> 2]);
    let handler_code = [
        0xe3a0_7c03, // mov r7, #0x300
        0xe25e_f008, // subs pc, lr, #8
    ];
    env.load_words(handler, &handler_code);
    env.cpu.cp15.sctlr.set_a(false);
    let stats = check_native(&env, 90 * 14, "an abort inside a block");
    assert_eq!(stats.callouts, 0, "{stats:?}");
}

/// The condition of an exception return can fail in the middle of a block. The
/// next instruction then has its own condition, also in a verified run.
#[test]
fn a_skipped_exception_return_does_not_hold_up_the_block() {
    // A trial of the verification ends in front of an RFE.
    for (name, first, second, is_verified) in [
        ("eret", 0xf3de, 0x8f00, true),
        ("subs pc, lr, #4", 0xf3de, 0x8f04, true),
        ("rfeia r7", 0xe997, 0xc000, false),
    ] {
        let mut env = TestEnv::with_profile(v7());
        env.set_mode(ProcessorMode::Supervisor);
        env.cpu.cpsr.t = true;
        let program = [
            0x2801, // cmp r0, #1
            0xbf0c, // ite eq
            first, second, // the exception return, if equal
            0x3101, // addne r1, #1
            0x3e01, // subs r6, #1
            0xd1f8, // bne program
            SELF,
        ];
        env.load_halfwords(CODE, &program);
        env.cpu.regs[0] = 0;
        env.cpu.regs[1] = 0;
        env.cpu.regs[6] = 20;
        let stats = check(&env, 20 * 6, &|| name.into());
        assert_eq!(stats.callouts, 0, "{name}: {stats:?}");
        let mut jit = RegionJit::new();
        jit.set_enabled(true);
        jit.set_threshold(1);
        jit.set_verify(true);
        assert_eq!(jit.run(&mut env, 20 * 6), RunExit::Budget, "{name}");
        assert_eq!(env.cpu.regs[1], 20, "{name}");
        let stats = jit.stats();
        assert_eq!(stats.native_instructions, 20 * 6, "{name}: {stats:?}");
        let verified = if is_verified { 20 * 6 } else { 0 };
        assert_eq!(stats.verified_instructions, verified, "{name}");
    }
}

#[test]
fn a_branch_before_the_end_of_a_block_stays_in_native_code() {
    let stats = check_native(&early_branches(), 90 * 6, "an early branch");
    assert_eq!(stats.callouts, 0, "{stats:?}");
    assert!(stats.system >= 80, "{stats:?}");
}

/// All code of a region is in one supersection. This is the start of one.
const SECTION: u32 = 0x100_0000;

/// Moves the RAM so that its second page starts a supersection.
fn move_to_section(env: &mut TestEnv) {
    let base = SECTION - 0x1000;
    for register in &mut env.cpu.regs {
        let offset = register.wrapping_sub(RAM_BASE);
        if offset < RAM_SIZE {
            *register = base + offset;
        }
    }
    env.move_ram(base);
}

/// A loop of 100 rounds with an IT block of the instructions `body`, which is
/// followed by three more instructions. The supersection starts after the
/// first `before` bytes of the loop.
fn block_across_sections(it: u16, body: &[u16], before: u32) -> TestEnv {
    let mut env = start(v7(), &mut Random::fixed(0x5ec));
    move_to_section(&mut env);
    env.cpu.cpsr = Psr::from_u32(env.cpu.cpsr.mode.into());
    env.cpu.cpsr.t = true;
    env.cpu.cp15.sctlr.set_a(false);
    env.cpu.regs[..15].fill(0x100);
    env.cpu.regs[6] = 100;
    env.cpu.regs[7] = SECTION + 0x1ff8;
    let mut program = vec![0x4280, it]; // cmp r0, r0
    program.extend(body);
    let distance = program.len() as u16 + 4;
    // adds r5, #1; subs r6, #1; bne program
    program.extend([0x3501, 0x3e01, 0xd100 | distance.wrapping_neg() & 0xff]);
    program.push(SELF);
    let first = SECTION - before;
    env.load_halfwords(first, &program);
    env.cpu.regs[15] = first;
    env
}

/// The region ends inside the IT block, and native code goes on in the one
/// that starts there.
#[test]
fn a_block_in_two_sections_runs_in_two_regions() {
    const EQ: u16 = 0xbf00;
    const NE: u16 = 0xbf10;
    let adds = [0x3101, 0x3201, 0x3301, 0x3401]; // add r1 to r4, #1
    let last_before: [(&str, &[u16]); 12] = [
        ("adds", &[0x3101]),
        ("ldr r1, [r7]", &[0x6839]),
        ("str r1, [r7]", &[0x6039]),
        ("ldr.w r1, [r7], #4", &[0xf857, 0x1b04]),
        ("ldrex r1, [r7]", &[0xe857, 0x1f00]),
        ("strex r2, r1, [r7]", &[0xe847, 0x1200]),
        ("ldmia.w r7, {r1, r2, r3}", &[0xe897, 0x000e]),
        ("vadd.f32 s0, s1, s2", &[0xee30, 0x0a81]),
        ("vldr s1, [r7]", &[0xedd7, 0x0a00]),
        ("mrs r1, cpsr", &[0xf3ef, 0x8100]),
        ("mrc p15, 0, r1, c13, c0, 3", &[0xee1d, 0x1f70]),
        ("b over nothing", &[0xe7ff]),
    ];
    for (name, first) in last_before {
        for others in 0..3 {
            for condition in [EQ, NE] {
                let mut body = first.to_vec();
                body.extend(&adds[..others + 1]);
                // All instructions have the same condition: the mask repeats its
                // lowest bit before the bit that ends it.
                let end = 8 >> (others + 1);
                let repeated = (condition >> 4 & 1) * (0xf & !(2 * end - 1));
                let it = condition | repeated | end;
                let before = 4 + first.len() as u32 * 2;
                let label = format!("{name}, {others} more, {it:#x}");
                let env = block_across_sections(it, &body, before);
                let round = 7 + others as u32;
                let stats = check_native(&env, 90 * round, &label);
                assert_eq!(stats.callouts, 0, "{label}: {stats:?}");
                assert!(stats.compiled >= 2, "{label}: {stats:?}");
                // The runtime executes a branch before the end of a block.
                let is_branch = first == [0xe7ff];
                assert!(
                    is_branch || stats.links + stats.finds <= 8,
                    "{label}: {stats:?}"
                );
            }
        }
    }
    // The IT instruction is the last one of the section.
    let env = block_across_sections(0xbf01, &adds, 4);
    let stats = check_native(&env, 90 * 9, "a block after its section");
    assert_eq!(stats.callouts, 0, "{stats:?}");
}

/// The instruction in front of a breakpoint inside an IT block is native.
#[test]
fn a_block_ends_a_region_before_a_hook() {
    // itttt eq; add r1 to r4, #1
    let adds = [0x3101, 0x3201, 0x3301, 0x3401];
    let mut env = block_across_sections(0xbf01, &adds, 0x100);
    let first = env.cpu.regs[15];
    for position in 0..6 {
        let hook = first + position * 2;
        env.hook = Some(hook);
        for budget in 1..20 {
            let stats = check(&env, budget, &|| format!("hook {hook:#x}, budget {budget}"));
            assert_eq!(stats.callouts, 0, "hook {hook:#x}: {stats:?}");
            if budget >= position && position > 0 {
                assert!(stats.native_instructions > 0, "hook {hook:#x}: {stats:?}");
            }
        }
    }
}

#[test]
fn random_code_in_two_sections_matches_the_interpreter() {
    const SEED: u64 = 0x732_5ec7;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let mut native = 0;
    for case in 0..2_000 {
        let profile = random.pick(&profiles()[..2]);
        let mut env = start(profile, &mut random);
        move_to_section(&mut env);
        env.cpu.cpsr.t = true;
        let first = SECTION - 2 * (1 + random.below(20));
        env.cpu.regs[15] = first;
        // Two of three instructions are inside a block on average.
        let mut code = grow_block(&env, 24, || {
            if random.one_in(5) {
                let it = 0xbf00 | (random.below(14) << 4) | (random.below(15) + 1);
                (it as u16).to_le_bytes().to_vec()
            } else {
                thumb_bytes(&mut random)
            }
        });
        let distance = code.len() as u16 / 2 + 2;
        for halfword in [0xe000 | distance.wrapping_neg() & 0x7ff, SELF] {
            code.extend(halfword.to_le_bytes());
        }
        env.load(first, &code);
        let budget = 1 + random.below(96);
        let stats = check(&env, budget, &|| {
            format!(
                "case {case}: {:?} at {first:#x} budget {budget} {code:02x?}",
                profile.isa
            )
        });
        native += stats.native_instructions;
    }
    println!("{native} instructions ran natively");
    assert!(native > 20_000);
}
