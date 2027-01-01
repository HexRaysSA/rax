//! Tests of the run loop: chaining, budgets, invalidation and callouts.

use super::differential::{
    Random, a32_word, check, grow_block, interpret, profiles, randomize, start, thumb_bytes,
};
use super::env::{CODE, RAM_BASE, READ_ONLY, TestEnv};
use crate::aarch32::execute::fp_controls::FpAccessContext;
use crate::aarch32::jit::{RegionJit, RunExit};
use crate::aarch32::system::cp15::Sctlr;
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_smir::abi::aarch32::region::A32JumpTable;

const SELF: u32 = 0xeaff_fffe; // b .

fn native(threshold: u32) -> RegionJit {
    let mut jit = RegionJit::new();
    jit.set_enabled(true);
    jit.set_threshold(threshold);
    jit.set_verify(false);
    jit
}

/// Sums memory words in a loop, calls a function per word and returns.
fn call_loop() -> TestEnv {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.load_words(
        CODE,
        &[
            0xe59f_1020, // ldr r1, [pc, #32]
            0xe3a0_2c01, // mov r2, #256
            0xe3a0_0000, // mov r0, #0
            0xe491_3004, // loop: ldr r3, [r1], #4
            0xeb00_0003, // bl add
            0xe501_0004, // str r0, [r1, #-4]
            0xe252_2001, // subs r2, r2, #1
            0x1aff_fffa, // bne loop
            SELF,
            0xe080_0003, // add: add r0, r0, r3
            RAM_BASE + 0x1000,
        ],
    );
    // The function returns.
    env.load_words(CODE + 40, &[0xe12f_ff1e, RAM_BASE + 0x1000]);
    env.load_words(CODE, &[0xe59f_1024]);
    env
}

/// Functions that share a slot of the first part of the jump table call for
/// the runtime once each.
#[test]
fn calls_of_functions_with_the_same_slot_do_not_ask_the_runtime() {
    // Both have the same slot as `CODE + 0x100`, and other slots in the
    // second part.
    const FIRST: u32 = CODE + 0x100;
    const SECOND: u32 = CODE + 0x2104;
    const THIRD: u32 = CODE + 0x4108;
    let slots = [FIRST, SECOND, THIRD].map(A32JumpTable::index);
    assert!(slots.iter().all(|slot| *slot == slots[0]), "{slots:?}");

    let mut env = TestEnv::new(Aarch32Isa::V7A);
    let call = |from: u32, to: u32| 0xeb00_0000 | (to - from - 8) >> 2;
    env.load_words(
        CODE,
        &[
            call(CODE, FIRST),
            call(CODE + 4, SECOND),
            call(CODE + 8, THIRD),
            0xe252_2001, // subs r2, r2, #1
            0x1aff_fffa, // bne CODE
            SELF,
        ],
    );
    for (number, function) in (1..).zip([FIRST, SECOND, THIRD]) {
        // add r0, r0, #number; bx lr
        env.load_words(function, &[0xe280_0000 | number, 0xe12f_ff1e]);
    }
    env.cpu.regs[0] = 0;
    env.cpu.regs[2] = 100;
    let stats = check(&env, 1000, &|| "calls with one slot".into());
    assert!(stats.native_instructions > 900, "{stats:?}");
    assert!(stats.finds < 12, "{stats:?}");
}

#[test]
fn a_loop_with_calls_stays_in_native_code() {
    let mut env = call_loop();
    let mut random = Random::new(7);
    let registers = env.cpu.regs;
    randomize(&mut env, &mut random);
    env.cpu.regs = registers;
    env.cpu.cpsr.e = false;
    let stats = check(&env, 2000, &|| "call loop".into());
    // Every instruction of the program is native. The interpreter sees only
    // the last few of the budget and those before the code was compiled.
    assert!(
        stats.native_instructions > 1900,
        "native execution is missing: {stats:?}"
    );
    assert_eq!(stats.callouts, 0, "{stats:?}");
    // Once each block is compiled, calls and returns go through the jump
    // cache.
    assert!(stats.entries < 16, "regions are not chained: {stats:?}");
}

#[test]
fn every_budget_ends_at_the_same_instruction_as_the_interpreter() {
    let mut env = call_loop();
    randomize(&mut env, &mut Random::new(9));
    env.cpu.cpsr.e = false;
    env.cpu.regs = [0; 16];
    env.cpu.regs[15] = CODE;
    let mut jit = native(1);
    let mut actual = env.clone();
    let mut expected = env;
    for budget in (0..40).chain([100, 7, 333]) {
        assert_eq!(jit.run(&mut actual, budget), RunExit::Budget);
        interpret(&mut expected, budget);
        assert_eq!(actual.observe(), expected.observe(), "budget {budget}");
    }
    assert!(jit.stats().native_instructions > 300, "{:?}", jit.stats());
}

#[test]
fn a_store_to_compiled_code_takes_effect_at_the_next_instruction() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    // The loop rewrites the immediate of its own ADD.
    env.load_words(
        CODE,
        &[
            0xe28f_1014, // add r1, pc, #20 (the patched instruction)
            0xe591_3000, // loop: ldr r3, [r1]
            0xe283_3001, // add r3, r3, #1
            0xe200_4c01, // and r4, r0, #256
            0xe581_3000, // str r3, [r1]
            0xe320_f000, // nop
            0xe320_f000, // nop
            0xe280_0001, // patched: add r0, r0, #1
            0xe252_2001, // subs r2, r2, #1
            0x1aff_fff6, // bne loop
            SELF,
        ],
    );
    env.cpu.regs[2] = 40;
    for budget in [9, 100, 400] {
        check(&env, budget, &|| {
            format!("self-modifying loop, budget {budget}")
        });
    }
    let mut jit = native(1);
    jit.run(&mut env, 400);
    assert!(jit.stats().invalidated >= 30, "{:?}", jit.stats());
    // 1 + 2 + ... + 41 minus the first, unpatched step.
    assert_eq!(env.cpu.regs[0], (2..=41).sum::<u32>());
}

#[test]
fn data_on_a_code_page_does_not_remove_the_code() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.load_words(
        CODE,
        &[
            0xe28f_1c01, // add r1, pc, #256
            0xe581_2000, // loop: str r2, [r1]
            0xe252_2001, // subs r2, r2, #1
            0x1aff_fffc, // bne loop
            SELF,
        ],
    );
    env.cpu.regs[2] = 50;
    let stats = check(&env, 200, &|| "store next to code".into());
    assert_eq!(stats.invalidated, 0);
    assert_eq!((stats.callouts, stats.system), (0, 50), "{stats:?}");
    assert_eq!(stats.compiled, 1);
}

/// A load next to the PC is a constant if only this CPU can change it, and
/// follows a store to it.
#[test]
fn loads_of_literals_need_no_translation() {
    const LITERALS: u32 = CODE + 0x40;
    let program = |store: u32| {
        [
            0xe59f_0038, // loop: ldr r0, [pc, #0x38]
            0xe1df_13b8, // ldrh r1, [pc, #0x38]
            0xe1df_23d7, // ldrsb r2, [pc, #0x37]
            0xe084_4000, // add r4, r4, r0
            0xe024_4261, // eor r4, r4, r1, ror #4
            0xe084_4002, // add r4, r4, r2
            0xe59f_f028, // ldr pc, [pc, #0x28]
            0xe284_4001, // add r4, r4, #1 (skipped)
            store,
            0xe256_6001, // subs r6, r6, #1
            0x1aff_fff4, // bne loop
            SELF,
        ]
    };
    let nop = 0xe320_f000;
    type Change = fn(&mut TestEnv);
    let environments: [(&str, bool, Change); 4] = [
        ("RAM of this CPU", true, |_| {}),
        ("loads that read other memory", false, |env| {
            env.loads_code = false;
        }),
        ("RAM of several CPUs", false, |env| env.shared = true),
        ("big-endian data", false, |env| env.cpu.cpsr.e = true),
    ];
    for (name, is_constant, change) in environments {
        let mut env = TestEnv::new(Aarch32Isa::V7A);
        env.cpu.cpsr.e = false;
        change(&mut env);
        let target = CODE + 0x20;
        let target = if env.cpu.cpsr.e {
            target.swap_bytes()
        } else {
            target
        };
        env.load_words(LITERALS, &[0x1234_5678, 0x80ff_9abc, target]);
        env.cpu.regs[6] = 100;
        env.cpu.regs[8] = LITERALS;
        env.load_words(CODE, &program(nop));
        for budget in 1..24 {
            check(&env, budget, &|| format!("{name}, budget {budget}"));
        }
        let stats = check(&env, 1000, &|| name.into());
        assert_eq!(stats.callouts, 0, "{name}: {stats:?}");
        assert_eq!(stats.fills == 0, is_constant, "{name}: {stats:?}");
        // str r4, [r8] and strh r4, [r8, #4]
        for store in [0xe588_4000, 0xe1c8_40b4] {
            env.load_words(CODE, &program(store));
            for budget in (1..40).chain([500]) {
                check(&env, budget, &|| format!("{name}, {store:#x}, {budget}"));
            }
        }
    }
}

#[test]
fn faults_are_precise_after_partial_blocks() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.load_words(
        CODE,
        &[
            0xe282_2001, // add r2, r2, #1
            0xe891_0078, // ldmia r1, {r3-r6}
            0xe282_2001, // add r2, r2, #1
            0xe8a1_0078, // stmia r1!, {r3-r6}
            0xe282_2001, // add r2, r2, #1
            0xeaff_fff9, // b start
        ],
    );
    // The writes run into the read-only page, with two words before it.
    env.cpu.regs[1] = READ_ONLY - 40;
    let stats = check(&env, 100, &|| "LDM and STM into a read-only page".into());
    assert!(stats.native_instructions > 10);
}

#[test]
fn an_open_monitor_routes_stores_through_the_interpreter() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.load_words(
        CODE,
        &[
            0xe191_0f9f, // ldrex r0, [r1]
            0xe280_0001, // add r0, r0, #1
            0xe582_0000, // str r0, [r2]
            0xe181_3f90, // strex r3, r0, [r1]
            0xe252_4001, // subs r4, r2, #1
            0xe584_0004, // str r0, [r4, #4]
            0xeaff_fff8, // b start
        ],
    );
    for (reserved, stored) in [(0x2000, 0x3000), (0x2000, 0x2000), (0x2000, 0x2002)] {
        env.cpu.regs[1] = RAM_BASE + reserved;
        env.cpu.regs[2] = RAM_BASE + stored;
        let stats = check(&env, 70, &|| {
            format!("monitor {reserved:#x} store {stored:#x}")
        });
        assert!(stats.native_instructions > 20, "{stats:?}");
    }
}

#[test]
fn interworking_and_it_blocks_chain_between_instruction_sets() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    // blx r5; subs r6, #1; bne start; b .
    env.load_words(CODE, &[0xe12f_ff35, 0xe256_6001, 0x1aff_fffc, SELF]);
    env.load_halfwords(
        CODE + 0x100,
        &[
            0x2a80, // cmp r2, #128
            0xbf34, // ite cc
            0x3203, // addcc r2, #3
            0x3a40, // subcs r2, #64
            0x4252, // negs r2, r2
            0x4252, // negs r2, r2
            0x4770, // bx lr
        ],
    );
    env.cpu.regs[5] = CODE + 0x101;
    env.cpu.regs[6] = 200;
    let stats = check(&env, 1500, &|| "A32 calls T32".into());
    assert_eq!(stats.callouts, 0);
    assert!(stats.native_instructions > 1300, "{stats:?}");
    assert!(stats.entries < 32, "{stats:?}");
}

#[test]
fn a_hooked_address_is_left_to_the_interpreter() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.load_words(CODE, &[0xe280_0001; 8]);
    env.load_words(CODE + 32, &[0xeaff_fff6]);
    env.hook = Some(CODE + 16);
    let stats = check(&env, 100, &|| "hook in a block".into());
    assert_eq!(stats.native_instructions, 4);
}

#[test]
fn a_mode_or_translation_change_selects_other_code() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    let mut jit = native(1);
    env.load_words(CODE, &[0xe594_0000, 0xe280_0001, 0xeaff_fffc]);
    env.cpu.regs[4] = RAM_BASE + 0x1003;
    env.memory.bytes[0x1003] = 9;
    assert_eq!(jit.run(&mut env, 30), RunExit::Budget);
    assert_eq!(env.cpu.regs[0], 10);
    // With SCTLR.A the same load faults.
    env.cpu.cp15.sctlr.set_a(true);
    assert_eq!(jit.run(&mut env, 30), RunExit::Stop);
    assert!(
        env.event
            .as_deref()
            .is_some_and(|event| event.contains("Unaligned"))
    );
    assert_eq!(env.cpu.regs[15], CODE);
    env.cpu.cp15.sctlr.set_a(false);
    env.event = None;
    assert_eq!(jit.run(&mut env, 30), RunExit::Budget);
    assert_eq!(jit.stats().compiled, 2);
}

/// Code holds only while the CPU has the same instructions and EL2 traps the
/// same ones, although nothing else differs.
#[test]
fn a_change_of_the_admitted_instructions_selects_other_code() {
    const SCTLR_CP15BEN: u32 = 1 << 5;
    const SCTLR_SED: u32 = 1 << 8;
    let mut start = TestEnv::with_profile(Aarch32CoreProfile::cortex_a32_v8a32());
    start.cpu.cp15.sctlr = Sctlr::from_bits(start.cpu.cp15.sctlr.bits() | SCTLR_CP15BEN);
    start.cpu.fp_access_context = Some(FpAccessContext {
        have_el2: true,
        el2_enabled: true,
        ..start.cpu.fp_control_context()
    });
    let set_sctlr = |env: &mut TestEnv, bit: u32| {
        env.cpu.cp15.sctlr = Sctlr::from_bits(env.cpu.cp15.sctlr.bits() ^ bit);
    };
    let trap_thread_registers = |env: &mut TestEnv, _| {
        let access = env.cpu.fp_access_context.as_mut().expect("a context");
        access.hstr = 1 << 13;
    };
    type Change<'a> = &'a dyn Fn(&mut TestEnv, u32);
    let cases: [(&str, u32, Change, u32); 3] = [
        ("setend le", 0xf101_0000, &set_sctlr, SCTLR_SED),
        (
            "mcr p15, 0, r0, c7, c10, 5",
            0xee07_0fba,
            &set_sctlr,
            SCTLR_CP15BEN,
        ),
        (
            "mrc p15, 0, r1, c13, c0, 3",
            0xee1d_1f70,
            &trap_thread_registers,
            0,
        ),
    ];
    for (form, word, change, bit) in cases {
        let mut env = start.clone();
        env.load_words(CODE, &[word, 0xe280_0001, 0xeaff_fffc]);
        let mut jit = native(1);
        assert_eq!(jit.run(&mut env, 30), RunExit::Budget, "{form}");
        let compiled = jit.stats().native_instructions;
        assert!(compiled > 20, "{form}: {:?}", jit.stats());
        let mut changed = env.clone();
        change(&mut changed, bit);
        let mut expected = changed.clone();
        assert_eq!(interpret(&mut expected, 30), RunExit::Stop, "{form}");
        assert_eq!(jit.run(&mut changed, 30), RunExit::Stop, "{form}");
        // The environment of the tests does not tell a trap to EL2 from an
        // undefined instruction.
        assert!(changed.event.take().is_some() && expected.event.take().is_some());
        assert_eq!(changed.observe(), expected.observe(), "{form}");
        // The first code is still there.
        let regions = jit.stats().compiled;
        assert_eq!(jit.run(&mut env, 30), RunExit::Budget, "{form}");
        assert_eq!(jit.stats().compiled, regions, "{form}");
    }
}

#[test]
fn verification_accepts_native_code() {
    let mut env = call_loop();
    let mut jit = native(1);
    jit.set_verify(true);
    assert_eq!(jit.run(&mut env, 1500), RunExit::Budget);
    let stats = jit.stats();
    assert!(stats.native_instructions > 1000);
    assert_eq!(stats.verified_instructions, stats.native_instructions);
}

#[test]
fn a_trial_predicts_random_blocks() {
    const SEED: u64 = 0xa32_7e57;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut completed, mut verified) = (0, 0);
    for case in 0..2000 {
        let is_thumb = random.one_in(2);
        let profile = random.pick(&profiles()[..if is_thumb { 2 } else { 5 }]);
        let mut env = start(profile, &mut random);
        env.cpu.cpsr.t = is_thumb;
        let mut code = grow_block(&env, 14, || {
            if is_thumb {
                thumb_bytes(&mut random)
            } else {
                a32_word(&mut random).to_le_bytes().to_vec()
            }
        });
        code.extend(if is_thumb { 0xe7fe_e7fe } else { SELF }.to_le_bytes());
        env.load(CODE, &code);
        let mut expected = env.clone();
        let expected_exit = interpret(&mut expected, 32);
        let mut jit = native(1);
        jit.set_verify(true);
        assert_eq!(jit.run(&mut env, 32), expected_exit, "case {case}");
        assert!(env.observe() == expected.observe(), "case {case}");
        let stats = jit.stats();
        completed += stats.native_instructions + stats.callouts;
        verified += stats.verified_instructions;
    }
    println!("{verified} of {completed} instructions compared");
    // An instruction that the interpreter runs for a region is not compared.
    assert!(verified * 100 > completed * 94);
}
