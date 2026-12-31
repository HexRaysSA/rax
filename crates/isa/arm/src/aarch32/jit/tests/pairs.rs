//! Tests of exclusive accesses while other CPUs can use the memory.

use super::differential::{Random, check, interpret, randomize};
use super::env::{CODE, READ_ONLY, TestEnv};
use super::sync::{DATA, OTHER_PAGE, looping, v7};
use crate::aarch32::jit::RegionJit;
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

/// A CPU as [`looping`] makes it, in memory that other CPUs could use.
pub(super) fn sharing(profile: Aarch32CoreProfile, body: &[u32]) -> TestEnv {
    let mut env = looping(profile, body);
    env.shared = true;
    env
}

/// Exchanges R3 for R1 at [R8] until the exchange or the comparison is final,
/// and selects small values for the next iteration.
const COMPARE_AND_SWAP: [u32; 12] = [
    0xe198_0f9f, // start: ldrex r0, [r8]
    0xe130_0001, // teq r0, r1
    0x1a00_0002, // bne out
    0xe188_2f93, // strex r2, r3, [r8]
    0xe332_0000, // teq r2, #0
    0x1aff_fff9, // bne start
    0xf57f_f01f, // out: clrex
    0xe085_5000, // add r5, r5, r0
    0xe283_3001, // add r3, r3, #1
    0xe203_3003, // and r3, r3, #3
    0xe281_1003, // add r1, r1, #3
    0xe201_1003, // and r1, r1, #3
];

/// The same with a conditional exclusive store.
const CONDITIONAL_STORE: [u32; 10] = [
    0xe198_0f9f, // start: ldrex r0, [r8]
    0xe130_0001, // teq r0, r1
    0x0188_2f93, // strexeq r2, r3, [r8]
    0x0332_0000, // teqeq r2, #0
    0xf57f_f01f, // clrex
    0xe085_5000, // add r5, r5, r0
    0xe283_3001, // add r3, r3, #1
    0xe203_3003, // and r3, r3, #3
    0xe281_1003, // add r1, r1, #3
    0xe201_1003, // and r1, r1, #3
];

#[test]
fn pairs_of_all_sizes_stay_in_native_code() {
    let v8 = Aarch32CoreProfile::cortex_a32_v8a32();
    // Word, doubleword, byte and halfword.
    for size in 0..4u32 {
        for (profile, ordered) in [(v7(), 0), (v8, 0x100)] {
            let body = [
                0xe198_0f9f - ordered | size << 21, // ldrex r0, [r8]
                0xe280_0001,                        // add r0, r0, #1
                0xe188_3f90 - ordered | size << 21, // strex r3, r0, [r8]
                0xe085_5003,                        // add r5, r5, r3
            ];
            let env = sharing(profile, &body);
            let label = || format!("size {size}, ordered {ordered:#x}");
            let stats = check(&env, 1000, &label);
            assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
            assert!(stats.native_instructions > 950, "{}: {stats:?}", label());
        }
    }
}

#[test]
fn a_branch_between_the_accesses_stays_in_native_code() {
    for (name, body) in [
        ("compare and swap", &COMPARE_AND_SWAP[..]),
        ("conditional store", &CONDITIONAL_STORE[..]),
    ] {
        let mut env = sharing(v7(), body);
        // The first word loaded is the 1 that the test writes.
        env.cpu.cpsr.e = false;
        env.cpu.regs[1] = 1;
        env.cpu.regs[3] = 2;
        env.memory.write_word_at(DATA, 1);
        let mut run = env.clone();
        interpret(&mut run, 6);
        assert_eq!(run.memory.word_at(DATA), 2, "{name} stores nothing");

        let stats = check(&env, 1000, &|| name.into());
        assert_eq!(stats.callouts, 0, "{name}: {stats:?}");
        assert!(stats.native_instructions > 950, "{name}: {stats:?}");
        for budget in 1..60 {
            check(&env, budget, &|| format!("{name}, {budget} instructions"));
        }
    }
}

#[test]
fn thumb_pairs_have_offsets_and_it_blocks() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.shared = true;
    env.cpu.cpsr.t = true;
    env.cpu.regs[1] = DATA;
    env.cpu.regs[3] = 0;
    env.cpu.regs[4] = 1;
    env.cpu.regs[5] = 60;
    env.load_halfwords(
        CODE,
        &[
            0xe851, 0x0f04, // start: ldrex r0, [r1, #16]
            0x4298, // cmp r0, r3
            0xbf08, // it eq
            0xe841, 0x4204, // strexeq r2, r4, [r1, #16]
            0xb900, // cbnz r0, next
            0xbf00, // nop
            0x1c43, // next: adds r3, r0, #1
            0xe851, 0x0f04, // ldrex r0, [r1, #16]
            0xb918, // cbnz r0, busy
            0xe841, 0x4204, // strex r2, r4, [r1, #16]
            0xb902, // cbnz r2, busy
            0xbf00, // nop
            0xf3bf, 0x8f2f, // busy: clrex
            0xf005, 0x0403, // and r4, r5, #3
            0x3d01, // subs r5, #1
            0xd1e9, // bne start
            0xe7fe, // b .
        ],
    );
    let stats = check(&env, 800, &|| "T32 pairs".into());
    assert_eq!(stats.callouts, 0, "{stats:?}");
    assert!(stats.native_instructions > 700, "{stats:?}");
    for budget in 1..60 {
        check(&env, budget, &|| {
            format!("T32 pairs, {budget} instructions")
        });
    }
}

#[test]
fn an_access_between_a_load_and_its_store_has_both_use_the_monitor() {
    // Each instruction between the exclusive accesses can itself observe
    // another CPU, or changes the address.
    let between: [(&str, u32, u64); 5] = [
        ("a load", 0xe599_4000, 200),       // ldr r4, [r9]
        ("a store", 0xe58a_4000, 200),      // str r4, [r10]
        ("a barrier", 0xf57f_f05b, 200),    // dmb ish
        ("another base", 0xe288_8000, 200), // add r8, r8, #0
        // clrex, which has a monitor to close. The store then fails without a
        // reservation.
        ("a clear", 0xf57f_f01f, 200),
    ];
    for (name, word, calls) in between {
        let env = sharing(v7(), &[0xe198_0f9f, word, 0xe188_1f90]);
        let stats = check(&env, 500, &|| format!("{name} between"));
        assert_eq!(stats.callouts, 0, "{name}: {stats:?}");
        assert_eq!(stats.system, calls, "{name}: {stats:?}");
    }
}

/// A system stores exclusively to clear the monitor before it returns from an
/// exception. The store fails, whatever its address is, if that is aligned.
#[test]
fn a_store_without_any_reservation_fails_in_native_code() {
    for address in [DATA, READ_ONLY, READ_ONLY + 0x1000, DATA + 1, DATA + 4] {
        for size in 0..4u32 {
            // Word, doubleword, byte and halfword: strex r3, r0, [r8]
            let mut env = sharing(v7(), &[0xe188_3f90 | size << 21, 0xe085_5003]);
            env.cpu.regs[8] = address;
            let label = || format!("size {size} at {address:#x}");
            let stats = check(&env, 400, &label);
            let bytes = [4, 8, 1, 2][size as usize];
            if address % bytes == 0 {
                assert_eq!(stats.callouts, 0, "{}: {stats:?}", label());
                assert!(stats.native_instructions > 350, "{}: {stats:?}", label());
            }
            // One that the condition skips, and one with an open monitor.
            env.load_words(CODE, &[0x0188_3f90 | size << 21]);
            check(&env, 400, &label);
            env.monitor.mark_exclusive(DATA + 8, 4);
            check(&env, 400, &label);
        }
    }
}

#[test]
fn accesses_of_different_bytes_are_no_pair() {
    let stores: [(&str, u32); 3] = [
        ("another address", 0xe189_1f90), // strex r1, r0, [r9]
        ("another size", 0xe1e8_1f90),    // strexh r1, r0, [r8]
        ("no load", 0xe1a0_0000),         // nop
    ];
    for (name, store) in stores {
        // ldrex r0, [r8]; store; strex r2, r0, [r8]
        let body = [0xe198_0f9f, store, 0xe188_2f90];
        for budget in [3, 20, 500] {
            let env = sharing(v7(), &body);
            check(&env, budget, &|| format!("{name}, {budget} instructions"));
        }
    }
    // An exclusive store at the start of the loop uses the reservation of the
    // iteration before.
    let mut env = sharing(v7(), &[0xe188_1f90, 0xe280_0001, 0xe198_0f9f]);
    for is_open in [false, true] {
        if is_open {
            env.monitor.mark_exclusive(DATA, 4);
        }
        let stats = check(&env, 500, &|| format!("load after store, {is_open}"));
        assert!(stats.system > 150, "{stats:?}");
        assert_eq!(stats.callouts, 0, "{stats:?}");
    }
}

#[test]
fn a_pair_replaces_a_reservation_of_the_interpreter() {
    let body = [0xe198_0f9f, 0xe280_0001, 0xe188_1f90, 0xe58a_0000];
    for reserved in [DATA, DATA + 64, OTHER_PAGE] {
        let mut env = sharing(v7(), &body);
        env.monitor.mark_exclusive(reserved, 4);
        for budget in [3, 5, 9, 500] {
            check(&env, budget, &|| {
                format!("reservation at {reserved:#x}, {budget} instructions")
            });
        }
        let stats = check(&env, 500, &|| "500 instructions".into());
        assert_eq!(stats.callouts, 0, "{stats:?}");
    }
}

#[test]
fn a_store_that_native_code_cannot_make_is_an_exchange() {
    // The page of the data has compiled code, so its stores call the runtime.
    let body = [0xe198_0f9f, 0xe280_0001, 0xe188_1f90, 0xe085_5001];
    let conditional = [0xe198_0f9f, 0xe310_0001, 0x0188_1f93, 0xe085_5001];
    for body in [body, conditional] {
        for exchanges in [false, true] {
            let mut env = sharing(v7(), &body);
            env.cpu.regs[8] = CODE + 0x800;
            env.exchanges = exchanges;
            let stats = check(&env, 500, &|| format!("exchanges {exchanges}"));
            // The owner of the CPU executes the store that is no exchange.
            assert_eq!(stats.callouts, 0, "{stats:?}");
            assert_eq!(stats.accesses == 0, exchanges, "{stats:?}");
        }
    }
}

#[test]
fn pairs_fault_as_in_the_interpreter() {
    let body = [0xe198_0f9f, 0xe280_0001, 0xe188_1f90];
    for address in [
        DATA + 1,
        DATA + 2,
        DATA + 0xffe,
        READ_ONLY,
        READ_ONLY - 4,
        READ_ONLY + 0x1000,
    ] {
        for exchanges in [false, true] {
            for size in 0..4u32 {
                let body = body.map(|word| match word >> 24 {
                    0xe1 => word | size << 21,
                    _ => word,
                });
                let mut env = sharing(v7(), &body);
                env.cpu.regs[8] = address;
                env.exchanges = exchanges;
                check(&env, 40, &|| format!("size {size} at {address:#x}"));
            }
        }
    }
}

/// The store of a load can be reached by a branch as well as through the
/// straight line. A run natively loads without a reservation once, and the
/// load then makes one in the monitor.
#[test]
fn a_store_elsewhere_gets_its_reservation_after_one_failure() {
    let body = [
        0xe198_0f9f, // ldrex r0, [r8]
        0xe31c_0001, // tst r12, #1
        0x1a00_0001, // bne other
        0xe188_1f90, // strex r1, r0, [r8]
        0xea00_0000, // b next
        0xe188_1f90, // other: strex r1, r0, [r8]
        0xe085_5001, // next: add r5, r5, r1
    ];
    let mut env = sharing(v7(), &body);
    env.cpu.regs[5] = 0;
    let mut jit = RegionJit::new();
    jit.set_threshold(1);
    jit.set_verify(false);
    jit.run(&mut env, 1000);
    assert_eq!(env.cpu.regs[12], 0);
    assert_eq!(env.cpu.regs[5], u32::from(RegionJit::supported()));
    let stats = jit.stats();
    assert!(stats.system > 150, "{stats:?}");
    assert_eq!(stats.callouts, 0, "{stats:?}");
}

/// Registers that random code writes.
const RESULTS: u32 = 8;

/// A random instruction that uses only R0 to R7.
fn register_word(random: &mut Random) -> u32 {
    let [rn, rd, rm] = [0; 3].map(|_| random.below(RESULTS));
    let condition = match random.below(3) {
        0 => random.below(14) << 28,
        _ => 0xe000_0000,
    };
    // MOV and MVN have no first operand.
    let opcode = random.below(16);
    let is_comparison = (8..12).contains(&opcode);
    let rn = if matches!(opcode, 13 | 15) { 0 } else { rn };
    let rd = if is_comparison { 0 } else { rd };
    let sets_flags = u32::from(is_comparison) | random.below(2);
    condition | opcode << 21 | sets_flags << 20 | rn << 16 | rd << 12 | rm
}

/// Appends an exclusive load, instructions between and its store. The store
/// can be conditional or be left out by a branch.
fn push_pair(code: &mut Vec<u32>, random: &mut Random, is_v8: bool) {
    let rn = (8 + random.below(4)) << 16;
    let size = random.below(4) << 21;
    let ordered = if is_v8 { random.below(2) << 8 } else { 0 };
    let rt = 2 * random.below(4);
    code.push(0xe190_0f9f - ordered | rn | rt << 12 | size);
    for _ in 0..random.below(4) {
        code.push(register_word(random));
    }
    let condition = match random.below(4) {
        0 => {
            // A branch to the instruction after the store.
            let between = random.below(3);
            code.push(random.below(14) << 28 | 0x0a00_0000 | between);
            for _ in 0..between {
                code.push(register_word(random));
            }
            0xe000_0000
        }
        1 => random.below(14) << 28,
        _ => 0xe000_0000,
    };
    let source = 2 * random.below(4);
    let rd = (source + 3) % RESULTS;
    code.push(condition | 0x0180_0f90 - ordered | rn | rd << 12 | source | size);
}

#[test]
fn random_pairs_match_the_interpreter() {
    const SEED: u64 = 0x5c_0002;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut native, mut callouts) = (0, 0);
    for case in 0..3_000 {
        let is_v8 = random.one_in(2);
        let profile = if is_v8 {
            Aarch32CoreProfile::cortex_a32_v8a32()
        } else {
            v7()
        };
        let mut env = TestEnv::with_profile(profile);
        randomize(&mut env, &mut random);
        env.shared = true;
        env.exchanges = random.one_in(2);
        env.cpu.regs[8] = DATA;
        env.cpu.regs[9] = DATA + 8 * random.below(3);
        env.cpu.regs[10] = OTHER_PAGE;
        env.cpu.regs[11] = match random.below(8) {
            0 => READ_ONLY,
            1 => DATA + random.below(8),
            2 => CODE + 0x800,
            _ => OTHER_PAGE + 8,
        };
        if random.one_in(4) {
            let base = env.cpu.regs[8 + random.below(3) as usize];
            env.monitor.mark_exclusive(base, 1 << random.below(4));
        }
        let mut code = Vec::new();
        for _ in 0..6 {
            match random.below(6) {
                0 => {
                    // ldr or str rt, [rn, #offset]
                    let load = random.below(2) << 20;
                    let rn = (8 + random.below(3)) << 16;
                    let rt = random.below(RESULTS) << 12;
                    code.push(0xe580_0000 | load | rn | rt | random.below(4) << 2);
                }
                1 => code.push(0xf57f_f01f),
                _ => push_pair(&mut code, &mut random, is_v8),
            }
        }
        let back = (code.len() as u32 + 2).wrapping_neg() & 0x00ff_ffff;
        code.push(0xea00_0000 | back);
        env.load_words(CODE, &code);
        let budget = 1 + random.below(120);
        let stats = check(&env, budget, &|| {
            format!("case {case}: budget {budget} code {code:08x?}")
        });
        native += stats.native_instructions;
        callouts += stats.callouts;
    }
    println!("{native} instructions ran natively and {callouts} as callouts");
    if RegionJit::supported() {
        assert!(native > 100_000);
    }
}
