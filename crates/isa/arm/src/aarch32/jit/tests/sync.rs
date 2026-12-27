//! Tests of exclusive, acquiring and releasing accesses, and swaps.

use super::differential::{Random, check, randomize};
use super::env::{CODE, RAM_BASE, READ_ONLY, TestEnv};
use crate::aarch32::jit::views::{Translations, WatchedPage};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

pub(super) const DATA: u32 = RAM_BASE + 0x2000;
pub(super) const OTHER_PAGE: u32 = RAM_BASE + 0x3000;
/// B with a condition and the offset field.
const BNE: u32 = 0x1a00_0000;
const SUBS_R12: u32 = 0xe25c_c001; // subs r12, r12, #1

/// Appends a branch that repeats `body` R12 times.
fn repeat(body: &[u32]) -> Vec<u32> {
    let mut code = body.to_vec();
    code.push(SUBS_R12);
    let distance = code.len() as u32 + 2;
    code.push(BNE | distance.wrapping_neg() & 0x00ff_ffff);
    code.push(0xeaff_fffe); // b .
    code
}

/// A CPU that runs `body` 100 times with data addresses in R8 to R10.
pub(super) fn looping(profile: Aarch32CoreProfile, body: &[u32]) -> TestEnv {
    let mut env = TestEnv::with_profile(profile);
    randomize(&mut env, &mut Random::new(0x10c));
    env.cpu.regs[8] = DATA;
    env.cpu.regs[9] = DATA + 8;
    env.cpu.regs[10] = OTHER_PAGE;
    env.cpu.regs[12] = 100;
    env.load_words(CODE, &repeat(body));
    env
}

pub(super) fn v7() -> Aarch32CoreProfile {
    Aarch32CoreProfile::for_isa(Aarch32Isa::V7A)
}

#[test]
fn exclusive_pairs_of_all_sizes_stay_in_native_code() {
    let v8 = Aarch32CoreProfile::cortex_a32_v8a32();
    let cases: [(&str, Aarch32CoreProfile, [u32; 3]); 8] = [
        // ldrex r0, [r8]; add r0, r0, #1; strex r1, r0, [r8]
        ("word", v7(), [0xe198_0f9f, 0xe280_0001, 0xe188_1f90]),
        ("byte", v7(), [0xe1d8_0f9f, 0xe280_0001, 0xe1c8_1f90]),
        ("halfword", v7(), [0xe1f8_0f9f, 0xe280_0001, 0xe1e8_1f90]),
        // ldrexd r0, r1, [r8]; add r0, r0, #1; strexd r3, r0, r1, [r8]
        ("doubleword", v7(), [0xe1b8_0f9f, 0xe280_0001, 0xe1a8_3f90]),
        ("ordered word", v8, [0xe198_0e9f, 0xe280_0001, 0xe188_1e90]),
        ("ordered byte", v8, [0xe1d8_0e9f, 0xe280_0001, 0xe1c8_1e90]),
        (
            "ordered halfword",
            v8,
            [0xe1f8_0e9f, 0xe280_0001, 0xe1e8_1e90],
        ),
        (
            "ordered doubleword",
            v8,
            [0xe1b8_0e9f, 0xe280_0001, 0xe1a8_3e90],
        ),
    ];
    for (name, profile, body) in cases {
        let env = looping(profile, &body);
        let stats = check(&env, 1000, &|| format!("exclusive {name}"));
        assert_eq!(stats.callouts, 0, "{name}: {stats:?}");
        assert!(stats.native_instructions > 900, "{name}: {stats:?}");
    }
}

#[test]
fn thumb_exclusives_have_offsets() {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.cpu.cpsr.t = true;
    env.cpu.regs[1] = DATA - 0x3fc;
    env.cpu.regs[4] = 100;
    env.load_halfwords(
        CODE,
        &[
            0xe851, 0x0fff, // ldrex r0, [r1, #1020]
            0x3001, // adds r0, #1
            0xe841, 0x02ff, // strex r2, r0, [r1, #1020]
            0x2a00, // cmp r2, #0
            0xd1f8, // bne start
            0x3c01, // subs r4, #1
            0xd1f6, // bne start
            0xe7fe, // b .
        ],
    );
    let stats = check(&env, 1000, &|| "LDREX and STREX with an offset".into());
    assert_eq!(stats.callouts, 0, "{stats:?}");
    assert!(stats.native_instructions > 900, "{stats:?}");
}

#[test]
fn a_store_exclusive_without_its_reservation_fails() {
    // Each with whether a reservation of other bytes is open.
    let cases: [(&str, bool, Vec<u32>); 7] = [
        ("no load", false, vec![0xe188_1f90]), // strex r1, r0, [r8]
        // strexd r1, r2, r3, [r8]
        ("no load of a doubleword", false, vec![0xe1a8_1f92]),
        // strexb r1, r0, [r11]
        ("no load of an unmapped byte", false, vec![0xe1cb_1f90]),
        (
            "a second store",
            false,
            // ldrex r0, [r8]; strex r1, r0, [r8]; strex r2, r0, [r8]
            vec![0xe198_0f9f, 0xe188_1f90, 0xe188_2f90],
        ),
        // ldrex r0, [r8]; strex r1, r0, [r9]
        ("another address", true, vec![0xe198_0f9f, 0xe189_1f90]),
        // ldrex r0, [r8]; strexh r1, r0, [r8]
        ("another size", true, vec![0xe198_0f9f, 0xe1e8_1f90]),
        // ldrex r0, [r8]; clrex; strex r1, r0, [r8]
        (
            "a cleared monitor",
            false,
            vec![0xe198_0f9f, 0xf57f_f01f, 0xe188_1f90],
        ),
    ];
    for (name, is_open, body) in cases {
        let mut env = looping(v7(), &body);
        env.cpu.regs[11] = READ_ONLY + 0x1000;
        let stats = check(&env, 1000, &|| format!("STREX after {name}"));
        if !is_open {
            assert_eq!(stats.callouts, 0, "{name}: {stats:?}");
        }

        let mut single = env.clone();
        single.load_words(CODE + 4 * body.len() as u32, &[0xeaff_fffe]);
        for budget in 1..=body.len() as u32 + 1 {
            check(&single, budget, &|| {
                format!("STREX after {name}, {budget} instructions")
            });
        }
    }
}

#[test]
fn an_abandoned_reservation_leaves_stores_to_other_pages_native() {
    // ldrex r0, [r8]; str r0, [r10]; str r1, [r10, #4]; str r2, [r10, #8]
    let body = [0xe198_0f9f, 0xe58a_0000, 0xe58a_1004, 0xe58a_2008];
    let env = looping(v7(), &body);
    let stats = check(&env, 1000, &|| "abandoned reservations".into());
    assert_eq!(stats.callouts, 0, "{stats:?}");
    assert!(stats.native_instructions > 900, "{stats:?}");
}

#[test]
fn stores_to_the_reserved_page_call_the_runtime() {
    // ldrex r0, [r8]; str r0, [r9]; strex r1, r0, [r8]; str r0, [r9, #4]
    let body = [0xe198_0f9f, 0xe589_0000, 0xe188_1f90, 0xe589_0004];
    let env = looping(v7(), &body);
    let stats = check(&env, 1000, &|| "stores to the reserved page".into());
    // The first store and the exclusive store of each iteration.
    assert!((150..=200).contains(&stats.system), "{stats:?}");
    assert_eq!(stats.callouts, 0, "{stats:?}");
}

#[test]
fn clrex_ends_both_kinds_of_reservation() {
    // ldrex r0, [r8]; clrex; str r0, [r9]
    let body = [0xe198_0f9f, 0xf57f_f01f, 0xe589_0000];
    let stats = check(&looping(v7(), &body), 1000, &|| "CLREX".into());
    assert_eq!(stats.callouts, 0, "{stats:?}");

    let mut env = looping(v7(), &body[1..]);
    env.monitor.mark_exclusive(DATA, 4);
    let stats = check(&env, 1000, &|| "CLREX of an open monitor".into());
    assert_eq!((stats.callouts, stats.system), (0, 1), "{stats:?}");
    assert!(stats.native_instructions > 900, "{stats:?}");
}

#[test]
fn a_reservation_outlives_the_region() {
    // ldrex r0, [r8]; add r0, r0, #1; strex r1, r0, [r8]
    let env = looping(v7(), &[0xe198_0f9f, 0xe280_0001, 0xe188_1f90]);
    for budget in 1..40 {
        check(&env, budget, &|| format!("{budget} instructions"));
    }
    // ldrex r0, [r8]; mrc p15, 0, r2, c0, c0, 5; strex r1, r0, [r8]
    let mut env = looping(v7(), &[0xe198_0f9f, 0xee10_2fb0, 0xe188_1f90]);
    env.cpu
        .change_mode(crate::aarch32::cpu::ProcessorMode::Supervisor);
    env.cpu.cpsr.mode = crate::aarch32::cpu::ProcessorMode::Supervisor as u8;
    env.cpu.regs[13] = DATA;
    check(&env, 1000, &|| "a callout between the accesses".into());
}

#[test]
fn ordered_accesses_run_in_native_code_and_fault_when_unaligned() {
    let v8 = Aarch32CoreProfile::cortex_a32_v8a32();
    let sizes: [(&str, u32, [u32; 2]); 3] = [
        // lda r0, [r8]; stl r0, [r10]
        ("word", 4, [0xe198_0c9f, 0xe18a_fc90]),
        ("byte", 1, [0xe1d8_0c9f, 0xe1ca_fc90]),
        ("halfword", 2, [0xe1f8_0c9f, 0xe1ea_fc90]),
    ];
    for (name, size, body) in sizes {
        let env = looping(v8, &body);
        let stats = check(&env, 400, &|| format!("ordered {name}"));
        assert_eq!(stats.callouts, 0, "{name}: {stats:?}");
        assert!(stats.native_instructions > 350, "{name}: {stats:?}");

        for register in [8, 10] {
            for offset in 1..4 {
                let mut env = env.clone();
                env.cpu.regs[register] += offset;
                check(&env, 40, &|| {
                    format!("ordered {name}, R{register} plus {offset}")
                });
                if offset % size != 0 {
                    // The access faults, so the loop does not get to its end.
                    let mut run = env.clone();
                    super::differential::interpret(&mut run, 40);
                    assert!(run.event.is_some(), "{name} {offset}");
                }
            }
        }
    }
}

#[test]
fn swaps_run_in_native_code() {
    for profile in [v7(), Aarch32CoreProfile::arm926ejs(true)] {
        // swp r0, r1, [r8]; swpb r2, r0, [r9]; swp r3, r3, [r8]
        let body = [0xe108_0091, 0xe149_2090, 0xe108_3093];
        let env = looping(profile, &body);
        let stats = check(&env, 500, &|| format!("swaps on {:?}", profile.isa));
        assert_eq!(stats.callouts, 0, "{stats:?}");
        assert!(stats.native_instructions > 450, "{stats:?}");
        for offset in 1..4 {
            for unaligned_faults in [false, true] {
                let mut env = env.clone();
                env.cpu.regs[8] += offset;
                env.cpu.cp15.sctlr.set_a(unaligned_faults);
                check(&env, 50, &|| {
                    format!("swaps on {:?} at offset {offset}", profile.isa)
                });
            }
        }
    }
}

#[test]
fn a_read_only_page_has_no_native_reservation() {
    // ldrex r0, [r8]; add r2, r2, r0
    let mut env = looping(v7(), &[0xe198_0f9f, 0xe082_2000]);
    env.cpu.regs[8] = READ_ONLY;
    let stats = check(&env, 300, &|| "LDREX from a read-only page".into());
    assert_eq!((stats.callouts, stats.system), (0, 75), "{stats:?}");
    // The exclusive store and the swap fault.
    for word in [0xe188_1f90, 0xe108_0091] {
        let mut env = looping(v7(), &[0xe198_0f9f, 0xe082_2000, word]);
        env.cpu.regs[8] = READ_ONLY;
        check(&env, 300, &|| format!("{word:#010x} to a read-only page"));
    }
}

/// A random synchronization instruction or store with addresses in R8 to R11
/// and results in R0 to R7.
fn a32_word(random: &mut Random, is_v8: bool) -> u32 {
    let rn = (8 + random.below(4)) << 16;
    let rt = 2 * random.below(4);
    let rd = (2 * random.below(4) + 1) << 12;
    // Word, doubleword, byte and halfword.
    let size = random.below(4) << 21;
    let ordered = if is_v8 && random.below(2) == 0 {
        0x0000_0100
    } else {
        0
    };
    match random.below(12) {
        0..=3 => 0xe190_0f9f - ordered | rn | rt << 12 | size,
        4..=7 => 0xe180_0f90 - ordered | rn | rd | rt | size,
        8 => 0xf57f_f01f,
        9 if is_v8 => {
            // There is no ordered access of a doubleword.
            let size = if size == 1 << 21 { 0 } else { size };
            if random.below(2) == 0 {
                0xe190_0c9f | rn | rt << 12 | size
            } else {
                0xe180_fc90 | rn | rt | size
            }
        }
        9 => 0xe100_0090 | rn | rd | rt | random.below(2) << 22,
        10 => 0xe580_0000 | rn | rt << 12 | random.below(4) << 2,
        _ => 0xe5c0_0000 | rn | rt << 12 | random.below(16),
    }
}

/// A random T32 exclusive, `CLREX` or store with the registers of
/// [`a32_word`].
fn t32_halfwords(random: &mut Random) -> [u16; 2] {
    let rn = 8 + random.below(4) as u16;
    let rt = 2 * random.below(4) as u16;
    let rd = 2 * random.below(4) as u16 + 1;
    let offset = random.below(3) as u16;
    // Byte, halfword and doubleword.
    let size = [4, 5, 7][random.below(3) as usize];
    let rt2 = if size == 7 { (rt + 2) % 8 } else { 15 };
    match random.below(8) {
        0 | 1 => [0xe850 | rn, 0x0f00 | rt << 12 | offset],
        2 | 3 => [0xe840 | rn, rd << 8 | rt << 12 | offset],
        4 => [0xe8d0 | rn, 0x000f | rt << 12 | rt2 << 8 | size << 4],
        5 => [0xe8c0 | rn, rd | rt << 12 | rt2 << 8 | size << 4],
        6 => [0xf3bf, 0x8f2f],
        // str.w rt, [rn, #offset]
        _ => [0xf8c0 | rn, rt << 12 | offset * 4],
    }
}

#[test]
fn random_synchronization_matches_the_interpreter() {
    const SEED: u64 = 0x5c_0001;
    println!("seed {SEED:#x}");
    let mut random = Random::new(SEED);
    let (mut native, mut callouts) = (0, 0);
    for case in 0..3_000 {
        let is_v8 = random.below(2) == 0;
        let profile = if is_v8 {
            Aarch32CoreProfile::cortex_a32_v8a32()
        } else {
            v7()
        };
        let mut env = TestEnv::with_profile(profile);
        randomize(&mut env, &mut random);
        env.cpu.regs[8] = DATA;
        env.cpu.regs[9] = DATA + 4 * random.below(3);
        env.cpu.regs[10] = OTHER_PAGE;
        env.cpu.regs[11] = match random.below(8) {
            0 => READ_ONLY,
            1 => DATA + random.below(8),
            2 => OTHER_PAGE - 4,
            _ => OTHER_PAGE + 8,
        };
        if random.below(4) == 0 {
            let base = env.cpu.regs[8 + random.below(3) as usize];
            env.monitor.mark_exclusive(base, 1 << random.below(4));
        }
        let thumb = random.below(2) == 0;
        env.cpu.cpsr.t = thumb;
        if thumb {
            let mut code: Vec<u16> = (0..12).flat_map(|_| t32_halfwords(&mut random)).collect();
            code.push(0xe7e6); // b start
            env.load_halfwords(CODE, &code);
        } else {
            let mut code: Vec<u32> = (0..12).map(|_| a32_word(&mut random, is_v8)).collect();
            code.push(0xeaff_fff2); // b start
            env.load_words(CODE, &code);
        }
        let budget = 1 + random.below(120);
        let stats = check(&env, budget, &|| {
            let bytes = &env.memory.bytes[..52];
            format!("case {case}: thumb {thumb} budget {budget} code {bytes:02x?}")
        });
        native += stats.native_instructions;
        callouts += stats.callouts;
    }
    println!("{native} instructions ran natively and {callouts} as callouts");
    assert!(native > 40_000);
}

#[test]
fn a_watched_page_is_not_translated_at_any_address() {
    let mut memory = [0u8; 2];
    let [first, second] = memory.each_mut().map(|byte| byte as *mut u8);
    let mut table = Translations::new();
    table.fill(0x1000, first);
    table.fill(0x2000, second);
    table.fill(0x3000, first);
    table.watch(Some(WatchedPage {
        address: 0x1000,
        host: Some(first as u64),
    }));
    assert!(!table.covers(0x1000));
    assert!(table.covers(0x2ffc));
    assert!(!table.covers(0x3000));
    assert!(!table.accepts(0x1000, second));
    assert!(!table.accepts(0x5000, first));
    assert!(table.accepts(0x5000, second));
    table.watch(None);
    assert!(table.accepts(0x1000, first));
    table.fill(0x1000, first);
    assert!(table.covers(0x1000));
}
