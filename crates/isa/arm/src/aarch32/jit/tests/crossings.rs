//! Tests of accesses that start in one page and end in the next one.
//!
//! Native code executes them itself if both pages have native translations. It copies
//! the bytes if the pages are apart from each other in the host.

use super::differential::{Random, randomize};
use super::env::{CODE, RAM_BASE, RAM_PAGES, RAM_SIZE, READ_ONLY, TestEnv};
use super::sessions::Session;
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_smir::abi::aarch32::region::A32_TLB_ENTRIES;

const PAGE: u32 = 0x1000;
const SELF: u32 = 0xeaff_fffe; // b .
const ITERATIONS: u32 = 300;

/// An access with the base register R8, and the number of bytes from the address in it
/// to the page boundary.
#[derive(Clone, Copy)]
struct Crossing {
    word: u32,
    before: u32,
    is_store: bool,
}

const fn load(word: u32, before: u32) -> Crossing {
    Crossing {
        word,
        before,
        is_store: false,
    }
}

const fn store(word: u32, before: u32) -> Crossing {
    Crossing {
        word,
        before,
        is_store: true,
    }
}

const CROSSINGS: [Crossing; 39] = [
    load(0xe598_1000, 1),   // ldr r1, [r8]
    load(0xe598_1000, 3),   // ldr r1, [r8]
    load(0xe698_100b, 2),   // ldr r1, [r8], r11
    load(0xe538_1002, 1),   // ldr r1, [r8, #-2]!
    load(0x2598_1000, 2),   // ldrcs r1, [r8]
    load(0xe1d8_10b0, 1),   // ldrh r1, [r8]
    load(0xe1d8_10f0, 1),   // ldrsh r1, [r8]
    load(0xe1c8_00d0, 4),   // ldrd r0, r1, [r8]
    load(0xe898_001f, 4),   // ldm r8, {r0-r4}
    load(0xe898_001f, 16),  // ldm r8, {r0-r4}
    load(0xe8b8_001f, 8),   // ldm r8!, {r0-r4}
    load(0xed98_0b00, 4),   // vldr d0, [r8]
    load(0xec98_0b08, 20),  // vldm r8, {d0-d3}
    load(0xf428_0a0f, 9),   // vld1.8 {d0, d1}, [r8]
    load(0xf428_0a0d, 2),   // vld1.8 {d0, d1}, [r8]!
    load(0xf428_0a4f, 10),  // vld1.16 {d0, d1}, [r8]
    load(0xf428_040f, 11),  // vld3.8 {d0-d2}, [r8]
    load(0xf428_004f, 6),   // vld4.16 {d0-d3}, [r8]
    load(0xf4a8_0c8f, 1),   // vld1.32 {d0[]}, [r8]
    store(0xe588_1000, 1),  // str r1, [r8]
    store(0xe588_1000, 2),  // str r1, [r8]
    store(0xe488_1004, 3),  // str r1, [r8], #4
    store(0xe688_100b, 2),  // str r1, [r8], r11
    store(0x2588_1000, 1),  // strcs r1, [r8]
    store(0xe1c8_10b0, 1),  // strh r1, [r8]
    store(0xe1c8_00f0, 4),  // strd r0, r1, [r8]
    store(0xe888_001f, 8),  // stm r8, {r0-r4}
    store(0xe988_001f, 12), // stmib r8, {r0-r4}
    store(0xe8a8_001f, 4),  // stm r8!, {r0-r4}
    store(0xed88_0b00, 4),  // vstr d0, [r8]
    store(0xec88_0b08, 4),  // vstm r8, {d0-d3}
    store(0xec88_0b10, 28), // vstm r8, {d0-d7}
    store(0xf408_0a0f, 3),  // vst1.8 {d0, d1}, [r8]
    store(0xf408_0a0d, 13), // vst1.8 {d0, d1}, [r8]!
    store(0xf408_0a0b, 6),  // vst1.8 {d0, d1}, [r8], r11
    store(0xf408_0a4f, 14), // vst1.16 {d0, d1}, [r8]
    store(0xf408_040f, 5),  // vst3.8 {d0-d2}, [r8]
    store(0xf408_004f, 10), // vst4.16 {d0-d3}, [r8]
    store(0xf488_030f, 3),  // vst4.8 {d0[0], d1[0], d2[0], d3[0]}, [r8]
];

/// Has more bytes than native code copies.
const LONG: Crossing = store(0xec88_0b20, 60); // vstm r8, {d0-d15}

/// Executes the access in a loop with R8 at `address`. The data of each iteration
/// goes into R5, or comes from it. A load and a store through R8 make sure that it has
/// a recent page. Returns the number of accesses that the runtime has executed in code
/// that looks at the recent page and in code that does not, or `None` after a fault.
fn repeat(mut env: TestEnv, crossing: &Crossing, address: u32) -> Option<[u64; 2]> {
    let word = crossing.word;
    env.cpu.regs[7] = 0;
    env.cpu.regs[9] = address;
    env.cpu.regs[12] = ITERATIONS;
    let code = env.cpu.regs[15];
    let program = [
        0xe1a0_8009, // loop: mov r8, r9
        0xe081_1005, // add r1, r1, r5
        0xee00_1a90, // vmov s1, r1
        0xe7d8_6007, // ldrb r6, [r8, r7]
        0xe7c8_6007, // strb r6, [r8, r7]
        0xe155_0001, // cmp r5, r1
        word,        // the access
        0xe0a5_5006, // adc r5, r5, r6
        0xe025_5001, // eor r5, r5, r1
        0xe025_5008, // eor r5, r5, r8
        0xe085_53e0, // add r5, r5, r0, ror #7
        0xee10_1a90, // vmov r1, s1
        0xe25c_c001, // subs r12, r12, #1
        0x1aff_fff1, // bne loop
        SELF,
    ];
    env.load_words(code, &program);
    let end = code + 4 * program.len() as u32;
    let mut runs = [0; 2];
    for (is_scattered, runs) in [false, true].into_iter().zip(&mut runs) {
        let mut session = Session::comparing_pages(env.clone());
        if is_scattered {
            session.jit.scatter((code..end).step_by(4));
        }
        for budget in [12, 1_000, ITERATIONS * 14] {
            let label = || {
                format!("{word:#010x} at {address:#x}, budget {budget}, scattered: {is_scattered}")
            };
            session.run(budget, &label);
            if session.expected.event.is_some() {
                return None;
            }
        }
        let stats = session.jit.stats();
        assert!(
            stats.native_instructions > u64::from(ITERATIONS) * 12,
            "{word:#010x}: {stats:?}"
        );
        *runs = stats.system;
    }
    Some(runs)
}

/// A core whose accesses can be misaligned, with data in its registers and RAM.
fn machine() -> TestEnv {
    let profile = Aarch32CoreProfile::for_isa(Aarch32Isa::V7A);
    let mut env = TestEnv::with_profile(profile);
    randomize(&mut env, &mut Random::new(0xc205));
    env.cpu.cpsr.e = false;
    env
}

fn boundary(page: u32) -> u32 {
    RAM_BASE + page * PAGE
}

fn assert_native(crossing: &Crossing, env: TestEnv) {
    let runs = repeat(env, crossing, boundary(2) - crossing.before);
    let runs = runs.expect("both pages are RAM");
    assert!(
        runs.iter().all(|&runs| runs <= 2),
        "{:#010x}: {runs:?}",
        crossing.word
    );
}

#[test]
fn pages_in_one_piece_need_no_runtime() {
    for crossing in &CROSSINGS {
        assert_native(crossing, machine());
    }
}

/// The memory next to the first page in the host is that of another page.
#[test]
fn pages_apart_from_each_other_need_no_runtime() {
    for crossing in &CROSSINGS {
        for big_endian in [false, true] {
            let mut env = machine();
            env.exchange_pages(2, 4);
            env.cpu.cpsr.e = big_endian;
            assert_native(crossing, env);
        }
    }
}

#[test]
fn the_runtime_executes_long_accesses_to_pages_apart_from_each_other() {
    assert_native(&LONG, machine());
    let mut env = machine();
    env.exchange_pages(2, 4);
    let runs = repeat(env, &LONG, boundary(2) - LONG.before).expect("both pages are RAM");
    let least = u64::from(ITERATIONS) - 20;
    assert!(runs.iter().all(|&runs| runs >= least), "{runs:?}");
}

#[test]
fn a_second_page_can_refuse_the_access() {
    for crossing in &CROSSINGS {
        let word = crossing.word;
        let end = RAM_BASE + RAM_SIZE - crossing.before;
        assert_eq!(repeat(machine(), crossing, end), None, "{word:#010x}");
        let runs = repeat(machine(), crossing, READ_ONLY - crossing.before);
        assert_eq!(runs.is_none(), crossing.is_store, "{word:#010x}");
    }
}

/// The page behind the last one is the first one of the address space.
#[test]
fn the_address_space_has_no_end() {
    for crossing in &CROSSINGS {
        let mut env = machine();
        env.move_ram(0u32.wrapping_sub(4 * PAGE));
        repeat(env, crossing, 0u32.wrapping_sub(crossing.before));
    }
}

/// An entry of the translation table stands for the page in its tag, also if it has
/// the distance of the first page.
#[test]
fn a_page_with_the_same_slot_is_not_the_second_one() {
    let mut env = machine();
    let far = RAM_PAGES + A32_TLB_ENTRIES as u32;
    env.add_page(far as usize);
    env.cpu.regs[6] = boundary(far) + 8;
    env.cpu.regs[7] = boundary(RAM_PAGES) - 8;
    env.cpu.regs[8] = boundary(RAM_PAGES) - 2;
    env.load_words(
        CODE,
        &[
            0xe596_1000, // ldr r1, [r6]
            0xe597_2000, // ldr r2, [r7]
            0xe598_3000, // ldr r3, [r8]
            SELF,
        ],
    );
    for is_scattered in [false, true] {
        let mut session = Session::comparing_pages(env.clone());
        if is_scattered {
            session.jit.scatter((CODE..CODE + 12).step_by(4));
        }
        session.run(4, &|| "a load at the end of the RAM".into());
        let event = session.expected.event.expect("the RAM has an end");
        assert!(event.contains("Fault"), "{event}");
    }
}
