//! Tests of accesses that often leave the last page of their base register. Native code
//! counts how often, and their regions are compiled again.

use super::env::{CODE, RAM_BASE, TestEnv};
use super::sessions::Session;
use rax_core::guest::Aarch32Isa;

/// The function that the loop of [`walk`] calls.
const FUNCTION: u32 = CODE + 0x100;
/// Behind the call.
const RETURN: u32 = CODE + 16;
const SELF: u32 = 0xeaff_fffe; // b .

/// The most instructions of an iteration of [`walk`].
const LENGTH: u32 = 12;

/// A branch with the opcode and condition of `word`.
fn branch(word: u32, from: u32, to: u32) -> u32 {
    word | to.wrapping_sub(from + 8) >> 2 & 0x00ff_ffff
}

/// A loop with accesses through R8, whose address alternates between two pages if `step`
/// is the size of a page, and through R9, whose address stays the same. The function
/// goes to the end of the loop in two ways, so its region could have those blocks as well.
fn walk(step: u32) -> Session {
    let mut env = TestEnv::new(Aarch32Isa::V7A);
    env.load_words(
        CODE,
        &[
            0xe028_8007,                              // loop: eor r8, r8, r7
            0xe598_1000,                              // ldr r1, [r8]
            0xe081_1002,                              // add r1, r1, r2
            branch(0xeb00_0000, CODE + 12, FUNCTION), // bl function
            0xe588_1000,                              // str r1, [r8]
            0xe599_2000,                              // ldr r2, [r9]
            0xe25c_c001,                              // subs r12, r12, #1
            branch(0x1a00_0000, CODE + 28, CODE),     // bne loop
            SELF,
        ],
    );
    env.load_words(
        FUNCTION,
        &[
            0xe598_3010,                               // ldr r3, [r8, #16]
            0xe313_0001,                               // tst r3, #1
            branch(0x1a00_0000, FUNCTION + 8, RETURN), // bne behind the call
            0xe12f_ff1e,                               // bx lr
        ],
    );
    // The function branches in one of the pages and returns in the other one.
    for page in [2, 3] {
        env.load_words(RAM_BASE + page * 0x1000 + 16, &[page]);
    }
    env.load_words(RAM_BASE + 0x1000, &[0x1234_5677]);
    env.cpu.regs[7] = step;
    env.cpu.regs[8] = RAM_BASE + 0x2000;
    env.cpu.regs[9] = RAM_BASE + 0x1000;
    env.cpu.regs[12] = u32::MAX;
    Session::comparing_pages(env)
}

#[test]
fn accesses_that_change_their_page_are_compiled_again() {
    let mut session = walk(0x1000);
    session.run(10 * LENGTH, &|| "the first iterations".into());
    let blocks = session.jit.blocks();
    let end_of_loop = blocks.iter().filter(|region| region.contains(&RETURN));
    assert_eq!(end_of_loop.count(), 1, "{blocks:x?}");
    assert_eq!(session.jit.stats().scattered, 0);

    // The reports are looked at after each run. The next one starts anywhere, but not in a
    // new region.
    session.jit.set_threshold(i32::MAX as u32);
    for run in 0..40 {
        session.run(3_000 * LENGTH, &|| format!("run {run}"));
    }
    let stats = session.jit.stats();
    assert!(stats.scattered >= 2, "{stats:?}");
    // Each region has the same blocks as before.
    assert_eq!(session.jit.blocks(), blocks);

    let left = session.jit.page_changes_left();
    session.run(1_000 * LENGTH, &|| "without comparisons".into());
    assert_eq!(session.jit.page_changes_left(), left, "a page is compared");
    assert_eq!(session.jit.stats().compiled, stats.compiled);
}

#[test]
fn accesses_that_stay_in_their_page_keep_the_comparison() {
    let mut session = walk(4);
    session.run(10 * LENGTH, &|| "the first iterations".into());
    let left = session.jit.page_changes_left();
    session.run(10_000 * LENGTH, &|| "many iterations".into());
    assert_eq!(session.jit.page_changes_left(), left);
    assert_eq!(session.jit.stats().scattered, 0);
}
