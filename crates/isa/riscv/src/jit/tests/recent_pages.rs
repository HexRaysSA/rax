//! Accesses that look at the last page of their base register first.
//!
//! The random programs of `programs` run with and without them. Here are the
//! addresses that could look like the last page to a wrong comparison, and the choice
//! of the accesses that do not look there.

use rax_smir::optimize::OptLevel;

use super::asm::*;
use super::scatter_accesses;
use super::translation::{
    A, D, FUNCTION, FUNCTIONS, Hart, KERNEL, PROGRAM, R, V, VALUE, VALUES, entry, leaf, xor,
};
use crate::jit::verify_enabled;

const PAGE: u64 = 0x1000;
/// Holds the address of the operands.
const POINTER: u32 = 13;
/// Values of [`POINTER`] for the first and the second body.
const FIRST: u8 = 20;
const SECOND: u8 = 21;
const COUNT: u8 = 5;

/// Instructions with operands at [`POINTER`], and the bytes that they cover.
fn bodies() -> Vec<(&'static str, Vec<u32>, u64)> {
    vec![
        ("lbu", vec![lbu(16, POINTER, 0)], 1),
        ("lhu", vec![lhu(16, POINTER, 0)], 2),
        ("ld", vec![ld(16, POINTER, 0)], 8),
        ("sb", vec![sb(10, POINTER, 0)], 1),
        ("sd", vec![sd(10, POINTER, 0)], 8),
        ("fld", vec![fld(4, POINTER, 0)], 8),
        ("fsd", vec![fsd(5, POINTER, 0)], 8),
        ("ld, ld", vec![ld(16, POINTER, 0), ld(17, POINTER, 8)], 16),
        (
            "lbu, sb",
            vec![lbu(16, POINTER, 0), sb(10, POINTER, 64)],
            65,
        ),
        ("ld, sd", vec![ld(16, POINTER, -8), sd(16, POINTER, 8)], 16),
    ]
}

/// Whether both harts have the same state and memory.
fn assert_agree(native: &Hart, direct: &Hart, label: &str) {
    let states = [native, direct].map(|hart| hart.cpu.checkpoint_state());
    assert_eq!(states[0], states[1], "{label}");
    assert!(native.memory() == direct.memory(), "{label}");
}

/// The bits of an address that a test of the page could lose: the operand begins in
/// another page and ends in the last one or behind the end of the address space.
#[test]
fn no_other_address_looks_like_the_recent_page() {
    let mut traps = 0;
    for (name, body, bytes) in bodies() {
        let program = [
            &[addi(POINTER, FIRST.into(), 0)][..],
            &body,
            &[addi(POINTER, SECOND.into(), 0)],
            &body,
            &[ECALL],
        ]
        .concat();
        let mut harts = [true, false].map(|is_native| {
            let mut hart = Hart::new(&program);
            // The pages of a store and of a load: one to write, one to read only.
            hart.double(leaf(0, VALUE + PAGE), entry(VALUES[1], V | R | A | D));
            (hart, is_native)
        });
        for page in [VALUE, VALUE + PAGE] {
            let others = [
                page,
                !page & !(PAGE - 1),
                0u64.wrapping_sub(PAGE),
                page ^ 1 << 12,
                page ^ 1 << 22,
                page ^ 1 << 38,
                page ^ 1 << 63,
                page ^ 0xFFFF << 48,
            ];
            let near_the_end = (1..=bytes).map(|distance| PAGE - distance);
            for offset in near_the_end.chain([0, 1, 8, 0x40]) {
                for other in others {
                    // The entry of the pointer is unused if the program begins behind
                    // the first accesses.
                    for skipped in [0, 1 + body.len() as u64] {
                        for (hart, is_native) in &mut harts {
                            hart.cpu.set_x(FIRST, page + 0x40);
                            hart.cpu.set_x(SECOND, other | offset);
                            hart.cpu.set_x(10, offset * 0x0101_0101);
                            hart.cpu.set_pc(PROGRAM + 4 * skipped);
                            if skipped != 0 {
                                hart.cpu.invalidate_jit_fast_tlb();
                            }
                            hart.finish(*is_native);
                        }
                        let label = format!("{name}, {page:#x}, {:#x}, {skipped}", other | offset);
                        assert_agree(&harts[0].0, &harts[1].0, &label);
                    }
                }
            }
        }
        traps += harts[0].0.cpu.x(9);
    }
    assert!(traps > 1000, "{traps} traps");
}

/// A page with translated code is not the recent page of a store any more. The first
/// store happens before the hart has seen the function.
#[test]
fn a_store_through_a_recent_page_reaches_code() {
    const PASSES: u64 = 100;
    let program = [
        sw(14, 15, 8),
        FENCE_I,
        jalr(1, 12, 0),
        xor(14, 14, 16),
        addi(COUNT.into(), COUNT.into(), -1),
        bne(COUNT.into(), 0, -20),
        ECALL,
    ];
    let words = [addi(6, 6, 1), addi(6, 6, 9)].map(u64::from);
    let [native, direct] = [true, false].map(|is_native| {
        let mut hart = Hart::new(&program);
        hart.double(leaf(0, VALUE + PAGE), entry(FUNCTIONS[0], KERNEL));
        hart.cpu.set_x(12, FUNCTION);
        hart.cpu.set_x(14, words[1]);
        hart.cpu.set_x(15, VALUE + PAGE);
        hart.cpu.set_x(16, words[0] ^ words[1]);
        hart.cpu.set_x(COUNT, PASSES);
        hart.finish(is_native);
        hart
    });
    assert_agree(&native, &direct, "stores to code");
    assert_eq!(native.cpu.x(6), PASSES / 2 * (3 + 1 + 3 + 9));
}

/// Accesses of all regions that look at their last page first.
fn compared(hart: &Hart) -> usize {
    let accesses = (PROGRAM..PROGRAM + PAGE).step_by(4);
    let regions = || hart.cpu.jit.regions.values();
    accesses
        .filter(|&pc| regions().any(|region| region.code.compared_pages.has(pc)))
        .count()
}

/// A hart that looks at the last page of all accesses, on every host.
fn comparing_hart(program: &[u32]) -> Hart {
    let mut hart = Hart::new(program);
    scatter_accesses(&mut hart.cpu, PROGRAM..PROGRAM);
    hart
}

/// A loop that loads from [`POINTER`] and moves it by turns. Harts share code that does
/// not look at the last page, so each test case has a program with its own `number`.
fn alternating(number: i32) -> [u32; 7] {
    [
        ld(16, POINTER, 0),
        add(6, 6, 16),
        addi(17, 0, number),
        xor(POINTER, POINTER, 19),
        addi(COUNT.into(), COUNT.into(), -1),
        bne(COUNT.into(), 0, -20),
        ECALL,
    ]
}

/// The hart compiles a region again if an access of it changes its page most of the
/// time. This access then goes into the whole table.
#[test]
fn frequent_changes_of_a_page_lead_to_other_code() {
    if verify_enabled() {
        // Verification does without the fast TLB.
        return;
    }
    const PASSES: u64 = 150_000;
    for (distance, expected) in [(PAGE, 0), (0x100, 1)] {
        let mut hart = comparing_hart(&alternating(1 + expected as i32));
        hart.double(leaf(0, VALUE + PAGE), entry(VALUES[1], KERNEL));
        hart.double(VALUES[0], 3);
        hart.double(VALUES[1], 5);
        hart.double(VALUES[0] + 0x100, 5);
        hart.cpu.set_x(19, distance);
        hart.cpu.set_x(COUNT, 1);
        hart.finish(true);
        assert_eq!(compared(&hart), 1, "{distance:#x}");
        // Each of the first two runs is one burst with a report at its end. The last
        // one has the new code.
        for passes in [PASSES, PASSES, 100] {
            hart.cpu.set_pc(PROGRAM);
            hart.cpu.set_x(6, 0);
            hart.cpu.set_x(COUNT, passes);
            hart.finish(true);
            assert_eq!(hart.cpu.x(6), passes / 2 * (3 + 5), "{distance:#x}");
        }
        assert_eq!(compared(&hart), expected, "{distance:#x}");
    }
}

/// The hart knows from the arrivals at a function that a pointer is in another page
/// each time.
#[test]
fn accesses_through_a_pointer_that_moves_do_not_look_at_the_last_page() {
    for (step, expected) in [(PAGE, 1), (8, 2)] {
        // With one program for both, the second hart would use the code of the first.
        let program = [ld(16, POINTER, 0), ld(17, 12, expected * 8), ECALL];
        let mut hart = comparing_hart(&program);
        for _ in 0..64 {
            let address = hart.cpu.x(POINTER as u8) + step;
            hart.cpu.set_x(POINTER as u8, address);
            hart.cpu.jit.arrivals.add(PROGRAM, &hart.cpu.x);
        }
        hart.cpu.set_x(POINTER as u8, VALUE);
        hart.finish(true);
        assert_eq!(compared(&hart), expected as usize, "step {step:#x}");
    }
}

/// Code of another hart that looks at the last page of a scattered access is not for
/// this one.
#[test]
fn a_hart_with_scattered_accesses_has_its_own_code() {
    // Harts share the code of the latest few programs at an address. No other test, which
    // could run at the same time, has a program at this one.
    const ALONE: u64 = PROGRAM + 0xF00;
    let program = [ld(16, POINTER, 0), addi(16, 16, 0x5A5), ECALL];
    let run = |scattered: u64| {
        let mut hart = Hart::new(&[]);
        hart.words(ALONE, &program);
        hart.cpu.set_pc(ALONE);
        scatter_accesses(&mut hart.cpu, ALONE..ALONE + scattered);
        hart.finish(true);
        assert_eq!(hart.cpu.x(16), 3 + 0x5A5);
        (compared(&hart), hart.cpu.jit_stats().compilations != 0)
    };
    assert_eq!(run(0), (1, true));
    assert_eq!(run(0), (1, false));
    assert_eq!(run(4), (0, true));
    assert_eq!(run(4), (0, false));
}

/// Without optimization as well, the accesses find their last page.
#[test]
fn every_level_looks_at_the_last_page() {
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let mut hart = comparing_hart(&alternating(3));
        hart.cpu.set_x(COUNT, 1);
        while hart.cpu.pc() != PROGRAM + 24 {
            hart.cpu.run_jit(5, level);
        }
        assert_eq!(compared(&hart), 1, "{level:?}");
    }
}
