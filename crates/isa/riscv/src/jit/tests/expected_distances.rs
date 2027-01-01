//! Loads that decide a branch and expect the host address of their operand.
//!
//! The random programs of `programs` contain such loads as well, with pages in
//! another order in the host memory. These tests look at the number of mistakes.

use super::super::runtime::verify_enabled;
use super::asm::*;
use super::scatter_accesses;
use super::translation::{Hart, KERNEL, PROGRAM, VALUE, VALUES, entry, leaf, xor};

const COUNT: u8 = 5;
const SUM: u8 = 6;
const BOUND: u8 = 18;
const TOGGLE: u8 = 19;
const PAGE: u64 = 0x1000;

/// Frames for the second page: one with another distance to the guest address
/// than the first page, and one with the same.
const FRAMES: [(u64, bool); 2] = [(VALUES[0] + 3 * PAGE, true), (VALUES[0] + PAGE, false)];

/// A hart with a loop over values that are in two pages by turns. A branch
/// depends on each. The second page is at `other` in the physical memory.
///
/// Only accesses that do not look at their last page first expect a distance.
fn alternating(other: u64) -> Hart {
    let program = [
        ld(16, 13, 0),
        blt(16, BOUND.into(), 8),
        addi(SUM.into(), SUM.into(), 1),
        xor(13, 13, TOGGLE.into()),
        addi(COUNT.into(), COUNT.into(), -1),
        bne(COUNT.into(), 0, -20),
        ECALL,
    ];
    let mut hart = Hart::new(&program);
    let end = PROGRAM + 4 * program.len() as u64;
    scatter_accesses(&mut hart.cpu, PROGRAM..end);
    hart.double(leaf(0, VALUE + PAGE), entry(other, KERNEL));
    hart.double(VALUES[0], 1);
    hart.double(other, 7);
    hart.cpu.set_x(BOUND, 4);
    hart.cpu.set_x(TOGGLE, PAGE);
    hart
}

/// Run the loop `count` times. Every other value is above the bound.
fn run(hart: &mut Hart, count: u64) {
    hart.cpu.set_pc(PROGRAM);
    hart.cpu.set_x(SUM, 0);
    hart.cpu.set_x(COUNT, count);
    hart.finish(true);
    assert_eq!(hart.cpu.x(SUM), count / 2);
}

fn mistakes(hart: &Hart) -> u64 {
    let registers = hart.cpu.jit.registers.as_ref();
    registers.expect("native code has run").distance_mistakes
}

#[test]
fn wrong_distances_are_counted() {
    for (other, is_wrong) in FRAMES {
        let mut hart = alternating(other);
        run(&mut hart, 400);
        // The first load expects the distance zero.
        let expected = if is_wrong { 390..=400 } else { 1..=1 };
        let found = mistakes(&hart);
        assert!(
            expected.contains(&found) || verify_enabled(),
            "{other:#x}: {found}"
        );
    }
}

/// The hart compiles its regions again without expected distances if these are
/// wrong most of the time.
#[test]
fn a_hart_with_many_mistakes_stops_expecting_distances() {
    for (other, is_wrong) in FRAMES {
        let mut hart = alternating(other);
        for _ in 0..3 {
            run(&mut hart, 20_000);
        }
        // Verification does without the TLB, so no load expects a distance.
        let are_used = !is_wrong || verify_enabled();
        assert_eq!(hart.cpu.jit.distances.are_used(), are_used, "{other:#x}");
        let before = mistakes(&hart);
        run(&mut hart, 1000);
        assert_eq!(mistakes(&hart), before, "{other:#x}");
    }
}
