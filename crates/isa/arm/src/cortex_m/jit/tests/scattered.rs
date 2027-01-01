//! Accesses that often change the page of their base register.

use super::*;

const LOAD: u32 = CODE + 0x10;
const STORE: u32 = CODE + 0x1C;
/// The length of the loop.
const INSTRUCTIONS: u64 = 10;

/// Adds to a random element of a table at R12, and counts R1 down. The element has the
/// number `state >> shift`.
fn histogram(shift: u16) -> [u16; 18] {
    let [shift_high, shift_low] = [shift >> 2, shift & 3];
    [
        0xEA83,
        0x3343, // eor r3, r3, r3, lsl #13
        0xEA83,
        0x4353, // eor r3, r3, r3, lsr #17
        0xEA83,
        0x1343, // eor r3, r3, r3, lsl #5
        0xEA4F,
        shift_high << 12 | 0x0E13 | shift_low << 6, // lsr lr, r3, #shift
        0xF85C,
        0x402E, // ldr r4, [r12, lr, lsl #2]
        0xEB04,
        0x0040, // add r0, r4, r0, lsl #1
        0x440C, // add r4, r1
        0x3901, // subs r1, #1
        0xF84C,
        0x402E, // str r4, [r12, lr, lsl #2]
        0xD1EE, // bne histogram
        BKPT,
    ]
}

/// What native code has counted since the last report.
fn page_changes(pair: &Pair) -> u64 {
    let registers = pair.native.jit.as_ref().unwrap().registers.as_ref();
    registers.map_or(0, |registers| {
        CHANGES_PER_REPORT - registers.page_changes_left
    })
}

fn start(shift: u16) -> Pair {
    let mut pair = Pair::m4(&histogram(shift));
    for (register, value) in [(0, 0), (1, 1 << 30), (3, 0x1234_5678), (12, DATA)] {
        pair.set(register, value);
    }
    pair.enter(CODE, 0);
    pair
}

/// Whether the compiler knows that the accesses at `LOAD` and `STORE` are scattered.
fn are_known(pair: &Pair) -> bool {
    let known = pair.native.jit.as_ref().unwrap().scattered.known();
    [LOAD, STORE].iter().all(|&pc| known.contains(&pc.into()))
}

#[test]
fn accesses_that_change_their_page_get_code_without_the_comparison() {
    const SLICE: u64 = 50_000;
    let mut pair = start(20);
    pair.run(SLICE);
    // Three of four elements are in another page than the one before.
    let expected = 2 * (SLICE / INSTRUCTIONS) * 3 / 4;
    let changes = page_changes(&pair);
    assert!(changes.abs_diff(expected) < expected / 10, "{changes}");

    let first = stats(&pair.native).compiled;
    let mut slices = 0;
    while !are_known(&pair) {
        assert!(slices < 100, "the accesses are not found");
        pair.run(SLICE);
        slices += 1;
    }
    // The next arrival compiles the loop again.
    pair.run(SLICE);
    let Stats {
        compiled, native, ..
    } = stats(&pair.native);
    assert!(compiled > first);
    let changes = page_changes(&pair);
    pair.run(SLICE);
    assert_eq!(page_changes(&pair), changes, "a page is compared");
    assert_eq!(stats(&pair.native).compiled, compiled);
    assert_eq!(stats(&pair.native).native, native + SLICE);
}

#[test]
fn accesses_that_stay_in_their_page_keep_the_comparison() {
    let mut pair = start(22);
    pair.run(1000);
    let compiled = stats(&pair.native).compiled;
    pair.run(100_000);
    assert_eq!(stats(&pair.native).compiled, compiled);
    assert!(page_changes(&pair) <= 2);
}

/// A run without an end still returns to the runtime, which reads the report.
#[test]
fn a_report_arrives_in_a_long_run() {
    const STEPS: u64 = 1 << 23;
    let mut pair = start(20);
    pair.native.begin_run(None);
    let progress = pair.native.execute(STEPS, false);
    assert_eq!(progress.steps, STEPS);
    assert!(are_known(&pair));
}
