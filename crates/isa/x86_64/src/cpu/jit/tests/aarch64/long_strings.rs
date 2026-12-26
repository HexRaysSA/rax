//! Repeated moves and stores of more elements than native code runs itself.

use super::Stop;
use super::shared_lookups::{BOUNDARIES, CODE, DATA, SLOT, machines, start};

/// REP MOVS and REP STOS and the size of their elements.
const STRINGS: [(&str, &[u8], u64); 8] = [
    ("rep movsb", &[0xF3, 0xA4], 1),
    ("rep movsw", &[0x66, 0xF3, 0xA5], 2),
    ("rep movsd", &[0xF3, 0xA5], 4),
    ("rep movsq", &[0xF3, 0x48, 0xA5], 8),
    ("rep stosb", &[0xF3, 0xAA], 1),
    ("rep stosw", &[0x66, 0xF3, 0xAB], 2),
    ("rep stosd", &[0xF3, 0xAB], 4),
    ("rep stosq", &[0xF3, 0x48, 0xAB], 8),
];

/// PADDD XMM0, XMM1 before and after the string instruction, which must keep the
/// vector registers of the region.
const VECTOR: [u8; 4] = [0x66, 0x0F, 0xFE, 0xC1];
/// CMP RCX, RDX in front of it, and SETBE BL behind it.
const COMPARE: [u8; 3] = [0x48, 0x39, 0xD1];
const SET: [u8; 3] = [0x0F, 0x96, 0xC3];

/// Runs every string instruction for `count` elements from each of `places`,
/// which are source and destination, and calls `check` with the result.
fn run_strings(places: &[(u64, u64)], counts: &[u64], mut check: impl FnMut(&str, Stop, u64)) {
    let mut pair = machines();
    pair.native.cpu.jit_host.verify = false;
    for ((name, string, size), pc) in STRINGS.into_iter().zip((CODE..).step_by(SLOT as usize)) {
        pair.load(pc, &[&VECTOR[..], &COMPARE, string, &SET, &VECTOR].concat());
        for (&(source, destination), state) in places.iter().zip(0..) {
            for &count in counts {
                pair.both(|machine| {
                    start(machine, pc, DATA + 0x8000, state);
                    let regs = &mut machine.cpu.regs;
                    regs.rflags &= !(1 << 10);
                    (regs.rsi, regs.rdi, regs.rcx) = (source, destination, count);
                });
                let calls = pair.native.cpu.jit_host.interpreter_calls;
                let label = format!("{count} x {name}, {source:#x} to {destination:#x}");
                let stop = pair.assert_agrees(8, &label);
                let calls = pair.native.cpu.jit_host.interpreter_calls - calls;
                check(&format!("{label}, elements of {size} bytes"), stop, calls);
            }
        }
    }
}

/// The operands are aligned to their elements but not to each other, and cross
/// the ends of pages, one of them between two frames.
#[test]
fn long_strings_need_no_interpreter() {
    let places = [
        (DATA + 0x8000, DATA + 0x9000),
        (DATA + 0x8108, DATA + 0xAFF0),
        (DATA + 0x0F88, DATA + 0x9010),
        (DATA + 0x9010, DATA + 0x0F88),
        // Backwards, over the source.
        (DATA + 0x8120, DATA + 0x8100),
    ];
    run_strings(&places, &[64, 65, 500], |label, stop, calls| {
        assert_eq!((stop.reason.as_str(), calls), ("end", 0), "{label}");
    });
}

/// Elements in front of a fault are complete, and an element can cross the end
/// of a page.
#[test]
fn long_strings_stop_at_the_element_that_faults() {
    const FREE: u64 = DATA + 0x8100;
    let distances = [8, 13, 0x188];
    let places: Vec<_> = BOUNDARIES
        .into_iter()
        .flat_map(|(_, boundary)| distances.map(|distance| boundary - distance))
        .flat_map(|place| [(place, FREE), (FREE, place)])
        .collect();
    let (mut ends, mut faults) = (0, 0);
    run_strings(&places, &[100, 300], |label, stop, _| {
        match stop.reason.as_str() {
            "end" => ends += 1,
            reason => {
                assert!(reason.contains("PageFault"), "{label}: {reason}");
                faults += 1;
            }
        }
    });
    assert!(ends > 100 && faults > 100, "{ends} ends, {faults} faults");
}

/// A move whose destination starts inside its source repeats the elements in
/// between.
#[test]
fn long_moves_over_their_source_repeat_it() {
    let distances = [1, 8, 40, 0x100, 0x1000];
    let places = distances.map(|distance| (DATA + 0x8100, DATA + 0x8100 + distance));
    run_strings(&places, &[70, 300], |label, stop, _| {
        assert_eq!(stop.reason, "end", "{label}");
    });
}
