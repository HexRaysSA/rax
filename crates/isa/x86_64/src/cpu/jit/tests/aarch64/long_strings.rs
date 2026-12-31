//! Repeated moves and stores, which native code completes in blocks.

use rax_memory::ordering::HostOrdering;

use super::super::page_loops::{MOVED, MOVED_TO};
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

const DF: u64 = 1 << 10;

/// What native code did not do itself.
#[derive(Debug, PartialEq, Eq)]
struct Calls {
    interpreter: u64,
    runtime: u64,
}

/// Runs every string instruction for `count` elements from each of `places`,
/// which are source and destination, and calls `check` with the result.
fn run_strings(
    ordering: HostOrdering,
    places: &[(u64, u64)],
    counts: &[u64],
    direction: u64,
    mut check: impl FnMut(&str, Stop, Calls),
) {
    let mut pair = machines();
    pair.native.cpu.jit_host.verify = false;
    pair.native.cpu.mmu.set_host_ordering(ordering);
    for ((name, string, size), pc) in STRINGS.into_iter().zip((CODE..).step_by(SLOT as usize)) {
        pair.load(pc, &[&VECTOR[..], &COMPARE, string, &SET, &VECTOR].concat());
        for (&(source, destination), state) in places.iter().zip(0..) {
            for &count in counts {
                pair.both(|machine| {
                    start(machine, pc, DATA + 0x8000, state);
                    let regs = &mut machine.cpu.regs;
                    regs.rflags = regs.rflags & !DF | direction;
                    (regs.rsi, regs.rdi, regs.rcx) = (source, destination, count);
                });
                let host = &mut pair.native.cpu.jit_host;
                (host.interpreter_calls, host.string_calls) = (0, 0);
                let label =
                    format!("{ordering:?}, {count} x {name}, {source:#x} to {destination:#x}");
                let stop = pair.assert_agrees(8, &label);
                let host = &pair.native.cpu.jit_host;
                let calls = Calls {
                    interpreter: host.interpreter_calls,
                    runtime: host.string_calls,
                };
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
    let relaxed = HostOrdering::Relaxed;
    run_strings(relaxed, &places, &[64, 65, 500], 0, |label, stop, calls| {
        let stop = stop.reason.as_str();
        assert_eq!((stop, calls.interpreter), ("end", 0), "{label}");
    });
}

/// Every size class of a block, with operands that overlap in both directions,
/// that belong to the same page of the host, and that end at the end of a page.
#[test]
fn strings_of_every_length_match_the_interpreter() {
    const FREE: u64 = DATA + 0x9000;
    let counts: Vec<u64> = (0..=36)
        .chain([47, 63, 64, 65, 96, 127, 128, 129, 300])
        .collect();
    let mut places = vec![
        (FREE, DATA + 0x8000),
        (FREE + 0x13, DATA + 0x8007),
        (FREE + 0xFC1, DATA + 0x8FF0),
        (MOVED + 0x100, MOVED_TO + 0x108),
        (MOVED + 0x108, MOVED_TO + 0x100),
    ];
    places.extend([1, 8, 24, 63, 100].map(|distance| (FREE + distance, FREE)));
    places.extend([0, 1, 8, 24, 63, 100].map(|distance| (FREE, FREE + distance)));
    for ordering in [
        HostOrdering::Relaxed,
        HostOrdering::AcquireRelease,
        HostOrdering::Barriers,
    ] {
        for direction in [0, DF] {
            run_strings(ordering, &places, &counts, direction, |label, stop, _| {
                assert_eq!(stop.reason, "end", "{label}");
            });
        }
    }
}

/// The runtime completes a long string whose pages are not in the TLB, and native
/// code all later ones.
#[test]
fn strings_in_known_pages_call_nothing() {
    // MOV R15D, 3
    // L: MOV RSI, R8; MOV RDI, R9; MOV RCX, R10; the string; DEC R15D; JNZ L
    const PASSES: [u8; 6] = [0x41, 0xBF, 3, 0, 0, 0];
    const OPERANDS: [u8; 9] = [0x4C, 0x89, 0xC6, 0x4C, 0x89, 0xCF, 0x4C, 0x89, 0xD1];
    let mut pair = machines();
    pair.native.cpu.jit_host.verify = false;
    for ((name, string, size), pc) in STRINGS.into_iter().zip((CODE..).step_by(SLOT as usize)) {
        let length = OPERANDS.len() + string.len() + 5;
        let branch = [0x41, 0xFF, 0xCF, 0x75, (length as u8).wrapping_neg()];
        pair.load(pc, &[&PASSES[..], &OPERANDS, string, &branch].concat());
        for (source, destination) in [
            (DATA + 0x8000, DATA + 0x9000),
            // Both cross the end of a page.
            (DATA + 0x8E80, DATA + 0xAF40),
        ] {
            for bytes in [16, 0x1000] {
                pair.both(|machine| {
                    start(machine, pc, DATA + 0x8000, 0);
                    let regs = &mut machine.cpu.regs;
                    regs.rflags &= !DF;
                    (regs.r8, regs.r9, regs.r10) = (source, destination, bytes / size);
                });
                let host = &mut pair.native.cpu.jit_host;
                (host.interpreter_calls, host.string_calls) = (0, 0);
                let label = format!("{name}, {bytes} bytes from {source:#x} to {destination:#x}");
                let stop = pair.assert_agrees(100, &label);
                assert_eq!(stop.reason, "end", "{label}");
                let host = &pair.native.cpu.jit_host;
                assert_eq!(host.interpreter_calls, 0, "{label}");
                assert!(host.string_calls <= 1, "{label}: {}", host.string_calls);
            }
        }
    }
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
    let relaxed = HostOrdering::Relaxed;
    let counts = [3, 20, 100, 300];
    run_strings(relaxed, &places, &counts, 0, |label, stop, _| {
        match stop.reason.as_str() {
            "end" => ends += 1,
            reason => {
                assert!(reason.contains("PageFault"), "{label}: {reason}");
                faults += 1;
            }
        }
    });
    assert!(ends > 200 && faults > 200, "{ends} ends, {faults} faults");
}

/// A move whose destination starts inside its source repeats the elements in
/// between.
#[test]
fn long_moves_over_their_source_repeat_it() {
    let distances = [1, 8, 40, 0x100, 0x1000];
    let places = distances.map(|distance| (DATA + 0x8100, DATA + 0x8100 + distance));
    let relaxed = HostOrdering::Relaxed;
    run_strings(relaxed, &places, &[70, 300], 0, |label, stop, _| {
        assert_eq!(stop.reason, "end", "{label}");
    });
}
