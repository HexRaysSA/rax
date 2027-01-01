//! Accesses that look at the last page of their base register first.
//!
//! The random programs of `page_loops.rs` and `expected_distances.rs` run with and
//! without them. Here are the addresses that could look like the last page to a
//! wrong comparison, and the choice of the accesses that do not look there.

use super::super::page_loops::{MOVED, READ_ONLY, counted_loop};
use super::shared_lookups::{CODE, DATA, SLOT, count_lookups, machines, start};

/// Instructions with operands at RBX, and the bytes that they cover.
const BODIES: &[(&str, &[u8], u64)] = &[
    ("mov al, [rbx]", &[0x8A, 0x03], 1),
    ("mov rax, [rbx]", &[0x48, 0x8B, 0x03], 8),
    ("mov [rbx], rax", &[0x48, 0x89, 0x03], 8),
    ("movsd xmm1, [rbx]", &[0xF2, 0x0F, 0x10, 0x0B], 8),
    ("movups xmm1, [rbx]", &[0x0F, 0x10, 0x0B], 16),
    ("movups [rbx], xmm1", &[0x0F, 0x11, 0x0B], 16),
    ("movaps xmm1, [rbx]", &[0x0F, 0x28, 0x0B], 16),
    ("vmovups ymm1, [rbx]", &[0xC5, 0xFC, 0x10, 0x0B], 32),
    ("vmovups [rbx], ymm1", &[0xC5, 0xFC, 0x11, 0x0B], 32),
    (
        "mov rax, [rbx]; mov rcx, [rbx + 8]",
        &[0x48, 0x8B, 0x03, 0x48, 0x8B, 0x4B, 0x08],
        16,
    ),
    (
        "mov al, [rbx]; mov [rbx + 40h], cl",
        &[0x8A, 0x03, 0x88, 0x4B, 0x40],
        65,
    ),
];

/// MOV RBX, R12; the body; MOV RBX, R13; the body.
fn twice(body: &[u8]) -> Vec<u8> {
    [&[0x4C, 0x89, 0xE3], body, &[0x4C, 0x89, 0xEB], body].concat()
}

/// The bits of an address that a test of the page could lose: the operand begins in
/// another page and ends in the last one or behind the end of the address space.
#[test]
fn no_other_address_looks_like_the_recent_page() {
    let mut pair = machines();
    let (mut ends, mut faults) = (0, 0);
    for ((name, body, bytes), pc) in BODIES.iter().zip((CODE..).step_by(SLOT as usize)) {
        let code = twice(body);
        pair.load(pc, &code);
        for page in [DATA + 0x2_0000, MOVED, READ_ONLY] {
            let others = [
                !page & !0xFFF,
                0u64.wrapping_sub(0x1000),
                page ^ 1 << 12,
                page ^ 1 << 22,
                page ^ 1 << 47,
                page ^ 1 << 63,
                page ^ 0xFFFF << 48,
                page,
            ];
            let near_the_end = (1..=*bytes).map(|distance| 0x1000 - distance);
            for offset in near_the_end.chain([0, 1, 8, 0x40]) {
                for other in others {
                    // The entry of RBX is unused if the program begins behind the first
                    // accesses.
                    for skipped in [0, 3 + body.len() as u64] {
                        pair.both(|machine| {
                            start(machine, pc + skipped, page + 0x40, 0);
                            machine.cpu.regs.r13 = other | offset;
                        });
                        let label = format!("{name}, {page:#x}, {:#x}, {skipped}", other | offset);
                        match pair.assert_agrees(50, &label).reason.as_str() {
                            "end" => ends += 1,
                            _ => faults += 1,
                        }
                    }
                }
            }
        }
    }
    assert!(ends > 1000 && faults > 1000, "{ends} ends, {faults} faults");
}

/// A page with translated code is not the recent page of a store any more.
#[test]
fn a_store_through_a_recent_page_reaches_code() {
    const STORE: u64 = CODE;
    const TARGET: u64 = DATA + 0x8000;
    let mut pair = machines();
    // MOV EAX, 0
    pair.load(TARGET, &[0xB8, 0, 0, 0, 0]);
    // MOV [RBX], CL
    pair.load(STORE, &[0x88, 0x0B]);
    pair.both(|machine| start(machine, STORE, TARGET + 1, 0));
    for value in 1..5 {
        pair.both(|machine| {
            machine.cpu.regs.rip = STORE;
            machine.cpu.regs.rcx = value;
        });
        pair.assert_agrees(10, "store");
        pair.both(|machine| machine.cpu.regs.rip = TARGET);
        pair.assert_agrees(10, "code");
        assert_eq!(pair.native.cpu.regs.rax, value);
    }
}

/// XOR RSI, `distance`; MOV RAX, [RSI]. No guard in front of a loop with this body
/// translates the address for several iterations.
fn alternate(distance: u32) -> Vec<Vec<u8>> {
    let mut toggle = vec![0x48, 0x81, 0xF6];
    toggle.extend(distance.to_le_bytes());
    vec![toggle, vec![0x48, 0x8B, 0x06]]
}

/// The CPU compiles a region again if an access of it changes its page most of the
/// time. This access then goes into the whole table.
#[test]
fn frequent_changes_of_a_page_lead_to_other_code() {
    const PASSES: u32 = 300_000;
    for (distance, expected) in [(0x1000, [1, 0]), (0x100, [0, 1])] {
        let mut pair = machines();
        pair.native.cpu.jit_host.verify = false;
        let code = counted_loop(&alternate(distance), PASSES);
        pair.load(CODE, &code);
        pair.both(|machine| start(machine, CODE, DATA, 0));
        assert_eq!(count_lookups(&mut pair.native), [0, 1], "{distance:#x}");
        let stop = pair.assert_agrees(u64::from(PASSES) * 7, "alternating pages");
        assert_eq!(stop.reason, "end");
        pair.native.cpu.regs.rip = CODE;
        assert_eq!(count_lookups(&mut pair.native), expected, "{distance:#x}");
    }
}

/// The CPU knows from the arrivals at a function that a pointer is in another page
/// each time.
#[test]
fn accesses_through_a_pointer_that_moves_do_not_look_at_the_last_page() {
    // MOV RAX, [RSI]; MOV RDX, [RBX]
    const BODY: [u8; 6] = [0x48, 0x8B, 0x06, 0x48, 0x8B, 0x13];
    for (step, expected) in [(0x1000, [1, 1]), (8, [0, 2])] {
        let mut pair = machines();
        pair.native.cpu.jit_host.verify = false;
        pair.load(CODE, &BODY);
        start(&mut pair.native, CODE, DATA, 0);
        for _ in 0..64 {
            pair.native.cpu.jit_note_arrival();
            pair.native.cpu.regs.rsi += step;
        }
        assert_eq!(count_lookups(&mut pair.native), expected, "step {step:#x}");
    }
}
