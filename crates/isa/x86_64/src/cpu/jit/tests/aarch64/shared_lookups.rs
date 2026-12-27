//! Accesses of native code that share one lookup in the fast TLB.

use rax_memory::ordering::HostOrdering;
use rax_smir::abi::aarch64::A64_FAST_TLB_BITS;
use vm_memory::{Bytes, GuestAddress};

use super::super::census::differential::{Random, prepare};
use super::super::census::machine::{Machine, Mode};
use super::super::source_changes::{PAGE_TABLE, map_small_pages};
use super::{Pair, host_code, region_at_rip};

pub(super) const CODE: u64 = 0x10_0000;
/// Distance between two programs.
pub(super) const SLOT: u64 = 0x100;
const PASSES: u8 = 3;

/// Pages of the operands, and the memory behind two of them.
pub(super) const DATA: u64 = 0x18_0000;
const DATA_SIZE: usize = 0x1_0000;
const MOVED: u64 = DATA + 0x1000;
const MOVED_TO: u64 = 0x1A_0000;
const ABSENT: u64 = DATA + 0x3000;
const READ_ONLY: u64 = DATA + 0x6000;

/// Starts of the pages where runs change from one page to another.
pub(super) const BOUNDARIES: [(&str, u64); 5] = [
    ("two frames", MOVED),
    ("no page behind", ABSENT),
    ("no page in front", ABSENT + 0x1000),
    ("read-only page behind", READ_ONLY),
    ("read-only page in front", READ_ONLY + 0x1000),
];

const PRESENT: u64 = 1;
const WRITABLE: u64 = 2;
/// Present, writable, accessed and dirty.
const PAGE_FLAGS: u64 = 0x63;
const CR0_WP: u64 = 1 << 16;

struct Program {
    name: &'static str,
    /// Uses RBX, RSP, RSI and RDI as pointers. The first two start equal.
    body: &'static [&'static [u8]],
    /// Displacement of the lowest operand.
    lowest: i64,
    /// Lookups on the path without a miss.
    lookups: usize,
}

const PROGRAMS: &[Program] = &[
    Program {
        name: "object",
        body: &[
            &[0x48, 0x8B, 0x03],       // mov rax, [rbx]
            &[0x48, 0x89, 0x4B, 0x08], // mov [rbx + 8], rcx
            &[0x48, 0x01, 0x43, 0x10], // add [rbx + 10h], rax
            &[0x0F, 0xBF, 0x53, 0xFE], // movsx edx, word [rbx - 2]
            &[0x0F, 0xB6, 0x6B, 0x07], // movzx ebp, byte [rbx + 7]
            &[0x8A, 0x43, 0x7F],       // mov al, [rbx + 7Fh]
        ],
        lowest: -2,
        lookups: 1,
    },
    Program {
        name: "stack",
        body: &[
            &[0x50],                         // push rax
            &[0x51],                         // push rcx
            &[0x48, 0x8B, 0x54, 0x24, 0x08], // mov rdx, [rsp + 8]
            &[0xFF, 0x04, 0x24],             // inc dword [rsp]
            &[0x59],                         // pop rcx
            &[0x58],                         // pop rax
        ],
        lowest: -16,
        lookups: 1,
    },
    Program {
        name: "copied base",
        body: &[
            &[0x48, 0x8D, 0x6B, 0x40], // lea rbp, [rbx + 40h]
            &[0x48, 0x8B, 0x45, 0xC0], // mov rax, [rbp - 40h]
            &[0x48, 0xFF, 0xC3],       // inc rbx
            &[0x48, 0x31, 0x43, 0x07], // xor [rbx + 7], rax
            &[0x88, 0x45, 0xD0],       // mov [rbp - 30h], al
        ],
        lowest: 0,
        lookups: 1,
    },
    Program {
        name: "base that a load replaces",
        body: &[
            &[0x48, 0x8B, 0x03],       // mov rax, [rbx]
            &[0x48, 0x8B, 0x5B, 0x08], // mov rbx, [rbx + 8]
            &[0x48, 0x89, 0x5E, 0x08], // mov [rsi + 8], rbx
            &[0x48, 0x89, 0xF3],       // mov rbx, rsi
            &[0x48, 0x8B, 0x1B],       // mov rbx, [rbx]
        ],
        lowest: 0,
        lookups: 2,
    },
    Program {
        name: "more objects than windows",
        body: &[
            &[0x48, 0x8B, 0x03],       // mov rax, [rbx]
            &[0x48, 0x8B, 0x0E],       // mov rcx, [rsi]
            &[0x48, 0x8B, 0x17],       // mov rdx, [rdi]
            &[0x48, 0x01, 0x4B, 0x08], // add [rbx + 8], rcx
            &[0x48, 0x01, 0x46, 0x08], // add [rsi + 8], rax
            &[0x48, 0x01, 0x47, 0x08], // add [rdi + 8], rax
        ],
        lowest: 0,
        lookups: 4,
    },
    Program {
        name: "displacements without an encoding",
        body: &[
            &[0x48, 0x8B, 0x83, 0x45, 0x23, 0x01, 0x00], // mov rax, [rbx + 12345h]
            &[0x48, 0x89, 0x8B, 0x40, 0x23, 0x01, 0x00], // mov [rbx + 12340h], rcx
            &[0x8B, 0x93, 0x46, 0x23, 0x01, 0x00],       // mov edx, [rbx + 12346h]
            &[0x88, 0x93, 0xC0, 0x23, 0x01, 0x00],       // mov [rbx + 123C0h], dl
        ],
        lowest: 0x1_2340,
        lookups: 1,
    },
    Program {
        name: "interpreter in the middle",
        body: &[
            &[0x48, 0x8B, 0x03],       // mov rax, [rbx]
            &[0x48, 0x89, 0x43, 0x08], // mov [rbx + 8], rax
            &[0x0F, 0x01, 0x3E],       // invlpg [rsi]
            &[0x48, 0x8B, 0x4B, 0x08], // mov rcx, [rbx + 8]
            &[0x48, 0x89, 0x4B, 0x10], // mov [rbx + 10h], rcx
        ],
        lowest: 0,
        lookups: 2,
    },
    Program {
        name: "branch in the middle",
        body: &[
            &[0x48, 0x8B, 0x03],       // mov rax, [rbx]
            &[0xA8, 0x01],             // test al, 1
            &[0x74, 0x04],             // jz +4
            &[0x48, 0x01, 0x4B, 0x08], // add [rbx + 8], rcx
            &[0x48, 0xFF, 0x43, 0x10], // inc qword [rbx + 10h]
            &[0x48, 0x89, 0x53, 0x18], // mov [rbx + 18h], rdx
        ],
        lowest: 0,
        lookups: 2,
    },
    Program {
        name: "instructions with many temporaries",
        body: &[
            &[0x48, 0x0F, 0xA4, 0x03, 0x03], // shld [rbx], rax, 3
            &[0x48, 0x11, 0x43, 0x10],       // adc [rbx + 10h], rax
            &[0xF6, 0x5B, 0x04],             // neg byte [rbx + 4]
            &[0xD1, 0x53, 0x1C],             // rcl dword [rbx + 1Ch], 1
            &[0x48, 0xF7, 0x63, 0x18],       // mul qword [rbx + 18h]
            &[0x66, 0x83, 0x5B, 0x06, 0x05], // sbb word [rbx + 6], 5
        ],
        lowest: 0,
        lookups: 1,
    },
];

/// MOV R15D, PASSES; L: MOV RBX, R12; MOV RSP, R12; the body; DEC R15D; JNZ L.
fn in_a_loop(body: &[u8]) -> Vec<u8> {
    let mut code = vec![0x41, 0xBF, PASSES, 0, 0, 0];
    let head = code.len();
    code.extend([0x4C, 0x89, 0xE3, 0x4C, 0x89, 0xE4]);
    code.extend(body);
    code.extend([0x41, 0xFF, 0xCF, 0x75]);
    let distance = code.len() + 1 - head;
    code.push((distance as u8).wrapping_neg());
    code
}

/// Two machines with pages of 4 KiB and operands at [`BOUNDARIES`].
pub(super) fn machines() -> Pair {
    let mut pair = Pair::new(Mode::Long);
    pair.both(|machine| {
        map_small_pages(machine, false);
        let memory = &machine.memory;
        let map = |page: u64, entry: u64| {
            let address = GuestAddress(PAGE_TABLE + (page >> 12) * 8);
            memory.write_obj(entry, address).unwrap();
        };
        map(MOVED, MOVED_TO | PAGE_FLAGS);
        map(MOVED_TO, MOVED | PAGE_FLAGS);
        map(ABSENT, (ABSENT | PAGE_FLAGS) & !PRESENT);
        map(READ_ONLY, (READ_ONLY | PAGE_FLAGS) & !WRITABLE);
        let mut random = Random(0x5EED);
        let data: Vec<u8> = (0..DATA_SIZE).map(|_| random.next() as u8).collect();
        memory.write_slice(&data, GuestAddress(DATA)).unwrap();
        memory.write_slice(&data, GuestAddress(MOVED_TO)).unwrap();
    });
    pair
}

/// Registers for a program at `pc` with the pointer `base` in RBX, RSP and R12.
/// The TLB is empty.
pub(super) fn start(machine: &mut Machine, pc: u64, base: u64, state: u64) {
    prepare(machine, pc, state);
    let regs = &mut machine.cpu.regs;
    (regs.rbx, regs.rsp, regs.r12) = (base, base, base);
    (regs.rsi, regs.rdi) = (DATA + 0x8000, DATA + 0x9000);
    machine.cpu.sregs.cr0 |= CR0_WP;
    machine.cpu.mmu.flush_tlb();
}

/// Host instructions in front of the first unconditional branch of the region at
/// RIP. Misses continue behind it.
fn frequent_code(machine: &mut Machine) -> Vec<u32> {
    let region = region_at_rip(&mut machine.cpu).expect("the program has a region");
    let is_unconditional_branch = |word: u32| word & 0xFC00_0000 == 0x1400_0000;
    host_code(&region)
        .into_iter()
        .take_while(|word| !is_unconditional_branch(*word))
        .collect()
}

/// Lookups in [`frequent_code`].
fn count_lookups(machine: &mut Machine) -> usize {
    // UBFX X<d>, X<n>, #12, #A64_FAST_TLB_BITS
    let is_lookup =
        |word: &&u32| **word & !0x3FF == 0xD340_0000 | 12 << 16 | (11 + A64_FAST_TLB_BITS) << 10;
    frequent_code(machine).iter().filter(is_lookup).count()
}

#[test]
fn accesses_of_a_run_share_a_lookup() {
    let mut pair = machines();
    pair.native.cpu.jit_host.verify = false;
    for (program, pc) in PROGRAMS.iter().zip((CODE..).step_by(SLOT as usize)) {
        pair.load(pc, &in_a_loop(&program.body.concat()));
        let base = DATA.wrapping_add_signed(0x8000 - program.lowest);
        start(&mut pair.native, pc, base, 0);
        let lookups = count_lookups(&mut pair.native);
        assert_eq!(lookups, program.lookups, "{}", program.name);
    }
}

/// The test of the shared lookup and the access itself.
#[test]
fn a_further_access_of_a_run_takes_two_host_instructions() {
    const LOAD: [u8; 4] = [0x48, 0x8B, 0x4B, 0x08]; // mov rcx, [rbx + 8]
    const STORE: [u8; 4] = [0x48, 0x89, 0x43, 0x18]; // mov [rbx + 18h], rax
    const PUSH: [u8; 1] = [0x50]; // push rax
    let mut pair = machines();
    pair.native.cpu.jit_host.verify = false;
    let mut length = |pc: u64, body: &[u8]| {
        pair.load(pc, &in_a_loop(body));
        start(&mut pair.native, pc, DATA + 0x8000, 0);
        frequent_code(&mut pair.native).len()
    };
    // PUSH also changes RSP.
    let accesses = [(&LOAD[..], 2), (&STORE, 2), (&PUSH, 3)];
    for ((access, expected), pc) in accesses.into_iter().zip((CODE..).step_by(SLOT as usize)) {
        let [short, long] = [(pc, 3), (pc + SLOT / 2, 5)]
            .map(|(place, count)| length(place, &access.repeat(count)));
        assert_eq!(long - short, 2 * expected, "{access:02x?}");
    }
}

/// Every split of a run between two pages. The second pass finds the pages in
/// the TLB.
#[test]
fn runs_fault_like_their_accesses() {
    /// Bytes of a run in front of the boundary.
    const SPLITS: [i64; 22] = [
        -8, -1, 0, 1, 2, 3, 4, 7, 8, 9, 12, 15, 16, 17, 20, 23, 24, 31, 32, 0x80, 0x81, 0x200,
    ];
    let orderings = [
        HostOrdering::Relaxed,
        HostOrdering::AcquireRelease,
        HostOrdering::Barriers,
    ];
    let mut pair = machines();
    let mut ends = 0;
    let mut faults = 0;
    for (program, pc) in PROGRAMS.iter().zip((CODE..).step_by(SLOT as usize)) {
        pair.load(pc, &in_a_loop(&program.body.concat()));
        for ordering in orderings {
            pair.native.cpu.mmu.set_host_ordering(ordering);
            for (name, boundary) in BOUNDARIES {
                for (split, state) in SPLITS.into_iter().zip(0..) {
                    let base = boundary.wrapping_add_signed(-split - program.lowest);
                    pair.both(|machine| start(machine, pc, base, state));
                    let label = format!("{}, {ordering:?}, {name}, {split}", program.name);
                    let stop = pair.assert_agrees(200, &label);
                    match stop.reason.as_str() {
                        "end" => ends += 1,
                        _ => faults += 1,
                    }
                }
            }
        }
    }
    assert!(ends > 1000 && faults > 500, "{ends} ends, {faults} faults");
}

/// A page that gets another frame between two accesses of a run.
#[test]
fn runs_observe_new_translations() {
    const FLUSHES: [(&str, &[u8]); 2] = [
        ("invlpg [rbx]", &[0x0F, 0x01, 0x3B]),
        (
            "mov rdx, cr3; mov cr3, rdx",
            &[0x0F, 0x20, 0xDA, 0x0F, 0x22, 0xDA],
        ),
    ];
    let mut pair = machines();
    for ((name, flush), pc) in FLUSHES.into_iter().zip((CODE..).step_by(SLOT as usize)) {
        let body = [
            &[0x48, 0x8B, 0x03][..],   // mov rax, [rbx]
            &[0x49, 0x8B, 0x10],       // mov rdx, [r8]
            &[0x4D, 0x89, 0x08],       // mov [r8], r9
            &[0x49, 0x89, 0xD1],       // mov r9, rdx
            flush,                     //
            &[0x48, 0x03, 0x4B, 0x08], // add rcx, [rbx + 8]
            &[0x48, 0x89, 0x4B, 0x10], // mov [rbx + 10h], rcx
        ]
        .concat();
        pair.load(pc, &in_a_loop(&body));
        pair.both(|machine| {
            start(machine, pc, MOVED + 0x40, 0);
            let regs = &mut machine.cpu.regs;
            regs.r8 = PAGE_TABLE + (MOVED >> 12) * 8;
            regs.r9 = (DATA + 0x5000) | PAGE_FLAGS;
        });
        let stop = pair.assert_agrees(200, name);
        assert_eq!(stop.reason, "end", "{name}");
    }
}

/// A run in the page of its own code, which changes an operand each time.
#[test]
fn runs_change_the_code_behind_them() {
    let body: [u8; 14] = [
        0x88, 0x0B, // mov [rbx], cl
        0x88, 0x4B, 0x01, // mov [rbx + 1], cl
        0xFE, 0xC1, // inc cl
        0xB8, 0, 0, 0, 0, // mov eax, 0
        0x01, 0xC5, // add ebp, eax
    ];
    let code = in_a_loop(&body);
    let operand = code
        .windows(5)
        .position(|bytes| bytes == [0xB8, 0, 0, 0, 0])
        .expect("the loop has the body") as u64
        + 1;
    let mut pair = machines();
    pair.load(CODE, &code);
    pair.both(|machine| {
        start(machine, CODE, CODE + operand, 0);
        let regs = &mut machine.cpu.regs;
        (regs.rcx, regs.rbp) = (1, 0);
    });
    let stop = pair.assert_agrees(200, "stores to an operand");
    assert_eq!(stop.reason, "end");
    assert_eq!(pair.native.cpu.regs.rbp, 0x101 + 0x202 + 0x303);
}
