//! Loads and stores of XMM and YMM registers that start in one page and end in the
//! next one.
//!
//! Native code uses the entries of both pages in the fast TLB, whose frames can
//! follow each other in the host or be apart.

use rax_memory::ordering::HostOrdering;
use vm_memory::{Bytes, GuestAddress};

use super::census::machine::Machine;
use super::host::scatter_accesses;
use super::page_loops::{
    ABSENT, CODE, DATA, MOVED, PAGE_FLAGS, Pair, READ_ONLY, SPACING, machines,
};
use super::random_operands::randomize;

struct Access {
    name: &'static str,
    code: &'static [u8],
    bytes: u64,
    /// Bytes from RBX to the operand if RSI is 8.
    displacement: i64,
}

const ACCESSES: &[Access] = &[
    Access {
        name: "movups xmm1, [rbx]",
        code: &[0x0F, 0x10, 0x0B],
        bytes: 16,
        displacement: 0,
    },
    Access {
        name: "movups [rbx], xmm1",
        code: &[0x0F, 0x11, 0x0B],
        bytes: 16,
        displacement: 0,
    },
    Access {
        name: "movups xmm9, [rbx + rsi * 4 + 11h]",
        code: &[0x44, 0x0F, 0x10, 0x4C, 0xB3, 0x11],
        bytes: 16,
        displacement: 0x31,
    },
    Access {
        name: "vmovups ymm1, [rbx]",
        code: &[0xC5, 0xFC, 0x10, 0x0B],
        bytes: 32,
        displacement: 0,
    },
    Access {
        name: "vmovups [rbx], ymm1",
        code: &[0xC5, 0xFC, 0x11, 0x0B],
        bytes: 32,
        displacement: 0,
    },
    Access {
        name: "vmovdqu ymm9, [rbx - 21h]",
        code: &[0xC5, 0x7E, 0x6F, 0x4B, 0xDF],
        bytes: 32,
        displacement: -0x21,
    },
    Access {
        name: "vmovdqu [rbx + 40h], ymm12",
        code: &[0xC5, 0x7E, 0x7F, 0x63, 0x40],
        bytes: 32,
        displacement: 0x40,
    },
    Access {
        name: "vaddps ymm3, ymm2, [rbx]",
        code: &[0xC5, 0xEC, 0x58, 0x1B],
        bytes: 32,
        displacement: 0,
    },
];

/// How an AArch64 host can order the accesses. An x86-64 host has one way.
const ORDERINGS: &[HostOrdering] = &[
    HostOrdering::Relaxed,
    HostOrdering::AcquireRelease,
    HostOrdering::Barriers,
];

/// Loads and stores through R12 and R13 and a load through R15, which give the fast
/// TLB their pages. Then the access with R14 in RBX, behind another one to its first
/// byte if it `looks_at_first_page`.
fn program(access: &Access, looks_at_first_page: bool) -> Vec<u8> {
    let first_byte: &[u8] = if looks_at_first_page {
        &[0x8A, 0x0B] // mov cl, [rbx]
    } else {
        &[]
    };
    [
        &[0x41, 0x8A, 0x0C, 0x24][..], // mov cl, [r12]
        &[0x41, 0x88, 0x0C, 0x24],     // mov [r12], cl
        &[0x41, 0x8A, 0x4D, 0x00],     // mov cl, [r13]
        &[0x41, 0x88, 0x4D, 0x00],     // mov [r13], cl
        &[0x41, 0x8A, 0x0F],           // mov cl, [r15]
        &[0x4C, 0x89, 0xF3],           // mov rbx, r14
        first_byte,
        access.code,
    ]
    .concat()
}

/// A place where one page ends and the next one starts.
struct Boundary {
    name: &'static str,
    address: u64,
    /// Pages for R12, R13 and R15.
    entries: [u64; 3],
    /// Whether a load and a store fault there.
    faults: [bool; 2],
}

const CONTIGUOUS: u64 = DATA + 0x8000;

const BOUNDARIES: &[Boundary] = &[
    Boundary {
        name: "one frame behind the other",
        address: CONTIGUOUS,
        entries: [CONTIGUOUS - 0x1000, CONTIGUOUS, CONTIGUOUS],
        faults: [false; 2],
    },
    Boundary {
        name: "two frames",
        address: MOVED,
        entries: [MOVED - 0x1000, MOVED, MOVED],
        faults: [false; 2],
    },
    Boundary {
        name: "no page behind",
        address: ABSENT,
        entries: [ABSENT - 0x1000; 3],
        faults: [true; 2],
    },
    Boundary {
        name: "no page in front",
        address: ABSENT + 0x1000,
        entries: [ABSENT + 0x1000; 3],
        faults: [true; 2],
    },
    Boundary {
        name: "read-only page behind",
        address: READ_ONLY,
        entries: [READ_ONLY - 0x1000, READ_ONLY - 0x1000, READ_ONLY],
        faults: [false, true],
    },
    Boundary {
        name: "read-only page in front",
        address: READ_ONLY + 0x1000,
        entries: [READ_ONLY + 0x1000, READ_ONLY + 0x1000, READ_ONLY],
        faults: [false, true],
    },
];

/// Whether native code adds a YMM register and an operand in two pages without the
/// runtime. An AArch64 host needs FEAT_AFP for subnormal numbers. An x86-64 host without
/// AVX gets an operand of 32 bytes from the runtime if it is not in one page.
fn adds_without_calls() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use rax_core::extensions::aarch64::{Extensions, host};

        host().contains(Extensions::AFP)
    }
    #[cfg(target_arch = "x86_64")]
    {
        rax_smir_x86_64::lower::X86_64Lowerer::split_blocks_use_ymm()
    }
}

/// Each operand with each number of bytes in the second page. The runtime performs
/// none of the accesses if both pages have an entry.
#[test]
fn operands_in_two_pages_use_both_entries() {
    let mut pair = machines();
    // Verified native code has no fast TLB.
    let is_verified = std::env::var_os("RAX_JIT_VERIFY").is_some();
    let mut slots = (CODE..).step_by(SPACING as usize);
    for access in ACCESSES {
        // The regions of every other slot are optimized.
        for (is_scattered, looks_at_first_page) in [
            (false, false),
            (false, true),
            (true, false),
            (true, true),
            (false, false),
        ] {
            let pc = slots.next().expect("there are enough slots");
            assert!(pc + SPACING <= DATA);
            let code = program(access, looks_at_first_page);
            pair.load(pc, &code);
            if is_scattered {
                scatter_accesses(&mut pair.native.cpu, pc..pc + SPACING);
            }
            let is_store = matches!(access.code, [.., 0x11 | 0x7F, _] | [.., 0x7F, _, _]);
            let may_call = access.name.starts_with("vaddps") && !adds_without_calls();
            let ways = if cfg!(target_arch = "x86_64") {
                1
            } else {
                ORDERINGS.len()
            };
            for ordering in &ORDERINGS[..ways] {
                #[cfg(target_arch = "aarch64")]
                pair.native.cpu.mmu.set_host_ordering(*ordering);
                for boundary in BOUNDARIES {
                    for before in 1..access.bytes {
                        let operand = boundary.address - before;
                        pair.start(pc, DATA, 0);
                        pair.both(|machine| {
                            randomize(machine, before);
                            let regs = &mut machine.cpu.regs;
                            [regs.r12, regs.r13, regs.r15] = boundary.entries;
                            regs.r14 = operand.wrapping_sub_signed(access.displacement);
                            regs.rsi = 8;
                        });
                        pair.native.cpu.jit_vector_calls = 0;
                        let label = format!(
                            "{}, {}, {before} bytes in front, {ordering:?}, scattered \
                             {is_scattered}, recent page {looks_at_first_page}",
                            access.name, boundary.name
                        );
                        pair.assert_agrees(100, &label);

                        let end = pc + code.len() as u64 + 1;
                        let is_at_end = pair.native.cpu.regs.rip == end;
                        let faults = boundary.faults[usize::from(is_store)];
                        assert_eq!(is_at_end, !faults, "{label}: end");
                        if !faults && !is_verified && !may_call {
                            let calls = pair.native.cpu.jit_vector_calls;
                            assert_eq!(calls, 0, "{label}: calls");
                        }
                    }
                }
            }
        }
    }
}

/// The last page of an address space, whose operands continue at address 0.
struct LastPage {
    name: &'static str,
    address: u64,
    /// The next page for 64-bit code.
    next: u64,
    /// Whether the code with the operand is 32-bit code of compatibility mode.
    is_32_bit: bool,
}

/// The page behind the addresses of 32-bit code, which only 64-bit code can use.
const BEHIND_4_GIB: u64 = 1 << 32;

const LAST_PAGES: [LastPage; 2] = [
    LastPage {
        name: "4 GiB",
        address: BEHIND_4_GIB - 0x1000,
        next: BEHIND_4_GIB,
        is_32_bit: true,
    },
    LastPage {
        name: "2^64",
        address: 0_u64.wrapping_sub(0x1000),
        next: 0,
        is_32_bit: false,
    },
];

/// Map both of the [`LAST_PAGES`] to one frame and [`BEHIND_4_GIB`] to another one, and
/// fill these frames and that of address 0.
fn map_last_pages(machine: &mut Machine) {
    const PML4: u64 = 0x1000;
    const PDPT: u64 = 0x2000;
    const LAST_FRAME: u64 = 0x2_0000;
    const OTHER_FRAME: u64 = 0x2_1000;
    for (table, index, entry) in [
        (PDPT, 3, 0x8000),
        (0x8000, 511, 0x9000),
        (0x9000, 511, LAST_FRAME),
        (PDPT, 4, 0xA000),
        (0xA000, 0, 0xB000),
        (0xB000, 0, OTHER_FRAME),
        (PML4, 511, 0xC000),
        (0xC000, 511, 0xD000),
        (0xD000, 511, 0xE000),
        (0xE000, 511, LAST_FRAME),
    ] {
        let address = GuestAddress(table + index * 8);
        let entry: u64 = entry | PAGE_FLAGS;
        machine.memory.write_obj(entry, address).unwrap();
    }
    for (number, frame) in [0, LAST_FRAME, OTHER_FRAME].into_iter().enumerate() {
        let bytes: Vec<u8> = (0..0x1000)
            .map(|at| (at * 5 + number * 0x51) as u8)
            .collect();
        let address = GuestAddress(frame);
        machine.memory.write_slice(&bytes, address).unwrap();
    }
}

/// An operand at the end of the address space continues at address 0. 64-bit code of the
/// same program can have given the fast TLB the page at 4 GiB, which 32-bit code must
/// not use.
#[test]
fn operands_at_the_end_of_the_addresses_continue_at_0() {
    compare_last_pages(machines());
}

/// A verified run copies the pages that native code writes, also the last one.
#[cfg(target_arch = "aarch64")]
#[test]
fn verified_operands_at_the_end_of_the_addresses_continue_at_0() {
    let mut pair = machines();
    pair.native.cpu.jit_host.verify = true;
    compare_last_pages(pair);
}

/// Instructions that push and pop.
#[test]
fn stacks_continue_at_0() {
    compare_around_0(&[
        ("push rax", &[0x50]),
        ("push [r12]", &[0x41, 0xFF, 0x34, 0x24]),
        ("pop rax", &[0x58]),
        ("pop [r12]", &[0x41, 0x8F, 0x04, 0x24]),
        ("pushfq", &[0x9C]),
        ("popfq", &[0x9D]),
        ("call to the next instruction", &[0xE8, 0, 0, 0, 0]),
        ("call [r13]", &[0x41, 0xFF, 0x55, 0x00]),
        ("enter 32, 2", &[0xC8, 32, 0, 2]),
        ("leave", &[0xC9]),
    ]);
}

/// Scalar, atomic and x87 operands and strings of five elements.
#[test]
fn scalars_and_strings_continue_at_0() {
    compare_around_0(&[
        ("mov [rbx], rax", &[0x48, 0x89, 0x03]),
        ("mov edx, [rbx]", &[0x8B, 0x13]),
        ("add [rbx], ax", &[0x66, 0x01, 0x03]),
        ("lock xadd [rbx], rax", &[0xF0, 0x48, 0x0F, 0xC1, 0x03]),
        ("xchg [rbx], eax", &[0x87, 0x03]),
        ("lock cmpxchg [rbx], rdx", &[0xF0, 0x48, 0x0F, 0xB1, 0x13]),
        ("cmpxchg8b [rbx]", &[0x0F, 0xC7, 0x0B]),
        ("fld tbyte [rbx]", &[0xDB, 0x2B]),
        ("fst qword [rbx]", &[0xDD, 0x13]),
        ("rep movsb", &[0xF3, 0xA4]),
        ("rep movsq", &[0xF3, 0x48, 0xA5]),
        ("rep stosd", &[0xF3, 0xAB]),
        ("rep lodsw", &[0xF3, 0x66, 0xAD]),
        ("repe cmpsq", &[0xF3, 0x48, 0xA7]),
        ("repne scasb", &[0xF2, 0xAE]),
        ("repne scasq", &[0xF2, 0x48, 0xAF]),
    ]);
}

/// Compare each of the `instructions` in 64-bit code that has the same address up to 48
/// bytes from address 0 in RSP, RBP, RBX, RSI and RDI. An operand can end with the
/// address space, or continue at address 0.
fn compare_around_0(instructions: &[(&str, &[u8])]) {
    /// Bits that POPF can set without an exception behind it.
    const FLAGS: [u8; 8] = [0x44; 8];
    const LAST_PAGE: u64 = 0_u64.wrapping_sub(0x1000);

    let mut pair = machines();
    pair.both(map_last_pages);
    let slots = (CODE..DATA).step_by(SPACING as usize);
    // The regions of every other slot are optimized.
    let instructions = instructions.iter().flat_map(|entry| [entry; 2]);
    for (pc, (name, code)) in slots.zip(instructions) {
        pair.load(pc, code);
        for distance in -48_i64..=48 {
            pair.start(pc, DATA, 0);
            pair.both(|machine| {
                randomize(machine, distance as u64);
                for address in (-128_i64..128).step_by(8) {
                    let address = 0_u64.wrapping_add_signed(address);
                    let frame = if address >= LAST_PAGE { 0x2_0000 } else { 0 };
                    let place = GuestAddress(frame + address % 0x1000);
                    machine.memory.write_slice(&FLAGS, place).unwrap();
                }
                let next = pc + code.len() as u64;
                machine
                    .memory
                    .write_obj(next, GuestAddress(DATA + 0x40))
                    .unwrap();
                let regs = &mut machine.cpu.regs;
                let address = 0_u64.wrapping_add_signed(distance);
                [regs.rsp, regs.rbp, regs.rbx, regs.rsi, regs.rdi] = [address; 5];
                (regs.r12, regs.r13) = (DATA, DATA + 0x40);
                regs.rcx = 5;
            });
            let label = format!("{name} at {distance}");
            pair.assert_agrees(100, &label);
            let end = pc + code.len() as u64 + 1;
            assert_eq!(pair.native.cpu.regs.rip, end, "{label}: end");
        }
    }
}

fn compare_last_pages(mut pair: Pair) {
    pair.both(map_last_pages);
    let uses_pages = [
        0x41, 0x8A, 0x0C, 0x24, // mov cl, [r12]
        0x41, 0x88, 0x0C, 0x24, // mov [r12], cl
        0x41, 0x8A, 0x4D, 0x00, // mov cl, [r13]
        0x41, 0x88, 0x4D, 0x00, // mov [r13], cl
    ];
    let mut slots = (CODE + SPACING..DATA).step_by(SPACING as usize);
    for page in &LAST_PAGES {
        // The regions of every other slot are optimized.
        let accesses = ACCESSES.iter().filter(|access| access.displacement == 0);
        for access in accesses.flat_map(|access| [access; 2]) {
            let pc = slots.next().expect("there are enough slots");
            pair.load(CODE, &uses_pages);
            pair.load(pc, access.code);
            // The last operand ends with the address space.
            for before in 1..=access.bytes {
                let label = format!("{}, {before} bytes below {}", access.name, page.name);
                pair.start(CODE, DATA, 0);
                pair.both(|machine| {
                    randomize(machine, before);
                    let regs = &mut machine.cpu.regs;
                    (regs.r12, regs.r13) = (page.address, page.next);
                });
                pair.assert_agrees(100, &label);

                pair.both(|machine| {
                    let cpu = &mut machine.cpu;
                    cpu.halted = false;
                    (cpu.sregs.cs.l, cpu.sregs.cs.db) = (!page.is_32_bit, page.is_32_bit);
                    cpu.regs.rip = pc;
                    cpu.regs.rbx = page.address + (0x1000 - before);
                });
                pair.assert_agrees(100, &label);
                let end = pc + access.code.len() as u64 + 1;
                assert_eq!(pair.native.cpu.regs.rip, end, "{label}: end");
            }
        }
    }
}
