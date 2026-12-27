//! Every opcode with operands on pages that are clean, read-only or absent.
//!
//! An instruction that writes its operand marks the page as dirty, and faults
//! on a read-only page. One that only reads does neither. The census runs on
//! pages that are writable, and does not compare the page tables, so it cannot
//! see a store that native code adds, leaves out or makes unconditional.
//!
//! In one layout, a large page holds all operands. The instruction in front is
//! a load from it in half of the runs. The TLB then has an entry for the clean
//! page, which must not allow a store. In the other layout, the operands reach
//! over the end of a page into the next one, and one of the two refuses them.
//!
//! `RAX_PAGE_SEED` and `RAX_PAGE_STRIDE` replace the defaults. The stride selects
//! one of so many encodings.

use std::cell::RefCell;
use std::collections::BTreeMap;

use vm_memory::{Bytes, GuestAddress};

use super::census::differential::{HANDED_OVER, Random, Reference, check_behind};
use super::census::encodings::{Map, generate};
use super::census::group;
use super::census::machine::{Machine, Mode};
use super::random_operands::{Failures, randomize, retires, setting};

const SEED: u64 = 0x9A6E_0B17;
const STRIDE: u64 = 48;
const THREADS: usize = 4;
/// Reported encodings per opcode.
const EXAMPLES: usize = 2;

const CR0_WP: u64 = 1 << 16;
const CR0_PG: u64 = 1 << 31;
const CR4_PSE: u64 = 1 << 4;
/// Page directory of 32-bit code.
const DIRECTORY: u64 = 0x1000;
/// Entry of the page directory for the operands of 64-bit code.
const LONG_ENTRY: u64 = 0x3008;
/// Unused memory for the page table of the small pages.
const TABLE: u64 = 0x5000;
/// Bits of the entries of user pages.
const READ_ONLY: u32 = 0x5;
const WRITABLE: u32 = 0x7;
const ACCESSED: u32 = 0x20;
const LARGE: u32 = 0x80;

/// The small pages that hold operands. The last two are the stack.
const PAGES: [u64; 8] = [0, 1, 2, 3, 4, 5, 0x100, 0x101];
/// Ends of the pages that the operands at RBX, RSI, RDI and RSP cross, as
/// offsets from the operand data.
const BOUNDARIES: [u64; 4] = [0x1000, 0x3000, 0x5000, 0x10_1000];
/// Bytes that are compared in front of a boundary and behind it.
const IN_FRONT: u64 = 0x80;
const BEHIND: u64 = 0x200;

/// Runs of [`check_behind`] from one operand state: the native and the direct
/// CPU with an empty TLB, and both again with the entries of these runs.
const RUNS_PER_STATE: usize = 4;

/// Pages below the operands and the stack.
#[derive(Clone, Copy, Debug)]
enum Layout {
    /// One large page with these rights.
    Large(u32),
    /// Rights of the even and of the odd ones among pages of 4 KiB. The operands
    /// start in even pages and can end in odd ones.
    Small([u32; 2]),
}

/// What a run leaves in the page tables and around the boundaries.
#[derive(PartialEq)]
struct Observation {
    entries: Vec<u32>,
    operands: Vec<u8>,
}

/// Address of the entry that maps the operands and the stack.
fn entry_address(mode: Mode) -> GuestAddress {
    match mode {
        Mode::Long => GuestAddress(LONG_ENTRY),
        Mode::Protected32 => GuestAddress(DIRECTORY),
        Mode::Real16 | Mode::Virtual8086 => unreachable!("16-bit code has no pages"),
    }
}

fn observe(machine: &Machine, layout: Layout) -> Observation {
    let memory = &machine.memory;
    let Layout::Small(_) = layout else {
        let entry = memory.read_obj(entry_address(machine.mode)).unwrap();
        return Observation {
            entries: vec![entry],
            operands: Vec::new(),
        };
    };
    let entry = |page| memory.read_obj(GuestAddress(TABLE + page * 8)).unwrap();
    let operands = BOUNDARIES.map(|boundary| {
        let mut bytes = vec![0; (IN_FRONT + BEHIND) as usize];
        let start = machine.mode.data() + boundary - IN_FRONT;
        memory.read_slice(&mut bytes, GuestAddress(start)).unwrap();
        bytes
    });
    Observation {
        entries: PAGES.map(entry).to_vec(),
        operands: operands.concat(),
    }
}

/// The operand states of the census, one with random values, and one in which
/// no element of a masked access is selected.
fn choose_operands(machine: &mut Machine, seed: u64) {
    match seed >> 48 & 3 {
        2 => randomize(machine, seed),
        3 => {
            let regs = &mut machine.cpu.regs;
            regs.k = [0; 8];
            regs.mm = [0; 8];
            for index in 0..16 {
                regs.xmm[index] = [0; 2];
                regs.ymm_high[index] = [0; 2];
                regs.zmm_high[index] = [0; 4];
                regs.zmm_ext[index] = [0; 8];
            }
        }
        _ => {}
    }
}

/// Let the operands start a few bytes in front of the boundaries, and fill the
/// memory there.
fn cross_boundaries(machine: &mut Machine, seed: u64) {
    const DISTANCES: [u64; 12] = [1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 48, 63];

    let mut random = Random(seed);
    let distance = DISTANCES[(random.next() >> 8) as usize % DISTANCES.len()];
    let data = machine.mode.data();
    for boundary in BOUNDARIES {
        let bytes: Vec<u8> = (0..(IN_FRONT + BEHIND) / 8)
            .flat_map(|_| random.operand().to_le_bytes())
            .collect();
        let start = GuestAddress(data + boundary - IN_FRONT);
        machine.memory.write_slice(&bytes, start).unwrap();
    }
    let [first, source, destination, stack] = BOUNDARIES.map(|boundary| data + boundary);
    let regs = &mut machine.cpu.regs;
    regs.rbx = first - distance;
    regs.rsi = source - distance;
    regs.rdi = destination - distance;
    regs.rbp = stack - distance;
    // Either a pop crosses the boundary, or a push does.
    regs.rsp = if random.next() >> 40 & 1 == 0 {
        stack - distance
    } else {
        stack + distance.min(4)
    };
    regs.r16 = first - distance;
    regs.r19 = first - distance;
}

/// Write the entries of the operand pages and drop the old translations.
fn map_operands(machine: &mut Machine, layout: Layout) {
    let data = machine.mode.data() as u32;
    let write = |entry: u32, address| machine.memory.write_obj(entry, address).unwrap();
    let entry = match (layout, machine.mode) {
        (Layout::Large(rights), Mode::Long) => data | rights | LARGE,
        // The page also holds the code, which only the interpreter reads.
        (Layout::Large(rights), _) => rights | LARGE | ACCESSED,
        (Layout::Small(rights), _) => {
            for page in PAGES {
                let entry = data + page as u32 * 0x1000 | rights[page as usize % 2];
                write(entry, GuestAddress(TABLE + page * 8));
            }
            TABLE as u32 | WRITABLE
        }
    };
    write(entry, entry_address(machine.mode));
    machine.cpu.mmu.flush_tlb();
}

fn enable_paging(machine: &mut Machine) {
    let cpu = &mut machine.cpu;
    cpu.sregs.cr0 |= CR0_WP;
    if machine.mode == Mode::Protected32 {
        cpu.sregs.cr0 |= CR0_PG;
        cpu.sregs.cr4 |= CR4_PSE;
        cpu.sregs.cr3 = DIRECTORY;
        cpu.mmu.flush_tlb_after_control_write(3, DIRECTORY);
    }
}

/// Differences of `insn` behind `lead` with the pages of `layout`, including the
/// ones of the page table entries. `None` when it has no native code.
fn check_rights(
    machines: &mut [Machine; 2],
    lead: &[u8],
    insn: &[u8],
    layout: Layout,
    seed: u64,
) -> Option<Vec<String>> {
    // What a run leaves is read in front of the next one of the CPU.
    let observations = RefCell::new(Vec::new());
    let adjust = |machine: &mut Machine, state: u64| {
        let mut observations = observations.borrow_mut();
        let is_cold = observations.len() % RUNS_PER_STATE < 2;
        observations.push(observe(machine, layout));
        let seed = state ^ (seed & 0xFFFF_FFFF);
        choose_operands(machine, seed);
        if let Layout::Small(_) = layout {
            cross_boundaries(machine, seed);
        }
        enable_paging(machine);
        if is_cold {
            map_operands(machine, layout);
        }
    };
    let [native, direct] = machines;
    let reference = Reference::Interpreter;
    let mut found = check_behind(native, direct, lead, insn, &adjust, reference)?;
    if native.mode == Mode::Long {
        let are_intact = [&*native, &*direct].map(Machine::restore_code_mapping);
        if are_intact != [true; 2] {
            // A scatter store has hit the page tables of the code.
            for machine in [native, direct] {
                machine.cpu.mmu.flush_tlb();
            }
            return None;
        }
    }
    if let Layout::Small(_) = layout {
        // The interpreter runs a masked access whose unselected elements lie on
        // the page that refuses them.
        found.retain(|text| !text.ends_with(HANDED_OVER));
    }
    let mut observations = observations.into_inner();
    observations.extend([observe(native, layout), observe(direct, layout)]);
    for (run, pair) in observations[2..].chunks_exact(2).enumerate() {
        let [native, interpreter] = pair else {
            unreachable!("chunks_exact yields pairs");
        };
        let label = format!("state {} warm {}", run / 2, run % 2 == 1);
        let is_speculative = matches!(layout, Layout::Small(_)) || is_masked(insn);
        let entries = native.entries.iter().zip(&interpreter.entries);
        for (index, (native, interpreter)) in entries.enumerate() {
            let ignored = if is_speculative { ACCESSED } else { 0 };
            if native | ignored != interpreter | ignored {
                found.push(format!(
                    "{label}: page table entry {index} native={native:x} interpreter={interpreter:x}"
                ));
            }
        }
        if native.operands != interpreter.operands && !stores_in_parts(insn) {
            found.push(format!("{label}: memory at the end of a page"));
        }
    }
    Some(found)
}

/// Whether `insn` is VMASKMOVPS, VMASKMOVPD, VPMASKMOVD or VPMASKMOVQ to memory.
/// Native code stores the elements one after the other. The ones in front of the
/// page that refuses another are then written, which is allowed (Intel SDM 086
/// Vol. 3A, Section 10.1.1), and are written again when the instruction restarts.
fn stores_in_parts(insn: &[u8]) -> bool {
    matches!(insn, [0xC4, map, _, 0x2E | 0x2F | 0x8E, ..] if map & 0x1F == 2)
}

/// Whether `insn` is an EVEX instruction with a mask, or VMASKMOV or VPMASKMOV.
/// Native code can translate the address of the whole operand although no element
/// of it is selected, like a speculative access of a processor (Intel SDM Vol. 3A,
/// Section 5.10.2.3, and "VMASKMOV" in Vol. 2C). It must not report a fault for it,
/// and must not write.
fn is_masked(insn: &[u8]) -> bool {
    if let [0xC4, map, _, 0x2C..=0x2F | 0x8C | 0x8E, ..] = insn {
        return map & 0x1F == 2;
    }
    let prefix = insn.iter().position(|&byte| byte == 0x62);
    prefix.is_some_and(|at| insn.get(at + 3).is_some_and(|payload| payload & 7 != 0))
}

fn sweep_chunk(
    mode: Mode,
    layouts: &[(&[u8], Layout)],
    seed: u64,
    work: &[(Map, Vec<u8>)],
) -> (Failures, usize) {
    let mut scout = Machine::new(mode);
    let mut machines = [Machine::new(mode), Machine::new(mode)];
    let mut failures = Failures::new();
    let mut compared = 0;
    for (map, encoding) in work {
        let Some(length) = retires(&mut scout, encoding) else {
            continue;
        };
        let insn = &encoding[..length];
        for &(lead, layout) in layouts {
            let Some(mut found) = check_rights(&mut machines, lead, insn, layout, seed) else {
                continue;
            };
            compared += 1;
            if found.is_empty() {
                continue;
            }
            let examples = failures.entry(group(*map, insn)).or_default();
            if examples.len() < EXAMPLES {
                found.truncate(4);
                let found = found.join("; ");
                examples.push(format!(
                    "{insn:02x?} behind {lead:02x?} on {layout:x?}: {found}"
                ));
            }
        }
    }
    (failures, compared)
}

fn sweep(mode: Mode, layouts: &[(&[u8], Layout)]) {
    let seed = setting("RAX_PAGE_SEED", SEED);
    let stride = setting("RAX_PAGE_STRIDE", STRIDE).max(1);
    let mut selection = Random(seed);
    let work: Vec<_> = Map::ALL
        .into_iter()
        .flat_map(|map| {
            generate(map, mode)
                .into_iter()
                .map(move |bytes| (map, bytes))
        })
        .filter(|_| selection.next() % stride == 0)
        .collect();
    let mut failures = BTreeMap::new();
    let mut compared = 0;
    std::thread::scope(|scope| {
        let workers: Vec<_> = work
            .chunks(work.len().div_ceil(THREADS))
            .map(|chunk| scope.spawn(move || sweep_chunk(mode, layouts, seed, chunk)))
            .collect();
        for worker in workers {
            let (found, count) = worker.join().unwrap();
            compared += count;
            for (name, examples) in found {
                let all: &mut Vec<String> = failures.entry(name).or_default();
                all.extend(examples);
            }
        }
    });
    println!(
        "[page-rights] {} {:x?} seed={seed} stride={stride} compared={compared} failing groups={}",
        mode.name(),
        layouts[0].1,
        failures.len()
    );
    for (name, examples) in &failures {
        for example in examples {
            println!("{} differs {name}: {example}", mode.name());
        }
    }
    assert!(failures.is_empty());
    assert!(compared > 500, "{compared}");
}

const CLC: &[u8] = &[0xF8];
/// `MOV AL, [RBX]`.
const LOAD: &[u8] = &[0x8A, 0x03];

const LARGE_PAGES: [(&[u8], Layout); 4] = [
    (CLC, Layout::Large(WRITABLE)),
    (CLC, Layout::Large(READ_ONLY)),
    (LOAD, Layout::Large(WRITABLE)),
    (LOAD, Layout::Large(READ_ONLY)),
];

#[test]
fn mode64_accesses_need_the_same_page_rights() {
    sweep(Mode::Long, &LARGE_PAGES);
}

#[test]
fn mode32_accesses_need_the_same_page_rights() {
    sweep(Mode::Protected32, &LARGE_PAGES);
}

#[test]
fn mode64_accesses_over_the_end_of_a_page_need_the_rights_of_both_pages() {
    const ABSENT: u32 = 0;
    let layouts = [
        (CLC, Layout::Small([WRITABLE, READ_ONLY])),
        (CLC, Layout::Small([READ_ONLY, WRITABLE])),
        (CLC, Layout::Small([WRITABLE, ABSENT])),
        (CLC, Layout::Small([ABSENT, WRITABLE])),
    ];
    sweep(Mode::Long, &layouts);
}
