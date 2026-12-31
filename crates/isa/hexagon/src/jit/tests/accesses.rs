//! Loads and stores that have no entry in the page table of a region. All of
//! their packets stay in native code.
use super::runs::{Mode, Program, compare_with, share};
use super::stores::jump;
use super::*;
use crate::hvm::mmu::AddressSpace;

const SLICES: usize = 32;
const TABLES: u32 = 0x1f_c000;
/// Two pages at this distance share an entry.
const CONFLICT: u32 = 1 << 20;

/// Where the accesses of a packet are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    /// The vector of R0 is at the end of a page.
    PageEnd,
    /// In pages that share an entry.
    Conflicting,
    /// In the page with the code, behind it.
    BesideCode,
    /// Next to bytes that the processor has reserved, or in them.
    Reserved,
}

struct Case {
    name: &'static str,
    words: &'static [u32],
    /// R0 is the address of a vector that need not be aligned.
    crosses: bool,
    /// R0 or R1 is the address of a store.
    stores: bool,
    /// Both are addresses of accesses that happen together.
    second: bool,
}

const fn case(
    name: &'static str,
    words: &'static [u32],
    [crosses, stores, second]: [bool; 3],
) -> Case {
    Case {
        name,
        words,
        crosses,
        stores,
        second,
    }
}

const CASES: [Case; 26] = [
    case(
        "{ v0 = vmemu(r0+#0) }",
        &[0x2800_c0e0],
        [true, false, false],
    ),
    case(
        "{ v0 = vmemu(r0++#1) ; r4 = add(r4,#1) }",
        &[0xb004_4024, 0x2900_c1e0],
        [true, false, false],
    ),
    case("{ vmemu(r0+#0) = v1 }", &[0x2820_c0e1], [true, true, false]),
    case(
        "{ if (p0) vmemu(r0+#0) = v1 }",
        &[0x28a0_c0c1],
        [true, true, false],
    ),
    case(
        "{ if (!p0) vmemu(r0+#1) = v1 }",
        &[0x28a0_c1e1],
        [false, true, false],
    ),
    case(
        "{ if (p0) v3 = vmem(r0+#0) }",
        &[0x2880_c043],
        [false, false, false],
    ),
    case(
        "{ if (q0) vmem(r0+#0) = v1 }",
        &[0x2880_c001],
        [false, true, false],
    ),
    case(
        "{ if (!q0) vmem(r0+#0) = v1 ; r4 = memw(r1+#0) }",
        &[0x9181_4004, 0x2880_c021],
        [false, true, true],
    ),
    case(
        "{ v2.w = vadd(v0.w,v1.w) ; v0.cur = vmem(r0+#0) ; memw(r1+#0) = r7 }",
        &[0x1c41_4002, 0x2800_4020, 0xa181_c700],
        [false, true, true],
    ),
    case(
        "{ vmem(r0+#0) = v2.new ; v2.w = vadd(v0.w,v1.w) ; r4 = memw(r1+#0) }",
        &[0x1c41_4002, 0x9181_4004, 0x2820_c022],
        [false, true, true],
    ),
    case(
        "{ vmem(r0+#0) = v1 ; v0 = vmem(r1+#0) }",
        &[0x2801_4000, 0x2820_c001],
        [false, true, true],
    ),
    case(
        "{ vtmp.w = vgather(r2,m0,v1.w).w ; vmem(r0+#0) = vtmp.new }",
        &[0x2f02_4001, 0x2820_c022],
        [false, true, false],
    ),
    case(
        "{ r4 = memw(r1+#0) ; vscatter(r2,m0,v1.w).w = v2 }",
        &[0x9181_4004, 0x2f22_c102],
        [false, false, false],
    ),
    case(
        "{ memw(r0+#0) = r7 ; vscatter(r2,m0,v1.w).w = v2 }",
        &[0xa180_4700, 0x2f22_c102],
        [false, true, false],
    ),
    case(
        "{ r4 = memw(r0+#0) ; r5 = memw(r1+#0) }",
        &[0x0004_0015],
        [false, false, true],
    ),
    case(
        "{ memw(r0+#0) = r7 ; memw(r1+#0) = r8 }",
        &[0xa180_4700, 0xa181_c800],
        [false, true, true],
    ),
    case(
        "{ memw(r0+#0) = r7 ; memd(r1+#0) = r9:8 }",
        &[0xa180_4700, 0xa1c1_c800],
        [false, true, true],
    ),
    case(
        "{ memw(r1+#0) = r7 ; r4 = memw(r0+#0) }:mem_noshuf",
        &[0xa181_4700, 0x9180_c004],
        [false, true, true],
    ),
    case(
        "{ memb(r0+#1) += #3 ; r4 = memw(r1+#0) }",
        &[0x9181_4004, 0x3f00_c083],
        [false, true, true],
    ),
    case(
        "{ memw(r0+#0) += r7 }",
        &[0x3e40_c007],
        [false, true, false],
    ),
    case(
        "{ if (p0) r4 = memw(r0+#4) ; if (!p0) memb(r1+#0) = r7 }",
        &[0x4180_4024, 0x4401_c700],
        [false, true, false],
    ),
    case(
        "{ memd_rl(r0):at = r9:8 }",
        &[0xa0e0_c808],
        [false, true, false],
    ),
    case(
        "{ memh(r0++#2) = r7 }",
        &[0xab40_c708],
        [false, true, false],
    ),
    case("{ allocframe(#8) }", &[0xa09d_c001], [false, true, false]),
    case("{ dczeroa(r0) }", &[0xa0c0_c000], [false, true, false]),
    case(
        "{ r5:4 = membh(r0+#0) }",
        &[0x90e0_c004],
        [false, false, false],
    ),
];

/// Registers for one slice.
fn addresses(random: &mut Random, place: Place) -> HexagonRegisters {
    let mut regs = registers(random, true);
    let page = match place {
        Place::PageEnd => DATA + 0x1000 * random.below(8) as u32,
        Place::BesideCode => CODE,
        Place::Conflicting | Place::Reserved => DATA,
    };
    let near = 0x100 + 32 * random.below(8) as u32;
    let offset = match place {
        Place::PageEnd => 0x1000 - 128 + random.below(128) as u32,
        Place::Reserved => near,
        Place::BesideCode | Place::Conflicting => 0x800 + 32 * random.below(60) as u32,
    };
    let distance = match place {
        Place::Conflicting => CONFLICT,
        _ => 0x400,
    };
    regs.r[0] = page + offset;
    regs.r[1] = (page + (offset & !7) ^ distance) & !7;
    // The region of the gathers and scatters.
    regs.r[2] = DATA + 0x4000;
    regs.r[29] = regs.r[1];
    regs.r[30] = regs.r[1];
    regs.c[6] = 0x3ff;
    for word in &mut regs.v[1] {
        *word = random.below(0x100) as u32 * 4;
    }
    regs
}

/// Page tables of 4 KiB pages. Two adjacent ones of data are exchanged.
fn load_tables(ram: &GuestMemoryMmap) {
    load(ram, TABLES, &[TABLES + 0x1000]);
    let entries: Vec<u32> = (0..0x200)
        .map(|page| {
            let data = (DATA >> 12..(DATA >> 12) + 0x10).contains(&page);
            (page ^ u32::from(data)) << 12 | 0xfe0
        })
        .collect();
    load(ram, TABLES + 0x1000, &entries);
}

/// Run each packet in a loop, with other addresses in every slice. With
/// `shared`, another processor uses the same memory.
fn compare_accesses(place: Place, mode: Mode, shared: bool) {
    let mut served = 0;
    for case in &CASES {
        // A scalar that is not aligned has an exception.
        if place == Place::PageEnd && !case.crosses {
            continue;
        }
        let code = [case.words, &[jump(-(case.words.len() as i32))]].concat();
        let program = Program {
            mode,
            ram: 0x20_0000,
            longest: 9,
            ..Program::new(HexagonIsa::V68, &code)
        };
        let mut random = Random(0xa54f_f53a_5f1d_36f1);
        let contents: Vec<u8> = (0..0x1000).map(|_| random.next() as u8).collect();
        let seeds: Vec<_> = (0..SLICES).map(|_| random.next()).collect();
        let mut peers = Vec::new();
        let mut expected = None;
        let (interpreter, regions) = compare_with(&program, SLICES, |slice, machine| {
            if slice == 0 {
                for address in [CODE + 0x800, DATA + CONFLICT, DATA + CONFLICT + 0x800] {
                    let address = GuestAddress(address.into());
                    machine
                        .ram
                        .write_slice(&contents[..0x800], address)
                        .unwrap();
                }
                load_tables(&machine.ram);
                if shared {
                    peers.push(cpu(&machine.ram, HexagonIsa::V68, &Default::default()));
                }
            } else {
                let reserved = machine.cpu.monitor.get();
                if !machine.cpu.jit.enabled {
                    expected = Some(reserved);
                }
                assert_eq!(Some(reserved), expected, "{}, slice {slice}", case.name);
            }
            let random = &mut Random(seeds[slice]);
            let regs = addresses(random, place);
            let cpu = &mut machine.cpu;
            (cpu.regs.r, cpu.regs.v, cpu.regs.q) = (regs.r, regs.v, regs.q);
            (cpu.regs.p, cpu.regs.c[4], cpu.regs.c[6]) = (regs.p, regs.c[4], regs.c[6]);
            if place == Place::Reserved {
                let physical = match mode {
                    Mode::Virtual(..) => DATA + 0x1000,
                    _ => DATA,
                };
                let offset = 0x100 + 8 * random.below(32);
                cpu.monitor.mark(u64::from(physical) + offset, 8);
            } else {
                cpu.monitor.clear();
            }
        });
        let stats = regions.cpu.jit_stats();
        let label = format!("{} {place:?} in {mode:?}: {stats:?}", case.name);
        assert_eq!(interpreter.events, [""; 0], "{label}");
        // The first limit inside of a block has no tail yet.
        assert!(stats.region_callouts <= 1, "{label}");
        let needed = match place {
            Place::PageEnd => case.crosses,
            // Each access takes the entry of the other one.
            Place::Conflicting => case.second,
            Place::BesideCode | Place::Reserved => case.stores,
        };
        assert!(!needed || stats.served_accesses > 5, "{label}");
        served += stats.served_accesses;
    }
    println!("[accesses] {place:?} in {mode:?}, shared {shared}: {served}");
}

const PLACES: [Place; 4] = [
    Place::PageEnd,
    Place::Conflicting,
    Place::BesideCode,
    Place::Reserved,
];

#[test]
fn accesses_without_an_entry_need_no_transaction() {
    for place in PLACES {
        compare_accesses(place, Mode::User, false);
    }
}

#[test]
fn accesses_in_a_virtual_machine_need_no_transaction() {
    let idle = [0x5800_c000; 2];
    let mode = Mode::Virtual(&idle, AddressSpace::Table(TABLES));
    for place in PLACES {
        compare_accesses(place, mode, false);
    }
}

/// Packets with two accesses of the same bytes.
const OVERLAPS: [(&str, &[u32]); 11] = [
    (
        "{ memw(r1+#0) = r7 ; vmem(r0+#0) = v1 }",
        &[0xa181_4700, 0x2820_c001],
    ),
    (
        "{ v0 = vmem(r0+#0) ; memw(r1+#0) = r7 }",
        &[0x2800_4000, 0xa181_c700],
    ),
    (
        "{ memw(r0+#0) = r7 ; memd(r1+#0) = r9:8 }",
        &[0xa180_4700, 0xa1c1_c800],
    ),
    (
        "{ memw(r1+#0) = r7 ; memd(r0+#0) = r9:8 }",
        &[0xa181_4700, 0xa1c0_c800],
    ),
    (
        "{ memw(r1+#0) = r7 ; r4 = memw(r0+#0) }:mem_noshuf",
        &[0xa181_4700, 0x9180_c004],
    ),
    (
        "{ memb(r1+#3) = r7 ; r5:4 = memd(r0+#0) }:mem_noshuf",
        &[0xa101_4703, 0x91c0_c004],
    ),
    (
        "{ memd(r1+#0) = r9:8 ; r4 = memuh(r0+#6) }:mem_noshuf",
        &[0xa1c1_4800, 0x9160_c064],
    ),
    // The same places in two pages, which only the translation compares.
    (
        "{ memw(r0+##0x100000) = r7 ; r4 = memw(r0+#0) }:mem_noshuf",
        &[0x0001_4000, 0xa180_4700, 0x9180_c004],
    ),
    (
        "{ memh(r1+##-0x100000) = r7 ; r4 = memb(r1+#1) }:mem_noshuf",
        &[0x0fff_4000, 0xa141_4700, 0x9101_c024],
    ),
    (
        "{ memw(r0+#0) += r7 ; r4 = memw(r1+#0) }",
        &[0x9181_4004, 0x3e40_c007],
    ),
    (
        "{ vmem(r0+#0) = v1 ; v0 = vmem(r1+#0) }",
        &[0x2801_4000, 0x2820_c001],
    ),
];

/// R0 and R1 are addresses of the same bytes, in pages that share an entry.
/// Which access of the packet misses first depends on the packet in front of
/// it.
#[test]
fn accesses_of_the_same_bytes_keep_their_order() {
    // { r5 = memub(r0+#0) } and { r5 = memub(r1+#0) }
    const FIRST: [u32; 2] = [0x9120_c005, 0x9121_c005];
    let idle = [0x5800_c000; 2];
    for (name, words) in OVERLAPS {
        for first in FIRST {
            let back = jump(-(words.len() as i32) - 1);
            let code = [&[first], words, &[back]].concat();
            let program = Program {
                mode: Mode::Virtual(&idle, AddressSpace::Table(TABLES)),
                ram: 0x20_0000,
                longest: 9,
                ..Program::new(HexagonIsa::V68, &code)
            };
            let mut random = Random(0x9b05_688c_2b3e_6c1f);
            let seeds: Vec<_> = (0..SLICES).map(|_| random.next()).collect();
            let (interpreter, regions) = compare_with(&program, SLICES, |slice, machine| {
                if slice == 0 {
                    load_tables(&machine.ram);
                    // The pages behind `CONFLICT` are those in front of it.
                    let aliases: [u32; 16] =
                        std::array::from_fn(|page| (DATA >> 12) + page as u32 ^ 1);
                    let entry = TABLES + 0x1000 + (DATA + CONFLICT >> 12) * 4;
                    load(&machine.ram, entry, &aliases.map(|page| page << 12 | 0xfe0));
                }
                let random = &mut Random(seeds[slice]);
                let regs = &mut machine.cpu.regs;
                let fresh = registers(random, true);
                (regs.r, regs.v) = (fresh.r, fresh.v);
                regs.r[0] = DATA + 128 * random.below(0x100) as u32;
                regs.r[1] = regs.r[0] + CONFLICT;
            });
            let stats = regions.cpu.jit_stats();
            let label = format!("{name} behind {first:#x}: {stats:?}");
            assert_eq!(interpreter.events, [""; 0], "{label}");
            assert!(share(&regions) > 60, "{label}");
            assert!(stats.region_callouts <= 2, "{label}");
        }
    }
}

/// Loads and stores whose addresses move from page to page in both directions,
/// some of them across the end of a page.
///
/// ```text
/// start:
/// { r0 = ##0x400ff0 ; r1 = ##0x401f84 }
/// { r2 = ##0x405100 ; r3 = ##0x406f00 }
/// { r4 = ##0x407ffe ; r10 = ##0x408fa1 }
/// { loop0(walk,#100) ; r8 = add(r8,r6) }
/// walk:
/// { r5 = memw(r0++#8) }
/// { v1 = vmemu(r1++#1) }
/// { r7:6 = memd(r2++#-8) }
/// { r7 = memub(r3++#3) ; memh(r4++#2) = r5 }
/// { r6 = add(r6,r5) ; r9 = xor(r9,r7) ; vmemu(r10++#1) = v1 }:endloop0
/// { jump start }
/// ```
const WALK: &[u32] = &[
    0x0004_403f,
    0x7800_4600,
    0x0004_407e,
    0x7800_c081,
    0x0004_4144,
    0x7800_4002,
    0x0004_41bc,
    0x7800_c003,
    0x0004_41ff,
    0x7800_47c4,
    0x0004_423e,
    0x7800_c42a,
    0x6903_4030,
    0xf308_c608,
    0x9b80_c045,
    0x2901_c1e1,
    0x9bc2_c1e6,
    0x9b23_4067,
    0xab44_c508,
    0xf306_8506,
    0xf169_4709,
    0x292a_c1e1,
    0x59ff_ffd4,
];

/// Every slice has other pages at the same addresses, which the host changes.
#[test]
fn moving_accesses_find_the_pages_of_their_addresses() {
    const ROOT: u32 = 0x8000;
    const FIRST: usize = DATA as usize >> 12;
    let idle = [0x5800_c000; 2];
    let program = Program {
        mode: Mode::Virtual(&idle, AddressSpace::Table(ROOT)),
        ..Program::new(HexagonIsa::V68, WALK)
    };
    let (interpreter, regions) = compare_with(&program, 60, |slice, machine| {
        let mut random = Random(0x3c6e_f372_fe94_f82b ^ slice as u64);
        let mut pages: [usize; 32] = std::array::from_fn(|index| FIRST + index);
        for left in (1..pages.len()).rev() {
            pages.swap(left, random.below(left as u64 + 1) as usize);
        }
        let entries = pages.map(|page| (page as u32) << 12 | 0xfe0);
        // A 4 MiB identity page, and the table for the addresses above it.
        load(&machine.ram, ROOT, &[0xfe5, ROOT + 0x1000]);
        load(&machine.ram, ROOT + 0x1000, &entries);
    });
    let stats = regions.cpu.jit_stats();
    assert_eq!(interpreter.events, [""; 0], "{stats:?}");
    assert!(share(&regions) > 90, "{stats:?}");
}

#[test]
fn accesses_in_memory_of_several_processors_need_no_transaction() {
    for place in PLACES {
        compare_accesses(place, Mode::User, true);
    }
}
