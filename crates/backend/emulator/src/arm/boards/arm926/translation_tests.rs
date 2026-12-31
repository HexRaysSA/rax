//! Random kernels with processes of the fast context switch extension (FCSE),
//! subpages and tiny pages, compared with the interpreter.

use rax_isa_arm::aarch32::cpu::ArmMemory;
use rax_isa_arm::aarch32::system::cp15::Sctlr;

use super::super::native_pair::Pair;
use super::super::random_kernel::{
    DSB, HANDLERS, ICIALLU, PAGES, Program, Random, STORE, budget, change_of_function,
    function_page, mcr, settings,
};
use super::{Arm32BoardKind, Arm926BoardVcpu};

const SEED: u64 = 0x926_0026;
const PROGRAMS: u32 = 40;
const RAM_SIZE: usize = 0x2_4000;

// Physical addresses of the parts of the RAM.
const PROGRAM: u32 = 0x1000;
const PROGRAM_WORDS: usize = 0xc00;
const TABLE: u32 = 0x4000;
/// The second-level table of [`TINY`], with an entry for each KiB.
const FINE_TABLE: u32 = 0x8000;
/// Second-level tables with an entry for each 4 KiB: one for each process,
/// and one each for [`SHARED`], [`SECTION`], [`LARGE`] and the vectors.
const COARSE_TABLES: u32 = 0x9000;
const DATA_PAGES: u32 = 0x1_0000;
const FUNCTION_PAGES: u32 = 0x1_a000;

// Virtual addresses. The first two hold the data pages and then the code.
/// Below 32 MiB, where the process ID modifies addresses.
const PRIVATE: u32 = 0x0010_0000;
const SHARED: u32 = 0x0600_0000;
const TINY: u32 = 0x0800_0000;
const SECTION: u32 = 0x0a00_0000;
const LARGE: u32 = 0x0c00_0000;
const UNMAPPED: u32 = 0x0e00_0000;
/// A section with registers of devices, at their physical addresses.
const DEVICES: u32 = 0x1010_0000;
/// A section with physical addresses that no device has.
const NOWHERE: u32 = 0x1200_0000;
const KERNEL: u32 = 0xc000_0000;
const VECTORS: u32 = 0xffff_0000;
/// The first page with code in [`PRIVATE`] and [`SHARED`].
const FIRST_CODE_PAGE: u32 = 10;
/// Pages with code in each of them.
const MAPPED_CODE_PAGES: u32 = 4;

/// Process ID 0 does not modify addresses.
const PROCESSES: u32 = 3;
/// Domains of the kernel, the private pages, the shared ones and the others.
const DOMAINS: u32 = 4;

/// The first timer, which counts down and never interrupts.
const TIMER: u32 = DEVICES + 0xe_2000;
/// The flags of the first UART, in front of its baud rate.
const UART_FLAGS: u32 = DEVICES + 0xf_1018;
/// Instructions for coprocessors that the board has, some of which are
/// undefined in User mode, and for others.
const SPECIAL: [u32; 11] = [
    0xe7f0_00f0, // udf #0
    0xee01_0102, // cdp p1, 0, c0, c1, c2, 0
    0xed9b_1a00, // vldr s2, [r11]
    0xee30_0a00, // vadd.f32 s0, s0, s0
    0xe10f_1000, // mrs r1, cpsr
    0xee10_1f10, // mrc p15, 0, r1, c0, c0, 0
    0xee15_1f10, // mrc p15, 0, r1, c5, c0, 0
    0xee16_1f10, // mrc p15, 0, r1, c6, c0, 0
    0xee10_1e10, // mrc p14, 0, r1, c0, c0, 0
    0xee11_1e10, // mrc p14, 0, r1, c1, c0, 0
    0xee01_4e10, // mcr p14, 0, r4, c1, c0, 0
];

/// The modified virtual address of `address` in `process`.
fn modified(address: u32, process: u32) -> u32 {
    address | process << 25
}

/// The access of the kernel domain is never taken away.
fn dacr(random: &mut Random) -> u32 {
    let kernel = random.pick(&[1, 1, 3]);
    (1..DOMAINS).fold(kernel, |dacr, domain| {
        dacr | random.pick(&[1, 1, 1, 3, 0]) << (2 * domain)
    })
}

/// The access permissions of the four subpages.
fn permissions(random: &mut Random) -> u32 {
    if random.one_in(3) {
        random.below(0x100) << 4
    } else {
        random.pick(&[1, 2, 3, 3, 3, 0]) * 0x550
    }
}

/// A descriptor for page `page` of [`PRIVATE`] or [`SHARED`] of the kind that
/// belongs there.
fn page_descriptor(random: &mut Random, page: u32) -> u32 {
    if random.one_in(5) {
        return 0;
    }
    let first = if page < PAGES {
        DATA_PAGES
    } else {
        FUNCTION_PAGES
    };
    first + random.below(PAGES) * 0x1000 | permissions(random) | 2
}

/// A descriptor for the KiB `number` of [`TINY`]. Most of them continue the
/// page of the one before.
fn tiny_descriptor(random: &mut Random, number: u32) -> u32 {
    let number = match random.below(8) {
        0 => return 0,
        1 => random.below(4 * PAGES),
        _ => number,
    };
    DATA_PAGES + number * 0x400 | random.pick(&[1, 2, 3, 3, 3, 3]) << 4 | 3
}

fn section_descriptor(random: &mut Random) -> u32 {
    random.pick(&[0, 1, 2, 3, 3]) << 10 | 3 << 5 | 0x12
}

/// A page number in [`PRIVATE`] or [`SHARED`] that can be mapped.
fn mapped_page(random: &mut Random) -> u32 {
    if random.one_in(3) {
        FIRST_CODE_PAGE + random.below(MAPPED_CODE_PAGES)
    } else {
        random.below(PAGES)
    }
}

fn data_page(random: &mut Random) -> u32 {
    let base = match random.below(14) {
        0..=3 => PRIVATE,
        // The window of a process at its modified address.
        4 => modified(PRIVATE, 1 + random.below(PROCESSES - 1)),
        5..=7 => SHARED,
        8 | 9 => TINY,
        10 => SECTION | DATA_PAGES,
        11 => LARGE,
        12 => KERNEL | DATA_PAGES,
        _ => UNMAPPED,
    };
    base + random.below(PAGES) * 0x1000
}

fn mapped_function_page(random: &mut Random) -> u32 {
    let page = FIRST_CODE_PAGE + random.below(MAPPED_CODE_PAGES);
    random.pick(&[PRIVATE, SHARED]) + page * 0x1000
}

fn device(random: &mut Random, is_only_read: bool) -> u32 {
    match random.below(4) {
        0 => NOWHERE + random.below(0x400) * 4,
        1 => UART_FLAGS,
        // The next word is the counter.
        _ if is_only_read => TIMER,
        // The length of its next period.
        _ => TIMER + 0x18,
    }
}

/// Stores `value` to the physical address `address`.
fn store(program: &mut Program, address: u32, value: u32) {
    program.set(0, KERNEL | address);
    program.set(1, value);
    program.words.push(STORE);
}

/// Ends the translations at the modified addresses `addresses`.
fn invalidate(program: &mut Program, addresses: &[u32]) {
    program.words.push(DSB);
    if program.random.one_in(8) {
        program.words.push(mcr(0, 8, 7, 0));
        return;
    }
    // The unified TLB, or the data and the instruction TLB.
    let units: &[u32] = program.random.pick(&[&[7], &[5, 6]]);
    for address in addresses {
        program.set(1, *address);
        for unit in units {
            program.words.push(mcr(1, 8, *unit, 1));
        }
    }
}

fn change_page(program: &mut Program) {
    let page = mapped_page(&mut program.random);
    let table = program.random.below(PROCESSES + 2).min(PROCESSES);
    let base = if table < PROCESSES {
        modified(PRIVATE, table)
    } else {
        SHARED
    };
    let descriptor = page_descriptor(&mut program.random, page);
    let entry = COARSE_TABLES + table * 0x400 + page * 4;
    // Subpages with different permissions have TLB entries of their own.
    let subpages = [0, 0x400, 0x800, 0xc00].map(|subpage| base + page * 0x1000 + subpage);
    if program.random.one_in(3) {
        // Break before make: no fault of the empty entry is kept.
        store(program, entry, 0);
        invalidate(program, &subpages);
        program.accesses();
        store(program, entry, descriptor);
        program.words.push(DSB);
    } else {
        store(program, entry, descriptor);
        invalidate(program, &subpages);
    }
}

fn change_tiny_page(program: &mut Program) {
    let number = program.random.below(4 * PAGES);
    let descriptor = tiny_descriptor(&mut program.random, number);
    store(program, FINE_TABLE + number * 4, descriptor);
    invalidate(program, &[TINY + number * 0x400]);
}

fn change_large_page(program: &mut Program) {
    let descriptor = DATA_PAGES | permissions(&mut program.random) | 1;
    let descriptor = program.random.pick(&[0, descriptor, descriptor]);
    for entry in 0..16 {
        store(program, COARSE_TABLES + 0x1400 + entry * 4, descriptor);
    }
    invalidate(
        program,
        &[0, 0x4000, 0x8000, 0xc000].map(|subpage| LARGE + subpage),
    );
}

/// Maps the section in another way for a while: not at all, with other
/// permissions or with pages.
fn change_section(program: &mut Program) {
    let coarse = COARSE_TABLES + 0x1000 | 3 << 5 | 0x11;
    let other = section_descriptor(&mut program.random);
    let descriptors = [program.random.pick(&[0, coarse, other]), other];
    for (index, descriptor) in descriptors.into_iter().enumerate() {
        store(program, TABLE + (SECTION >> 20) * 4, descriptor);
        if index == 1 && descriptors[0] == coarse {
            program.words.extend([DSB, mcr(0, 8, 7, 0)]);
        } else {
            // Any address in the section names its entry.
            let page = program.random.below(0x100) * 0x1000;
            invalidate(program, &[SECTION + page]);
        }
        program.accesses();
    }
}

fn change_process(program: &mut Program) {
    let process = program.random.below(PROCESSES);
    program.set(0, process << 25);
    program.words.push(mcr(0, 13, 0, 0));
}

fn change_domains(program: &mut Program) {
    let dacr = dacr(&mut program.random);
    program.set(0, dacr);
    program.words.push(mcr(0, 3, 0, 0));
}

/// Changes the S or the R bit of the control register, which decide about
/// pages with the permissions 0.
fn change_protection(program: &mut Program) {
    let bit = program.random.pick(&[0x0c01, 0x0c02]);
    program.words.extend([
        0xee11_0f10,       // mrc p15, 0, r0, c1, c0, 0
        0xe220_0000 | bit, // eor r0, r0, #0x100 or #0x200
        mcr(0, 1, 0, 0),
        mcr(0, 8, 7, 0),
    ]);
}

fn change_code(program: &mut Program) {
    let page = FUNCTION_PAGES + program.random.below(PAGES) * 0x1000;
    let (offset, word) = change_of_function(&mut program.random);
    store(program, page + offset, word);
    if program.random.one_in(2) {
        program.words.extend([DSB, ICIALLU]);
    }
}

fn operation(program: &mut Program) {
    match program.random.below(20) {
        0..=2 => program.accesses(),
        3 | 4 => program.other_mode(),
        5..=8 => change_page(program),
        9 => change_section(program),
        10..=12 => change_process(program),
        13 => change_domains(program),
        14 => change_code(program),
        15 | 16 => change_tiny_page(program),
        17 if program.random.one_in(2) => change_large_page(program),
        18 => change_protection(program),
        _ => program.call(),
    }
}

/// Two boards with `program`, its functions and its page tables.
fn machine(program: &mut Program) -> Pair<Arm926BoardVcpu> {
    let mut pair = Pair::new(0, RAM_SIZE, |memory| {
        Arm926BoardVcpu::new(0, Arm32BoardKind::VersatilePb, memory, false)
    });
    let random = &mut program.random;
    assert!(program.words.len() <= PROGRAM_WORDS);
    pair.store_words(0, &HANDLERS);
    pair.store_words(PROGRAM, &program.words);
    for page in 0..PAGES {
        pair.store_words(FUNCTION_PAGES + page * 0x1000, &function_page(page));
        let data: Vec<u32> = (0..0x400).map(|word| (page + 1) << 16 | word).collect();
        pair.store_words(DATA_PAGES + page * 0x1000, &data);
    }
    let coarse = |number: u32, domain: u32| COARSE_TABLES + number * 0x400 | domain << 5 | 0x11;
    let mut sections = vec![
        (KERNEL, 2 << 10 | 0x12),
        (DEVICES, DEVICES | 2 << 10 | 0x12),
        (NOWHERE, 0x3000_0000 | 3 << 10 | 0x12),
        (SHARED, coarse(PROCESSES, 2)),
        (TINY, FINE_TABLE | 3 << 5 | 0x13),
        (SECTION, section_descriptor(random)),
        (LARGE, coarse(5, 3)),
        (VECTORS, coarse(6, 0)),
    ];
    for process in 0..PROCESSES {
        sections.push((modified(PRIVATE, process), coarse(process, 1)));
    }
    for (address, descriptor) in sections {
        pair.store_words(TABLE + (address >> 20) * 4, &[descriptor]);
    }
    for table in 0..=PROCESSES {
        for page in (0..PAGES).chain(FIRST_CODE_PAGE..FIRST_CODE_PAGE + MAPPED_CODE_PAGES) {
            let descriptor = page_descriptor(random, page);
            pair.store_words(COARSE_TABLES + table * 0x400 + page * 4, &[descriptor]);
        }
    }
    for number in 0..4 * PAGES {
        let descriptor = tiny_descriptor(random, number);
        pair.store_words(FINE_TABLE + number * 4, &[descriptor]);
    }
    // Pages that replace the section, with the same addresses.
    let pages: Vec<u32> = (0..PAGES)
        .map(|page| DATA_PAGES + page * 0x1000 | permissions(random) | 2)
        .collect();
    pair.store_words(COARSE_TABLES + 0x1000 + (DATA_PAGES >> 12) * 4, &pages);
    let large = DATA_PAGES | permissions(random) | 1;
    pair.store_words(COARSE_TABLES + 0x1400, &[large; 16]);
    pair.store_words(COARSE_TABLES + 0x1800 + 0xf0 * 4, &[0xaa2]);
    let dacr = dacr(random);
    let period = 1 + random.below(0x1_0000);
    pair.each(|board| {
        board.sync_bridge_from_cpu();
        board.bridge.write_word(TIMER, period).unwrap();
        // Periodic, with 32 bits.
        board.bridge.write_word(TIMER + 8, 0xc2).unwrap();
        let cpu = &mut board.cpu;
        cpu.regs[15] = KERNEL | PROGRAM;
        for (register, value) in (4..8).zip(0x1111_1111u32..) {
            cpu.regs[register] = value << register;
        }
        // Accesses fault until the mode has pointers of its own.
        cpu.regs[8..12].fill(UNMAPPED);
        cpu.regs_fiq = [UNMAPPED; 7];
        cpu.cp15.ttbr0 = u64::from(TABLE);
        cpu.cp15.dacr = dacr;
        // The MMU and the high vectors.
        cpu.cp15.sctlr = Sctlr::from_bits(cpu.cp15.sctlr.bits() | 1 << 13 | 1);
    });
    pair
}

#[test]
fn random_kernels_match_the_interpreter() {
    let (mut random, programs) = settings(SEED, PROGRAMS);
    let (mut native, mut total) = (0, 0);
    for number in 0..programs {
        let random = random.fork();
        println!("program {number}, seed {:#x}", random.0);
        let mut program = Program {
            words: Vec::new(),
            random,
            is_v6: false,
            data_page,
            function_page: mapped_function_page,
            device,
            special: &SPECIAL,
        };
        program.fill(operation);
        let mut pair = machine(&mut program);
        for _ in 0..30 {
            let budget = budget(&mut program.random);
            // Each exception ends a run.
            pair.run_total(budget, budget);
        }
        native += pair.native_instructions();
        total += pair.native.insn_count;
        pair.assert_no_callouts();
    }
    println!("{native} of {total} instructions ran natively");
    assert!(native * 2 > total);
}
