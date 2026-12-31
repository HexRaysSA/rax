//! Random kernels with address spaces, domains and global mappings for the
//! boards with an ARMv6 CPU, compared with the interpreter.

use rax_isa_arm::aarch32::system::cp15::Sctlr;

use super::native::NativeBoard;
use super::native_pair::Pair;
use super::random_kernel::{
    DSB, ICIALLU, PAGES, Program, Random, STORE, budget, change_of_function, function_page, mcr,
    settings,
};
use super::s3c64xx::S3C_RAM_BASE;

/// Physical address of the RAM. The S5L8900 can have memory there, too.
pub(super) const RAM_BASE: u32 = S3C_RAM_BASE;
pub(super) const RAM_SIZE: usize = 0x2_4000;

// Parts of the RAM, which the kernel sees at their physical addresses.
const PROGRAM: u32 = RAM_BASE + 0x1000;
const PROGRAM_WORDS: usize = 0xc00;
/// The first-level tables of two processes.
const TABLES: [u32; 2] = [RAM_BASE + 0x4000, RAM_BASE + 0x8000];
/// Second-level tables: one for each process, one that they share, and one
/// for [`SECTION`].
const PAGE_TABLES: u32 = RAM_BASE + 0xc000;
const DATA_PAGES: u32 = RAM_BASE + 0x1_0000;
const FUNCTION_PAGES: u32 = RAM_BASE + 0x1_a000;
/// The end of the stack for interrupts, in a page that nothing else uses.
const IRQ_STACK: u32 = RAM_BASE + 0xf000;

// Virtual addresses. PRIVATE and SHARED hold the data pages and then the code.
pub(super) const IRQ_VECTOR: u32 = 0x18;
const PRIVATE: u32 = 0x0010_0000;
const SHARED: u32 = 0x0120_0000;
const SECTION: u32 = 0x0200_0000;
const SUPERSECTION: u32 = 0x0300_0000;
const UNMAPPED: u32 = 0x0400_0000;
/// A section behind the end of the RAM.
pub(super) const NOWHERE: u32 = 0x0500_0000;
/// Added to [`PRIVATE`] and [`SHARED`], the address of the same pages in the
/// half of the address space that TTBR1 translates if TTBCR.N is 1.
const HIGH: u32 = 0x8000_0000;
/// The first page with code in [`PRIVATE`] and [`SHARED`].
const FIRST_CODE_PAGE: u32 = 10;
/// Pages with code in each of them.
const MAPPED_CODE_PAGES: u32 = 4;

// Domains of the kernel, the private pages, the shared pages, the section and
// the supersection.
const DOMAINS: u32 = 5;
const NOT_GLOBAL_PAGE: u32 = 1 << 11;
const NOT_GLOBAL_SECTION: u32 = 1 << 17;

/// The CONTEXTIDR and the process of each address space.
const SPACES: [(u32, usize); 3] = [(0x101, 0), (0x202, 1), (0x303, 0)];

/// `mcr p15, 0, r0, c7, c5, 4`.
const ISB: u32 = 0xee07_0f95;
const CPSIE_I: u32 = 0xf108_0080;
const CPSID_I: u32 = 0xf10c_0080;

/// Instructions for coprocessors that the boards have, some of which are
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
    0xee1d_1f70, // mrc p15, 0, r1, c13, c0, 3
    0xee0d_4f50, // mcr p15, 0, r4, c13, c0, 2
];

/// The devices that a kernel uses.
pub(super) struct Devices {
    /// Sections with devices, which have the same virtual addresses.
    pub(super) sections: &'static [u32],
    /// Returns an address for [`Program::device`].
    pub(super) register: fn(&mut Random, bool) -> u32,
}

/// The access of the kernel domain is never taken away.
fn dacr(random: &mut Random) -> u32 {
    let kernel = random.pick(&[1, 1, 3]);
    (1..DOMAINS).fold(kernel, |dacr, domain| {
        dacr | random.pick(&[1, 1, 1, 3, 0]) << (2 * domain)
    })
}

/// A descriptor for `PRIVATE` or `SHARED` page `page` of the kind that
/// belongs there.
fn page_descriptor(random: &mut Random, page: u32, is_private: bool) -> u32 {
    if random.one_in(5) {
        return 0;
    }
    let first = if page < PAGES {
        DATA_PAGES
    } else {
        FUNCTION_PAGES
    };
    let physical = first + random.below(PAGES) * 0x1000;
    let access = random.pick(&[1, 2, 3, 3, 3]) << 4 | random.pick(&[0, 0, 0, 1]) << 9;
    let global = if is_private { NOT_GLOBAL_PAGE } else { 0 };
    physical | access | global | 2
}

fn section_descriptor(random: &mut Random) -> u32 {
    let access = random.pick(&[1, 2, 3, 3]) << 10;
    let global = random.pick(&[0, NOT_GLOBAL_SECTION]);
    RAM_BASE | access | global | 3 << 5 | 2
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
    let base = match random.below(12) {
        0..=3 => PRIVATE | alias(random),
        4..=6 => SHARED | alias(random),
        7 | 8 => SECTION | 0x1_0000,
        9 => SUPERSECTION | 0x1_0000,
        10 => DATA_PAGES,
        _ => UNMAPPED,
    };
    base + random.below(PAGES) * 0x1000
}

fn mapped_function_page(random: &mut Random) -> u32 {
    let page = FIRST_CODE_PAGE + random.below(MAPPED_CODE_PAGES);
    (random.pick(&[PRIVATE, SHARED]) | alias(random)) + page * 0x1000
}

fn alias(random: &mut Random) -> u32 {
    random.pick(&[0, 0, HIGH])
}

/// The address spaces that a changed mapping belongs to.
#[derive(Clone, Copy)]
enum Extent {
    /// All of them, with one TLB entry.
    Global,
    Process(usize),
    Every,
}

/// Ends the translations of `address`.
fn invalidate(program: &mut Program, address: u32, extent: Extent) {
    program.words.push(DSB);
    let asids: Vec<u32> = SPACES
        .into_iter()
        .filter(|(_, owner)| !matches!(extent, Extent::Process(process) if process != *owner))
        .map(|(context, _)| context & 0xff)
        .collect();
    // The unified TLB, or the data and the instruction TLB.
    let units: &[u32] = program.random.pick(&[&[7], &[5, 6]]);
    let is_global = matches!(extent, Extent::Global);
    match program.random.below(8) {
        0 => program.words.push(mcr(0, 8, 7, 0)),
        1 if !is_global => {
            for asid in asids {
                program.set(1, asid);
                program.words.push(mcr(1, 8, 7, 2));
            }
        }
        _ => {
            let count = if is_global { 1 } else { asids.len() };
            for asid in &asids[..count] {
                program.set(1, address & !0xfff | asid);
                for unit in units {
                    program.words.push(mcr(1, 8, *unit, 1));
                }
            }
        }
    }
    program.words.push(ISB);
}

fn change_page(program: &mut Program) {
    let page = mapped_page(&mut program.random);
    let tables = [(0, PRIVATE), (1, PRIVATE), (2, SHARED), (2, SHARED)];
    let (table, base) = program.random.pick(&tables);
    let is_private = base == PRIVATE;
    let descriptor = page_descriptor(&mut program.random, page, is_private);
    let address = base + page * 0x1000;
    // Every process can have found the alias in TTBR1.
    let extents = if is_private {
        [Extent::Process(table as usize), Extent::Every]
    } else {
        [Extent::Global; 2]
    };
    let end_translations = |program: &mut Program| {
        invalidate(program, address, extents[0]);
        invalidate(program, address | HIGH, extents[1]);
    };
    let entry = PAGE_TABLES + table * 0x400 + page * 4;
    program.set(0, entry);
    if program.random.one_in(3) {
        // Break before make: no fault of the empty entry is kept.
        program.set(1, 0);
        program.words.push(STORE);
        end_translations(program);
        program.accesses();
        program.set(0, entry);
        program.set(1, descriptor);
        program.words.extend([STORE, DSB, ISB]);
    } else {
        program.set(1, descriptor);
        program.words.push(STORE);
        end_translations(program);
    }
}

/// Maps the section in another way for a while: not at all, with other
/// permissions or with pages.
fn change_section(program: &mut Program) {
    let coarse = PAGE_TABLES + 3 * 0x400 | 3 << 5 | 1;
    let other = section_descriptor(&mut program.random);
    let descriptors = [program.random.pick(&[0, coarse, other]), other];
    for (index, descriptor) in descriptors.into_iter().enumerate() {
        program.set(1, descriptor);
        for table in TABLES {
            program.set(0, table + (SECTION >> 20) * 4);
            program.words.push(STORE);
        }
        if index == 1 && descriptors[0] == coarse {
            program.words.extend([DSB, mcr(0, 8, 7, 0), ISB]);
        } else {
            // Any address in the section names its entry.
            let page = program.random.below(0x100) * 0x1000;
            invalidate(program, SECTION + page, Extent::Every);
        }
        program.accesses();
    }
}

fn change_space(program: &mut Program) {
    let (context, process) = program.random.pick(&SPACES);
    program.set(0, context);
    program.set(1, TABLES[process]);
    program
        .words
        .extend([mcr(0, 13, 0, 1), mcr(1, 2, 0, 0), ISB]);
}

fn change_domains(program: &mut Program) {
    let dacr = dacr(&mut program.random);
    program.set(0, dacr);
    program.words.extend([mcr(0, 3, 0, 0), ISB]);
}

fn change_code(program: &mut Program) {
    let page = FUNCTION_PAGES + program.random.below(PAGES) * 0x1000;
    let (offset, word) = change_of_function(&mut program.random);
    program.set(0, page + offset);
    program.set(1, word);
    program.words.push(STORE);
    if program.random.one_in(2) {
        program.words.extend([DSB, ICIALLU, ISB]);
    }
}

/// Accesses while the MMU is off, which find physical addresses. There is no
/// vector for an interrupt then.
fn turn_off(program: &mut Program) {
    let page = DATA_PAGES + program.random.below(PAGES) * 0x1000;
    program.set(8, page);
    program.words.extend([
        CPSID_I,
        0xee11_0f10, // mrc p15, 0, r0, c1, c0, 0
        0xe3c0_0001, // bic r0, r0, #1
        mcr(0, 1, 0, 0),
        ISB,
        0xe598_1000, // ldr r1, [r8]
        0xe081_4004, // add r4, r1, r4
        0xe588_4004, // str r4, [r8, #4]
        0xe380_0001, // orr r0, r0, #1
        mcr(0, 1, 0, 0),
        ISB,
    ]);
}

fn operation(program: &mut Program) {
    match program.random.below(16) {
        0..=2 => program.accesses(),
        3 | 4 => program.other_mode(),
        5..=8 => change_page(program),
        9 => change_section(program),
        10..=12 => change_space(program),
        13 => change_domains(program),
        14 => change_code(program),
        _ if program.random.one_in(4) => turn_off(program),
        _ => program.call(),
    }
    // A supervisor call masks the interrupts, too.
    if program.random.one_in(4) {
        let mask = program.random.pick(&[CPSIE_I, CPSIE_I, CPSID_I]);
        program.words.push(mask);
    }
}

/// Stores `program`, its functions and its page tables in the RAM of both
/// boards, and lets them start with it. `devices` are mapped sections.
fn install<B: NativeBoard>(pair: &mut Pair<B>, program: &mut Program, devices: &[u32]) {
    let random = &mut program.random;
    assert!(program.words.len() <= PROGRAM_WORDS);
    pair.store_words(PROGRAM, &program.words);
    for page in 0..PAGES {
        pair.store_words(FUNCTION_PAGES + page * 0x1000, &function_page(page));
        let data: Vec<u32> = (0..0x400).map(|word| (page + 1) << 16 | word).collect();
        pair.store_words(DATA_PAGES + page * 0x1000, &data);
    }
    let section = section_descriptor(random);
    let privileged = 2 << 10;
    for (table, number) in TABLES.into_iter().zip(0..) {
        let entry = |address: u32| table + (address >> 20) * 4;
        let kernel = RAM_BASE | privileged | 2;
        pair.store_words(entry(0), &[kernel]);
        pair.store_words(entry(RAM_BASE), &[kernel]);
        for &device in devices {
            pair.store_words(entry(device), &[device | privileged | 2]);
        }
        let nowhere = RAM_BASE + 0x0100_0000;
        pair.store_words(entry(NOWHERE), &[nowhere | 3 << 10 | 2]);
        let private = PAGE_TABLES + number * 0x400;
        for half in [0, HIGH] {
            pair.store_words(entry(half | PRIVATE), &[private | 1 << 5 | 1]);
            pair.store_words(entry(half | SHARED), &[PAGE_TABLES + 0x800 | 2 << 5 | 1]);
        }
        pair.store_words(entry(SECTION), &[section]);
        let supersection = RAM_BASE | 1 << 18 | 3 << 10 | 2;
        pair.store_words(entry(SUPERSECTION), &[supersection; 16]);
    }
    for table in 0..3 {
        for page in (0..PAGES).chain(FIRST_CODE_PAGE..FIRST_CODE_PAGE + MAPPED_CODE_PAGES) {
            let descriptor = page_descriptor(random, page, table < 2);
            pair.store_words(PAGE_TABLES + table * 0x400 + page * 4, &[descriptor]);
        }
    }
    // Pages that replace the section, with the same addresses.
    let pages: Vec<u32> = (0x10..0x18)
        .map(|page| {
            let global = random.pick(&[0, NOT_GLOBAL_PAGE]);
            RAM_BASE + page * 0x1000 | 3 << 4 | global | 2
        })
        .collect();
    pair.store_words(PAGE_TABLES + 0xc00 + 0x10 * 4, &pages);
    let dacr = dacr(random);
    let table_size = random.below(2);
    let high_table = random.pick(&TABLES);
    pair.each(|board| {
        let cpu = board.cpu();
        cpu.cpsr.i = false;
        cpu.regs[15] = PROGRAM;
        for (register, value) in (4..8).zip(0x1111_1111u32..) {
            cpu.regs[register] = value << register;
        }
        // Accesses fault until the mode has pointers of its own.
        cpu.regs[8..12].fill(UNMAPPED);
        cpu.regs_fiq = [UNMAPPED; 7];
        cpu.regs_irq[0] = IRQ_STACK;
        cpu.cp15.ttbr0 = u64::from(TABLES[0]);
        cpu.cp15.ttbr1 = u64::from(high_table);
        cpu.cp15.ttbcr = table_size;
        cpu.cp15.contextidr = SPACES[0].0;
        cpu.cp15.dacr = dacr;
        cpu.cp15.sctlr = Sctlr::from_bits(cpu.cp15.sctlr.bits() | 1);
    });
}

/// What a device does between two runs: it stores to a data page or to a
/// function.
fn store_as_a_device<B: NativeBoard>(pair: &Pair<B>, random: &mut Random) {
    let page = random.below(PAGES) * 0x1000;
    if random.one_in(2) {
        let word = random.below(0x100);
        pair.store_words(DATA_PAGES + page + word * 4, &[word]);
    } else {
        let (offset, word) = change_of_function(random);
        pair.store_words(FUNCTION_PAGES + page + offset, &[word]);
    }
}

/// Runs `programs` random kernels on the boards that `build` returns, unless
/// [`settings`] has another number. The boards have [`RAM_SIZE`] bytes of RAM
/// at [`RAM_BASE`] with the handlers of all exceptions at its start, and a
/// timer that interrupts them. The handler of the interrupt can use
/// [`IRQ_STACK`].
pub(super) fn check_kernels<B: NativeBoard>(
    seed: u64,
    programs: u32,
    devices: Devices,
    build: impl Fn(&mut Random) -> Pair<B>,
) {
    let (mut random, programs) = settings(seed, programs);
    let (mut native, mut total) = (0, 0);
    let mut interrupts = 0;
    for number in 0..programs {
        let random = random.fork();
        println!("program {number}, seed {:#x}", random.0);
        let mut program = Program {
            words: Vec::new(),
            random,
            is_v6: true,
            data_page,
            function_page: mapped_function_page,
            device: devices.register,
            special: &SPECIAL,
        };
        program.fill(operation);
        let mut pair = build(&mut program.random);
        install(&mut pair, &mut program, devices.sections);
        let random = &mut program.random;
        for _ in 0..30 {
            // Each exception ends a run.
            let mut remaining = budget(random);
            while remaining != 0 {
                remaining -= pair.run(remaining).0;
                interrupts += u32::from(pair.native.cpu().regs[15] == IRQ_VECTOR);
            }
            if random.one_in(4) {
                store_as_a_device(&pair, random);
            }
        }
        native += pair.native_instructions();
        total += pair.native.instruction_count();
        pair.assert_no_callouts();
    }
    println!("{native} of {total} instructions ran natively, {interrupts} interrupts");
    assert!(native * 2 > total);
    assert!(interrupts > 10 * programs);
}
