//! Generated kernel programs that change translations, permissions, alignment
//! checking and the address space between accesses, compared with the
//! interpreter.
//!
//! Native code keeps translations and facts about the CPU for as long as nothing
//! changes them. Each program changes them in a loop, with the invalidations and
//! barriers that the architecture asks for, so that both sides must see every
//! change at the same instruction. The handler of an exception skips the
//! instruction that it returns to. Some programs run at EL0, where only their
//! handler can make the changes. A timer interrupts most of them.

use super::encodings::{Side, difference};
use super::*;
use crate::aarch64::jit::tests::walker::Random;

/// Programs per run, unless `RAX_A64_JIT_PROGRAMS` is set.
const PROGRAMS: u64 = 400;
/// Calls of the dispatcher for one program.
const CALLS: usize = 80;

/// Where EL1 sees the level 3 table.
const TABLES: u64 = UNMAPPED;
/// Roots of the tables of two address spaces with the ASIDs 1 and 2. The second
/// one maps `OTHER_DATA` and `USER_READ_ONLY` to other pages.
const FIRST_TABLES: u64 = 0x1_0000;
const SECOND_TABLES: u64 = 0x6_0000;
const ASID: u32 = 48;
/// The first tables are also those of the upper half.
const UPPER_HALF: u64 = 0xffff_0000_0000_0000;

/// Unchanged by the programs: TCR_EL1 without and with TBI0, SCTLR_EL1 without
/// and with alignment checking, TTBR0_EL1 of both address spaces, the descriptor
/// of `OTHER_DATA` in the first one, four values for it, and its ASID and page
/// number for TLBI.
const TCR_VALUES: [u32; 2] = [10, 11];
const SCTLR_VALUES: [u32; 2] = [16, 17];
const TTBR_VALUES: [u32; 2] = [18, 19];
const DESCRIPTOR: u32 = 20;
const DESCRIPTORS: [u32; 4] = [21, 22, 23, 24];
const PAGE_NUMBER: u32 = 25;
const COUNTER: u32 = 26;
const BASES: std::ops::RangeInclusive<u32> = 27..=30;
/// The handler of the timer counts interrupts in the first register and adds the
/// second one to the time for the next deadline.
const INTERRUPTS: u8 = 12;
const INTERVAL: u8 = 13;

/// Offsets of the handlers of synchronous exceptions and of interrupts: from EL1
/// with `SP_EL0`, from EL1 with `SP_EL1` and from EL0.
const SYNCHRONOUS: [u64; 3] = [0x000, 0x200, 0x400];
const INTERRUPT: [u64; 3] = [0x080, 0x280, 0x480];

const TCR_TBI0: u64 = 1 << 37;

const DSB: u32 = 0xd503_3b9f;
const ISB: u32 = 0xd503_3fdf;

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| value.parse().unwrap())
}

/// A load or store of X0 to X7 or V0 to V7 through one of the bases.
pub(super) fn access(random: &mut Random) -> Vec<u32> {
    let register = random.below(8) as u32;
    let second = (register + 1 + random.below(7) as u32) % 8;
    let base = BASES.start() + random.below(4) as u32;
    let operands = base << 5 | register;
    let offset = (random.below(4) as u32) << 10;
    vec![match random.below(16) {
        0..=2 => 0xf940_0000 | offset | operands, // ldr register, [base, #offset * 8]
        3..=5 => 0xf900_0000 | offset | operands, // str register, [base, #offset * 8]
        6 => 0x3940_0000 | offset | operands,     // ldrb register, [base, #offset]
        7 => 0x7900_0000 | offset | operands,     // strh register, [base, #offset * 2]
        8 => 0xa941_0000 | second << 10 | operands, // ldp register, second, [base, #16]
        9 => 0xa901_0000 | second << 10 | operands, // stp register, second, [base, #16]
        10 => 0x3dc0_0000 | offset | operands,    // ldr q, [base, #offset * 16]
        11 => 0x3d80_0000 | offset | operands,    // str q, [base, #offset * 16]
        12 => 0xf840_0800 | operands,             // ldtr register, [base]
        13 => 0xf800_0800 | operands,             // sttr register, [base]
        14 => 0xf820_0000 | second << 16 | operands, // ldadd second, register, [base]
        _ => {
            let mut words = vec![0xc85f_fc00 | operands]; // ldaxr register, [base]
            if random.below(2) == 0 {
                // An exception return clears the monitor.
                words.extend(observe(random));
            }
            words.extend([
                0xc800_fc00 | second << 16 | operands, // stlxr second, register, [base]
                0xd503_3f5f,                           // clrex
            ]);
            return words;
        }
    }]
}

/// Instructions that change how the CPU translates or checks addresses, whether
/// interrupts are taken, or which SP is in use.
fn change(random: &mut Random) -> Vec<u32> {
    match random.below(9) {
        0 | 1 => {
            let value = random.pick(&DESCRIPTORS);
            let invalidate = random.pick(&[
                0xd508_871f,               // tlbi vmalle1
                0xd508_831f,               // tlbi vmalle1is
                0xd508_8720 | PAGE_NUMBER, // tlbi vae1, page
                0xd508_8360 | PAGE_NUMBER, // tlbi vaae1is, page
                0xd508_87a0 | PAGE_NUMBER, // tlbi vale1, page
                0xd508_8740 | PAGE_NUMBER, // tlbi aside1, page
            ]);
            // str value, [descriptor]
            let store = 0xf900_0000 | DESCRIPTOR << 5 | value;
            vec![store, DSB, invalidate, DSB, ISB]
        }
        2 => vec![0xd518_2000 | random.pick(&TTBR_VALUES), ISB], // msr ttbr0_el1, value
        3 => vec![0xd518_1000 | random.pick(&SCTLR_VALUES), ISB], // msr sctlr_el1, value
        4 => vec![0xd518_2040 | random.pick(&TCR_VALUES), ISB],  // msr tcr_el1, value
        5 => vec![0xd500_409f | (random.below(2) as u32) << 8],  // msr pan, #0 or #1
        6 => vec![0xd500_40bf | (random.below(2) as u32) << 8],  // msr spsel, #0 or #1
        7 => vec![random.pick(&[0xd503_42df, 0xd503_42ff])],     // msr daifset or daifclr, #2
        _ => vec![0xd51b_4220 | random.pick(&[0, 1, 2, 31])],    // msr daif, register
    }
}

/// An instruction that reads what depends on the time or on earlier exceptions.
fn observe(random: &mut Random) -> Vec<u32> {
    let register = random.below(8) as u32;
    let base = BASES.start() + random.below(4) as u32;
    match random.below(10) {
        0 | 1 => vec![0xd53b_e040 | register], // mrs register, cntvct_el0
        2 => vec![0xd538_5200 | register],     // mrs register, esr_el1
        3 => vec![0xd538_6000 | register],     // mrs register, far_el1
        4 | 5 => vec![0xd400_0001],            // svc #0
        6 => vec![0xd53b_4220 | register],     // mrs register, daif
        7 => vec![0xd538_4000 | register],     // mrs register, spsr_el1
        8 => vec![0x9100_03e0 | register],     // mov register, sp
        // at s1e1w, base; isb; mrs register, par_el1
        _ => vec![0xd508_7820 | base, ISB, 0xd538_7400 | register],
    }
}

fn program(random: &mut Random) -> Vec<u32> {
    let length = 4 + random.below(24) as usize;
    let mut words = Vec::new();
    while words.len() < length {
        match random.below(16) {
            0..=7 => words.extend(access(random)),
            8 | 9 => words.extend(change(random)),
            10 | 11 => words.extend(observe(random)),
            12 => {
                let distance = 2 + random.below(4) as u32;
                words.push(0x5400_0000 | distance << 5 | random.below(16) as u32); // b.cond
            }
            13 => {
                let [d, n, m] = [8; 3].map(|limit| random.below(limit) as u32);
                words.push(0xeb00_0000 | m << 16 | n << 5 | d); // subs d, n, m
            }
            _ => {
                let register = random.below(8) as u32;
                let amount = (random.below(16) as u32) << 10;
                words.push(0x9100_0000 | amount | register << 5 | register); // add
            }
        }
    }
    // The branches skip at most four instructions.
    words.extend([NOP; 4]);
    words.push(0xd100_0400 | COUNTER << 5 | COUNTER); // sub x26, x26, #1
    let back = (words.len() as u32).wrapping_neg() & 0x7_ffff;
    words.push(0xb500_0000 | back << 5 | COUNTER); // cbnz x26, start
    words
}

/// Write the handlers of all exceptions that the programs cause.
fn write_handlers(memory: &mut dyn ArmMemory, random: &mut Random) {
    let skip = [
        0xd538_4029, // mrs x9, elr_el1
        0x9100_1129, // add x9, x9, #4
        0xd518_4029, // msr elr_el1, x9
        0xd69f_03e0, // eret
    ];
    let next_deadline = [
        0xd53b_e029, // mrs x9, cntpct_el0
        0x8b0d_0129, // add x9, x9, x13
        0xd51b_e249, // msr cntp_cval_el0, x9
        0x9100_058c, // add x12, x12, #1
        0xd69f_03e0, // eret
    ];
    let mut write = |offset: u64, words: &[u32]| {
        for (index, &word) in words.iter().enumerate() {
            let address = PHYSICAL + VECTORS + offset + 4 * index as u64;
            memory.write_u32(address, word).unwrap();
        }
    };
    for offset in SYNCHRONOUS {
        let mut handler = Vec::new();
        if random.below(2) == 0 {
            handler = change(random);
            // Interrupts would replace the state that the handler returns to.
            handler.retain(|&word| !changes_interrupts(word));
        }
        handler.extend(skip);
        write(offset, &handler);
    }
    for offset in INTERRUPT {
        write(offset, &next_deadline);
    }
}

/// Whether `word` is `MSR DAIF`, `MSR DAIFSet` or `MSR DAIFClr`.
fn changes_interrupts(word: u32) -> bool {
    word & !31 == 0xd51b_4220 || word & 0xffff_f0df == 0xd503_40df
}

/// Prepare the CPU for the program and return its address.
fn prepare(side: &mut Side, words: &[u32], seed: u64) -> u64 {
    let random = &mut Random(seed ^ 0x7ab1e);
    let half = random.pick(&[0, UPPER_HALF]);
    side.prepare(NOP, random.pick(&[0, 1, 1, 1]), seed);
    let cpu = &mut side.cpu;
    let memory = cpu.memory.as_mut();
    // What differs between the address spaces belongs to their ASIDs.
    let descriptors = [
        (PHYSICAL + OTHER_DATA) | PAGE | READ_WRITE | NOT_GLOBAL,
        (PHYSICAL + USER_DATA) | PAGE | READ_ONLY | NOT_GLOBAL,
        (PHYSICAL + STACK) | PAGE | KERNEL_READ_WRITE | NOT_GLOBAL,
        0,
    ];
    map_page(memory, TABLES, LEVEL3_TABLE | PAGE | KERNEL_READ_WRITE);
    map_page(memory, OTHER_DATA, descriptors[0]);
    let read_only = (PHYSICAL + USER_READ_ONLY) | PAGE | READ_ONLY | NOT_GLOBAL;
    map_page(memory, USER_READ_ONLY, read_only);
    let [level1, level2, level3] = [1, 2, 3].map(|level| SECOND_TABLES + 0x1000 * level);
    for (address, next) in [(SECOND_TABLES, level1), (level1, level2), (level2, level3)] {
        memory.write_u64(address, next | 0b11).unwrap();
    }
    for entry in (0..0x1000).step_by(8) {
        let descriptor = memory.read_u64(LEVEL3_TABLE + entry).unwrap();
        memory.write_u64(level3 + entry, descriptor).unwrap();
    }
    for (page, target) in [(OTHER_DATA, USER_DATA), (USER_READ_ONLY, OTHER_DATA)] {
        let descriptor = (PHYSICAL + target) | PAGE | READ_WRITE | NOT_GLOBAL;
        memory
            .write_u64(level3 + (page >> 12) * 8, descriptor)
            .unwrap();
    }
    for (index, word) in words.iter().chain([&UDF]).enumerate() {
        let address = PHYSICAL + CODE + 4 * index as u64;
        memory.write_u32(address, *word).unwrap();
    }
    write_handlers(memory, random);

    let sctlr = Setup::at(1).sctlr;
    let registers = &mut cpu.sysregs.el1;
    [registers.esr, registers.far, registers.elr, registers.spsr] = [0; 4];
    registers.sctlr = sctlr;
    registers.tcr &= !TCR_TBI0;
    let tcr = registers.tcr;
    let tables = [1 << ASID | FIRST_TABLES, 2 << ASID | SECOND_TABLES];
    registers.ttbr0 = tables[0];
    registers.ttbr1 = FIRST_TABLES;
    registers.vbar = half | VECTORS;
    cpu.sysregs.cntpct_el0 = 0;
    cpu.sysregs.cntvct_el0 = 0;
    // The timer interrupts the CPU without an interrupt controller.
    cpu.gic = None;
    cpu.sysregs.cntp_ctl_el0 = random.pick(&[0, 1, 1, 1]);
    cpu.sysregs.cntp_cval_el0 = random.below(300) * AArch64Cpu::TIMER_TICKS_PER_INSN;
    cpu.daif = random.pick(&[0, 0, 0xf]);
    cpu.sp_el = [STACK + 0x400, STACK + 0x800, 0, 0];
    cpu.pan = false;
    cpu.update_mmu_config();
    cpu.fpcr = 0;
    for (register, value) in TCR_VALUES.into_iter().zip([tcr, tcr | TCR_TBI0]) {
        cpu.set_x(register as u8, value);
    }
    for (register, value) in SCTLR_VALUES.into_iter().zip([sctlr, sctlr | 1 << 1]) {
        cpu.set_x(register as u8, value);
    }
    for (register, value) in TTBR_VALUES.into_iter().zip(tables) {
        cpu.set_x(register as u8, value);
    }
    for (register, value) in DESCRIPTORS.into_iter().zip(descriptors) {
        cpu.set_x(register as u8, value);
    }
    cpu.set_x(DESCRIPTOR as u8, TABLES + (OTHER_DATA >> 12) * 8);
    cpu.set_x(PAGE_NUMBER as u8, 1 << ASID | OTHER_DATA >> 12);
    cpu.set_x(COUNTER as u8, 2 + random.below(10));
    cpu.set_x(INTERRUPTS, 0);
    // The handler needs five instructions.
    let interval = 6 + random.below(200);
    cpu.set_x(INTERVAL, interval * AArch64Cpu::TIMER_TICKS_PER_INSN);
    for base in BASES {
        let page = random.pick(&[
            OTHER_DATA,
            OTHER_DATA,
            USER_DATA,
            KERNEL_DATA,
            UPPER_HALF | KERNEL_DATA,
            USER_READ_ONLY,
            STACK,
        ]);
        let offset = match random.below(4) {
            0 => random.below(0x1000),
            1 => 0xfc0 + random.below(0x40),
            _ => 16 * random.below(0x100),
        };
        let tag = random.pick(&[0, 0, 0, 0x5a << 56]);
        cpu.set_x(base as u8, tag | page + offset);
    }
    cpu.set_pc(half | CODE);
    cpu.clear_jit_cache();
    half | CODE
}

/// Run the program on both sides. Returns the number of attempted instructions
/// and what differs.
fn compare_programs(sides: &mut [Side; 2], words: &[u32], seed: u64) -> (u64, Option<String>) {
    let [native, direct] = sides;
    let code = prepare(native, words, seed);
    assert_eq!(prepare(direct, words, seed), code);
    let random = &mut Random(seed ^ 0xca11);
    let end = code + 4 * words.len() as u64;
    let mut executed = 0;
    for call in 0..CALLS {
        let start = native.cpu.get_pc();
        if start == end {
            break;
        }
        let budget = random.pick(&[1, 2, 5, 17, 64, 300, 1000]);
        compile_here(&mut native.cpu);
        native.cpu.jit.next_entry = NextEntry::At(start);
        let (outcome, attempts) = native.cpu.step_system_accelerated(budget);
        outcome.unwrap();
        for _ in 0..attempts {
            direct.cpu.step_system().unwrap();
        }
        executed += attempts;
        let clocks = |side: &Side| (side.cpu.sysregs.cntpct_el0, side.cpu.sysregs.cntvct_el0);
        let found = difference(native, direct).or_else(|| {
            let [native, direct] = [clocks(native), clocks(direct)];
            (native != direct).then(|| format!("counters {native:?} instead of {direct:?}"))
        });
        if let Some(found) = found {
            let context = format!(
                "call {call} at {start:#x} with a budget of {budget}, \
                 {attempts} instructions: {found}"
            );
            return (executed, Some(context));
        }
    }
    (executed, None)
}

/// Replace the instructions that `failure` does not need. If the program only
/// fails after the ones before it, it stays as it is.
fn reduce(sides: &mut [Side; 2], words: &[u32], seed: u64, failure: String) -> (Vec<u32>, String) {
    let mut words = words.to_vec();
    let Some(mut failure) = compare_programs(sides, &words, seed).1 else {
        return (words, format!("only after other programs, {failure}"));
    };
    let mut changed = true;
    while changed {
        changed = false;
        for index in 0..words.len() - 2 {
            if words[index] == NOP {
                continue;
            }
            let word = std::mem::replace(&mut words[index], NOP);
            match compare_programs(sides, &words, seed).1 {
                Some(smaller) => {
                    failure = smaller;
                    changed = true;
                }
                None => words[index] = word,
            }
        }
    }
    (words, failure)
}

#[test]
fn kernel_programs_match_the_interpreter() {
    let programs = setting("RAX_A64_JIT_PROGRAMS", PROGRAMS);
    let first = setting("RAX_A64_JIT_SWEEP_SEED", 0);
    let setup = Setup {
        features: AArch64Config::v9_0().features,
        ..Setup::at(1)
    };
    let new_sides = || {
        [true, false].map(|jit| {
            let mut side = Side::new(setup, jit);
            side.permit_vectors();
            side
        })
    };
    let mut sides = new_sides();
    let mut executed = 0;
    let mut interrupts = 0;
    let mut level_changes = 0;
    let mut failures = Vec::new();
    for seed in first..first + programs {
        let words = program(&mut Random(seed));
        let level_changes_before = sides[0].cpu.jit_native_level_changes();
        let (attempts, failure) = compare_programs(&mut sides, &words, seed);
        executed += attempts;
        interrupts += sides[1].cpu.get_x(INTERRUPTS);
        level_changes += sides[0].cpu.jit_native_level_changes() - level_changes_before;
        if let Some(failure) = failure {
            let (words, failure) = reduce(&mut sides, &words, seed, failure);
            failures.push(format!("seed {seed}: {words:#010x?}: {failure}"));
            sides = new_sides();
        }
        if failures.len() == 10 {
            break;
        }
    }
    let native = native_instructions(&sides[0].cpu);
    println!(
        "{executed} instructions of {programs} programs, {native} in native code, \
         {interrupts} interrupts, {level_changes} level changes in native code"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(native > 40 * programs, "only {native} native instructions");
    assert!(interrupts > programs / 2, "only {interrupts} interrupts");
    assert!(
        level_changes > programs,
        "only {level_changes} level changes in native code"
    );
}
