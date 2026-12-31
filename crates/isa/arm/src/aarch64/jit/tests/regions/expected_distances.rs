//! Scattered loads that decide a branch and expect their host address.

use rax_smir::abi::aarch64::Aarch64GuestRegs;

use super::programs::{BASES, compare_programs_with};
use super::scattered_accesses::{ROUNDS, accesses, changes_left, known, region, regions};
use super::*;
use crate::aarch64::jit::compile::MultiBlockRegion;
use crate::aarch64::jit::tests::walker::Random;

/// A loop over values that are in two pages by turns. A branch depends on each.
const SEARCH: [u32; 6] = [
    0xf940_0025, // ldr x5, [x1]
    0x3600_0045, // tbz x5, #0, .+8
    ADD_X0_1,
    0xd272_0021, // eor x1, x1, #0x4000
    0xf100_0463, // subs x3, x3, #1
    0x54ff_ff61, // b.ne .-20
];
/// Exchanges `USER_DATA` and `OTHER_DATA`.
const PAGES: u64 = 0x4000;

/// Map `page` to the frame of `other`, which has another distance to the host
/// memory.
fn move_page(cpu: &mut AArch64Cpu, page: u64, other: u64) {
    let descriptor = (PHYSICAL + other) | PAGE | READ_WRITE;
    map_page(cpu.memory.as_mut(), page, descriptor);
}

/// The words of the native code from its entry to the end of the mapping.
fn host_code(region: &MultiBlockRegion) -> Vec<u32> {
    let (base, bytes) = region.exec.mapping_bounds();
    // SAFETY: the mapping belongs to the region and is readable.
    let code = unsafe { std::slice::from_raw_parts(base, bytes) };
    code[region.entry_offset..]
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

/// Whether native code loads an expected distance.
fn expects_distances(region: &MultiBlockRegion) -> bool {
    let first = Aarch64GuestRegs::DISTANCES_OFFSET as u32 / 8;
    let slots = first..first + Aarch64GuestRegs::DISTANCES as u32;
    host_code(region)
        .iter()
        // ldr x<t>, [x28, #offset]
        .any(|word| word & 0xffc0_03e0 == 0xf940_0380 && slots.contains(&(word >> 10 & 0xfff)))
}

/// Runs `rounds` rounds of [`SEARCH`] and checks what it finds.
#[track_caller]
fn run(cpu: &mut AArch64Cpu, rounds: u64) {
    let stop = CODE + 4 * SEARCH.len() as u64;
    for (page, value) in [(USER_DATA, 1), (OTHER_DATA, 2), (STACK, 2)] {
        cpu.memory.write_u64(PHYSICAL + page, value).unwrap();
    }
    cpu.set_pc(CODE);
    cpu.set_x(0, 0);
    cpu.set_x(1, USER_DATA);
    cpu.set_x(3, rounds);
    let before = cpu.instruction_count();
    while cpu.get_pc() != stop {
        cpu.jit.next_entry = NextEntry::At(cpu.get_pc());
        cpu.step_system_accelerated(4096).0.unwrap();
        assert!(!took_exception(cpu));
    }
    assert_eq!(cpu.get_x(0), rounds.div_ceil(2));
    let last_page = if rounds % 2 == 0 { 0 } else { PAGES };
    assert_eq!(cpu.get_x(1), USER_DATA ^ last_page);
    let executed = cpu.instruction_count() - before;
    assert_eq!(executed, rounds * SEARCH.len() as u64 - rounds / 2);
}

#[test]
fn a_scattered_load_expects_the_last_distance() {
    // Both pages have the same distance, or every load finds another one.
    for frame in [OTHER_DATA, STACK] {
        let mut cpu = Setup::at(1).cpu(&SEARCH, true);
        move_page(&mut cpu, OTHER_DATA, frame);
        run(&mut cpu, 1000);
        assert!(!expects_distances(region(&cpu)), "{frame:#x}");
        let compiled = regions(&cpu)[0];
        run(&mut cpu, ROUNDS);
        assert_eq!(known(&cpu), &accesses([CODE]), "{frame:#x}");
        assert!(expects_distances(region(&cpu)), "{frame:#x}");

        let left = changes_left(&cpu);
        run(&mut cpu, ROUNDS);
        assert_eq!(changes_left(&cpu), left, "{frame:#x}");
        assert_eq!(regions(&cpu), [compiled + 1, 0], "{frame:#x}");
    }
}

/// The out-of-line code of a shared lookup has a lookup for each of its accesses.
/// Another distance there needs code out of line as well.
#[test]
fn a_load_out_of_line_can_expect_a_distance() {
    let body = [
        0xf940_0025, // ldr x5, [x1]
        0xf940_0426, // ldr x6, [x1, #8]
        0x3600_0045, // tbz x5, #0, .+8
        ADD_X0_1,
        0xf100_0463, // subs x3, x3, #1
        0x54ff_ff61, // b.ne .-20
    ];
    let mut cpu = Setup::at(1).cpu(&body, true);
    // The two loads are in different pages.
    let place = OTHER_DATA - 8;
    move_page(&mut cpu, OTHER_DATA, USER_DATA);
    cpu.memory.write_u64(PHYSICAL + place, 1).unwrap();
    cpu.memory.write_u64(PHYSICAL + USER_DATA, 7).unwrap();
    let all = accesses([CODE, CODE + 4]);
    cpu.jit.translations.add_scattered(&all);
    compile_here(&mut cpu);
    assert!(expects_distances(region(&cpu)));
    // cbz and cbnz to themselves, which nothing has patched
    let mut words = host_code(region(&cpu)).into_iter();
    assert!(words.all(|word| word & 0x7eff_ffe0 != 0x3400_0000));

    cpu.set_x(0, 0);
    cpu.set_x(1, place);
    cpu.set_x(3, 100);
    while cpu.get_pc() != CODE + 4 * body.len() as u64 {
        cpu.step_system_accelerated(4096).0.unwrap();
        assert!(!took_exception(&cpu));
    }
    assert_eq!((cpu.get_x(0), cpu.get_x(6)), (100, 7));
}

/// The first of four registers with addresses. Some of `BASES` have no host
/// register.
const FIRST_BASE: u32 = 12;

fn base(random: &mut Random) -> u32 {
    FIRST_BASE + random.below(4) as u32
}

/// A register for values, of which there are few.
fn value(random: &mut Random) -> u32 {
    random.below(4) as u32
}

/// A load whose value decides the branch behind it. Sometimes it follows a load
/// of its address from the same page.
fn load(random: &mut Random, body: &mut Vec<u32>, register: u32) {
    let mut place = base(random);
    if random.below(4) == 0 {
        let slot = (random.below(8) as u32) << 10;
        let next = base(random);
        body.push(0xf900_0000 | slot | place << 5 | base(random)); // str base, [place, #slot]
        body.push(0xf940_0000 | slot | place << 5 | next); // ldr next, [place, #slot]
        place = next;
    }
    let size = random.below(4) as u32;
    let word = if random.below(4) == 0 {
        let index = value(random);
        body.push(0x9240_0c00 | value(random) << 5 | index); // and index, value, #15
        let shift = random.below(2) as u32;
        0x3860_6800 | index << 16 | shift << 12
    } else {
        0x3940_0000 | (random.below(16) as u32) << 10
    };
    body.push(word | size << 30 | place << 5 | register);
}

/// A branch that skips `skipped` instructions if the value of `register` decides
/// so.
fn branch(random: &mut Random, body: &mut Vec<u32>, register: u32, skipped: u32) {
    let distance = (skipped + 1) << 5;
    let bit = random.below(8) as u32;
    let condition = random.below(14) as u32;
    let word = match random.below(4) {
        0 => random.pick(&[0x3400_0000, 0x3500_0000, 0xb400_0000, 0xb500_0000]) | register,
        1 => random.pick(&[0x3600_0000, 0x3700_0000]) | bit << 19 | register,
        form => {
            // cmp register, value and tst register, value
            let test = if form == 2 { 0xeb00_001f } else { 0xea00_001f };
            body.push(test | value(random) << 16 | register << 5);
            0x5400_0000 | condition
        }
    };
    body.push(word | distance);
}

/// A search through pages with different distances to the host memory.
fn search(random: &mut Random, body: &mut Vec<u32>) {
    body.clear();
    let bases = (FIRST_BASE..).zip(BASES);
    body.extend(bases.map(|(copy, base)| 0xaa00_03e0 | base << 16 | copy)); // mov copy, base
    for _ in 0..1 + random.below(5) {
        let register = value(random);
        load(random, body, register);
        let skipped = 1 + random.below(3) as u32;
        branch(random, body, register, skipped);
        for _ in 0..skipped {
            let (source, target) = (value(random), value(random));
            let near = (random.below(32) as u32) << 10;
            body.push(match random.below(4) {
                0 => 0xf900_0000 | near | base(random) << 5 | source, // str
                1 => 0xf940_0000 | near | base(random) << 5 | target, // ldr
                _ => 0x8b00_0000 | target << 16 | source << 5 | target, // add
            });
        }
        // eor base, base, #0x1000, #0x4000 or #0x3000
        let other_page = random.pick(&[0xd274_0000, 0xd272_0000, 0xd272_0000, 0xd274_0400]);
        let moved = base(random);
        body.push(other_page | moved << 5 | moved);
    }
}

#[test]
fn searches_in_several_pages_match_the_interpreter() {
    // Most of these programs have loads that expect a distance.
    const SAMPLES: u64 = 200;
    let random = &mut Random(0x6469_7374);
    let mut expecting = 0;
    for _ in 0..SAMPLES {
        let mut body = Vec::new();
        search(random, &mut body);
        let mut cpu = Setup::at(1).cpu(&body, true);
        let all = (0..body.len() as u64).map(|index| CODE + 4 * index);
        cpu.jit.translations.add_scattered(&all.collect());
        compile_here(&mut cpu);
        let mut compiled = cpu.jit.multi_cache.values();
        expecting += u64::from(compiled.any(|region| expects_distances(region)));
    }
    assert!(expecting > SAMPLES * 3 / 4, "{expecting} of {SAMPLES}");

    let exchange_frames = |cpu: &mut AArch64Cpu| {
        move_page(cpu, USER_DATA, STACK);
        move_page(cpu, STACK, USER_DATA);
    };
    compare_programs_with(Setup::at(1).sctlr, exchange_frames, search);
}
