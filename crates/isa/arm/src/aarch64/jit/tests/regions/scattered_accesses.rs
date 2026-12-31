//! Accesses that change their page most of the time are compiled again.

use super::cached_translations::cluster;
use super::*;
use crate::aarch64::jit::compile::MultiBlockRegion;
use crate::aarch64::jit::scattered::CHANGES_PER_REPORT;
use rax_smir::hash::FastHashSet;

const LOAD_X5_X1: u32 = 0xf940_0025; // ldr x5, [x1]
/// `ldr x5, [x1, #0x4000]`, which reads `OTHER_DATA` if X1 is `USER_DATA`.
const LOAD_X5_X1_OTHER: u32 = 0xf960_0025;
const LOAD_X5_X4: u32 = 0xf940_0085; // ldr x5, [x4]
/// `eor x1, x1, #0x4000`, which changes between `USER_DATA` and `OTHER_DATA`.
const EOR_X1_PAGES: u32 = 0xd272_0021;
const UDIV_X1_X7: u32 = 0x9ac7_0821; // udiv x1, x1, x7
const ADD_X0_X5: u32 = 0x8b05_0000;
const SUBS_X3_1: u32 = 0xf100_0463;

/// Rounds in which one changing access is reported twice.
pub(super) const ROUNDS: u64 = 2 * CHANGES_PER_REPORT + 2000;

/// A load whose address is in two pages by turns.
const ALTERNATING: [u32; 5] = [
    LOAD_X5_X1,
    EOR_X1_PAGES,
    ADD_X0_X5,
    SUBS_X3_1,
    0x54ff_ff81, // b.ne .-16
];

fn cpu(program: &[u32]) -> AArch64Cpu {
    Setup::at(1).cpu(program, true)
}

/// Runs `rounds` rounds of the loop `program` from its start and checks the sum
/// in X0 and the number of instructions. Every round adds one of `addends`.
#[track_caller]
fn run(cpu: &mut AArch64Cpu, program: &[u32], rounds: u64, addends: [u64; 2]) {
    let stop = CODE + 4 * program.len() as u64;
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
    let [first, second] = addends;
    let sum = first
        .wrapping_mul(rounds.div_ceil(2))
        .wrapping_add(second.wrapping_mul(rounds / 2));
    assert_eq!(cpu.get_x(0), sum);
    let executed = cpu.instruction_count() - before;
    assert_eq!(executed, rounds * program.len() as u64);
}

fn data(cpu: &AArch64Cpu, page: u64) -> u64 {
    cpu.memory.read_u64(PHYSICAL + page).unwrap()
}

/// The region at the start.
pub(super) fn region(cpu: &AArch64Cpu) -> &Arc<MultiBlockRegion> {
    let key = (CODE, cpu.jit_mode_tag());
    &cpu.jit.multi_cache[&key]
}

/// The scattered accesses that the region at the start knows.
pub(super) fn known(cpu: &AArch64Cpu) -> &FastHashSet<u64> {
    &region(cpu).code.scattered
}

pub(super) fn accesses<const N: usize>(pcs: [u64; N]) -> FastHashSet<u64> {
    pcs.into_iter().collect()
}

/// Regions that the CPU has compiled and that it has got from others.
pub(super) fn regions(cpu: &AArch64Cpu) -> [u64; 2] {
    let stats = cpu.jit.stats.as_ref().unwrap();
    [stats.compiled_regions, stats.reused_regions]
}

/// Changes of a page until the next report.
pub(super) fn changes_left(cpu: &AArch64Cpu) -> u64 {
    let registers = cpu.jit.guest_regs_pool.as_ref();
    registers.map_or(CHANGES_PER_REPORT, |registers| registers.page_changes_left)
}

#[test]
fn an_access_that_changes_its_page_is_compiled_without_the_comparison() {
    let mut cpu = cpu(&ALTERNATING);
    let addends = [USER_DATA, OTHER_DATA].map(|page| data(&cpu, page));
    run(&mut cpu, &ALTERNATING, 1000, addends);
    assert_eq!(known(&cpu), &accesses([]));
    let changes = CHANGES_PER_REPORT - changes_left(&cpu);
    assert!((900..=1000).contains(&changes), "{changes} changes");

    let compiled = regions(&cpu)[0];
    let old_region = Arc::downgrade(region(&cpu));
    run(&mut cpu, &ALTERNATING, ROUNDS, addends);
    assert_eq!(known(&cpu), &accesses([CODE]));
    assert!(old_region.upgrade().is_none(), "no other region finds it");
    // The loop did not have to become hot again.
    assert_eq!(regions(&cpu), [compiled + 1, 0]);
    let interpreted = cpu.instruction_count() - native_instructions(&cpu);
    assert!(interpreted < 400, "{interpreted} interpreted");

    let left = changes_left(&cpu);
    run(&mut cpu, &ALTERNATING, ROUNDS, addends);
    assert_eq!(changes_left(&cpu), left, "the access compares no page");
    assert_eq!(regions(&cpu), [compiled + 1, 0]);
}

#[test]
fn accesses_that_stay_in_their_pages_keep_the_comparison() {
    // X1 and X4 have a recent page each.
    let program = [
        LOAD_X5_X1,
        ADD_X0_X5,
        LOAD_X5_X4,
        SUBS_X3_1,
        0x54ff_ff81, // b.ne .-16
    ];
    let mut cpu = cpu(&program);
    cpu.set_x(4, OTHER_DATA);
    let addends = [USER_DATA; 2].map(|page| data(&cpu, page));
    run(&mut cpu, &program, ROUNDS, addends);
    assert_eq!(known(&cpu), &accesses([]));
    let changes = CHANGES_PER_REPORT - changes_left(&cpu);
    assert!(changes <= 2, "{changes} changes");
}

#[test]
fn one_of_two_accesses_through_a_register_keeps_the_comparison() {
    // The division keeps the loop from translating both addresses only once.
    let program = [
        LOAD_X5_X1,
        LOAD_X5_X1_OTHER,
        ADD_X0_X5,
        UDIV_X1_X7,
        SUBS_X3_1,
        0x54ff_ff61, // b.ne .-20
    ];
    let mut cpu = cpu(&program);
    cpu.set_x(7, 1);
    let addends = [OTHER_DATA; 2].map(|page| data(&cpu, page));
    run(&mut cpu, &program, 2 * ROUNDS, addends);
    let scattered = known(&cpu);
    assert!(
        *scattered == accesses([CODE]) || *scattered == accesses([CODE + 4]),
        "{scattered:x?}"
    );
    // The other one has the recent page of X1 for itself now.
    let left = changes_left(&cpu);
    run(&mut cpu, &program, ROUNDS, addends);
    assert!(left - changes_left(&cpu) <= 2);
}

#[test]
fn the_cpus_of_a_cluster_share_what_is_known_about_accesses() {
    let [mut first, mut second] = cluster(&ALTERNATING);
    let addends = [USER_DATA, OTHER_DATA].map(|page| data(&first, page));
    run(&mut first, &ALTERNATING, 1000, addends);
    run(&mut second, &ALTERNATING, 1000, addends);
    let [_, reused] = regions(&second);
    assert!(reused > 0);

    run(&mut first, &ALTERNATING, ROUNDS, addends);
    assert_eq!(known(&first), &accesses([CODE]));
    assert_eq!(known(&second), &accesses([]));
    // The second CPU then needs the new code of the first one.
    run(&mut second, &ALTERNATING, ROUNDS, addends);
    assert_eq!(known(&second), &accesses([CODE]));
    assert_eq!(regions(&second), [0, reused + 1]);
}

#[test]
fn shared_code_that_compares_scattered_accesses_is_outdated() {
    let [mut first, mut second] = cluster(&ALTERNATING);
    let addends = [USER_DATA, OTHER_DATA].map(|page| data(&first, page));
    run(&mut first, &ALTERNATING, 1000, addends);
    first.jit.translations.add_scattered(&accesses([CODE]));
    // An access outside of the region is irrelevant for it.
    first.jit.translations.add_scattered(&accesses([TARGET]));
    run(&mut second, &ALTERNATING, 1000, addends);
    assert_eq!(known(&second), &accesses([CODE]));
    assert!(regions(&second)[0] > 0);
}
