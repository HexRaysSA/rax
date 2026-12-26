//! Native code that the CPUs of a cluster and the address spaces of a CPU share.

use super::cached_translations::cluster;
use super::*;
use crate::aarch64::jit::entry::HOT_ARRIVALS;

const SUBS_X3_1: u32 = 0xf100_0463;
const PROGRAM: [u32; 3] = [ADD_X0_1, SUBS_X3_1, 0x54ff_ffc1]; // b.ne .-8
const STOP: u64 = CODE + 4 * PROGRAM.len() as u64;
const ROUNDS: u64 = 4 * HOT_ARRIVALS as u64;

/// Runs [`PROGRAM`] and compiles it once it is hot. Returns how many of its
/// instructions were native.
fn run(cpu: &mut AArch64Cpu) -> u64 {
    let native = native_instructions(cpu);
    cpu.set_pc(CODE);
    cpu.set_x(0, 0);
    cpu.set_x(3, ROUNDS);
    cpu.jit.next_entry = NextEntry::At(CODE);
    while cpu.get_pc() != STOP {
        cpu.step_system_accelerated(256).0.unwrap();
        assert!(!took_exception(cpu));
    }
    assert_eq!(cpu.get_x(0), ROUNDS);
    native_instructions(cpu) - native
}

/// Regions that the CPU has compiled and that it has got from others.
fn regions(cpu: &AArch64Cpu) -> [u64; 2] {
    let stats = cpu.jit.stats.as_ref().unwrap();
    [stats.compiled_regions, stats.reused_regions]
}

#[test]
fn the_cpus_of_a_cluster_compile_code_once() {
    let [mut first, mut second] = cluster(&PROGRAM);
    let native = run(&mut first);
    assert!(native < 3 * ROUNDS, "the program was not hot at first");
    let [compiled, reused] = regions(&first);
    assert!(compiled > 0);
    assert_eq!(reused, 0);

    // The other CPU does not wait until the code is hot.
    let native = run(&mut second);
    assert!(native >= 3 * (ROUNDS - 1), "{native} native instructions");
    let [compiled, reused] = regions(&second);
    assert_eq!(compiled, 0);
    assert!(reused > 0);
    let [first, second] = [&first, &second].map(|cpu| {
        let mut regions = cpu.jit.multi_cache.values();
        let region = regions.find(|region| region.entry_pc == CODE).unwrap();
        Arc::clone(&region.code)
    });
    assert!(Arc::ptr_eq(&first, &second));
}

#[test]
fn a_cpu_compiles_what_differs_from_the_shared_code() {
    type Change = fn(&mut AArch64Cpu);
    let changes: [(&str, Change); 4] = [
        ("instructions", |cpu| {
            let address = PHYSICAL + CODE + 4 * PROGRAM.len() as u64 - 8;
            cpu.memory.write_u32(address, 0xf100_0863).unwrap(); // subs x3, x3, #2
        }),
        ("page", |cpu| {
            let mut page = [0; 0x1000];
            cpu.memory.read(PHYSICAL + CODE, &mut page).unwrap();
            cpu.memory.write(PHYSICAL + OTHER_DATA, &page).unwrap();
            let descriptor = (PHYSICAL + OTHER_DATA) | PAGE | READ_ONLY;
            map_page(cpu.memory.as_mut(), CODE, descriptor);
        }),
        ("features", |cpu| cpu.config.features |= ArmFeatures::BTI),
        ("block size", |cpu| cpu.sysregs.dczid_el0 ^= 1),
    ];
    for (name, change) in changes {
        let [mut first, mut second] = cluster(&PROGRAM);
        run(&mut first);
        change(&mut second);
        for _ in 0..2 * HOT_ARRIVALS {
            second.set_pc(CODE);
            second.set_x(3, 2);
            second.jit.next_entry = NextEntry::At(CODE);
            second.step_system_accelerated(256).0.unwrap();
        }
        let [compiled, reused] = regions(&second);
        assert!(compiled > 0, "{name}");
        assert_eq!(reused, 0, "{name}");
        second.set_pc(CODE);
        second.set_x(0, 0);
        second.set_x(3, 8);
        run_until(&mut second, STOP, name);
        let rounds = if name == "instructions" { 4 } else { 8 };
        assert_eq!(second.get_x(0), rounds, "{name}");
    }
}

#[test]
fn each_cpu_discards_shared_code_itself() {
    let [mut first, mut second] = cluster(&PROGRAM);
    run(&mut first);
    run(&mut second);
    second.jit_maintain_code(Some(CODE));
    second.jit_drain_smc();
    assert!(second.jit.multi_cache.is_empty());
    assert!(!first.jit.multi_cache.is_empty());
    assert_eq!(run(&mut first), 3 * ROUNDS, "the other CPU still has it");
    // Its instructions are the same, so it can be used again.
    let before = regions(&second);
    run(&mut second);
    let after = regions(&second);
    assert_eq!(after[0], before[0], "compiled again");
    assert!(after[1] > before[1], "reused");
}

#[test]
fn a_cpu_that_compiles_does_not_hold_up_its_peers() {
    let [mut compiling, mut other] = cluster(&PROGRAM);
    run(&mut compiling);
    let mut maintain = || {
        other.broadcast_ic(Some(PHYSICAL + CODE));
        // This waits until no peer uses its caches.
        other.complete_maintenance();
    };
    let ((), reopened) = compiling.jit_with_closed_caches(&mut maintain);
    assert!(!reopened, "the caches were closed");
    let caches = compiling.jit_open_caches();
    compiling.set_pc(CODE);
    compile_here(&mut compiling);
    assert!(!compiling.jit.stale_code.is_pending());
    let ((), reopened) = compiling.jit_with_closed_caches(maintain);
    assert!(reopened);
    assert!(compiling.jit.stale_code.is_pending(), "applied");
    drop(caches);
}

#[test]
fn removing_the_regions_of_a_cpu_keeps_the_cluster_together() {
    let [mut first, mut second] = cluster(&PROGRAM);
    run(&mut first);
    let shared = Arc::clone(&first.jit.translations);
    second.clear_jit_cache();
    assert!(Arc::ptr_eq(&second.jit.translations, &shared), "cluster");
    // CPUs without a cluster share only until then, because one of them may be
    // that of a fork child.
    let [mut parent, mut thread] = [0; 2].map(|_| Setup::at(0).cpu(&PROGRAM, true));
    assert!(!Arc::ptr_eq(
        &parent.jit.translations,
        &thread.jit.translations
    ));
    thread.share_native_code_with(&parent);
    run(&mut parent);
    run(&mut thread);
    assert_eq!(regions(&thread)[0], 0, "the thread compiles nothing");
    let shared = Arc::clone(&parent.jit.translations);
    parent.clear_jit_cache();
    assert_eq!(parent.jit.translations.len(), 0);
    assert!(Arc::ptr_eq(&thread.jit.translations, &shared), "thread");
}
