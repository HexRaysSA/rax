//! The interpreter with cached translations, compared with an interpreter that
//! walks the translation tables for every access.

use super::exclusives::has_native_monitor;
use super::*;
use crate::aarch64::system::exceptions::{ExceptionType, SyndromeRegister};

const LOAD_X9: u32 = 0xf940_0029; // ldr x9, [x1]
const LOAD_X10: u32 = 0xf940_002a; // ldr x10, [x1]
const LOAD_X11: u32 = 0xf940_002b; // ldr x11, [x1]
const STORE_X9_8: u32 = 0xf900_0429; // str x9, [x1, #8]
const STORE_X10: u32 = 0xf900_002a; // str x10, [x1]
const STORE_X10_64: u32 = 0xf900_202a; // str x10, [x1, #0x40]
const STORE_DESCRIPTOR: u32 = 0xf900_00a4; // str x4, [x5]
const LDXR_X9: u32 = 0xc85f_7c29; // ldxr x9, [x1]
const STXR_X12: u32 = 0xc80b_7c2c; // stxr w11, x12, [x1]
const TLBI_VMALLE1IS: u32 = 0xd508_831f;
const DSB: u32 = 0xd503_3b9f; // dsb ish
const ISB: u32 = 0xd503_3fdf;

/// Where `map_tables` makes the level 3 table visible.
const TABLES: u64 = UNMAPPED;

/// Interprets with cached translations until the PC is `stop` or an exception
/// vector. A budget of one instruction leaves no room for native code.
#[track_caller]
fn run_cached(cpu: &mut AArch64Cpu, stop: u64, context: &str) {
    for _ in 0..200 {
        let pc = cpu.get_pc();
        if pc == stop || took_exception(cpu) {
            return;
        }
        cpu.jit.next_entry = NextEntry::None;
        cpu.step_system_accelerated(1).0.unwrap();
    }
    panic!("{context}: no end, PC = {:#x}", cpu.get_pc());
}

/// The virtual pages with a data entry at any exception level.
fn cached_pages(cpu: &AArch64Cpu) -> Vec<u64> {
    let tlb = &cpu.jit.fast_tlb;
    (0..MAPPED_END)
        .step_by(0x1000)
        .filter(|&page| {
            (0..4).any(|el| {
                tlb.lookup_read(el, page).is_some() || tlb.lookup_write(el, page).is_some()
            })
        })
        .collect()
}

/// Interprets `program` with and without cached translations. Both must end in
/// the same state, which is returned as the CPU with cached translations.
#[track_caller]
fn compare_cached(
    context: &str,
    setup: Setup,
    program: &[u32],
    configure: impl Fn(&mut AArch64Cpu),
) -> AArch64Cpu {
    let stop = CODE + 4 * program.len() as u64;
    let mut cached = setup.cpu(program, true);
    configure(&mut cached);
    run_cached(&mut cached, stop, context);
    let mut walking = setup.cpu(program, false);
    configure(&mut walking);
    run_until(&mut walking, stop, context);
    assert_same_state(&cached, &walking, context);
    assert_eq!(native_instructions(&cached), 0, "{context}: native");
    let pages = cached_pages(&walking);
    assert!(pages.is_empty(), "{context}: {pages:x?} in use");
    cached
}

/// Maps the level 3 table at `TABLES` for EL1. X5 points to the descriptor of
/// `page` and X4 holds the one to replace it with.
fn map_tables(cpu: &mut AArch64Cpu, page: u64, descriptor: u64) {
    let table = LEVEL3_TABLE | PAGE | KERNEL_READ_WRITE;
    map_page(cpu.memory.as_mut(), TABLES, table);
    cpu.set_x(5, TABLES + (page >> 12) * 8);
    cpu.set_x(4, descriptor);
}

#[test]
fn unprivileged_accesses_do_not_use_the_entries_of_el1() {
    for (word, name, store) in [
        (0xf840_0825, "ldtr x5, [x1]", false),
        (0xf800_0825, "sttr x5, [x1]", true),
    ] {
        for (page, permitted) in [(USER_DATA, true), (KERNEL_DATA, false)] {
            let context = format!("{name}, page {page:#x}");
            let program = [LOAD_X9, STORE_X9_8, LOAD_X10, STORE_X9_8, word];
            let cpu = compare_cached(&context, Setup::at(1), &program, |cpu| {
                cpu.set_x(1, page);
            });
            let tlb = &cpu.jit.fast_tlb;
            assert!(tlb.lookup_read(1, page).is_some(), "{context}: read entry");
            assert!(
                tlb.lookup_write(1, page).is_some(),
                "{context}: write entry"
            );
            assert_eq!(took_exception(&cpu), !permitted, "{context}: exception");
            if !permitted {
                assert_eq!(cpu.sysregs.el1.far, page, "{context}: FAR");
                let write = cpu.sysregs.el1.esr & (1 << 6) != 0;
                assert_eq!(write, store, "{context}: WnR");
            }
        }
    }
}

#[test]
fn el0_does_not_use_the_entries_of_el1() {
    let program = [
        LOAD_X9,
        LOAD_X9,
        0xd518_4022, // msr elr_el1, x2
        0xd518_4003, // msr spsr_el1, x3
        0xd69f_03e0, // eret
        LOAD_X10,
        LOAD_X10,
    ];
    for (page, permitted) in [(USER_DATA, true), (KERNEL_DATA, false)] {
        let context = format!("page {page:#x}");
        let cpu = compare_cached(&context, Setup::at(1), &program, |cpu| {
            cpu.set_x(1, page);
            cpu.set_x(2, CODE + 0x14);
            cpu.set_x(3, 0x3c0); // EL0 with interrupts masked
        });
        let tlb = &cpu.jit.fast_tlb;
        assert!(tlb.lookup_read(1, page).is_some(), "{context}: EL1 entry");
        assert_eq!(tlb.lookup_read(0, page).is_some(), permitted, "{context}");
        assert_eq!(took_exception(&cpu), !permitted, "{context}: exception");
        if !permitted {
            assert_eq!(exception_class(&cpu), EC_DATA_ABORT_LOWER, "{context}");
        }
    }
}

#[test]
fn accesses_across_two_cached_pages_check_both() {
    for (first, second_faults) in [
        // The next page is writable, for EL1 only, or read-only.
        (STACK, [false, false]),
        (USER_DATA, [true, false]),
        (OTHER_DATA, [false, false]),
    ] {
        for (word, name) in [(LOAD_X9, "ldr x9, [x1]"), (STORE_X10, "str x10, [x1]")] {
            for el in [0, 1] {
                for offset in [0xff8, 0xff9, 0xffc, 0xfff] {
                    let context = format!("{name}, EL{el}, {:#x}", first + offset);
                    // Cache both pages first where the level may access them.
                    let warm = !second_faults[usize::from(el)];
                    let program = [
                        0xf940_0043,                          // ldr x3, [x2]
                        if warm { 0xf940_0083 } else { NOP }, // ldr x3, [x4]
                        0xf900_0045,                          // str x5, [x2]
                        word,
                    ];
                    let cpu = compare_cached(&context, Setup::at(el), &program, |cpu| {
                        cpu.set_x(1, first + offset);
                        cpu.set_x(2, first + 0x100);
                        cpu.set_x(4, first + 0x1100);
                    });
                    let read_only = first == OTHER_DATA && word == STORE_X10;
                    let faults = offset > 0xff8 && (!warm || read_only);
                    assert_eq!(took_exception(&cpu), faults, "{context}: exception");
                }
            }
        }
    }
}

#[test]
fn invalidation_makes_a_new_mapping_visible() {
    for (tlbi, name) in [
        (0xd508_871f, "tlbi vmalle1"),
        (0xd508_831f, "tlbi vmalle1is"),
        (0xd508_8366, "tlbi vaae1is, x6"),
    ] {
        let program = [
            LOAD_X9,
            LOAD_X10,
            STORE_DESCRIPTOR,
            DSB,
            tlbi,
            DSB,
            ISB,
            LOAD_X11,
        ];
        let cpu = compare_cached(name, Setup::at(1), &program, |cpu| {
            map_tables(cpu, OTHER_DATA, (PHYSICAL + USER_DATA) | PAGE | READ_WRITE);
            cpu.set_x(1, OTHER_DATA + 0x18);
            cpu.set_x(6, OTHER_DATA >> 12);
        });
        let value = |page: u64| cpu.memory.read_u64(PHYSICAL + page + 0x18).unwrap();
        assert_eq!(cpu.get_x(9), value(OTHER_DATA), "{name}: before");
        assert_eq!(cpu.get_x(10), value(OTHER_DATA), "{name}: cached");
        assert_eq!(cpu.get_x(11), value(USER_DATA), "{name}: after");
    }
}

#[test]
fn invalidation_makes_new_instructions_visible() {
    let program = [
        BLR_X6,
        STORE_DESCRIPTOR,
        DSB,
        0xd508_831f, // tlbi vmalle1is
        DSB,
        ISB,
        BLR_X6,
    ];
    let cpu = compare_cached("call", Setup::at(1), &program, |cpu| {
        for (offset, word) in [(0, ADD_X0_16), (4, RET)] {
            let address = PHYSICAL + OTHER_DATA + offset;
            cpu.memory.write_u32(address, word).unwrap();
        }
        map_tables(cpu, TARGET, (PHYSICAL + OTHER_DATA) | PAGE | READ_ONLY);
        cpu.set_x(6, TARGET);
    });
    // The first call adds 1 and the second adds 16.
    assert_eq!(cpu.get_x(0), 17);
}

#[test]
fn a_ttbr0_write_switches_the_address_space() {
    const OTHER_TABLES: u64 = 0x6_0000;
    let program = [
        LOAD_X9,
        LOAD_X9,
        0xd518_2002, // msr ttbr0_el1, x2
        ISB,
        LOAD_X10,
        LOAD_X10,
        0xd518_2003, // msr ttbr0_el1, x3
        ISB,
        LOAD_X11,
    ];
    let cpu = compare_cached("two tables", Setup::at(1), &program, |cpu| {
        // A copy of the tables in which OTHER_DATA maps to the page of USER_DATA.
        for level in 0..3 {
            let table = OTHER_TABLES + level * 0x1000;
            let next = (table + 0x1000) | 0b11;
            cpu.memory.write_u64(table, next).unwrap();
        }
        for page in (0..MAPPED_END).step_by(0x1000) {
            let source = if page == OTHER_DATA { USER_DATA } else { page };
            let descriptor = cpu.memory.read_u64(LEVEL3_TABLE + (source >> 12) * 8);
            let entry = OTHER_TABLES + 0x3000 + (page >> 12) * 8;
            cpu.memory.write_u64(entry, descriptor.unwrap()).unwrap();
        }
        cpu.set_x(1, OTHER_DATA + 0x18);
        cpu.set_x(2, OTHER_TABLES);
        cpu.set_x(3, 0x1_0000);
    });
    let value = |page: u64| cpu.memory.read_u64(PHYSICAL + page + 0x18).unwrap();
    assert_eq!(cpu.get_x(9), value(OTHER_DATA), "first table");
    assert_eq!(cpu.get_x(10), value(USER_DATA), "second table");
    assert_eq!(cpu.get_x(11), value(OTHER_DATA), "first table again");
}

#[test]
fn alignment_checking_applies_to_cached_pages() {
    const SCTLR_A: u64 = 1 << 1;
    let program = [
        LOAD_X9,
        LOAD_X9,
        0xd518_1002, // msr sctlr_el1, x2
        ISB,
        LOAD_X10,
    ];
    let setup = Setup::at(1);
    for misalignment in [0, 1] {
        let context = format!("offset {misalignment}");
        let cpu = compare_cached(&context, setup, &program, |cpu| {
            cpu.set_x(1, USER_DATA + 0x40 + misalignment);
            cpu.set_x(2, setup.sctlr | SCTLR_A);
        });
        let faults = misalignment != 0;
        assert_eq!(took_exception(&cpu), faults, "{context}: exception");
    }
}

#[test]
fn an_exception_into_another_regime_changes_the_translations() {
    let mut cpu = Setup::at(1).cpu(&[NOP], true);
    let code = |cpu: &AArch64Cpu| cpu.translate_address(CODE, false, true).unwrap();
    assert_eq!(code(&cpu), PHYSICAL + CODE, "tables of EL1");
    // Translation is off at EL2.
    let syndrome = SyndromeRegister::default();
    cpu.take_exception(2, ExceptionType::Synchronous, syndrome)
        .unwrap();
    assert_eq!(cpu.current_el, 2);
    assert_eq!(code(&cpu), CODE);
    cpu.sysregs.el2.elr = CODE;
    cpu.exception_return().unwrap();
    assert_eq!(cpu.current_el, 1);
    assert_eq!(code(&cpu), PHYSICAL + CODE, "tables of EL1 again");
}

#[test]
fn stores_after_an_exclusive_load_reach_the_monitor() {
    let address = USER_DATA + 0x80;
    for native in [false, true] {
        let mut cpu = Setup::at(1).cpu(&[STORE_X10, STORE_X10, LDXR_X9], true);
        let cached = |cpu: &AArch64Cpu| cpu.jit.fast_tlb.lookup_write(1, address).is_some();
        cpu.set_x(1, address);
        run_cached(&mut cpu, CODE + 8, "stores");
        assert!(cached(&cpu), "native {native}: before the load");
        if native {
            run_until(&mut cpu, CODE + 12, "exclusive load");
        } else {
            run_cached(&mut cpu, CODE + 12, "exclusive load");
        }
        // Native code with its own monitor leaves the first load to the CPU.
        let inside = native && !has_native_monitor();
        assert_eq!(native_instructions(&cpu), u64::from(inside));
        assert!(!cached(&cpu), "native {native}: after the load");
    }
}

#[test]
fn stores_between_an_exclusive_pair_match_the_walking_interpreter() {
    for (stores, name) in [
        (&[][..], "none"),
        (&[STORE_X10], "same address"),
        (&[STORE_X10_64], "same page"),
        (&[STORE_X10_64, STORE_X10], "same page, then same address"),
    ] {
        let mut program = vec![STORE_X10, STORE_X10, LDXR_X9];
        program.extend_from_slice(stores);
        program.push(STXR_X12);
        compare_cached(name, Setup::at(1), &program, |cpu| {
            cpu.set_x(1, USER_DATA + 0x80);
        });
    }
}

#[test]
fn a_cached_page_is_writable_only_until_its_code_is_compiled() {
    let mut cpu = Setup::at(1).cpu(&[STORE_X10, STORE_X10], true);
    cpu.set_x(1, ALIAS);
    cpu.set_x(10, u64::from(ADD_X0_16) | (u64::from(RET) << 32));
    run_cached(&mut cpu, CODE + 4, "first store");
    assert!(cpu.jit.fast_tlb.lookup_write(1, ALIAS).is_some());

    cpu.set_pc(TARGET);
    compile_here(&mut cpu);
    let region = (TARGET, cpu.jit_mode_tag());
    assert!(cpu.jit.multi_cache.contains_key(&region));
    assert_eq!(cpu.jit.fast_tlb.lookup_write(1, ALIAS), None);

    cpu.set_pc(CODE + 4);
    run_cached(&mut cpu, CODE + 8, "second store");
    assert_eq!(cpu.jit.fast_tlb.lookup_write(1, ALIAS), None);
    cpu.jit_drain_smc();
    assert!(!cpu.jit.multi_cache.contains_key(&region), "stale region");
}

#[test]
fn guarded_pages_keep_their_branch_target_checks() {
    for (target, name) in [
        (NOP, "nop"),
        (0xd503_245f, "bti c"),
        (0xd503_249f, "bti j"),
        (0xd503_24df, "bti jc"),
    ] {
        for guarded in [false, true] {
            let mut setup = Setup::at(1);
            setup.features |= ArmFeatures::BTI;
            setup.guarded = guarded;
            let context = format!("{name}, guarded {guarded}");
            let program = [ADD_X0_1, BLR_X6, NOP, target, ADD_X0_1];
            let cpu = compare_cached(&context, setup, &program, |cpu| {
                cpu.set_x(6, CODE + 12);
            });
            let valid = !guarded || matches!(name, "bti c" | "bti jc");
            assert_eq!(took_exception(&cpu), !valid, "{context}: exception");
        }
    }
}

/// Two CPUs of a cluster with equal memories of their own. X1 points to
/// `USER_DATA`.
pub(super) fn cluster(program: &[u32]) -> [AArch64Cpu; 2] {
    let coherency = Arc::new(Aarch64ClusterCoherency::new(2));
    [0, 1].map(|id| {
        let mut cpu = Setup::at(1).cpu(program, true);
        cpu.gic_cpu_id = id;
        cpu.set_x(1, USER_DATA);
        cpu.bind_cluster_coherency(Arc::clone(&coherency));
        cpu
    })
}

#[test]
fn a_broadcast_drops_the_pages_of_the_other_cpus() {
    let program = [
        LOAD_X9,
        STORE_X9_8,
        TLBI_VMALLE1IS,
        DSB,
        LOAD_X9,
        STORE_X9_8,
    ];
    let [mut own, mut other] = cluster(&program);
    run_cached(&mut other, CODE + 8, "other CPU");
    assert_eq!(cached_pages(&other), [USER_DATA], "before the broadcast");
    run_cached(&mut own, CODE + 24, "own CPU");
    assert_eq!(cached_pages(&own), [USER_DATA], "added again");
    let caches = other.jit_open_caches();
    let pages = cached_pages(&other);
    assert!(pages.is_empty(), "{pages:x?} after the broadcast");
    drop(caches);
    // The CPU that sent the broadcast has nothing left to apply.
    drop(own.jit_open_caches());
    assert_eq!(cached_pages(&own), [USER_DATA], "own pages");
}

#[test]
fn a_load_exclusive_keeps_its_page_out_of_the_write_tlbs() {
    let [mut own, mut other] = cluster(&[STORE_X9_8, LDXR_X9, STORE_X9_8, LOAD_X9]);
    run_cached(&mut other, CODE + 4, "other store");
    assert!(other.jit.fast_tlb.lookup_write(1, USER_DATA).is_some());
    run_cached(&mut own, CODE + 16, "own CPU");
    assert_eq!(own.jit.fast_tlb.lookup_write(1, USER_DATA), None, "own");
    assert!(own.jit.fast_tlb.lookup_read(1, USER_DATA).is_some());
    other.set_pc(CODE);
    run_cached(&mut other, CODE + 4, "store after the reservation");
    assert_eq!(other.jit.fast_tlb.lookup_write(1, USER_DATA), None, "other");
}

#[test]
fn stores_to_an_observed_page_use_a_cached_translation() {
    const VALUE: u64 = 0x1234_5678;
    let program = [
        LDXR_X9,
        STORE_X10,
        STORE_X10_64,
        TLBI_VMALLE1IS,
        DSB,
        STORE_X10,
    ];
    for (page, permissions, writable) in [
        (OTHER_DATA, READ_WRITE, true),
        (USER_DATA, READ_ONLY, false),
    ] {
        let [mut cpu, _] = cluster(&program);
        cpu.set_x(10, VALUE);
        run_cached(&mut cpu, CODE + 8, "first store");
        let observed = |cpu: &AArch64Cpu| cpu.jit.fast_tlb.lookup_observed(1, USER_DATA);
        let value = |cpu: &AArch64Cpu, address: u64| cpu.memory.read_u64(PHYSICAL + address);
        assert_eq!(observed(&cpu), Some(PHYSICAL + USER_DATA));
        assert_eq!(value(&cpu, USER_DATA).unwrap(), VALUE);

        // The old translation may stay in use until it is invalidated.
        let descriptor = (PHYSICAL + page) | PAGE | permissions;
        map_page(cpu.memory.as_mut(), USER_DATA, descriptor);
        run_cached(&mut cpu, CODE + 12, "second store");
        assert_eq!(value(&cpu, USER_DATA + 0x40).unwrap(), VALUE);

        run_cached(&mut cpu, CODE + 24, "store after the invalidation");
        assert_eq!(observed(&cpu), None, "page {page:#x}");
        assert_eq!(took_exception(&cpu), !writable, "page {page:#x}");
        assert_eq!(value(&cpu, page).unwrap(), VALUE, "page {page:#x}");
    }
}

#[test]
fn stores_to_an_observed_page_find_compiled_code() {
    let [mut cpu, _] = cluster(&[LDXR_X9, STORE_X10, STORE_X10]);
    let observed = |cpu: &AArch64Cpu| cpu.jit.fast_tlb.lookup_observed(1, ALIAS);
    cpu.set_x(1, ALIAS);
    cpu.set_x(10, u64::from(ADD_X0_16) | (u64::from(RET) << 32));
    run_cached(&mut cpu, CODE + 8, "first store");
    assert_eq!(observed(&cpu), Some(PHYSICAL + TARGET));

    cpu.set_pc(TARGET);
    let caches = cpu.jit_open_caches();
    compile_here(&mut cpu);
    drop(caches);
    let region = (TARGET, cpu.jit_mode_tag());
    assert!(cpu.jit.multi_cache.contains_key(&region));
    assert_eq!(observed(&cpu), None, "with compiled code");

    cpu.set_pc(CODE + 8);
    run_cached(&mut cpu, CODE + 12, "second store");
    assert_eq!(observed(&cpu), None, "after the store");
    cpu.jit_drain_smc();
    assert!(!cpu.jit.multi_cache.contains_key(&region), "stale region");
}

#[test]
fn translations_are_cached_only_during_an_accelerated_step() {
    let [mut cpu, _] = cluster(&[LOAD_X9, LOAD_X9]);
    cpu.step_system().unwrap();
    cpu.populate_jit_fast_tlb(USER_DATA, false);
    let pages = cached_pages(&cpu);
    assert!(pages.is_empty(), "{pages:x?} with closed caches");
    let caches = cpu.jit_open_caches();
    cpu.populate_jit_fast_tlb(USER_DATA, false);
    drop(caches);
    assert_eq!(cached_pages(&cpu), [USER_DATA], "with open caches");
}
