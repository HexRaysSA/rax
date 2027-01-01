//! Exclusive accesses in native code. A CPU without peers has a monitor of its own
//! there. One with peers uses that of the host on AArch64, and on x86-64 its own if it
//! accesses no other memory before the store.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::tags::{GRANULE, Route, TAG_SHIFT, TOP_BYTE_IGNORED, add_tags, fill_tlb};
use super::*;
use crate::aarch64::jit::host::general_access;
use rax_model_arm::common::memory::{MemResult, MmioHandler};

pub(super) const ADDRESS: u64 = USER_DATA + 0x80;
/// Rounds of the loops. Slow paths may only execute a few of them.
pub(super) const ROUNDS: u64 = 60;
/// The most instructions of a loop that the CPU executes for native code.
pub(super) const FEW: u64 = 4;

const SUBS_X3_1: u32 = 0xf100_0463;
pub(super) const CLREX: u32 = 0xd503_3f5f;
pub(super) const LDXR_X9: u32 = 0xc85f_7c29; // ldxr x9, [x1]
pub(super) const STXR_X12: u32 = 0xc80b_7c2c; // stxr w11, x12, [x1]
const STORE_X10: u32 = 0xf900_002a; // str x10, [x1]
pub(super) const ADD_X12_X9: u32 = 0x9100_052c; // add x12, x9, #1
/// `add x13, x13, w11, uxtw` counts the stores that failed.
const COUNT_FAILURES: u32 = 0x8b2b_41ad;

/// Whether this host has an exclusive monitor. Otherwise native code calls the memory
/// system before it accesses other memory.
pub(super) fn has_native_monitor() -> bool {
    general_access(LDXR_X9).is_some()
}

/// `b.ne` or, with a register, `cbnz` back over `distance` instructions.
fn back(branch: u32, distance: usize) -> u32 {
    branch | (distance.wrapping_neg() as u32 & 0x7_ffff) << 5
}

/// `body` in a loop that runs `ROUNDS` times and adds the status in W11 to X13.
pub(super) fn repeated(body: &[u32]) -> Vec<u32> {
    let mut program = body.to_vec();
    program.extend([COUNT_FAILURES, SUBS_X3_1]);
    program.push(back(0x5400_0001, program.len()));
    program
}

pub(super) fn configure(cpu: &mut AArch64Cpu) {
    cpu.set_x(1, ADDRESS);
    cpu.set_x(2, ADDRESS + 0x20);
    cpu.set_x(3, ROUNDS);
    cpu.set_x(13, 0);
}

/// Instructions that the CPU executed for native code.
fn slow_instructions(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().fallback_instructions
}

/// [`compare`] for a program with exclusive stores. The host may clear its
/// monitor at any time, for example for an interrupt. The guest then stores
/// again, which never happens in the interpreter.
#[track_caller]
fn compare_undisturbed(
    context: &str,
    setup: Setup,
    program: &[u32],
    configure: impl Fn(&mut AArch64Cpu),
) -> AArch64Cpu {
    const ATTEMPTS: usize = 50;
    let run = |jit| {
        let mut cpu = setup.cpu(program, jit);
        configure(&mut cpu);
        run_until(&mut cpu, CODE + 4 * program.len() as u64, context);
        cpu
    };
    let direct = run(false);
    let mut native = run(true);
    for _ in 1..ATTEMPTS {
        // The programs repeat a failed store or count it in X13.
        let has_repeated = native.instruction_count() > direct.instruction_count();
        if !has_repeated && native.get_x(13) <= direct.get_x(13) {
            break;
        }
        native = run(true);
    }
    assert_same_state(&native, &direct, context);
    native
}

/// Compares `program`, a loop, with the interpreter at both exception levels
/// and checks that it hardly ever leaves native code. The memory may have other
/// writers, for which native code has other instructions.
#[track_caller]
fn compare_loop(name: &str, program: &[u32]) -> AArch64Cpu {
    let shared = |cpu: &mut AArch64Cpu| {
        configure(cpu);
        install_reserving_memory(cpu);
    };
    compare_loop_after(&format!("{name}, other writers"), program, shared);
    compare_loop_after(name, program, configure)
}

#[track_caller]
fn compare_loop_after(
    name: &str,
    program: &[u32],
    configure: impl Fn(&mut AArch64Cpu),
) -> AArch64Cpu {
    let [_, cpu] = [1, 0].map(|el| {
        let context = format!("{name}, EL{el}");
        let cpu = compare_undisturbed(&context, Setup::at(el), program, &configure);
        assert!(!took_exception(&cpu), "{context}: exception");
        let slow = slow_instructions(&cpu);
        assert!(slow <= FEW, "{context}: {slow} slow instructions");
        cpu
    });
    cpu
}

#[test]
fn atomic_increments_of_every_size_stay_in_native_code() {
    for (size, bytes) in [(0, 1), (1, 2), (2, 4), (3, 8_u32)] {
        for (order, name) in [(0, "relaxed"), (1 << 15, "ordered")] {
            let program = repeated(&[
                0x085f_7c29 | size << 30 | order, // ldxr x9, [x1]
                ADD_X12_X9,
                0x080b_7c2c | size << 30 | order, // stxr w11, x12, [x1]
                back(0x3500_000b, 3),             // cbnz w11, ldxr
            ]);
            let cpu = compare_loop(&format!("{bytes} bytes, {name}"), &program);
            let read = |memory: &dyn ArmMemory| {
                let mut value = [0; 8];
                let address = PHYSICAL + ADDRESS;
                memory.read(address, &mut value[..bytes as usize]).unwrap();
                u64::from_le_bytes(value)
            };
            let before = read(&*Setup::at(0).cpu(&[], false).memory);
            let mask = u64::MAX >> (64 - 8 * bytes);
            let expected = before.wrapping_add(ROUNDS) & mask;
            assert_eq!(read(&*cpu.memory), expected, "{bytes} bytes, {name}");
        }
    }
}

#[test]
fn exclusive_pairs_match_the_interpreter() {
    for (name, body) in [
        (
            "doublewords",
            [0xc87f_2829, 0x9100_0529, 0xc82b_2829], // stxp w11, x9, x10, [x1]
        ),
        (
            "ordered doublewords",
            [0xc87f_a829, 0x9100_0529, 0xc82b_a829], // stlxp w11, x9, x10, [x1]
        ),
        (
            "swapped registers",
            [0xc87f_2829, 0x9100_0529, 0xc82b_242a], // stxp w11, x10, x9, [x1]
        ),
        (
            "zero register",
            [0xc87f_7c29, 0x9100_0529, 0xc82b_7c29], // stxp w11, x9, xzr, [x1]
        ),
        (
            "words",
            [0x887f_2829, 0x9100_0529, 0x882b_2829], // stxp w11, w9, w10, [x1]
        ),
        (
            "ordered words",
            [0x887f_a829, 0x9100_054a, 0x882b_a829], // stlxp w11, w9, w10, [x1]
        ),
        (
            "swapped words",
            [0x887f_2829, 0x9100_0529, 0x882b_242a], // stxp w11, w10, w9, [x1]
        ),
        (
            "zero register as the low word",
            [0x887f_283f, 0x9100_054a, 0x882b_283f], // stxp w11, wzr, w10, [x1]
        ),
        (
            "zero register as the high word",
            [0x887f_7c29, 0x9100_0529, 0x882b_7c29], // stxp w11, w9, wzr, [x1]
        ),
    ] {
        compare_loop(name, &repeated(&body));
    }
}

/// The interpreter stores and then writes the status, which this CONSTRAINED
/// UNPREDICTABLE choice of registers permits.
#[test]
fn the_status_register_can_be_an_operand() {
    for (name, body) in [
        (
            "base",
            [
                0xaa01_03e5, // mov x5, x1
                LDXR_X9,
                ADD_X12_X9,
                0xc805_7cac, // stxr w5, x12, [x5]
                0x2a05_03eb, // mov w11, w5
            ],
        ),
        (
            "base of a pair of doublewords",
            [
                0xaa01_03e5,
                0xc87f_2829, // ldxp x9, x10, [x1]
                0x9100_054a, // add x10, x10, #1
                0xc825_28a9, // stxp w5, x9, x10, [x5]
                0x2a05_03eb,
            ],
        ),
        (
            "base of a pair of words",
            [
                0xaa01_03e5,
                0x887f_2829, // ldxp w9, w10, [x1]
                0x9100_054a,
                0x8825_28a9, // stxp w5, w9, w10, [x5]
                0x2a05_03eb,
            ],
        ),
        (
            "source",
            [
                0xaa01_03e5,
                LDXR_X9,
                ADD_X12_X9,
                0xc80c_7cac, // stxr w12, x12, [x5]
                0x2a0c_03eb, // mov w11, w12
            ],
        ),
        (
            "source of a pair",
            [
                0x887f_2829,
                0x9100_054a,
                0x882a_2829, // stxp w10, w9, w10, [x1]
                0x2a0a_03eb, // mov w11, w10
                NOP,
            ],
        ),
    ] {
        let cpu = compare_loop(name, &repeated(&body));
        assert_eq!(cpu.get_x(13), 0, "{name}: failed stores");
    }
}

/// Native code records what the CPU loaded for it, and the CPU gets what native
/// code loaded.
#[test]
fn a_pair_crosses_between_native_code_and_the_cpu() {
    const DATA: u64 = PHYSICAL + ADDRESS;
    for (name, load, store, half) in [
        // ldxp w9, w10, [x1] and stxp w11, w12, w10, [x1]
        ("words", 0x887f_2829, 0x882b_282c, 4_u64),
        ("doublewords", 0xc87f_2829, 0xc82b_282c, 8),
    ] {
        let program = [load, ADD_X12_X9, UDF, store];
        let bits = u64::MAX >> (64 - 8 * half);
        let write = |cpu: &mut AArch64Cpu, offset: u64, value: u64| {
            let bytes = &value.to_le_bytes()[..half as usize];
            cpu.memory.write(DATA + offset, bytes).unwrap();
        };
        // The half that another observer changes, if any.
        for changed in [None, Some(0), Some(half)] {
            for native in [false, true] {
                let context = format!("{name}, native store {native}, changed {changed:?}");
                let mut cpu = Setup::at(1).cpu(&program, true);
                configure(&mut cpu);
                write(&mut cpu, 0, bits - 1);
                write(&mut cpu, half, 0x8000_0001);
                run_until(&mut cpu, CODE + 8, &context);
                assert_eq!((cpu.get_x(9), cpu.get_x(10)), (bits - 1, 0x8000_0001));
                let recorded = cpu.jit.monitor.size == 2 * half;
                assert_eq!(recorded, has_native_monitor(), "{context}");
                if let Some(offset) = changed {
                    write(&mut cpu, offset, 0x55);
                }
                cpu.set_pc(STORE);
                if native {
                    run_until(&mut cpu, STORE_END, &context);
                } else {
                    cpu.step_system().unwrap();
                }

                // The monitor of `FlatMemory` ignores stores.
                let fails = changed.is_some() && has_native_monitor();
                assert_eq!(cpu.get_x(11), u64::from(fails), "{context}");
                let mut bytes = [0; 8];
                cpu.memory.read(DATA, &mut bytes[..half as usize]).unwrap();
                let expected = match changed {
                    Some(0) if fails => 0x55,
                    Some(_) if fails => bits - 1,
                    _ => bits,
                };
                assert_eq!(u64::from_le_bytes(bytes), expected, "{context}");
            }
        }
    }
}

/// `CASP` with registers that an AArch64 host needs for something else, and with
/// `XZR` as the second one of a pair.
#[test]
fn compare_and_swap_accepts_every_pair_of_registers() {
    const ORDERS: [u32; 4] = [0, 1 << 15, 1 << 22, 1 << 22 | 1 << 15];
    let casp = |wide: u32, order: u32, rs: u32, rn: u32, rt: u32| {
        0x0820_7c00 | wide << 30 | order | rs << 16 | rn << 5 | rt
    };
    for (rs, rt, rn) in [
        (4, 6, 1),
        (18, 4, 1),
        (4, 18, 1),
        (28, 30, 1),
        (30, 28, 1),
        (30, 30, 1),
        (4, 4, 31),
        (18, 28, 31),
        // The base is a part of the expected or of the new value.
        (0, 4, 1),
        (4, 0, 1),
        (28, 4, 28),
    ] {
        for (wide, order) in [0, 1].into_iter().flat_map(|w| ORDERS.map(|o| (w, o))) {
            // Loading the expected value would replace a base among its registers.
            let holds_base = rs == rn & !1;
            for equal in [false, true].into_iter().take(2 - usize::from(holds_base)) {
                let name = format!("casp x{rs}, x{rt}, [x{rn}], size {wide}, equal {equal}");
                let load = if wide == 0 { 0x2940_0000 } else { 0xa940_0000 };
                let load = |rn: u32| load | (rs + 1) << 10 | rn << 5 | rs;
                let program = [
                    if equal { load(rn) } else { NOP },
                    casp(wide, order, rs, rn, rt),
                    load(2),
                    casp(wide, order, rs, 2, rt),
                ];
                let configure = |cpu: &mut AArch64Cpu| {
                    for number in 0..31 {
                        let value = 0x1111_2222_3333_4444_u64.wrapping_mul(u64::from(number) + 1);
                        cpu.set_x(number, value);
                    }
                    cpu.set_x(2, ADDRESS + 0x20);
                    if rn != 31 {
                        cpu.set_x(rn as u8, ADDRESS);
                    }
                };
                let cpu = compare(&name, Setup::at(0), &program, configure);
                assert!(!took_exception(&cpu), "{name}: exception");
                assert!(slow_instructions(&cpu) <= FEW, "{name}: slow");
            }
        }
    }
}

#[test]
fn exclusive_accesses_use_any_register() {
    for (name, body) in [
        // The base register is the destination of the load and X30 the status.
        (
            "base and link register",
            &[
                0xaa01_03e5, // mov x5, x1
                0xc85f_7ca5, // ldxr x5, [x5]
                0x9100_04a5, // add x5, x5, #1
                0xc81e_7c25, // stxr w30, x5, [x1]
                0x2a1e_03eb, // mov w11, w30
            ][..],
        ),
        (
            "zero register",
            &[0xc85f_7c3f, 0xc80b_7c3f], // ldxr xzr, [x1]; stxr w11, xzr, [x1]
        ),
        (
            "ignored status",
            &[
                LDXR_X9,
                ADD_X12_X9,
                0xc81f_7c2c, // stxr wzr, x12, [x1]
                0x5280_000b, // mov w11, #0
            ],
        ),
        (
            "stack",
            &[
                0xc85f_7ffe, // ldxr x30, [sp]
                0x9100_07de, // add x30, x30, #1
                0xc80b_7ffe, // stxr w11, x30, [sp]
            ],
        ),
        (
            "platform registers",
            &[
                0xc87f_703b, // ldxp x27, x28, [x1]
                0x9100_0772, // add x18, x27, #1
                0xc82b_703b, // stxp w11, x27, x28, [x1]
                0x5280_000b, // mov w11, #0
            ],
        ),
    ] {
        compare_loop(name, &repeated(body));
    }
}

const TAG: u64 = 7;

/// Put the memory behind one with tags in which `ADDRESS` has [`TAG`], and give X1
/// that tag as well.
fn configure_tags(cpu: &mut AArch64Cpu, is_shared: bool, is_checked: bool) {
    configure(cpu);
    if is_shared {
        install_reserving_memory(cpu);
    }
    let tags = BTreeMap::from([(ADDRESS / GRANULE, TAG as u8)]);
    add_tags(cpu, tags, is_checked, Route::Inline);
    cpu.sysregs.el1.tcr |= TOP_BYTE_IGNORED;
    cpu.update_mmu_config();
    cpu.set_x(1, ADDRESS | TAG << TAG_SHIFT);
}

#[test]
fn exclusive_accesses_with_tags_stay_in_native_code() {
    for (load, store, name) in [
        (LDXR_X9, STXR_X12, "doubleword"),
        (0xc85f_fc29, 0xc80b_fc2c, "ordered doubleword"),
        (0x085f_7c29, 0x080b_7c2c, "byte"),
        (0xc87f_2829, 0xc82b_282c, "pair"),
    ] {
        // cbnz w11, <the load>
        let program = repeated(&[load, ADD_X12_X9, store, back(0x3500_000b, 3)]);
        for (is_shared, is_checked) in [(false, false), (false, true), (true, false), (true, true)]
        {
            let name = format!("{name}, other writers {is_shared}, checked {is_checked}");
            let configure = |cpu: &mut AArch64Cpu| configure_tags(cpu, is_shared, is_checked);
            let cpu = compare_loop_after(&name, &program, configure);
            assert_eq!(cpu.get_x(13), 0, "{name}: failed stores");
        }
    }
}

#[test]
fn a_store_exclusive_compares_the_tag_of_its_own_address() {
    const ATTEMPTS: usize = 50;
    // stxr w11, x12, [x6]
    let program = [LDXR_X9, 0xc80b_7ccc];
    let stop = CODE + 4 * program.len() as u64;
    for (is_shared, jit) in [(false, true), (true, true), (false, false)] {
        for (tag, is_wrong) in [(TAG, false), (TAG + 1, true)] {
            let context = format!("tag {tag}, other writers {is_shared}, native {jit}");
            // The host may clear its monitor at any time. The access is then none.
            let has_ended = (0..ATTEMPTS).any(|_| {
                let mut cpu = Setup::at(1).cpu(&program, jit);
                configure_tags(&mut cpu, is_shared, true);
                cpu.set_x(6, ADDRESS | tag << TAG_SHIFT);
                fill_tlb(&mut cpu, ADDRESS | TAG << TAG_SHIFT, 8);
                run_until(&mut cpu, stop, &context);
                if took_exception(&cpu) {
                    assert_eq!(cpu.sysregs.el1.far, cpu.get_x(6), "{context}: FAR");
                    assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{context}: ELR");
                }
                took_exception(&cpu) == is_wrong && (is_wrong || cpu.get_x(11) == 0)
            });
            assert!(has_ended, "{context}");
        }
    }
}

/// A load-exclusive with SP as its base compares no tags, so its monitor may be passed on
/// from a granule with another tag than SP.
#[test]
fn a_monitor_of_the_stack_needs_no_tag_to_be_passed_on() {
    for (name, word) in [
        ("load", 0xf940_0045),                      // ldr x5, [x2]
        ("system register", 0xd538_c000),           // mrs x0, vbar_el1
        ("cache maintenance", 0xd50b_7b22),         // dc cvau, x2
        ("MRS that the CPU executes", 0xd53b_e020), // mrs x0, cntpct_el0
    ] {
        for (load, store, value) in [
            (0xc85f_7fe9, 0xc80b_7fec, "register"), // ldxr x9, [sp]; stxr w11, x12, [sp]
            // ldxp x9, x10, [sp]; stxp w11, x12, x10, [sp]
            (0xc87f_2be9, 0xc82b_2bec, "doublewords"),
        ] {
            let program = repeated(&[
                load,
                word,
                ADD_X12_X9,
                store,
                back(0x3500_000b, 4), // cbnz w11, <the load>
            ]);
            for is_shared in [false, true] {
                let context = format!("{name}, {value}, other writers {is_shared}");
                let configure = |cpu: &mut AArch64Cpu| {
                    configure_tags(cpu, is_shared, true);
                    cpu.set_current_sp(ADDRESS);
                };
                if is_shared && has_native_monitor() {
                    // The host loses its monitor in callbacks, and the program repeats.
                    let mut cpu = Setup::at(1).cpu(&program, true);
                    configure(&mut cpu);
                    run_until(&mut cpu, CODE + 4 * program.len() as u64, &context);
                    assert!(!took_exception(&cpu), "{context}: exception");
                } else {
                    compare(&context, Setup::at(1), &program, configure);
                }
            }
        }
    }
}

#[test]
fn a_store_exclusive_needs_the_address_and_the_size_of_the_load() {
    for (name, body) in [
        ("other address", &[LDXR_X9, 0xc80b_7c4c][..]), // stxr w11, x12, [x2]
        ("CLREX", &[LDXR_X9, CLREX, STXR_X12]),
        ("second store", &[LDXR_X9, 0xc81f_7c2c, STXR_X12]),
    ] {
        let program = repeated(body);
        for el in [0, 1] {
            let context = format!("{name}, EL{el}");
            let cpu = compare(&context, Setup::at(el), &program, configure);
            assert_eq!(cpu.get_x(13), ROUNDS, "{context}: failed stores");
        }
    }
}

#[test]
fn a_store_exclusive_fails_after_a_store_of_another_value() {
    let program = repeated(&[
        LDXR_X9,
        0x9100_052a, // add x10, x9, #1
        STORE_X10,
        STXR_X12,
    ]);
    let mut cpu = Setup::at(0).cpu(&program, true);
    configure(&mut cpu);
    cpu.set_x(12, 0);
    let before = cpu.memory.read_u64(PHYSICAL + ADDRESS).unwrap();
    let stop = CODE + 4 * program.len() as u64;
    run_until(&mut cpu, stop, "changed value");
    let after = cpu.memory.read_u64(PHYSICAL + ADDRESS).unwrap();
    // The monitor of `FlatMemory` ignores the store.
    if has_native_monitor() {
        assert_eq!(cpu.get_x(13), ROUNDS, "failed stores");
        assert_eq!(after, before.wrapping_add(ROUNDS));
    }
}

#[test]
fn callbacks_keep_the_monitor() {
    for (name, word) in [
        ("MRS that the CPU executes", 0xd53b_e020), // mrs x0, cntpct_el0
        ("load that misses the TLB", 0xf940_0040),  // ldr x0, [x2]
        ("barrier", 0xd503_3bbf),                   // dmb ish
    ] {
        for (load, store, value) in [
            (LDXR_X9, STXR_X12, "register"),
            // ldxp w9, w10, [x1] and stxp w11, w12, w10, [x1]
            (0x887f_2829, 0x882b_282c, "words"),
            (0xc87f_2829, 0xc82b_282c, "doublewords"),
        ] {
            let name = format!("{name}, {value}");
            let program = repeated(&[load, word, ADD_X12_X9, store]);
            let cpu = compare(&name, Setup::at(1), &program, configure);
            assert_eq!(cpu.get_x(13), 0, "{name}: failed stores");
        }
    }
}

/// The monitor compares the size of the accesses, not their registers.
#[test]
fn a_pair_of_words_and_a_doubleword_have_the_same_size() {
    for (name, load, store, fails) in [
        ("words, then doubleword", 0x887f_2829, STXR_X12, false),
        ("doubleword, then words", LDXR_X9, 0x882b_282c, false),
        // ldxp x9, x10, [x1]
        ("doublewords, then one", 0xc87f_2829, STXR_X12, true),
        ("one, then doublewords", LDXR_X9, 0xc82b_282c, true),
    ] {
        let program = repeated(&[load, ADD_X12_X9, store]);
        for el in [0, 1] {
            let context = format!("{name}, EL{el}");
            let cpu = compare(&context, Setup::at(el), &program, configure);
            let failures = if fails { ROUNDS } else { 0 };
            assert_eq!(cpu.get_x(13), failures, "{context}: failed stores");
        }
    }
}

/// The address of the store-exclusive in the program of [`cpu_at_the_store`],
/// behind the end of the region with the load.
const STORE: u64 = CODE + 12;
const STORE_END: u64 = STORE + 4;

/// A CPU whose last load-exclusive was one of native code from `address`, after
/// a few complete sequences.
fn cpu_at_the_store(address: u64) -> AArch64Cpu {
    let program = [LDXR_X9, ADD_X12_X9, UDF, STXR_X12];
    let mut cpu = Setup::at(1).cpu(&program, true);
    cpu.set_x(1, address);
    for _ in 0..3 {
        run_until(&mut cpu, CODE + 8, "before the store");
        cpu.set_pc(STORE);
        cpu.step_system().unwrap();
        cpu.set_pc(CODE);
    }
    run_until(&mut cpu, CODE + 8, "before the store");
    cpu.set_pc(STORE);
    assert_eq!(cpu.jit.monitor.size == 8, has_native_monitor());
    cpu
}

/// Stores 0x55 exclusively to the address in X1, in native code or not.
/// Returns the status and what the memory at `physical` contains.
fn store_exclusive(cpu: &mut AArch64Cpu, native: bool, physical: u64) -> (u64, u64) {
    cpu.set_x(12, 0x55);
    if native {
        run_until(cpu, STORE_END, "store");
    } else {
        cpu.step_system().unwrap();
    }
    (cpu.get_x(11), cpu.memory.read_u64(physical).unwrap())
}

#[test]
fn the_interpreter_and_native_code_share_the_monitor() {
    const DATA: u64 = PHYSICAL + ADDRESS;
    type Change = fn(&mut AArch64Cpu);
    // (name, change, whether the store succeeds with and without a monitor of
    // native code)
    let changes: [(&str, Change, [bool; 2]); 5] = [
        ("no change", |_| {}, [true, true]),
        (
            "another value",
            |cpu| cpu.memory.write_u64(DATA, 0x77).unwrap(),
            // The monitor of `FlatMemory` ignores stores.
            [false, true],
        ),
        (
            "another address",
            |cpu| cpu.set_x(1, ADDRESS + 8),
            [false, false],
        ),
        (
            "cleared monitor",
            |cpu| cpu.clear_exclusive_monitor(),
            [false, false],
        ),
        // The reservation of the memory system survives.
        (
            "removed regions",
            |cpu| cpu.clear_jit_cache(),
            [false, true],
        ),
    ];
    for native in [false, true] {
        for (name, change, succeeds) in changes {
            let context = format!("{name}, native store {native}");
            let mut cpu = cpu_at_the_store(ADDRESS);
            change(&mut cpu);
            let physical = PHYSICAL + cpu.get_x(1);
            let before = cpu.memory.read_u64(physical).unwrap();
            let succeeds = succeeds[usize::from(!has_native_monitor())];
            let expected = if succeeds { (0, 0x55) } else { (1, before) };
            let result = store_exclusive(&mut cpu, native, physical);
            assert_eq!(result, expected, "{context}");
            // The store has cleared the monitor.
            cpu.set_pc(STORE);
            let (status, _) = store_exclusive(&mut cpu, false, physical);
            assert_eq!(status, 1, "{context}: second store");
        }
    }
}

#[test]
fn the_monitor_belongs_to_a_physical_address() {
    for native in [false, true] {
        let mut cpu = cpu_at_the_store(TARGET + 0x80);
        cpu.set_x(1, ALIAS + 0x80);
        let result = store_exclusive(&mut cpu, native, PHYSICAL + TARGET + 0x80);
        assert_eq!(result, (0, 0x55), "native store {native}");
    }
}

#[test]
fn native_code_uses_a_reservation_of_the_interpreter() {
    let program = [LDXR_X9, ADD_X12_X9, STXR_X12];
    for changed in [false, true] {
        let mut cpu = Setup::at(1).cpu(&program, true);
        configure(&mut cpu);
        for _ in 0..2 {
            cpu.step_system().unwrap();
        }
        if changed {
            cpu.set_x(1, ADDRESS + 8);
        }
        run_until(&mut cpu, CODE + 12, "store");
        assert_eq!(cpu.get_x(11), u64::from(changed), "changed {changed}");
    }
}

/// Memory whose pages have no host pointer for stores while they contain a
/// reservation, as in the emulator.
#[derive(Debug)]
struct ReservingMemory {
    ram: Box<dyn ArmMemory>,
    reserved: Option<u64>,
    /// Another thread may store at this moment.
    is_shared: bool,
}

impl ArmMemory for ReservingMemory {
    fn has_allocation_tags(&self) -> bool {
        self.ram.has_allocation_tags()
    }

    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.ram.read(address, bytes)
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        self.ram.write(address, bytes)
    }

    fn mark_exclusive(&mut self, address: u64, size: u8) {
        self.reserved = Some(address & !0xfff);
        self.ram.mark_exclusive(address, size);
    }

    fn check_exclusive(&mut self, address: u64, size: u8) -> bool {
        self.reserved = None;
        self.ram.check_exclusive(address, size)
    }

    fn clear_exclusive(&mut self) {
        self.reserved = None;
        self.ram.clear_exclusive();
    }

    fn has_unknown_writers(&self) -> bool {
        true
    }

    fn has_concurrent_writers(&self) -> bool {
        self.is_shared
    }

    fn requires_alignment(&self) -> bool {
        self.ram.requires_alignment()
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.ram.jit_ram_snapshot(address, bytes)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        if write && self.reserved == Some(page) {
            return None;
        }
        self.ram.jit_ram_page_host_ptr(page, write)
    }

    fn register_mmio(&mut self, base: u64, size: u64, handler: Box<dyn MmioHandler>) {
        self.ram.register_mmio(base, size, handler);
    }

    fn unregister_mmio(&mut self, base: u64) {
        self.ram.unregister_mmio(base);
    }
}

#[test]
fn reserved_pages_accept_the_store_exclusive_of_native_code() {
    let program = repeated(&[
        LDXR_X9,
        ADD_X12_X9,
        STXR_X12,
        back(0x3500_000b, 3), // cbnz w11, ldxr
    ]);
    let cpu = compare_undisturbed("reserving memory", Setup::at(1), &program, |cpu| {
        configure(cpu);
        install_reserving_memory(cpu);
    });
    assert_eq!(cpu.get_x(13), 0, "failed stores");
    let native = native_instructions(&cpu);
    let all = cpu.instruction_count();
    assert!(native + FEW >= all, "{native} of {all} instructions");
}

fn install_reserving_memory(cpu: &mut AArch64Cpu) {
    set_reserving_memory(cpu, true);
}

fn set_reserving_memory(cpu: &mut AArch64Cpu, is_shared: bool) {
    let ram = std::mem::replace(&mut cpu.memory, Box::new(FlatMemory::new(0, 0)));
    cpu.memory = Box::new(ReservingMemory {
        ram,
        reserved: None,
        is_shared,
    });
}

#[test]
fn a_process_has_other_code_for_its_second_thread() {
    // An AArch64 host uses its own monitor from the start.
    let program = repeated(&[LDXR_X9, ADD_X12_X9, STXR_X12]);
    let stop = CODE + 4 * program.len() as u64;
    let mut cpu = Setup::at(0).cpu(&program, true);
    configure(&mut cpu);
    set_reserving_memory(&mut cpu, false);
    run_until(&mut cpu, stop, "one thread");
    assert_eq!(cpu.get_x(13), 0, "failed stores");
    let regions = cpu.jit.multi_cache.len();
    let slow = cpu.jit.stats.as_ref().unwrap().exclusives;
    assert!(slow <= FEW, "{slow} calls for exclusive accesses");

    // The memory now has two layers, of which only the outer one is asked.
    set_reserving_memory(&mut cpu, true);
    configure(&mut cpu);
    cpu.set_pc(CODE);
    run_until(&mut cpu, stop, "two threads");
    assert_eq!(cpu.get_x(13), 0, "failed stores");
    let added = cpu.jit.multi_cache.len() - regions;
    let calls = cpu.jit.stats.as_ref().unwrap().exclusives - slow;
    assert_eq!(added > 0, !has_native_monitor(), "{added} regions");
    assert!(calls <= FEW, "{calls} calls");
}

/// Native code for x86-64 compares values, which is not enough if the CPU accesses
/// memory between both exclusive accesses. This memory cannot open granules for it, see
/// `open_granules`.
#[test]
fn only_other_accesses_need_the_monitor_of_the_memory_system() {
    const LOAD: u32 = 0xf940_0045; // ldr x5, [x2]
    // The store-exclusive is on the path for a value of 0.
    let other_path = [
        LDXR_X9,
        0xeb1f_013f, // cmp x9, xzr
        0x5400_0081, // b.ne .+16
        ADD_X12_X9,
        STXR_X12,
        0x1400_0002, // b .+8
        LOAD,
    ];
    for (name, body, passes_on) in [
        ("nothing", &[LDXR_X9, ADD_X12_X9, STXR_X12][..], false),
        ("a load", &[LDXR_X9, LOAD, STXR_X12], true),
        // ldar x5, [x2]
        ("an ordered load", &[LDXR_X9, 0xc8df_fc45, STXR_X12], true),
        // stadd x3, [x2]
        ("an atomic", &[LDXR_X9, 0xf823_005f, STXR_X12], true),
        // ld1 { v0.16b }, [x2]
        ("a vector load", &[LDXR_X9, 0x4c40_7040, STXR_X12], true),
        ("a load behind", &[LDXR_X9, STXR_X12, LOAD], false),
        ("a load on the other path", &other_path, true),
        ("CLREX and a load", &[LDXR_X9, CLREX, LOAD], false),
    ] {
        let program = repeated(body);
        let mut cpu = shared_cpu(&program);
        cpu.memory.write_u64(PHYSICAL + ADDRESS, 1).unwrap();
        cpu.set_x(11, 0);
        run_until(&mut cpu, CODE + 4 * program.len() as u64, name);
        if !has_native_monitor() {
            let calls = cpu.jit.stats.as_ref().unwrap().exclusives;
            assert_eq!(calls >= ROUNDS - FEW, passes_on, "{name}: {calls} calls");
            assert!(passes_on || calls <= FEW, "{name}: {calls} calls");
            assert_eq!(cpu.get_x(13), 0, "{name}: failed stores");
        }
    }
}

/// Another CPU stores to the location of a load-exclusive before `WFE`. That is an
/// event, also if the CPU finds the store only when it has decided to wait.
#[test]
fn a_store_before_an_event_wait_wakes_the_cpu() {
    const LIMIT: std::time::Duration = std::time::Duration::from_secs(60);
    let program = [
        LDXR_X9,
        0xd284_e204, // mov x4, #10000
        0xf100_0484, // subs x4, x4, #1
        0x54ff_ffe1, // b.ne .-4
        0xd503_205f, // wfe
        ADD_X0_1,
    ];
    let mut cpu = shared_cpu(&program);
    let page = cpu
        .memory
        .jit_ram_page_host_ptr(PHYSICAL + USER_DATA, true)
        .unwrap();
    // SAFETY: The page belongs to the memory of `cpu`, which the scope keeps, and both
    // threads use aligned atomic or guest accesses for this word.
    let data = unsafe { &*page.add((ADDRESS - USER_DATA) as usize).cast::<AtomicU64>() };
    let stop = std::sync::atomic::AtomicBool::new(false);
    let mut wakes = false;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                data.fetch_add(1, Ordering::Relaxed);
            }
        });
        // The other thread does not run all the time.
        let start = std::time::Instant::now();
        while !wakes && start.elapsed() < LIMIT {
            cpu.wfe = false;
            cpu.set_pc(CODE);
            while !cpu.wfe && cpu.get_pc() != CODE + 4 * program.len() as u64 {
                compile_here(&mut cpu);
                cpu.jit.next_entry = NextEntry::At(cpu.get_pc());
                cpu.step_system_accelerated(1 << 20).0.unwrap();
            }
            wakes = !cpu.wfe || cpu.event_pending();
        }
        stop.store(true, Ordering::Relaxed);
    });
    assert!(wakes, "the CPU waits for the next store");
}

/// `ERET` clears the monitor, also between two accesses in native code.
#[test]
fn a_store_exclusive_fails_after_an_exception_return() {
    const ERET: u32 = 0xd69f_03e0;
    const EL1H: u64 = 0x3c5;
    // The first load brings the page into the TLB.
    let program = [LDXR_X9, LDXR_X9, ERET, STXR_X12, ADD_X0_1];
    for is_shared in [false, true] {
        let context = format!("shared {is_shared}");
        let cpu = compare(&context, Setup::at(1), &program, |cpu| {
            configure(cpu);
            cpu.jit.takes_exceptions = true;
            cpu.sysregs.el1.elr = CODE + 12;
            cpu.sysregs.el1.spsr = EL1H;
            if is_shared {
                install_reserving_memory(cpu);
            }
        });
        assert_eq!(cpu.get_x(11), 1, "{context}: status");
        let stats = cpu.jit.stats.as_ref().unwrap();
        assert_eq!(
            stats.level_changes, 1,
            "{context}: native changes of the level"
        );
    }
}

/// A CPU at EL1 for `program` whose memory has other writers.
fn shared_cpu(program: &[u32]) -> AArch64Cpu {
    let mut cpu = Setup::at(1).cpu(program, true);
    configure(&mut cpu);
    install_reserving_memory(&mut cpu);
    cpu
}

/// The guest tells another thread that it has loaded exclusively, and waits
/// until that thread has stored the same value or nothing.
#[test]
fn a_store_exclusive_fails_after_another_thread_has_stored_the_same_value() {
    const TURN: u64 = ADDRESS + 0x400;
    const ATTEMPTS: u64 = 200;
    let program = [
        LDXR_X9,
        0xf900_0044, // str x4, [x2]
        0xf940_0045, // ldr x5, [x2]
        0xb5ff_ffe5, // cbnz x5, <the load of x5>
        STXR_X12,
    ];
    for stores in [true, false] {
        let mut cpu = shared_cpu(&program);
        cpu.set_x(2, TURN);
        cpu.set_x(4, 1);
        let page = cpu
            .memory
            .jit_ram_page_host_ptr(PHYSICAL + USER_DATA, true)
            .unwrap();
        cpu.memory.write_u64(PHYSICAL + TURN, 0).unwrap();
        // SAFETY: The page belongs to the memory of `cpu`, which the scope keeps,
        // and both threads use aligned atomic or guest accesses for these words.
        let [data, turn] = [ADDRESS, TURN].map(|address| unsafe {
            &*page.add((address - USER_DATA) as usize).cast::<AtomicU64>()
        });
        let mut successes = 0;
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..ATTEMPTS {
                    while turn.load(Ordering::Acquire) == 0 {
                        std::hint::spin_loop();
                    }
                    if stores {
                        data.store(data.load(Ordering::Relaxed), Ordering::Release);
                    }
                    turn.store(0, Ordering::Release);
                }
            });
            for _ in 0..ATTEMPTS {
                cpu.set_pc(CODE);
                // `ReservingMemory` never takes over, as it would after a number
                // of failures.
                cpu.jit.monitor.failures = 0;
                // The guest waits longer than one run of `run_until`.
                while cpu.get_pc() != CODE + 4 * program.len() as u64 {
                    compile_here(&mut cpu);
                    cpu.jit.next_entry = NextEntry::At(cpu.get_pc());
                    cpu.step_system_accelerated(1 << 24).0.unwrap();
                }
                successes += u64::from(cpu.get_x(11) == 0);
            }
        });
        // The monitor of `ReservingMemory` does not see the other thread.
        if stores && has_native_monitor() {
            assert_eq!(successes, 0, "an equal value was stored");
        } else {
            assert!(successes > ATTEMPTS / 2, "{successes} successes");
        }
    }
}

/// Native code replaces the value of a load-exclusive with `CAS` if no other CPU can
/// store to the memory. Without `FEAT_LSE`, that and `CASP` are loops.
#[cfg(target_arch = "aarch64")]
#[test]
fn a_host_without_compare_and_swap_has_the_same_monitor() {
    rax_smir::lower::aarch64::without_lse_for_test(|| {
        atomic_increments_of_every_size_stay_in_native_code();
        exclusive_pairs_match_the_interpreter();
        the_status_register_can_be_an_operand();
        compare_and_swap_accepts_every_pair_of_registers();
        exclusive_accesses_use_any_register();
        exclusive_accesses_with_tags_stay_in_native_code();
        a_store_exclusive_fails_after_a_store_of_another_value();
    });
}

/// A host without `FEAT_LSE` has loops for these instructions. Another thread adds to
/// the high half of the operand meanwhile. All additions count.
#[cfg(target_arch = "aarch64")]
#[test]
fn atomic_instructions_of_a_host_without_them_are_atomic() {
    const ADDITIONS: u64 = 100_000;
    const CMP_X10_X9: u32 = 0xeb09_015f;
    let programs: [(&str, bool, Vec<u32>); 3] = [
        ("LDADDAL", false, vec![0xf8e4_0025]), // ldaddal x4, x5, [x1]
        (
            "CASAL",
            false,
            vec![
                0xf940_0029, // ldr x9, [x1]
                0xaa09_03ea, // mov x10, x9
                ADD_X12_X9,
                0xc8ea_fc2c, // casal x10, x12, [x1]
                CMP_X10_X9,
                back(0x5400_0001, 5), // b.ne <the load>
            ],
        ),
        (
            "CASPAL",
            true,
            vec![
                0xa940_2c2a,          // ldp x10, x11, [x1]
                0xaa0a_03e6,          // mov x6, x10
                0xaa0b_03e7,          // mov x7, x11
                0x9100_0548,          // add x8, x10, #1
                0xaa0b_03e9,          // mov x9, x11
                0x486a_fc28,          // caspal x10, x11, x8, x9, [x1]
                0xeb06_015f,          // cmp x10, x6
                0xfa47_0160,          // ccmp x11, x7, #0, eq
                back(0x5400_0001, 8), // b.ne <the load>
            ],
        ),
    ];
    for (name, is_pair, body) in programs {
        let mut program = body;
        program.push(SUBS_X3_1);
        program.push(back(0x5400_0001, program.len()));
        let run = |cpu: &mut AArch64Cpu, additions| {
            cpu.set_pc(CODE);
            cpu.set_x(3, additions);
            while cpu.get_pc() != CODE + 4 * program.len() as u64 {
                compile_here(cpu);
                cpu.jit.next_entry = NextEntry::At(cpu.get_pc());
                cpu.step_system_accelerated(1 << 24).0.unwrap();
            }
        };
        let mut cpu = shared_cpu(&program);
        cpu.set_x(4, 1);
        let page = cpu
            .memory
            .jit_ram_page_host_ptr(PHYSICAL + USER_DATA, true)
            .unwrap();
        // SAFETY: The page belongs to the memory of `cpu`, which the scope keeps, and
        // both threads use atomic or guest accesses for these bytes.
        let cells = [0, 8].map(|offset| unsafe {
            let address = page.add((ADDRESS - USER_DATA + offset) as usize);
            &*address.cast::<AtomicU64>()
        });
        let (other, step) = if is_pair {
            (cells[1], 1)
        } else {
            (cells[0], 1 << 32)
        };
        rax_smir::lower::aarch64::without_lse_for_test(|| {
            // The page is not in the TLB yet, and the memory of this test makes an
            // atomic instruction a load and a store. The other thread starts later.
            run(&mut cpu, 1);
            let slow = slow_instructions(&cpu);
            cells.map(|cell| cell.store(0, Ordering::Relaxed));
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    for _ in 0..ADDITIONS {
                        other.fetch_add(step, Ordering::Relaxed);
                    }
                });
                run(&mut cpu, ADDITIONS);
            });
            assert_eq!(slow_instructions(&cpu), slow, "{name}: slow instructions");
        });
        let sums = cells.map(|cell| cell.load(Ordering::Relaxed));
        let expected = if is_pair {
            [ADDITIONS; 2]
        } else {
            [ADDITIONS << 32 | ADDITIONS, 0]
        };
        assert_eq!(sums, expected, "{name}");
        assert!(native_instructions(&cpu) > ADDITIONS, "{name}: native code");
    }
}

#[test]
fn a_loop_with_a_callback_between_exclusive_accesses_ends() {
    // The host loses its reservation in the callback, and a store-exclusive
    // that never succeeds would repeat the loop forever.
    for (name, word) in [
        ("MRS that the CPU executes", 0xd53b_e020), // mrs x0, cntpct_el0
        ("system register", 0xd538_c000),           // mrs x0, vbar_el1
        ("cache maintenance", 0xd50b_7b21),         // dc cvau, x1
    ] {
        let program = repeated(&[
            LDXR_X9,
            word,
            ADD_X12_X9,
            STXR_X12,
            back(0x3500_000b, 4), // cbnz w11, ldxr
        ]);
        let mut cpu = shared_cpu(&program);
        let before = cpu.mem_read_u64(ADDRESS).unwrap();
        run_until(&mut cpu, CODE + 4 * program.len() as u64, name);
        let after = cpu.mem_read_u64(ADDRESS).unwrap();
        assert_eq!(after, before.wrapping_add(ROUNDS), "{name}");
    }
}

#[test]
fn an_event_wait_after_a_native_load_exclusive_ends_at_once() {
    const WFE: u32 = 0xd503_205f;
    // No event tells the CPU that another one has stored to the address.
    let program = [LDXR_X9, WFE, ADD_X0_1];
    let mut cpu = shared_cpu(&program);
    let mut completed = 0;
    loop {
        cpu.set_pc(CODE);
        compile_here(&mut cpu);
        cpu.jit.next_entry = NextEntry::At(CODE);
        cpu.step_system_accelerated(256).0.unwrap();
        if cpu.wfe {
            break;
        }
        completed += 1;
        assert!(completed < 100, "the CPU never waits");
    }
    // The monitor of the memory system would wake it up now.
    assert_eq!(completed > 0, has_native_monitor(), "{completed} waits");
    assert_eq!(cpu.jit.monitor.in_memory, 1);
}

#[test]
fn a_reservation_in_the_memory_system_does_not_stop_native_code() {
    let program = [LDXR_X9, ADD_X12_X9, STXR_X12, ADD_X0_1];
    let mut cpu = shared_cpu(&program);
    let mut native = 0;
    for round in 0..8 {
        // The interpreter loads and native code stores, or loads again.
        cpu.set_pc(CODE);
        cpu.step_system().unwrap();
        assert_eq!(cpu.jit.monitor.in_memory, 1, "round {round}");
        if round % 2 == 0 {
            cpu.set_pc(CODE);
        }
        native = native_instructions(&cpu);
        run_until(&mut cpu, CODE + 16, "store");
        assert_eq!(cpu.get_x(11), 0, "round {round}: status");
    }
    assert!(native_instructions(&cpu) > native, "native code");
}

/// `RAX_JIT_VERIFY` runs a region a second time in the interpreter. The store of
/// a load-exclusive that is not in the region succeeds only once.
#[test]
fn verification_accepts_a_region_between_exclusive_accesses() {
    let program = [LDXR_X9, ADD_X12_X9, STXR_X12, ADD_X0_1];
    for start in 0..3 {
        for reserving in [false, true] {
            let context = format!("start {start}, reserving memory {reserving}");
            let mut cpu = Setup::at(1).cpu(&program, true);
            configure(&mut cpu);
            if reserving {
                install_reserving_memory(&mut cpu);
            }
            let before = cpu.mem_read_u64(ADDRESS).unwrap();
            for _ in 0..start {
                cpu.step_system().unwrap();
            }
            compile_here(&mut cpu);
            let mode = cpu.jit_mode_tag();
            let region = cpu.jit_lookup_multi(cpu.get_pc(), mode, false).unwrap();
            let retired = cpu.jit_run_region_verified(&region, false).attempts;
            assert_eq!(start + retired, 4, "{context}: instructions");
            assert_eq!(cpu.get_x(11), 0, "{context}: status");
            let after = cpu.mem_read_u64(ADDRESS).unwrap();
            assert_eq!(after, before.wrapping_add(1), "{context}: value");
        }
    }
}

/// The repetition of a region without exclusive accesses leaves the reservation of
/// the code in front of it to the code behind it.
#[test]
fn verification_keeps_a_reservation_for_the_code_behind_the_region() {
    let program = [LDXR_X9, ADD_X12_X9, UDF, STXR_X12];
    for reserving in [false, true] {
        let mut cpu = Setup::at(1).cpu(&program, true);
        configure(&mut cpu);
        if reserving {
            install_reserving_memory(&mut cpu);
        }
        cpu.step_system().unwrap();
        compile_here(&mut cpu);
        let mode = cpu.jit_mode_tag();
        let region = cpu.jit_lookup_multi(cpu.get_pc(), mode, false).unwrap();
        let retired = cpu.jit_run_region_verified(&region, false).attempts;
        assert_eq!(retired, 1, "reserving memory {reserving}: instructions");
        cpu.set_pc(CODE + 12);
        cpu.step_system().unwrap();
        assert_eq!(cpu.get_x(11), 0, "reserving memory {reserving}: status");
    }
}
