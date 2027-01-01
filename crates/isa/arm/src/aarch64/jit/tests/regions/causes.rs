//! What leaves native code for the interpreter, and what only calls the CPU for a page
//! and stays. See [`InterpretCause`] and [`CalloutCause`].

use super::cached_translations::cluster;
use super::encodings::permit_vectors;
use super::exceptions::{DEVICE, DEVICE_MEMORY};
use super::*;
use crate::aarch64::jit::interpreted::{CalloutCause, InterpretCause};
use rax_model_arm::common::cpu::CpuExit;

const DATA: u64 = USER_DATA + 0x140;
/// `cmp x0, #3`, for flags that a call has to keep.
const CMP_X0_3: u32 = 0xf100_0c1f;
/// `cset x7, mi`.
const CSET_X7_MI: u32 = 0x9a9f_57e7;
const LDAR: u32 = 0xc8df_fc25; // ldar x5, [x1]
const STLR: u32 = 0xc89f_fc25; // stlr x5, [x1]
const FADD_D0: u32 = 0x1e60_2800; // fadd d0, d0, d0

/// An access that has no callback of its own, so that native code leaves it to the
/// interpreter if it cannot make it.
struct Access {
    word: u32,
    stores: bool,
    unprivileged: bool,
    name: &'static str,
}

const fn access(word: u32, stores: bool, name: &'static str) -> Access {
    Access {
        word,
        stores,
        unprivileged: false,
        name,
    }
}

const ACCESSES: [Access; 14] = [
    access(LDAR, false, "ldar x5, [x1]"),
    access(0x08df_fc25, false, "ldarb w5, [x1]"),
    access(STLR, true, "stlr x5, [x1]"),
    access(0x089f_fc25, true, "stlrb w5, [x1]"),
    access(0x4c40_7022, false, "ld1 {v2.16b}, [x1]"),
    access(0x4cdf_a022, false, "ld1 {v2.16b, v3.16b}, [x1], #32"),
    access(0x4c9f_7022, true, "st1 {v2.16b}, [x1], #16"),
    access(0x4d60_c822, false, "ld2r {v2.4s, v3.4s}, [x1]"),
    access(0x4d00_8422, true, "st1 {v2.d}[1], [x1]"),
    access(0xd50b_7421, true, "dc zva, x1"),
    // SVE, with the first predicate for all elements.
    access(0xa400_a022, false, "ld1b {z2.b}, p0/z, [x1]"),
    access(0xe400_e022, true, "st1b {z2.b}, p0, [x1]"),
    Access {
        unprivileged: true,
        ..access(0xf840_0825, false, "ldtr x5, [x1]")
    },
    Access {
        unprivileged: true,
        ..access(0xf800_0825, true, "sttr x5, [x1]")
    },
];

fn setup() -> Setup {
    Setup {
        features: ArmFeatures::armv9_2_base(),
        ..Setup::at(1)
    }
}

fn configure(cpu: &mut AArch64Cpu, address: u64) {
    permit_vectors(cpu);
    // MAIR_EL1.Attr1 is zero, which is Device-nGnRnE.
    let device = (PHYSICAL + DEVICE) | PAGE | READ_WRITE | DEVICE_MEMORY;
    map_page(cpu.memory.as_mut(), DEVICE, device);
    cpu.sysregs.el1.mair = 0x00ff;
    cpu.update_mmu_config();
    cpu.sve_p[0] = u32::MAX;
    cpu.set_x(1, address);
}

/// Callouts of native code, by their causes.
#[track_caller]
fn assert_callouts(cpu: &AArch64Cpu, expected: &[(CalloutCause, u64)], context: &str) {
    let stats = cpu.jit.stats.as_ref().unwrap();
    let mut others = stats.fallback_instructions;
    for &(cause, count) in expected {
        assert_eq!(stats.callouts(cause), count, "{context}: {}", cause.name());
        others -= count;
    }
    assert_eq!(others, 0, "{context}: other callouts");
}

/// Calls of native code for the page of an access that it then made itself.
fn page_calls(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().access_calls
}

#[test]
fn native_code_makes_an_access_whose_page_was_missing() {
    for Access { word, name, .. } in ACCESSES {
        let program = [CMP_X0_3, word, CSET_X7_MI, word, ADD_X0_1];
        let cpu = compare(name, setup(), &program, |cpu| configure(cpu, DATA));
        assert!(!took_exception(&cpu), "{name}");
        assert_callouts(&cpu, &[], name);
        assert_eq!(page_calls(&cpu), 1, "{name}: calls for the page");
        assert_eq!(native_instructions(&cpu), 5, "{name}: native");
        assert_eq!(cpu.get_x(7), 1, "{name}: flags");
    }
}

/// The interpreter raises the exception, and nothing of the instruction has happened.
#[test]
fn a_page_without_the_permission_faults_as_in_the_interpreter() {
    for access in ACCESSES {
        for (page, permits_loads) in [
            (UNMAPPED, false),
            (USER_READ_ONLY, true),
            (KERNEL_DATA, true),
        ] {
            let name = format!("{} at {page:#x}", access.name);
            let program = [CMP_X0_3, access.word, CSET_X7_MI];
            let configure = |cpu: &mut AArch64Cpu| configure(cpu, page + 0x140);
            let cpu = compare(&name, setup(), &program, configure);
            let permitted = match page {
                KERNEL_DATA => !access.unprivileged,
                _ => permits_loads && !access.stores,
            };
            assert_eq!(took_exception(&cpu), !permitted, "{name}");
            if permitted {
                continue;
            }
            assert_callouts(&cpu, &[(CalloutCause::Exception, 1)], &name);
            assert_eq!(page_calls(&cpu), 0, "{name}: calls for the page");
            assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{name}: ELR");
            assert_eq!(cpu.sysregs.el1.far, page + 0x140, "{name}: FAR");
        }
    }
}

/// The TLB gets no such page, so native code does not try these accesses again.
#[test]
fn the_interpreter_makes_the_accesses_that_need_the_memory_system() {
    // blr x6; add x0, x0, #1. The call compiles the code in `TARGET`.
    let after_a_call = |word| [BLR_X6, word, word, ADD_X0_1];
    for Access {
        word, stores, name, ..
    } in ACCESSES
    {
        let cpu = compare(name, setup(), &after_a_call(word), |cpu| {
            configure(cpu, DEVICE + 0x140);
            cpu.set_x(6, TARGET);
        });
        if took_exception(&cpu) {
            // DC ZVA of a device.
            assert_callouts(&cpu, &[(CalloutCause::Exception, 1)], name);
        } else {
            assert_callouts(&cpu, &[(CalloutCause::Device, 2)], name);
        }
        if !stores {
            continue;
        }
        let context = format!("{name} to a page with code");
        let cpu = compare(&context, setup(), &after_a_call(word), |cpu| {
            configure(cpu, ALIAS + 0x140);
            cpu.set_x(6, TARGET);
        });
        assert!(!took_exception(&cpu), "{context}");
        // The first store discards the code, so the second one is native.
        assert_callouts(&cpu, &[(CalloutCause::CodePage, 1)], &context);
    }
}

#[test]
fn an_access_that_finds_its_page_is_not_tried_again() {
    // ldtr x5, [x1] between two pages, and ldar x5, [x1] between two doublewords.
    for (word, address, name) in [
        (0xf840_0825, OTHER_DATA - 4, "two pages"),
        (LDAR, DATA + 4, "alignment"),
    ] {
        for has_page in [false, true] {
            let context = format!("{name}, page present: {has_page}");
            let program = [
                0xf940_0043, // ldr x3, [x2]
                word,
                ADD_X0_1,
            ];
            let cpu = compare(&context, setup(), &program, |cpu| {
                configure(cpu, address);
                let page = if has_page { address } else { KERNEL_DATA };
                cpu.set_x(2, page & !0xfff);
            });
            let cause = if took_exception(&cpu) {
                CalloutCause::Exception
            } else {
                CalloutCause::OtherAccess
            };
            assert_callouts(&cpu, &[(cause, 1)], &context);
        }
    }
}

/// Every 64 stores that reach the memory system because some CPU once had a reservation
/// in the page, native code may use the page again.
#[test]
fn ordered_stores_return_to_native_code_after_a_reservation() {
    const STORES: u64 = 100;
    const BEFORE: u64 = 63;
    let program = [
        STLR,
        0xf100_0463, // subs x3, x3, #1
        0x54ff_ffc1, // b.ne .-8
    ];
    for is_reserved in [false, true] {
        let context = format!("reserved: {is_reserved}");
        let [mut cpu, mut other] = cluster(&program);
        cpu.set_x(1, DATA);
        cpu.set_x(3, STORES);
        // The stores do not clear a reservation of another doubleword.
        other.jit_read_exclusive(DATA + 0x200, 8).unwrap();
        cpu.memory.mark_exclusive(PHYSICAL + DATA + 0x200, 8);
        if !is_reserved {
            cpu.memory.clear_exclusive();
        }
        run_until(&mut cpu, CODE + 12, &context);
        let observed = if is_reserved { STORES } else { BEFORE };
        assert_callouts(&cpu, &[(CalloutCause::ObservedPage, observed)], &context);
        let calls = u64::from(!is_reserved);
        assert_eq!(page_calls(&cpu), calls, "{context}: calls for the page");
    }
}

/// Native code ends in front of an instruction that the program may not execute, and does
/// not leave the code around it to the interpreter.
#[test]
fn an_instruction_without_permission_does_not_keep_its_region_from_running() {
    let program = [ADD_X0_1, ADD_X0_1, FADD_D0, ADD_X0_1];
    let cpu = compare("fadd d0, d0, d0", setup(), &program, |cpu| {
        cpu.sysregs.el1.cpacr = 0;
    });
    assert!(took_exception(&cpu));
    assert_eq!(cpu.sysregs.el1.elr, CODE + 8);
    assert_eq!(native_instructions(&cpu), 2);
}

/// The dispatcher's reasons for the instruction at the PC.
#[test]
fn the_dispatcher_tells_why_it_interprets() {
    const LOAD_X9: u32 = 0xf940_0029; // ldr x9, [x1]
    let program = [ADD_X0_1, LOAD_SP_8, LOAD_X9, FADD_D0, ADD_X0_1];
    type Prepare = fn(&mut AArch64Cpu);
    let compiled: Prepare = compile_here;
    let cases: [(InterpretCause, Prepare, u64); 7] = [
        (InterpretCause::Cold, |_| (), 256),
        (InterpretCause::Budget, compiled, 3),
        (InterpretCause::Budget, |_| (), 1),
        (
            InterpretCause::StackAlignment,
            |cpu| {
                compile_here(cpu);
                cpu.set_current_sp(STACK + 0x808);
            },
            256,
        ),
        (
            // The instruction raises an exception, so it is in no region.
            InterpretCause::Uncompiled,
            |cpu| {
                cpu.sysregs.el1.cpacr = 0;
                cpu.set_pc(CODE + 12);
                assert!(cpu.jit_promote_head(cpu.jit_mode_tag()).is_none());
            },
            256,
        ),
        (
            InterpretCause::State,
            |cpu| {
                compile_here(cpu);
                cpu.set_breakpoint(CODE + 0x100).unwrap();
            },
            256,
        ),
        (
            InterpretCause::Off,
            |cpu| {
                compile_here(cpu);
                cpu.set_jit_enabled(false);
            },
            256,
        ),
    ];
    for (cause, prepare, budget) in cases {
        let name = cause.name();
        let mut cpu = Setup::at(1).cpu(&program, true);
        permit_vectors(&mut cpu);
        cpu.set_x(1, DATA);
        prepare(&mut cpu);
        cpu.jit.next_entry = NextEntry::At(cpu.get_pc());
        let (outcome, attempts) = cpu.step_system_accelerated(budget);
        assert!(matches!(outcome, Ok(CpuExit::Continue)), "{name}");
        assert_eq!(attempts, 1, "{name}");
        let stats = cpu.jit.stats.as_ref().unwrap();
        assert_eq!(stats.interpreted(cause), 1, "{name}");
        assert_eq!(stats.native_instructions, 0, "{name}: native");
    }
}
