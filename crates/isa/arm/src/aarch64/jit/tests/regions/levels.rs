//! `SVC` from EL0 to EL1 and `ERET` back within native code, compared with the
//! interpreter at every return to the dispatcher.

use super::address_spaces::{ASID, FIRST, KERNEL, SECOND, add_processes};
use super::exceptions::{
    CALLS, ERET, FROM_LOWER, FROM_SAME, INTERRUPT_FROM_LOWER, ROUNDS, SVC, compare_calls,
    write_handler,
};
use super::*;
use rax_model_arm::aarch64::control::{hcr, spsr};
use rax_model_arm::common::cpu::CpuExit;
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// Handler of synchronous exceptions from the same exception level, which uses the
/// stack pointer of EL0.
pub(super) const FROM_SAME_USER_STACK: u64 = 0;
/// The first bursts stop at every address, which then has a region. The last one
/// contains most of the rounds.
const BUDGETS: [u64; 6] = [2, 3, 5, 7, 11, 1000];

const COUNT_CALL: u32 = 0x9100_0421; // add x1, x1, #1
const NEXT_ROUND: u32 = 0xd100_0694; // sub x20, x20, #1
const REPEAT_4: u32 = 0xb5ff_ff94; // cbnz x20, .-16
const REPEAT_5: u32 = 0xb5ff_ff74; // cbnz x20, .-20
const EOR_X2_X3: u32 = 0xca03_0042; // eor x2, x2, x3
const EOR_X3_X4: u32 = 0xca04_0063; // eor x3, x3, x4
const LOAD_X9: u32 = 0xf940_02c9; // ldr x9, [x22]
const ADD_X0_X9: u32 = 0x8b09_0000; // add x0, x0, x9
const ISB: u32 = 0xd503_3fdf;

/// `PSTATE.BTYPE` after a branch with a link.
pub(super) const BTYPE: u64 = 0b10 << 10;

/// Give `cpu` the fields of PSTATE that only some CPUs have: PAN, UAO and BTYPE.
pub(super) fn add_fields(cpu: &mut AArch64Cpu) {
    cpu.config.features |= ArmFeatures::BTI;
    cpu.sysregs.id_aa64mmfr1_el1 |= 1 << 20;
    cpu.sysregs.id_aa64mmfr2_el1 |= 1 << 4;
}

/// Changes of the exception level that native code has made.
fn native_changes(cpu: &AArch64Cpu) -> u64 {
    cpu.jit_native_level_changes()
}

/// Compares `program`, a loop at EL0 with one call in each round, and `handler`.
#[track_caller]
fn compare_loop(
    context: &str,
    setup: Setup,
    program: &[u32],
    handler: &[u32],
    configure: impl Fn(&mut AArch64Cpu),
) -> AArch64Cpu {
    let stop = CODE + 4 * program.len() as u64;
    compare_calls(context, setup, program, stop, &BUDGETS, |cpu| {
        write_handler(cpu, FROM_LOWER, handler);
        cpu.set_x(22, OTHER_DATA);
        configure(cpu);
    })
}

#[test]
fn calls_and_returns_stay_in_native_code() {
    let scalars = [SVC, ADD_X0_1, 0x8b01_0000, NEXT_ROUND, REPEAT_4];
    let own_stack = [
        0xa9bf_07e0, // stp x0, x1, [sp, #-16]!
        0xa8c1_07e0, // ldp x0, x1, [sp], #16
        COUNT_CALL,
        ERET,
    ];
    for (name, program) in [("vectors", &CALLS[..]), ("scalars", &scalars)] {
        for handler in [&own_stack[..], &[COUNT_CALL, ERET]] {
            let context = format!("{name}, handler of {} instructions", handler.len());
            let cpu = compare_loop(&context, Setup::at(0), program, handler, |_| {});
            assert_eq!(cpu.get_x(1), ROUNDS, "{context}: calls");
            let changes = native_changes(&cpu);
            assert!(changes > ROUNDS, "{context}: {changes} changes");
            let stats = cpu.jit.stats.as_ref().unwrap();
            assert!(stats.level_changes >= changes, "{context}: all changes");
            assert!(stats.hops < ROUNDS, "{context}: {} returns", stats.hops);
        }
    }
}

#[test]
fn a_call_records_its_number_and_the_flags() {
    // The handler reads what the call has saved.
    let program = [
        0xab01_0000, // adds x0, x0, x1
        0xd402_4681, // svc #0x1234
        0x9a9f_37e5, // cset x5, cs
        NEXT_ROUND,
        REPEAT_4,
    ];
    let handler = [
        0xd538_5202, // mrs x2, esr_el1
        0x8b02_0021, // add x1, x1, x2
        0xd538_4022, // mrs x2, elr_el1
        0x8b02_0021, // add x1, x1, x2
        0xd538_4002, // mrs x2, spsr_el1
        0x8b02_0021, // add x1, x1, x2
        ERET,
    ];
    let cpu = compare_loop("numbers", Setup::at(0), &program, &handler, |cpu| {
        cpu.set_x(1, 0xf000_0000_0000_0000);
    });
    assert_eq!(cpu.sysregs.el1.esr, 0x5600_1234);
    assert_eq!(cpu.sysregs.el1.elr, CODE + 8);
    assert!(native_changes(&cpu) > ROUNDS);
}

#[test]
fn native_code_restores_the_state_that_el0_can_have() {
    const ALL_MASKS: u64 = spsr::D | spsr::A | spsr::I | spsr::F;
    const FLAGS: u64 = spsr::N | spsr::Z | spsr::C | spsr::V;

    let handler = [
        0xd538_4002, // mrs x2, spsr_el1
        EOR_X2_X3,
        0xd518_4002, // msr spsr_el1, x2
        COUNT_CALL,
        ERET,
    ];
    let program = [SVC, ADD_X0_1, 0x8b01_0000, NEXT_ROUND, REPEAT_4];
    for (change, is_native) in [
        (0, true),
        (FLAGS, true),
        (spsr::C, true),
        (ALL_MASKS, true),
        (spsr::I, true),
        (spsr::SSBS, true),
        (spsr::DIT, true),
        (spsr::TCO, true),
        (FLAGS | ALL_MASKS | spsr::SSBS | spsr::DIT | spsr::TCO, true),
        (spsr::PAN, true),
        (spsr::UAO, true),
        (BTYPE, true),
        (spsr::SS, false),
        (spsr::EL1T, false),
        (spsr::EL1H, false),
    ] {
        for has_fields in [false, true] {
            let context = format!("SPSR ^ {change:#x}, all fields: {has_fields}");
            let cpu = compare_loop(&context, Setup::at(0), &program, &handler, |cpu| {
                if has_fields {
                    add_fields(cpu);
                }
                cpu.set_x(3, change);
                // A call from EL1 returns to EL0.
                write_handler(cpu, FROM_SAME, &handler);
                write_handler(cpu, FROM_SAME_USER_STACK, &handler);
            });
            assert_eq!(cpu.get_x(1), ROUNDS, "{context}: calls");
            let changes = native_changes(&cpu);
            if is_native && !(has_fields && change == BTYPE) {
                assert!(changes > ROUNDS, "{context}: {changes} changes");
            } else {
                // Native code only makes the changes without the field, and the
                // runtime makes the others for it.
                assert!(changes <= ROUNDS, "{context}: {changes} changes");
                let all = cpu.jit_level_changes();
                assert!(all > ROUNDS, "{context}: {all} changes with the runtime");
            }
        }
    }
    // A return to an illegal state raises an exception, whose handler clears it.
    let context = "SPSR ^ IL";
    let cpu = compare_loop(context, Setup::at(0), &program, &handler, |cpu| {
        cpu.set_x(3, spsr::IL);
    });
    assert_eq!(cpu.get_x(1), 2 * ROUNDS, "{context}");
}

#[test]
fn a_return_that_unmasks_an_interrupt_leaves_it_to_the_cpu() {
    // A virtual interrupt is always pending. EL0 masks it except after a call.
    let handler = [
        0xd538_4002, // mrs x2, spsr_el1
        EOR_X2_X3,
        0xd518_4002, // msr spsr_el1, x2
        COUNT_CALL,
        ERET,
    ];
    let interrupt = [
        0xd538_4002, // mrs x2, spsr_el1
        0xb279_0042, // orr x2, x2, #0x80
        0xd518_4002, // msr spsr_el1, x2
        0x9100_0718, // add x24, x24, #1
        ERET,
    ];
    let program = [SVC, ADD_X0_1, 0x8b01_0000, NEXT_ROUND, REPEAT_4];
    for (change, interrupts) in [(0, 0), (spsr::I, ROUNDS)] {
        let context = format!("SPSR ^ {change:#x}");
        let cpu = compare_loop(&context, Setup::at(0), &program, &handler, |cpu| {
            cpu.sysregs.id_aa64pfr0_el1 = 0x111;
            cpu.sysregs.hcr_el2 = hcr::RW | hcr::IMO | hcr::VI;
            cpu.daif = 2;
            cpu.set_x(3, change);
            cpu.set_x(24, 0);
            write_handler(cpu, INTERRUPT_FROM_LOWER, &interrupt);
        });
        assert_eq!(cpu.get_x(24), interrupts, "{context}: interrupts");
        assert_eq!(cpu.get_x(1), ROUNDS, "{context}: calls");
        let changes = native_changes(&cpu);
        assert!(changes > ROUNDS / 2, "{context}: {changes} changes");
    }
}

#[test]
fn a_kernel_may_use_the_stack_pointer_of_el0() {
    let handler = [
        0xd538_4102, // mrs x2, sp_el0
        0x9100_4042, // add x2, x2, #16
        0xd518_4102, // msr sp_el0, x2
        0xd500_40bf, // msr spsel, #0
        0xf940_03e9, // ldr x9, [sp]
        COUNT_CALL,
        ERET,
    ];
    let program = [SVC, 0xf940_03e9, ADD_X0_X9, NEXT_ROUND, REPEAT_4];
    let stop = CODE + 4 * program.len() as u64;
    // The change of SPSel ends a burst in each round, but the return does not.
    let cpu = compare_calls("stacks", Setup::at(0), &program, stop, &[1000], |cpu| {
        write_handler(cpu, FROM_LOWER, &handler);
        cpu.set_current_sp(STACK);
    });
    assert_eq!(cpu.current_sp(), STACK + 16 * ROUNDS);
    let changes = native_changes(&cpu);
    assert!(changes > 3 * ROUNDS / 2, "{changes} changes");
}

#[test]
fn a_call_does_not_continue_in_code_for_the_stack_pointer_of_el0() {
    // Every fourth time, the handler continues at its own address with SP_EL0. Native
    // code for that has another SPSel and does not exchange SP on its return. The
    // branch is `RET`, which clears PSTATE.BTYPE as a call does.
    let handler = [
        0xd538_4202, // mrs x2, spsel
        0xcac5_1c45, // eor x5, x2, x5, ror #7
        COUNT_CALL,
        0x9240_0427, // and x7, x1, #3
        0xd100_08e7, // sub x7, x7, #2
        0xb400_0047, // cbz x7, .+8
        ERET,
        0xd500_40bf, // msr spsel, #0
        0x10ff_ff07, // adr x7, .-32
        0xd65f_00e0, // ret x7
    ];
    let program = [SVC, ADD_X0_1, 0x8b01_0000, NEXT_ROUND, REPEAT_4];
    let stop = CODE + 4 * program.len() as u64;
    // The change of SPSel ends every burst, and the next one begins behind it.
    let cpu = compare_calls("stacks", Setup::at(0), &program, stop, &[1000], |cpu| {
        write_handler(cpu, FROM_LOWER, &handler);
        cpu.set_x(5, 0);
    });
    assert_eq!(cpu.get_x(1), ROUNDS + ROUNDS / 3, "entries of the handler");
    let changes = native_changes(&cpu);
    assert!(changes > ROUNDS, "{changes} changes");
}

/// Each call replaces a function that the caller uses in every round, and that both
/// levels have code for.
#[test]
fn a_handler_may_replace_the_code_of_its_caller() {
    const BL_TARGET: u32 = 0x9400_0000 | (TARGET >> 2) as u32;
    let program = [BL_TARGET, SVC, 0x8b01_0000, NEXT_ROUND, REPEAT_4];
    let handler = [
        0xb900_02c3, // str w3, [x22]
        EOR_X3_X4,
        COUNT_CALL,
        0xd63f_0300, // blr x24
        ERET,
    ];
    let cpu = compare_loop("replaced", Setup::at(0), &program, &handler, |cpu| {
        cpu.set_x(22, ALIAS);
        cpu.set_x(24, TARGET);
        cpu.set_x(3, ADD_X0_16.into());
        cpu.set_x(4, u64::from(ADD_X0_16 ^ ADD_X0_1));
    });
    assert_eq!(cpu.get_x(1), ROUNDS, "calls");
    // Both levels call the function once in a round, and X1 is added as well.
    let functions = 2 * (ROUNDS / 2) * (1 + 16);
    assert_eq!(cpu.get_x(0), functions + ROUNDS * (ROUNDS + 1) / 2);
    assert_ne!(native_changes(&cpu), 0);
}

#[test]
fn a_return_goes_where_elr_says() {
    let handler = [
        0xd538_4022, // mrs x2, elr_el1
        EOR_X2_X3,
        0xd518_4022, // msr elr_el1, x2
        COUNT_CALL,
        ERET,
    ];
    let program = [SVC, ADD_X0_1, 0x8b01_0000, NEXT_ROUND, REPEAT_4];
    const TCR_TBI0: u64 = 1 << 37;
    for (change, controls, faults) in [
        (0, 0, false),
        // The return skips the additions.
        (8, 0, false),
        // A tag, which the return removes only if the address space permits it.
        (0x5a << 56, TCR_TBI0, false),
        (0x5a << 56, 0, true),
        // The fault of a misaligned PC, and of the unmapped upper half.
        (2, 0, true),
        (0xffff << 48, 0, true),
    ] {
        let context = format!("ELR ^ {change:#x}, TCR | {controls:#x}");
        let cpu = compare_loop(&context, Setup::at(0), &program, &handler, |cpu| {
            cpu.set_x(3, change);
            cpu.sysregs.el1.tcr |= controls;
            cpu.update_mmu_config();
        });
        // The handler of the fault repairs the address.
        let calls = if faults { 2 * ROUNDS } else { ROUNDS };
        assert_eq!(cpu.get_x(1), calls, "{context}: calls");
        assert!(native_changes(&cpu) > ROUNDS, "{context}: native");
    }
}

#[test]
fn every_change_clears_the_exclusive_monitor_and_a_return_sets_the_event() {
    let program = [
        0xc85f_7ec5, // ldxr x5, [x22]
        SVC,
        0xc806_7ec5, // stxr w6, x5, [x22]
        0x8b06_00e7, // add x7, x7, x6
        0xd503_205f, // wfe
        NEXT_ROUND,
        0xb5ff_ff54, // cbnz x20, .-24
    ];
    let handler = [COUNT_CALL, ERET];
    let cpu = compare_loop("monitor", Setup::at(0), &program, &handler, |cpu| {
        cpu.set_x(7, 0);
    });
    assert_eq!(cpu.get_x(7), ROUNDS, "stores that fail");
    // Without an event, WFE of EL0 would trap here.
    assert_eq!(cpu.get_x(1), ROUNDS, "calls");
    assert!(native_changes(&cpu) > ROUNDS);
}

#[test]
fn each_level_uses_its_own_permissions() {
    let program = [
        SVC,
        0xf940_02e6, // ldr x6, [x23]
        LOAD_X9,
        ADD_X0_X9,
        NEXT_ROUND,
        REPEAT_5,
    ];
    // Reads and writes the page of the kernel. The access of EL0 faults, and the
    // handler skips it.
    let handler = [
        0xf940_02e5, // ldr x5, [x23]
        0xf840_0ac7, // ldtr x7, [x22]
        0xf900_06e5, // str x5, [x23, #8]
        0xd538_5202, // mrs x2, esr_el1
        0xd35a_fc42, // lsr x2, x2, #26
        0xf100_545f, // cmp x2, #0x15
        0x5400_0080, // b.eq .+16
        0xd538_4022, // mrs x2, elr_el1
        0x9100_1042, // add x2, x2, #4
        0xd518_4022, // msr elr_el1, x2
        COUNT_CALL,
        ERET,
    ];
    let cpu = compare_loop("permissions", Setup::at(0), &program, &handler, |cpu| {
        cpu.set_x(23, KERNEL_DATA);
        cpu.set_x(6, 0x66);
    });
    assert_eq!(cpu.get_x(6), 0x66, "EL0 has read the page of the kernel");
    assert_eq!(cpu.get_x(1), 2 * ROUNDS, "calls and faults");
    assert!(native_changes(&cpu) > ROUNDS);
}

#[test]
fn a_handler_may_change_what_the_levels_use() {
    const VBAR: u32 = 0xd518_c003; // msr vbar_el1, x3
    const CPACR: u32 = 0xd518_1043; // msr cpacr_el1, x3
    const SCTLR: u32 = 0xd518_1003; // msr sctlr_el1, x3
    /// `SCTLR_EL1.E0E`: EL0 has big-endian data.
    const E0E: u64 = 1 << 24;
    /// `SCTLR_EL1.A`: every misaligned access faults.
    const CHECKS_ALIGNMENT: u64 = 1 << 1;

    let ordinary = Setup::at(0).sctlr;
    let loads = [SVC, LOAD_X9, ADD_X0_X9, NEXT_ROUND, REPEAT_4];
    for (name, write, program, values, calls) in [
        ("VBAR", VBAR, &CALLS[..], [VECTORS + 0x800, VECTORS], ROUNDS),
        // The vector instruction traps in every round, and is repeated.
        ("CPACR", CPACR, &CALLS, [1 << 20, 3 << 20], 2 * ROUNDS),
        ("E0E", SCTLR, &loads, [ordinary | E0E, ordinary], ROUNDS),
        (
            "A",
            SCTLR,
            &loads,
            [ordinary | CHECKS_ALIGNMENT, ordinary],
            ROUNDS,
        ),
    ] {
        let handler = [write, ISB, EOR_X3_X4, COUNT_CALL, ERET];
        let cpu = compare_loop(name, Setup::at(0), program, &handler, |cpu| {
            cpu.set_x(3, values[0]);
            cpu.set_x(4, values[0] ^ values[1]);
            cpu.set_x(2, 0);
            // With the second vectors, another register counts as well.
            let second = [write, ISB, EOR_X3_X4, 0x9100_0442, COUNT_CALL, ERET];
            write_handler(cpu, 0x800 + FROM_LOWER, &second);
        });
        assert_eq!(cpu.get_x(1), calls, "{name}: calls");
        if name == "VBAR" {
            assert_eq!(cpu.get_x(2), ROUNDS / 2, "calls with the other vectors");
            assert!(native_changes(&cpu) > ROUNDS, "{name}: native");
        }
    }
}

#[test]
fn a_kernel_in_the_upper_half_switches_between_processes() {
    let program = [SVC, LOAD_X9, ADD_X0_X9, NEXT_ROUND, REPEAT_4];
    let handler = [
        0xd518_2003, // msr ttbr0_el1, x3
        ISB,
        EOR_X3_X4,
        COUNT_CALL,
        ERET,
    ];
    // The pages of the kernel are global, unlike those of a process, so that they stay
    // when the ASID changes.
    const KERNEL_TABLES: u64 = 0x6_8000;
    let cpu = compare_loop("processes", Setup::at(0), &program, &handler, |cpu| {
        add_processes(cpu);
        let tables = [0, 1, 2, 3].map(|level| KERNEL_TABLES + 0x1000 * level);
        for pair in tables.windows(2) {
            cpu.memory.write_u64(pair[0], pair[1] | 0b11).unwrap();
        }
        let vectors = (PHYSICAL + VECTORS) | PAGE | READ_ONLY;
        let entry = tables[3] + (VECTORS >> 12) * 8;
        cpu.memory.write_u64(entry, vectors).unwrap();
        cpu.sysregs.el1.ttbr1 = KERNEL_TABLES;
        cpu.sysregs.el1.vbar = KERNEL + VECTORS;
        cpu.sysregs.el1.ttbr0 = 1 << ASID | FIRST;
        cpu.update_mmu_config();
        cpu.invalidate_cached_translations();
        cpu.set_x(3, 2 << ASID | SECOND);
        cpu.set_x(4, 3 << ASID | FIRST ^ SECOND);
    });
    let word = |page: u64| cpu.memory.read_u64(PHYSICAL + page).unwrap();
    // The processes map the page to different ones.
    let both = word(OTHER_DATA).wrapping_add(word(USER_DATA));
    assert_eq!(cpu.get_x(0), both.wrapping_mul(ROUNDS / 2));
    assert!(native_changes(&cpu) > ROUNDS, "{}", native_changes(&cpu));
}

#[test]
fn a_kernel_changes_the_keys_of_its_processes() {
    let program = [
        SVC,
        0xdac1_0509, // pacib x9, x8
        0xcac0_1d20, // eor x0, x9, x0, ror #7
        0xdac1_1509, // autib x9, x8
        NEXT_ROUND,
        REPEAT_5,
    ];
    let handler = [
        0xd518_214a, // msr apibkeylo_el1, x10
        0xca0b_014a, // eor x10, x10, x11
        0xdac1_05ac, // pacib x12, x13
        0xcac0_1d80, // eor x0, x12, x0, ror #7
        0xdac1_15ac, // autib x12, x13
        COUNT_CALL,
        ERET,
    ];
    for setup in super::pauth::setups() {
        if setup.el != 0 || setup.guarded {
            continue;
        }
        let cpu = compare_loop("keys", setup, &program, &handler, |cpu| {
            super::pauth::configure(cpu, Default::default());
            cpu.set_x(9, OTHER_DATA);
            cpu.set_x(12, USER_DATA);
        });
        assert_eq!(cpu.get_x(9), OTHER_DATA, "authenticated");
        assert_eq!(cpu.get_x(1), ROUNDS, "calls");
        assert!(native_changes(&cpu) > ROUNDS, "{}", native_changes(&cpu));
    }
}

#[test]
fn native_changes_need_an_ordinary_state() {
    const TGE: u64 = 1 << 27;
    const E0E: u64 = 1 << 24;

    type Change = fn(&mut AArch64Cpu);
    let cases: [(&str, u8, bool, Change); 18] = [
        ("EL0", 0, true, |_| {}),
        ("EL1", 1, true, |_| {}),
        ("EL1 with SP_EL0", 1, true, |cpu| cpu.sp_sel = false),
        ("PAN and UAO at EL0", 0, true, |cpu| {
            add_fields(cpu);
            (cpu.pan, cpu.uao) = (true, true);
        }),
        ("PAN and UAO at EL1", 1, true, |cpu| {
            add_fields(cpu);
            (cpu.pan, cpu.uao) = (true, true);
        }),
        ("no change lately", 0, false, |cpu| {
            cpu.jit_end_levels(false)
        }),
        ("PAN of a CPU without it", 1, false, |cpu| cpu.pan = true),
        ("UAO of a CPU without it", 0, false, |cpu| cpu.uao = true),
        ("PSTATE.IL", 0, false, |cpu| cpu.il = true),
        ("PSTATE.SS", 1, false, |cpu| cpu.ss = true),
        ("EL2", 2, false, |_| {}),
        ("calls to EL2", 0, false, |cpu| {
            cpu.sysregs.id_aa64pfr0_el1 = 0x111;
            cpu.sysregs.hcr_el2 |= TGE;
        }),
        ("an EL0 without a TLB", 1, false, |cpu| {
            cpu.sysregs.el1.sctlr |= E0E
        }),
        ("an embedder that handles calls", 0, false, |cpu| {
            cpu.jit.takes_exceptions = false
        }),
        ("a burst of a process", 0, false, |cpu| {
            cpu.jit.multi_block_user_mode = true
        }),
        ("verification", 0, false, |cpu| {
            cpu.jit.verify_mem_undo = Some(Vec::new())
        }),
        ("a recorder", 0, false, |cpu| cpu.attempts.set(true)),
        ("a recorder that waits", 0, false, |cpu| {
            cpu.attempts.pause()
        }),
    ];
    for (name, el, opens, change) in cases {
        let mut cpu = Setup::at(el).cpu(&CALLS, true);
        cpu.sp_sel = el != 0;
        cpu.jit.takes_exceptions = true;
        cpu.jit_arm_fast_tlb(&mut Aarch64GuestRegs::default(), true);
        cpu.jit_want_levels();
        change(&mut cpu);
        let state = (cpu.pstate_bits(), cpu.get_pc());
        cpu.jit_open_levels();
        assert_eq!(!cpu.jit_levels_are_closed(), opens, "{name}");
        assert_eq!((cpu.pstate_bits(), cpu.get_pc()), state, "{name}: state");
        cpu.jit_close_levels();
        assert!(cpu.jit_levels_are_closed(), "{name}: closed");
    }
}

#[test]
fn a_process_leaves_its_calls_to_the_embedder() {
    // The regions are those of a CPU that takes its exceptions itself.
    let mut cpu = compare_loop("calls", Setup::at(0), &CALLS, &[COUNT_CALL, ERET], |_| {});
    let changes = native_changes(&cpu);
    cpu.jit_want_levels();
    let mut run = |cpu: &mut AArch64Cpu, retired: u64, stop: u64| {
        cpu.set_pc(CODE + 4);
        cpu.set_x(20, 5);
        compile_here(cpu);
        let burst = cpu.run_user_jit_burst(100, true).expect("native code");
        assert_eq!((burst.0, cpu.get_pc()), (retired, stop));
        assert_eq!(cpu.current_el, 0);
        burst.1
    };
    for _ in 0..3 {
        let exit = run(&mut cpu, 5, CODE);
        assert!(exit.is_none(), "{exit:?}");
    }

    // No region of a process has a call. The burst ends with it.
    cpu.jit.takes_exceptions = false;
    cpu.clear_jit_cache();
    for _ in 0..3 {
        let exit = run(&mut cpu, 6, CODE + 4);
        assert!(matches!(exit, Some(Ok(CpuExit::Svc(0)))), "{exit:?}");
        assert_eq!(cpu.accelerated_exit_pc(), CODE);
    }
    assert_eq!(native_changes(&cpu), changes);
}
