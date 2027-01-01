//! Bursts of native code that go on after `SVC` and `ERET`, compared with the
//! interpreter at every return to the dispatcher.

use std::sync::atomic::Ordering;

use super::*;

pub(super) const SVC: u32 = 0xd400_0001;
pub(super) const ERET: u32 = 0xd69f_03e0;
/// Handler of synchronous exceptions from the same exception level with its own
/// stack pointer.
pub(super) const FROM_SAME: u64 = 0x200;
/// Handler of synchronous exceptions from a lower exception level.
pub(super) const FROM_LOWER: u64 = 0x400;
/// Handler of interrupts from the same exception level.
pub(super) const INTERRUPT: u64 = 0x280;
/// Handler of interrupts from a lower exception level.
pub(super) const INTERRUPT_FROM_LOWER: u64 = 0x480;
pub(super) const ROUNDS: u64 = 40;

/// `svc #0`, some arithmetic and `cbnz x20, .-20`.
pub(super) const CALLS: [u32; 6] = [
    SVC,
    ADD_X0_1,
    0x4e20_8421, // add v1.16b, v1.16b, v0.16b
    0x8b01_0000, // add x0, x0, x1
    0xd100_0694, // sub x20, x20, #1
    0xb5ff_ff74, // cbnz x20, .-20
];
/// Counts calls in X1 and uses the stack of EL1.
const HANDLER: [u32; 5] = [
    0xa9bf_07e0, // stp x0, x1, [sp, #-16]!
    0xa9c0_07e0, // ldp x0, x1, [sp, #0]!
    0x9100_43ff, // add sp, sp, #16
    0x9100_0421, // add x1, x1, #1
    ERET,
];

pub(super) fn write_handler(cpu: &mut AArch64Cpu, offset: u64, words: &[u32]) {
    for (index, &word) in words.iter().enumerate() {
        let address = PHYSICAL + VECTORS + offset + 4 * index as u64;
        cpu.memory.write_u32(address, word).unwrap();
    }
}

/// Runs `program` in native code and in the interpreter until the PC is `stop`.
/// Returns the CPU with native code.
#[track_caller]
pub(super) fn compare_calls(
    context: &str,
    setup: Setup,
    program: &[u32],
    stop: u64,
    budgets: &[u64],
    configure: impl Fn(&mut AArch64Cpu),
) -> AArch64Cpu {
    let [mut native, mut direct] = [true, false].map(|jit| {
        let mut cpu = setup.cpu(program, jit);
        cpu.sp_el[1] = STACK + 0x400;
        cpu.sysregs.el1.cpacr = 3 << 20;
        cpu.set_x(1, 0);
        cpu.set_x(20, ROUNDS);
        cpu.daif = 0;
        write_handler(&mut cpu, FROM_LOWER, &HANDLER);
        configure(&mut cpu);
        cpu
    });
    for call in 0..10_000 {
        let pc = native.get_pc();
        if pc == stop {
            return native;
        }
        compile_here(&mut native);
        native.jit.next_entry = NextEntry::At(pc);
        let budget = budgets[call % budgets.len()];
        let (outcome, attempts) = native.step_system_accelerated(budget);
        outcome.unwrap();
        for _ in 0..attempts {
            direct.step_system().unwrap();
        }
        let context = format!("{context}, call {call} at {pc:#x} with {attempts} attempts");
        assert_same_state(&native, &direct, &context);
        assert_eq!(native.sp_el, direct.sp_el, "{context}: stack pointers");
        let higher_levels = |cpu: &AArch64Cpu| {
            [2, 3].map(|level| {
                let bank = cpu.sysregs.bank(level);
                (bank.elr, bank.spsr, bank.esr, bank.far)
            })
        };
        assert_eq!(
            higher_levels(&native),
            higher_levels(&direct),
            "{context}: EL2 and EL3"
        );
        let event = |cpu: &AArch64Cpu| cpu.event_register.load(Ordering::Relaxed);
        assert_eq!(event(&native), event(&direct), "{context}: event");
        let counter = |cpu: &AArch64Cpu| cpu.sysregs.cntpct_el0;
        assert_eq!(counter(&native), counter(&direct), "{context}: counter");
    }
    panic!("{context}: no end, PC = {:#x}", native.get_pc());
}

fn level_changes(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().level_changes
}

#[test]
fn a_system_call_and_its_return_stay_in_a_burst() {
    let stop = CODE + 4 * CALLS.len() as u64;
    // The first steps are short enough to stop at every address, which then has
    // a region.
    let budgets = [2, 3, 5, 7, 11, 400];
    let cpu = compare_calls("calls", Setup::at(0), &CALLS, stop, &budgets, |_| {});
    assert_eq!(cpu.get_x(1), ROUNDS, "calls");
    assert!(level_changes(&cpu) > ROUNDS, "{}", level_changes(&cpu));
    let stats = cpu.jit.stats.as_ref().unwrap();
    assert!(stats.bursts < ROUNDS, "{} bursts", stats.bursts);
}

/// Lets the physical timer of EL1 interrupt `cpu` after `deadline` instructions.
/// The handler at `offset` counts in X2.
pub(super) fn start_timer(cpu: &mut AArch64Cpu, offset: u64, deadline: u64) {
    let handler = [
        0x9100_0442, // add x2, x2, #1
        0xd51b_e23f, // msr cntp_ctl_el0, xzr
        ERET,
    ];
    write_handler(cpu, offset, &handler);
    // The timer interrupts the CPU without an interrupt controller.
    cpu.gic = None;
    cpu.set_x(2, 0);
    cpu.sysregs.cntp_ctl_el0 = 1;
    cpu.sysregs.cntp_cval_el0 = deadline * AArch64Cpu::TIMER_TICKS_PER_INSN;
}

#[test]
fn a_return_that_unmasks_a_pending_interrupt_ends_the_burst() {
    // The timer fires in the handler of a call, which masks it.
    for deadline in 0..60 {
        let context = format!("deadline {deadline}");
        let stop = CODE + 4 * CALLS.len() as u64;
        let budgets = [2, 3, 5, 400];
        let cpu = compare_calls(&context, Setup::at(0), &CALLS, stop, &budgets, |cpu| {
            start_timer(cpu, INTERRUPT_FROM_LOWER, deadline);
            cpu.set_x(20, 12);
        });
        assert_eq!(cpu.get_x(2), 1, "{context}: interrupts");
    }
}

#[test]
fn native_code_unmasks_interrupts_that_are_not_pending() {
    for (clear, name) in [
        (0xd503_42ff, "msr daifclr, #2"),
        (0xd503_4fff, "msr daifclr, #15"),
        (0xd51b_4223, "msr daif, x3"),
        (0xd51b_423f, "msr daif, xzr"),
    ] {
        let program = [
            ADD_X0_1,
            0xd503_42df, // msr daifset, #2
            0xd53b_4224, // mrs x4, daif
            ADD_X0_1,
            0xd503_41ff, // msr daifclr, #1
            0xd51b_4224, // msr daif, x4
            clear,
            0xd53b_4225, // mrs x5, daif
            0xd100_0694, // sub x20, x20, #1
            0xb5ff_fef4, // cbnz x20, .-36
        ];
        let stop = CODE + 4 * program.len() as u64;
        let retired = ROUNDS * program.len() as u64;
        for deadline in (0..40).chain([retired - 1, 2 * retired]) {
            let context = format!("{name}, deadline {deadline}");
            let cpu = compare_calls(&context, Setup::at(1), &program, stop, &[400, 3], |cpu| {
                start_timer(cpu, INTERRUPT, deadline);
                cpu.set_x(3, 0x8000_0000_0000_0200);
            });
            assert_eq!(cpu.get_x(2), u64::from(deadline < retired), "{context}");
            let stats = cpu.jit.stats.as_ref().unwrap();
            if deadline > retired {
                assert_eq!(stats.helped_instructions, 0, "{context}: helped");
                assert_eq!(stats.native_instructions, retired, "{context}: native");
            }
        }
    }
}

/// A page of a device, which the setup leaves unmapped.
pub(super) const DEVICE: u64 = 0x9000;
/// `AttrIndx` 1 of a page descriptor.
pub(super) const DEVICE_MEMORY: u64 = 1 << 2;
/// Skips the instruction that faulted and counts in X1.
pub(super) const SKIP: [u32; 5] = [
    0xd538_4022, // mrs x2, elr_el1
    0x9100_1042, // add x2, x2, #4
    0xd518_4022, // msr elr_el1, x2
    0x9100_0421, // add x1, x1, #1
    ERET,
];

/// Three accesses in a loop, of which `access` uses the address in X21.
fn accesses(access: u32) -> [u32; 6] {
    [
        0xf940_02c9, // ldr x9, [x22]
        access,
        0xf900_06c0, // str x0, [x22, #8]
        ADD_X0_1,
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_ff74, // cbnz x20, .-20
    ]
}

/// Prepares `cpu` for [`accesses`] to `page`.
fn provide_pages(cpu: &mut AArch64Cpu, page: u64) {
    let device = (PHYSICAL + DEVICE) | PAGE | READ_WRITE | DEVICE_MEMORY;
    map_page(cpu.memory.as_mut(), DEVICE, device);
    cpu.sysregs.el1.mair = 0x00ff;
    cpu.update_mmu_config();
    write_handler(cpu, FROM_LOWER, &SKIP);
    write_handler(cpu, FROM_SAME, &SKIP);
    cpu.set_x(21, page + 0x100);
    cpu.set_x(22, OTHER_DATA);
}

#[test]
fn refused_accesses_and_their_faults_stay_in_a_burst() {
    for (name, access) in [
        ("ldr x3, [x21]", 0xf940_02a3),
        ("str x0, [x21]", 0xf900_02a0),
        ("ldp q3, q4, [x21]", 0xad40_12a3),
        ("ld1 {v3.16b}, [x21]", 0x4c40_72a3),
        ("st1 {v0.d}[1], [x21]", 0x4d00_86a0),
        ("ldadd x0, x3, [x21]", 0xf820_02a3),
        ("ldxr x3, [x21]", 0xc85f_7ea3),
        ("ldtr x3, [x21]", 0xf840_0aa3),
    ] {
        for el in [0, 1] {
            for (page, faults) in [
                (DEVICE, false),
                (UNMAPPED, true),
                // The access of EL1 is permitted, unless it is unprivileged.
                (KERNEL_DATA, el == 0 || name.starts_with("ldtr")),
            ] {
                let context = format!("{name} of {page:#x} at EL{el}");
                let program = accesses(access);
                let stop = CODE + 4 * program.len() as u64;
                let setup = Setup::at(el);
                let cpu = compare_calls(&context, setup, &program, stop, &[2, 3, 5, 400], |cpu| {
                    provide_pages(cpu, page)
                });
                let expected = if faults { ROUNDS } else { 0 };
                assert_eq!(cpu.get_x(1), expected, "{context}: faults");
                let stats = cpu.jit.stats.as_ref().unwrap();
                assert!(stats.bursts < ROUNDS, "{context}: {} bursts", stats.bursts);
            }
        }
    }
}

#[test]
fn a_missed_page_does_not_change_the_level_of_a_fault() {
    let mut cpu = Setup::at(1).cpu(&[NOP], true);
    // No half of the address space has this address, so there was no walk. The
    // syndrome is made after the pages that missed before were looked up.
    assert!(cpu.translate_address(1 << 60, false, false).is_err());
    let level = |cpu: &AArch64Cpu| cpu.last_fault_level.load(Ordering::Relaxed);
    assert_eq!(level(&cpu), 0);
    cpu.tlb_note_miss(UNMAPPED, false);
    cpu.tlb_note_miss(UNMAPPED, true);
    cpu.tlb_insert_missed_pages();
    assert_eq!(level(&cpu), 0);
    assert!(cpu.translate_address(UNMAPPED, false, false).is_err());
    assert_eq!(level(&cpu), 3);
}

#[test]
fn a_timer_interrupts_a_burst_with_refused_accesses_in_time() {
    for page in [DEVICE, UNMAPPED] {
        for deadline in 0..60 {
            let program = accesses(0xf940_02a3);
            let stop = CODE + 4 * program.len() as u64;
            let context = format!("{page:#x}, deadline {deadline}");
            let setup = Setup::at(0);
            let cpu = compare_calls(&context, setup, &program, stop, &[2, 3, 400], |cpu| {
                provide_pages(cpu, page);
                start_timer(cpu, INTERRUPT_FROM_LOWER, deadline);
                // The handler of faults uses X2.
                let count = [
                    0x9100_0484, // add x4, x4, #1
                    0xd51b_e23f, // msr cntp_ctl_el0, xzr
                    ERET,
                ];
                write_handler(cpu, INTERRUPT_FROM_LOWER, &count);
                cpu.set_x(4, 0);
                cpu.set_x(20, 12);
            });
            assert_eq!(cpu.get_x(4), 1, "{context}: interrupts");
        }
    }
}

#[test]
fn an_embedder_gets_the_fault_of_a_refused_access() {
    let program = accesses(0xf940_02a3);
    let fault_pc = CODE + 4;
    for warm_steps in [0, 40] {
        let [native, direct] = [true, false].map(|jit| {
            let mut cpu = Setup::at(0).cpu(&program, jit);
            cpu.set_x(20, ROUNDS);
            provide_pages(&mut cpu, DEVICE);
            for _ in 0..warm_steps {
                cpu.step_system().unwrap();
            }
            cpu.set_pc(CODE);
            cpu.set_x(21, UNMAPPED + 0x100);
            let mut attempts = 0;
            let error = loop {
                let (outcome, steps) = if jit {
                    compile_here(&mut cpu);
                    cpu.jit.next_entry = NextEntry::At(cpu.get_pc());
                    cpu.step_system_accelerated_with_fault_exit(100)
                } else {
                    (cpu.step_system_with_fault_exit(), 1)
                };
                attempts += steps;
                if let Err(error) = outcome {
                    break error;
                }
            };
            assert_eq!(cpu.get_pc(), fault_pc);
            if jit {
                assert_eq!(cpu.accelerated_exit_pc(), fault_pc);
            }
            (cpu, format!("{error:?}, {attempts} attempts"))
        });
        assert_eq!(native.1, direct.1, "{warm_steps} steps before");
        assert_same_state(&native.0, &direct.0, "embedder");
    }
}

/// The handler of a software breakpoint finds the type of the branch to it in
/// SPSR.BTYPE, whether the branch and the breakpoint have the same region or not.
#[test]
fn a_breakpoint_keeps_the_type_of_the_branch_to_it() {
    const BLR_X6: u32 = 0xd63f_00c0;
    const BR_X6: u32 = 0xd61f_00c0;
    const BR_X16: u32 = 0xd61f_0200;
    const B: u32 = 0x1400_0004; // b .+16
    let handler = [
        0xd538_4002, // mrs x2, spsr_el1
        0x9276_0442, // and x2, x2, #0xc00
        0x8b02_0021, // add x1, x1, x2
        0xd538_4022, // mrs x2, elr_el1
        0x9100_1042, // add x2, x2, #4
        0xd518_4022, // msr elr_el1, x2
        ERET,
    ];
    let setup_at = |el| {
        let mut setup = Setup::at(el);
        setup.features |= ArmFeatures::BTI;
        setup
    };
    for (branch, branch_type) in [(BLR_X6, 2), (BR_X6, 1), (BR_X16, 1), (B, 0)] {
        let program = [
            branch,
            0xd100_0694, // sub x20, x20, #1
            0xb5ff_ffd4, // cbnz x20, .-8
            0x1400_0003, // b .+12
            0xd420_0000, // brk #0
            RET,
        ];
        let stop = CODE + 24;
        for el in [0, 1] {
            for budgets in [&[1000][..], &[1], &[2, 3, 7]] {
                let context = format!("{branch:#010x} at EL{el} with budgets of {budgets:?}");
                let cpu = compare_calls(&context, setup_at(el), &program, stop, budgets, |cpu| {
                    for offset in [FROM_LOWER, FROM_SAME] {
                        write_handler(cpu, offset, &handler);
                    }
                    for register in [6, 16] {
                        cpu.set_x(register, CODE + 16);
                    }
                    cpu.set_x(30, CODE + 4);
                });
                assert_eq!(cpu.get_x(1), ROUNDS * (branch_type << 10), "{context}");
            }
        }
    }
}

#[test]
fn an_illegal_return_ends_the_burst() {
    let program = [SVC, ADD_X0_1, SVC, ADD_X0_1, SVC, ADD_X0_1];
    let handler = [
        0x9100_0421, // add x1, x1, #1
        0xf100_0c3f, // cmp x1, #3
        0x5400_0041, // b.ne .+8
        0xd518_4003, // msr spsr_el1, x3
        ERET,
    ];
    // The illegal execution state exception comes from EL1.
    let stop = VECTORS + 0x200;
    // The handler of the third call returns to EL2, which the CPU cannot do, or to
    // EL0 with another stack pointer, which no CPU can do. In AArch32 state, the
    // program is no valid code.
    for (spsr, class) in [(0x3c9, 0x0e), (0x3c1, 0x0e), (0x1d0, EC_UNKNOWN)] {
        let context = format!("eret with SPSR = {spsr:#x}");
        let setup = Setup::at(0);
        let cpu = compare_calls(&context, setup, &program, stop, &[2, 2, 100], |cpu| {
            write_handler(cpu, FROM_LOWER, &handler);
            cpu.set_x(3, spsr);
        });
        assert_eq!(cpu.get_x(1), 3, "{context}: calls");
        assert_eq!(exception_class(&cpu), class, "{context}: exception class");
    }
}
