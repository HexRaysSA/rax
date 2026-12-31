//! Calls, breakpoints and exception returns between all exception levels, which the
//! runtime executes for a region, compared with the interpreter at every return to
//! the dispatcher.

use super::address_spaces::{ASID, FIRST, SECOND, add_processes};
use super::exceptions::{
    ERET, FROM_LOWER, FROM_SAME, INTERRUPT, INTERRUPT_FROM_LOWER, ROUNDS, SKIP, SVC, compare_calls,
    start_timer, write_handler,
};
use super::levels::{BTYPE, FROM_SAME_USER_STACK, add_fields};
use super::*;
use rax_model_arm::aarch64::control::{hcr, scr, spsr};
use rax_model_arm::common::cpu::CpuExit;
use rax_state::arm::aarch64::pauth::PauthProfile;

const HVC: u32 = 0xd400_0002;
const SMC: u32 = 0xd400_0003;
const BRK: u32 = 0xd420_0000;
const COUNT_CALL: u32 = 0x9100_0421; // add x1, x1, #1
const ADD_X0_X1: u32 = 0x8b01_0000;
const NEXT_ROUND: u32 = 0xd100_0694; // sub x20, x20, #1
const REPEAT_4: u32 = 0xb5ff_ff94; // cbnz x20, .-16
const HANDLER: [u32; 2] = [COUNT_CALL, ERET];

/// The vectors of EL2 and EL3, which do not translate addresses.
const HIGH_VECTORS: u64 = 0x800;
/// The first bursts stop at every address, which then has a region. The last one
/// contains most of the rounds.
const BUDGETS: [u64; 6] = [2, 3, 5, 7, 11, 1000];

/// A loop with one call in each round.
fn rounds(call: u32) -> [u32; 5] {
    [call, ADD_X0_1, ADD_X0_X1, NEXT_ROUND, REPEAT_4]
}

/// Let `cpu` have the exception levels up to `highest`, whose controls leave every
/// call and exception where the architecture has it.
fn add_levels(cpu: &mut AArch64Cpu, highest: u8) {
    cpu.config.initial_el = highest;
    cpu.sysregs.scr_el3 = scr::NS | scr::RW | scr::HCE;
    cpu.sysregs.hcr_el2 = hcr::RW;
    for level in [2, 3] {
        cpu.sysregs.bank_mut(level).vbar = PHYSICAL + VECTORS + HIGH_VECTORS;
    }
}

/// Let `cpu` execute the program without translation, as EL2 and EL3 do.
fn run_untranslated(cpu: &mut AArch64Cpu) {
    cpu.sysregs.el1.sctlr &= !SCTLR_M;
    cpu.update_mmu_config();
    cpu.set_pc(PHYSICAL + CODE);
}

/// Changes of the exception level in regions, and those without the runtime.
fn changes(cpu: &AArch64Cpu) -> [u64; 2] {
    [cpu.jit_level_changes(), cpu.jit_native_level_changes()]
}

fn bursts(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().bursts
}

/// A call in a loop and the handler that it leads to.
struct Case {
    name: &'static str,
    /// The level of the loop, and the highest one that the guest has.
    levels: [u8; 2],
    call: u32,
    /// The offset of the handler from the vectors of its level.
    vector: u64,
    handler: &'static [u32],
    configure: fn(&mut AArch64Cpu),
}

/// The handler of a call from EL1 or EL0 that EL2 traps. It skips the call.
const SKIP_AT_EL2: [u32; 5] = [
    0xd53c_4022, // mrs x2, elr_el2
    0x9100_1042, // add x2, x2, #4
    0xd51c_4022, // msr elr_el2, x2
    COUNT_CALL,
    ERET,
];

const CASES: &[Case] = &[
    Case {
        name: "SVC at EL1",
        levels: [1, 1],
        call: SVC,
        vector: FROM_SAME,
        handler: &HANDLER,
        configure: |_| {},
    },
    Case {
        name: "SVC at EL1 with SP_EL0",
        levels: [1, 1],
        call: SVC,
        vector: FROM_SAME_USER_STACK,
        handler: &HANDLER,
        configure: |cpu| {
            cpu.sp_sel = false;
            cpu.set_current_sp(STACK + 0x200);
        },
    },
    Case {
        name: "SVC at EL2",
        levels: [2, 2],
        call: SVC,
        vector: HIGH_VECTORS + FROM_SAME,
        handler: &HANDLER,
        configure: run_untranslated,
    },
    Case {
        name: "SVC at EL3",
        levels: [3, 3],
        call: SVC,
        vector: HIGH_VECTORS + FROM_SAME,
        handler: &HANDLER,
        configure: run_untranslated,
    },
    Case {
        name: "SVC at EL0 to EL2",
        levels: [0, 2],
        call: SVC,
        vector: HIGH_VECTORS + FROM_LOWER,
        handler: &HANDLER,
        configure: |cpu| {
            cpu.sysregs.hcr_el2 |= hcr::TGE;
            run_untranslated(cpu);
        },
    },
    Case {
        name: "BRK at EL0",
        levels: [0, 1],
        call: BRK,
        vector: FROM_LOWER,
        handler: &SKIP,
        configure: |_| {},
    },
    Case {
        name: "BRK at EL1",
        levels: [1, 1],
        call: BRK,
        vector: FROM_SAME,
        handler: &SKIP,
        configure: |_| {},
    },
    Case {
        name: "HVC at EL1",
        levels: [1, 2],
        call: HVC,
        vector: HIGH_VECTORS + FROM_LOWER,
        handler: &HANDLER,
        configure: |_| {},
    },
    Case {
        name: "HVC at EL2",
        levels: [2, 2],
        call: HVC,
        vector: HIGH_VECTORS + FROM_SAME,
        handler: &HANDLER,
        configure: run_untranslated,
    },
    Case {
        name: "SMC at EL1",
        levels: [1, 3],
        call: SMC,
        vector: HIGH_VECTORS + FROM_LOWER,
        handler: &HANDLER,
        configure: |_| {},
    },
    Case {
        name: "SMC at EL2",
        levels: [2, 3],
        call: SMC,
        vector: HIGH_VECTORS + FROM_LOWER,
        handler: &HANDLER,
        configure: run_untranslated,
    },
];

/// Calls that raise another exception than their own.
const TRAPS: &[Case] = &[
    Case {
        name: "SMC at EL1 with a trap to EL2",
        levels: [1, 3],
        call: SMC,
        vector: HIGH_VECTORS + FROM_LOWER,
        handler: &SKIP_AT_EL2,
        configure: |cpu| cpu.sysregs.hcr_el2 |= hcr::TSC,
    },
    Case {
        name: "HVC at EL0",
        levels: [0, 2],
        call: HVC,
        vector: FROM_LOWER,
        handler: &SKIP,
        configure: |_| {},
    },
    Case {
        name: "HVC that EL3 disables",
        levels: [1, 3],
        call: HVC,
        vector: FROM_SAME,
        handler: &SKIP,
        configure: |cpu| cpu.sysregs.scr_el3 &= !scr::HCE,
    },
    Case {
        name: "SMC that EL3 disables",
        levels: [1, 3],
        call: SMC,
        vector: FROM_SAME,
        handler: &SKIP,
        configure: |cpu| cpu.sysregs.scr_el3 |= scr::SMD,
    },
    Case {
        name: "ERET at EL0",
        levels: [0, 1],
        call: ERET,
        vector: FROM_LOWER,
        handler: &SKIP,
        configure: |_| {},
    },
];

/// Run the loop of `case` in both CPUs and return the one with native code.
#[track_caller]
fn compare_case(case: &Case) -> AArch64Cpu {
    let [el, highest] = case.levels;
    let program = rounds(case.call);
    let setup = Setup::at(el);
    // The address of the program depends on whether its level translates addresses.
    let start = {
        let mut cpu = setup.cpu(&program, false);
        (case.configure)(&mut cpu);
        cpu.get_pc()
    };
    let stop = start + 4 * program.len() as u64;
    let cpu = compare_calls(case.name, setup, &program, stop, &BUDGETS, |cpu| {
        write_handler(cpu, case.vector, case.handler);
        add_levels(cpu, highest);
        (case.configure)(cpu);
    });
    assert_eq!(cpu.get_x(1), ROUNDS, "{}: calls", case.name);
    assert_eq!(cpu.current_el, el, "{}: level", case.name);
    cpu
}

#[test]
fn calls_between_all_levels_stay_in_native_code() {
    for case in CASES {
        let cpu = compare_case(case);
        let name = case.name;
        let [all, native] = changes(&cpu);
        // A call and a return in each round, except where a short burst has ended.
        assert!(all > 3 * ROUNDS / 2, "{name}: {all} changes");
        assert!(bursts(&cpu) < ROUNDS, "{name}: {} bursts", bursts(&cpu));
        // Native code returns from EL1 to EL0 without the runtime.
        if case.levels != [0, 1] {
            assert_eq!(native, 0, "{name}: without the runtime");
        }
    }
}

#[test]
fn trapped_calls_raise_the_exception_of_the_interpreter() {
    for case in TRAPS {
        let bursts = bursts(&compare_case(case));
        assert!(bursts < 2 * ROUNDS, "{}: {bursts} bursts", case.name);
    }
}

/// The translations of EL1 outlive a call to EL2, which can take them or select
/// others.
#[test]
fn el2_changes_the_translations_of_el1() {
    const LOAD_X9: u32 = 0xf940_02c9; // ldr x9, [x22]
    const ADD_X0_X9: u32 = 0x8b09_0000;
    const WRITE_TTBR0: u32 = 0xd518_2003; // msr ttbr0_el1, x3
    const WRITE_ENTRY: u32 = 0xf900_02a3; // str x3, [x21]
    /// The descriptor of `OTHER_DATA` in the tables at `SECOND`.
    const ENTRY: u64 = SECOND + 0x3000 + (OTHER_DATA >> 12) * 8;

    let program = [HVC, LOAD_X9, ADD_X0_X9, NEXT_ROUND, REPEAT_4];
    let stop = CODE + 4 * program.len() as u64;
    let descriptors =
        [OTHER_DATA, USER_DATA].map(|page| (PHYSICAL + page) | PAGE | READ_WRITE | NOT_GLOBAL);
    let processes = [1 << ASID | FIRST, 2 << ASID | SECOND];
    for (name, change, invalidation, values) in [
        ("nothing", NOP, NOP, processes),
        ("another process", WRITE_TTBR0, NOP, processes),
        ("tlbi vmalle1", WRITE_ENTRY, 0xd508_871f, descriptors),
        ("tlbi vae1, x5", WRITE_ENTRY, 0xd508_8725, descriptors),
        ("tlbi alle1", WRITE_ENTRY, 0xd50c_879f, descriptors),
    ] {
        let handler = [
            change,
            invalidation,
            0xca04_0063, // eor x3, x3, x4
            COUNT_CALL,
            ERET,
        ];
        let setup = Setup::at(1);
        let cpu = compare_calls(name, setup, &program, stop, &BUDGETS, |cpu| {
            write_handler(cpu, HIGH_VECTORS + FROM_LOWER, &handler);
            add_levels(cpu, 2);
            add_processes(cpu);
            cpu.sysregs.el1.ttbr0 = processes[1];
            cpu.update_mmu_config();
            cpu.set_x(3, values[0]);
            cpu.set_x(4, values[0] ^ values[1]);
            cpu.set_x(5, OTHER_DATA >> 12 | 2 << ASID);
            cpu.set_x(21, ENTRY);
            cpu.set_x(22, OTHER_DATA);
        });
        let word = |page: u64| cpu.memory.read_u64(PHYSICAL + page).unwrap();
        // The first page is that of the second process unless the handler changes it.
        let first = if change == NOP { USER_DATA } else { OTHER_DATA };
        let both = word(first).wrapping_add(word(USER_DATA));
        assert_eq!(cpu.get_x(0), both.wrapping_mul(ROUNDS / 2), "{name}");
        assert_eq!(cpu.get_x(1), ROUNDS, "{name}: calls");
        let stats = cpu.jit.stats.as_ref().unwrap();
        if invalidation == NOP {
            assert!(stats.tlb_flushes < 5, "{name}: {}", stats.tlb_flushes);
        }
        if change == NOP {
            assert!(stats.tlb_fills < 5, "{name}: {}", stats.tlb_fills);
            assert!(stats.bursts < ROUNDS, "{name}: {} bursts", stats.bursts);
        }
    }
}

/// Every return restores another field of PSTATE in every second round.
#[test]
fn a_return_to_the_same_level_restores_every_field() {
    const MASKS: u64 = spsr::D | spsr::A | spsr::I | spsr::F;
    const FLAGS: u64 = spsr::N | spsr::Z | spsr::C | spsr::V;

    let handler = [
        0xd538_4002, // mrs x2, spsr_el1
        0xca03_0042, // eor x2, x2, x3
        0xd518_4002, // msr spsr_el1, x2
        COUNT_CALL,
        ERET,
    ];
    for (name, change) in [
        ("nothing", 0),
        ("the flags", FLAGS),
        ("the masks", MASKS),
        ("SSBS, DIT and TCO", spsr::SSBS | spsr::DIT | spsr::TCO),
        ("PAN", spsr::PAN),
        ("UAO", spsr::UAO),
        ("BTYPE", BTYPE),
        ("SS", spsr::SS),
        ("IL", spsr::IL),
        ("the stack pointer", spsr::EL1T ^ spsr::EL1H),
    ] {
        for (has_fields, guarded) in [(false, false), (true, false), (true, true)] {
            let context = format!("{name}, all fields: {has_fields}, guarded: {guarded}");
            let mut setup = Setup::at(1);
            setup.guarded = guarded;
            let program = rounds(SVC);
            let stop = CODE + 4 * program.len() as u64;
            let cpu = compare_calls(&context, setup, &program, stop, &BUDGETS, |cpu| {
                if has_fields {
                    add_fields(cpu);
                }
                cpu.set_x(3, change);
                cpu.sp_el[0] = STACK + 0x200;
                write_handler(cpu, FROM_SAME, &handler);
                write_handler(cpu, FROM_SAME_USER_STACK, &handler);
            });
            // The next instruction faults if it is not the target of a branch, or if
            // the state is illegal. The handler then restores the field again.
            let faults = change == spsr::IL || (change == BTYPE && guarded);
            let expected = if faults { 2 * ROUNDS } else { ROUNDS };
            assert_eq!(cpu.get_x(1), expected, "{context}: calls");
            let [all, native] = changes(&cpu);
            assert!(all > ROUNDS, "{context}: {all} changes");
            assert_eq!(native, 0, "{context}: without the runtime");
        }
    }
}

#[test]
fn authenticated_returns_stay_in_native_code() {
    const PACIA_X2_SP: u32 = 0xdac1_03e2;
    const PACIB_X2_SP: u32 = 0xdac1_07e2;
    const ERETAA: u32 = 0xd69f_0bff;
    const ERETAB: u32 = 0xd69f_0fff;

    let program = rounds(SVC);
    let stop = CODE + 4 * program.len() as u64;
    for (sign, eret, name) in [
        (PACIA_X2_SP, ERETAA, "eretaa"),
        (PACIB_X2_SP, ERETAB, "eretab"),
    ] {
        // In every second round, the handler damages the signature. The target of
        // the return then faults, and the handler repairs its address.
        for damage in [0, 1 << 54] {
            let handler = [
                0xd538_4022, // mrs x2, elr_el1
                0x9240_7c42, // and x2, x2, #0xffffffff
                sign,
                0xca03_0042, // eor x2, x2, x3
                0xca04_0063, // eor x3, x3, x4
                0xd518_4022, // msr elr_el1, x2
                COUNT_CALL,
                eret,
            ];
            for setup in super::pauth::setups() {
                let context = format!("{name} at EL{}, damage {damage:#x}", setup.el);
                let cpu = compare_calls(&context, setup, &program, stop, &BUDGETS, |cpu| {
                    // A failure only damages the address with this profile.
                    super::pauth::configure(cpu, PauthProfile::Pauth2);
                    cpu.set_x(3, damage);
                    cpu.set_x(4, damage);
                    write_handler(cpu, FROM_LOWER, &handler);
                    write_handler(cpu, FROM_SAME, &handler);
                });
                let expected = if damage == 0 { ROUNDS } else { 2 * ROUNDS };
                assert_eq!(cpu.get_x(1), expected, "{context}: calls");
                let [all, _] = changes(&cpu);
                assert!(all > 3 * ROUNDS / 2, "{context}: {all} changes");
            }
        }
    }
}

#[test]
fn a_pending_interrupt_is_taken_after_the_return_that_unmasks_it() {
    for (call, highest, vector) in [
        (SVC, 1, FROM_SAME),
        (HVC, 2, HIGH_VECTORS + FROM_LOWER),
        (SMC, 3, HIGH_VECTORS + FROM_LOWER),
    ] {
        let program = rounds(call);
        let stop = CODE + 4 * program.len() as u64;
        for deadline in 0..60 {
            let context = format!("{call:#010x}, deadline {deadline}");
            let setup = Setup::at(1);
            let cpu = compare_calls(&context, setup, &program, stop, &[2, 3, 400], |cpu| {
                write_handler(cpu, vector, &HANDLER);
                add_levels(cpu, highest);
                start_timer(cpu, INTERRUPT, deadline);
                start_timer(cpu, INTERRUPT_FROM_LOWER, deadline);
                cpu.set_x(20, 12);
            });
            assert_eq!(cpu.get_x(2), 1, "{context}: interrupts");
            assert_eq!(cpu.get_x(1), 12, "{context}: calls");
        }
    }
}

/// Without EL2 and EL3, the embedder answers their calls.
#[test]
fn an_embedder_gets_the_calls_to_its_firmware() {
    const IMMEDIATE: u16 = 0x1234;
    let field = u32::from(IMMEDIATE) << 5;
    for (call, expected) in [
        (HVC | field, CpuExit::Hvc(IMMEDIATE)),
        (SMC | field, CpuExit::Smc(IMMEDIATE)),
    ] {
        let program = [ADD_X0_1, call, ADD_X0_X1, NEXT_ROUND, REPEAT_4];
        let stop = CODE + 4 * program.len() as u64;
        let [mut native, mut direct] = [true, false].map(|jit| {
            let mut cpu = Setup::at(1).cpu(&program, jit);
            cpu.set_x(1, 0);
            cpu.set_x(20, ROUNDS);
            cpu
        });
        let mut answered = 0;
        for index in 0.. {
            let pc = native.get_pc();
            if pc == stop {
                break;
            }
            let context = format!("{expected:?}, burst {index} at {pc:#x}");
            compile_here(&mut native);
            native.jit.next_entry = NextEntry::At(pc);
            let budget = BUDGETS[index % BUDGETS.len()];
            let (outcome, attempts) = native.step_system_accelerated(budget);
            assert_ne!(attempts, 0, "{context}");
            for _ in 1..attempts {
                let exit = direct.step_system().unwrap();
                assert_eq!(exit, CpuExit::Continue, "{context}: before the end");
            }
            let outcome = outcome.unwrap();
            assert_eq!(outcome, direct.step_system().unwrap(), "{context}: exit");
            assert_same_state(&native, &direct, &context);
            if outcome != CpuExit::Continue {
                assert_eq!(outcome, expected, "{context}");
                assert_eq!(native.get_pc(), CODE + 8, "{context}: PC");
                assert_eq!(native.accelerated_exit_pc(), CODE + 4, "{context}: exit PC");
                answered += 1;
                // The answer is in a register.
                native.set_x(1, answered);
                direct.set_x(1, answered);
            }
        }
        assert_eq!(answered, ROUNDS, "{expected:?}: answers");
        assert_eq!(native.get_x(0), ROUNDS + ROUNDS * (ROUNDS + 1) / 2);
    }
}
