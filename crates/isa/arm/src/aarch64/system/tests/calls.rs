//! `SVC`, `HVC`, `SMC` and `BRK`: who gets the call.

use super::*;
use rax_model_arm::aarch64::control::{hcr, scr};

const SVC: u32 = 0xd400_2461; // svc #0x123
const HVC: u32 = 0xd400_2462; // hvc #0x123
const SMC: u32 = 0xd400_2463; // smc #0x123
const BRK: u32 = 0xd420_2460; // brk #0x123
const IMMEDIATE: u64 = 0x123;
const VBAR: u64 = 0x4_0000;
const FROM_SAME: u64 = 0x200;
const FROM_LOWER: u64 = 0x400;
const EC_UNKNOWN: u64 = 0;
/// SCR_EL3 of a CPU whose levels are in AArch64 state.
const ORDINARY: u64 = scr::NS | scr::RW | scr::HCE;

/// What an instruction does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    /// The embedder gets the call.
    Exit,
    /// An exception to an exception level with this class. The offset is that of
    /// the handler, and the last value the distance of the return address from the
    /// instruction.
    Exception(u8, u64, u64, u64),
}

use Outcome::{Exception, Exit};

/// A CPU at `el` that starts at `initial`.
fn cpu_at(el: u8, initial: u8, word: u32) -> AArch64Cpu {
    let mut cpu = create_cpu_with_insn(word);
    cpu.config.initial_el = initial;
    cpu.current_el = el;
    cpu.sp_sel = el != 0;
    cpu.sysregs.scr_el3 = ORDINARY;
    cpu.sysregs.hcr_el2 = hcr::RW;
    for level in 1..=3 {
        cpu.sysregs.bank_mut(level).vbar = VBAR;
    }
    cpu
}

/// Execute the instruction and compare what it does.
#[track_caller]
fn check(context: &str, mut cpu: AArch64Cpu, expected: Outcome) {
    let outcome = cpu.step_system_interpreted(false).unwrap();
    let el = cpu.current_el;
    let actual = match outcome {
        CpuExit::Continue => {
            let bank = cpu.sysregs.bank(el);
            let class = bank.esr >> 26;
            assert_eq!(bank.esr >> 25 & 1, 1, "{context}: length");
            if class != EC_UNKNOWN {
                assert_eq!(bank.esr & 0x1ff_ffff, IMMEDIATE, "{context}: syndrome");
            }
            Exception(el, class, cpu.pc - VBAR, bank.elr)
        }
        CpuExit::Hvc(immediate) | CpuExit::Smc(immediate) => {
            assert_eq!(u64::from(immediate), IMMEDIATE, "{context}: immediate");
            assert_eq!(cpu.pc, 4, "{context}: PC");
            Exit
        }
        other => panic!("{context}: {other:?}"),
    };
    assert_eq!(actual, expected, "{context}");
}

#[test]
fn a_call_to_a_level_of_the_guest_is_an_exception() {
    const UNDEFINED_AT_EL0: Outcome = Exception(1, EC_UNKNOWN, FROM_LOWER, 0);

    for (word, el, initial, expected) in [
        (SVC, 0, 1, Exception(1, 0x15, FROM_LOWER, 4)),
        (SVC, 1, 1, Exception(1, 0x15, FROM_SAME, 4)),
        (SVC, 2, 2, Exception(2, 0x15, FROM_SAME, 4)),
        (SVC, 3, 3, Exception(3, 0x15, FROM_SAME, 4)),
        (BRK, 0, 1, Exception(1, 0x3c, FROM_LOWER, 0)),
        (BRK, 1, 1, Exception(1, 0x3c, FROM_SAME, 0)),
        (BRK, 3, 1, Exception(3, 0x3c, FROM_SAME, 0)),
        // No program calls the hypervisor or the firmware.
        (HVC, 0, 1, UNDEFINED_AT_EL0),
        (HVC, 0, 2, UNDEFINED_AT_EL0),
        (SMC, 0, 1, UNDEFINED_AT_EL0),
        (SMC, 0, 3, UNDEFINED_AT_EL0),
        (HVC, 1, 1, Exit),
        (HVC, 1, 2, Exception(2, 0x16, FROM_LOWER, 4)),
        (HVC, 1, 3, Exception(2, 0x16, FROM_LOWER, 4)),
        (HVC, 2, 2, Exception(2, 0x16, FROM_SAME, 4)),
        // The CPU got here although it starts at EL1.
        (HVC, 2, 1, Exception(2, 0x16, FROM_SAME, 4)),
        (HVC, 3, 3, Exception(3, 0x16, FROM_SAME, 4)),
        (SMC, 1, 1, Exit),
        (SMC, 1, 2, Exit),
        (SMC, 2, 2, Exit),
        (SMC, 1, 3, Exception(3, 0x17, FROM_LOWER, 4)),
        (SMC, 2, 3, Exception(3, 0x17, FROM_LOWER, 4)),
        (SMC, 3, 1, Exception(3, 0x17, FROM_SAME, 4)),
    ] {
        let context = format!("{word:#010x} at EL{el} of a CPU that starts at EL{initial}");
        check(&context, cpu_at(el, initial, word), expected);
    }
}

#[test]
fn the_controls_of_a_level_of_the_guest_apply_to_its_calls() {
    /// The fields of ID_AA64PFR0_EL1 for the levels.
    const EL2: u64 = 0xf << 8;
    const EL3: u64 = 0xf << 12;
    const SECURE: u64 = ORDINARY & !scr::NS;
    const UNDEFINED: Outcome = Exception(1, EC_UNKNOWN, FROM_SAME, 0);
    const HYPERVISOR: Outcome = Exception(2, 0x16, FROM_LOWER, 4);
    const MONITOR: Outcome = Exception(3, 0x17, FROM_LOWER, 4);
    const TRAP: Outcome = Exception(2, 0x17, FROM_LOWER, 0);

    let secure_el2 = SECURE | scr::EEL2;
    for (word, initial, missing, monitor, hypervisor, expected) in [
        (HVC, 2, 0, ORDINARY & !scr::HCE, 0, UNDEFINED),
        // The embedder is not bound to what the guest cannot write.
        (HVC, 1, 0, 0, hcr::HCD, Exit),
        // EL3 has the control if there is one.
        (HVC, 2, 0, ORDINARY, hcr::HCD, HYPERVISOR),
        (HVC, 2, EL3, ORDINARY, hcr::HCD, UNDEFINED),
        (HVC, 2, EL3, 0, 0, HYPERVISOR),
        (HVC, 3, EL2, ORDINARY, 0, UNDEFINED),
        (HVC, 3, 0, SECURE, 0, UNDEFINED),
        (HVC, 3, 0, secure_el2, 0, HYPERVISOR),
        (SMC, 3, 0, ORDINARY | scr::SMD, 0, UNDEFINED),
        (SMC, 2, 0, ORDINARY | scr::SMD, 0, Exit),
        // The trap comes first.
        (SMC, 3, 0, ORDINARY, hcr::TSC, TRAP),
        (SMC, 3, 0, ORDINARY | scr::SMD, hcr::TSC, TRAP),
        (SMC, 2, 0, ORDINARY, hcr::TSC, TRAP),
        (SMC, 1, 0, ORDINARY, hcr::TSC, Exit),
        (SMC, 3, 0, SECURE, hcr::TSC, MONITOR),
        (SMC, 3, EL3, ORDINARY, 0, UNDEFINED),
        (SMC, 2, EL3, ORDINARY, 0, Exit),
    ] {
        let context = format!(
            "{word:#010x}, starts at EL{initial}, without {missing:#x}, SCR {monitor:#x}, \
             HCR {hypervisor:#x}"
        );
        let mut cpu = cpu_at(1, initial, word);
        cpu.config.features |= ArmFeatures::SEL2;
        cpu.sysregs.id_aa64pfr0_el1 &= !missing;
        cpu.sysregs.scr_el3 = monitor;
        cpu.sysregs.hcr_el2 |= hypervisor;
        check(&context, cpu, expected);
    }
}

#[test]
fn a_debugger_gets_the_breakpoint_that_it_has_set() {
    let mut cpu = cpu_at(1, 1, BRK);
    cpu.breakpoints.insert(0);
    let outcome = cpu.step_system_interpreted(false).unwrap();
    assert_eq!(outcome, CpuExit::Breakpoint(0));
    assert_eq!((cpu.current_el, cpu.pc), (1, 0));

    // One at the next instruction does not take the BRK from the guest.
    let mut cpu = cpu_at(1, 1, BRK);
    cpu.breakpoints.insert(4);
    check("BRK", cpu, Exception(1, 0x3c, FROM_SAME, 0));
}

/// AArch64_TakeException() may only clear SPSR.BTYPE for other exceptions, among them
/// those of calls (docs/specifications/arm/pauth/shared_pseudocode-2025-12.xml).
#[test]
fn a_software_breakpoint_saves_the_type_of_the_branch_to_it() {
    for branch_type in 0..4 {
        for initial in 1..=3 {
            let mut cpu = cpu_at(initial, initial, BRK);
            cpu.config.features |= ArmFeatures::BTI;
            cpu.btype = branch_type;
            let outcome = cpu.step_system_interpreted(false).unwrap();
            assert_eq!(outcome, CpuExit::Continue);
            let saved = cpu.sysregs.bank(initial).spsr >> 10 & 0b11;
            assert_eq!(saved, u64::from(branch_type), "EL{initial}");
            assert_eq!(cpu.btype, 0, "EL{initial}");
        }
    }
}
