//! Native code while the owner of the CPU waits for RFLAGS.IF, and behind
//! instructions that keep interrupts away from the next one.

use rax_contracts::{RetirementStop, VCpu};
use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::machine::{Machine, Mode};
use super::mode_changes::{self, DESCRIPTORS, GDT, KERNEL_DATA, PROGRAM};
use super::*;

/// Iterations of the inner loop in [`critical_sections`].
const ITERATIONS: u64 = 100;

/// Start of `opening` in the code of [`critical_sections`].
const OPENING: u64 = PROGRAM + 9;

/// `passes` passes that count with IF clear, set IF with `opening` and clear it
/// with the next instruction.
fn critical_sections(mode: Mode, passes: u64, opening: &[u8]) -> Machine {
    // MOV ECX, ITERATIONS; DEC ECX; JNZ to the DEC
    let mut code = vec![0xB9, ITERATIONS as u8, 0, 0, 0, 0xFF, 0xC9, 0x75, 0xFC];
    code.extend_from_slice(opening);
    // CLI; DEC EDI; JNZ to the MOV; HLT
    code.extend_from_slice(&[0xFA, 0xFF, 0xCF, 0x75]);
    code.push((code.len() as u8 + 1).wrapping_neg());
    code.push(0xF4);
    machine(mode, &code, passes)
}

/// A machine in front of `code`, with IF clear, IF set in EBX, the selector of a
/// data segment in EAX and `passes` in EDI.
fn machine(mode: Mode, code: &[u8], passes: u64) -> Machine {
    let mut machine = Machine::new(mode);
    let index = u64::from(KERNEL_DATA >> 3);
    let data = DESCRIPTORS[index as usize - 1].to_le_bytes();
    let memory = &machine.memory;
    memory.write_slice(code, GuestAddress(PROGRAM)).unwrap();
    memory
        .write_slice(&data, GuestAddress(GDT + 8 * index))
        .unwrap();
    machine.reset_cpu();
    let cpu = &mut machine.cpu;
    cpu.set_apx_enabled(false);
    #[cfg(target_arch = "x86_64")]
    cpu.set_jit_chained_calls(true);
    (cpu.sregs.gdt.base, cpu.sregs.gdt.limit) = (GDT, 0x37);
    let regs = &mut cpu.regs;
    (regs.rip, regs.rbx) = (PROGRAM, 0x2 | flags::bits::IF);
    (regs.rax, regs.rdx, regs.rdi) = (KERNEL_DATA.into(), 0, passes);
    regs.rflags &= !flags::bits::IF;
    machine
}

/// Run until the guest halts, so that the CPU knows the regions of the code.
/// Then start it again.
fn warm(machine: &mut Machine, direct: &Machine) {
    let cpu = &mut machine.cpu;
    while !cpu.halted {
        cpu.run().unwrap();
    }
    cpu.materialize_flags();
    cpu.regs = direct.cpu.regs.clone();
    cpu.sregs = direct.cpu.sregs.clone();
    cpu.insn_count = direct.cpu.insn_count;
    cpu.halted = false;
}

/// Run until the CPU has reported the interrupt window. Returns the number of
/// instructions that the run loop interpreted.
fn run_to_window(cpu: &mut X86_64Vcpu) -> u64 {
    let steps = cpu.run_loop_steps;
    cpu.request_interrupt_window(true);
    while cpu.irq_window_requested {
        assert!(!cpu.halted, "the window is over");
        cpu.run().unwrap();
    }
    assert!(cpu.can_inject_interrupt());
    cpu.materialize_flags();
    cpu.run_loop_steps - steps
}

fn step_to_window(cpu: &mut X86_64Vcpu) {
    while !cpu.can_inject_interrupt() {
        cpu.step().unwrap();
    }
    cpu.materialize_flags();
}

/// This includes whether an interrupt has to wait for the next instruction.
fn assert_same(native: &Machine, direct: &Machine, what: &str) {
    mode_changes::assert_same(what, native, direct);
    let [native, direct] = [native, direct].map(|machine| machine.cpu.insn_count);
    assert_eq!(native, direct, "{what}");
}

/// A pending interrupt does not stop native code with IF clear, and the CPU
/// reports the first instruction in front of which it can be taken.
#[test]
fn critical_sections_are_native_until_the_window_opens() {
    let openings: [(&str, &[u8]); 2] = [
        ("STI; NOP", &[0xFB, 0x90]),
        ("PUSH EBX; POPF", &[0x53, 0x9D]),
    ];
    for mode in [Mode::Long, Mode::Protected32] {
        for (name, opening) in openings {
            let case = format!("{mode:?} {name}");
            let mut machine = critical_sections(mode, 2000, opening);
            let mut direct = critical_sections(mode, 2000, opening);
            warm(&mut machine, &direct);

            for pass in 0..5 {
                let interpreted = run_to_window(&mut machine.cpu);
                assert!(interpreted < 20, "{case} {pass}: {interpreted}");
                step_to_window(&mut direct.cpu);
                assert_eq!(machine.cpu.regs.rip, OPENING + 2, "{case} {pass}");
                assert_same(&machine, &direct, &format!("{case} {pass}"));
                // CLI
                machine.cpu.step().unwrap();
                direct.cpu.step().unwrap();
            }
        }
    }
}

/// The same for a run with a budget, which otherwise would keep a pending
/// interrupt waiting until its end.
#[test]
fn a_budget_ends_where_the_window_opens() {
    for mode in [Mode::Long, Mode::Protected32] {
        let mut machine = critical_sections(mode, 2000, &[0xFB, 0x90]);
        let mut direct = critical_sections(mode, 2000, &[0xFB, 0x90]);
        let mut interpreted = 0;
        for pass in 0..50 {
            let cpu = &mut machine.cpu;
            let steps = cpu.run_loop_steps;
            cpu.request_interrupt_window(true);
            let run = cpu.run_retirement_budget(1 << 20).unwrap();
            interpreted = cpu.run_loop_steps - steps;
            assert!(matches!(run.stop, RetirementStop::StateChange), "{run:?}");
            assert!(!cpu.irq_window_requested && cpu.can_inject_interrupt());
            step_to_window(&mut direct.cpu);
            assert_eq!(cpu.regs.rip, OPENING + 2, "{mode:?} {pass}");
            assert_same(&machine, &direct, &format!("{mode:?} {pass}"));
            // Without another request, the next run would not stop here.
            machine.cpu.step().unwrap();
            direct.cpu.step().unwrap();
        }
        assert!(interpreted < 20, "{mode:?}: {interpreted}");
    }
}

/// An instruction that no interrupt can precede is native, too, and a run that
/// ends in front of it still tells the owner to wait.
#[test]
fn instructions_in_an_interrupt_shadow_are_native() {
    // CLI; STI, and MOV SS, EAX, each with ADD EDX, 1 behind it
    let openings: [(&str, &[u8]); 3] = [
        ("STI", &[0xFA, 0xFB, 0x83, 0xC2, 1]),
        ("MOV SS", &[0x8E, 0xD0, 0x83, 0xC2, 1]),
        ("STI and MOV SS", &[0xFA, 0xFB, 0x8E, 0xD0, 0x83, 0xC2, 1]),
    ];
    for mode in [Mode::Long, Mode::Protected32] {
        for (name, opening) in openings {
            let case = format!("{mode:?} {name}");
            // DEC EDI; JNZ to the start; HLT
            let mut code = [opening, &[0xFF, 0xCF, 0x75]].concat();
            code.push((code.len() as u8 + 1).wrapping_neg());
            code.push(0xF4);
            let mut native = machine(mode, &code, 2000);
            let mut direct = machine(mode, &code, 2000);
            // The regions of batches are other ones than those of `run`.
            let warmed = native.cpu.run_retirement_budget(6000).unwrap();
            assert_eq!(warmed.retired, 6000, "{case}");
            let steps = native.cpu.run_loop_steps;
            let run = native.cpu.run_retirement_budget(1000).unwrap();
            assert_eq!(run.retired, 1000, "{case}");
            let interpreted = native.cpu.run_loop_steps - steps;
            // The last pass can be longer than the rest of the budget.
            assert!(
                interpreted < 8 || repeats_native_code(),
                "{case}: {interpreted}"
            );
            for _ in 0..7000 {
                direct.cpu.step().unwrap();
            }
            for budget in 1..40 {
                let run = native.cpu.run_retirement_budget(budget).unwrap();
                assert_eq!(run.retired, budget, "{case}");
                for _ in 0..budget {
                    direct.cpu.step().unwrap();
                }
                direct.cpu.materialize_flags();
                assert_same(&native, &direct, &format!("{case} {budget}"));
            }
        }
    }
}

/// Chains of an x86-64 host.
#[cfg(target_arch = "x86_64")]
mod chained {
    use super::super::chain::{
        CODE, FUNCTIONS, INTERRUPT_RETURN_HANDLER, SYSTEM_RETURN, SYSTEM_RETURN_HANDLER,
        THREAD_BASE_HANDLER, install, privileged_state, system_calls,
    };
    use super::*;

    /// The chain itself returns from the kernel to a program that has IF set.
    #[test]
    fn a_return_to_a_program_opens_the_window() {
        // An STI ends its region while there is a request, and no region starts at
        // the three instructions behind it.
        let handlers = [
            (&SYSTEM_RETURN_HANDLER[..], 3),
            (&INTERRUPT_RETURN_HANDLER[..], 0),
            (&THREAD_BASE_HANDLER[..], 0),
        ];
        for (handler, expected) in handlers {
            let mut machine = system_calls(1000, handler);
            let mut direct = system_calls(1000, handler);
            let cpu = &mut machine.cpu;
            install(cpu, &[CODE, SYSTEM_RETURN, FUNCTIONS[0]]);
            for cpu in [&mut *cpu, &mut direct.cpu] {
                // The kernel runs with IF clear.
                while cpu.regs.rip != FUNCTIONS[0] {
                    cpu.step().unwrap();
                }
            }
            for pass in 0..3 {
                let interpreted = run_to_window(cpu);
                assert!(
                    interpreted == expected || repeats_native_code(),
                    "{handler:02X?} {pass}: {interpreted}"
                );
                step_to_window(&mut direct.cpu);
                assert_eq!(cpu.regs.rip, SYSTEM_RETURN, "{handler:02X?} {pass}");
                assert_eq!(
                    privileged_state(cpu),
                    privileged_state(&direct.cpu),
                    "{handler:02X?} {pass}"
                );
                for cpu in [&mut *cpu, &mut direct.cpu] {
                    while cpu.regs.rip != FUNCTIONS[0] {
                        cpu.step().unwrap();
                    }
                }
            }
        }
    }

    /// Without a request, native code sets IF itself.
    #[test]
    fn interrupt_flags_stay_native_without_a_request() {
        let mut machine = critical_sections(Mode::Long, 1000, &[0xFB, 0x90]);
        let cpu = &mut machine.cpu;
        let mut registers = rax_smir::abi::x86_64::GuestRegs::default();
        assert_eq!(registers.interrupt_enable_cpl, u64::MAX);
        cpu.load_privilege_level(&mut registers);
        assert_eq!((registers.cpl, registers.interrupt_enable_cpl), (0, 0));
        cpu.request_interrupt_window(true);
        cpu.load_privilege_level(&mut registers);
        assert_eq!(
            (registers.cpl, registers.interrupt_enable_cpl),
            (0, u64::MAX)
        );
    }
}
