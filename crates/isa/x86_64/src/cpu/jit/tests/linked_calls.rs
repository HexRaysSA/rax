//! CALLs through a register or memory that end a region and continue in the next one.
//!
//! The target is read and checked first, then the return address is stored, and only
//! then RSP changes. A CALL that faults leaves all registers, flags and the stack as they
//! are, and does not count.

use vm_memory::{Bytes, GuestAddress};

use super::census::differential::differences;
use super::census::machine::{Machine, Mode};
use super::chain::{CODE, FUNCTIONS, install, run_chain};
use super::host::with_spared_registers;

const HLT: u8 = 0xF4;
const RSP: u8 = 4;
/// Address without guest memory, and one that is not canonical.
const UNMAPPED: u64 = 0x4000_0000;
const REFUSED: u64 = 0x8000_0000_0000;

/// What the CALL finds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Taken,
    /// The target is not canonical.
    RefusedTarget,
    /// The operand has no page.
    MissingOperand,
    /// The stack has no page.
    MissingStack,
}

/// A CALL through `register`, or through the memory at the register.
#[derive(Clone, Copy, Debug)]
struct Call {
    register: u8,
    is_memory: bool,
    mode: Mode,
    /// Whether the code in front of it names all registers from R8 to R15.
    names_all: bool,
}

const DISPLACEMENT: u8 = 0x18;

impl Call {
    fn encoding(self) -> Vec<u8> {
        let mut code = Vec::new();
        if self.register >= 8 {
            code.push(0x41);
        }
        code.push(0xFF);
        let register = self.register & 7;
        if self.is_memory {
            code.push(0x50 | register);
            if register == RSP {
                code.push(0x24);
            }
            code.push(DISPLACEMENT);
        } else {
            code.push(0xD0 | register);
        }
        code
    }

    /// The code in front of the CALL, and how many instructions it has. All of them write
    /// flags.
    fn beginning(self) -> (Vec<u8>, u64) {
        let mut code = Vec::new();
        if self.names_all {
            for pair in 0..4u8 {
                // CMP R8, R9 to CMP R14, R15
                code.extend([0x4D, 0x39, 0xC8 | pair * 2 | (pair * 2) << 3]);
            }
        }
        // ADD [EBX], EAX or ADD [ESI], EAX
        code.extend([0x01, if self.register == 3 { 0x06 } else { 0x03 }]);
        (code, if self.names_all { 5 } else { 1 })
    }

    /// Whether the CALL can have this outcome.
    fn can(self, outcome: Outcome) -> bool {
        let is_stack = self.register == RSP;
        match outcome {
            Outcome::Taken => true,
            _ if self.mode != Mode::Long => false,
            Outcome::RefusedTarget => self.is_memory || !is_stack,
            Outcome::MissingOperand => self.is_memory && !is_stack,
            Outcome::MissingStack => !is_stack,
        }
    }

    /// Write the program and set the registers.
    fn prepare(self, machine: &mut Machine, outcome: Outcome) {
        const FUNCTION: [u8; 3] = [0x11, 0xD2, 0xC3]; // ADC EDX, EDX and RET

        machine.reset_cpu();
        let cpu = &mut machine.cpu;
        cpu.set_apx_enabled(false);
        cpu.set_xcr0(7).expect("the components are valid");
        cpu.set_jit_chained_calls(true);

        let data = self.mode.data();
        let regs = &mut cpu.regs;
        (regs.rip, regs.rax) = (CODE, 0xFFFF_FFF0);
        (regs.rbx, regs.rsi) = (data + 0x100, data + 0x200);
        if outcome == Outcome::MissingStack {
            regs.rsp = UNMAPPED + 8;
        }
        let stack = regs.rsp;
        let mut target = FUNCTIONS[0];
        if self.register == RSP && !self.is_memory {
            target = stack;
        }
        machine
            .memory
            .write_slice(&FUNCTION, GuestAddress(target))
            .unwrap();
        if outcome == Outcome::RefusedTarget {
            target = REFUSED;
        }
        let mut value = target;
        if self.is_memory {
            let base = if self.register == RSP {
                stack
            } else {
                data + 0x300
            };
            let operand = GuestAddress(base + u64::from(DISPLACEMENT));
            machine.memory.write_obj(target, operand).unwrap();
            value = base;
        }
        if outcome == Outcome::MissingOperand {
            value = UNMAPPED;
        }
        cpu.set_reg(self.register, value, 8);

        let (mut code, _) = self.beginning();
        code.extend(self.encoding());
        code.push(HLT);
        machine
            .memory
            .write_slice(&code, GuestAddress(CODE))
            .unwrap();
    }

    /// Run the program in native code and in the interpreter, first without and then with
    /// a translation in the fast TLB.
    fn check(self, outcome: Outcome) {
        let mut machines = [(); 2].map(|()| Machine::new(self.mode));
        for machine in &mut machines {
            self.prepare(machine, outcome);
        }
        let [native, direct] = &mut machines;
        let (start, stack) = (native.cpu.regs.clone(), native.cpu.regs.rsp);
        let mut entries = vec![CODE];
        if outcome == Outcome::Taken {
            let is_in_stack = self.register == RSP && !self.is_memory;
            entries.push(if is_in_stack { stack } else { FUNCTIONS[0] });
        }
        let ((), spared) = with_spared_registers(|| install(&mut native.cpu, &entries));
        assert!(spared >= u64::from(self.names_all), "{self:?} {spared}");

        let (code, before) = self.beginning();
        // ADC, RET and the CALL are behind the others.
        let (retired, end) = match outcome {
            Outcome::Taken => (before + 3, code.len() + self.encoding().len()),
            _ => (before, code.len()),
        };
        let windows = [(self.mode.data(), 0x400), (stack - 0x10, 0x40)];
        let windows = if outcome == Outcome::MissingStack {
            &windows[..1]
        } else {
            &windows[..]
        };
        for pass in 0..3 {
            for cpu in [&mut native.cpu, &mut direct.cpu] {
                cpu.regs = start.clone();
                cpu.lazy_flags = Default::default();
            }
            let what = format!("{self:?} {outcome:?} pass {pass}");
            // The first pass fills the table of the regions.
            let hops = if pass == 0 { 16 } else { 1 };
            assert_eq!(run_chain(&mut native.cpu, hops, 100), retired, "{what}");
            assert_eq!(native.cpu.regs.rip, CODE + end as u64, "{what}");
            for _ in 0..retired {
                direct.cpu.step().unwrap();
            }
            let found = differences(native, direct, 0, windows);
            assert!(found.is_empty(), "{what}: {found:#?}");
            if outcome != Outcome::Taken {
                let steps = [native.cpu.step(), direct.cpu.step()].map(|step| format!("{step:?}"));
                assert_eq!(steps[0], steps[1], "{what}");
                assert!(steps[0].starts_with("Err"), "{what}: {steps:?}");
            }
        }
    }
}

#[test]
fn calls_through_every_register_continue_in_the_function() {
    let outcomes = [
        Outcome::Taken,
        Outcome::RefusedTarget,
        Outcome::MissingOperand,
        Outcome::MissingStack,
    ];
    let mut count = 0;
    for mode in [Mode::Long, Mode::Protected32] {
        let is_long = mode == Mode::Long;
        for register in 0..if is_long { 16 } else { 8 } {
            for (is_memory, names_all) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                if names_all && !is_long {
                    continue;
                }
                let call = Call {
                    register,
                    is_memory,
                    mode,
                    names_all,
                };
                for outcome in outcomes.into_iter().filter(|&outcome| call.can(outcome)) {
                    call.check(outcome);
                    count += 1;
                }
            }
        }
    }
    assert_eq!(count, 64 + 62 + 30 + 60 + 16);
}
