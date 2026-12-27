//! Traps, services of a virtual machine, and returns from handlers.
use super::*;
use crate::exception::{call_outcome, trap_outcome};
use crate::hardware::Event as MonitorEvent;
use crate::hvm::events::{Event, Resume};

impl HexagonVcpu {
    pub(super) fn trap(&mut self, register: Option<u8>, number: u8) -> Outcome {
        if self.hardware.is_some() {
            return self.trap_to_monitor(register, number);
        }
        if self.hvm.is_some() {
            return self.trap_to_machine(register, number);
        }
        let outcome = trap_outcome(register.is_some());
        if outcome.is_ok() {
            self.set_pc(self.regs.pc().wrapping_add(4));
            self.retire_exception()?;
        }
        outcome
    }

    /// Retire a packet that PKTCOUNT leaves out, because it has raised an
    /// exception itself. The PC is already the next one.
    fn retire_exception(&mut self) -> Outcome {
        let issued = self.issued_uncounted();
        self.retire_as(issued)
    }

    fn trap_to_monitor(&mut self, register: Option<u8>, number: u8) -> Outcome {
        let pc = self.regs.pc();
        let mut issued = self.issued();
        let hw = self.hardware.as_deref_mut().expect("Monitor");
        if hw.exception_active() {
            // A nested trap is an exception of the packet itself.
            return Ok(Some(VcpuExit::Exception(number)));
        }
        let event = MonitorEvent::Trap { register, number };
        if counters::exception(Some(hw), true, Some(event), false) {
            issued.counter = None;
        }
        let delivery = hw.deliver(event, pc, &mut self.regs.r);
        if delivery.entered_handler {
            self.end_reservation();
        }
        self.set_pc(delivery.target);
        self.retire_as(issued)
    }

    pub(super) fn return_from_handler(&mut self) -> Outcome {
        let issued = self.issued();
        let Some(hw) = self.privileged() else {
            return Ok(Some(VcpuExit::Exception(decode::SUPERVISOR_PRIVILEGE)));
        };
        let target = hw.read(3);
        hw.return_from_exception(hw.read(6));
        self.set_pc(target);
        self.retire_as(issued)
    }

    /// Enter the handler of a virtual machine for `trap0`, or do the service
    /// that `trap1` stands for.
    fn trap_to_machine(&mut self, register: Option<u8>, number: u8) -> Outcome {
        const CLEAR_MAP: u8 = 10;
        const CACHE: u8 = 13;
        let next = self.regs.pc().wrapping_add(4);
        let vm = self.hvm.as_mut().expect("virtual machine");
        let resume = match register {
            None => Ok(vm.dispatch(Event::Trap(number), next, &mut self.regs.r)),
            Some(register) if number == CACHE => {
                // Only this service looks at memory, for which the machine has
                // to be there. An error leaves everything as it was.
                let (mut vm, mut r) = (vm.clone(), self.regs.r);
                let resume = vm.service(register, number, &mut r, |at, bytes| {
                    self.read_packet_ram(at.into(), bytes).is_ok()
                });
                if resume.is_ok() {
                    (self.hvm, self.regs.r) = (Some(vm), r);
                }
                resume.map_err(|error| (error, register))
            }
            Some(register) => vm
                .service(register, number, &mut self.regs.r, |_, _| false)
                .map_err(|error| (error, register)),
        };
        let resume = match resume {
            Ok(resume) => resume,
            Err((error, register)) => return call_outcome(error, register, number),
        };
        // Section 9.6: vmclrmap and vmcache return after the old copies are
        // purged from the virtual machine, which includes its other processors.
        if register.is_some() && matches!(number, CLEAR_MAP | CACHE) {
            self.end_old_translations();
        }
        self.set_pc(match resume {
            Resume::Transfer(target) => target,
            _ => next,
        });
        self.retire_exception()?;
        if resume == Resume::Stop {
            return Ok(Some(VcpuExit::Shutdown));
        }
        // The saved return address and the PC of the wait both name the next
        // packet.
        let waits = self.hvm.as_ref().is_some_and(|vm| vm.interrupts.waiting);
        Ok(waits.then_some(VcpuExit::Hlt))
    }
}
