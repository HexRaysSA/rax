//! Faults that an instruction of native code reports as an [`Error`]. The guest
//! gets them here, so that native code goes on with its handler.

use rax_core::error::Error;

use crate::cpu::X86_64Vcpu;

const GENERAL_PROTECTION: u8 = 13;

impl X86_64Vcpu {
    /// Take the guest from the instruction at RIP to the handler of `error`, as the
    /// run loop does. Returns false if the run loop has to handle it. This includes
    /// a delivery that fails: another attempt has the same result.
    pub(super) fn jit_deliver_fault(&mut self, error: &Error) -> bool {
        if self.user_mode_enabled() {
            // The embedder gets the fault.
            return false;
        }
        let cr2 = self.sregs.cr2;
        let result = match *error {
            Error::PageFault { vaddr, error_code } => self.inject_page_fault(vaddr, error_code),
            Error::GeneralProtection { error_code } => {
                self.inject_exception(GENERAL_PROTECTION, Some(error_code))
            }
            _ => return false,
        };
        if result.is_err() {
            self.sregs.cr2 = cr2;
        }
        result.is_ok()
    }

    /// Whether the last native run has ended with a fault of the instruction at
    /// RIP that the guest has not received.
    pub(in crate::cpu) fn jit_has_fault(&self) -> bool {
        self.jit_fault.is_some()
    }

    /// Take that fault. A caller that drops it has to repeat the instruction.
    pub(in crate::cpu) fn jit_take_fault(&mut self) -> Option<Error> {
        self.jit_fault.take()
    }

    /// Take that fault to report it. The attempt ends the interrupt shadow of the
    /// instruction in front of it.
    pub(in crate::cpu) fn jit_report_fault(&mut self) -> Option<Error> {
        let fault = self.jit_take_fault()?;
        self.interrupt_inhibit = false;
        self.jit_vsib_resume_pc = None;
        self.attempted_rip = self.regs.rip;
        Some(fault)
    }
}
