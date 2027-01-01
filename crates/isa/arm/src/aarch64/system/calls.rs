//! The instructions that call a higher exception level or stop at a breakpoint.
//!
//! A guest has the exception levels up to the one that it starts at, or up to the
//! current one if that is higher. `HVC` and `SMC` to such a level follow its controls
//! and take an exception. Firmware that the embedder emulates has the other levels. A
//! call to one of them is an exit, whatever its controls contain, because the guest
//! has never been where they are written.

use super::exceptions::SyndromeRegister;
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::system::exceptions::ExceptionType;
use rax_model_arm::aarch64::control::{hcr, scr};
use rax_model_arm::common::cpu::{ArmError, CpuExit};

/// The exception classes of an instruction in AArch64 and in AArch32 state.
type Classes = [u64; 2];

const SUPERVISOR_CALL: Classes = [0x15, 0x11];
const HYPERVISOR_CALL: Classes = [0x16, 0x12];
const SECURE_MONITOR_CALL: Classes = [0x17, 0x13];

impl AArch64Cpu {
    fn guest_has_level(&self, el: u8) -> bool {
        el <= self.config.initial_el.max(self.current_el)
    }

    /// `HVC #immediate` with the encoding `instruction`.
    pub(super) fn hypervisor_call(
        &self,
        instruction: u32,
        immediate: u16,
    ) -> Result<CpuExit, ArmError> {
        let is_enabled =
            self.current_el != 0 && (!self.guest_has_level(2) || self.enables_hypervisor_calls());
        if is_enabled {
            Ok(CpuExit::Hvc(immediate))
        } else {
            Err(ArmError::UndefinedInstruction(instruction))
        }
    }

    /// Whether the controls of EL2 and EL3 permit `HVC` at the current level, which
    /// is not EL0.
    fn enables_hypervisor_calls(&self) -> bool {
        let controls = self.pauth_controls();
        let has = |el: u8| controls.implemented_els & (1 << el) != 0;
        let is_enabled = if has(3) {
            controls.scr_el3 & scr::HCE != 0
        } else {
            controls.hcr_el2 & hcr::HCD == 0
        };
        is_enabled && has(2) && (self.current_el != 1 || controls.el2_enabled())
    }

    /// `SMC #immediate` with the encoding `instruction`, as
    /// AArch64_CheckForSMCUndefOrTrap() decides.
    pub(super) fn secure_monitor_call(
        &self,
        instruction: u32,
        immediate: u16,
    ) -> Result<CpuExit, ArmError> {
        let controls = self.pauth_controls();
        let is_trapped = self.current_el == 1
            && self.guest_has_level(2)
            && controls.el2_enabled()
            && controls.hcr_el2 & hcr::TSC != 0;
        let is_enabled =
            controls.implemented_els & (1 << 3) != 0 && controls.scr_el3 & scr::SMD == 0;
        if self.current_el == 0 {
            Err(ArmError::UndefinedInstruction(instruction))
        } else if is_trapped {
            Err(ArmError::ArchitecturalException {
                ec: SECURE_MONITOR_CALL[0] as u8,
                iss: immediate.into(),
                target_el: Some(2),
            })
        } else if self.guest_has_level(3) && !is_enabled {
            Err(ArmError::UndefinedInstruction(instruction))
        } else {
            Ok(CpuExit::Smc(immediate))
        }
    }

    /// Take the exception of an instruction that has executed with the result
    /// `exit`, if the guest has the exception level that it leads to. Otherwise the
    /// result is the same `exit`, which is for the embedder. The PC and PSTATE.BTYPE were
    /// `address` and `branch_type` before the instruction.
    pub(in crate::aarch64) fn enter_called_level(
        &mut self,
        exit: CpuExit,
        address: u64,
        branch_type: u8,
    ) -> Result<CpuExit, ArmError> {
        // The PC is after the instruction, which is the preferred return address.
        match exit {
            CpuExit::Svc(immediate) => {
                let syndrome = self.call_syndrome(SUPERVISOR_CALL, immediate as u16);
                self.enter_sync_exception(syndrome, None)?;
            }
            // Its preferred return address is the instruction itself, and SPSR has the
            // type of the branch to it. At the breakpoint of a debugger, which wants the
            // exit, nothing has executed.
            CpuExit::Breakpoint(immediate) if self.pc != address => {
                self.pc = address;
                self.btype = branch_type;
                self.enter_sync_exception(SyndromeRegister::brk(immediate as u16), None)?;
            }
            CpuExit::Hvc(immediate) if self.guest_has_level(2) => {
                let target = self.current_el.max(2);
                let syndrome = self.call_syndrome(HYPERVISOR_CALL, immediate);
                self.take_exception(target, ExceptionType::Synchronous, syndrome)?;
            }
            CpuExit::Smc(immediate) if self.guest_has_level(3) => {
                let syndrome = self.call_syndrome(SECURE_MONITOR_CALL, immediate);
                self.take_exception(3, ExceptionType::Synchronous, syndrome)?;
            }
            exit => return Ok(exit),
        }
        Ok(CpuExit::Continue)
    }

    fn call_syndrome(&self, classes: Classes, immediate: u16) -> SyndromeRegister {
        const CLASS_SHIFT: u32 = 26;
        const IS_32_BITS: u64 = 1 << 25;

        let class = classes[usize::from(self.aarch32.is_some())];
        let length = if self.last_instruction_size == 2 {
            0
        } else {
            IS_32_BITS
        };
        SyndromeRegister::from_raw(class << CLASS_SHIFT | length | u64::from(immediate))
    }
}
