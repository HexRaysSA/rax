//! Instruction stepping and diagnostic-fault translation for the AArch64 adapter.
use super::*;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod accelerated_tests;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod bounded_jit_tests;
#[cfg(test)]
mod el0_id_tests;
#[cfg(test)]
mod fp_access_tests;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod system_entry_tests;
#[cfg(test)]
mod undefined_tests;

impl Aarch64Vcpu {
    /// Preserve the separately saved observation phase and publish completed
    /// CPU retirement before an adapter exit, firmware callback, or error.
    pub(super) fn step_system_cpu(
        &mut self,
        fault_exit: bool,
    ) -> core::result::Result<CpuExit, ArmError> {
        let before = self.cpu.instruction_count();
        let result = if self.recorder.enabled.load(Ordering::Relaxed) {
            // Compilation and source revalidation perform extra fetches. The
            // access-recording API promises the interpreter's exact accesses.
            self.cpu.step_system_interpreted(fault_exit)
        } else if fault_exit {
            self.cpu.step_system_with_fault_exit()
        } else {
            self.cpu.step_system()
        };
        let delta = self.cpu.instruction_count().wrapping_sub(before);
        self.insn_count.fetch_add(delta, Ordering::Relaxed);
        result
    }

    /// Run at least one and up to `budget` instructions, in native code where
    /// possible. Returns the outcome and the number of attempts.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn step_system_accelerated(
        &mut self,
        budget: u64,
    ) -> (core::result::Result<CpuExit, ArmError>, u64) {
        let before = self.cpu.instruction_count();
        let outcome = self.cpu.step_system_accelerated(budget);
        let delta = self.cpu.instruction_count().wrapping_sub(before);
        self.insn_count.fetch_add(delta, Ordering::Relaxed);
        outcome
    }

    pub(super) fn step_micro(&mut self) -> Result<Option<VcpuExit>> {
        self.sync_uart_irq();
        if !self.resume_psci_if_ready()? {
            return Ok(Some(VcpuExit::Hlt));
        }
        let step = self.step_system_cpu(true);
        let result = match step {
            Ok(CpuExit::Continue) => Ok(None),
            Ok(CpuExit::Wfi | CpuExit::Wfe) => Ok(Some(VcpuExit::Hlt)),
            Ok(CpuExit::Hvc(immediate) | CpuExit::Smc(immediate)) => self.handle_psci(immediate),
            Ok(CpuExit::Halt | CpuExit::Shutdown) => {
                self.publish_terminal_exit()?;
                Ok(Some(VcpuExit::Shutdown))
            }
            Ok(other) => Err(Error::Emulator(format!(
                "unhandled AArch64 instruction exit at {:#x}: {other:?}",
                self.cpu.get_pc()
            ))),
            Err(ArmError::MemoryError(info)) => {
                use rax_core::error::{GuestMemoryFault, MemoryAccessKind, MemoryFaultKind};
                use rax_model_arm::common::cpu::MemoryFaultType;
                let access = match info.access {
                    AccessType::Write | AccessType::Atomic => MemoryAccessKind::Write,
                    AccessType::Read => MemoryAccessKind::Read,
                    AccessType::InstructionFetch => MemoryAccessKind::Fetch,
                };
                let kind = match info.fault_type {
                    MemoryFaultType::Translation => MemoryFaultKind::Unmapped,
                    MemoryFaultType::Permission => MemoryFaultKind::Permission,
                    _ => MemoryFaultKind::Other,
                };
                Err(GuestMemoryFault {
                    address: info.address,
                    size: 0,
                    access,
                    kind,
                }
                .into())
            }
            Err(ArmError::UndefinedInstruction(instruction)) => Err(Error::InvalidInstruction {
                pc: self.cpu.get_pc(),
                diagnosis: format!("undefined AArch64 encoding {instruction:#x}"),
            }),
            Err(ArmError::InvalidExceptionLevel(el)) => Err(Error::InvalidInstruction {
                pc: self.cpu.get_pc(),
                diagnosis: format!("privileged AArch64 instruction at EL{el}"),
            }),
            Err(error) => Err(Error::Emulator(format!(
                "AArch64 instruction failed at {:#x}: {error}",
                self.cpu.get_pc()
            ))),
        };
        result
    }

    pub(super) fn step_instruction(&mut self) -> Result<Option<VcpuExit>> {
        if let Some(exit) = self.stopped_exit() {
            return Ok(Some(exit));
        }
        if self.user.is_some() {
            return self.step_user();
        }
        if self.fault_exits {
            return self.step_micro();
        }
        // Pick up console input the VMM queued (mirrors one run() iteration).
        self.sync_uart_irq();
        if !self.resume_psci_if_ready()? {
            return Ok(Some(VcpuExit::Hlt));
        }
        let step = self.step_system_cpu(false);
        let r = match step {
            Ok(CpuExit::Continue) => Ok(None),
            Ok(CpuExit::Wfi) | Ok(CpuExit::Wfe) => Ok(Some(VcpuExit::Hlt)),
            Ok(CpuExit::Hvc(immediate)) | Ok(CpuExit::Smc(immediate)) => {
                self.handle_psci(immediate)
            }
            Ok(CpuExit::Halt) | Ok(CpuExit::Shutdown) => {
                self.publish_terminal_exit()?;
                Ok(Some(VcpuExit::Shutdown))
            }
            Ok(other) => Ok(Some(VcpuExit::Unknown(format!(
                "aarch64 exit {:?} at pc={:#x}",
                other,
                self.cpu.get_pc()
            )))),
            Err(e) => Ok(Some(VcpuExit::Unknown(format!(
                "aarch64 emulation error at pc={:#x}: {e}",
                self.cpu.get_pc()
            )))),
        };
        r
    }
}
