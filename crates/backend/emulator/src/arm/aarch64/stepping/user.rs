//! Steps of a user-mode vCPU, whose embedder handles the exceptions.

use super::*;

impl Aarch64Vcpu {
    /// Executes one EL0 instruction for a user-mode embedder.
    pub(in super::super) fn step_user(&mut self) -> Result<Option<VcpuExit>> {
        let pc = self.cpu.get_pc();
        let before = self.cpu.instruction_count();
        let record_memory = self.recorder.enabled.load(Ordering::Relaxed);
        let stepped = self.cpu.step_user_pauth(!record_memory);
        debug_assert_eq!(
            self.cpu.instruction_count().wrapping_sub(before),
            counted(&stepped),
            "{stepped:?} at {pc:#x}"
        );
        self.finish_user_step(pc, stepped)
    }

    /// Reports what the core's attempt at the instruction at `pc` means to the
    /// embedder, and publishes the number of retired instructions.
    pub(super) fn finish_user_step(
        &mut self,
        pc: u64,
        stepped: core::result::Result<CpuExit, ArmError>,
    ) -> Result<Option<VcpuExit>> {
        let counted = counted(&stepped);
        let event = |cpu: &mut AArch64Cpu,
                     user: &mut A64User,
                     ec: u8,
                     iss: u32|
         -> Result<Option<VcpuExit>> {
            // The exception's preferred return address is the instruction.
            cpu.set_pc(pc);
            user.not_retired = user.not_retired.wrapping_add(counted);
            user.trap = Some(A64UserTrap::Exception { ec, iss, pc });
            // Taking an exception clears the local exclusive monitor.
            cpu.clear_exclusive_monitor();
            Err(Error::GuestEvent { vector: ec })
        };
        let Some(user) = self.user.as_mut() else {
            return Err(Error::Emulator(
                "AArch64 user-mode step on a system vCPU".to_string(),
            ));
        };
        let result = match stepped {
            Ok(CpuExit::Continue) => Ok(None),
            Ok(CpuExit::Svc(imm)) => {
                user.trap = Some(if self.cpu.pstate_bits() & 16 != 0 {
                    A64UserTrap::Aarch32Svc {
                        imm,
                        pc,
                        len: self.cpu.instruction_size(),
                    }
                } else {
                    A64UserTrap::Svc {
                        imm: imm as u16,
                        pc,
                    }
                });
                self.cpu.clear_exclusive_monitor();
                Ok(Some(VcpuExit::SystemCall))
            }
            Ok(CpuExit::Breakpoint(imm)) => event(&mut self.cpu, user, A64_EC_BRK, imm & 0xFFFF),
            Ok(CpuExit::Halt) => {
                // HLT without halting debug enabled is UNDEFINED.
                self.cpu.clear_halt();
                event(&mut self.cpu, user, A64_EC_UNKNOWN, 0)
            }
            Ok(CpuExit::Hvc(_) | CpuExit::Smc(_) | CpuExit::Undefined(_)) => {
                event(&mut self.cpu, user, A64_EC_UNKNOWN, 0)
            }
            Ok(CpuExit::Wfi | CpuExit::Wfe) => {
                // Linux lets EL0 execute WFI/WFE; with no interrupt or event
                // source in user mode they complete as hints.
                self.cpu.clear_wait();
                Ok(None)
            }
            Ok(other) => Err(Error::Emulator(format!(
                "unexpected AArch64 user-mode exit at {pc:#x}: {other:?}"
            ))),
            Err(ArmError::ArchitecturalException { ec, iss, .. }) => {
                event(&mut self.cpu, user, ec, iss)
            }
            Err(ArmError::MemoryError(info)) => {
                self.cpu.set_pc(pc);
                Err(memory_fault(&info).into())
            }
            Err(
                ArmError::UndefinedInstruction(_)
                | ArmError::InvalidExceptionLevel(_)
                | ArmError::Unimplemented(_),
            ) => event(&mut self.cpu, user, A64_EC_UNKNOWN, 0),
            Err(error) => Err(Error::Emulator(format!(
                "AArch64 user-mode instruction failed at {pc:#x}: {error}"
            ))),
        };
        let not_retired = self.user.as_ref().map_or(0, |user| user.not_retired);
        self.insn_count.store(
            self.cpu.instruction_count().wrapping_sub(not_retired),
            Ordering::Relaxed,
        );
        result
    }
}

/// How many instructions the core has counted for an attempt that ended so.
fn counted(stepped: &core::result::Result<CpuExit, ArmError>) -> u64 {
    match stepped {
        Err(_) | Ok(CpuExit::Undefined(_)) => 0,
        Ok(_) => 1,
    }
}
