//! Precise instruction attempts and user-mode architectural TF retirement.

use super::*;

impl X86_64Vcpu {
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[inline]
    pub(crate) fn jit_disabled_for_debugger(&self) -> bool {
        #[cfg(feature = "debug")]
        if self.debugger_active {
            return true;
        }
        self.jit_disabled_by_embedder
            || (self.regs.rflags & flags::bits::TF) != 0
            || (self.sregs.dr7 & 0xFF) != 0
            || self.user_single_step_enabled()
            || self.user_instruction_breakpoints_enabled()
    }

    /// Execute one instruction attempt and consume any STI/MOV-SS interrupt
    /// shadow that protected this boundary. Fetch/decode/execution faults also
    /// consume the shadow because delivery of that event ends inhibition.
    pub fn step(&mut self) -> Result<Option<VcpuExit>> {
        #[cfg(test)]
        {
            self.interpreted += 1;
        }
        self.attempt(Self::step_inner)
    }

    /// Like [`Self::step`] for the instruction at RIP, which `decoded` describes.
    /// The caller knows that its bytes and the mode have not changed since then.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(super) fn step_decoded(&mut self, decoded: &DecodeCacheEntry) -> Result<Option<VcpuExit>> {
        self.attempt(|cpu| cpu.step_decoded_inner(decoded))
    }

    /// Execute the instruction at RIP with `execute`, as [`Self::step`] describes.
    #[inline(always)]
    pub(super) fn attempt(
        &mut self,
        execute: impl FnOnce(&mut Self) -> Result<Option<VcpuExit>>,
    ) -> Result<Option<VcpuExit>> {
        self.io_completion_result()?;
        // A zero-progress native exit can fall straight through to step()
        // without another cache lookup. Consume the restart even if this
        // direct attempt faults during decode or exception delivery.
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            self.jit_vsib_resume_pc = None;
        }
        self.interrupt_inhibit = false;
        self.attempted_rip = self.regs.rip;
        let before = self.insn_count;
        self.instruction_faulted = false;
        let single_step = self.user_single_step_enabled();
        let debug_inhibited = self
            .user
            .as_mut()
            .is_some_and(|user| std::mem::take(&mut user.instruction_debug_inhibit));
        let breakpoints = if !debug_inhibited && self.regs.rflags & flags::bits::RF == 0 {
            self.user_instruction_breakpoint_hits()
        } else {
            0
        };
        if let Some(user) = &mut self.user {
            user.step_suppressed = false;
            // RF suppresses an instruction breakpoint, then clears at the
            // start of execution; it does not suppress a TF trace trap.
            if breakpoints == 0 {
                self.regs.rflags &= !flags::bits::RF;
            }
        }
        let result = if breakpoints != 0 {
            self.sregs.dr6 |= breakpoints;
            self.inject_exception(1, None).map(|()| None)
        } else {
            match execute(self) {
                Err(Error::AlignmentFault { .. }) => {
                    self.inject_exception(17, Some(0)).map(|()| None)
                }
                result => result,
            }
        };
        if !self.sregs.cs.l {
            // EIP wraps behind an instruction at the end of 4 GiB.
            self.regs.rip &= u64::from(u32::MAX);
        }
        let faulted = std::mem::take(&mut self.instruction_faulted);
        if result.is_err() || faulted {
            if self.user_mode_enabled()
                && breakpoints == 0
                && user_fault_frame(&result, self.sregs.dr6)
            {
                self.regs.rflags |= flags::bits::RF;
            }
            // A failed attempt (including a partially completed REP) did not
            // retire the instruction. Its architectural partial state remains.
            self.insn_count = before;
            if self.attempts.is_on() {
                self.end_faulted_attempt();
            }
        }
        let suppressed = self
            .user
            .as_mut()
            .is_some_and(|user| std::mem::take(&mut user.step_suppressed));
        if single_step
            && !faulted
            && !suppressed
            && matches!(&result, Ok(None))
            && self.user_trap_pending().is_none()
        {
            // This is a retired instruction. Do not decrement its count when
            // the user-mode exception report returns GuestEvent below.
            self.sregs.dr6 |= 1 << 14; // DR6.BS.
            self.inject_debug_trap()?;
        }
        result
    }

    /// Like [`Self::step`]. If native code has already let the interpreter
    /// attempt the instruction at RIP, return the fault of that attempt: another
    /// one would repeat its device accesses.
    pub(super) fn step_or_take_fault(&mut self) -> Result<Option<VcpuExit>> {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if let Some(fault) = self.jit_report_fault() {
            return Err(fault);
        }
        self.step()
    }

    /// Intel SDM 086 19.3.1.1: compare linear instruction addresses before
    /// fetch/decode and retirement. Four slots bound work and storage.
    pub(super) fn user_instruction_breakpoint_hits(&self) -> u64 {
        if self.user.is_none() {
            return 0;
        }
        let base = if self.sregs.cs.l {
            0
        } else {
            self.sregs.cs.base
        };
        let address = self.segment_linear(base, self.regs.rip);
        let registers = [
            self.sregs.dr0,
            self.sregs.dr1,
            self.sregs.dr2,
            self.sregs.dr3,
        ];
        registers
            .into_iter()
            .enumerate()
            .fold(0, |mask, (slot, value)| {
                let enabled = self.sregs.dr7 >> (slot * 2) & 3 != 0;
                let execution = self.sregs.dr7 >> (16 + slot * 4) & 3 == 0;
                mask | if enabled && execution && value == address {
                    1 << slot
                } else {
                    0
                }
            })
    }

    pub(super) fn user_instruction_breakpoints_enabled(&self) -> bool {
        self.user.is_some()
            && (0..4).any(|slot| {
                self.sregs.dr7 >> (slot * 2) & 3 != 0 && self.sregs.dr7 >> (16 + slot * 4) & 3 == 0
            })
    }

    /// Execute exactly one guest instruction with the same fault-delivery
    /// semantics as [`run`](Self::run): self-modifying-code caches are drained
    /// first, the instruction is decoded and executed, and any page fault or
    /// #GP it raises is delivered to the guest (returning `Ok(None)` so the
    /// next call resumes in the handler) precisely as the free-running loop
    /// would. The JIT and periodic LAPIC/yield housekeeping are intentionally
    /// bypassed so each call attempts one architectural instruction. A fault
    /// or a TF event between REP elements can return before full retirement.
    /// This is the precise primitive used by the embedding/debugger API.
    pub fn step_with_faults(&mut self) -> Result<Option<VcpuExit>> {
        if let Some(exit) = self.jit_callout_exit.take() {
            return Ok(Some(exit));
        }
        self.io_completion_result()?;
        if self.halted {
            return Ok(Some(VcpuExit::Hlt));
        }

        // Re-decode any code page modified since the previous instruction.
        self.drain_smc();

        match self.step_or_take_fault() {
            Ok(exit) => Ok(exit),
            Err(Error::PageFault { vaddr, error_code }) => {
                // Deliver #PF; RIP still points at the faulting instruction so
                // the pushed frame restarts it once the handler returns.
                match self.inject_page_fault(vaddr, error_code) {
                    Ok(()) => Ok(None),
                    Err(Error::PageFault { .. }) => {
                        // Fault during #PF delivery: escalate to #DF (vector 8).
                        self.inject_exception(8, Some(0))
                            .map_err(|e| Error::FaultDelivery {
                                fault: Box::new(Error::PageFault { vaddr, error_code }),
                                diagnosis: format!(
                                    "double fault delivery failed at RIP={:#x}: {e}",
                                    self.regs.rip
                                ),
                            })?;
                        Ok(None)
                    }
                    Err(e @ Error::GuestEvent { .. }) => Err(e),
                    Err(e) => Err(Error::FaultDelivery {
                        fault: Box::new(Error::PageFault { vaddr, error_code }),
                        diagnosis: format!(
                            "#PF delivery failed at vaddr={vaddr:#x} (error_code={error_code:#x}): {e}"
                        ),
                    }),
                }
            }
            Err(Error::GeneralProtection { error_code }) => {
                self.inject_exception(13, Some(error_code))
                    .map_err(|e| match e {
                        // User mode reports the #GP instead of delivering it.
                        e @ Error::GuestEvent { .. } => e,
                        e => Error::FaultDelivery {
                            fault: Box::new(Error::GeneralProtection { error_code }),
                            diagnosis: format!(
                                "#GP (error_code={error_code:#x}) delivery failed: {e}"
                            ),
                        },
                    })?;
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }
}

/// Fault frames set RF, unlike software interrupts and trap-class #DB/#BP.
/// A general-detect #DB is fault-class; an instruction breakpoint would keep
/// its incoming RF and is classified separately by the step wrapper.
fn user_fault_frame(result: &Result<Option<VcpuExit>>, dr6: u64) -> bool {
    match result {
        Err(Error::GuestAccess(_) | Error::PageFault { .. } | Error::GeneralProtection { .. }) => {
            true
        }
        Err(Error::GuestEvent { vector }) => {
            matches!(
                *vector,
                0 | 5 | 6 | 7 | 10 | 11 | 12 | 13 | 14 | 16 | 17 | 19 | 21
            ) || (*vector == 1 && dr6 & (1 << 13) != 0)
        }
        _ => false,
    }
}
