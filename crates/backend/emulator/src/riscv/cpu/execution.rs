//! Executes instructions and native slices, and maps their results onto
//! [`VcpuExit`].
//!
//! A step is one instruction, one interrupt entry or one native slice. The
//! platform's inputs are sampled before every step. A slice therefore ends
//! before the next timer interrupt of a retired-instruction clock. The platform
//! samples its inputs again after each device access of a slice.

use std::sync::Arc;

use rax_contracts::{OwnerChanges, RetirementRun, RetirementStop, StopRanges, VCpu, VcpuExit};
use rax_core::attempt::Change;
use rax_core::error::{Error, GuestMemoryFault, MemoryAccessKind, Result};
use rax_core::sync::kick_bits;
use rax_core::timing;
use rax_isa_riscv::RiscVExit;
use rax_isa_riscv::cpu::{Priv, cause};

use super::{PendingEvent, RiscVVcpu, RvUserTrap};
use crate::riscv::sbi;

/// Instructions that native code runs before a wall-clock timer is sampled.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const WALL_CLOCK_SLICE: u64 = 32_768;

/// The interpreter executes fewer steps of [`VCpu::step_insns`] in less time
/// than native code needs to start.
const NATIVE_MINIMUM: u64 = 8;

/// The same if native code has to be compared with the memory every time.
const COMPARED_MINIMUM: u64 = 16;

/// On whose behalf the hart executes a step.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Caller {
    /// [`VCpu::run`] and the [`VCpu::step_insn`] family, which leave the
    /// retirement of a step to their callers.
    Run,
    /// [`run_steps`], which publishes the retirement after every step.
    Budget,
}

/// Result of one step of several instructions.
pub(in crate::riscv) struct Step {
    pub exit: Option<VcpuExit>,
    /// Instructions started. More than the retired ones when the last one
    /// trapped, or when the step only changed the state.
    pub steps: u64,
    /// The host asked the hart to return.
    pub yields: bool,
}

/// Execute steps of `cpu` until exactly `budget` instructions retired, an exit
/// or fault occurred, or a step did not retire. A run also ends in front of
/// `stops`, except for its first instruction. Each retirement is published to
/// the VM clock before the next step.
pub(in crate::riscv) fn run_steps<T: VCpu>(
    cpu: &mut T,
    budget: u64,
    stops: Option<&StopRanges>,
    mut step: impl FnMut(&mut T, u64) -> Result<Step>,
) -> RetirementRun {
    let mut retired = 0;
    let stops_here = |cpu: &T| stops.is_some_and(|stops| stops.contains(cpu.current_pc()));
    while retired < budget && (retired == 0 || !stops_here(cpu)) {
        let before = cpu.instruction_count();
        let result = step(cpu, budget - retired);
        let delta = cpu.instruction_count().wrapping_sub(before);
        if delta > budget - retired {
            return RetirementRun {
                retired,
                stop: RetirementStop::Fault(Error::Emulator(format!(
                    "step retired {delta} instructions, more than {}",
                    budget - retired
                ))),
            };
        }
        timing::record_retirement(delta);
        retired += delta;
        let stop = match result {
            Err(error) => RetirementStop::Fault(error),
            Ok(Step {
                exit: Some(exit), ..
            }) => RetirementStop::Exit(exit),
            Ok(step) if step.steps != delta => RetirementStop::StateChange,
            Ok(step) if step.yields && retired < budget => RetirementStop::StateChange,
            Ok(_) => continue,
        };
        return RetirementRun { retired, stop };
    }
    RetirementRun {
        retired,
        stop: RetirementStop::BudgetExhausted,
    }
}

impl RiscVVcpu {
    /// Run up to `max_insns` instructions in native code, or one step with the
    /// interpreter. Returns the last exit and the number of steps, which
    /// exceeds the retirement when the last one trapped.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn exec_step(&mut self, max_insns: u64, caller: Caller) -> (RiscVExit, u64) {
        use rax_isa_riscv::NativeOutcome;

        self.attempted = self.cpu.pc();
        // Code for one instruction is slower than the interpreter. Code for the
        // last instruction of a budget would run only when another one ends
        // there.
        if self.jit_enabled && max_insns > 1 {
            let options = self.slice_options(caller);
            let run = self.cpu.run_native_slice(max_insns, &options);
            match run.outcome {
                NativeOutcome::Exit(exit) => {
                    self.attempted = self.last_address(exit);
                    return (exit, run.consumed);
                }
                NativeOutcome::Device(pc) => {
                    self.attempted = pc;
                    return (RiscVExit::Continue, run.consumed);
                }
                NativeOutcome::Boundary | NativeOutcome::Interpret if run.consumed != 0 => {
                    return (RiscVExit::Continue, run.consumed);
                }
                NativeOutcome::Boundary | NativeOutcome::Interpret => {}
            }
        }
        self.interpret_step()
    }

    /// Address of the instruction with which a native slice ended in `exit`.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn last_address(&self, exit: RiscVExit) -> u64 {
        const MEPC: u16 = 0x341;
        const SEPC: u16 = 0x141;

        let pc = self.cpu.pc();
        match exit {
            // The trap is delivered already. A process hart uses the machine
            // trap frame.
            RiscVExit::Trap(_) => {
                let register = if self.cpu.privilege() == Priv::Supervisor {
                    SEPC
                } else {
                    MEPC
                };
                self.cpu.csr_read(register).unwrap_or(pc)
            }
            RiscVExit::Wfi => pc.wrapping_sub(4),
            RiscVExit::Ecall | RiscVExit::Ebreak | RiscVExit::Continue => pc,
        }
    }

    /// What a native slice does itself. Its result has to be the one of single
    /// steps with [`poll_vm_clock`](Self::poll_vm_clock) before each of them.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn slice_options(&self, caller: Caller) -> rax_isa_riscv::SliceOptions {
        use rax_isa_riscv::{SliceOptions, SliceTime};

        let Some(platform) = &self.platform else {
            return SliceOptions {
                process: self.user.is_some(),
                continues_in_handlers: false,
                time: SliceTime::Fixed,
            };
        };
        // `run_steps` publishes the retirement of each step. `run` leaves that
        // to its caller.
        let time_advances = !platform.uses_retired_clock()
            || (caller == Caller::Budget && platform.has_current_clock());
        SliceOptions {
            process: false,
            // `run_steps` reports a trap as a step that did not retire.
            continues_in_handlers: caller == Caller::Run && platform.architectural_traps(),
            time: if time_advances {
                SliceTime::Memory
            } else {
                SliceTime::Fixed
            },
        }
    }

    #[cfg(not(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    fn exec_step(&mut self, _max_insns: u64, _caller: Caller) -> (RiscVExit, u64) {
        self.attempted = self.cpu.pc();
        self.interpret_step()
    }

    fn interpret_step(&mut self) -> (RiscVExit, u64) {
        let exit = if self.user.is_some() {
            self.cpu.step_for_process()
        } else {
            self.cpu.step()
        };
        (exit, 1)
    }

    /// Instructions that can run until the platform's inputs change by
    /// themselves. Other changes raise the hart's kick.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn sampling_interval(&self) -> Result<u64> {
        let Some(platform) = &self.platform else {
            return Ok(u64::MAX);
        };
        if !platform.uses_retired_clock() {
            return Ok(WALL_CLOCK_SLICE);
        }
        let assertion = platform.next_timer_assertion(self.id)?;
        Ok(assertion.map_or(u64::MAX, |delay| {
            u64::try_from(delay).unwrap_or(u64::MAX).max(1)
        }))
    }

    /// Forget host pointers and check native code against memory again. The
    /// embedder of a process hart can change the address space between calls
    /// without telling the hart.
    pub(super) fn refresh_address_space(&mut self) {
        self.forget_translations();
        self.recheck_code();
    }

    /// Drop the page translations of native code. The interpreter has none.
    pub(super) fn forget_translations(&mut self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.cpu.forget_jit_translations();
    }

    /// Compare native code with memory before it runs again.
    pub(super) fn recheck_code(&mut self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.cpu.recheck_jit_code();
    }

    /// Consume the notifications that the next step accounts for. A later one
    /// ends the next native slice.
    fn take_notifications(&mut self) {
        let bits = self.cpu.kick().take(kick_bits::RUN_NOTIFICATIONS);
        if bits & kick_bits::TLB != 0 {
            self.forget_translations();
        }
        if bits & kick_bits::SMC != 0 {
            self.recheck_code();
        }
    }

    /// Whether the host asked the hart to return, for example to stop all
    /// harts for a checkpoint.
    pub(super) fn control_requested(&self) -> bool {
        self.cpu.kick().peek() & !kick_bits::RUN_NOTIFICATIONS != 0
    }

    /// Execute one step of at most `max_insns` instructions.
    pub(super) fn step_batch(
        &mut self,
        caller: Caller,
        max_insns: u64,
    ) -> Result<(Option<VcpuExit>, u64)> {
        if self.user.is_some() {
            self.step_user(caller, max_insns)
        } else {
            self.step_system(caller, max_insns)
        }
    }

    /// Execute up to `budget` steps as [`VCpu::step_insns`] describes.
    pub(super) fn step_until(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
        changes: OwnerChanges,
    ) -> Result<Option<VcpuExit>> {
        self.ensure_checkpoint_active()?;
        self.has_owner_changes |= changes == OwnerChanges::Possible;
        let minimum = match changes {
            OwnerChanges::Possible => COMPARED_MINIMUM,
            OwnerChanges::None => NATIVE_MINIMUM,
        };
        let is_native = self.jit_enabled() && budget >= minimum;
        if is_native {
            if std::mem::take(&mut self.has_owner_changes) {
                self.refresh_address_space();
            }
            self.set_native_stops(until);
        }
        let mut remaining = budget;
        loop {
            self.attempted = self.cpu.pc();
            let is_first = remaining == budget;
            if remaining == 0
                || until == Some(self.attempted)
                || !is_first && self.stop_ranges.contains(self.attempted)
            {
                *attempted = self.attempted;
                return Ok(None);
            }
            let slice = if is_native { remaining } else { 1 };
            let result = self.step_batch(Caller::Run, slice);
            *attempted = self.attempted;
            let (exit, consumed) = result?;
            if exit.is_some() || self.control_requested() {
                return Ok(exit);
            }
            remaining = remaining.saturating_sub(consumed.max(1));
        }
    }

    /// Return from native code in front of the instructions in the stop ranges
    /// and of the one at `until`.
    fn set_native_stops(&mut self, until: Option<u64>) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            self.cpu.set_native_stop_ranges(&self.stop_ranges);
            self.cpu.set_native_stop(until);
        }
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        let _ = until;
    }

    /// Execute steps of the hart as [`run_steps`] describes.
    pub(super) fn run_steps(
        &mut self,
        budget: u64,
        stops: Option<&Arc<StopRanges>>,
    ) -> RetirementRun {
        if self.user.is_some() {
            self.refresh_address_space();
        }
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if let Some(stops) = stops {
            self.cpu.set_native_stop_ranges(stops);
            self.has_run_stops = true;
        } else if std::mem::take(&mut self.has_run_stops) {
            self.cpu.set_native_stop_ranges(&Arc::default());
        }
        run_steps(
            self,
            budget,
            stops.map(|stops| &**stops),
            |cpu, remaining| {
                cpu.ensure_checkpoint_active()?;
                let (exit, steps) = cpu.step_batch(Caller::Budget, remaining)?;
                Ok(Step {
                    exit,
                    steps,
                    yields: cpu.control_requested(),
                })
            },
        )
    }

    /// Executes up to `max_insns` U-mode instructions for a user-mode embedder.
    pub(super) fn step_user(
        &mut self,
        caller: Caller,
        max_insns: u64,
    ) -> Result<(Option<VcpuExit>, u64)> {
        let Some(last_fault) = self.user.as_ref().map(|user| user.last_fault.clone()) else {
            return Err(Error::Emulator(
                "RISC-V user-mode step on a system vCPU".to_string(),
            ));
        };
        *last_fault.lock().unwrap() = None;
        self.take_notifications();
        let (exit, consumed) = self.exec_step(max_insns, caller);
        let post_pc = self.cpu.pc();
        match exit {
            RiscVExit::Continue | RiscVExit::Wfi => Ok((None, consumed)),
            RiscVExit::Ecall => {
                // The supervisor's return from the call resumes after it.
                self.cpu.set_pc(post_pc.wrapping_add(4));
                self.cpu.clear_reservation();
                let user = self.user.as_mut().expect("checked above");
                user.ecalls = user.ecalls.wrapping_add(1);
                user.trap = Some(RvUserTrap::Ecall { pc: post_pc });
                Ok((Some(VcpuExit::SystemCall), consumed))
            }
            RiscVExit::Ebreak => {
                self.cpu.clear_reservation();
                let user = self.user.as_mut().expect("checked above");
                user.trap = Some(RvUserTrap::Exception {
                    cause: cause::BREAKPOINT,
                    tval: post_pc,
                    pc: post_pc,
                });
                Err(Error::GuestEvent {
                    vector: cause::BREAKPOINT as u8,
                })
            }
            RiscVExit::Trap(trap) => {
                // Undo the M-mode trap entry: the embedder is the supervisor.
                let epc = self.cpu.csr_read(0x341).unwrap_or(post_pc);
                self.cpu.set_privilege(Priv::User);
                self.cpu.set_pc(epc);
                self.cpu.clear_reservation();
                let recorded = last_fault.lock().unwrap().take();
                match trap.cause {
                    cause::INSTR_ACCESS_FAULT
                    | cause::LOAD_ACCESS_FAULT
                    | cause::STORE_ACCESS_FAULT => {
                        let access = match trap.cause {
                            cause::INSTR_ACCESS_FAULT => MemoryAccessKind::Fetch,
                            cause::LOAD_ACCESS_FAULT => MemoryAccessKind::Read,
                            _ => MemoryAccessKind::Write,
                        };
                        // A fault the translation did not see (an address
                        // beyond XLEN masking) reports the trap value.
                        let fault = recorded
                            .unwrap_or_else(|| GuestMemoryFault::unmapped(trap.tval, 0, access));
                        Err(Error::GuestAccess(fault))
                    }
                    other => {
                        let user = self.user.as_mut().expect("checked above");
                        user.trap = Some(RvUserTrap::Exception {
                            cause: other,
                            tval: trap.tval,
                            pc: epc,
                        });
                        Err(Error::GuestEvent {
                            vector: other.min(u64::from(u8::MAX)) as u8,
                        })
                    }
                }
            }
        }
    }

    pub(super) fn uses_coordinated_uart(&self) -> bool {
        self.platform
            .as_ref()
            .is_some_and(|platform| platform.has_bound_serial())
    }

    fn pop_event(&mut self) -> Result<Option<VcpuExit>> {
        let mut pending = self
            .pending
            .lock()
            .map_err(|_| Error::Emulator("RISC-V event queue poisoned".into()))?;
        if let Some(PendingEvent::MmioWrite { addr, data }) = pending.front()
            && self.uses_coordinated_uart()
        {
            self.uart_write_issued = true;
            return Ok(Some(VcpuExit::MmioWrite {
                addr: *addr,
                data: data.clone(),
            }));
        }
        let event = pending.pop_front();
        Ok(event.map(|event| match event {
            PendingEvent::MmioWrite { addr, data } => VcpuExit::MmioWrite { addr, data },
            PendingEvent::Shutdown => {
                self.halted = true;
                VcpuExit::Shutdown
            }
            PendingEvent::Failure { reason, halt } => {
                self.halted = halt;
                VcpuExit::Unknown(reason)
            }
            PendingEvent::Debug => {
                self.halted = true;
                VcpuExit::Debug
            }
        }))
    }

    fn platform_shutdown(&self) -> bool {
        self.platform
            .as_ref()
            .is_some_and(|platform| platform.shutdown())
    }

    fn step_system(&mut self, caller: Caller, max_insns: u64) -> Result<(Option<VcpuExit>, u64)> {
        if self.platform_shutdown() {
            return Ok((Some(VcpuExit::Shutdown), 1));
        }
        if self.halted {
            return Ok((Some(VcpuExit::Hlt), 1));
        }
        if let Some(exit) = self.pop_event()? {
            return Ok((Some(exit), 1));
        }
        let step = self
            .platform
            .as_ref()
            .and_then(|platform| platform.begin_step(self.id));
        self.take_notifications();
        self.poll_vm_clock()?;
        if self.waiting_for_interrupt {
            if !self.cpu.locally_enabled_interrupt_pending() {
                return Ok((Some(VcpuExit::Hlt), 1));
            }
            self.waiting_for_interrupt = false;
        }
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let max_insns = if self.jit_enabled && max_insns > 1 {
            max_insns.min(self.sampling_interval()?)
        } else {
            max_insns
        };
        let (exit, consumed) = self.exec_step(max_insns, caller);
        // An SBI call of this hart can wait for the steps of the others.
        drop(step);
        // `run_steps` publishes the retirement first.
        if caller != Caller::Budget {
            self.poll_vm_clock()?;
        }
        if self.platform_shutdown() {
            return Ok((Some(VcpuExit::Shutdown), consumed));
        }
        let architectural_traps = || {
            self.platform
                .as_ref()
                .is_some_and(|platform| platform.architectural_traps())
        };
        let terminal = match exit {
            RiscVExit::Wfi
                if self
                    .platform
                    .as_ref()
                    .is_some_and(|p| p.supports_interrupt_wait(p.sv39_enabled())) =>
            {
                self.waiting_for_interrupt = true;
                return Ok((Some(VcpuExit::Hlt), consumed));
            }
            RiscVExit::Continue | RiscVExit::Wfi => None,
            RiscVExit::Ecall
                if self.cpu.privilege() == Priv::Supervisor
                    && self.cpu.csr_read(0x305).unwrap_or(0) == 0
                    && self.platform.is_some() =>
            {
                let platform = self.platform.as_ref().unwrap();
                match sbi::handle_ecall(self.id, &mut self.cpu, platform) {
                    sbi::SbiOutcome::Continue => None,
                    sbi::SbiOutcome::HartParked => {
                        // Another hart can already have started this one again.
                        let status = platform.sbi_hart_status(self.id.into());
                        if status != Some(sbi::HsmState::Suspended) {
                            self.cpu.attempt_log().change(Change::Stopped);
                        }
                        self.waiting_for_interrupt = true;
                        return Ok((Some(VcpuExit::Hlt), consumed));
                    }
                    sbi::SbiOutcome::SystemShutdown => Some(PendingEvent::Shutdown),
                }
            }
            RiscVExit::Ecall if architectural_traps() => {
                self.cpu.deliver_ecall_trap();
                None
            }
            RiscVExit::Ebreak if architectural_traps() => {
                self.cpu.deliver_ebreak_trap();
                None
            }
            // The core entered the selected vector before reporting the fault.
            RiscVExit::Trap(_) if architectural_traps() => None,
            RiscVExit::Ecall => {
                let syscall = self.cpu.x(17);
                let code = self.cpu.x(10);
                Some(if syscall == 93 && code != 0 {
                    PendingEvent::Failure {
                        reason: format!("riscv ecall failure: code={code:#x}"),
                        halt: true,
                    }
                } else {
                    PendingEvent::Shutdown
                })
            }
            RiscVExit::Ebreak => Some(PendingEvent::Debug),
            RiscVExit::Trap(t) => Some(PendingEvent::Failure {
                reason: format!(
                    "riscv trap: cause={} tval={:#x} pc={:#x}",
                    t.cause,
                    t.tval,
                    self.cpu.pc()
                ),
                halt: true,
            }),
        };
        if let Some(event) = terminal {
            self.pending
                .lock()
                .map_err(|_| Error::Emulator("RISC-V event queue poisoned".into()))?
                .push_back(event);
        }
        Ok((self.pop_event()?, consumed))
    }
}
