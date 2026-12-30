//! x86-64 user-mode adapter.
//!
//! Wraps an [`X86_64Vcpu`] in user mode (see
//! `rax_isa_x86_64::user_mode`) over an [`AddressSpace`]. The x86 core
//! returns control at ~1 ms time-slice boundaries on its own, which the
//! adapter reports as [`X86Exit::Yield`].

mod branch;

use rax_core::time::{Duration, Instant};
use std::sync::Arc;

use super::recording::{self, LONGEST, Outcome, RecordedIsa, Step};
use super::{AccessFault, CpuAddressSpace, Isa, is_called, is_observed, take_code_changes};
use rax_contracts::{RetirementStop, VCpu, VcpuExit};
use rax_core::error::Error;
use rax_core::sync::{VcpuKick, kick_bits};
use rax_isa_x86_64::{
    GDT_ENTRY_TLS_MAX, GDT_ENTRY_TLS_MIN, X86_64Vcpu, X86EventSource, X86SyscallInsn, X86UserEvent,
    X86UserTrap,
};
use rax_user_core::mm::{AddressSpace, CodeChanges, PAGE_SIZE};

/// Guest-physical frames the x86-64 MMU shadows and therefore must never be
/// handed out: the inline local-APIC MMIO page at 0xFEE0_0000.
pub const RESERVED_PHYS: [(u64, u64); 1] = [(0xFEE0_0000, PAGE_SIZE)];

/// Time slice of the core.
const SLICE: Duration = Duration::from_millis(1);
/// Most instructions between two looks at the clock while a recording is active.
/// They take a small part of a time slice.
const OBSERVED_RUN: u64 = 1 << 16;

/// Why an x86-64 user-mode run ended.
#[derive(Debug)]
pub enum X86Exit {
    /// A system-call instruction retired at `insn_rip`.
    Syscall {
        /// `SYSCALL` or `SYSENTER`.
        insn: X86SyscallInsn,
        /// Address of the instruction.
        insn_rip: u64,
    },
    /// An exception or software interrupt; RIP is the reporting instruction.
    Event(X86UserEvent),
    /// A memory access faulted; RIP is the faulting instruction.
    Fault(AccessFault),
    /// The time slice ended.
    Yield,
    /// The core failed in a way no guest program can cause.
    Internal(Error),
}

/// What a recording says about an instruction that ended a step with `exit`.
fn outcome(exit: &X86Exit) -> Option<Outcome> {
    match exit {
        X86Exit::Yield => None,
        X86Exit::Syscall { .. } => Some(Outcome::Emulated),
        // The instruction has completed if execution would go on after it.
        X86Exit::Event(event) if event.return_rip != event.insn_rip => match event.source {
            X86EventSource::SoftwareInterrupt => Some(Outcome::Emulated),
            _ => None,
        },
        X86Exit::Event(_) | X86Exit::Fault(_) | X86Exit::Internal(_) => Some(Outcome::Faulted),
    }
}

/// An x86-64 guest thread's CPU.
pub type X86UserCpu = CpuWithSpace<AddressSpace>;

/// A user CPU over the selected storage.
pub struct CpuWithSpace<M: CpuAddressSpace = AddressSpace> {
    vcpu: X86_64Vcpu,
    space: M,
    code_epoch: u64,
    /// [`CpuAddressSpace::mapping_epoch`] of the translations in the core.
    mapping_epoch: Option<u64>,
    entry: super::execution::Entry,
    /// Whether the initial address-space snapshot has been recorded.
    trace_started: bool,
}

impl X86UserCpu {
    /// Creates a CPU in the Linux `execve` user state over `space`, which
    /// must reserve [`RESERVED_PHYS`].
    pub fn new(space: &AddressSpace) -> Self {
        Self::with_space(space)
    }
}

impl<M: CpuAddressSpace> CpuWithSpace<M> {
    /// Creates a CPU over the selected storage with Linux `execve` user state.
    /// The storage must reserve [`RESERVED_PHYS`].
    pub fn with_space(space: &M) -> Self {
        let mut vcpu = X86_64Vcpu::new(0, space.physical_memory().clone());
        if rax_observability::memtrace::is_active() {
            // Native regions do their own loads and stores, which the MMU
            // access stream never sees. A trace needs the interpreter.
            vcpu.set_jit_enabled(false);
            VCpu::set_mem_recording(&mut vcpu, true);
        }
        let space = space.for_cpu(vcpu.kick());
        vcpu.enable_user_mode(Arc::new(space.clone()));
        vcpu.set_owner_reports_mappings(true);
        Self {
            vcpu,
            code_epoch: space.code_epoch(),
            space,
            mapping_epoch: None,
            entry: super::execution::Entry::new(),
            trace_started: false,
        }
    }

    /// A new CPU for another thread of the same process with this CPU's
    /// complete register state (integer, flags, x87/SSE/AVX, MXCSR, XCR0,
    /// FS/GS bases).
    pub fn clone_thread(&self) -> Self {
        self.clone_to_space(&self.space)
    }

    /// Copy user state into a fresh CPU over the selected address space.
    /// Translation and code caches belong to the new storage.
    pub fn clone_to_space<N: CpuAddressSpace>(&self, space: &N) -> CpuWithSpace<N> {
        let mut child = CpuWithSpace::with_space(space);
        if let Some(state) = self.vcpu.get_emulator_state() {
            let _ = child.vcpu.set_emulator_state(&state);
        }
        child
            .vcpu
            .set_xcr0(self.vcpu.xcr0())
            .expect("parent XCR0 is valid");
        *child.vcpu.user_regs_mut() = self.vcpu.user_regs().clone();
        child.vcpu.set_user_rflags(self.vcpu.user_rflags());
        child
            .vcpu
            .set_user_tsc_disabled(self.vcpu.user_tsc_disabled());
        child
            .vcpu
            .set_user_alignment_checks(self.vcpu.user_alignment_checks());
        // The mode, the TLS entries, and the data segment registers with
        // their cached descriptors (copy_thread; the FS/GS bases with them).
        child.vcpu.set_user_compat(self.vcpu.user_compat());
        for index in GDT_ENTRY_TLS_MIN..=GDT_ENTRY_TLS_MAX {
            if let Some(entry) = self.vcpu.user_gdt_entry(index) {
                child.vcpu.set_user_tls_entry(index, entry);
            }
        }
        child.vcpu.copy_user_data_segments(&self.vcpu);
        child
    }

    /// Runs 32-bit compatibility-mode code (an i386 process) or 64-bit code.
    pub fn set_compat(&mut self, compat: bool) {
        self.vcpu.set_user_compat(compat);
    }

    /// Whether the CPU runs compatibility-mode code.
    pub fn compat(&self) -> bool {
        self.vcpu.user_compat()
    }

    /// The underlying core.
    pub fn vcpu(&self) -> &X86_64Vcpu {
        &self.vcpu
    }

    /// Mutable access to the underlying core.
    pub fn vcpu_mut(&mut self) -> &mut X86_64Vcpu {
        &mut self.vcpu
    }

    /// The address space this CPU executes in.
    pub fn space(&self) -> &M {
        &self.space
    }

    /// Current RIP.
    pub fn pc(&self) -> u64 {
        self.vcpu.user_regs().rip
    }

    /// Discards every cached decode and compiled region.
    pub fn discard_native_code(&mut self) {
        self.vcpu.invalidate_all_code();
    }

    /// Runs until an operating-system event or the end of the time slice.
    ///
    /// An active trace or recording executes the slice through
    /// [`step`](Self::step) so the record is complete and independent of
    /// native-region promotion or inline fast-TLB hits.
    pub fn run(&mut self) -> X86Exit {
        if let Err(error) = self.admit() {
            return X86Exit::Internal(Error::Emulator(error));
        }
        self.trace_begin();
        if !is_observed() {
            let mut started = None;
            let result = loop {
                self.sync_native_code();
                if let Some(error) = self.space.fatal_error() {
                    return X86Exit::Internal(Error::Emulator(error));
                }
                let result = self.vcpu.run();
                if !matches!(result, Ok(VcpuExit::Hlt)) || !self.has_memory_changes() {
                    break result;
                }
                // Each run of the core has its own time slice.
                if started.get_or_insert_with(Instant::now).elapsed() >= SLICE {
                    break result;
                }
            };
            self.trace_flush();
            return self.exit(result);
        }
        // An observed CPU executes the slice one instruction at a time so no
        // record depends on native-region promotion. Mirror the
        // core's scheduling slice: a traced instruction is much slower,
        // but the guest-visible slicing behaviour stays bounded.
        let started = Instant::now();
        let mut unchecked = 0u64;
        loop {
            let mut retired = 1;
            let exit = match self.run_unrecorded(OBSERVED_RUN) {
                Some(run) => {
                    retired = run.1;
                    run.0
                }
                None => self.step(),
            };
            match exit {
                X86Exit::Yield => {
                    unchecked += retired;
                    let is_over = unchecked >= 256 && started.elapsed() >= SLICE;
                    if is_over || is_called(self.vcpu.kick()) {
                        self.trace_flush();
                        return X86Exit::Yield;
                    }
                    unchecked %= 256;
                }
                exit => {
                    self.trace_flush();
                    return exit;
                }
            }
        }
    }

    /// Runs up to `budget` instructions that an active recording does not need.
    /// Returns also how many have retired before the exit. `None` means that
    /// the next instruction has not run.
    #[inline(always)]
    fn run_unrecorded(&mut self, budget: u64) -> Option<(X86Exit, u64)> {
        let skip = recording::skip(&self.space, self.pc(), budget)?;
        let (exit, retired) = self.run_skip(&skip);
        (retired != 0 || !matches!(exit, X86Exit::Yield)).then_some((exit, retired))
    }

    fn run_skip(&mut self, skip: &recording::Skip) -> (X86Exit, u64) {
        let owner = self.vcpu.jit_pc_bounds();
        let bounds = recording::bounds(skip, self.pc(), owner);
        self.vcpu.set_jit_pc_bounds(bounds);
        let (exit, retired) = self.run_native(skip.count);
        self.vcpu.set_jit_pc_bounds(owner);
        // The core counts system calls, but no instruction that raises an
        // exception or an interrupt.
        let is_uncounted =
            matches!(exit, X86Exit::Event(_)) && outcome(&exit).is_none_or(Outcome::has_retired);
        recording::skipped(retired + u64::from(is_uncounted));
        (exit, retired)
    }

    /// Runs at most `budget` retired guest instructions, using bounded native
    /// JIT execution when eligible (`budget > 1` and no active trace or
    /// recording). A zero budget executes nothing and yields.
    pub fn run_budget(&mut self, budget: u64) -> X86Exit {
        self.run_budget_retired(budget).0
    }

    /// Runs at most `budget` retired guest instructions and returns both the
    /// exit reason and the exact number of retired instructions (`<= budget`).
    pub fn run_budget_retired(&mut self, budget: u64) -> (X86Exit, u64) {
        if budget == 0 {
            return (X86Exit::Yield, 0);
        }
        if budget == 1 || is_observed() {
            let mut retired = 0u64;
            while retired < budget {
                let exit = match self.run_unrecorded(budget - retired) {
                    Some((exit, count)) => {
                        retired += count;
                        exit
                    }
                    None => {
                        let exit = self.step();
                        retired += u64::from(matches!(exit, X86Exit::Yield));
                        exit
                    }
                };
                if !matches!(exit, X86Exit::Yield) {
                    return (exit, retired);
                }
                let is_outside = |(low, high)| !(low..high).contains(&self.pc());
                if is_called(self.vcpu.kick()) || self.vcpu.jit_pc_bounds().is_some_and(is_outside)
                {
                    break;
                }
            }
            return (X86Exit::Yield, retired);
        }
        self.run_native(budget)
    }

    /// [`run_budget_retired`](Self::run_budget_retired) for instructions that
    /// nobody observes.
    fn run_native(&mut self, budget: u64) -> (X86Exit, u64) {
        if let Err(error) = self.admit() {
            return (X86Exit::Internal(Error::Emulator(error)), 0);
        }
        self.trace_begin();
        let mut retired = 0;
        let result = loop {
            self.sync_native_code();
            if let Some(error) = self.space.fatal_error() {
                return (X86Exit::Internal(Error::Emulator(error)), retired);
            }
            let run = match self.vcpu.run_retirement_budget(budget - retired) {
                Ok(run) => run,
                Err(error) => break Err(error),
            };
            retired += run.retired;
            match run.stop {
                RetirementStop::StateChange if retired < budget && self.has_memory_changes() => {}
                RetirementStop::BudgetExhausted | RetirementStop::StateChange => {
                    break Ok(VcpuExit::Hlt);
                }
                RetirementStop::Exit(exit) => break Ok(exit),
                RetirementStop::Fault(error) => break Err(error),
            }
        };
        self.trace_flush();
        (self.exit(result), retired)
    }

    /// Where other threads request an answer from this CPU, see the
    /// [crate documentation](crate). An owner that runs several CPUs at the same
    /// time has to give it to [`CpuAddressSpace::register_kick`].
    pub fn kick(&self) -> &Arc<VcpuKick> {
        self.vcpu.kick()
    }

    /// Whether the core has stopped only because memory has changed.
    fn has_memory_changes(&self) -> bool {
        let kick = self.vcpu.kick();
        kick.is_pending() && !is_called(kick)
    }

    /// Runs exactly one instruction with the core's precise step (never
    /// native code); [`X86Exit::Yield`] when it retired without an event.
    pub fn step(&mut self) -> X86Exit {
        if let Err(error) = self.admit() {
            return X86Exit::Internal(Error::Emulator(error));
        }
        self.trace_begin();
        self.sync_memory();
        self.trace_instruction();
        if let Some(error) = self.space.fatal_error() {
            return X86Exit::Internal(Error::Emulator(error));
        }
        let recorded = self.record_instruction();
        let result = self
            .vcpu
            .step_with_faults()
            .map(|exit| exit.unwrap_or(VcpuExit::Hlt));
        self.trace_flush();
        let exit = self.exit(result);
        if let Some(mut step) = recorded {
            if let Some(log) = self.vcpu.access_log() {
                recording::report_accesses(&mut step, log);
            }
            step.after(|cells| {
                self.vcpu.read_registers(cells);
            });
            step.end(outcome(&exit));
        }
        exit
    }

    /// Records the initial address-space layout once execution is about to
    /// start (mappings do not exist yet when [`X86UserCpu::new`] runs).
    fn trace_begin(&mut self) {
        if !rax_observability::memtrace::is_active() {
            return;
        }
        if !self.trace_started {
            self.trace_started = true;
            self.trace_maps();
        }
    }

    fn trace_flush(&mut self) {
        if !rax_observability::memtrace::is_active() {
            return;
        }
        let mut records = Vec::new();
        VCpu::drain_mem_records(&mut self.vcpu, &mut records);
        rax_observability::memtrace::record(&records);
    }

    fn trace_maps(&self) {
        rax_observability::memtrace::record_maps(self.space.trace_mappings());
    }

    /// Whether the instruction at RIP branches when it runs (see
    /// [`branch`]): the end of a block step. Code the thread cannot fetch
    /// does not branch; its step faults.
    pub fn branch_ahead(&self) -> bool {
        let rip = self.vcpu.user_regs().rip;
        let mut code = [0u8; 15];
        let mut n = 0;
        while n < code.len() && self.space.fetch(rip + n as u64, &mut code[n..=n]).is_ok() {
            n += 1;
        }
        let rcx = self.vcpu.user_regs().rcx;
        branch::taken(&code[..n], self.vcpu.user_rflags(), rcx)
    }

    /// The width of the mode in bits.
    fn mode(&self) -> u8 {
        if self.vcpu.user_compat() { 32 } else { 64 }
    }

    /// Reads the instruction at `pc` and returns its length. The metadata
    /// decoder supplies the length; without a decoding, it is that of the
    /// prefix that the guest can fetch.
    fn read_instruction(&self, pc: u64, bytes: &mut [u8; LONGEST]) -> usize {
        let fetched = recording::fetch(&self.space, pc, &mut bytes[..15]);
        rax_isa_x86_64::decode::metadata::decode(self.mode().into(), pc, &bytes[..fetched])
            .map_or(fetched, |instruction| instruction.size as usize)
            .min(fetched)
    }

    /// Records the instruction at RIP for an active trace.
    fn trace_instruction(&self) {
        if !rax_user_core::trace::is_enabled() {
            return;
        }
        let pc = self.vcpu.user_regs().rip;
        let mut bytes = [0; LONGEST];
        let length = self.read_instruction(pc, &mut bytes);
        let isa = if self.vcpu.user_compat() {
            "i386"
        } else {
            Isa::X86_64.name()
        };
        rax_user_core::trace::write_insn(isa, pc, &bytes[..length]);
    }

    /// Announces the instruction at RIP to an active recording.
    fn record_instruction(&mut self) -> Option<Step> {
        if !recording::is_active() {
            return None;
        }
        let pc = self.vcpu.user_regs().rip;
        let here = recording::here(RecordedIsa::X86_64, self.mode(), &self.space, pc);
        let mut step =
            recording::begin(&self.space, here, |bytes| self.read_instruction(pc, bytes))?;
        step.before(|cells| {
            self.vcpu.read_registers(cells);
        });
        if let Some(log) = self.vcpu.access_log() {
            recording::watch(&step, log);
        }
        Some(step)
    }

    /// Drops the decodes and native code of guest code written since the
    /// last run.
    fn admit(&mut self) -> Result<(), String> {
        if self.entry.enter(&self.space)? {
            self.vcpu.invalidate_all_code();
        }
        Ok(())
    }

    /// Tells the core what has changed in the address space since the last run.
    /// System calls and other threads change it.
    fn sync_memory(&mut self) {
        // A change after this raises the kick again, which ends the run.
        self.vcpu.kick().take(kick_bits::RUN_NOTIFICATIONS);
        match take_code_changes(&self.space, &mut self.code_epoch) {
            CodeChanges::None => {}
            CodeChanges::Ranges(ranges) => {
                for (start, len) in ranges {
                    self.vcpu.invalidate_code_range(start, len);
                }
            }
            CodeChanges::All => self.vcpu.invalidate_all_code(),
        }
        let current = self.space.mapping_epoch();
        if current.is_none() || self.mapping_epoch != current {
            self.vcpu.invalidate_user_mappings();
            self.space.forget_held_pages();
            self.mapping_epoch = current;
        }
    }

    /// [`Self::sync_memory`] for a run that can use compiled code.
    fn sync_native_code(&mut self) {
        self.sync_memory();
        if !self.space.reports_code_changes() {
            self.vcpu.recheck_user_code();
        }
    }

    /// Classifies how a run or step ended.
    fn exit(&mut self, result: rax_core::error::Result<VcpuExit>) -> X86Exit {
        if let Some(error) = self.space.fatal_error() {
            return X86Exit::Internal(Error::Emulator(error));
        }
        let pc = self.vcpu.user_regs().rip;
        let trap = self.vcpu.take_user_trap();
        match (result, trap) {
            (Ok(VcpuExit::SystemCall), Some(X86UserTrap::SystemCall { insn, insn_rip })) => {
                X86Exit::Syscall { insn, insn_rip }
            }
            (Err(Error::GuestEvent { .. }), Some(X86UserTrap::Event(event))) => {
                X86Exit::Event(event)
            }
            // The x86 core yields `Hlt` at time-slice boundaries (and a step
            // reports it for a retired instruction); user mode turns a guest
            // HLT into #GP, so this is never a real halt.
            (Ok(VcpuExit::Hlt), None) => X86Exit::Yield,
            // A step whose event was recorded without an error return.
            (Ok(VcpuExit::Hlt), Some(X86UserTrap::Event(event))) => X86Exit::Event(event),
            (Err(Error::GuestAccess(fault)), None) => {
                X86Exit::Fault(AccessFault::from_memory(fault, pc))
            }
            (result, trap) => X86Exit::Internal(Error::Emulator(format!(
                "unexpected x86-64 user-mode exit at {pc:#x}: {result:?} (trap {trap:?})"
            ))),
        }
    }
}

impl<M: CpuAddressSpace> Drop for CpuWithSpace<M> {
    fn drop(&mut self) {
        // Emit the tail of the access stream and a final map snapshot before
        // the address space goes away.
        self.trace_flush();
        if self.trace_started {
            self.trace_maps();
        }
    }
}
