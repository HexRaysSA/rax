//! Cortex-M vCPU for instruction-level embedders.
//!
//! Drives the [`CortexMCpu`] Thumb core (Cortex-M4 by default: Armv7E-M,
//! integer and DSP; no Floating-point Extension) over guest memory that the
//! embedder owns completely. The System Control Space (NVIC, SysTick, SCB)
//! is modeled inside the core and reached through the system registers of
//! the vCPU state, not memory-mapped: addresses in `0xE000_E000` are
//! ordinary guest memory here.
//!
//! The fault policy matches the other ARM instruction engines: exceptions
//! are taken architecturally through the vector table at VTOR (SVC enters
//! SVCall; a BKPT, an unaligned multiple access, a division by zero with
//! CCR.DIV_0_TRP, or an invalid state enters UsageFault or HardFault as the
//! priorities and SHCSR enables decide), while a memory fault or an
//! UNDEFINED (or floating-point) instruction is returned to the embedder at
//! the faulting instruction, which does not retire. `WFI`/`WFE` report
//! [`VcpuExit::Hlt`]; a lockup is an error.

use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Mutex};

use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

use crate::cortex_m::cpu::run::Stop;
use crate::cortex_m::exception::number;
use crate::cortex_m::execute::Snapshot;
use crate::cortex_m::{CortexMCpu, CortexMVariant, EntryError, Fault};
use rax_contracts::{RetirementRun, RetirementStop, StopRanges, VCpu, VcpuExit};
use rax_core::attempt::AttemptLog;
use rax_core::error::{Error, GuestMemoryFault, MemoryAccessKind, MemoryFaultKind, Result};
use rax_core::sync::kick::VcpuKick;
use rax_memory::code_pages::CodePageDirectory;
use rax_memory::reservations::{MemoryDomain, Monitor, write_watches_active};
use rax_model_arm::common::cpu::{AccessType, ArmCpu, CpuExit};
use rax_model_arm::common::memory::{ArmMemory, MemResult, MemoryError, MmioHandler};
use rax_state::snapshot::{CortexMCpuState, CpuState};

mod context;

/// Guest memory with a local exclusive monitor. A failed access records the
/// first inaccessible byte.
#[derive(Debug)]
struct Bridge {
    mem: Arc<GuestMemoryMmap>,
    fault: Arc<Mutex<Option<GuestMemoryFault>>>,
    exclusive: Monitor,
    /// Requests to this processor. It finds the stores to its own code by
    /// itself and does not need a request for them.
    kick: Arc<VcpuKick>,
    /// The pages with compiled code of all processors.
    directory: Arc<CodePageDirectory>,
}

impl Bridge {
    fn fail(
        &self,
        addr: u64,
        len: usize,
        access: MemoryAccessKind,
        error: vm_memory::GuestMemoryError,
    ) -> MemoryError {
        let address = match error {
            vm_memory::GuestMemoryError::PartialBuffer { completed, .. } => {
                addr.saturating_add(completed as u64)
            }
            vm_memory::GuestMemoryError::InvalidGuestAddress(address) => address.0,
            _ => addr,
        };
        *self.fault.lock().unwrap() = Some(GuestMemoryFault::unmapped(address, len, access));
        MemoryError::Unmapped {
            addr: address,
            size: len,
            access: match access {
                MemoryAccessKind::Read => AccessType::Read,
                MemoryAccessKind::Write => AccessType::Write,
                MemoryAccessKind::Fetch => AccessType::InstructionFetch,
            },
        }
    }

    fn load(&self, addr: u64, buf: &mut [u8], access: MemoryAccessKind) -> MemResult<()> {
        let len = buf.len();
        rax_memory::atomic_ram::read_bytes_relaxed(&self.mem, addr, buf)
            .map_err(|error| self.fail(addr, len, access, error))
    }

    /// Whether nobody has to see the stores to the guest page at `host`: no
    /// monitor of a processor, no observer of writes and no compiler of
    /// another processor.
    fn admits_direct_stores(&self, host: usize) -> bool {
        let domain = self.exclusive.domain();
        if domain.has_single_monitor() {
            // The domain tracks pages of the host, two of which hold the guest
            // page if the region starts inside a page.
            return !write_watches_active()
                && !domain.has_page_reservation(host)
                && !domain.has_page_reservation(host + 0xFFF);
        }
        let admitted = self.exclusive.admits_direct_stores(host);
        // Pairs with the fence of a processor that has just announced a page
        // with code. Either this processor sees the announcement, or the other
        // one takes the pointer back.
        fence(Ordering::SeqCst);
        admitted && !self.directory.is_code_page(host)
    }
}

impl ArmMemory for Bridge {
    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.load(addr, buf, MemoryAccessKind::Read)
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        // Preflight range before writing, invalidate peer exclusive monitors,
        // and publish via data-race-free atomic_ram.
        self.exclusive
            .write_from(&self.mem, addr, data, Some(&self.kick))
            .map_err(|error| self.fail(addr, data.len(), MemoryAccessKind::Write, error))
    }

    fn fetch(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.load(addr, buf, MemoryAccessKind::Fetch)
    }

    fn mark_exclusive(&mut self, addr: u64, size: u8) {
        self.exclusive.mark(addr, size);
    }

    fn check_exclusive(&mut self, addr: u64, size: u8) -> bool {
        self.exclusive.check(addr, size)
    }

    fn clear_exclusive(&mut self) {
        self.exclusive.clear();
    }

    fn read_exclusive(&mut self, addr: u64, size: usize) -> MemResult<Vec<u8>> {
        self.exclusive
            .read_exclusive(&self.mem, addr, size)
            .map_err(|error| self.fail(addr, size, MemoryAccessKind::Read, error))
    }

    fn write_exclusive(&mut self, addr: u64, data: &[u8]) -> MemResult<bool> {
        self.exclusive
            .write_exclusive_from(&self.mem, addr, data, Some(&self.kick))
            .map_err(|error| self.fail(addr, data.len(), MemoryAccessKind::Write, error))
    }

    fn requires_alignment(&self) -> bool {
        // ARMv7-M permits unaligned LDR/STR/LDRH/STRH unless CCR.UNALIGN_TRP
        // is set; the core checks the forms that must be aligned.
        false
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        rax_memory::atomic_ram::read_bytes_relaxed(&self.mem, address, bytes).is_ok()
    }

    fn jit_ram_page_host_ptr(&self, phys_page: u64, write: bool) -> Option<*mut u8> {
        let region = self.mem.find_region(GuestAddress(phys_page))?;
        let offset = phys_page - region.start_addr().0;
        if offset + 0x1000 > region.len() {
            return None;
        }
        let host = region.as_ptr().wrapping_add(offset as usize);
        (!write || self.admits_direct_stores(host as usize)).then_some(host)
    }

    fn begin_direct_stores(&mut self, _kick: &Arc<VcpuKick>) -> bool {
        self.exclusive.begin_direct_stores()
    }

    fn end_direct_stores(&mut self) {
        self.exclusive.end_direct_stores();
    }

    fn take_store_revocation(&mut self) -> bool {
        self.exclusive.take_revocation()
    }

    /// The System Control Space is modeled inside the core.
    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {}

    fn unregister_mmio(&mut self, _base: u64) {}
}

/// What [`CortexMVcpu::execute`] did.
struct Execution {
    /// The instructions it attempted.
    steps: u64,
    /// The address of the one that did not continue.
    attempted: u32,
    /// What that one did.
    result: Result<Option<VcpuExit>>,
}

/// Cortex-M vCPU for embedders that own the whole address space.
pub struct CortexMVcpu {
    id: u32,
    cpu: CortexMCpu,
    fault: Arc<Mutex<Option<GuestMemoryFault>>>,
    memory: Arc<GuestMemoryMmap>,
    exclusive: Monitor,
    /// Exceptions of instructions that did not retire.
    exception_entries: u64,
    checkpoint_publication: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl CortexMVcpu {
    /// Creates a Cortex-M4 (ARMv7E-M integer/DSP, without implemented FP) vCPU over `mem` in
    /// Thread mode, privileged, on the main stack.
    pub fn new(id: u32, mem: Arc<GuestMemoryMmap>) -> Self {
        Self::with_variant(id, mem, CortexMVariant::CortexM4)
    }

    /// Creates a vCPU for `variant`.
    pub fn with_variant(id: u32, mem: Arc<GuestMemoryMmap>, variant: CortexMVariant) -> Self {
        let fault = Arc::new(Mutex::new(None));
        let exclusive = MemoryDomain::for_memory(&mem).register();
        let kick = Arc::new(VcpuKick::new());
        exclusive.set_store_kick(kick.clone());
        let directory = CodePageDirectory::for_memory(&mem);
        let bridge = Bridge {
            mem: mem.clone(),
            fault: fault.clone(),
            exclusive: exclusive.clone(),
            kick: kick.clone(),
            directory: directory.clone(),
        };
        let mut cpu = CortexMCpu::new(variant, Box::new(bridge));
        cpu.takes_calls = true;
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        cpu.share_memory(crate::cortex_m::jit::Sharing {
            memory: mem.clone(),
            monitor: exclusive.clone(),
            directory,
            kick,
        });
        CortexMVcpu {
            id,
            cpu,
            fault,
            memory: mem,
            exclusive,
            exception_entries: 0,
            checkpoint_publication: None,
        }
    }

    fn undefined(&self, pc: u64, insn: u32) -> Error {
        Error::InvalidInstruction {
            pc,
            diagnosis: format!("undefined Thumb encoding {insn:#x}"),
        }
    }

    /// The fault a failed access recorded, or one built from the core's
    /// report when the bridge saw none.
    fn fault_error(&self, address: u64, access: AccessType) -> Error {
        let recorded = self.fault.lock().unwrap().take();
        Error::GuestAccess(recorded.unwrap_or(GuestMemoryFault {
            address,
            size: 0,
            access: match access {
                AccessType::InstructionFetch => MemoryAccessKind::Fetch,
                AccessType::Read => MemoryAccessKind::Read,
                AccessType::Write | AccessType::Atomic => MemoryAccessKind::Write,
            },
            kind: MemoryFaultKind::Other,
        }))
    }

    /// Reports an exception entry that failed. A bus error during stacking
    /// or the vector read is a memory fault of the instruction; a lockup
    /// stops the processor.
    fn entry_error(&self, pc: u64, error: EntryError) -> Error {
        match error {
            EntryError::Bus { address, access } => self.fault_error(u64::from(address), access),
            EntryError::Lockup { exception } => Error::Emulator(format!(
                "Cortex-M lockup at {pc:#x}: exception {exception} escalated at HardFault priority"
            )),
        }
    }

    /// Takes synchronous `exception` with `return_address` stacked; on
    /// failure the state is `before` the instruction, which retries.
    fn take(
        &mut self,
        before: Snapshot,
        pc: u64,
        exception: u16,
        return_address: u32,
    ) -> Result<()> {
        match self.cpu.take_synchronous(exception, return_address) {
            Ok(_) => Ok(()),
            Err(error) => {
                self.cpu.restore(before);
                Err(self.entry_error(pc, error))
            }
        }
    }

    /// Executes one instruction in the interpreter.
    fn step_one(&mut self) -> Result<Option<VcpuExit>> {
        if self.cpu.is_sleeping() {
            // WFI/WFE with no event source: stay asleep until woken.
            return Ok(Some(VcpuExit::Hlt));
        }
        *self.fault.lock().unwrap() = None;
        let before = self.cpu.snapshot();
        let pc = self.cpu.pc;
        match self.cpu.execute_one() {
            Ok(CpuExit::Continue) => Ok(None),
            result => self.finish(Stop { before, pc, result }),
        }
    }

    /// Executes up to `limit` instructions, until one does not continue.
    fn execute(&mut self, limit: u64) -> Execution {
        let mut attempted = self.cpu.pc;
        if self.cpu.is_sleeping() {
            return Execution {
                steps: 0,
                attempted,
                result: Ok(Some(VcpuExit::Hlt)),
            };
        }
        *self.fault.lock().unwrap() = None;
        let progress = self.cpu.execute(limit, false);
        let result = match progress.stop {
            Some(stop) => {
                attempted = stop.pc;
                self.finish(stop)
            }
            None => Ok(None),
        };
        Execution {
            steps: progress.steps,
            attempted,
            result,
        }
    }

    /// Completes an instruction that did not simply continue: takes its
    /// exception, or reports its exit or fault.
    fn finish(&mut self, stop: Stop) -> Result<Option<VcpuExit>> {
        let Stop { before, pc, result } = stop;
        let pc = u64::from(pc);
        match result {
            Ok(CpuExit::Svc(_)) => {
                // The PC is past the SVC, the preferred return address.
                let next = self.cpu.get_pc() as u32;
                self.take(before, pc, number::SV_CALL, next)?;
                Ok(None)
            }
            Ok(CpuExit::Breakpoint(_)) => {
                // Without a debugger a BKPT is a DebugMonitor exception,
                // which escalates to HardFault, returning to the BKPT.
                self.take(before, pc, number::DEBUG_MONITOR, pc as u32)?;
                Ok(None)
            }
            Ok(CpuExit::Wfi | CpuExit::Wfe) => Ok(Some(VcpuExit::Hlt)),
            Ok(_) => Ok(None),
            Err(Fault::Undefined(insn) | Fault::NoCoprocessor(insn)) => {
                Err(self.undefined(pc, insn))
            }
            Err(Fault::Bus { address, access }) => {
                Err(self.fault_error(u64::from(address), access))
            }
            Err(Fault::Lockup) => Err(self.entry_error(pc, EntryError::Lockup { exception: 0 })),
            Err(fault) => {
                // INVSTATE, UNALIGNED, DIVBYZERO: a UsageFault at the
                // instruction.
                match self.cpu.take_fault(fault) {
                    Ok(_) => Ok(None),
                    Err(error) => {
                        self.cpu.restore(before);
                        Err(self.entry_error(pc, error))
                    }
                }
            }
        }
    }
}

impl VCpu for CortexMVcpu {
    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        Some(rax_contracts::backend_context::CORTEX_M_CONTEXT)
    }
    fn capture_backend_context(
        &self,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.capture_private().map(Some)
    }
    fn capture_backend_context_for_remap(
        &self,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.capture_for_remap().map(Some)
    }
    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_state(state, emulator)?;
        if let Some(raw) = context {
            self.validate_private(state, emulator, raw)?;
        }
        Ok(())
    }
    fn prepare_checkpoint_replacement(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
        _resources: &rax_checkpoint::resources::PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        self.validate_checkpoint_state(state, emulator)?;
        context
            .map(|raw| {
                self.validate_private(state, emulator, raw)?;
                self.prepare_private(state, raw)
                    .map(|cpu| Box::new(cpu) as Box<dyn VCpu>)
            })
            .transpose()
    }
    fn prepare_checkpoint_publication<'scope, 'bindings>(
        &mut self,
        scope: &'scope rax_checkpoint::CheckpointPublication<'bindings>,
    ) -> Result<rax_checkpoint::CpuPublication<'scope, 'bindings>> {
        self.publication(scope)
    }
    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        match context {
            Some(raw) => self.restore_private(state, raw),
            None => {
                self.set_state(state)?;
                self.set_emulator_state(emulator)
            }
        }
    }
    fn run(&mut self) -> Result<VcpuExit> {
        self.finish_publication()?;
        self.cpu.begin_run(None);
        loop {
            if let Some(exit) = self.execute(u64::MAX).result? {
                return Ok(exit);
            }
        }
    }

    fn run_retirement_budget(&mut self, budget: u64) -> Result<RetirementRun> {
        let mut retired = 0;
        if budget != 0 {
            if let Err(error) = self.finish_publication() {
                return Ok(RetirementRun {
                    retired,
                    stop: RetirementStop::Fault(error),
                });
            }
            self.cpu.begin_run(None);
        }
        while retired < budget {
            let before = self.cpu.insn_count;
            let Execution { steps, result, .. } = self.execute(budget - retired);
            let completed = self.cpu.insn_count.wrapping_sub(before);
            rax_core::timing::record_retirement(completed);
            retired += completed;
            let stop = match result {
                Err(error) => RetirementStop::Fault(error),
                Ok(Some(exit)) => RetirementStop::Exit(exit),
                // The last instruction entered an exception instead.
                Ok(None) if steps != completed => RetirementStop::StateChange,
                Ok(None) => continue,
            };
            return Ok(RetirementRun { retired, stop });
        }
        Ok(RetirementRun {
            retired,
            stop: RetirementStop::BudgetExhausted,
        })
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        self.finish_publication()?;
        self.step_one()
    }

    fn step_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        self.finish_publication()?;
        // No instruction is above the 32-bit address space.
        let stop = until.and_then(|address| u32::try_from(address).ok());
        self.cpu.begin_run(stop);
        let mut left = budget;
        loop {
            *attempted = u64::from(self.cpu.pc);
            let is_stop = left != budget && self.cpu.is_at_stop();
            if left == 0 || is_stop || until == Some(*attempted) {
                return Ok(None);
            }
            let before = self.cpu.insn_count;
            let execution = self.execute(left);
            *attempted = u64::from(execution.attempted);
            if let Some(exit) = execution.result? {
                return Ok(Some(exit));
            }
            let completed = self.cpu.insn_count.wrapping_sub(before);
            self.exception_entries += execution.steps - completed;
            left -= execution.steps;
        }
    }

    fn set_stop_ranges(&mut self, stops: &Arc<StopRanges>) -> bool {
        self.cpu.lasting_stops.set(stops);
        true
    }

    fn supports_stepping(&self) -> bool {
        true
    }

    fn attempt_log(&mut self) -> Option<&mut AttemptLog> {
        Some(&mut self.cpu.attempts)
    }

    fn current_pc(&self) -> u64 {
        self.cpu.get_pc()
    }

    fn set_current_pc(&mut self, pc: u64) -> Result<()> {
        self.cpu.set_pc(pc);
        Ok(())
    }

    fn wake(&mut self) {
        self.cpu.wake();
    }

    fn get_state(&self) -> Result<CpuState> {
        Ok(CpuState::CortexM(CortexMCpuState {
            regs: self.cpu.export_regs(),
            sregs: self.cpu.export_sregs(),
        }))
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let CpuState::CortexM(state) = state else {
            return Err(Error::Emulator(
                "expected Cortex-M state for Cortex-M vCPU".to_string(),
            ));
        };
        self.cpu.import_sregs(&state.sregs);
        self.cpu.import_regs(&state.regs);
        Ok(())
    }

    fn complete_io_in(&mut self, _data: &[u8]) {}

    fn id(&self) -> u32 {
        self.id
    }

    fn instruction_count(&self) -> u64 {
        self.cpu.instruction_count()
    }

    fn exception_entries(&self) -> u64 {
        self.exception_entries
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod oracle_tests;

#[cfg(test)]
mod program_tests;

#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod native_tests;
