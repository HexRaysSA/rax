//! RV64 user-mode adapter.
//!
//! Drives a [`RiscVCpu`] in U-mode. The core returns `ECALL` and `EBREAK` to
//! the caller directly; other synchronous exceptions are delivered
//! architecturally to its M-mode trap vector, after which the adapter
//! restores U-mode at the faulting instruction and reports the exception.
//! Memory accesses go through [`UserRiscVMemory`], which enforces page
//! permissions, including execute permission on instruction fetch, and
//! records the precise first inaccessible byte of a failed access.

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use super::CpuAddressSpace;
use super::recording::{self, LONGEST, Outcome, RecordedIsa, Step};
use super::{AccessFault, AccessFaultKind, Isa, host_nanos, is_called, is_observed};
use rax_core::error::{GuestMemoryFault, MemoryAccessKind};
use rax_core::sync::{VcpuKick, kick_bits};
use rax_isa_riscv::cpu::{Priv, cause};
use rax_isa_riscv::{MemError, MemResult, Memory, RiscVConfig, RiscVCpu, RiscVExit, Trap};
use rax_user_core::mm::AddressSpace;

/// Frequency of the `time` CSR in hertz: 10 MHz, the `timebase-frequency`
/// of QEMU's `virt` board and of common RV64 Linux platforms.
pub const TIMEBASE_HZ: u64 = 10_000_000;

/// `scounteren` value Linux 6.19 installs by default
/// (`sysctl kernel.perf_user_access = 1`): only `time` is readable from U-mode.
const SCOUNTEREN_TIME_ONLY: u64 = 0b010;

/// [`Memory`] over a user address space.
pub type UserRiscVMemory = MemoryWithSpace<AddressSpace>;

/// User memory over the selected CPU storage.
#[derive(Debug)]
pub struct MemoryWithSpace<M: CpuAddressSpace = AddressSpace> {
    space: M,
    exclusive: rax_memory::reservations::Monitor,
    /// The monitor knows the kick of the core.
    has_store_kick: bool,
    last_fault: Arc<Mutex<Option<GuestMemoryFault>>>,
}

impl<M: CpuAddressSpace> MemoryWithSpace<M> {
    fn load(&self, addr: u64, buf: &mut [u8], access: MemoryAccessKind) -> MemResult<()> {
        let mut done = 0;
        while done < buf.len() {
            let address = addr.checked_add(done as u64).ok_or(MemError::OutOfBounds {
                addr,
                size: buf.len(),
            })?;
            let size = ((4096 - (address & 4095)) as usize).min(buf.len() - done);
            let physical = self
                .space
                .translate(address, access)
                .map_err(|fault| self.fail(fault, buf.len() - done))?;
            self.exclusive
                .read(
                    self.space.physical_memory(),
                    physical,
                    &mut buf[done..done + size],
                )
                .map_err(|_| {
                    self.fail(
                        GuestMemoryFault::unmapped(address, size, access),
                        buf.len() - done,
                    )
                })?;
            done += size;
        }
        Ok(())
    }

    fn fail(&self, fault: GuestMemoryFault, size: usize) -> MemError {
        *self.last_fault.lock().unwrap() = Some(fault);
        MemError::OutOfBounds {
            addr: fault.address,
            size,
        }
    }
}

impl<M: CpuAddressSpace> Memory for MemoryWithSpace<M> {
    fn atomic(
        &mut self,
        address: u64,
        size: u8,
        operation: rax_isa_riscv::memory::AtomicOp,
    ) -> MemResult<u128> {
        operation.validate(address, size)?;
        let length = usize::from(size);
        let read = self
            .space
            .translate(address, MemoryAccessKind::Read)
            .map_err(|mut fault| {
                fault.access = MemoryAccessKind::Write;
                fault.size = u32::from(size);
                self.fail(fault, length)
            })?;
        // Write translation also charges private-copy and code invalidation.
        let write = self
            .space
            .translate(address, MemoryAccessKind::Write)
            .map_err(|mut fault| {
                fault.size = u32::from(size);
                self.fail(fault, length)
            })?;
        if read != write {
            return Err(self.fail(
                GuestMemoryFault::unmapped(address, length, MemoryAccessKind::Write),
                length,
            ));
        }
        rax_isa_riscv::memory::shared::atomic(
            self.space.physical_memory(),
            &self.exclusive,
            write,
            size,
            operation,
        )
        .map_err(|_| {
            self.fail(
                GuestMemoryFault::unmapped(address, length, MemoryAccessKind::Write),
                length,
            )
        })
    }

    fn load_reserved(&mut self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        let result = self
            .space
            .translate(addr, MemoryAccessKind::Read)
            .map_err(|fault| self.fail(fault, buf.len()))
            .and_then(|physical| {
                rax_isa_riscv::memory::shared::load(
                    self.space.physical_memory(),
                    &self.exclusive,
                    physical,
                    buf,
                )
            });
        if result.is_err() {
            self.exclusive.clear();
        }
        result
    }

    fn store_conditional(&mut self, addr: u64, data: &[u8], eligible: bool) -> MemResult<bool> {
        let result = self
            .space
            .translate(addr, MemoryAccessKind::Write)
            .map_err(|fault| self.fail(fault, data.len()))
            .and_then(|physical| {
                rax_isa_riscv::memory::shared::store(
                    self.space.physical_memory(),
                    &self.exclusive,
                    physical,
                    data,
                    eligible,
                )
            });
        if result.is_err() {
            self.exclusive.clear();
        }
        result
    }

    fn clear_reservation(&mut self) {
        self.exclusive.clear();
    }

    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.load(addr, buf, MemoryAccessKind::Read)
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        self.space
            .store(addr, data, &self.exclusive)
            .map_err(|f| self.fail(f, data.len()))
    }

    fn probe(&self, addr: u64, size: usize, write: bool) -> MemResult<()> {
        let access = if write {
            MemoryAccessKind::Write
        } else {
            MemoryAccessKind::Read
        };
        self.space
            .probe(addr, size, access)
            .map_err(|f| self.fail(f, size))
    }

    fn fetch_u16(&self, addr: u64) -> MemResult<u16> {
        let mut b = [0u8; 2];
        self.load(addr, &mut b, MemoryAccessKind::Fetch)?;
        Ok(u16::from_le_bytes(b))
    }

    /// Refuses a page without a frame, because a fetch would populate it.
    fn probe_fetch(&self, addr: u64) -> MemResult<u16> {
        let refused = MemError::OutOfBounds { addr, size: 2 };
        if !self.space.is_resident(addr) {
            return Err(refused);
        }
        let mut parcel = [0u8; 2];
        self.space.fetch(addr, &mut parcel).map_err(|_| refused)?;
        Ok(u16::from_le_bytes(parcel))
    }

    fn jit_ram_page_host_ptr(&self, page_addr: u64, write: bool) -> Option<*mut u8> {
        // Inline atomics load through write pointers. A page can be writable
        // without being readable.
        let readable = self.space.jit_ram_page_host_ptr(page_addr, false)?;
        if write {
            self.space.direct_store_page(page_addr, &self.exclusive)
        } else {
            Some(readable)
        }
    }

    fn begin_direct_stores(&mut self, kick: &Arc<VcpuKick>) -> bool {
        if !self.has_store_kick {
            // The memory belongs to one core for its whole life.
            self.exclusive.set_store_kick(kick.clone());
            self.has_store_kick = true;
        }
        self.exclusive.begin_direct_stores()
    }

    fn end_direct_stores(&mut self) {
        self.exclusive.end_direct_stores();
    }

    fn take_store_revocation(&mut self) -> bool {
        self.exclusive.take_revocation()
    }

    /// The space logs changes of executable pages, except those that
    /// [`CpuAddressSpace::reports_code_changes`] excludes.
    fn code_epoch(&self) -> u64 {
        self.space.code_epoch()
    }

    /// A page gets into the space as code before the hart can fetch from it, so
    /// the answer stays right while native code runs.
    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        self.space.code_epoch_counter()
    }

    fn shared_with_harts(&self) -> bool {
        !self.exclusive.domain().has_single_monitor()
    }
}

/// Why an RV64 user-mode run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RvExit {
    /// `ECALL` at `pc`; the PC is left at it.
    Ecall {
        /// Address of the `ECALL`.
        pc: u64,
    },
    /// `EBREAK`/`C.EBREAK` at `pc`; the PC is left at it.
    Ebreak {
        /// Address of the instruction.
        pc: u64,
    },
    /// An illegal instruction; the PC is left at it.
    Illegal {
        /// Address of the instruction.
        pc: u64,
        /// The trap value (the instruction bits, or zero).
        tval: u64,
    },
    /// A misaligned instruction fetch or atomic access; the PC is left at the
    /// instruction.
    Misaligned {
        /// Address of the instruction.
        pc: u64,
        /// The misaligned address.
        addr: u64,
        /// The exception cause code.
        cause: u64,
    },
    /// A memory access faulted; the PC is left at the instruction.
    Fault(AccessFault),
    /// The instruction budget was spent, or another thread has called the
    /// scheduler through the [kick](CpuWithSpace::kick).
    Yield,
    /// The core failed in a way no guest program can cause.
    Internal(String),
}

/// An RV64 guest thread's CPU.
pub type RvUserCpu = CpuWithSpace<AddressSpace>;

/// A user CPU over the selected storage.
pub struct CpuWithSpace<M: CpuAddressSpace = AddressSpace> {
    cpu: RiscVCpu,
    space: M,
    last_fault: Arc<Mutex<Option<GuestMemoryFault>>>,
    jit: bool,
    entry: super::execution::Entry,
    /// [`CpuAddressSpace::mapping_epoch`] of the core's page pointers.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    mapping_epoch: Option<u64>,
    /// Whether native code stops where a recording needs it.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    has_recording_stops: bool,
}

impl RvUserCpu {
    /// Creates a U-mode hart with zeroed registers over `space`.
    pub fn new(space: &AddressSpace, config: RiscVConfig) -> Self {
        Self::with_space(space, config)
    }
}

impl<M: CpuAddressSpace> CpuWithSpace<M> {
    /// Creates a U-mode hart with zeroed registers over the selected storage.
    pub fn with_space(space: &M, config: RiscVConfig) -> Self {
        let last_fault = Arc::new(Mutex::new(None));
        let kick = Arc::new(VcpuKick::new());
        let space = space.for_cpu(&kick);
        let memory = MemoryWithSpace {
            space: space.clone(),
            exclusive: rax_memory::reservations::MemoryDomain::for_memory(space.physical_memory())
                .register(),
            has_store_kick: false,
            last_fault: last_fault.clone(),
        };
        let mut cpu = RiscVCpu::new(config, Box::new(memory));
        space.register_kick(&kick);
        cpu.set_kick(kick);
        cpu.csr_write(0x306, SCOUNTEREN_TIME_ONLY)
            .expect("mcounteren is writable from the embedder");
        cpu.csr_write(0x106, SCOUNTEREN_TIME_ONLY)
            .expect("scounteren is writable from the embedder");
        cpu.set_privilege(Priv::User);
        CpuWithSpace {
            cpu,
            space,
            last_fault,
            jit: true,
            entry: super::execution::Entry::new(),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            mapping_epoch: None,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            has_recording_stops: false,
        }
    }

    /// A new hart for another thread of the same process with this hart's
    /// register state (integer, floating-point, `fcsr`, vector registers and
    /// `vl`/`vtype`/`vcsr`/`vstart`).
    pub fn clone_thread(&self) -> Self {
        self.clone_to_space(&self.space)
    }

    /// Copy user state into a fresh hart over the selected address space.
    /// Translations, native code, and LR/SC reservations are not inherited.
    pub fn clone_to_space<N: CpuAddressSpace>(&self, space: &N) -> CpuWithSpace<N> {
        let mut child = CpuWithSpace::with_space(space, *self.cpu.config());
        child.jit = self.jit;
        for r in 1..32 {
            child.cpu.set_x(r, self.cpu.x(r));
            child.cpu.set_f(r, self.cpu.f(r));
        }
        child.cpu.set_f(0, self.cpu.f(0));
        child.cpu.set_pc(self.cpu.pc());
        child.cpu.set_fcsr(self.cpu.fcsr());
        for v in 0..32 {
            child.cpu.set_vreg(v, &self.cpu.vreg(v));
        }
        child.cpu.set_vl_vtype(self.cpu.vl(), self.cpu.vtype());
        child.cpu.set_vcsr(self.cpu.vcsr());
        child.cpu.set_vstart(self.cpu.vstart());
        child
    }

    /// Discards the core's compiled native code.
    pub fn discard_native_code(&mut self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.cpu.clear_jit_cache();
    }

    /// Accounts for mappings or code that another thread changed. Native code
    /// is kept and compared with memory before it runs again.
    pub fn refresh_native_code(&mut self) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.cpu.invalidate_jit_fast_tlb();
    }

    /// Where other threads request an answer from this hart, see the
    /// [crate documentation](crate).
    pub fn kick(&self) -> &Arc<VcpuKick> {
        self.cpu.kick()
    }

    /// Selects native execution of frequently reached code where the host
    /// supports it. It is on for a new hart.
    pub fn set_jit(&mut self, on: bool) {
        self.jit = on;
    }

    /// The underlying core.
    pub fn core(&self) -> &RiscVCpu {
        &self.cpu
    }

    /// Mutable access to the underlying core.
    pub fn core_mut(&mut self) -> &mut RiscVCpu {
        &mut self.cpu
    }

    /// The address space this hart executes in.
    pub fn space(&self) -> &M {
        &self.space
    }

    /// Current PC.
    pub fn pc(&self) -> u64 {
        self.cpu.pc()
    }

    /// Runs at most `budget` instructions, stopping at the first operating
    /// system event.
    pub fn run(&mut self, budget: u64) -> RvExit {
        // The code below accounts for all changes so far. A later one is seen
        // while the core runs.
        self.cpu.kick().take(kick_bits::RUN_NOTIFICATIONS);
        match self.entry.enter(&self.space) {
            Ok(true) => {
                self.cpu.clear_reservation();
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                self.cpu.invalidate_jit_fast_tlb();
            }
            Ok(false) => {
                // The core reads reported code changes from the memory itself.
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                if self.jit {
                    let current = self.space.mapping_epoch();
                    if current.is_none() || self.mapping_epoch != current {
                        self.cpu.forget_jit_data_pointers();
                        self.space.forget_held_pages();
                        self.mapping_epoch = current;
                    }
                    if !self.space.reports_code_changes() {
                        self.cpu.recheck_jit_code();
                    }
                }
            }
            Err(error) => return RvExit::Internal(error),
        }
        // `ticks = ns * 10 MHz / 1e9 = ns / 100`.
        self.cpu
            .set_time(host_nanos() / (1_000_000_000 / TIMEBASE_HZ));
        *self.last_fault.lock().unwrap() = None;
        let exit = if is_observed() {
            self.step_observed(budget)
        } else {
            self.step_budget(budget)
        };
        // Returning from a trap invalidates any LR reservation.
        self.cpu.clear_reservation();
        if let Some(error) = self.space.fatal_error() {
            if let RiscVExit::Trap(trap) = exit {
                // The core entered M-mode while reporting the failed memory
                // callback. Restore the user frontier even though the owning
                // host failure, rather than a guest fault, leaves this run.
                let _ = self.trap(trap);
            }
            return RvExit::Internal(error);
        }
        match exit {
            RiscVExit::Continue | RiscVExit::Wfi => RvExit::Yield,
            RiscVExit::Ecall => RvExit::Ecall { pc: self.cpu.pc() },
            RiscVExit::Ebreak => RvExit::Ebreak { pc: self.cpu.pc() },
            RiscVExit::Trap(trap) => self.trap(trap),
        }
    }

    /// Runs the budget through the interpreter, recording each instruction.
    /// Traces deliberately bypass the SMIR JIT so every retired
    /// instruction produces one record in program order.
    /// Those that a recording does not need run at full speed.
    fn step_observed(&mut self, budget: u64) -> RiscVExit {
        let mut left = budget;
        while left != 0 {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if let Some((retired, exit)) = self.run_unrecorded(left) {
                left = left.saturating_sub(retired.max(1));
                if exit != RiscVExit::Continue {
                    return exit;
                }
                if self.answer_calls() {
                    break;
                }
                continue;
            }
            left -= 1;
            self.trace_at_pc();
            let mut recorded = self.record_at_pc();
            if let Some(step) = &mut recorded {
                step.before(|cells| self.cpu.copy_registers(cells));
                recording::watch(step, self.cpu.access_log());
            }
            let exit = self.cpu.step();
            if let Some(mut step) = recorded {
                recording::report_accesses(&mut step, self.cpu.access_log());
                step.after(|cells| self.cpu.copy_registers(cells));
                step.end(match exit {
                    RiscVExit::Continue | RiscVExit::Wfi => None,
                    RiscVExit::Ecall => Some(Outcome::Emulated),
                    RiscVExit::Ebreak | RiscVExit::Trap(_) => Some(Outcome::Faulted),
                });
            }
            match exit {
                RiscVExit::Continue => {}
                exit => return exit,
            }
            if self.answer_calls() {
                break;
            }
        }
        RiscVExit::Continue
    }

    /// Runs instructions that an active recording does not need, if one of them
    /// is next. Returns how many have retired, and the exit.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn run_unrecorded(&mut self, budget: u64) -> Option<(u64, RiscVExit)> {
        if !self.jit || !RiscVCpu::jit_cfg_globally_enabled() {
            return None;
        }
        let skip = recording::skip(&self.space, self.cpu.pc(), budget)?;
        self.has_recording_stops = !skip.stops.is_empty();
        self.cpu.set_native_stop_ranges(&skip.stops);
        let started = self.cpu.instret();
        let exit = self.cpu.run_user_jit(skip.count);
        let retired = self.cpu.instret().wrapping_sub(started);
        // The core does not count a system call.
        recording::skipped(retired + u64::from(exit == RiscVExit::Ecall));
        Some((retired, exit))
    }

    /// Reads the RV64 instruction at `pc` and returns its length. A compressed
    /// encoding is two bytes; the low two bits of the first halfword select the
    /// 32-bit form, so the next instruction's bytes are not included.
    fn read_instruction(&self, pc: u64, bytes: &mut [u8; LONGEST]) -> usize {
        let fetched = recording::fetch(&self.space, pc, &mut bytes[..2]);
        if fetched < 2 || bytes[0] & 0b11 != 0b11 {
            return fetched;
        }
        2 + recording::fetch(&self.space, pc.wrapping_add(2), &mut bytes[2..4])
    }

    /// Records the instruction at the current PC for an active trace.
    fn trace_at_pc(&self) {
        if !rax_user_core::trace::is_enabled() {
            return;
        }
        let pc = self.cpu.pc();
        let mut bytes = [0; LONGEST];
        let length = self.read_instruction(pc, &mut bytes);
        rax_user_core::trace::write_insn(Isa::Riscv64.name(), pc, &bytes[..length]);
    }

    /// Announces the instruction at the current PC to an active recording.
    fn record_at_pc(&self) -> Option<Step> {
        if !recording::is_active() {
            return None;
        }
        let pc = self.cpu.pc();
        let here = recording::here(RecordedIsa::Riscv64, 0, &self.space, pc);
        recording::begin(&self.space, here, |bytes| self.read_instruction(pc, bytes))
    }

    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn step_budget(&mut self, budget: u64) -> RiscVExit {
        if self.jit && RiscVCpu::jit_cfg_globally_enabled() {
            if std::mem::take(&mut self.has_recording_stops) {
                self.cpu.set_native_stop_ranges(&Arc::default());
            }
            self.cpu.run_user_jit(budget)
        } else {
            self.interpret(budget)
        }
    }

    #[cfg(not(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    fn step_budget(&mut self, budget: u64) -> RiscVExit {
        self.interpret(budget)
    }

    fn interpret(&mut self, budget: u64) -> RiscVExit {
        for _ in 0..budget {
            match self.cpu.step() {
                RiscVExit::Continue => {}
                exit => return exit,
            }
            if self.answer_calls() {
                break;
            }
        }
        RiscVExit::Continue
    }

    /// Answers other threads between two interpreted instructions, which keep
    /// nothing of the address space. Returns whether the run has to end.
    #[inline]
    fn answer_calls(&self) -> bool {
        let kick = self.cpu.kick();
        if !kick.is_pending() {
            return false;
        }
        kick.take(kick_bits::RUN_NOTIFICATIONS);
        is_called(kick)
    }

    /// Undoes M-mode trap delivery and classifies the exception.
    fn trap(&mut self, trap: Trap) -> RvExit {
        let pc = self.cpu.csr_read(0x341).unwrap_or_else(|_| self.cpu.pc());
        self.cpu.set_privilege(Priv::User);
        self.cpu.set_pc(pc);
        let recorded = self.last_fault.lock().unwrap().take();
        match trap.cause {
            cause::ILLEGAL_INSTR => RvExit::Illegal {
                pc,
                tval: trap.tval,
            },
            cause::INSTR_MISALIGNED | cause::LOAD_MISALIGNED | cause::STORE_MISALIGNED => {
                RvExit::Misaligned {
                    pc,
                    addr: trap.tval,
                    cause: trap.cause,
                }
            }
            cause::INSTR_ACCESS_FAULT | cause::LOAD_ACCESS_FAULT | cause::STORE_ACCESS_FAULT => {
                let access = match trap.cause {
                    cause::INSTR_ACCESS_FAULT => MemoryAccessKind::Fetch,
                    cause::LOAD_ACCESS_FAULT => MemoryAccessKind::Read,
                    _ => MemoryAccessKind::Write,
                };
                match recorded {
                    Some(fault) => RvExit::Fault(AccessFault::from_memory(fault, pc)),
                    // A fault the memory view did not see (for example an
                    // address beyond XLEN masking): report the trap value.
                    None => RvExit::Fault(AccessFault {
                        addr: trap.tval,
                        access,
                        kind: AccessFaultKind::Unmapped,
                        pc,
                    }),
                }
            }
            cause::BREAKPOINT => RvExit::Ebreak { pc },
            other => RvExit::Internal(format!(
                "unexpected RISC-V trap cause {other} (tval {:#x}) at {pc:#x}",
                trap.tval
            )),
        }
    }
}

#[cfg(test)]
mod reservation_tests {
    use super::*;
    use rax_user_core::mm::{Mapping, Perms, SpaceConfig};

    fn memory() -> MemoryWithSpace {
        let space = AddressSpace::new(SpaceConfig {
            va_limit: 1 << 32,
            arena_bytes: 16 * 4096,
            reserved_phys: Vec::new(),
        })
        .unwrap();
        space
            .map(0x1000, 4096, Mapping::anonymous(Perms::READ | Perms::WRITE))
            .unwrap();
        space.write(0x1000, &0x1234_5678u64.to_le_bytes()).unwrap();
        MemoryWithSpace {
            exclusive: rax_memory::reservations::MemoryDomain::for_memory(space.physical_memory())
                .register(),
            space,
            has_store_kick: false,
            last_fault: Arc::new(Mutex::new(None)),
        }
    }

    #[test]
    fn translated_process_writers_invalidate_same_value_reservations() {
        for size in [4, 8] {
            let mut mem = memory();
            let mut bytes = vec![0; size];
            mem.load_reserved(0x1000, &mut bytes).unwrap();
            mem.space.write(0x1000, &bytes).unwrap();
            assert!(!mem.store_conditional(0x1000, &bytes, true).unwrap());
            mem.load_reserved(0x1000, &mut bytes).unwrap();
            assert!(mem.store_conditional(0x1000, &bytes, true).unwrap());
            assert!(!mem.store_conditional(0x1000, &bytes, true).unwrap());
        }
    }

    #[test]
    fn failed_process_sc_checks_store_permission_and_consumes_reservation() {
        let mut mem = memory();
        mem.space
            .map(0x2000, 4096, Mapping::anonymous(Perms::READ))
            .unwrap();
        let mut bytes = [0; 4];
        mem.load_reserved(0x1000, &mut bytes).unwrap();
        assert!(mem.store_conditional(0x2000, &bytes, false).is_err());
        assert_eq!(mem.last_fault.lock().unwrap().unwrap().address, 0x2000);
        assert!(!mem.store_conditional(0x1000, &bytes, true).unwrap());
    }

    #[test]
    fn atomic_write_admission_charges_private_copy_and_invalidates_code_on_compare_miss() {
        use rax_isa_riscv::memory::AtomicOp;
        let mut mem = memory();
        mem.space
            .protect(0x1000, 4096, Perms::READ | Perms::WRITE | Perms::EXEC)
            .unwrap();
        mem.space.track_private_copies(0x1000, 4096).unwrap();
        assert_eq!(mem.space.acquired_private_bytes(0x1000, 4096), 0);
        let epoch = mem.space.code_epoch();
        assert_eq!(
            mem.atomic(
                0x1000,
                8,
                AtomicOp::CompareExchange {
                    expected: 0,
                    replacement: 1
                }
            )
            .unwrap(),
            0x1234_5678
        );
        assert_eq!(mem.space.acquired_private_bytes(0x1000, 4096), 4096);
        assert!(mem.space.code_epoch() > epoch);
        assert_eq!(mem.read_u64(0x1000).unwrap(), 0x1234_5678);
    }

    #[test]
    fn process_atomic_compare_miss_checks_asymmetric_permissions_at_all_widths() {
        use rax_isa_riscv::memory::AtomicOp;
        for size in [4, 8, 16] {
            for perms in [Perms::READ, Perms::WRITE] {
                let mut mem = memory();
                mem.space.protect(0x1000, 4096, perms).unwrap();
                assert!(
                    mem.atomic(
                        0x1000,
                        size,
                        AtomicOp::CompareExchange {
                            expected: 0,
                            replacement: 1
                        }
                    )
                    .is_err()
                );
                let fault = mem.last_fault.lock().unwrap().unwrap();
                assert_eq!(
                    (fault.address, fault.size, fault.access),
                    (0x1000, u32::from(size), MemoryAccessKind::Write)
                );
                assert_eq!(fault.kind, rax_core::error::MemoryFaultKind::Permission);
                mem.space
                    .protect(0x1000, 4096, Perms::READ | Perms::WRITE)
                    .unwrap();
                assert_eq!(mem.read_u64(0x1000).unwrap(), 0x1234_5678);
            }
        }
    }
}
