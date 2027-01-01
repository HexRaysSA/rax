//! AArch64 user-mode adapter.
//!
//! Drives an [`AArch64Cpu`] at EL0 and returns `SVC`, `BRK`, and
//! synchronous faults to the host process adapter. Memory accesses go
//! through [`UserArmMemory`], which translates
//! every access with the address space's page permissions: instruction
//! fetches require execute permission, and no alignment is enforced for
//! ordinary accesses (Linux runs EL0 with `SCTLR_EL1.A` clear).
//!
//! Linux can run bounded native slices over its local address space.

use super::CpuAddressSpace;
use super::recording::{self, Outcome, RecordedIsa};
use super::{AccessFault, AccessFaultKind, Isa, host_nanos, is_called, trace_instruction};
use rax_core::error::{GuestMemoryFault, MemoryAccessKind, MemoryFaultKind};
use rax_core::sync::{VcpuKick, kick_bits};
use rax_isa_arm::aarch64::{AArch64Config, AArch64Cpu};
use rax_memory::atomic_ram::{self, RamAtomicOp};
use rax_memory::reservations::OpenedGranule;
use rax_model_arm::common::cpu::{AccessType, ArmCpu, ArmError, CpuExit, MemoryFaultType};
use rax_model_arm::common::memory::{ArmMemory, MemResult, MemoryError, MmioHandler};
use rax_user_core::mm::AddressSpace;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use rax_user_core::mm::CodeChanges;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// [`ArmMemory`] over a user address space, with a physical exclusive monitor
/// shared with other views and tracked writers of the same backing.
pub type UserArmMemory = MemoryWithSpace<AddressSpace>;

/// User memory over the selected CPU storage.
#[derive(Debug)]
pub struct MemoryWithSpace<M: CpuAddressSpace = AddressSpace> {
    space: M,
    exclusive: rax_memory::reservations::Monitor,
    /// The monitor knows the kick of the core.
    has_store_kick: bool,
}

impl UserArmMemory {
    /// Creates a memory view of `space`.
    pub fn new(space: AddressSpace) -> Self {
        Self::with_space(space)
    }
}

impl<M: CpuAddressSpace> MemoryWithSpace<M> {
    /// Creates a memory view over the selected CPU storage.
    pub fn with_space(space: M) -> Self {
        let exclusive =
            rax_memory::reservations::MemoryDomain::for_memory(space.physical_memory()).register();
        MemoryWithSpace {
            space,
            exclusive,
            has_store_kick: false,
        }
    }

    /// The transaction stays within one 4 KiB page because it does not leave a
    /// block of 16 bytes. The CPU has checked the alignment that it needs, which
    /// is less with `FEAT_LSE2`. Translation/population runs before the RAM lock.
    fn exclusive_physical(
        &self,
        address: u64,
        size: usize,
        access: MemoryAccessKind,
    ) -> MemResult<u64> {
        if !matches!(size, 1 | 2 | 4 | 8 | 16) {
            return Err(MemoryError::ExclusiveFailed { addr: address });
        }
        if address % 16 + size as u64 > 16 {
            return Err(MemoryError::Alignment {
                addr: address,
                required: size,
            });
        }
        self.space
            .translate(address, access)
            .map_err(|fault| to_memory_error(fault, size))
    }
    /// Admit both accesses even on a failed compare. Write translation can
    /// materialize a private copy, so use its final physical address.
    fn atomic_update<T>(
        &self,
        addr: u64,
        width: usize,
        update: impl FnOnce(*mut u8) -> T,
    ) -> MemResult<T> {
        self.exclusive_physical(addr, width, MemoryAccessKind::Read)?;
        let pa = self.exclusive_physical(addr, width, MemoryAccessKind::Write)?;
        let ptr = atomic_ram::contiguous_host_ptr(self.space.physical_memory(), pa, width)
            .ok_or(MemoryError::BusError { addr })?;
        // The transaction is on one translated page. The CPU's pinned arena owns
        // this contiguous RAM for the entire call.
        Ok(self
            .exclusive
            .domain()
            .with_coherent_host_write(ptr as usize, width, || update(ptr)))
    }
}

fn arm_access(access: MemoryAccessKind) -> AccessType {
    match access {
        MemoryAccessKind::Read => AccessType::Read,
        MemoryAccessKind::Write => AccessType::Write,
        MemoryAccessKind::Fetch => AccessType::InstructionFetch,
    }
}

fn to_memory_error(fault: GuestMemoryFault, size: usize) -> MemoryError {
    let access = arm_access(fault.access);
    match fault.kind {
        MemoryFaultKind::Unmapped => MemoryError::Unmapped {
            addr: fault.address,
            size,
            access,
        },
        MemoryFaultKind::Permission => MemoryError::Permission {
            addr: fault.address,
            access,
            reason: String::new(),
        },
        MemoryFaultKind::Other => MemoryError::BusError {
            addr: fault.address,
        },
    }
}

impl<M: CpuAddressSpace> ArmMemory for MemoryWithSpace<M> {
    fn has_allocation_tags(&self) -> bool {
        false
    }

    fn has_single_quadword(&self, _addr: u64) -> bool {
        true
    }

    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.space
            .read(addr, buf)
            .map_err(|f| to_memory_error(f, buf.len()))
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        self.space
            .store(addr, data, &self.exclusive)
            .map_err(|f| to_memory_error(f, data.len()))
    }

    fn fetch(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.space
            .fetch(addr, buf)
            .map_err(|f| to_memory_error(f, buf.len()))
    }

    fn jit_ram_snapshot(&self, addr: u64, bytes: &mut [u8]) -> bool {
        self.space.fetch(addr, bytes).is_ok()
    }

    fn jit_ram_page_host_ptr(&self, phys_page: u64, write: bool) -> Option<*mut u8> {
        // Inline atomics and accesses that share a translation load through
        // write pointers. A page can be writable without being readable.
        let readable = self.space.jit_ram_page_host_ptr(phys_page, false)?;
        if write {
            self.space.direct_store_page(phys_page, &self.exclusive)
        } else {
            Some(readable)
        }
    }

    /// Accesses go through the page permissions and populate their pages, and
    /// nothing else can observe them.
    fn jit_admits_access(&self, addr: u64, len: usize, write: bool) -> Option<bool> {
        let access = if write {
            MemoryAccessKind::Write
        } else {
            MemoryAccessKind::Read
        };
        Some(self.space.probe(addr, len, access).is_ok())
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

    fn readmit_direct_stores(&mut self, page: u64) {
        if let Some(host) = self.space.jit_ram_page_host_ptr(page, false) {
            self.exclusive.readmit_direct_stores(host as usize);
        }
    }

    fn open_granule(&mut self, addr: u64) -> Option<OpenedGranule> {
        self.space.writable_page(addr & !0xfff)?;
        let physical = self.exclusive_physical(addr, 1, MemoryAccessKind::Write);
        self.exclusive.open_granule(physical.ok()?)
    }

    fn adopt_open_granule(&mut self, addr: u64, size: u8, version: u64) -> bool {
        let physical = self.exclusive_physical(addr, usize::from(size), MemoryAccessKind::Read);
        physical.is_ok_and(|physical| self.exclusive.adopt_open_granule(physical, size, version))
    }

    fn atomic_rmw_le(
        &mut self,
        addr: u64,
        width: usize,
        op: RamAtomicOp,
        operand: u64,
        order: Ordering,
    ) -> MemResult<u64> {
        if width > 8 {
            return Err(MemoryError::ExclusiveFailed { addr });
        }
        self.atomic_update(addr, width, |ptr| {
            // SAFETY: atomic_update admits one aligned, writable RAM operand.
            unsafe { atomic_ram::atomic_rmw_le_ptr(ptr, width, op, operand, order) }
        })
    }

    fn atomic_cas_le(
        &mut self,
        addr: u64,
        width: usize,
        expected: u64,
        replacement: u64,
        order: Ordering,
    ) -> MemResult<(u64, bool)> {
        if width > 8 {
            return Err(MemoryError::ExclusiveFailed { addr });
        }
        self.atomic_update(addr, width, |ptr| {
            // SAFETY: same RAM contract as atomic_rmw_le. The helper strips
            // release semantics from the failure ordering.
            unsafe {
                atomic_ram::atomic_cas_le_ptr(ptr, width, expected, replacement, order, order)
            }
        })
    }

    fn atomic_cas_pair_le(
        &mut self,
        addr: u64,
        elsize: usize,
        expected: (u64, u64),
        replacement: (u64, u64),
        order: Ordering,
    ) -> MemResult<((u64, u64), bool)> {
        match elsize {
            4 => {
                let pack = |(lo, hi): (u64, u64)| (lo & 0xffff_ffff) | (hi << 32);
                let (old, ok) =
                    self.atomic_cas_le(addr, 8, pack(expected), pack(replacement), order)?;
                Ok(((old & 0xffff_ffff, old >> 32), ok))
            }
            8 => self.atomic_update(addr, 16, |ptr| {
                // SAFETY: atomic_update admits a single aligned 16-byte RAM range.
                unsafe { atomic_ram::atomic_cas_128_le_ptr(ptr, expected, replacement) }
            }),
            _ => Err(MemoryError::ExclusiveFailed { addr }),
        }
    }

    fn read_exclusive(&mut self, addr: u64, size: usize) -> MemResult<Vec<u8>> {
        let physical = self.exclusive_physical(addr, size, MemoryAccessKind::Read)?;
        self.exclusive
            .read_exclusive(self.space.physical_memory(), physical, size)
            .map_err(|_| MemoryError::BusError { addr })
    }

    fn write_exclusive(&mut self, addr: u64, data: &[u8]) -> MemResult<bool> {
        let physical = self.exclusive_physical(addr, data.len(), MemoryAccessKind::Write)?;
        self.exclusive
            .write_exclusive(self.space.physical_memory(), physical, data)
            .map_err(|_| MemoryError::BusError { addr })
    }

    fn mark_exclusive(&mut self, addr: u64, size: u8) {
        match self.exclusive_physical(addr, usize::from(size), MemoryAccessKind::Read) {
            Ok(physical) => self.exclusive.mark(physical, size),
            Err(_) => self.exclusive.clear(),
        }
    }

    fn check_exclusive(&mut self, addr: u64, size: u8) -> bool {
        match self.exclusive_physical(addr, usize::from(size), MemoryAccessKind::Write) {
            Ok(physical) => self.exclusive.check(physical, size),
            Err(_) => {
                self.exclusive.clear();
                false
            }
        }
    }

    fn clear_exclusive(&mut self) {
        self.exclusive.clear();
    }

    /// The threads of a process run in parallel, and a thread can be created
    /// after native code was compiled for the first one.
    fn has_unknown_writers(&self) -> bool {
        true
    }

    fn has_concurrent_writers(&self) -> bool {
        self.exclusive.domain().has_several_monitors()
    }

    fn requires_alignment(&self) -> bool {
        false
    }

    /// User address spaces contain no device memory.
    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {}

    fn unregister_mmio(&mut self, _base: u64) {}
}

/// Why an AArch64 user-mode run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum A64Exit {
    /// `SVC #imm` at `pc`; the PC is already past it.
    Svc {
        /// The 16-bit immediate.
        imm: u16,
        /// Address of the `SVC`.
        pc: u64,
    },
    /// `BRK #imm` at `pc`; the PC is left at the `BRK`.
    Brk {
        /// The 16-bit immediate.
        imm: u16,
        /// Address of the `BRK`.
        pc: u64,
    },
    /// An UNDEFINED instruction at `pc` (including EL1-only system register
    /// accesses and `HVC`/`SMC`/`HLT` at EL0); the PC is left at it.
    Undefined {
        /// Address of the instruction.
        pc: u64,
        /// Why the core rejected it.
        reason: String,
    },
    /// Precise synchronous architectural exception at the instruction.
    Exception { pc: u64, ec: u8, iss: u32 },
    /// A memory access faulted; the PC is left at the instruction.
    Fault(AccessFault),
    /// The instruction budget was spent, or another thread has called the
    /// scheduler through the [kick](CpuWithSpace::kick).
    Yield,
    /// The core failed in a way no guest program can cause.
    Internal(String),
}

/// An AArch64 guest thread's CPU.
pub type A64UserCpu = CpuWithSpace<AddressSpace>;

/// A user CPU over the selected storage.
pub struct CpuWithSpace<M: CpuAddressSpace = AddressSpace> {
    cpu: AArch64Cpu,
    space: M,
    entry: super::execution::Entry,
    /// See [`Self::ended_early`].
    ended_early: bool,
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    code_epoch: u64,
    /// [`CpuAddressSpace::mapping_epoch`] of the core's page pointers.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    mapping_epoch: Option<u64>,
}

impl A64UserCpu {
    /// Creates a CPU at EL0 with zeroed registers over `space`.
    pub fn new(space: &AddressSpace) -> Self {
        Self::with_space(space)
    }

    /// Creates an EL0 CPU over `space` with the selected architecture.
    /// Asynchronous interrupt-controller configuration is dropped in user mode.
    pub fn with_config(space: &AddressSpace, config: AArch64Config) -> Self {
        Self::with_space_config(space, config)
    }
}

impl<M: CpuAddressSpace> CpuWithSpace<M> {
    /// Creates an EL0 CPU with zeroed registers over the selected storage.
    pub fn with_space(space: &M) -> Self {
        Self::with_space_config(space, AArch64Config::v8_2())
    }

    /// Creates a CPU of the given architecture configuration at EL0 with
    /// zeroed registers over `space`. The configuration's interrupt
    /// controller is dropped: user mode has no asynchronous interrupts, and
    /// the GIC would be locked on every step.
    pub fn with_space_config(space: &M, config: AArch64Config) -> Self {
        let config = AArch64Config {
            gic_config: None,
            ..config
        };
        let kick = Arc::new(VcpuKick::new());
        let space = space.for_cpu(&kick);
        space.register_kick(&kick);
        let mut cpu = AArch64Cpu::new(config, Box::new(MemoryWithSpace::with_space(space.clone())));
        cpu.set_kick(kick);
        cpu.enter_el0();
        CpuWithSpace {
            cpu,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            code_epoch: space.code_epoch(),
            space,
            entry: super::execution::Entry::new(),
            ended_early: false,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            mapping_epoch: None,
        }
    }

    /// A new CPU for another thread of the same process with this CPU's
    /// register state (X0-X30, SP, PC, NZCV, V0-V31, FPCR, FPSR, TPIDR_EL0,
    /// TPIDRRO_EL0), complete EL0 PSTATE, and architectural signing context. Both
    /// CPUs share the native code that they compile.
    pub fn clone_thread(&self) -> Self {
        let mut thread = self.clone_to_space(&self.space);
        thread.cpu.share_native_code_with(&self.cpu);
        thread
    }

    /// Copy user state into a fresh CPU over the selected address space.
    /// Cached translations, code, and the local exclusive monitor are fresh.
    pub fn clone_to_space<N: CpuAddressSpace>(&self, space: &N) -> CpuWithSpace<N> {
        let mut child = CpuWithSpace::with_space_config(space, self.cpu.config().clone());
        child
            .cpu
            .set_counter_frequency(self.cpu.counter_frequency());
        for r in 0..31 {
            child.cpu.set_x(r, self.cpu.get_x(r));
        }
        child.cpu.set_current_sp(self.cpu.get_sp());
        child.cpu.set_pc(self.cpu.get_pc());
        child.cpu.copy_user_pauth_state_from(&self.cpu);
        child
            .cpu
            .set_pstate_bits(self.cpu.pstate_bits())
            .expect("source thread has a valid execution state");
        child.cpu.set_current_sp(self.cpu.get_sp());
        for v in 0..32 {
            child.cpu.set_simd(v, self.cpu.get_simd(v));
        }
        child.cpu.set_fpcr_value(self.cpu.fpcr_value());
        child.cpu.set_fpsr_value(self.cpu.fpsr_value());
        child.cpu.set_tpidr_el0(self.cpu.tpidr_el0());
        child.cpu.set_tpidrro_el0(self.cpu.tpidrro_el0());
        child
    }

    /// The underlying core.
    pub fn core(&self) -> &AArch64Cpu {
        &self.cpu
    }

    /// Discards the core's compiled native code.
    pub fn discard_native_code(&mut self) {
        self.cpu.clear_jit_cache();
    }

    /// Accounts for mappings or code that another thread changed. Native code
    /// that did not change is kept. A run does this itself.
    pub fn refresh_native_code(&mut self) {
        // A change after this raises the kick again, which ends native code.
        self.cpu.kick().take(kick_bits::RUN_NOTIFICATIONS);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.synchronize_native_code();
    }

    /// Where other threads request an answer from this CPU, see the
    /// [crate documentation](crate).
    pub fn kick(&self) -> &Arc<VcpuKick> {
        self.cpu.kick()
    }

    /// Drops the page pointers and the compiled code that changes of the address
    /// space made stale since the last call.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn synchronize_native_code(&mut self) {
        match super::take_code_changes(&self.space, &mut self.code_epoch) {
            CodeChanges::None => {}
            CodeChanges::Ranges(ranges) => {
                for (start, len) in ranges {
                    self.cpu.discard_native_code_in(start, len);
                }
            }
            CodeChanges::All => self.discard_native_code(),
        }
        let current = self.space.mapping_epoch();
        if current.is_none() || self.mapping_epoch != current {
            self.cpu.forget_jit_data_pointers();
            self.space.forget_held_pages();
            self.mapping_epoch = current;
        }
    }

    /// Mutable access to the underlying core.
    pub fn core_mut(&mut self) -> &mut AArch64Cpu {
        &mut self.cpu
    }

    /// The address space this CPU executes in.
    pub fn space(&self) -> &M {
        &self.space
    }

    /// Current PC.
    pub fn pc(&self) -> u64 {
        self.cpu.get_pc()
    }

    /// Current SP_EL0.
    pub fn sp(&self) -> u64 {
        self.cpu.get_sp()
    }

    /// Sets SP_EL0.
    pub fn set_sp(&mut self, value: u64) {
        self.cpu.set_current_sp(value);
    }

    fn undefined(&mut self, pc: u64, reason: String) -> A64Exit {
        self.cpu.set_pc(pc);
        A64Exit::Undefined { pc, reason }
    }

    /// Whether the last run ended with [`A64Exit::Yield`] before its budget was spent,
    /// because native code needs more instructions than were left. The program does
    /// not wait for anything then.
    pub fn ended_early(&self) -> bool {
        self.ended_early
    }

    /// Runs at most `budget` instructions, stopping at the first operating
    /// system event. Uses the unified multi-block CFG JIT when eligible.
    pub fn run(&mut self, budget: u64) -> A64Exit {
        self.run_retired(budget).0
    }

    /// Runs at most `budget` instructions and returns `(exit, retired_insns)`.
    pub fn run_retired(&mut self, budget: u64) -> (A64Exit, u64) {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let native = budget > 1 && AArch64Cpu::jit_burst_globally_enabled();
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        let native = false;
        let start_insns = self.cpu.instruction_count();
        let exit = self.run_with_policy(budget, native, |_, _, _| Ok(()));
        let retired = self.cpu.instruction_count().wrapping_sub(start_insns);
        (exit, retired)
    }

    pub fn run_linux(&mut self, budget: u64, native: bool) -> A64Exit {
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let native = native && budget > 1 && AArch64Cpu::jit_burst_globally_enabled();
        self.run_with_policy(budget, native, |_, _, _| Ok(()))
    }

    /// Runs instructions that an active recording does not need, if one of them
    /// is next. Returns how many have retired before the exit, if there was an
    /// exit.
    fn run_unrecorded(
        &mut self,
        budget: u64,
        native: bool,
        observe: &mut impl FnMut(u64, u64, &M) -> Result<(), String>,
    ) -> Option<(u64, Option<A64Exit>)> {
        let pc = self.cpu.get_pc();
        let skip = recording::skip(&self.space, pc, budget)?;
        let owner = self.cpu.pc_bounds();
        let bounds = recording::bounds(&skip, pc, owner);
        let started = self.cpu.instruction_count();
        self.cpu.set_pc_bounds(bounds);
        let exit = self.run_inner(skip.count, native, false, observe);
        self.cpu.set_pc_bounds(owner);
        let counted = self.cpu.instruction_count().wrapping_sub(started);
        // The CPU counts a BRK, which raises an exception instead of retiring.
        let retired = counted - u64::from(matches!(exit, A64Exit::Brk { .. }));
        recording::skipped(retired);
        let is_outside = |(low, high)| !(low..high).contains(&self.cpu.get_pc());
        let is_over = retired >= skip.count || bounds.is_some_and(is_outside);
        let has_exit = !matches!(exit, A64Exit::Yield) || !is_over || is_called(self.cpu.kick());
        Some((retired, has_exit.then_some(exit)))
    }

    /// Runs with a personality-owned observation before each instruction.
    /// The ordinal starts at zero for each run. An observation must not execute
    /// guest code; errors stop before the instruction at the current PC.
    pub fn run_observed(
        &mut self,
        budget: u64,
        mut observe: impl FnMut(u64, &M) -> Result<(), String>,
    ) -> A64Exit {
        self.run_observed_pc(budget, |ordinal, _, space| observe(ordinal, space))
    }

    /// The personality observes the exact PC before every instruction.
    /// A rejected observation leaves the instruction unexecuted.
    pub fn run_observed_pc(
        &mut self,
        budget: u64,
        observe: impl FnMut(u64, u64, &M) -> Result<(), String>,
    ) -> A64Exit {
        self.run_with_policy(budget, false, observe)
    }

    fn run_with_policy(
        &mut self,
        budget: u64,
        native: bool,
        mut observe: impl FnMut(u64, u64, &M) -> Result<(), String>,
    ) -> A64Exit {
        self.ended_early = false;
        if let Err(error) = self.admit() {
            return A64Exit::Internal(error);
        }
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if native {
            self.refresh_native_code();
            if !self.space.reports_code_changes() {
                self.cpu.recheck_native_code();
            }
        }
        // The system counter advances with host time: CNTFRQ_EL0 ticks per
        // second. `ticks = ns * freq / 1e9`, computed in 128 bits so neither
        // factor overflows.
        let freq = self.cpu.counter_frequency();
        let ticks = (u128::from(host_nanos()) * u128::from(freq) / 1_000_000_000) as u64;
        self.cpu.set_generic_counter(ticks);

        let exit = self.run_inner(budget, native, super::is_observed(), &mut observe);
        let exit = self
            .space
            .fatal_error()
            .map(A64Exit::Internal)
            .unwrap_or(exit);
        // A host instruction-budget yield (or completed EL0 WFI/WFE) is not
        // an architectural exception or a guest thread switch. Preserve the
        // reservation for the next slice of the same thread. OS personalities
        // clear it when they actually switch guest threads or deliver an
        // asynchronous event; synchronous exits clear it here.
        if !matches!(&exit, A64Exit::Yield) {
            self.cpu.clear_exclusive_monitor();
        }
        exit
    }

    fn admit(&mut self) -> Result<(), String> {
        if self.entry.enter(&self.space)? {
            self.cpu.clear_exclusive_monitor();
            self.discard_native_code();
        }
        Ok(())
    }

    /// Runs the instruction at `pc`, the current one, and reports it to an
    /// active recording.
    #[inline]
    fn step_recorded(&mut self, pc: u64) -> Result<CpuExit, ArmError> {
        if !recording::is_active() {
            return self.cpu.step_user_pauth(false);
        }
        let here = recording::here(RecordedIsa::Aarch64, 0, &self.space, pc);
        let recorded = recording::begin(&self.space, here, |bytes| {
            recording::fetch(&self.space, pc, &mut bytes[..4])
        });
        let Some(mut step) = recorded else {
            return self.cpu.step_user_pauth(false);
        };
        step.before(|cells| self.cpu.copy_registers(cells));
        recording::watch(&step, self.cpu.access_log());
        let result = self.cpu.step_user_pauth(false);
        recording::report_accesses(&mut step, self.cpu.access_log());
        step.after(|cells| self.cpu.copy_registers(cells));
        step.end(match result {
            Ok(CpuExit::Continue | CpuExit::Wfi | CpuExit::Wfe) => None,
            Ok(CpuExit::Svc(_)) => Some(Outcome::Emulated),
            _ => Some(Outcome::Faulted),
        });
        result
    }

    /// Runs at most `budget` instructions. If a trace or a recording observes
    /// them, only those that it does not need can run in native code.
    fn run_inner(
        &mut self,
        budget: u64,
        native: bool,
        is_observed: bool,
        observe: &mut impl FnMut(u64, u64, &M) -> Result<(), String>,
    ) -> A64Exit {
        let mut ordinal = 0;
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        // Another run ends where this one begins, for example at a system call.
        let mut sampled_jump = true;
        while ordinal < budget {
            if let Some((lo, hi)) = self.cpu.pc_bounds() {
                let cur_pc = self.cpu.get_pc();
                if cur_pc < lo || cur_pc >= hi {
                    return A64Exit::Yield;
                }
            }
            if is_observed
                && let Some((retired, exit)) =
                    self.run_unrecorded(budget - ordinal, native, observe)
            {
                ordinal += retired;
                match exit {
                    Some(exit) => return exit,
                    None => continue,
                }
            }
            if let Err(error) = observe(ordinal, self.cpu.get_pc(), &self.space) {
                return A64Exit::Internal(error);
            }
            if let Err(error) = self.admit() {
                return A64Exit::Internal(error);
            }
            if self.cpu.kick().is_pending() {
                if ordinal != 0 && is_called(self.cpu.kick()) {
                    return A64Exit::Yield;
                }
                self.refresh_native_code();
            }
            // The interpreter would execute the rest of the slice, and in the next slice
            // the rest of a pass through the region. Every slice uses at least half of
            // its budget, so that a small one makes progress.
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            if native
                && !is_observed
                && sampled_jump
                && budget - ordinal <= budget / 2
                && self.cpu.jit_region_exceeds(budget - ordinal)
            {
                self.ended_early = true;
                return A64Exit::Yield;
            }
            let mut pc = self.cpu.get_pc();
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            let native_exit = if native && !is_observed && sampled_jump {
                match self.cpu.run_user_jit_burst(budget - ordinal, true) {
                    Some((retired, fb_exit)) => {
                        ordinal += retired;
                        if let Some(res) = fb_exit {
                            pc = match &res {
                                Ok(CpuExit::Svc(_) | CpuExit::Breakpoint(_)) => {
                                    self.cpu.get_pc().wrapping_sub(4)
                                }
                                _ => self.cpu.get_pc(),
                            };
                            Some(res)
                        } else {
                            let after_pc = self.cpu.get_pc();
                            sampled_jump = after_pc <= pc || after_pc > pc.saturating_add(4);
                            continue;
                        }
                    }
                    None => None,
                }
            } else {
                None
            };
            #[cfg(not(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            let native_exit: Option<Result<CpuExit, ArmError>> = None;
            trace_instruction(Isa::Aarch64.name(), &self.space, pc, 4);
            if let Some(error) = self.space.fatal_error() {
                return A64Exit::Internal(error);
            }
            if native_exit.is_none() {
                ordinal += 1;
            }
            let result = match native_exit {
                Some(result) => result,
                None if is_observed => self.step_recorded(pc),
                None => self.cpu.step_user_pauth(false),
            };
            match result {
                Ok(CpuExit::Continue) =>
                {
                    #[cfg(all(
                        feature = "smir-jit",
                        any(target_arch = "x86_64", target_arch = "aarch64")
                    ))]
                    if native && !is_observed {
                        self.cpu.jit_sample_multi_target(pc);
                        let after_pc = self.cpu.get_pc();
                        sampled_jump = after_pc <= pc || after_pc > pc.saturating_add(4);
                    }
                }
                Ok(CpuExit::Svc(imm)) => {
                    return A64Exit::Svc {
                        imm: imm as u16,
                        pc,
                    };
                }
                Ok(CpuExit::Breakpoint(imm)) => {
                    // BRK retires with the PC advanced; the exception's
                    // preferred return address is the BRK itself.
                    self.cpu.set_pc(pc);
                    return A64Exit::Brk {
                        imm: imm as u16,
                        pc,
                    };
                }
                Ok(CpuExit::Hvc(_)) => return self.undefined(pc, "HVC at EL0".into()),
                Ok(CpuExit::Smc(_)) => return self.undefined(pc, "SMC at EL0".into()),
                Ok(CpuExit::Halt) => {
                    // HLT without halting debug enabled is UNDEFINED.
                    self.cpu.clear_halt();
                    return self.undefined(pc, "HLT at EL0".into());
                }
                Ok(CpuExit::Undefined(insn)) => {
                    return self.undefined(pc, format!("undefined instruction {insn:#010x}"));
                }
                Ok(CpuExit::Wfi) | Ok(CpuExit::Wfe) => {
                    // Linux lets EL0 execute WFI/WFE (SCTLR_EL1.nTWI/nTWE);
                    // with no interrupt source they complete immediately. A
                    // wait usually spins on another thread, so yield.
                    self.cpu.clear_wait();
                    return A64Exit::Yield;
                }
                Ok(other) => {
                    return A64Exit::Internal(format!(
                        "unexpected AArch64 exit {other:?} at {pc:#x}"
                    ));
                }
                Err(ArmError::ArchitecturalException { ec, iss, .. }) => {
                    self.cpu.clear_exclusive_monitor();
                    return A64Exit::Exception { pc, ec, iss };
                }
                Err(ArmError::MemoryError(info)) => {
                    let access = match info.access {
                        AccessType::InstructionFetch => MemoryAccessKind::Fetch,
                        AccessType::Read => MemoryAccessKind::Read,
                        AccessType::Write | AccessType::Atomic => MemoryAccessKind::Write,
                    };
                    let kind = match info.fault_type {
                        MemoryFaultType::Translation | MemoryFaultType::AddressSize => {
                            AccessFaultKind::Unmapped
                        }
                        MemoryFaultType::Permission | MemoryFaultType::AccessFlag => {
                            AccessFaultKind::Permission
                        }
                        MemoryFaultType::Alignment | MemoryFaultType::SpAlignment => {
                            AccessFaultKind::Alignment
                        }
                        _ => AccessFaultKind::Bus,
                    };
                    self.cpu.set_pc(pc);
                    return A64Exit::Fault(AccessFault {
                        addr: info.address,
                        access,
                        kind,
                        pc,
                    });
                }
                Err(ArmError::UndefinedInstruction(insn)) => {
                    return self.undefined(pc, format!("undefined instruction {insn:#010x}"));
                }
                Err(ArmError::InvalidExceptionLevel(_)) => {
                    return self.undefined(pc, "EL1 system register or instruction at EL0".into());
                }
                Err(ArmError::Unimplemented(what)) => {
                    return self.undefined(pc, format!("not implemented by the emulator: {what}"));
                }
                Err(other) => return A64Exit::Internal(format!("{other} at {pc:#x}")),
            }
        }
        A64Exit::Yield
    }
}
