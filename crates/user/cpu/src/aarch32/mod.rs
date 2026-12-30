//! AArch32 user-mode adapter.
//!
//! Drives an [`Armv7Cpu`] in User mode through the direct executor, which
//! runs one decoded instruction and leaves the rest of the instruction
//! cycle to its caller. This adapter is that caller: it fetches the
//! instruction with execute permission (an A32 word, or a T32 halfword and,
//! for the 32-bit encodings, the halfword after it), decodes it, runs it,
//! and advances the PC and the Thumb IT state. `SVC`, `BKPT`, UNDEFINED
//! instructions, and faulting accesses end a run with the PC and IT state
//! at the Arm ARM's preferred return address: past an `SVC`, at anything
//! else.
//!
//! The CPU is an ARMv8-A core's AArch32 EL0 under an arm64 kernel, which
//! differs from the ARMv7 core it runs on in what it leaves out:
//!
//! - `SWP` and `SWPB` are UNDEFINED (ARMv8 removed them from AArch32);
//! - `SETEND` is UNDEFINED: the core has no mixed-endian data support at
//!   EL0 (`ID_AA64MMFR0_EL1.BigEndEL0 = 0`, `SCTLR_EL1.SED` set), and
//!   `CPSR.E` stays clear;
//! - the CP15 barriers are UNDEFINED (`SCTLR_EL1.CP15BEN` clear, as Linux
//!   leaves it while it emulates them);
//! - FP/SIMD is enabled (`CPACR_EL1.FPEN`), which the ARMv7 core models as
//!   `FPEXC.EN`.
//!
//! Memory accesses go through [`UserA32Memory`], which translates every
//! access with the address space's page permissions; unaligned word and
//! halfword accesses are permitted (Linux runs EL0 with `SCTLR_EL1.A`
//! clear), while the exclusive and ordered accesses, which must be aligned
//! whatever `SCTLR.A` says, raise alignment faults. Hot A32 and Thumb code
//! runs natively in the regions of `rax_isa_arm::aarch32::jit`, which stay
//! coherent with the address space through its code change records.

mod jit;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::sync::Arc;

use super::recording::{self, JAZELLE, LONGEST, Outcome, RecordedIsa, Step, THUMB};
use super::{AccessFault, AccessFaultKind, Isa, is_called, is_observed};
use rax_core::error::{GuestMemoryFault, MemoryAccessKind, MemoryFaultKind};
use rax_core::stops::StopRanges;
use rax_core::sync::{VcpuKick, kick_bits};
use rax_isa_arm::aarch32::cpu::{ArmMemory, MemoryError};
use rax_isa_arm::aarch32::cpu::{Armv7Cpu, ProcessorMode, Psr};
use rax_isa_arm::aarch32::execute::instructions::ExclusiveMonitor;
use rax_isa_arm::aarch32::execute::instructions::{ExceptionType, ExecResult, Executor};
use rax_memory::log::AccessLog;
use rax_memory::riscv::AtomicOp;
use rax_model_arm::common::isa::ExecutionState;
use rax_model_arm::decoder::ThumbDecoder;
use rax_model_arm::decoder::{DecodedInsn, Decoder, Mnemonic};
use rax_user_core::mm::AddressSpace;

pub use crate::memory::A32AddressSpace;

/// The AArch32 core's memory interface over a user address space. The
/// interface reports a failed access by address only, so the translation
/// fault behind it is kept for the adapter to report.
#[derive(Debug)]
pub struct UserA32Memory<M: A32AddressSpace = AddressSpace> {
    space: M,
    fault: Cell<Option<GuestMemoryFault>>,
    exclusive: Option<rax_memory::reservations::Monitor>,
    /// Whether another CPU can access the memory during a native run.
    is_shared: bool,
    watched: jit::WatchedCode,
    log: AccessLog,
}

impl<M: A32AddressSpace> UserA32Memory<M> {
    /// Creates a memory view of `space`.
    pub fn new(space: M) -> Self {
        let exclusive = space
            .a32_physical_memory()
            .map(|mem| rax_memory::reservations::MemoryDomain::for_memory(&mem).register());
        UserA32Memory {
            space,
            fault: Cell::new(None),
            exclusive,
            is_shared: false,
            watched: jit::WatchedCode::default(),
            log: AccessLog::default(),
        }
    }

    /// The fault of the last failed access, which it clears.
    fn take_fault(&self) -> Option<GuestMemoryFault> {
        self.fault.take()
    }

    fn failed(&self, fault: GuestMemoryFault) -> MemoryError {
        self.fault.set(Some(fault));
        let addr = fault.address as u32;
        match fault.kind {
            MemoryFaultKind::Unmapped => MemoryError::OutOfBounds(addr),
            MemoryFaultKind::Permission => MemoryError::PermissionDenied(addr),
            MemoryFaultKind::Other => MemoryError::BusError(addr),
        }
    }

    fn load<const N: usize>(&self, addr: u32) -> Result<[u8; N], MemoryError> {
        let mut b = [0u8; N];
        self.space
            .read(u64::from(addr), &mut b)
            .map_err(|f| self.failed(f))?;
        Ok(b)
    }

    fn store(&mut self, addr: u32, data: &[u8]) -> Result<(), MemoryError> {
        self.watched.note_store(addr, data.len());
        let address = u64::from(addr);
        match &self.exclusive {
            // Enough of these stores make the page available to native code
            // again.
            Some(monitor) if self.is_shared => self.space.a32_store(address, data, monitor),
            _ => self.space.write(address, data),
        }
        .map_err(|f| self.failed(f))
    }

    /// Stores the low `size` bytes of `value` at `addr`, a multiple of `size`,
    /// if the memory holds `expected`, as one access that every reservation
    /// observes. Returns `None` if the page is not writable RAM, and otherwise
    /// whether the store happened.
    fn store_if_unchanged(
        &mut self,
        addr: u32,
        size: u8,
        expected: u64,
        value: u64,
    ) -> Option<bool> {
        let memory = self.space.a32_physical_memory()?;
        let monitor = self.exclusive.as_ref()?;
        let pa = self
            .space
            .a32_translate_pa(u64::from(addr), MemoryAccessKind::Write)
            .ok()??;
        // The smallest atomic access is a word. The other bytes of it keep
        // their value, whatever that is when the store happens.
        let width = size.max(4);
        let start = pa & !(u64::from(width) - 1);
        let shift = (pa - start) * 8;
        let mask = (u64::MAX >> (64 - 8 * u32::from(size))) << shift;
        loop {
            let mut bytes = [0; 8];
            monitor
                .read(&memory, start, &mut bytes[..usize::from(width)])
                .ok()?;
            let current = u64::from_le_bytes(bytes);
            if current & mask != expected << shift {
                return Some(false);
            }
            let replacement = current & !mask | value << shift & mask;
            let exchange = AtomicOp::CompareExchange {
                expected: u128::from(current),
                replacement: u128::from(replacement),
            };
            let seen = monitor.atomic(&memory, start, width, exchange).ok()?;
            if seen == u128::from(current) {
                self.watched.note_store(addr, usize::from(size));
                self.note_access(addr, size, value, MemoryAccessKind::Write);
                return Some(true);
            }
        }
    }

    /// Reads `size` bytes at `addr` and reserves them in the shared monitor.
    /// Returns `None` if the memory has only the local monitor.
    fn reserve(&mut self, addr: u32, size: u8) -> Option<Result<u64, MemoryError>> {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return None;
        }
        if (addr & (u32::from(size) - 1)) != 0 {
            return Some(Err(MemoryError::Unaligned(addr)));
        }
        let phys_mem = self.space.a32_physical_memory()?;
        let monitor = self.exclusive.as_ref()?;
        let pa = match self
            .space
            .a32_translate_pa(u64::from(addr), MemoryAccessKind::Read)
        {
            Ok(Some(pa)) => pa,
            Ok(None) => return None,
            Err(f) => return Some(Err(self.failed(f))),
        };
        let mut bytes = [0u8; 8];
        match monitor.read_exclusive(&phys_mem, pa, usize::from(size)) {
            Ok(data) => {
                bytes[..usize::from(size)].copy_from_slice(&data);
                Some(Ok(u64::from_le_bytes(bytes)))
            }
            Err(_) => Some(Err(MemoryError::BusError(addr))),
        }
    }

    /// Has the shared monitor hold a restored reservation from now on. The
    /// exclusive store fails if the memory cannot be reserved.
    fn restore_reservation(&mut self, addr: u32, size: u8) {
        self.clear_exclusive();
        let Some(monitor) = &self.exclusive else {
            return;
        };
        if let Ok(Some(pa)) = self
            .space
            .a32_translate_pa(u64::from(addr), MemoryAccessKind::Read)
        {
            monitor.mark(pa, size);
        }
    }

    /// Reports an access of the low `size` bytes of `value` that did not go
    /// through the space.
    fn note_access(&self, addr: u32, size: u8, value: u64, access: MemoryAccessKind) {
        let bytes = value.to_le_bytes();
        self.space
            .a32_note_access(u64::from(addr), &bytes[..usize::from(size)], access);
    }

    /// Logs a compare-and-exchange of a word, which the executor does not see.
    /// `Ok` has the old value and means that `new` is there now.
    fn log_exchange(&self, addr: u32, old: Result<u32, u32>, new: u32) {
        if self.log.is_on() {
            let (Ok(value) | Err(value)) = old;
            self.log.word_shared(false, addr.into(), 4, value.into());
            if old.is_ok() {
                self.log.word_shared(true, addr.into(), 4, new.into());
            }
        }
    }

    /// Reports both accesses of a swap.
    fn note_swap(&self, addr: u32, size: u8, old: u64, new: u32) {
        self.note_access(addr, size, old, MemoryAccessKind::Read);
        self.note_access(addr, size, u64::from(new), MemoryAccessKind::Write);
    }
}

impl<M: A32AddressSpace> ArmMemory for UserA32Memory<M> {
    fn write_jazelle_words(&mut self, words: &[(u32, u32)]) -> Result<(), (u32, MemoryError)> {
        // Spill and local stores are consecutive. Use the existing checked
        // span write so that COW, protection faults and code invalidation are
        // handled exactly as for any other multi-byte user store.
        let Some(&(base, _)) = words.first() else {
            return Ok(());
        };
        let mut data = [0u8; 8 * 4];
        for (index, &(addr, value)) in words.iter().enumerate() {
            let offset = index * 4;
            if offset >= data.len() || base.checked_add(offset as u32) != Some(addr) {
                let fault = GuestMemoryFault::unmapped(u64::from(addr), 4, MemoryAccessKind::Write);
                return Err((addr, self.failed(fault)));
            }
            data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        self.watched.note_store(base, words.len() * 4);
        self.space
            .write(u64::from(base), &data[..words.len() * 4])
            .map_err(|f| (f.address as u32, self.failed(f)))
    }

    fn read_word(&self, addr: u32) -> Result<u32, MemoryError> {
        self.load(addr).map(u32::from_le_bytes)
    }

    fn write_word(&mut self, addr: u32, value: u32) -> Result<(), MemoryError> {
        self.store(addr, &value.to_le_bytes())
    }

    fn read_halfword(&self, addr: u32) -> Result<u16, MemoryError> {
        self.load(addr).map(u16::from_le_bytes)
    }

    fn write_halfword(&mut self, addr: u32, value: u16) -> Result<(), MemoryError> {
        self.store(addr, &value.to_le_bytes())
    }

    fn read_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        self.load::<1>(addr).map(|b| b[0])
    }

    fn fetch_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        let mut b = [0u8; 1];
        self.space
            .fetch(u64::from(addr), &mut b)
            .map_err(|f| self.failed(f))?;
        Ok(b[0])
    }

    fn write_byte(&mut self, addr: u32, value: u8) -> Result<(), MemoryError> {
        self.store(addr, &[value])
    }

    fn load_exclusive(&mut self, addr: u32, size: u8) -> Option<Result<u64, MemoryError>> {
        let loaded = self.reserve(addr, size);
        if let Some(Ok(value)) = loaded {
            self.note_access(addr, size, value, MemoryAccessKind::Read);
        }
        loaded
    }

    fn store_exclusive(
        &mut self,
        addr: u32,
        size: u8,
        value: u64,
    ) -> Option<Result<bool, MemoryError>> {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return None;
        }
        if (addr & (u32::from(size) - 1)) != 0 {
            return Some(Err(MemoryError::Unaligned(addr)));
        }
        let phys_mem = self.space.a32_physical_memory()?;
        let monitor = self.exclusive.as_ref()?;
        let pa = match self
            .space
            .a32_translate_pa(u64::from(addr), MemoryAccessKind::Write)
        {
            Ok(Some(pa)) => pa,
            Ok(None) => return None,
            Err(f) => {
                monitor.clear();
                return Some(Err(self.failed(f)));
            }
        };
        let bytes = value.to_le_bytes();
        self.watched.note_store(addr, usize::from(size));
        match monitor.write_exclusive(&phys_mem, pa, &bytes[..usize::from(size)]) {
            Ok(succeeded) => {
                if succeeded {
                    self.note_access(addr, size, value, MemoryAccessKind::Write);
                }
                Some(Ok(succeeded))
            }
            Err(_) => Some(Err(MemoryError::BusError(addr))),
        }
    }

    fn clear_exclusive(&mut self) {
        if let Some(monitor) = &self.exclusive {
            monitor.clear();
        }
    }

    fn atomic_swap_byte(&mut self, addr: u32, value: u8) -> Result<u8, MemoryError> {
        self.watched.note_store(addr, 1);
        if let Some(phys_mem) = self.space.a32_physical_memory() {
            if let Some(pa) = self
                .space
                .a32_translate_pa(u64::from(addr), MemoryAccessKind::Write)
                .map_err(|f| self.failed(f))?
            {
                use vm_memory::GuestMemory;
                if let Ok(ptr) = phys_mem.get_host_address(vm_memory::GuestAddress(pa)) {
                    let domain = rax_memory::reservations::MemoryDomain::for_memory(&phys_mem);
                    let old = domain.with_coherent_host_write(ptr as usize, 1, || {
                        // SAFETY: translated writable guest-physical byte inside arena.
                        unsafe {
                            rax_memory::atomic_ram::atomic_rmw_le_ptr(
                                ptr,
                                1,
                                rax_memory::atomic_ram::RamAtomicOp::Swap,
                                u64::from(value),
                                std::sync::atomic::Ordering::SeqCst,
                            )
                        }
                    });
                    self.note_swap(addr, 1, old, u32::from(value));
                    return Ok(old as u8);
                }
            }
        }
        let old = self.read_byte(addr)?;
        self.write_byte(addr, value)?;
        Ok(old)
    }

    fn atomic_swap_word(&mut self, addr: u32, value: u32) -> Result<u32, MemoryError> {
        self.watched.note_store(addr, 4);
        if (addr & 3) == 0 {
            if let Some(phys_mem) = self.space.a32_physical_memory() {
                if let Some(pa) = self
                    .space
                    .a32_translate_pa(u64::from(addr), MemoryAccessKind::Write)
                    .map_err(|f| self.failed(f))?
                {
                    use vm_memory::GuestMemory;
                    if let Ok(ptr) = phys_mem.get_host_address(vm_memory::GuestAddress(pa)) {
                        let domain = rax_memory::reservations::MemoryDomain::for_memory(&phys_mem);
                        let old = domain.with_coherent_host_write(ptr as usize, 4, || {
                            // SAFETY: 4-byte aligned translated writable guest-physical word.
                            unsafe {
                                rax_memory::atomic_ram::atomic_rmw_le_ptr(
                                    ptr,
                                    4,
                                    rax_memory::atomic_ram::RamAtomicOp::Swap,
                                    u64::from(value),
                                    std::sync::atomic::Ordering::SeqCst,
                                )
                            }
                        });
                        self.note_swap(addr, 4, old, value);
                        return Ok(old as u32);
                    }
                }
            }
        }
        let old = self.read_word(addr)?;
        self.write_word(addr, value)?;
        Ok(old)
    }

    fn linux_user_unaligned_fixup(&self) -> bool {
        true
    }

    fn access_log(&self) -> Option<&AccessLog> {
        Some(&self.log)
    }
}

/// Why an AArch32 user-mode run ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum A32Exit {
    /// Synchronous scalar FP exception; PC and IT have not retired.
    FloatingPoint { pc: u64, exceptions: u8 },
    /// `SVC` at `pc`; the PC is past it and a Thumb IT block advanced.
    Svc {
        /// The immediate (24 bits in A32, 8 in T32), which EABI ignores.
        imm: u32,
        /// Address of the `SVC`.
        pc: u64,
    },
    /// `BKPT #imm` at `pc`; the PC is left at it.
    Bkpt {
        /// The 16-bit immediate.
        imm: u16,
        /// Address of the `BKPT`.
        pc: u64,
    },
    /// An UNDEFINED instruction at `pc`; the PC and IT state are left at it.
    Undefined {
        /// Address of the instruction.
        pc: u64,
        /// The encoding: an A32 word, a T16 halfword, or a T32 instruction
        /// with its first halfword in bits 31:16.
        insn: u32,
        /// Whether it is a T32 (Thumb) instruction.
        thumb: bool,
        /// Why the core rejected it.
        reason: String,
    },
    /// A memory access faulted (including the fetch, and a PC alignment
    /// fault in A32 state); the PC is left at the instruction.
    Fault(AccessFault),
    /// The instruction budget was spent, a `WFI`/`WFE` completed, or another
    /// thread has called the scheduler through the [kick](A32UserCpu::kick).
    Yield,
    /// The core failed in a way no guest program can cause.
    Internal(String),
}

/// What [`A32UserCpu::step_instructions`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct A32Steps {
    /// Instructions that completed, including one that ended the run with
    /// [`A32Exit::Svc`] or [`A32Exit::Yield`].
    pub completed: u64,
    /// The event that ended the run.
    pub exit: Option<A32Exit>,
}

impl A32Steps {
    /// Adds an instruction that ended with `exit`, and tells whether the CPU
    /// goes on.
    fn record(&mut self, exit: Option<A32Exit>) -> bool {
        let is_completed = matches!(exit, None | Some(A32Exit::Svc { .. } | A32Exit::Yield));
        self.completed += u64::from(is_completed);
        self.exit = exit;
        self.exit.is_none()
    }
}

/// The interpreter executes a shorter run in less time than native code needs to
/// start.
const NATIVE_MINIMUM: u64 = 8;

/// The same if the compiled code has to be compared with the memory before every
/// run.
const COMPARED_MINIMUM: u64 = 24;

/// The system counter's frequency an arm64 kernel's AArch32 task reads in
/// CNTFRQ: the one the AArch64 model advertises in `CNTFRQ_EL0`.
pub const COUNTER_HZ: u32 = 62_500_000;

/// An AArch32 guest thread's CPU.
pub struct A32UserCpu<M: A32AddressSpace = AddressSpace> {
    cpu: Armv7Cpu,
    configured_isa: Option<rax_core::guest::Aarch32Isa>,
    mem: UserA32Memory<M>,
    monitor: ExclusiveMonitor,
    decoder: Decoder,
    entry: super::execution::Entry,
    code_epoch: u64,
    kick: Arc<VcpuKick>,
    jit: jit::A32UserJit,
    stop_ranges: Arc<StopRanges>,
    /// Whether `stop_ranges` are those that a recording needs.
    has_recording_stops: bool,
    /// Whether a recording has been told that it misses the current run.
    is_unrecorded: bool,
}

impl<M: A32AddressSpace> A32UserCpu<M> {
    /// Creates a CPU in User mode (A32 state, flags and interrupt masks
    /// clear) with zeroed registers over `space`.
    pub fn new(space: &M) -> Self {
        let mut cpu = Armv7Cpu::new();
        cpu.change_mode(ProcessorMode::User);
        cpu.cpsr = Psr::from_u32(ProcessorMode::User as u32);
        cpu.regs = [0; 16];
        cpu.vfp.fpexc = 1 << 30;
        cpu.cp15.sctlr = rax_isa_arm::aarch32::system::cp15::Sctlr::from_bits(0);
        // arch_counter_set_user_access: EL0 reads the virtual counter (and
        // CNTFRQ), not the physical one.
        cpu.cp15.cntkctl = rax_isa_arm::aarch32::system::cp15::CNTKCTL_PL0VCTEN;
        cpu.cp15.cntfrq = COUNTER_HZ;
        let code_epoch = space.a32_code_epoch();
        let kick = Arc::new(VcpuKick::new());
        let space = space.a32_for_cpu(&kick);
        space.a32_register_kick(&kick);
        A32UserCpu {
            cpu,
            configured_isa: None,
            mem: UserA32Memory::new(space),
            monitor: ExclusiveMonitor::new(),
            decoder: Decoder::new(ExecutionState::Arm),
            entry: super::execution::Entry::new(),
            code_epoch,
            kick,
            jit: jit::A32UserJit::new(),
            stop_ranges: Arc::default(),
            has_recording_stops: false,
            is_unrecorded: false,
        }
    }

    /// Creates a user-mode CPU configured for a specific 32-bit [`rax_core::guest::Aarch32Isa`]
    /// (`ARMv4`, `ARMv4T`, `ARMv5TE`, `ARMv5TEJ`/ARM926EJ-S, `Xscale`, `Iwmmxt2`, `V7A`, etc.).
    pub fn with_isa(space: &M, isa: rax_core::guest::Aarch32Isa) -> Self {
        let mut user = Self::new(space);
        user.configure_isa(isa);
        user
    }

    /// Configure this user-mode CPU for a specific [`rax_core::guest::Aarch32Isa`].
    pub fn configure_isa(&mut self, isa: rax_core::guest::Aarch32Isa) {
        let profile = if isa == rax_core::guest::Aarch32Isa::V5TEJ {
            // Linux user-mode `arm926ej-s` (`qemu-arm -cpu arm926`, Versatile/PB,
            // Integrator/CP) exposes the optional `VFP9-S` VFPv2 D16 coprocessor.
            rax_isa_arm::aarch32::profile::Aarch32CoreProfile::arm926ejs(true)
        } else {
            rax_isa_arm::aarch32::profile::Aarch32CoreProfile::for_isa(isa)
        };
        self.configure_core_profile(profile);
    }

    /// Configure this user-mode CPU with an explicit [`rax_isa_arm::aarch32::profile::Aarch32CoreProfile`].
    pub fn configure_core_profile(
        &mut self,
        profile: rax_isa_arm::aarch32::profile::Aarch32CoreProfile,
    ) {
        let isa = profile.isa;
        self.configured_isa = Some(isa);
        self.cpu.configure_core_profile(profile);
        self.cpu.cp15.sctlr.set_a(false);
        if isa.is_pre_v6() && self.cpu.core_profile().has_xscale_acc0() {
            self.cpu.xscale.cpar = rax_isa_arm::aarch32::execute::xscale::CPAR_CP0
                | rax_isa_arm::aarch32::execute::xscale::CPAR_CP1;
        }
        if self.cpu.core_profile().has_vfp() {
            self.cpu.cp15.cpacr.enable_vfp();
            self.cpu.vfp.fpexc = 1 << 30;
        }
        self.jit.clear_all();
    }

    /// Configured 32-bit ARM ISA revision, if explicitly selected.
    pub fn configured_isa(&self) -> Option<rax_core::guest::Aarch32Isa> {
        self.configured_isa
    }

    /// A new CPU for another thread of the same process with this CPU's
    /// register state: R0-R15, the CPSR's user fields, D0-D31, FPSCR,
    /// TPIDRURW, and TPIDRURO.
    pub fn clone_thread(&self) -> Self {
        self.clone_to_space(&self.mem.space)
    }

    /// Copy user state into a fresh CPU over the selected address space.
    /// The decoder, JIT cache, and local exclusive monitor start without cached state.
    pub fn clone_to_space<N: A32AddressSpace>(&self, space: &N) -> A32UserCpu<N> {
        let mut child = A32UserCpu::new(space);
        if self.configured_isa.is_some() {
            // ISA alone loses optional coprocessors and model-specific choices.
            child.configure_core_profile(self.cpu.core_profile());
        }
        child.cpu.regs = self.cpu.regs;
        child.cpu.cpsr = self.cpu.cpsr.clone();
        child.cpu.jazelle = self.cpu.jazelle;
        child.cpu.xscale = self.cpu.xscale;
        child.cpu.vfp.dregs = self.cpu.vfp.dregs;
        child.cpu.vfp.fpscr = self.cpu.vfp.fpscr;
        child.cpu.cp15.tpidrurw = self.cpu.cp15.tpidrurw;
        child.cpu.cp15.tpidruro = self.cpu.cp15.tpidruro;
        child.jit.set_enabled(self.jit.enabled());
        child
    }

    /// Enable or disable the AArch32/Thumb user-mode multi-block JIT.
    pub fn set_jit(&mut self, enable: bool) {
        self.jit.set_enabled(enable);
    }

    /// Whether the AArch32/Thumb user-mode JIT is enabled on this thread.
    pub fn jit(&self) -> bool {
        self.jit.enabled()
    }

    /// Number of native region hops executed by this CPU's JIT.
    pub fn jit_native_executions(&self) -> u64 {
        self.jit.native_executions()
    }

    /// Number of compiled multi-block regions currently cached by this CPU.
    pub fn jit_cache_entries(&self) -> usize {
        self.jit.cache_entries()
    }

    /// Discards compiled native code and fast-TLB entries.
    pub fn discard_native_code(&mut self) {
        self.jit.clear_all();
    }

    /// Has native code look up all mappings again, after another thread has
    /// changed some. The space reports changes of the code itself.
    pub fn refresh_native_code(&mut self) {
        self.jit.flush_translations();
    }

    /// Where other threads request an answer from this CPU, see the
    /// [crate documentation](crate).
    pub fn kick(&self) -> &Arc<VcpuKick> {
        &self.kick
    }

    /// Tells other threads that this CPU uses no address from before their
    /// changes of memory. No native code runs, and an interpreted instruction
    /// keeps nothing.
    fn answer_memory_changes(&self) {
        if self.kick.is_pending() {
            self.kick.take(kick_bits::RUN_NOTIFICATIONS);
        }
    }

    /// Interprets at most `budget` instructions, until one ends with an event or
    /// the CPU [is called](is_called).
    fn interpret(&mut self, budget: u64) -> Option<A32Exit> {
        let mut left = budget;
        while left != 0 {
            let steps = self.run_unrecorded(left).unwrap_or_else(|| A32Steps {
                completed: 1,
                exit: self.step(),
            });
            if steps.exit.is_some() {
                return steps.exit;
            }
            left = left.saturating_sub(steps.completed.max(1));
            self.answer_memory_changes();
            if is_called(&self.kick) {
                break;
            }
        }
        None
    }

    /// Runs instructions that an active recording does not need, if one of them
    /// is next and can run natively.
    fn run_unrecorded(&mut self, budget: u64) -> Option<A32Steps> {
        let has_other_stops = !self.has_recording_stops && !self.stop_ranges.is_empty();
        if has_other_stops || !self.jit.is_active() {
            return None;
        }
        let skip = recording::skip(&self.mem.space, self.pc(), budget)?;
        self.set_stop_ranges(&skip.stops);
        self.has_recording_stops = !skip.stops.is_empty();
        self.is_unrecorded = true;
        let steps = self.run_native(skip.count, None);
        self.is_unrecorded = false;
        recording::skipped(steps.completed);
        Some(steps)
    }

    /// The underlying core.
    pub fn core(&self) -> &Armv7Cpu {
        &self.cpu
    }

    /// Mutable access to the underlying core.
    pub fn core_mut(&mut self) -> &mut Armv7Cpu {
        &mut self.cpu
    }

    /// The address space this CPU executes in.
    pub fn space(&self) -> &M {
        &self.mem.space
    }

    /// Local exclusive monitor, for a same-thread embedding checkpoint.
    pub fn exclusive_monitor(&self) -> &ExclusiveMonitor {
        &self.monitor
    }

    /// Restores a validated same-thread exclusive-monitor checkpoint, with a
    /// new reservation in memory that has shared monitors.
    pub fn set_exclusive_monitor(&mut self, monitor: ExclusiveMonitor) {
        match monitor.address {
            Some(address) => self.mem.restore_reservation(address, monitor.size),
            None => self.mem.clear_exclusive(),
        }
        self.monitor = monitor;
    }

    /// Executes one instruction without treating an observation boundary as
    /// a thread switch. The monitor survives ordinary instruction boundaries
    /// and is cleared when an architectural event is returned.
    pub fn step_instruction(&mut self) -> Option<A32Exit> {
        self.step_instructions(1, None).exit
    }

    /// Lets [`step_instructions`](Self::step_instructions) stop in front of the
    /// instructions in `stops`, except for the first one that it executes.
    pub fn set_stop_ranges(&mut self, stops: &Arc<StopRanges>) {
        if self.stop_ranges != *stops {
            self.stop_ranges = Arc::clone(stops);
            self.jit.clear_all();
        }
    }

    /// Whether a run to `until` ends in front of the next instruction.
    fn stops_at(&self, until: Option<u32>, is_first: bool) -> bool {
        let pc = self.cpu.regs[15];
        until == Some(pc) || !is_first && self.stop_ranges.contains(pc.into())
    }

    /// Executes up to `budget` instructions as that many calls of
    /// [`step_instruction`](Self::step_instruction) do, natively where that
    /// is possible. It returns with the first event, and stops in front of
    /// the instruction at `until`, which can be the next one, and in front of
    /// [others](Self::set_stop_ranges).
    pub fn step_instructions(&mut self, budget: u64, until: Option<u64>) -> A32Steps {
        self.run_steps(budget, until, true)
    }

    /// [`step_instructions`](Self::step_instructions) for a caller that has
    /// changed no memory, no mapping and no permission since the last call of
    /// one of the two functions returned. Native code goes on without a
    /// comparison with the memory, so a short run costs less.
    pub fn continue_instructions(&mut self, budget: u64, until: Option<u64>) -> A32Steps {
        self.run_steps(budget, until, false)
    }

    /// Both functions above. `is_changed` tells whether the caller can have
    /// changed the memory since the last call.
    fn run_steps(&mut self, budget: u64, until: Option<u64>, is_changed: bool) -> A32Steps {
        match self.entry.enter(&self.mem.space) {
            Ok(true) => {
                self.monitor.clear();
                self.jit.clear_all();
            }
            Ok(false) => (),
            Err(error) => {
                return A32Steps {
                    completed: 0,
                    exit: Some(A32Exit::Internal(error)),
                };
            }
        }
        self.advance_counter();
        // The PC has 32 bits, so a larger address is never reached.
        let until = until.and_then(|address| u32::try_from(address).ok());
        // Another CPU can have stored to code of a space that reports only the
        // stores of this one.
        let is_changed =
            is_changed || self.has_peers() && !self.mem.space.a32_reports_code_changes();
        self.jit.has_owner_changes |= is_changed;
        let minimum = if is_changed {
            COMPARED_MINIMUM
        } else {
            NATIVE_MINIMUM
        };
        let mut steps = if budget >= minimum && self.can_run_native() {
            self.run_native(budget, until)
        } else {
            let mut steps = A32Steps::default();
            for step in 0..budget {
                if self.stops_at(until, step == 0) {
                    break;
                }
                let exit = self.step();
                if !steps.record(exit) || is_called(&self.kick) {
                    break;
                }
            }
            steps
        };
        if let Some(error) = self.mem.space.fatal_error() {
            steps.exit = Some(A32Exit::Internal(error));
        }
        if steps.exit.is_some() {
            self.monitor.clear();
        }
        steps
    }

    /// Moves the system counter with host time, CNTFRQ ticks a second
    /// (computed in 128 bits so neither factor overflows).
    fn advance_counter(&mut self) {
        let frequency = u128::from(self.cpu.cp15.cntfrq);
        self.cpu.cp15.cntpct = (u128::from(super::host_nanos()) * frequency / 1_000_000_000) as u64;
    }

    /// Whether nothing observes single instructions of this CPU.
    fn can_run_native(&self) -> bool {
        self.jit.is_active() && !is_observed()
    }

    /// Current PC (the address of the next instruction).
    pub fn pc(&self) -> u64 {
        u64::from(self.cpu.regs[15])
    }

    /// Sets the PC as the kernel's `regs->pc` holds it, the instruction set
    /// unchanged: an odd Thumb entry or handler address stays odd (as
    /// `compat_start_thread` and `compat_setup_return` leave it, and as a
    /// tracer reads it) until [`run`](Self::run) returns to the thread.
    pub fn set_pc(&mut self, pc: u64) {
        self.cpu.regs[15] = pc as u32;
    }

    /// Current SP (R13).
    pub fn sp(&self) -> u64 {
        u64::from(self.cpu.regs[13])
    }

    /// Sets SP (R13).
    pub fn set_sp(&mut self, value: u64) {
        self.cpu.regs[13] = value as u32;
    }

    /// Whether the thread executes T32 (Thumb) code.
    pub fn thumb(&self) -> bool {
        self.cpu.cpsr.t
    }

    /// Runs at most `budget` instructions, stopping at the first operating
    /// system event.
    pub fn run(&mut self, budget: u64) -> A32Exit {
        match self.entry.enter(&self.mem.space) {
            Ok(true) => {
                self.monitor.clear();
                self.mem.clear_exclusive();
                self.jit.clear_all();
            }
            Ok(false) => (),
            Err(error) => return A32Exit::Internal(error),
        }
        // Returning to the thread is an exception return, which takes the
        // PC's bit 0 (T32) or bits 1:0 (A32) as zero
        // (AArch64.ExceptionReturn).
        if !self.cpu.cpsr.j {
            self.cpu.regs[15] &= if self.cpu.cpsr.t { !1 } else { !3 };
        }
        self.advance_counter();
        let exit = if budget > 1 && self.can_run_native() {
            if std::mem::take(&mut self.has_recording_stops) {
                self.set_stop_ranges(&Arc::default());
            }
            self.run_native(budget, None).exit
        } else {
            self.interpret(budget)
        };
        // Leaving the guest is an exception entry, which clears the local
        // exclusive monitor.
        self.monitor.clear();
        self.mem.clear_exclusive();
        self.mem
            .space
            .fatal_error()
            .map(A32Exit::Internal)
            .or(exit)
            .unwrap_or(A32Exit::Yield)
    }

    /// Reads the A32 or T32 instruction at `pc` and returns its length.
    ///
    /// T32 has 16- and 32-bit encodings; the first halfword's top bits select
    /// the 32-bit form, so the next instruction's bytes are not included.
    fn read_instruction(&self, pc: u32, thumb: bool, bytes: &mut [u8; LONGEST]) -> usize {
        let (space, pc) = (&self.mem.space, u64::from(pc));
        if !thumb {
            return recording::fetch(space, pc, &mut bytes[..4]);
        }
        let fetched = recording::fetch(space, pc, &mut bytes[..2]);
        let is_wide = bytes[1] >> 3 >= 0b11101 && self.cpu.core_profile().has_thumb2();
        if fetched < 2 || !is_wide {
            return fetched;
        }
        2 + recording::fetch(space, pc.wrapping_add(2), &mut bytes[2..4])
    }

    /// Records the A32 or T32 instruction at `pc` for an active trace.
    fn trace_instruction(&self, pc: u32, thumb: bool) {
        if !rax_user_core::trace::is_enabled() {
            return;
        }
        let mut bytes = [0; LONGEST];
        let length = self.read_instruction(pc, thumb, &mut bytes);
        rax_user_core::trace::write_insn(Isa::Arm.name(), u64::from(pc), &bytes[..length]);
    }

    /// Announces the instruction at the PC to an active recording.
    fn record_instruction(&self) -> Option<Step> {
        if self.is_unrecorded || !recording::is_active() {
            return None;
        }
        let pc = self.cpu.regs[15];
        let (thumb, jazelle) = (self.cpu.cpsr.t, self.cpu.cpsr.j);
        let mode = match (thumb, jazelle) {
            (_, true) => JAZELLE,
            (true, false) => THUMB,
            (false, false) => 0,
        };
        let here = recording::here(RecordedIsa::Aarch32, mode, &self.mem.space, u64::from(pc));
        // The CPU does not fetch from a misaligned address.
        let is_known = !jazelle && (thumb || pc & 3 == 0);
        recording::begin(&self.mem.space, here, |bytes| {
            if is_known {
                self.read_instruction(pc, thumb, bytes)
            } else {
                0
            }
        })
    }

    /// Fetches `buf` from `addr` for the instruction at `pc`.
    fn fetch(&self, pc: u32, addr: u32, buf: &mut [u8]) -> Result<(), A32Exit> {
        self.mem
            .space
            .fetch(u64::from(addr), buf)
            .map_err(|f| A32Exit::Fault(AccessFault::from_memory(f, u64::from(pc))))
    }

    fn undefined(&self, pc: u32, insn: u32, thumb: bool, reason: String) -> A32Exit {
        A32Exit::Undefined {
            pc: u64::from(pc),
            insn,
            thumb,
            reason,
        }
    }

    /// Emulate Linux pre-ARMv6 kernel-provided user helpers (`__kuser_memory_barrier`,
    /// `__kuser_cmpxchg`, `__kuser_get_tls`) when `pc` enters the unmapped
    /// `0xFFFF_0F60..0xFFFF_1000` vector page.
    fn try_linux_kuser_helper(&mut self, pc: u32) -> Option<Option<A32Exit>> {
        const KUSER_MEMORY_BARRIER: u32 = 0xFFFF_0FA0;
        const KUSER_CMPXCHG: u32 = 0xFFFF_0FC0;
        const KUSER_GET_TLS: u32 = 0xFFFF_0FE0;

        if self.cpu.cpsr.j || !matches!(pc, KUSER_MEMORY_BARRIER | KUSER_CMPXCHG | KUSER_GET_TLS) {
            return None;
        }
        // Only intercept if the guest has not explicitly mapped executable code here.
        let mut probe = [0u8; 4];
        if self.mem.space.fetch(u64::from(pc), &mut probe).is_ok() {
            return None;
        }

        let return_to_lr = |cpu: &mut Armv7Cpu| {
            let lr = cpu.regs[14];
            cpu.cpsr.t = (lr & 1) != 0;
            cpu.regs[15] = lr & if cpu.cpsr.t { !1 } else { !3 };
        };

        match pc {
            KUSER_MEMORY_BARRIER => {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                return_to_lr(&mut self.cpu);
                Some(None)
            }
            KUSER_GET_TLS => {
                self.cpu.regs[0] = self.cpu.cp15.tpidruro;
                return_to_lr(&mut self.cpu);
                Some(None)
            }
            KUSER_CMPXCHG => {
                let oldval = self.cpu.regs[0];
                let newval = self.cpu.regs[1];
                let ptr = self.cpu.regs[2];
                self.mem.watched.note_store(ptr, 4);
                let exchanged =
                    self.mem
                        .space
                        .a32_compare_exchange_u32(u64::from(ptr), oldval, newval);
                if let Ok(old) = exchanged {
                    self.mem.log_exchange(ptr, old, newval);
                }
                match exchanged {
                    Ok(Ok(_)) => {
                        self.cpu.regs[0] = 0;
                        self.cpu.cpsr.n = false;
                        self.cpu.cpsr.z = true;
                        self.cpu.cpsr.c = true;
                        self.cpu.cpsr.v = false;
                        return_to_lr(&mut self.cpu);
                        Some(None)
                    }
                    Ok(Err(_)) => {
                        self.cpu.regs[0] = 1;
                        self.cpu.cpsr.n = false;
                        self.cpu.cpsr.z = false;
                        self.cpu.cpsr.c = false;
                        self.cpu.cpsr.v = false;
                        return_to_lr(&mut self.cpu);
                        Some(None)
                    }
                    Err(f) => Some(Some(A32Exit::Fault(AccessFault::from_memory(
                        f,
                        u64::from(pc),
                    )))),
                }
            }
            _ => None,
        }
    }

    /// Fetches and decodes the instruction at `pc`, or gives the event that
    /// it ends with before it executes.
    fn fetch_instruction(&mut self, pc: u32, thumb: bool) -> Result<DecodedInsn, A32Exit> {
        let profile = self.cpu.core_profile();
        let mut bytes = [0u8; 4];
        let (len, insn) = if thumb {
            if !profile.has_thumb1() {
                return Err(self.undefined(pc, 0, true, "Thumb not supported on ARMv4".into()));
            }
            self.fetch(pc, pc, &mut bytes[..2])?;
            let hw1 = u16::from_le_bytes([bytes[0], bytes[1]]);
            if profile.has_thumb2() && ThumbDecoder::is_32bit_instruction(hw1) {
                self.fetch(pc, pc.wrapping_add(2), &mut bytes[2..])?;
                let hw2 = u16::from_le_bytes([bytes[2], bytes[3]]);
                (4, (u32::from(hw1) << 16) | u32::from(hw2))
            } else {
                (2, u32::from(hw1))
            }
        } else {
            self.fetch(pc, pc, &mut bytes)?;
            (4, u32::from_le_bytes(bytes))
        };
        self.decoder.set_state(if thumb {
            ExecutionState::Thumb
        } else {
            ExecutionState::Arm
        });
        self.decoder
            .decode_for_isa(&bytes[..len], profile.isa)
            .map_err(|e| self.undefined(pc, insn, thumb, format!("decode: {e:?}")))
    }

    /// Why the core does not have an instruction that the decoder accepts.
    fn missing_instruction(&self, insn: &DecodedInsn) -> Option<&'static str> {
        let has_swp = self
            .configured_isa
            .is_some_and(|isa| isa != rax_core::guest::Aarch32Isa::V8A32);
        if insn.mnemonic == Mnemonic::SWP && !has_swp {
            return Some("SWP is not in ARMv8");
        }
        (insn.mnemonic == Mnemonic::SETEND).then_some("no mixed-endian EL0")
    }

    /// Runs one instruction; the event it ended with, if any.
    fn step(&mut self) -> Option<A32Exit> {
        match self.entry.enter(&self.mem.space) {
            Ok(true) => {
                self.monitor.clear();
                self.mem.clear_exclusive();
            }
            Ok(false) => (),
            Err(error) => return Some(A32Exit::Internal(error)),
        }
        let mut recorded = self.record_instruction();
        if let Some(step) = &mut recorded {
            step.before(|cells| self.cpu.copy_registers(cells));
            recording::watch(step, &mut self.mem.log);
        }
        let (exit, is_helper) = match self.try_linux_kuser_helper(self.cpu.regs[15]) {
            Some(exit) => (exit, true),
            None => (self.step_in_memory(), false),
        };
        if let Some(mut step) = recorded {
            recording::report_accesses(&mut step, &mut self.mem.log);
            step.after(|cells| self.cpu.copy_registers(cells));
            step.end(match &exit {
                None if is_helper => Some(Outcome::Emulated),
                None | Some(A32Exit::Yield) => None,
                Some(A32Exit::Svc { .. }) => Some(Outcome::Emulated),
                Some(_) => Some(Outcome::Faulted),
            });
        }
        exit
    }

    /// [`Self::step`] for an instruction in guest memory.
    fn step_in_memory(&mut self) -> Option<A32Exit> {
        let pc = self.cpu.regs[15];
        if self.cpu.cpsr.j {
            let profile = self.cpu.core_profile();
            if !profile.has_jazelle_dbx() || self.cpu.cpsr.t {
                return Some(self.undefined(
                    pc,
                    0,
                    false,
                    "Jazelle DBX execution state is not supported on this profile".into(),
                ));
            }
            self.mem.fault.set(None);
            let outcome = {
                let mut exec = Executor::new(&mut self.cpu, &mut self.mem);
                exec.exclusive_monitor = std::mem::take(&mut self.monitor);
                let res = exec.step_jazelle();
                self.monitor = std::mem::take(&mut exec.exclusive_monitor);
                res
            };
            use rax_isa_arm::aarch32::execute::jazelle::JazelleStepResult;
            return match outcome {
                JazelleStepResult::Continue(next_pc) | JazelleStepResult::TrapToArm(next_pc) => {
                    self.cpu.regs[15] = next_pc;
                    None
                }
                JazelleStepResult::PrefetchFault { addr, .. } => {
                    Some(match self.mem.take_fault() {
                        Some(f) => A32Exit::Fault(AccessFault::from_memory(f, u64::from(pc))),
                        None => A32Exit::Fault(AccessFault {
                            addr: u64::from(addr),
                            access: MemoryAccessKind::Fetch,
                            kind: AccessFaultKind::Unmapped,
                            pc: u64::from(pc),
                        }),
                    })
                }
                JazelleStepResult::DataFault { write, err, .. } => {
                    Some(match (self.mem.take_fault(), err) {
                        (Some(f), _) => A32Exit::Fault(AccessFault::from_memory(f, u64::from(pc))),
                        (None, MemoryError::Unaligned(a)) => A32Exit::Fault(AccessFault {
                            addr: u64::from(a),
                            access: if write {
                                MemoryAccessKind::Write
                            } else {
                                MemoryAccessKind::Read
                            },
                            kind: AccessFaultKind::Alignment,
                            pc: u64::from(pc),
                        }),
                        (None, e) => {
                            A32Exit::Internal(format!("{e} at {pc:#x} without an access fault"))
                        }
                    })
                }
            };
        }
        let thumb = self.cpu.cpsr.t;
        // An A32 PC that is not word-aligned (after a branch to one) takes a
        // PC alignment fault at the fetch.
        if !thumb && pc & 3 != 0 {
            return Some(A32Exit::Fault(AccessFault {
                addr: u64::from(pc),
                access: MemoryAccessKind::Fetch,
                kind: AccessFaultKind::Alignment,
                pc: u64::from(pc),
            }));
        }
        self.trace_instruction(pc, thumb);
        match self.fetch_instruction(pc, thumb) {
            Ok(decoded) => self.execute(&decoded),
            Err(exit) => Some(exit),
        }
    }

    /// Executes the instruction at the PC, which has been decoded; the event
    /// it ended with, if any.
    fn execute(&mut self, decoded: &DecodedInsn) -> Option<A32Exit> {
        let pc = self.cpu.regs[15];
        let thumb = self.cpu.cpsr.t;
        let (insn, len) = (decoded.raw, u32::from(decoded.size));
        if let Some(reason) = self.missing_instruction(decoded) {
            return Some(self.undefined(pc, insn, thumb, reason.into()));
        }
        let in_it = thumb && self.cpu.cpsr.in_it_block();
        self.mem.fault.set(None);
        let mut exec = Executor::new(&mut self.cpu, &mut self.mem);
        exec.exclusive_monitor = std::mem::take(&mut self.monitor);
        let result = exec.execute(decoded);
        self.monitor = std::mem::take(&mut exec.exclusive_monitor);
        // CPSR.E is RES0 without big-endian data, whatever an MSR writes.
        self.cpu.cpsr.e = false;

        let next = |cpu: &mut Armv7Cpu| {
            cpu.regs[15] = pc.wrapping_add(len);
            if in_it {
                cpu.cpsr.advance_it_state();
            }
        };
        match result {
            ExecResult::Continue => {
                next(&mut self.cpu);
                self.mem.watched.note_instruction(decoded);
                None
            }
            ExecResult::Branch(target) => {
                // Interworking (`CPSR.T`) and pre-v6/v7 PC masking are resolved
                // inside `Executor` (`alu_write_pc` / `load_write_pc` / `bx_write_pc`).
                self.cpu.regs[15] = if decoded.mnemonic == Mnemonic::RFE {
                    target & !1
                } else {
                    target
                };
                if in_it {
                    self.cpu.cpsr.advance_it_state();
                }
                None
            }
            ExecResult::Exception(ExceptionType::SupervisorCall(imm)) => {
                next(&mut self.cpu);
                Some(A32Exit::Svc {
                    imm,
                    pc: u64::from(pc),
                })
            }
            ExecResult::Exception(ExceptionType::FloatingPoint(exceptions)) => {
                Some(A32Exit::FloatingPoint {
                    pc: u64::from(pc),
                    exceptions,
                })
            }
            ExecResult::Exception(ExceptionType::Breakpoint(imm)) => Some(A32Exit::Bkpt {
                imm,
                pc: u64::from(pc),
            }),
            ExecResult::Exception(ExceptionType::UndefinedInstruction) | ExecResult::Undefined => {
                let reason = format!("undefined {:?}", decoded.mnemonic);
                Some(self.undefined(pc, insn, thumb, reason))
            }
            ExecResult::Halt => {
                // WFI and WFE complete at once: nothing interrupts a user
                // thread. A wait usually spins on another thread, so yield.
                self.cpu.is_halted = false;
                next(&mut self.cpu);
                Some(A32Exit::Yield)
            }
            ExecResult::MemoryFault(e) => Some(match (self.mem.take_fault(), e) {
                (Some(f), _) => A32Exit::Fault(AccessFault::from_memory(f, u64::from(pc))),
                // An alignment fault the executor raises itself (exclusive
                // and ordered accesses must be naturally aligned).
                (None, MemoryError::Unaligned(addr)) => A32Exit::Fault(AccessFault {
                    addr: u64::from(addr),
                    access: if is_store(decoded.mnemonic) {
                        MemoryAccessKind::Write
                    } else {
                        MemoryAccessKind::Read
                    },
                    kind: AccessFaultKind::Alignment,
                    pc: u64::from(pc),
                }),
                (None, e) => A32Exit::Internal(format!("{e} at {pc:#x} without an access fault")),
            }),
            ExecResult::FpAccessTrap {
                target_el,
                syndrome,
                ..
            } => Some(A32Exit::Internal(format!(
                "FP access trap to EL{target_el} ({syndrome:#x}) at {pc:#x} requires system emulation"
            ))),
            ExecResult::Exception(other) => Some(A32Exit::Internal(format!(
                "unexpected AArch32 exception {other:?} at {pc:#x}"
            ))),
        }
    }
}

/// The stores among the instructions whose alignment the executor checks.
fn is_store(m: Mnemonic) -> bool {
    matches!(
        m,
        Mnemonic::STXR
            | Mnemonic::STXRB
            | Mnemonic::STXRH
            | Mnemonic::STXP
            | Mnemonic::STLXR
            | Mnemonic::STLXRB
            | Mnemonic::STLXRH
            | Mnemonic::STLXP
            | Mnemonic::STLR
            | Mnemonic::STLRB
            | Mnemonic::STLRH
            | Mnemonic::STP
            | Mnemonic::STM
            | Mnemonic::STMIA
            | Mnemonic::STMIB
            | Mnemonic::STMDA
            | Mnemonic::STMDB
            | Mnemonic::PUSH
            | Mnemonic::VSTR
            | Mnemonic::VSTM
            | Mnemonic::VPUSH
            | Mnemonic::VST1
            | Mnemonic::VST2
            | Mnemonic::VST3
            | Mnemonic::VST4
    )
}
