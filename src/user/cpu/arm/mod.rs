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
//!   EL0 (`ID_AA64MMFR0_EL1.BigEndEL0 = 0`, `SCTLR_EL1.SED` set);
//! - the CP15 barriers are UNDEFINED (`SCTLR_EL1.CP15BEN` clear, as Linux
//!   leaves it while it emulates them);
//! - FP/SIMD is enabled (`CPACR_EL1.FPEN`), which the ARMv7 core models as
//!   `FPEXC.EN`.
//!
//! Memory accesses go through [`UserA32Memory`], which translates every
//! access with the address space's page permissions; unaligned word and
//! halfword accesses are permitted (Linux runs EL0 with `SCTLR_EL1.A`
//! clear), while the exclusive and ordered accesses, which must be aligned
//! whatever `SCTLR.A` says, raise alignment faults. Multi-block A32 and
//! Thumb-2 native JIT caches stay coherent with the address space through
//! `code_epoch` invalidation and per-slice source-byte validation.

mod jit;

use std::cell::Cell;

use super::{AccessFault, AccessFaultKind, Isa};
use crate::error::{GuestMemoryFault, MemoryAccessKind, MemoryFaultKind};
use crate::isa::arm::decoder::ThumbDecoder;
use crate::isa::arm::execution::{ArmMemory, MemoryError};
use crate::isa::arm::instructions::ExclusiveMonitor;
use crate::isa::arm::{
    Armv7Cpu, Decoder, ExceptionType, ExecResult, ExecutionState, Executor, Mnemonic,
    ProcessorMode, Psr,
};
use crate::user::mm::AddressSpace;

/// Memory operations required by the AArch32 user-mode executor. Embedders
/// may supply their own mapped storage while retaining the same CPU semantics.
pub trait A32AddressSpace: Clone + std::fmt::Debug {
    /// Whether execution may use this memory. Custom storage defaults to live.
    fn available(&self) -> bool {
        true
    }
    /// Execution generation for this CPU consumer. Imported storage changes
    /// it after another worker or CPU has run.
    fn execution_epoch(&self, _consumer: u64) -> Result<u64, String> {
        if self.available() {
            Ok(0)
        } else {
            Err("guest memory arena is inaccessible".into())
        }
    }
    /// A fatal host failure overrides architectural guest-fault reporting.
    fn fatal_error(&self) -> Option<String> {
        None
    }
    fn read(&self, addr: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryFault>;
    /// Validate the complete span before writing, including across page boundaries.
    fn write(&self, addr: u64, bytes: &[u8]) -> Result<(), GuestMemoryFault>;
    fn fetch(&self, addr: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryFault>;

    /// Monotonic code-modification generation counter for native JIT coherence.
    #[doc(hidden)]
    fn a32_code_epoch(&self) -> u64 {
        0
    }

    /// Code-page mutations since `epoch` (`CodeChanges::None` for uncached custom spaces).
    #[doc(hidden)]
    fn a32_code_changes_since(&self, epoch: u64) -> (crate::user::mm::CodeChanges, u64) {
        (crate::user::mm::CodeChanges::None, epoch)
    }

    /// Direct 4 KiB host RAM pointer for inline fast-TLB population when the
    /// guest page is resident, permission-admitted, and free of COW/watch traps.
    #[doc(hidden)]
    fn a32_jit_ram_page_host_ptr(&self, _va_page: u64, _write: bool) -> Option<*mut u8> {
        None
    }

    /// Physical backing RAM for cross-thread exclusive monitors and host atomics.
    #[doc(hidden)]
    fn a32_physical_memory(&self) -> Option<std::sync::Arc<vm_memory::GuestMemoryMmap>> {
        None
    }

    /// Translate `addr` for `access` to a physical offset inside [`Self::a32_physical_memory`].
    #[doc(hidden)]
    fn a32_translate_pa(
        &self,
        _addr: u64,
        _access: MemoryAccessKind,
    ) -> Result<Option<u64>, GuestMemoryFault> {
        Ok(None)
    }

    /// Atomic 32-bit compare-and-exchange (used by Linux `__kuser_cmpxchg`).
    #[doc(hidden)]
    fn a32_compare_exchange_u32(
        &self,
        addr: u64,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, GuestMemoryFault> {
        let mut buf = [0u8; 4];
        self.read(addr, &mut buf)?;
        let old = u32::from_le_bytes(buf);
        if old == expected {
            self.write(addr, &desired.to_le_bytes())?;
            Ok(Ok(old))
        } else {
            Ok(Err(old))
        }
    }
}

impl A32AddressSpace for AddressSpace {
    fn available(&self) -> bool {
        AddressSpace::available(self)
    }
    fn read(&self, addr: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryFault> {
        AddressSpace::read(self, addr, bytes)
    }
    fn write(&self, addr: u64, bytes: &[u8]) -> Result<(), GuestMemoryFault> {
        AddressSpace::write(self, addr, bytes)
    }
    fn fetch(&self, addr: u64, bytes: &mut [u8]) -> Result<(), GuestMemoryFault> {
        AddressSpace::fetch(self, addr, bytes)
    }
    fn a32_code_epoch(&self) -> u64 {
        AddressSpace::code_epoch(self)
    }
    fn a32_code_changes_since(&self, epoch: u64) -> (crate::user::mm::CodeChanges, u64) {
        AddressSpace::code_changes_since(self, epoch)
    }
    fn a32_jit_ram_page_host_ptr(&self, va_page: u64, write: bool) -> Option<*mut u8> {
        crate::vm::memory::FlatTranslation::jit_ram_page_host_ptr(self, va_page, write)
    }
    fn a32_physical_memory(&self) -> Option<std::sync::Arc<vm_memory::GuestMemoryMmap>> {
        Some(AddressSpace::physical_memory(self).clone())
    }
    fn a32_translate_pa(
        &self,
        addr: u64,
        access: MemoryAccessKind,
    ) -> Result<Option<u64>, GuestMemoryFault> {
        AddressSpace::translate(self, addr, access).map(Some)
    }
    fn a32_compare_exchange_u32(
        &self,
        addr: u64,
        expected: u32,
        desired: u32,
    ) -> Result<Result<u32, u32>, GuestMemoryFault> {
        AddressSpace::compare_exchange_u32(self, addr, expected, desired)
    }
}

/// The AArch32 core's memory interface over a user address space. The
/// interface reports a failed access by address only, so the translation
/// fault behind it is kept for the adapter to report.
#[derive(Debug)]
pub struct UserA32Memory<M: A32AddressSpace = AddressSpace> {
    space: M,
    fault: Cell<Option<GuestMemoryFault>>,
    exclusive: Option<crate::vm::memory::reservations::Monitor>,
}

impl<M: A32AddressSpace> UserA32Memory<M> {
    /// Creates a memory view of `space`.
    pub fn new(space: M) -> Self {
        let exclusive = space
            .a32_physical_memory()
            .map(|mem| crate::vm::memory::reservations::MemoryDomain::for_memory(&mem).register());
        UserA32Memory {
            space,
            fault: Cell::new(None),
            exclusive,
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
        self.space
            .write(u64::from(addr), data)
            .map_err(|f| self.failed(f))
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
        match monitor.write_exclusive(&phys_mem, pa, &bytes[..usize::from(size)]) {
            Ok(succeeded) => Some(Ok(succeeded)),
            Err(_) => Some(Err(MemoryError::BusError(addr))),
        }
    }

    fn clear_exclusive(&mut self) {
        if let Some(monitor) = &self.exclusive {
            monitor.clear();
        }
    }

    fn atomic_swap_byte(&mut self, addr: u32, value: u8) -> Result<u8, MemoryError> {
        if let Some(phys_mem) = self.space.a32_physical_memory() {
            if let Some(pa) = self
                .space
                .a32_translate_pa(u64::from(addr), MemoryAccessKind::Write)
                .map_err(|f| self.failed(f))?
            {
                use vm_memory::GuestMemory;
                if let Ok(ptr) = phys_mem.get_host_address(vm_memory::GuestAddress(pa)) {
                    let domain =
                        crate::vm::memory::reservations::MemoryDomain::for_memory(&phys_mem);
                    let old = domain.with_coherent_host_write(ptr as usize, 1, || {
                        // SAFETY: translated writable guest-physical byte inside arena.
                        unsafe {
                            crate::vm::memory::atomic_ram::atomic_rmw_le_ptr(
                                ptr,
                                1,
                                crate::vm::memory::atomic_ram::RamAtomicOp::Swap,
                                u64::from(value),
                                std::sync::atomic::Ordering::SeqCst,
                            )
                        }
                    });
                    return Ok(old as u8);
                }
            }
        }
        let old = self.read_byte(addr)?;
        self.write_byte(addr, value)?;
        Ok(old)
    }

    fn atomic_swap_word(&mut self, addr: u32, value: u32) -> Result<u32, MemoryError> {
        if (addr & 3) == 0 {
            if let Some(phys_mem) = self.space.a32_physical_memory() {
                if let Some(pa) = self
                    .space
                    .a32_translate_pa(u64::from(addr), MemoryAccessKind::Write)
                    .map_err(|f| self.failed(f))?
                {
                    use vm_memory::GuestMemory;
                    if let Ok(ptr) = phys_mem.get_host_address(vm_memory::GuestAddress(pa)) {
                        let domain =
                            crate::vm::memory::reservations::MemoryDomain::for_memory(&phys_mem);
                        let old = domain.with_coherent_host_write(ptr as usize, 4, || {
                            // SAFETY: 4-byte aligned translated writable guest-physical word.
                            unsafe {
                                crate::vm::memory::atomic_ram::atomic_rmw_le_ptr(
                                    ptr,
                                    4,
                                    crate::vm::memory::atomic_ram::RamAtomicOp::Swap,
                                    u64::from(value),
                                    std::sync::atomic::Ordering::SeqCst,
                                )
                            }
                        });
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
    /// The instruction budget was spent, or a `WFI`/`WFE` completed.
    Yield,
    /// The core failed in a way no guest program can cause.
    Internal(String),
}

/// The system counter's frequency an arm64 kernel's AArch32 task reads in
/// CNTFRQ: the one the AArch64 model advertises in `CNTFRQ_EL0`.
pub const COUNTER_HZ: u32 = 62_500_000;

/// An AArch32 guest thread's CPU.
pub struct A32UserCpu<M: A32AddressSpace = AddressSpace> {
    cpu: Armv7Cpu,
    configured_isa: Option<crate::config::Aarch32Isa>,
    mem: UserA32Memory<M>,
    monitor: ExclusiveMonitor,
    decoder: Decoder,
    entry: super::execution::Entry,
    code_epoch: u64,
    jit: jit::A32UserJit,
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
        cpu.cp15.sctlr = crate::isa::arm::cp15::Sctlr::from_bits(0);
        // arch_counter_set_user_access: EL0 reads the virtual counter (and
        // CNTFRQ), not the physical one.
        cpu.cp15.cntkctl = crate::isa::arm::aarch32::cp15::CNTKCTL_PL0VCTEN;
        cpu.cp15.cntfrq = COUNTER_HZ;
        let code_epoch = space.a32_code_epoch();
        A32UserCpu {
            cpu,
            configured_isa: None,
            mem: UserA32Memory::new(space.clone()),
            monitor: ExclusiveMonitor::new(),
            decoder: Decoder::new(ExecutionState::Arm),
            entry: super::execution::Entry::new(),
            code_epoch,
            jit: jit::A32UserJit::new(),
        }
    }

    /// Creates a user-mode CPU configured for a specific 32-bit [`crate::config::Aarch32Isa`]
    /// (`ARMv4`, `ARMv4T`, `ARMv5TE`, `ARMv5TEJ`/ARM926EJ-S, `Xscale`, `Iwmmxt2`, `V7A`, etc.).
    pub fn with_isa(space: &M, isa: crate::config::Aarch32Isa) -> Self {
        let mut user = Self::new(space);
        user.configure_isa(isa);
        user
    }

    /// Configure this user-mode CPU for a specific [`crate::config::Aarch32Isa`].
    pub fn configure_isa(&mut self, isa: crate::config::Aarch32Isa) {
        let profile = if isa == crate::config::Aarch32Isa::V5TEJ {
            // Linux user-mode `arm926ej-s` (`qemu-arm -cpu arm926`, Versatile/PB,
            // Integrator/CP) exposes the optional `VFP9-S` VFPv2 D16 coprocessor.
            crate::isa::arm::aarch32::profile::Aarch32CoreProfile::arm926ejs(true)
        } else {
            crate::isa::arm::aarch32::profile::Aarch32CoreProfile::for_isa(isa)
        };
        self.configure_core_profile(profile);
    }

    /// Configure this user-mode CPU with an explicit [`crate::isa::arm::aarch32::profile::Aarch32CoreProfile`].
    pub fn configure_core_profile(
        &mut self,
        profile: crate::isa::arm::aarch32::profile::Aarch32CoreProfile,
    ) {
        let isa = profile.isa;
        self.configured_isa = Some(isa);
        self.cpu.configure_core_profile(profile);
        self.cpu.cp15.sctlr.set_a(false);
        if isa.is_pre_v6() && self.cpu.core_profile().has_xscale_acc0() {
            self.cpu.xscale.cpar = crate::isa::arm::aarch32::xscale::CPAR_CP0
                | crate::isa::arm::aarch32::xscale::CPAR_CP1;
        }
        if self.cpu.core_profile().has_vfp() {
            self.cpu.cp15.cpacr.enable_vfp();
            self.cpu.vfp.fpexc = 1 << 30;
        }
        self.jit.clear_all();
    }

    /// Configured 32-bit ARM ISA revision, if explicitly selected.
    pub fn configured_isa(&self) -> Option<crate::config::Aarch32Isa> {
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
    pub(crate) fn clone_to_space<N: A32AddressSpace>(&self, space: &N) -> A32UserCpu<N> {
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

    /// Restores a validated same-thread exclusive-monitor checkpoint.
    pub fn set_exclusive_monitor(&mut self, monitor: ExclusiveMonitor) {
        self.monitor = monitor;
    }

    /// Executes one instruction without treating an observation boundary as
    /// a thread switch. The monitor survives ordinary instruction boundaries
    /// and is cleared when an architectural event is returned.
    pub fn step_instruction(&mut self) -> Option<A32Exit> {
        match self.entry.enter(&self.mem.space) {
            Ok(true) => self.monitor.clear(),
            Ok(false) => (),
            Err(error) => return Some(A32Exit::Internal(error)),
        }
        let freq = u128::from(self.cpu.cp15.cntfrq);
        self.cpu.cp15.cntpct = (u128::from(super::host_nanos()) * freq / 1_000_000_000) as u64;
        let exit = self.step();
        let exit = self.mem.space.fatal_error().map(A32Exit::Internal).or(exit);
        if exit.is_some() {
            self.monitor.clear();
        }
        exit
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
        if self.mem.space.a32_code_epoch() != self.code_epoch {
            let (changes, now) = self.mem.space.a32_code_changes_since(self.code_epoch);
            self.code_epoch = now;
            match changes {
                crate::user::mm::CodeChanges::None => {}
                crate::user::mm::CodeChanges::All => self.jit.clear_all(),
                crate::user::mm::CodeChanges::Ranges(ranges) => {
                    self.jit.invalidate_ranges(&ranges);
                }
            }
        }
        self.jit.invalidate_fast_tlb();
        // Returning to the thread is an exception return, which takes the
        // PC's bit 0 (T32) or bits 1:0 (A32) as zero
        // (AArch64.ExceptionReturn).
        if !self.cpu.cpsr.j {
            self.cpu.regs[15] &= if self.cpu.cpsr.t { !1 } else { !3 };
        }
        // The system counter advances with host time, CNTFRQ ticks a
        // second (computed in 128 bits so neither factor overflows).
        let freq = u128::from(self.cpu.cp15.cntfrq);
        self.cpu.cp15.cntpct = (u128::from(super::host_nanos()) * freq / 1_000_000_000) as u64;
        let exit = if budget > 1
            && self.jit.is_active()
            && !crate::user::trace::is_enabled()
            && !crate::observability::memtrace::is_active()
        {
            self.run_jit_slice(budget)
        } else {
            (0..budget)
                .find_map(|_| self.step())
                .unwrap_or(A32Exit::Yield)
        };
        // Leaving the guest is an exception entry, which clears the local
        // exclusive monitor.
        self.monitor.clear();
        self.mem.clear_exclusive();
        self.mem
            .space
            .fatal_error()
            .map(A32Exit::Internal)
            .unwrap_or(exit)
    }

    /// Records the A32 or T32 instruction at `pc` for an active trace.
    ///
    /// T32 has 16- and 32-bit encodings; the first halfword's top bits select
    /// the 32-bit form, so the trace does not include the next instruction's
    /// bytes.
    fn trace_instruction(&self, pc: u32, thumb: bool) {
        if !crate::user::trace::is_enabled() {
            return;
        }
        let mut bytes = [0u8; 4];
        let mut fetched = 0;
        let first = if thumb { 2 } else { 4 };
        while fetched < first
            && self
                .mem
                .space
                .fetch(
                    u64::from(pc).wrapping_add(fetched as u64),
                    &mut bytes[fetched..=fetched],
                )
                .is_ok()
        {
            fetched += 1;
        }
        if thumb && fetched == 2 && self.cpu.core_profile().has_thumb2() {
            let half = u16::from_le_bytes([bytes[0], bytes[1]]);
            if half >> 11 >= 0b11101 {
                while fetched < 4
                    && self
                        .mem
                        .space
                        .fetch(
                            u64::from(pc).wrapping_add(fetched as u64),
                            &mut bytes[fetched..=fetched],
                        )
                        .is_ok()
                {
                    fetched += 1;
                }
            }
        }
        crate::user::trace::write_insn(Isa::Arm.name(), u64::from(pc), &bytes[..fetched]);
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

        if !matches!(pc, KUSER_MEMORY_BARRIER | KUSER_CMPXCHG | KUSER_GET_TLS) {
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
                match self
                    .mem
                    .space
                    .a32_compare_exchange_u32(u64::from(ptr), oldval, newval)
                {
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
        let pc = self.cpu.regs[15];
        if !self.cpu.cpsr.j && (0xFFFF_0F60..0xFFFF_1000).contains(&pc) {
            if let Some(res) = self.try_linux_kuser_helper(pc) {
                return res;
            }
        }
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
            use crate::isa::arm::aarch32::jazelle::JazelleStepResult;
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
                JazelleStepResult::DataFault { addr, write, err } => {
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
        let profile = self.cpu.core_profile();
        let mut bytes = [0u8; 4];
        let (len, insn) = if thumb {
            if !profile.has_thumb1() {
                return Some(self.undefined(pc, 0, true, "Thumb not supported on ARMv4".into()));
            }
            if let Err(e) = self.fetch(pc, pc, &mut bytes[..2]) {
                return Some(e);
            }
            let hw1 = u16::from_le_bytes([bytes[0], bytes[1]]);
            if profile.has_thumb2() && ThumbDecoder::is_32bit_instruction(hw1) {
                if let Err(e) = self.fetch(pc, pc.wrapping_add(2), &mut bytes[2..]) {
                    return Some(e);
                }
                let hw2 = u16::from_le_bytes([bytes[2], bytes[3]]);
                (4, (u32::from(hw1) << 16) | u32::from(hw2))
            } else {
                (2, u32::from(hw1))
            }
        } else {
            if let Err(e) = self.fetch(pc, pc, &mut bytes) {
                return Some(e);
            }
            (4, u32::from_le_bytes(bytes))
        };
        self.decoder.set_state(if thumb {
            ExecutionState::Thumb
        } else {
            ExecutionState::Arm
        });
        let decode_res = self
            .decoder
            .decode_for_isa(&bytes[..len as usize], profile.isa);
        let decoded = match decode_res {
            Ok(d) => d,
            Err(e) => return Some(self.undefined(pc, insn, thumb, format!("decode: {e:?}"))),
        };
        let swp_forbidden = self
            .configured_isa
            .is_none_or(|isa| isa == crate::config::Aarch32Isa::V8A32);
        if swp_forbidden && decoded.mnemonic == Mnemonic::SWP {
            return Some(self.undefined(pc, insn, thumb, "SWP is not in ARMv8".into()));
        }
        if is_setend(insn, thumb, len) {
            return Some(self.undefined(pc, insn, thumb, "no mixed-endian EL0".into()));
        }

        let in_it = thumb && self.cpu.cpsr.in_it_block();
        self.mem.fault.set(None);
        let mut exec = Executor::new(&mut self.cpu, &mut self.mem);
        exec.exclusive_monitor = std::mem::take(&mut self.monitor);
        let result = exec.execute(&decoded);
        self.monitor = std::mem::take(&mut exec.exclusive_monitor);

        let next = |cpu: &mut Armv7Cpu| {
            cpu.regs[15] = pc.wrapping_add(len);
            if in_it {
                cpu.cpsr.advance_it_state();
            }
        };
        match result {
            ExecResult::Continue => {
                next(&mut self.cpu);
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

/// `SETEND` (A32 `1111 0001 0000 0001 0000 00E0 0000 0000`, T16
/// `1011 0110 010E 0000`).
pub(super) fn is_setend(insn: u32, thumb: bool, len: u32) -> bool {
    match (thumb, len) {
        (false, _) => insn & 0xFFFF_FDFF == 0xF101_0000,
        (true, 2) => insn & 0xFFF7 == 0xB650,
        (true, _) => false,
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
