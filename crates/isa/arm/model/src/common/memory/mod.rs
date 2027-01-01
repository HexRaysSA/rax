//! Production-grade ARM memory subsystem.
//!
//! This module provides a comprehensive memory model for ARM emulation including:
//! - Memory Protection Unit (MPU) for Cortex-M/R
//! - Memory-Mapped I/O (MMIO) support
//! - Exclusive monitor for LDREX/STREX
//! - Memory attributes and cacheability
//! - Alignment checking
//! - Endianness handling

pub mod mpu;
mod page_aligned;
pub mod regions;
mod tags;

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::sync::Arc;

use rax_core::sync::VcpuKick;
use rax_memory::reservations::OpenedGranule;

use crate::common::cpu::{AccessType, ArmError, MemoryFaultInfo, MemoryFaultType};

pub use mpu::{Mpu, MpuRegion, MpuRegionAttr, MpuType};
use page_aligned::PageAlignedBytes;
pub use regions::{AccessPermission, MemoryAttributes, MemoryRegion, MemoryRegionType};
pub use tags::TagPage;

/// Memory access result.
pub type MemResult<T> = Result<T, MemoryError>;

/// Memory error types.
#[derive(Clone, Debug)]
pub enum MemoryError {
    /// Address is outside valid memory.
    OutOfBounds { addr: u64, size: usize },
    /// Sparse physical backing with an explicit access direction.
    Unmapped {
        addr: u64,
        size: usize,
        access: AccessType,
    },
    /// Alignment error.
    Alignment { addr: u64, required: usize },
    /// Permission denied.
    Permission {
        addr: u64,
        access: AccessType,
        reason: String,
    },
    /// MPU fault.
    MpuFault { addr: u64, access: AccessType },
    /// Bus error (external abort).
    BusError { addr: u64 },
    /// Device memory access error.
    DeviceError { addr: u64, message: String },
    /// Exclusive monitor failure.
    ExclusiveFailed { addr: u64 },
}

impl std::fmt::Display for MemoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemoryError::Unmapped { addr, size, access } => {
                write!(f, "unmapped {access:?} at {addr:#x}, size {size}")
            }
            MemoryError::OutOfBounds { addr, size } => {
                write!(
                    f,
                    "memory access out of bounds at 0x{:x} (size {})",
                    addr, size
                )
            }
            MemoryError::Alignment { addr, required } => {
                write!(
                    f,
                    "unaligned access at 0x{:x} (required {} byte alignment)",
                    addr, required
                )
            }
            MemoryError::Permission {
                addr,
                access,
                reason,
            } => {
                write!(
                    f,
                    "permission denied for {:?} at 0x{:x}: {}",
                    access, addr, reason
                )
            }
            MemoryError::MpuFault { addr, access } => {
                write!(f, "MPU fault for {:?} at 0x{:x}", access, addr)
            }
            MemoryError::BusError { addr } => {
                write!(f, "bus error at 0x{:x}", addr)
            }
            MemoryError::DeviceError { addr, message } => {
                write!(f, "device error at 0x{:x}: {}", addr, message)
            }
            MemoryError::ExclusiveFailed { addr } => {
                write!(f, "exclusive access failed at 0x{:x}", addr)
            }
        }
    }
}

impl std::error::Error for MemoryError {}

impl From<MemoryError> for ArmError {
    fn from(e: MemoryError) -> Self {
        let (addr, access, fault_type) = match &e {
            MemoryError::Unmapped { addr, access, .. } => {
                (*addr, *access, MemoryFaultType::Translation)
            }
            MemoryError::OutOfBounds { addr, .. } => {
                (*addr, AccessType::Read, MemoryFaultType::Translation)
            }
            MemoryError::Alignment { addr, .. } => {
                (*addr, AccessType::Read, MemoryFaultType::Alignment)
            }
            MemoryError::Permission { addr, access, .. } => {
                (*addr, *access, MemoryFaultType::Permission)
            }
            MemoryError::MpuFault { addr, access } => (*addr, *access, MemoryFaultType::Permission),
            MemoryError::BusError { addr } => (*addr, AccessType::Read, MemoryFaultType::External),
            MemoryError::DeviceError { addr, .. } => {
                (*addr, AccessType::Read, MemoryFaultType::External)
            }
            MemoryError::ExclusiveFailed { addr } => (
                *addr,
                AccessType::Atomic,
                MemoryFaultType::UnsupportedAtomic,
            ),
        };
        ArmError::MemoryError(MemoryFaultInfo {
            address: addr,
            access,
            fault_type,
            stage2: false,
        })
    }
}

/// MMIO handler trait for memory-mapped peripherals.
pub trait MmioHandler: Send + Sync + Debug {
    /// Read from the peripheral.
    fn read(&mut self, offset: u64, size: usize) -> MemResult<u64>;

    /// Write to the peripheral.
    fn write(&mut self, offset: u64, size: usize, value: u64) -> MemResult<()>;

    /// Get the name of this handler (for debugging).
    fn name(&self) -> &str;
}

/// Registered MMIO region.
#[derive(Debug)]
struct MmioRegion {
    base: u64,
    size: u64,
    handler: Box<dyn MmioHandler>,
}

/// Exclusive monitor state for LDREX/STREX.
#[derive(Clone, Debug, Default)]
pub struct ExclusiveMonitor {
    /// Currently monitored address (None if not monitoring).
    address: Option<u64>,
    /// Size of monitored region.
    size: u8,
    /// Process ID / context for multiprocessor support.
    context_id: u32,
}

impl ExclusiveMonitor {
    /// Create a new exclusive monitor.
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark an address as exclusively accessed.
    pub fn mark_exclusive(&mut self, addr: u64, size: u8, context_id: u32) {
        self.address = Some(addr & !((size as u64) - 1)); // Align to size
        self.size = size;
        self.context_id = context_id;
    }

    /// Check and clear exclusive access.
    /// Returns true if the address was exclusively held by this context.
    pub fn check_and_clear(&mut self, addr: u64, size: u8, context_id: u32) -> bool {
        let aligned_addr = addr & !((size as u64) - 1);
        if self.address == Some(aligned_addr) && self.size == size && self.context_id == context_id
        {
            self.clear();
            true
        } else {
            self.clear();
            false
        }
    }

    /// Clear the exclusive monitor.
    pub fn clear(&mut self) {
        self.address = None;
    }

    /// Check if an address is being monitored.
    pub fn is_exclusive(&self, addr: u64, size: u8) -> bool {
        let aligned_addr = addr & !((size as u64) - 1);
        self.address == Some(aligned_addr) && self.size == size
    }

    /// Whether the monitored address is in the 4 KiB page at `page`.
    fn is_in_page(&self, page: u64) -> bool {
        self.address.is_some_and(|address| address & !0xFFF == page)
    }
}

/// Memory barrier types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarrierKind {
    /// Full system barrier (all memory, all observers)
    FullSystem,
    /// Outer shareable barrier
    OuterShareable,
    /// Inner shareable barrier
    InnerShareable,
    /// Non-shareable barrier
    NonShareable,
    /// Load barrier (DMB LD)
    Load,
    /// Store barrier (DMB ST)
    Store,
}

/// Production-grade ARM memory interface.
pub trait ArmMemory: Send + Sync + Debug {
    /// Whether a device answers somewhere in the 4 KiB page at this physical
    /// address, so that a load does not have to return what was stored.
    fn has_device_in_page(&self, _page: u64) -> bool {
        false
    }

    /// Whether [`Self::read`] and [`Self::write`] transfer the 16 bytes at `_addr`,
    /// a multiple of 16, at once, as `FEAT_LSE2` demands of memory that several
    /// CPUs share. A device gets an access for each register of a pair.
    fn has_single_quadword(&self, _addr: u64) -> bool {
        false
    }

    /// Whether the memory may hold allocation tags. If it returns `false`, native
    /// code performs the tag loads and stores of AArch64 without calling
    /// [`Self::allocation_tag`] and [`Self::set_allocation_tag`].
    fn has_allocation_tags(&self) -> bool {
        true
    }

    /// The allocation tag of the granule of 16 bytes at the physical address
    /// `address`. Untagged backends read zero and discard tag stores.
    fn allocation_tag(&self, _address: u64) -> Result<u8, ArmError> {
        Ok(0)
    }

    fn set_allocation_tag(&mut self, _address: u64, _tag: u8) -> Result<(), ArmError> {
        Ok(())
    }

    /// Called before the data accesses of AArch64, a vector register being one or
    /// two of them. `address` is the original logical address with its tag, and
    /// `physical` the one of the same bytes in memory. The access is permitted. An
    /// atomic access reports a wrong tag as that of its read. Accesses with a
    /// constant offset from SP or the PC and instructions that store tags do not
    /// call it.
    ///
    /// The CPU caches the host pointers that [`Self::jit_ram_page_host_ptr`]
    /// returns and accesses such a page without this call. If a page of a memory
    /// that compares tags has a host pointer, [`Self::jit_tag_page`] tells the CPU to
    /// compare them.
    fn check_tags(
        &self,
        _address: u64,
        _physical: u64,
        _bytes: usize,
        _write: bool,
    ) -> Result<(), ArmError> {
        Ok(())
    }

    /// The allocation tags of the page at the physical address `page`, for native
    /// code that loads, stores and compares them like [`Self::allocation_tag`],
    /// [`Self::set_allocation_tag`] and [`Self::check_tags`]. The CPU keeps them as
    /// long as the host pointer from [`Self::jit_ram_page_host_ptr`]. With `None`, it
    /// calls these functions, and accesses to the data in the page need no tag if it
    /// has a host pointer.
    #[doc(hidden)]
    fn jit_tag_page(&self, _page: u64) -> Option<TagPage> {
        None
    }

    /// Signal event latches on the other PEs in this memory's platform. The CPU
    /// sets its own latch after this succeeds. A single-PE embedding needs no
    /// additional action; failure must precede all platform event effects.
    fn send_event(&self) -> Result<(), ArmError> {
        Ok(())
    }

    // =========================================================================
    // Basic Access
    // =========================================================================

    /// Read bytes from memory.
    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()>;

    /// Write bytes to memory.
    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()>;

    // =========================================================================
    // Typed Access with Alignment
    // =========================================================================

    /// Read an 8-bit value.
    fn read_u8(&self, addr: u64) -> MemResult<u8> {
        let mut buf = [0u8; 1];
        self.read(addr, &mut buf)?;
        Ok(buf[0])
    }

    /// Read a 16-bit value (with alignment check).
    fn read_u16(&self, addr: u64) -> MemResult<u16> {
        if self.requires_alignment() && (addr & 1) != 0 {
            return Err(MemoryError::Alignment { addr, required: 2 });
        }
        let mut buf = [0u8; 2];
        self.read(addr, &mut buf)?;
        Ok(if self.is_big_endian() {
            u16::from_be_bytes(buf)
        } else {
            u16::from_le_bytes(buf)
        })
    }

    /// Read a 32-bit value (with alignment check).
    fn read_u32(&self, addr: u64) -> MemResult<u32> {
        if self.requires_alignment() && (addr & 3) != 0 {
            return Err(MemoryError::Alignment { addr, required: 4 });
        }
        let mut buf = [0u8; 4];
        self.read(addr, &mut buf)?;
        Ok(if self.is_big_endian() {
            u32::from_be_bytes(buf)
        } else {
            u32::from_le_bytes(buf)
        })
    }

    /// Read a 64-bit value (with alignment check).
    fn read_u64(&self, addr: u64) -> MemResult<u64> {
        if self.requires_alignment() && (addr & 7) != 0 {
            return Err(MemoryError::Alignment { addr, required: 8 });
        }
        let mut buf = [0u8; 8];
        self.read(addr, &mut buf)?;
        Ok(if self.is_big_endian() {
            u64::from_be_bytes(buf)
        } else {
            u64::from_le_bytes(buf)
        })
    }

    /// Write an 8-bit value.
    fn write_u8(&mut self, addr: u64, value: u8) -> MemResult<()> {
        self.write(addr, &[value])
    }

    /// Write a 16-bit value (with alignment check).
    fn write_u16(&mut self, addr: u64, value: u16) -> MemResult<()> {
        if self.requires_alignment() && (addr & 1) != 0 {
            return Err(MemoryError::Alignment { addr, required: 2 });
        }
        let buf = if self.is_big_endian() {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        self.write(addr, &buf)
    }

    /// Write a 32-bit value (with alignment check).
    fn write_u32(&mut self, addr: u64, value: u32) -> MemResult<()> {
        if self.requires_alignment() && (addr & 3) != 0 {
            return Err(MemoryError::Alignment { addr, required: 4 });
        }
        let buf = if self.is_big_endian() {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        self.write(addr, &buf)
    }

    /// Write a 64-bit value (with alignment check).
    fn write_u64(&mut self, addr: u64, value: u64) -> MemResult<()> {
        if self.requires_alignment() && (addr & 7) != 0 {
            return Err(MemoryError::Alignment { addr, required: 8 });
        }
        let buf = if self.is_big_endian() {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        self.write(addr, &buf)
    }

    // =========================================================================
    // Exclusive Access (LDREX/STREX, LDXR/STXR)
    // =========================================================================

    /// Read with exclusive access.
    fn read_exclusive(&mut self, addr: u64, size: usize) -> MemResult<Vec<u8>> {
        let mut buf = vec![0u8; size];
        self.read(addr, &mut buf)?;
        self.mark_exclusive(addr, size as u8);
        Ok(buf)
    }

    /// Write with exclusive access check.
    /// Returns true if the write succeeded (exclusive was held).
    fn write_exclusive(&mut self, addr: u64, data: &[u8]) -> MemResult<bool> {
        if self.check_exclusive(addr, data.len() as u8) {
            self.write(addr, data)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Mark an address as exclusive.
    fn mark_exclusive(&mut self, addr: u64, size: u8);

    /// Check if exclusive access is held and clear it.
    fn check_exclusive(&mut self, addr: u64, size: u8) -> bool;

    /// Clear all exclusive monitors.
    fn clear_exclusive(&mut self);

    /// Whether CPUs that the owner of this memory does not know can store to it
    /// while the owner executes, such as the other threads of a process. Every
    /// load-exclusive then has to reach [`Self::read_exclusive`], because only
    /// the monitor behind it sees those stores.
    #[doc(hidden)]
    fn has_unknown_writers(&self) -> bool {
        false
    }

    /// Whether such a CPU exists now. Only the owner of this memory can create
    /// one while there is none, and not while it executes native code.
    #[doc(hidden)]
    fn has_concurrent_writers(&self) -> bool {
        false
    }

    /// Whether an exclusive monitor of any CPU may have a reservation in the 4 KiB
    /// page at the physical address `page`.
    #[doc(hidden)]
    fn has_page_reservation(&self, _page: u64) -> bool {
        true
    }

    /// Provide host pointers for stores to the 4 KiB page at the physical address
    /// `page` again, if the memory refuses them only because of a reservation
    /// that no longer exists.
    #[doc(hidden)]
    fn readmit_direct_stores(&mut self, _page: u64) {}

    /// Open the granule at `addr` for exclusive accesses of native code, see
    /// [`Monitor::open_granule`]. The host has to be able to store to its page. A CPU
    /// only asks for this while no other one stores there without the monitor.
    ///
    /// [`Monitor::open_granule`]: rax_memory::reservations::Monitor::open_granule
    #[doc(hidden)]
    fn open_granule(&mut self, _addr: u64) -> Option<OpenedGranule> {
        None
    }

    /// Mark the `size` bytes at `addr` as exclusive for a load of native code that has
    /// found their granule open with `version`. Returns false if anything has been stored
    /// to the granule since then.
    #[doc(hidden)]
    fn adopt_open_granule(&mut self, _addr: u64, _size: u8, _version: u64) -> bool {
        false
    }

    // =========================================================================
    // Instruction Fetch
    // =========================================================================

    /// Fetch instructions from memory.
    /// This may have different permissions than data access.
    fn fetch(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.read(addr, buf)
    }

    /// Snapshot executable RAM without device or observation side effects.
    /// A caller must first check the guest instruction translation and keep
    /// the request within the translated page. Custom memory opts in.
    #[doc(hidden)]
    fn jit_ram_snapshot(&self, _address: u64, _bytes: &mut [u8]) -> bool {
        false
    }

    /// Return a raw host pointer to the base of the 4 KiB plain-RAM page
    /// starting at `phys_page` (`phys_page & 0xFFF == 0`), ONLY if the entire
    /// 4 KiB page is contiguous host RAM with no MMIO overlap, no access
    /// recording, no COW/copy-tracking (for `write == true`), and no side
    /// effects. Accesses through the pointer skip [`Self::check_tags`], so a
    /// memory with tag checks returns `None` or a [`Self::jit_tag_page`] that
    /// is checked. Returns `None` by default (fail-closed).
    ///
    /// The host page should start at a multiple of 4096 as well. Native data
    /// accesses do not use other ones, because instructions like `DC ZVA` align
    /// the host address that they get.
    #[doc(hidden)]
    fn jit_ram_page_host_ptr(&self, _phys_page: u64, _write: bool) -> Option<*mut u8> {
        None
    }

    /// As [`Self::jit_ram_page_host_ptr`] for the instructions in the page. A
    /// memory with permissions of its own has to permit fetches there.
    #[doc(hidden)]
    fn jit_code_page_host_ptr(&self, phys_page: u64) -> Option<*mut u8> {
        self.jit_ram_page_host_ptr(phys_page, false)
    }

    /// Whether an access to the `len` bytes at `addr` succeeds, for memory
    /// without devices or other side effects. Native code can then access the
    /// bytes through [`Self::read`] and [`Self::write`] even if they have no
    /// host pointer. `None` limits it to pages with one.
    #[doc(hidden)]
    fn jit_admits_access(&self, _addr: u64, _len: usize, _write: bool) -> Option<bool> {
        None
    }

    /// The CPU starts using host pointers from [`Self::jit_ram_page_host_ptr`]
    /// for stores. Returns whether the ones from earlier are invalid.
    ///
    /// A memory that other CPUs use at the same time hands out store pointers
    /// only until [`Self::end_direct_stores`]. When it needs them back, it
    /// raises `kick_bits::STORES` in `kick` and waits for
    /// [`Self::take_store_revocation`].
    #[doc(hidden)]
    fn begin_direct_stores(&mut self, _kick: &Arc<VcpuKick>) -> bool {
        false
    }

    /// The CPU uses no store pointers until the next
    /// [`Self::begin_direct_stores`].
    #[doc(hidden)]
    fn end_direct_stores(&mut self) {}

    /// Whether all store pointers handed out earlier became invalid since the
    /// last call. The caller does not use them again.
    #[doc(hidden)]
    fn take_store_revocation(&mut self) -> bool {
        false
    }

    /// Fetch a 16-bit instruction (Thumb).
    fn fetch_u16(&self, addr: u64) -> MemResult<u16> {
        let mut buf = [0u8; 2];
        self.fetch(addr, &mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    /// Fetch a 32-bit instruction (ARM/Thumb-2).
    fn fetch_u32(&self, addr: u64) -> MemResult<u32> {
        let mut buf = [0u8; 4];
        self.fetch(addr, &mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    // =========================================================================
    // Memory Attributes
    // =========================================================================

    /// Get memory attributes for an address.
    fn attributes(&self, addr: u64) -> MemoryAttributes {
        let _ = addr;
        MemoryAttributes::default()
    }

    /// Check if memory requires alignment.
    fn requires_alignment(&self) -> bool {
        true
    }

    /// Check if memory is big endian.
    fn is_big_endian(&self) -> bool {
        false
    }

    // =========================================================================
    // Barriers
    // =========================================================================

    /// Execute a data memory barrier.
    fn data_barrier(&mut self, _kind: BarrierKind) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    /// Execute an instruction synchronization barrier.
    fn instruction_barrier(&mut self) {
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    // =========================================================================
    // Atomic Memory Operations (LSE / Ordered Load-Store / PTE Walks)
    // =========================================================================

    /// Ordered atomic load of `width` bytes (`1 | 2 | 4 | 8`).
    /// Backends backed by shared RAM override this with native host atomics.
    fn atomic_load_le(
        &self,
        addr: u64,
        width: usize,
        order: std::sync::atomic::Ordering,
    ) -> MemResult<u64> {
        let mut buf = [0u8; 8];
        self.read(addr, &mut buf[..width])?;
        if matches!(
            order,
            std::sync::atomic::Ordering::Acquire | std::sync::atomic::Ordering::SeqCst
        ) {
            std::sync::atomic::fence(order);
        }
        Ok(u64::from_le_bytes(buf))
    }

    /// Ordered atomic store of `width` bytes (`1 | 2 | 4 | 8`).
    fn atomic_store_le(
        &mut self,
        addr: u64,
        width: usize,
        value: u64,
        order: std::sync::atomic::Ordering,
    ) -> MemResult<()> {
        if matches!(
            order,
            std::sync::atomic::Ordering::Release | std::sync::atomic::Ordering::SeqCst
        ) {
            std::sync::atomic::fence(order);
        }
        let bytes = value.to_le_bytes();
        self.write(addr, &bytes[..width])?;
        if order == std::sync::atomic::Ordering::SeqCst {
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }
        Ok(())
    }

    /// Ordered atomic RMW (`LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/`LDSMIN`/
    /// `LDUMAX`/`LDUMIN`/`SWP`). Returns the previous value.
    fn atomic_rmw_le(
        &mut self,
        addr: u64,
        width: usize,
        op: rax_memory::atomic_ram::RamAtomicOp,
        operand: u64,
        order: std::sync::atomic::Ordering,
    ) -> MemResult<u64> {
        let mut buf = [0u8; 8];
        self.read(addr, &mut buf[..width])?;
        let old = u64::from_le_bytes(buf);
        let new = op.apply(old, operand, width);
        if matches!(
            order,
            std::sync::atomic::Ordering::Release
                | std::sync::atomic::Ordering::AcqRel
                | std::sync::atomic::Ordering::SeqCst
        ) {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        self.write(addr, &new.to_le_bytes()[..width])?;
        if matches!(
            order,
            std::sync::atomic::Ordering::Acquire
                | std::sync::atomic::Ordering::AcqRel
                | std::sync::atomic::Ordering::SeqCst
        ) {
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }
        Ok(old)
    }

    /// Ordered atomic compare-and-swap (`CAS`/`CASA`/`CASL`/`CASAL`).
    /// Returns `(old_value, succeeded)`.
    fn atomic_cas_le(
        &mut self,
        addr: u64,
        width: usize,
        expected: u64,
        replacement: u64,
        order: std::sync::atomic::Ordering,
    ) -> MemResult<(u64, bool)> {
        let mut buf = [0u8; 8];
        self.read(addr, &mut buf[..width])?;
        let mask = if width == 8 {
            u64::MAX
        } else {
            (1u64 << (width * 8)) - 1
        };
        let old = u64::from_le_bytes(buf) & mask;
        let ok = old == (expected & mask);
        if ok {
            self.write(addr, &replacement.to_le_bytes()[..width])?;
        }
        if order != std::sync::atomic::Ordering::Relaxed {
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }
        Ok((old, ok))
    }

    /// Ordered atomic pair compare-and-swap (`CASP*`: 64-bit for 32-bit pair,
    /// 128-bit for 64-bit pair). Returns `((old_lo, old_hi), succeeded)`.
    fn atomic_cas_pair_le(
        &mut self,
        addr: u64,
        elsize: usize,
        expected: (u64, u64),
        replacement: (u64, u64),
        order: std::sync::atomic::Ordering,
    ) -> MemResult<((u64, u64), bool)> {
        let mut buf = [0u8; 16];
        let total = elsize * 2;
        self.read(addr, &mut buf[..total])?;
        let (old_lo, old_hi) = if elsize == 4 {
            (
                u64::from(u32::from_le_bytes(buf[0..4].try_into().unwrap())),
                u64::from(u32::from_le_bytes(buf[4..8].try_into().unwrap())),
            )
        } else {
            (
                u64::from_le_bytes(buf[0..8].try_into().unwrap()),
                u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            )
        };
        let exp = if elsize == 4 {
            (expected.0 & 0xFFFF_FFFF, expected.1 & 0xFFFF_FFFF)
        } else {
            expected
        };
        let ok = (old_lo, old_hi) == exp;
        if ok {
            if elsize == 4 {
                buf[0..4].copy_from_slice(&(replacement.0 as u32).to_le_bytes());
                buf[4..8].copy_from_slice(&(replacement.1 as u32).to_le_bytes());
            } else {
                buf[0..8].copy_from_slice(&replacement.0.to_le_bytes());
                buf[8..16].copy_from_slice(&replacement.1.to_le_bytes());
            }
            self.write(addr, &buf[..total])?;
        }
        if order != std::sync::atomic::Ordering::Relaxed {
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }
        Ok(((old_lo, old_hi), ok))
    }

    // =========================================================================
    // MMIO
    // =========================================================================

    /// Register an MMIO handler.
    fn register_mmio(&mut self, base: u64, size: u64, handler: Box<dyn MmioHandler>);

    /// Unregister an MMIO handler.
    fn unregister_mmio(&mut self, base: u64);

    // =========================================================================
    // MPU
    // =========================================================================

    /// Get MPU reference (if available).
    fn mpu(&self) -> Option<&Mpu> {
        None
    }

    /// Get mutable MPU reference (if available).
    fn mpu_mut(&mut self) -> Option<&mut Mpu> {
        None
    }

    /// Check MPU permissions for an access.
    fn check_mpu(&self, addr: u64, size: usize, access: AccessType) -> MemResult<()> {
        let _ = (addr, size, access);
        Ok(()) // Default: no MPU
    }
}

/// Standard memory implementation for ARM emulation.
#[derive(Debug)]
pub struct StandardMemory {
    /// RAM regions.
    ram: BTreeMap<u64, PageAlignedBytes>,
    /// MMIO regions.
    mmio: Vec<MmioRegion>,
    /// Exclusive monitor.
    exclusive: ExclusiveMonitor,
    /// MPU (optional).
    mpu: Option<Mpu>,
    /// Require alignment for accesses.
    require_alignment: bool,
    /// Big endian mode.
    big_endian: bool,
    /// MPU enabled.
    mpu_enabled: bool,
    /// Privileged mode (for MPU checks).
    privileged: bool,
}

impl StandardMemory {
    /// Create a new standard memory with no regions.
    pub fn new() -> Self {
        Self {
            ram: BTreeMap::new(),
            mmio: Vec::new(),
            exclusive: ExclusiveMonitor::new(),
            mpu: None,
            require_alignment: true,
            big_endian: false,
            mpu_enabled: false,
            privileged: true,
        }
    }

    /// Create memory with a single RAM region.
    pub fn with_ram(base: u64, size: usize) -> Self {
        let mut mem = Self::new();
        mem.add_ram(base, size);
        mem
    }

    /// Add a RAM region.
    pub fn add_ram(&mut self, base: u64, size: usize) {
        self.ram.insert(base, PageAlignedBytes::zeroed(size));
    }

    /// Add RAM with initial contents.
    pub fn add_ram_with_data(&mut self, base: u64, data: Vec<u8>) {
        self.ram.insert(base, data.into());
    }

    /// Initialize MPU.
    pub fn init_mpu(&mut self, mpu_type: MpuType) {
        self.mpu = Some(Mpu::new(mpu_type));
    }

    /// Enable/disable MPU.
    pub fn set_mpu_enabled(&mut self, enabled: bool) {
        self.mpu_enabled = enabled;
    }

    /// Set privileged mode for MPU checks.
    pub fn set_privileged(&mut self, privileged: bool) {
        self.privileged = privileged;
    }

    /// Set alignment requirement.
    pub fn set_require_alignment(&mut self, require: bool) {
        self.require_alignment = require;
    }

    /// Set endianness.
    pub fn set_big_endian(&mut self, big_endian: bool) {
        self.big_endian = big_endian;
    }

    /// Find RAM region containing address.
    fn find_ram(&self, addr: u64) -> Option<(&u64, &[u8])> {
        self.ram
            .range(..=addr)
            .next_back()
            .and_then(|(base, data)| {
                if addr >= *base && addr < base + data.len() as u64 {
                    Some((base, &**data))
                } else {
                    None
                }
            })
    }

    /// Find mutable RAM region containing address.
    fn find_ram_mut(&mut self, addr: u64) -> Option<(u64, &mut [u8])> {
        let base = self
            .ram
            .range(..=addr)
            .next_back()
            .and_then(|(base, data)| {
                if addr >= *base && addr < base + data.len() as u64 {
                    Some(*base)
                } else {
                    None
                }
            })?;
        self.ram.get_mut(&base).map(|data| (base, &mut **data))
    }

    /// Find MMIO handler for address.
    fn find_mmio(&self, addr: u64) -> Option<usize> {
        self.mmio
            .iter()
            .position(|r| addr >= r.base && addr < r.base + r.size)
    }

    /// The `size` bytes at `addr` if every access to them only reads or writes
    /// this RAM: one region holds them all, no device or other region overlaps
    /// them, and the MPU is off.
    fn plain_ram(&self, addr: u64, size: usize) -> Option<&[u8]> {
        if self.mpu_enabled && self.mpu.is_some() {
            return None;
        }
        let end = addr.checked_add(size as u64)?;
        let (base, data) = self.find_ram(addr)?;
        let overlaps_region = self
            .ram
            .range(addr..end)
            .any(|(other_base, _)| other_base != base);
        let overlaps_device = self
            .mmio
            .iter()
            .any(|region| region.base < end && addr < region.base.saturating_add(region.size));
        if overlaps_region || overlaps_device {
            return None;
        }
        let offset = (addr - base) as usize;
        data.get(offset..)?.get(..size)
    }

    /// Perform MPU check if enabled.
    fn do_mpu_check(&self, addr: u64, size: usize, access: AccessType) -> MemResult<()> {
        if !self.mpu_enabled {
            return Ok(());
        }

        if let Some(mpu) = &self.mpu {
            mpu.check_access(addr as u32, size as u32, access, self.privileged)?;
        }

        Ok(())
    }
}

impl Default for StandardMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl ArmMemory for StandardMemory {
    fn has_allocation_tags(&self) -> bool {
        false
    }

    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        // MPU check
        self.do_mpu_check(addr, buf.len(), AccessType::Read)?;

        // Try RAM first
        if let Some((base, data)) = self.find_ram(addr) {
            let offset = (addr - base) as usize;
            if offset + buf.len() <= data.len() {
                buf.copy_from_slice(&data[offset..offset + buf.len()]);
                return Ok(());
            }
        }

        // Check if it's an MMIO region - need mutable access for handlers
        // For read-only trait method, we can't call MMIO handlers
        // Return bus error for unmapped addresses
        Err(MemoryError::OutOfBounds {
            addr,
            size: buf.len(),
        })
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        // MPU check
        self.do_mpu_check(addr, data.len(), AccessType::Write)?;

        // Try RAM first
        if let Some((base, ram_data)) = self.find_ram_mut(addr) {
            let offset = (addr - base) as usize;
            if offset + data.len() <= ram_data.len() {
                ram_data[offset..offset + data.len()].copy_from_slice(data);
                return Ok(());
            }
        }

        // Try MMIO
        if let Some(idx) = self.find_mmio(addr) {
            let region = &mut self.mmio[idx];
            let offset = addr - region.base;
            // Write each byte
            for (i, &byte) in data.iter().enumerate() {
                region.handler.write(offset + i as u64, 1, byte as u64)?;
            }
            return Ok(());
        }

        Err(MemoryError::OutOfBounds {
            addr,
            size: data.len(),
        })
    }

    fn mark_exclusive(&mut self, addr: u64, size: u8) {
        self.exclusive.mark_exclusive(addr, size, 0);
    }

    fn check_exclusive(&mut self, addr: u64, size: u8) -> bool {
        self.exclusive.check_and_clear(addr, size, 0)
    }

    fn clear_exclusive(&mut self) {
        self.exclusive.clear();
    }

    fn requires_alignment(&self) -> bool {
        self.require_alignment
    }

    fn is_big_endian(&self) -> bool {
        self.big_endian
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        let Some(source) = self.plain_ram(address, bytes.len()) else {
            return false;
        };
        bytes.copy_from_slice(source);
        true
    }

    fn jit_ram_page_host_ptr(&self, phys_page: u64, _write: bool) -> Option<*mut u8> {
        // Native code accesses the page in the byte order of the host.
        if phys_page & 0xFFF != 0 || self.big_endian {
            return None;
        }
        self.plain_ram(phys_page, 4096)
            .map(|page| page.as_ptr().cast_mut())
    }

    fn register_mmio(&mut self, base: u64, size: u64, handler: Box<dyn MmioHandler>) {
        // Remove any existing handler at this base
        self.mmio.retain(|r| r.base != base);
        self.mmio.push(MmioRegion {
            base,
            size,
            handler,
        });
    }

    fn unregister_mmio(&mut self, base: u64) {
        self.mmio.retain(|r| r.base != base);
    }

    fn mpu(&self) -> Option<&Mpu> {
        self.mpu.as_ref()
    }

    fn mpu_mut(&mut self) -> Option<&mut Mpu> {
        self.mpu.as_mut()
    }

    fn check_mpu(&self, addr: u64, size: usize, access: AccessType) -> MemResult<()> {
        self.do_mpu_check(addr, size, access)
    }
}

/// Simple flat memory for testing (no MPU, no MMIO).
#[derive(Debug)]
pub struct FlatMemory {
    data: PageAlignedBytes,
    base: u64,
    exclusive: ExclusiveMonitor,
}

impl FlatMemory {
    /// Create flat memory with given size at base address.
    pub fn new(base: u64, size: usize) -> Self {
        Self {
            data: PageAlignedBytes::zeroed(size),
            base,
            exclusive: ExclusiveMonitor::new(),
        }
    }

    /// Create flat memory with initial data.
    pub fn with_data(base: u64, data: Vec<u8>) -> Self {
        Self {
            data: data.into(),
            base,
            exclusive: ExclusiveMonitor::new(),
        }
    }

    /// Get the size of the memory.
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Get the base address.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Get raw data slice.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Get mutable raw data slice.
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    fn translate(&self, addr: u64, size: usize) -> MemResult<usize> {
        if addr < self.base {
            return Err(MemoryError::OutOfBounds { addr, size });
        }
        let offset = (addr - self.base) as usize;
        // checked_add: a huge synthetic address must fault, not overflow the
        // bounds check and panic on the slice index.
        if offset
            .checked_add(size)
            .map(|end| end > self.data.len())
            .unwrap_or(true)
        {
            return Err(MemoryError::OutOfBounds { addr, size });
        }
        Ok(offset)
    }
}

impl ArmMemory for FlatMemory {
    fn has_allocation_tags(&self) -> bool {
        false
    }

    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        let offset = self.translate(addr, buf.len())?;
        buf.copy_from_slice(&self.data[offset..offset + buf.len()]);
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        let offset = self.translate(addr, data.len())?;
        self.data[offset..offset + data.len()].copy_from_slice(data);
        Ok(())
    }

    fn mark_exclusive(&mut self, addr: u64, size: u8) {
        self.exclusive.mark_exclusive(addr, size, 0);
    }

    fn check_exclusive(&mut self, addr: u64, size: u8) -> bool {
        self.exclusive.check_and_clear(addr, size, 0)
    }

    fn clear_exclusive(&mut self) {
        self.exclusive.clear();
    }

    fn has_page_reservation(&self, page: u64) -> bool {
        self.exclusive.is_in_page(page)
    }

    fn requires_alignment(&self) -> bool {
        false // Flat memory allows unaligned access
    }

    fn is_big_endian(&self) -> bool {
        false
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        let Ok(offset) = self.translate(address, bytes.len()) else {
            return false;
        };
        bytes.copy_from_slice(&self.data[offset..offset + bytes.len()]);
        true
    }

    fn jit_ram_page_host_ptr(&self, phys_page: u64, _write: bool) -> Option<*mut u8> {
        if phys_page & 0xFFF != 0 {
            return None;
        }
        let offset = self.translate(phys_page, 4096).ok()?;
        // SAFETY: `translate(phys_page, 4096)` verified `[offset, offset + 4096)`
        // lies within `self.data`. Caller holds exclusive `&mut AArch64Cpu`
        // for the synchronous native JIT entry.
        Some(unsafe { self.data.as_ptr().add(offset) as *mut u8 })
    }

    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {
        // Flat memory doesn't support MMIO
    }

    fn unregister_mmio(&mut self, _base: u64) {
        // Flat memory doesn't support MMIO
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flat_memory_basic() {
        let mut mem = FlatMemory::new(0x2000_0000, 0x1000);

        // Write and read
        mem.write_u32(0x2000_0000, 0xDEADBEEF).unwrap();
        assert_eq!(mem.read_u32(0x2000_0000).unwrap(), 0xDEADBEEF);

        // Byte access
        mem.write_u8(0x2000_0100, 0x42).unwrap();
        assert_eq!(mem.read_u8(0x2000_0100).unwrap(), 0x42);

        // Out of bounds
        assert!(mem.read_u32(0x2000_1000).is_err());
        assert!(mem.read_u32(0x1FFF_FFFF).is_err());
    }

    #[test]
    fn test_exclusive_monitor() {
        let mut monitor = ExclusiveMonitor::new();

        // Mark exclusive
        monitor.mark_exclusive(0x1000, 4, 0);
        assert!(monitor.is_exclusive(0x1000, 4));

        // Check and clear - should succeed
        assert!(monitor.check_and_clear(0x1000, 4, 0));
        assert!(!monitor.is_exclusive(0x1000, 4));

        // Check again - should fail (already cleared)
        monitor.mark_exclusive(0x1000, 4, 0);
        assert!(monitor.check_and_clear(0x1000, 4, 0));
        assert!(!monitor.check_and_clear(0x1000, 4, 0));
    }

    #[test]
    fn test_exclusive_memory() {
        let mut mem = FlatMemory::new(0, 0x1000);

        // LDREX/STREX pattern
        let data = mem.read_exclusive(0x100, 4).unwrap();
        assert_eq!(data, vec![0, 0, 0, 0]);
        assert!(mem.has_page_reservation(0) && !mem.has_page_reservation(0x1000));

        // STREX should succeed
        assert!(mem.write_exclusive(0x100, &[1, 2, 3, 4]).unwrap());
        assert!(!mem.has_page_reservation(0));

        // Second STREX should fail
        assert!(!mem.write_exclusive(0x100, &[5, 6, 7, 8]).unwrap());

        // Verify first write took effect
        assert_eq!(mem.read_u32(0x100).unwrap(), 0x04030201);
    }

    #[test]
    fn test_standard_memory() {
        let mut mem = StandardMemory::with_ram(0x2000_0000, 0x10000);

        // Basic access
        mem.write_u32(0x2000_0000, 0x12345678).unwrap();
        assert_eq!(mem.read_u32(0x2000_0000).unwrap(), 0x12345678);

        // Add another region
        mem.add_ram(0x0800_0000, 0x1000);
        mem.write_u32(0x0800_0000, 0xABCD1234).unwrap();
        assert_eq!(mem.read_u32(0x0800_0000).unwrap(), 0xABCD1234);
    }

    #[derive(Debug)]
    struct Device;

    impl MmioHandler for Device {
        fn read(&mut self, _offset: u64, _size: usize) -> MemResult<u64> {
            Ok(0)
        }

        fn write(&mut self, _offset: u64, _size: usize, _value: u64) -> MemResult<()> {
            Ok(())
        }

        fn name(&self) -> &str {
            "device"
        }
    }

    /// Native code reaches only pages whose accesses have no other effect.
    #[test]
    fn standard_memory_gives_native_code_plain_ram() {
        const PAGE: usize = 0x1000;
        let mut mem = StandardMemory::with_ram(0x1000, 4 * PAGE + 0x800);
        mem.write_u32(0x2FFC, 0x1234_5678).unwrap();

        let page = mem.jit_ram_page_host_ptr(0x2000, true).unwrap();
        assert_eq!(page.addr() % PAGE, 0);
        // SAFETY: The page has 4096 bytes, which nothing changes meanwhile.
        let word = unsafe { page.add(0xFFC).cast::<u32>().read_unaligned() };
        assert_eq!(u32::from_le(word), 0x1234_5678);
        let mut bytes = [0; 8];
        assert!(mem.jit_ram_snapshot(0x2FFC, &mut bytes));
        assert_eq!(bytes[..4], 0x1234_5678u32.to_le_bytes());

        // Pages that are not aligned, not whole or not in memory.
        for page in [0x2004, 0x5000, 0, 0x6000, u64::MAX & !0xFFF] {
            assert!(
                mem.jit_ram_page_host_ptr(page, false).is_none(),
                "{page:#x}"
            );
        }
        assert!(mem.jit_ram_snapshot(0x57F8, &mut bytes));
        assert!(!mem.jit_ram_snapshot(0x57FC, &mut bytes));
        assert!(!mem.jit_ram_snapshot(u64::MAX - 3, &mut bytes));

        // Another region hides a part of the page at 0x3000, and a device is
        // in the page at 0x4000.
        mem.add_ram(0x3800, 0x10);
        mem.register_mmio(0x4FFC, 4, Box::new(Device));
        for (page, plain) in [
            (0x1000, true),
            (0x2000, true),
            (0x3000, false),
            (0x4000, false),
        ] {
            assert_eq!(mem.jit_ram_page_host_ptr(page, true).is_some(), plain);
        }
        assert!(!mem.jit_ram_snapshot(0x37FC, &mut bytes));
        assert!(!mem.jit_ram_snapshot(0x4FF8, &mut bytes));

        // Data in the other byte order needs the memory object.
        mem.set_big_endian(true);
        assert!(mem.jit_ram_page_host_ptr(0x2000, false).is_none());
        assert!(mem.jit_ram_snapshot(0x2FFC, &mut bytes));
        mem.set_big_endian(false);

        // So does every access while the MPU checks them.
        mem.init_mpu(MpuType::V7M8);
        assert!(mem.jit_ram_page_host_ptr(0x2000, false).is_some());
        mem.set_mpu_enabled(true);
        assert!(mem.jit_ram_page_host_ptr(0x2000, false).is_none());
        assert!(!mem.jit_ram_snapshot(0x2FFC, &mut bytes));
    }
}
