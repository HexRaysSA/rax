//! Memory abstraction for the RISC-V interpreter.
//!
//! All guest memory is little-endian (RISC-V is a little-endian architecture in
//! every configuration we model). The [`Memory`] trait provides byte-granular
//! read/write plus width-typed little-endian helpers; [`FlatMemory`] is a
//! contiguous backing store used by tests and the differential oracle.

use std::fmt::Debug;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rax_memory::reservations::VcpuKick;

pub mod shared;

pub use rax_memory::riscv::{AtomicOp, MemError, MemResult};

/// The instruction with which native code accesses a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMoment {
    pub pc: u64,
    /// `instret` before the instruction.
    pub instret: u64,
    /// Retirement that the clock has to contain for this instruction and does not
    /// yet. It is 0 when the clock stands still during the native slice. `None`
    /// when only the embedder can publish it.
    pub unpublished: Option<u64>,
}

/// What an instruction that accessed devices changed for its hart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceEffect {
    /// Interrupt inputs of the hart that are pending now, as bits of `mip`.
    pub asserted: u64,
    /// Interrupt inputs that are not pending any more.
    pub deasserted: u64,
    /// The embedder has to act before the next instruction.
    pub ends_slice: bool,
}

/// Backend-agnostic guest memory interface.
///
/// Implementors only need to provide [`read`](Memory::read) and
/// [`write`](Memory::write); the little-endian width helpers are derived.
/// Implementors with asymmetric permissions or read side effects should also
/// override [`probe`](Memory::probe) so failed store-conditionals can validate
/// a store access without performing it.
/// The `Send` bound lets a `RiscVCpu` be moved across
/// threads (required by the VMM's `VCpu` interface).
pub trait Memory: Debug + Send {
    /// Read exactly `buf.len()` bytes starting at `addr`.
    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()>;

    /// Write `data` starting at `addr`.
    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()>;

    /// Validate an address range without performing an architectural access.
    ///
    /// The default preserves compatibility for simple memory implementations
    /// by issuing a discarded read. Backends with MMIO or distinct read/write
    /// permissions should override this hook.
    fn probe(&self, addr: u64, size: usize, _write: bool) -> MemResult<()> {
        let mut discarded = vec![0; size];
        self.read(addr, &mut discarded)
    }

    /// Perform one AMO/CAS transaction and return its old operand.
    /// The default is for private memory. It checks store admission and writes
    /// back the old value on a failed CAS (permitted by Zacas 15.1), ensuring a
    /// write-rejecting private implementation still faults without a custom
    /// probe. Shared RAM/device providers must override this with their owner
    /// transaction and permission boundary.
    fn atomic(&mut self, addr: u64, size: u8, operation: AtomicOp) -> MemResult<u128> {
        operation.validate(addr, size)?;
        let length = usize::from(size);
        self.probe(addr, length, true)?;
        let mut bytes = [0; 16];
        self.read(addr, &mut bytes[..length])?;
        let old = u128::from_le_bytes(bytes);
        let new = operation.replacement(old, size).unwrap_or(old);
        self.write(addr, &new.to_le_bytes()[..length])?;
        Ok(old)
    }

    /// Read an LR operand and establish its reservation as one transaction.
    /// The default is for private memory; shared implementations must override
    /// this hook and `store_conditional` using the backing's writer domain.
    fn load_reserved(&mut self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.read(addr, buf)
    }

    /// Check store permissions even for a failed SC. `eligible` represents the
    /// core's most recent LR address; shared memory additionally checks its
    /// physical reservation, consumes it, and publishes the store indivisibly.
    fn store_conditional(&mut self, addr: u64, data: &[u8], eligible: bool) -> MemResult<bool> {
        self.probe(addr, data.len(), true)?;
        if eligible {
            self.write(addr, data)?;
        }
        Ok(eligible)
    }

    /// Withdraw a backing reservation on reset or an embedder context switch.
    fn clear_reservation(&mut self) {}

    /// Whether this system memory binding supplies Sv39 for its harts.
    fn supports_sv39(&self) -> bool {
        false
    }

    /// Read one aligned PTE. Shared memory providers must serialize this with
    /// their writers and check physical permissions before reading.
    fn read_page_table_entry(&self, address: u64) -> MemResult<u64> {
        self.read_u64(address)
    }

    /// Compare and update one PTE without an explicit guest store event.
    /// The default is for private RAM. Shared RAM must override it.
    fn compare_exchange_page_table_entry(
        &mut self,
        address: u64,
        expected: u64,
        replacement: u64,
    ) -> MemResult<bool> {
        if self.read_page_table_entry(address)? != expected {
            return Ok(false);
        }
        self.write_u64(address, replacement)?;
        Ok(true)
    }

    /// Read a translated instruction parcel or jump-table entry. A system
    /// memory provider must reject nonexecutable physical destinations.
    fn read_translated_fetch(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.read(address, bytes)
    }

    /// Check a translated cache operation without touching the cache block.
    fn probe_cache_block(&self, address: u64, size: usize, zero: bool) -> MemResult<()> {
        self.probe(address, size, zero)
    }

    /// Fetch a little-endian instruction parcel.
    ///
    /// Instruction fetch reads memory like a load by default. Memories that
    /// distinguish execute permission from read permission override this.
    #[inline]
    fn fetch_u16(&self, addr: u64) -> MemResult<u16> {
        self.read_u16(addr)
    }

    /// Read an instruction parcel that execution has not reached. Memories that
    /// record faults or have devices override this so that looking ahead leaves
    /// no trace and a device is not read.
    #[inline]
    fn probe_fetch(&self, addr: u64) -> MemResult<u16> {
        self.fetch_u16(addr)
    }

    /// Return a contiguous 4 KiB host RAM pointer for the page-aligned address
    /// `page_addr` when direct inline JIT fast-TLB reads (`write == false`) or
    /// writes (`write == true`) are sound, or `None` when helper calls must be
    /// used. Atomic operations read and write through a write pointer, so the
    /// page must also be readable.
    #[inline]
    fn jit_ram_page_host_ptr(&self, _page_addr: u64, _write: bool) -> Option<*mut u8> {
        None
    }

    /// While `on`, refuse an access with side effects outside RAM instead of
    /// performing it, and record the refusal for
    /// [`take_deferred_access`](Memory::take_deferred_access).
    ///
    /// Native regions use this so a device sees the retirement and the time of
    /// the accessing instruction, not those of the region's entry. Memories
    /// without devices keep the default.
    fn defer_device_access(&mut self, _on: bool) {}

    /// Whether an access was refused only because of
    /// [`defer_device_access`](Memory::defer_device_access) since the last call.
    fn take_deferred_access(&mut self) -> bool {
        false
    }

    /// Let the instruction at `moment` access devices in spite of
    /// [`defer_device_access`](Memory::defer_device_access), until
    /// [`end_device_access`](Memory::end_device_access).
    ///
    /// The devices have to see the instruction as they do when the embedder
    /// samples the inputs of the hart, publishes the earlier retirement and then
    /// executes it alone. Return `false` when an input differs from what the hart
    /// has, or when the devices cannot know the time of the instruction. The
    /// embedder then does all of this itself.
    ///
    /// The instruction can also be one that accesses no device, so a memory
    /// without devices admits it.
    fn begin_device_access(&mut self, _moment: &DeviceMoment) -> bool {
        true
    }

    /// The instruction that
    /// [`begin_device_access`](Memory::begin_device_access) admitted has ended.
    fn end_device_access(&mut self) -> DeviceEffect {
        DeviceEffect::default()
    }

    /// Report writes to the RAM page at `host_page` in
    /// [`code_epoch`](Memory::code_epoch). `host_page` comes from
    /// [`jit_ram_page_host_ptr`](Memory::jit_ram_page_host_ptr).
    ///
    /// A memory that hands out such pointers has to report the writes. Without
    /// them native code sees a store that the interpreter executed to compiled
    /// instructions only after `FENCE.I`.
    fn watch_code_page(&mut self, _host_page: *const u8) {}

    /// Undo one [`watch_code_page`](Memory::watch_code_page).
    fn unwatch_code_page(&mut self, _host_page: *const u8) {}

    /// A value that changes when a watched page is written or when a direct
    /// host pointer handed out earlier may no longer be used.
    fn code_epoch(&self) -> u64 {
        0
    }

    /// The word that holds [`code_epoch`](Memory::code_epoch), if no writer can
    /// change a watched page without changing it as well. `FENCE.I` then has
    /// nothing to do while the word keeps its value.
    ///
    /// A [`write`](Memory::write) of the hart within one watched page changes it
    /// by 1, or by another number and then calls for a comparison of the code.
    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        None
    }

    /// The hart starts using host pointers from
    /// [`jit_ram_page_host_ptr`](Memory::jit_ram_page_host_ptr) for stores.
    /// Returns whether the ones from earlier are invalid.
    ///
    /// A memory shared with other harts hands out store pointers only until
    /// [`end_direct_stores`](Memory::end_direct_stores). When it needs them
    /// back, it raises `kick_bits::STORES` in `kick` and waits for
    /// [`take_store_revocation`](Memory::take_store_revocation).
    fn begin_direct_stores(&mut self, _kick: &Arc<VcpuKick>) -> bool {
        false
    }

    /// The hart uses no store pointers until the next
    /// [`begin_direct_stores`](Memory::begin_direct_stores).
    fn end_direct_stores(&mut self) {}

    /// Whether all store pointers handed out earlier became invalid since the
    /// last call. The caller does not use them again.
    fn take_store_revocation(&mut self) -> bool {
        false
    }

    /// The value of `time` for an instruction of the hart that follows
    /// `retired` instructions whose retirement is not published yet. `None`
    /// makes the embedder publish them first.
    fn time_after(&self, _retired: u64) -> Option<u64> {
        None
    }

    /// Whether other harts can access this memory while the owner executes.
    fn shared_with_harts(&self) -> bool {
        false
    }

    /// Read an unsigned byte.
    #[inline]
    fn read_u8(&self, addr: u64) -> MemResult<u8> {
        let mut b = [0u8; 1];
        self.read(addr, &mut b)?;
        Ok(b[0])
    }

    /// Read a little-endian halfword.
    #[inline]
    fn read_u16(&self, addr: u64) -> MemResult<u16> {
        let mut b = [0u8; 2];
        self.read(addr, &mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    /// Read a little-endian word.
    #[inline]
    fn read_u32(&self, addr: u64) -> MemResult<u32> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    /// Read a little-endian doubleword.
    #[inline]
    fn read_u64(&self, addr: u64) -> MemResult<u64> {
        let mut b = [0u8; 8];
        self.read(addr, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    /// Write a byte.
    #[inline]
    fn write_u8(&mut self, addr: u64, value: u8) -> MemResult<()> {
        self.write(addr, &[value])
    }

    /// Write a little-endian halfword.
    #[inline]
    fn write_u16(&mut self, addr: u64, value: u16) -> MemResult<()> {
        self.write(addr, &value.to_le_bytes())
    }

    /// Write a little-endian word.
    #[inline]
    fn write_u32(&mut self, addr: u64, value: u32) -> MemResult<()> {
        self.write(addr, &value.to_le_bytes())
    }

    /// Write a little-endian doubleword.
    #[inline]
    fn write_u64(&mut self, addr: u64, value: u64) -> MemResult<()> {
        self.write(addr, &value.to_le_bytes())
    }
}

/// Contiguous, flat backing store covering `[base, base + size)`.
pub struct FlatMemory {
    data: Vec<u8>,
    base: u64,
    /// Offsets of the pages that contain compiled code, once for every watch.
    watched: Vec<usize>,
    epoch: AtomicU64,
}

impl Clone for FlatMemory {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            base: self.base,
            watched: self.watched.clone(),
            epoch: AtomicU64::new(self.code_epoch()),
        }
    }
}

impl Debug for FlatMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlatMemory")
            .field("base", &self.base)
            .field("size", &self.data.len())
            .finish()
    }
}

impl FlatMemory {
    /// Create zeroed memory of `size` bytes mapped at `base`.
    pub fn new(base: u64, size: usize) -> Self {
        Self::with_data(base, vec![0u8; size])
    }

    /// Create memory initialized with `data` mapped at `base`.
    pub fn with_data(base: u64, data: Vec<u8>) -> Self {
        FlatMemory {
            data,
            base,
            watched: Vec::new(),
            epoch: AtomicU64::new(0),
        }
    }

    /// Base address of the mapping.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Size of the mapping in bytes.
    pub fn size(&self) -> usize {
        self.data.len()
    }

    /// Raw backing slice.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Mutable raw backing slice. Counts as a write to every watched page.
    pub fn data_mut(&mut self) -> &mut [u8] {
        self.note_write(0, self.data.len());
        &mut self.data
    }

    /// Change the epoch if `[offset, offset + size)` touches a watched page.
    #[inline]
    fn note_write(&mut self, offset: usize, size: usize) {
        let end = offset + size;
        let reaches = |&page: &usize| offset < page + 4096 && page < end;
        if self.watched.iter().any(reaches) {
            *self.epoch.get_mut() += 1;
        }
    }

    #[inline]
    fn offset(&self, addr: u64, size: usize) -> MemResult<usize> {
        if addr < self.base {
            return Err(MemError::OutOfBounds { addr, size });
        }
        let off = (addr - self.base) as usize;
        match off.checked_add(size) {
            Some(end) if end <= self.data.len() => Ok(off),
            _ => Err(MemError::OutOfBounds { addr, size }),
        }
    }
}

impl Memory for FlatMemory {
    #[inline]
    fn probe(&self, addr: u64, size: usize, _write: bool) -> MemResult<()> {
        self.offset(addr, size).map(|_| ())
    }

    #[inline]
    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        let off = self.offset(addr, buf.len())?;
        buf.copy_from_slice(&self.data[off..off + buf.len()]);
        Ok(())
    }

    #[inline]
    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        let off = self.offset(addr, data.len())?;
        self.data[off..off + data.len()].copy_from_slice(data);
        self.note_write(off, data.len());
        Ok(())
    }

    fn watch_code_page(&mut self, host_page: *const u8) {
        let offset = (host_page as usize).wrapping_sub(self.data.as_ptr() as usize);
        if offset < self.data.len() {
            self.watched.push(offset);
        }
    }

    fn unwatch_code_page(&mut self, host_page: *const u8) {
        let offset = (host_page as usize).wrapping_sub(self.data.as_ptr() as usize);
        if let Some(index) = self.watched.iter().position(|&page| page == offset) {
            self.watched.swap_remove(index);
        }
    }

    fn code_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        Some(&self.epoch)
    }

    #[inline]
    fn jit_ram_page_host_ptr(&self, page_addr: u64, _write: bool) -> Option<*mut u8> {
        if page_addr & 0xfff != 0 {
            return None;
        }
        let off = self.offset(page_addr, 4096).ok()?;
        // SAFETY: `self.offset(page_addr, 4096)` verified `[off .. off + 4096]`
        // lies within `self.data`, which lives as long as this `FlatMemory`
        // while the owning hart executes synchronously.
        Some(unsafe { self.data.as_ptr().add(off) as *mut u8 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_roundtrip_widths() {
        let mut m = FlatMemory::new(0x1000, 0x1000);
        m.write_u64(0x1000, 0x0123_4567_89ab_cdef).unwrap();
        assert_eq!(m.read_u64(0x1000).unwrap(), 0x0123_4567_89ab_cdef);
        assert_eq!(m.read_u32(0x1000).unwrap(), 0x89ab_cdef);
        assert_eq!(m.read_u16(0x1000).unwrap(), 0xcdef);
        assert_eq!(m.read_u8(0x1000).unwrap(), 0xef);
        // little-endian byte order
        assert_eq!(m.read_u8(0x1007).unwrap(), 0x01);
    }

    #[test]
    fn out_of_bounds() {
        let m = FlatMemory::new(0, 16);
        assert!(m.read_u32(14).is_err());
        assert!(m.read_u8(16).is_err());
        assert!(m.read_u8(15).is_ok());
    }

    #[test]
    fn writes_to_watched_pages_change_the_epoch() {
        let mut m = FlatMemory::new(0x1000, 0x3000);
        let page = m.jit_ram_page_host_ptr(0x2000, false).unwrap();
        m.watch_code_page(page);
        m.watch_code_page(page);
        let epoch = m.code_epoch();
        m.write_u32(0x1ffc, 1).unwrap();
        m.write_u32(0x3000, 1).unwrap();
        assert_eq!(m.code_epoch(), epoch);
        m.write_u16(0x1fff, 1).unwrap();
        assert_eq!(m.code_epoch(), epoch + 1);
        let counter = m.code_epoch_counter().unwrap();
        assert_eq!(counter.load(Ordering::Relaxed), epoch + 1);
        let epoch = m.code_epoch();
        m.data_mut()[0x1800] = 1;
        assert_ne!(m.code_epoch(), epoch);

        // Every watch is undone separately.
        m.unwatch_code_page(page);
        let epoch = m.code_epoch();
        m.write_u8(0x2fff, 1).unwrap();
        assert_ne!(m.code_epoch(), epoch);
        m.unwatch_code_page(page);
        let epoch = m.code_epoch();
        m.write_u8(0x2fff, 1).unwrap();
        assert_eq!(m.code_epoch(), epoch);
    }
}
