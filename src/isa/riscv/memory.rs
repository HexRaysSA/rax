//! Memory abstraction for the RISC-V interpreter.
//!
//! All guest memory is little-endian (RISC-V is a little-endian architecture in
//! every configuration we model). The [`Memory`] trait provides byte-granular
//! read/write plus width-typed little-endian helpers; [`FlatMemory`] is a
//! contiguous backing store used by tests and the differential oracle.

use std::fmt::Debug;

mod atomic;
pub use atomic::AtomicOp;
pub(crate) mod shared;

/// Result of a memory access.
pub type MemResult<T> = Result<T, MemError>;

/// Reasons a memory access can fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemError {
    /// Access fell outside any mapped region.
    OutOfBounds {
        /// Faulting address.
        addr: u64,
        /// Access size in bytes.
        size: usize,
    },
    /// Access violated alignment requirements of the backing device.
    Misaligned {
        /// Faulting address.
        addr: u64,
        /// Access size in bytes.
        size: usize,
    },
}

/// Backend-agnostic guest memory interface.
///
/// Implementors only need to provide [`read`](Memory::read) and
/// [`write`](Memory::write); the little-endian width helpers are derived.
/// Implementors with asymmetric permissions or read side effects should also
/// override [`probe`](Memory::probe) so failed store-conditionals can validate
/// a store access without performing it.
/// The `Send` bound lets a [`RiscVCpu`](crate::isa::riscv::RiscVCpu) be moved across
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

    /// Return a contiguous 4 KiB host RAM pointer for the page-aligned address
    /// `page_addr` when direct inline JIT fast-TLB reads (`write == false`) or
    /// writes (`write == true`) are sound, or `None` when helper calls must be
    /// used.
    #[inline]
    fn jit_ram_page_host_ptr(&self, _page_addr: u64, _write: bool) -> Option<*mut u8> {
        None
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
#[derive(Clone)]
pub struct FlatMemory {
    data: Vec<u8>,
    base: u64,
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
        FlatMemory {
            data: vec![0u8; size],
            base,
        }
    }

    /// Create memory initialized with `data` mapped at `base`.
    pub fn with_data(base: u64, data: Vec<u8>) -> Self {
        FlatMemory { data, base }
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

    /// Mutable raw backing slice.
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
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
        Ok(())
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
}
