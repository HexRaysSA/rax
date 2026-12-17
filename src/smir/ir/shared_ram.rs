//! Concurrency-safe `SmirMemory` backed by shared guest RAM (`GuestMemoryMmap`),
//! `atomic_ram`, `MemoryDomain`/`Monitor`, and `CodePageDirectory`.
//!
//! Enables multiple SMIR interpreter instances running on parallel host threads
//! to share one guest address space with data-race-free loads/stores, real host
//! atomics, cross-thread LL/SC reservations, and cross-thread SMC tracking.

use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};

use vm_memory::GuestMemoryMmap;

use super::{MemoryError, MemoryReader, SmirMemory};
use crate::smir::ir::types::{AtomicOp, FenceKind, GuestAddr, MemWidth, MemoryOrder};
use crate::vm::memory::atomic_ram::{self, RamAtomicOp};
use crate::vm::memory::code_pages::CodePageDirectory;
use crate::vm::memory::reservations::{MemoryDomain, Monitor};

/// Thread-safe SMIR memory adapter backed by shared `GuestMemoryMmap`.
pub struct SharedRamSmirMemory {
    memory: Arc<GuestMemoryMmap>,
    domain: Arc<MemoryDomain>,
    monitor: Monitor,
    code_pages: Arc<CodePageDirectory>,
    base: GuestAddr,
}

impl SharedRamSmirMemory {
    /// Wrap a shared `GuestMemoryMmap` for concurrent SMIR interpretation.
    pub fn new(memory: Arc<GuestMemoryMmap>) -> Self {
        let domain = MemoryDomain::for_memory(&memory);
        let monitor = domain.register();
        let code_pages = CodePageDirectory::for_memory(&memory);
        Self {
            memory,
            domain,
            monitor,
            code_pages,
            base: 0,
        }
    }

    /// Create a peer handle sharing the exact same guest RAM, exclusive monitor
    /// domain, and code-page directory with an independent local reservation slot.
    pub fn clone_peer(&self) -> Self {
        Self {
            memory: Arc::clone(&self.memory),
            domain: Arc::clone(&self.domain),
            monitor: self.domain.register(),
            code_pages: Arc::clone(&self.code_pages),
            base: self.base,
        }
    }

    /// Access the underlying `GuestMemoryMmap`.
    pub fn memory(&self) -> &Arc<GuestMemoryMmap> {
        &self.memory
    }

    /// Access the shared [`CodePageDirectory`].
    pub fn code_pages(&self) -> &Arc<CodePageDirectory> {
        &self.code_pages
    }

    #[inline]
    fn guest_addr(&self, addr: GuestAddr) -> Result<u64, MemoryError> {
        addr.checked_sub(self.base)
            .ok_or(MemoryError::OutOfBounds { addr })
    }

    #[inline]
    fn map_order(order: MemoryOrder) -> Ordering {
        match order {
            MemoryOrder::Relaxed => Ordering::Relaxed,
            MemoryOrder::Acquire => Ordering::Acquire,
            MemoryOrder::Release => Ordering::Release,
            MemoryOrder::AcqRel => Ordering::AcqRel,
            MemoryOrder::SeqCst => Ordering::SeqCst,
        }
    }

    #[inline]
    fn map_load_order(order: MemoryOrder) -> Ordering {
        match order {
            MemoryOrder::Relaxed => Ordering::Relaxed,
            MemoryOrder::Acquire | MemoryOrder::AcqRel => Ordering::Acquire,
            MemoryOrder::Release | MemoryOrder::SeqCst => Ordering::SeqCst,
        }
    }

    #[inline]
    fn map_store_order(order: MemoryOrder) -> Ordering {
        match order {
            MemoryOrder::Relaxed => Ordering::Relaxed,
            MemoryOrder::Release | MemoryOrder::AcqRel => Ordering::Release,
            MemoryOrder::Acquire | MemoryOrder::SeqCst => Ordering::SeqCst,
        }
    }

    #[inline]
    fn map_rmw_op(op: AtomicOp) -> RamAtomicOp {
        match op {
            AtomicOp::Add => RamAtomicOp::Add,
            AtomicOp::Sub => RamAtomicOp::Sub,
            AtomicOp::Neg => RamAtomicOp::Neg,
            AtomicOp::And => RamAtomicOp::And,
            AtomicOp::Or => RamAtomicOp::Or,
            AtomicOp::Xor => RamAtomicOp::Xor,
            AtomicOp::Nand => RamAtomicOp::Nand,
            AtomicOp::Max => RamAtomicOp::Max,
            AtomicOp::Min => RamAtomicOp::Min,
            AtomicOp::Umax => RamAtomicOp::Umax,
            AtomicOp::Umin => RamAtomicOp::Umin,
            AtomicOp::Swap => RamAtomicOp::Swap,
        }
    }
}

impl MemoryReader for SharedRamSmirMemory {
    fn read(&self, addr: GuestAddr, size: usize) -> Result<Vec<u8>, MemoryError> {
        let gpa = self.guest_addr(addr)?;
        let mut buf = vec![0u8; size];
        atomic_ram::read_bytes_relaxed(&self.memory, gpa, &mut buf)
            .map_err(|_| MemoryError::OutOfBounds { addr })?;
        Ok(buf)
    }
}

impl SmirMemory for SharedRamSmirMemory {
    fn read(&mut self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemoryError> {
        let gpa = self.guest_addr(addr)?;
        atomic_ram::read_bytes_relaxed(&self.memory, gpa, buf)
            .map_err(|_| MemoryError::OutOfBounds { addr })
    }

    fn write(&mut self, addr: GuestAddr, data: &[u8]) -> Result<(), MemoryError> {
        let gpa = self.guest_addr(addr)?;
        crate::vm::memory::reservations::write(&self.memory, gpa, data)
            .map_err(|_| MemoryError::OutOfBounds { addr })
    }

    fn atomic_load(
        &mut self,
        addr: GuestAddr,
        size: MemWidth,
        order: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        let gpa = self.guest_addr(addr)?;
        let len = size.bytes() as usize;
        if let Some(ptr) = atomic_ram::contiguous_host_ptr(&self.memory, gpa, len) {
            // SAFETY: `contiguous_host_ptr` verified `[ptr, ptr + len)` is mapped RAM.
            Ok(unsafe { atomic_ram::atomic_load_le_ptr(ptr, len, Self::map_load_order(order)) })
        } else {
            let mut bytes = [0u8; 8];
            self.read(addr, &mut bytes[..len])?;
            if order != MemoryOrder::Relaxed {
                fence(Ordering::SeqCst);
            }
            Ok(u64::from_le_bytes(bytes))
        }
    }

    fn atomic_store(
        &mut self,
        addr: GuestAddr,
        value: u64,
        size: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), MemoryError> {
        let gpa = self.guest_addr(addr)?;
        let len = size.bytes() as usize;
        if let Some(ptr) = atomic_ram::contiguous_host_ptr(&self.memory, gpa, len) {
            self.domain.with_coherent_host_write(ptr as usize, len, || {
                // SAFETY: `contiguous_host_ptr` verified `[ptr, ptr + len)` is mapped RAM.
                unsafe {
                    atomic_ram::atomic_store_le_ptr(ptr, len, value, Self::map_store_order(order));
                }
            });
            self.code_pages.notify_write_host(ptr as usize, len, None);
            Ok(())
        } else {
            if order != MemoryOrder::Relaxed {
                fence(Ordering::SeqCst);
            }
            let bytes = value.to_le_bytes();
            self.write(addr, &bytes[..len])?;
            if matches!(order, MemoryOrder::SeqCst) {
                fence(Ordering::SeqCst);
            }
            Ok(())
        }
    }

    fn compare_and_swap(
        &mut self,
        addr: GuestAddr,
        expected: u64,
        new: u64,
        size: MemWidth,
        success_order: MemoryOrder,
        failure_order: MemoryOrder,
    ) -> Result<(u64, bool), MemoryError> {
        let gpa = self.guest_addr(addr)?;
        let len = size.bytes() as usize;
        let ptr = atomic_ram::contiguous_host_ptr(&self.memory, gpa, len)
            .ok_or(MemoryError::OutOfBounds { addr })?;
        let (old, ok) = self.domain.with_coherent_host_write(ptr as usize, len, || {
            // SAFETY: `contiguous_host_ptr` verified `[ptr, ptr + len)` is mapped RAM.
            unsafe {
                atomic_ram::atomic_cas_le_ptr(
                    ptr,
                    len,
                    expected,
                    new,
                    Self::map_order(success_order),
                    Self::map_load_order(failure_order),
                )
            }
        });
        if ok {
            self.code_pages.notify_write_host(ptr as usize, len, None);
        }
        Ok((old, ok))
    }

    fn compare_and_swap_128(
        &mut self,
        addr: GuestAddr,
        expected: [u64; 2],
        new: [u64; 2],
        success_order: MemoryOrder,
        failure_order: MemoryOrder,
    ) -> Result<([u64; 2], bool), MemoryError> {
        let gpa = self.guest_addr(addr)?;
        let ptr = atomic_ram::contiguous_host_ptr(&self.memory, gpa, 16)
            .ok_or(MemoryError::OutOfBounds { addr })?;
        let ((old_lo, old_hi), ok) = self.domain.with_coherent_host_write(ptr as usize, 16, || {
            // SAFETY: `contiguous_host_ptr` verified 16 mapped bytes of RAM.
            unsafe {
                atomic_ram::atomic_cas_128_le_ptr(
                    ptr,
                    (expected[0], expected[1]),
                    (new[0], new[1]),
                )
            }
        });
        if ok {
            self.code_pages.notify_write_host(ptr as usize, 16, None);
        }
        Ok(([old_lo, old_hi], ok))
    }

    fn compare_and_swap_pair(
        &mut self,
        addr: GuestAddr,
        expected: [u64; 2],
        new: [u64; 2],
        success_order: MemoryOrder,
        failure_order: MemoryOrder,
    ) -> Result<([u64; 2], bool), MemoryError> {
        self.compare_and_swap_128(addr, expected, new, success_order, failure_order)
    }

    fn atomic_rmw(
        &mut self,
        addr: GuestAddr,
        op: AtomicOp,
        operand: u64,
        size: MemWidth,
        order: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        let gpa = self.guest_addr(addr)?;
        let len = size.bytes() as usize;
        let ptr = atomic_ram::contiguous_host_ptr(&self.memory, gpa, len)
            .ok_or(MemoryError::OutOfBounds { addr })?;
        let old = self.domain.with_coherent_host_write(ptr as usize, len, || {
            // SAFETY: `contiguous_host_ptr` verified `[ptr, ptr + len)` is mapped RAM.
            unsafe {
                atomic_ram::atomic_rmw_le_ptr(
                    ptr,
                    len,
                    Self::map_rmw_op(op),
                    operand,
                    Self::map_order(order),
                )
            }
        });
        self.code_pages.notify_write_host(ptr as usize, len, None);
        Ok(old)
    }

    fn load_exclusive(&mut self, addr: GuestAddr, size: MemWidth) -> Result<u64, MemoryError> {
        let gpa = self.guest_addr(addr)?;
        let len = size.bytes() as usize;
        let data = self
            .monitor
            .read_exclusive(&self.memory, gpa, len)
            .map_err(|_| MemoryError::OutOfBounds { addr })?;
        let mut bytes = [0u8; 8];
        bytes[..len].copy_from_slice(&data[..len]);
        Ok(u64::from_le_bytes(bytes))
    }

    fn store_exclusive(
        &mut self,
        addr: GuestAddr,
        value: u64,
        size: MemWidth,
    ) -> Result<bool, MemoryError> {
        let gpa = self.guest_addr(addr)?;
        let len = size.bytes() as usize;
        let bytes = value.to_le_bytes();
        self.monitor
            .write_exclusive(&self.memory, gpa, &bytes[..len])
            .map_err(|_| MemoryError::OutOfBounds { addr })
    }

    fn clear_exclusive(&mut self) {
        self.monitor.clear();
    }

    fn fence(&mut self, kind: FenceKind) {
        match kind {
            FenceKind::LoadLoad => fence(Ordering::Acquire),
            FenceKind::StoreStore => fence(Ordering::Release),
            FenceKind::LoadStore
            | FenceKind::StoreLoad
            | FenceKind::Full
            | FenceKind::ISync
            | FenceKind::DSync
            | FenceKind::InstructionSerialize => fence(Ordering::SeqCst),
        }
    }

    fn probe(&self, addr: GuestAddr, size: usize, _write: bool) -> Result<(), MemoryError> {
        let gpa = self.guest_addr(addr)?;
        if size == 0 {
            return Ok(());
        }
        atomic_ram::contiguous_host_ptr(&self.memory, gpa, size)
            .map(|_| ())
            .ok_or(MemoryError::OutOfBounds { addr })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::GuestAddress;

    #[test]
    fn concurrent_shared_ram_smir_atomics_never_lose_updates() {
        let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
        let base = SharedRamSmirMemory::new(ram);
        let threads = 4usize;
        let iters = 2500u64;

        std::thread::scope(|s| {
            for _ in 0..threads {
                let mut peer = base.clone_peer();
                s.spawn(move || {
                    for _ in 0..iters {
                        peer.atomic_rmw(0x100, AtomicOp::Add, 1, MemWidth::B8, MemoryOrder::SeqCst)
                            .unwrap();
                    }
                });
            }
        });

        let mut reader = base.clone_peer();
        let total = reader
            .atomic_load(0x100, MemWidth::B8, MemoryOrder::SeqCst)
            .unwrap();
        assert_eq!(total, (threads as u64) * iters);
    }

    #[test]
    fn concurrent_shared_ram_smir_ll_sc_invalidates_peer_monitor() {
        let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
        let mut a = SharedRamSmirMemory::new(ram);
        let mut b = a.clone_peer();

        a.atomic_store(0x200, 10, MemWidth::B8, MemoryOrder::SeqCst)
            .unwrap();
        assert_eq!(a.load_exclusive(0x200, MemWidth::B8).unwrap(), 10);
        assert_eq!(b.load_exclusive(0x200, MemWidth::B8).unwrap(), 10);
        assert!(a.store_exclusive(0x200, 20, MemWidth::B8).unwrap());
        assert!(!b.store_exclusive(0x200, 30, MemWidth::B8).unwrap());
        assert_eq!(
            b.atomic_load(0x200, MemWidth::B8, MemoryOrder::SeqCst)
                .unwrap(),
            20
        );
    }
}
