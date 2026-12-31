//! Architectural atomic memory transactions (`LOCK` RMW, `XCHG`, `CMPXCHG`,
//! `CMPXCHG8B/16B`, `CMPccXADD`) for the x86-64 MMU.
//!
//! All aligned RAM atomics use real hardware atomics via [`atomic_ram`] with
//! `Ordering::SeqCst`. Unaligned, cross-cache-line, or cross-page locked
//! operations use [`atomic_ram::lock_split_stripes`] in ascending stripe order.
//! Every write notifies [`MemoryDomain`](reservations::MemoryDomain) (exclusive
//! monitors & write watches) and
//! [`CodePageDirectory`](rax_memory::code_pages::CodePageDirectory) (cross-vCPU SMC invalidation).

use super::{AccessType, Mmu};
use rax_core::error::{MemoryAccessKind, Result};
use rax_memory::atomic_ram::{self, RamAtomicOp};
use rax_memory::reservations;
use rax_state::snapshot::SystemRegisters;
use std::sync::atomic::{Ordering, fence};

impl Mmu {
    /// Resolve a contiguous host RAM pointer for `size` bytes (`1 | 2 | 4 | 8 | 16`)
    /// when `[paddr, paddr + size)` is plain non-MMIO RAM and no write watch is live.
    #[inline]
    fn ram_atomic_ptr(&self, paddr: u64, size: u8) -> Option<usize> {
        if reservations::write_watches_active() {
            return None;
        }
        if self.pc_firmware.is_some() {
            return self.pc_firmware_atomic_ram_ptr(paddr, size);
        }
        match size {
            1 => self.ram_ptr::<1>(paddr),
            2 => self.ram_ptr::<2>(paddr),
            4 => self.ram_ptr::<4>(paddr),
            8 => self.ram_ptr::<8>(paddr),
            16 => self.ram_ptr::<16>(paddr),
            _ => None,
        }
    }

    /// Perform an architectural locked RMW (`LOCK ADD/ADC/SUB/SBB/AND/OR/XOR/
    /// INC/DEC/NEG/NOT/BTS/BTR/BTC`, `LOCK XADD`, or implicit-lock `XCHG mem`).
    ///
    /// Returns `(old_value, new_value)` masked to `size` bytes.
    pub(crate) fn atomic_rmw_mem(
        &mut self,
        vaddr: u64,
        size: u8,
        op: RamAtomicOp,
        operand: u64,
        sregs: &SystemRegisters,
    ) -> Result<(u64, u64)> {
        debug_assert!(matches!(size, 1 | 2 | 4 | 8));
        self.check_alignment(vaddr, u64::from(size), MemoryAccessKind::Write, sregs)?;
        self.note_smc(vaddr);
        if size > 1 {
            self.note_smc(vaddr.wrapping_add(u64::from(size - 1)));
        }

        // Fast path: single-page plain RAM with no active WriteWatch.
        if (vaddr & 0xFFF) + u64::from(size) <= 4096 {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            if let Some(ptr) = self.ram_atomic_ptr(paddr, size) {
                let old = unsafe {
                    atomic_ram::atomic_rmw_le_ptr(
                        ptr as *mut u8,
                        usize::from(size),
                        op,
                        operand,
                        Ordering::SeqCst,
                    )
                };
                let new = op.apply(old, operand, usize::from(size));
                self.memory_domain.notify_host_write(ptr, usize::from(size));
                self.notify_code_write(ptr, usize::from(size));
                self.record(rax_contracts::MemAccess::Read, vaddr, size, old);
                self.record(rax_contracts::MemAccess::Write, vaddr, size, new);
                return Ok((old, new));
            }
        }

        // Slow path: page-crossing, MMIO, or WriteWatch-observed RAM.
        // Read before preflighting write permissions so an unmapped backing
        // fault preserves `MemoryAccessKind::Read`, while `preflight_operand_write`
        // prevents any partial write on a cross-page permission failure.
        let p0 = self.translate(vaddr, AccessType::Read, sregs)?;
        let _stripe = atomic_ram::lock_split_stripes(p0 as usize, usize::from(size));
        let mut buf = [0u8; 8];
        self.read(vaddr, &mut buf[..usize::from(size)], sregs)?;
        self.preflight_operand_write(vaddr, usize::from(size), sregs)?;
        let old = u64::from_le_bytes(buf);
        let new = op.apply(old, operand, usize::from(size));
        let new_bytes = new.to_le_bytes();
        self.write(vaddr, &new_bytes[..usize::from(size)], sregs)?;
        fence(Ordering::SeqCst);
        Ok((old, new))
    }

    /// Perform an architectural `LOCK CMPXCHG` on `size` bytes (`1 | 2 | 4 | 8`).
    ///
    /// Returns `(old_value, succeeded)`. Always validates write permission
    /// (raising `#PF` on read-only pages even when the comparison mismatches,
    /// per Intel SDM Vol. 2A `CMPXCHG`).
    pub(crate) fn atomic_cas_mem(
        &mut self,
        vaddr: u64,
        size: u8,
        expected: u64,
        replacement: u64,
        sregs: &SystemRegisters,
    ) -> Result<(u64, bool)> {
        debug_assert!(matches!(size, 1 | 2 | 4 | 8));
        self.check_alignment(vaddr, u64::from(size), MemoryAccessKind::Write, sregs)?;
        self.note_smc(vaddr);
        if size > 1 {
            self.note_smc(vaddr.wrapping_add(u64::from(size - 1)));
        }

        if (vaddr & 0xFFF) + u64::from(size) <= 4096 {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            if let Some(ptr) = self.ram_atomic_ptr(paddr, size) {
                let (old, ok) = unsafe {
                    atomic_ram::atomic_cas_le_ptr(
                        ptr as *mut u8,
                        usize::from(size),
                        expected,
                        replacement,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    )
                };
                if ok {
                    self.memory_domain.notify_host_write(ptr, usize::from(size));
                    self.notify_code_write(ptr, usize::from(size));
                }
                self.record(rax_contracts::MemAccess::Read, vaddr, size, old);
                if ok {
                    self.record(rax_contracts::MemAccess::Write, vaddr, size, replacement);
                }
                return Ok((old, ok));
            }
        }

        // Slow path: page-crossing, MMIO, or WriteWatch-observed RAM.
        let p0 = self.translate(vaddr, AccessType::Read, sregs)?;
        let _stripe = atomic_ram::lock_split_stripes(p0 as usize, usize::from(size));
        let mut buf = [0u8; 8];
        self.read(vaddr, &mut buf[..usize::from(size)], sregs)?;
        self.preflight_operand_write(vaddr, usize::from(size), sregs)?;
        let mask = if size == 8 {
            u64::MAX
        } else {
            (1u64 << (u32::from(size) * 8)) - 1
        };
        let old = u64::from_le_bytes(buf) & mask;
        let ok = old == (expected & mask);
        // Architectural write-back on mismatch preserves WriteWatch observation.
        let to_write = if ok { replacement } else { old };
        self.write(vaddr, &to_write.to_le_bytes()[..usize::from(size)], sregs)?;
        fence(Ordering::SeqCst);
        Ok((old, ok))
    }

    /// Perform an architectural `LOCK CMPXCHG16B` on 16-byte-aligned `vaddr`.
    /// Returns `((old_lo, old_hi), succeeded)`.
    pub(crate) fn atomic_cas_128_mem(
        &mut self,
        vaddr: u64,
        expected: (u64, u64),
        replacement: (u64, u64),
        sregs: &SystemRegisters,
    ) -> Result<((u64, u64), bool)> {
        debug_assert_eq!(vaddr & 0xF, 0);
        self.note_smc(vaddr);
        self.preflight_operand_write(vaddr, 16, sregs)?;

        let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
        if let Some(ptr) = self.ram_atomic_ptr(paddr, 16) {
            let (old, ok) =
                unsafe { atomic_ram::atomic_cas_128_le_ptr(ptr as *mut u8, expected, replacement) };
            if ok {
                self.memory_domain.notify_host_write(ptr, 16);
                self.notify_code_write(ptr, 16);
            }
            self.record(rax_contracts::MemAccess::Read, vaddr, 8, old.0);
            self.record(
                rax_contracts::MemAccess::Read,
                vaddr.wrapping_add(8),
                8,
                old.1,
            );
            let wb = if ok { replacement } else { old };
            self.record(rax_contracts::MemAccess::Write, vaddr, 8, wb.0);
            self.record(
                rax_contracts::MemAccess::Write,
                vaddr.wrapping_add(8),
                8,
                wb.1,
            );
            return Ok((old, ok));
        }

        // Slow path: MMIO or WriteWatch-observed RAM.
        let _stripe = atomic_ram::lock_split_stripes(paddr as usize, 16);
        let old = self.read_aligned_u64_pair(vaddr, sregs)?;
        let ok = old == expected;
        let wb = if ok { replacement } else { old };
        self.write_aligned_u64_pair(vaddr, wb.0, wb.1, sregs)?;
        fence(Ordering::SeqCst);
        Ok((old, ok))
    }

    /// Perform an architectural `CMPccXADD` on 4 or 8 bytes at `vaddr`.
    /// `predicate(old_value)` decides whether `addend` is added to `old_value`.
    /// Returns `(old_value, condition_matched)`.
    pub(crate) fn atomic_cmpccxadd_mem<F>(
        &mut self,
        vaddr: u64,
        size: u8,
        addend: u64,
        sregs: &SystemRegisters,
        mut predicate: F,
    ) -> Result<(u64, bool)>
    where
        F: FnMut(u64) -> bool,
    {
        debug_assert!(matches!(size, 4 | 8));
        self.check_alignment(vaddr, u64::from(size), MemoryAccessKind::Write, sregs)?;
        self.note_smc(vaddr);
        if size > 1 {
            self.note_smc(vaddr.wrapping_add(u64::from(size - 1)));
        }

        if (vaddr & 0xFFF) + u64::from(size) <= 4096 {
            let paddr = self.translate(vaddr, AccessType::Write, sregs)?;
            if let Some(ptr) = self.ram_atomic_ptr(paddr, size) {
                let (old, matched) = unsafe {
                    atomic_ram::atomic_cond_add_le_ptr(
                        ptr as *mut u8,
                        usize::from(size),
                        addend,
                        Ordering::SeqCst,
                        &mut predicate,
                    )
                };
                self.memory_domain.notify_host_write(ptr, usize::from(size));
                self.notify_code_write(ptr, usize::from(size));
                let mask = if size == 8 {
                    u64::MAX
                } else {
                    u64::from(u32::MAX)
                };
                let written = if matched {
                    old.wrapping_add(addend) & mask
                } else {
                    old & mask
                };
                self.record(rax_contracts::MemAccess::Read, vaddr, size, old);
                self.record(rax_contracts::MemAccess::Write, vaddr, size, written);
                return Ok((old, matched));
            }
        }

        // Slow path: page-crossing, MMIO, or WriteWatch-observed RAM.
        // Read before preflighting write permissions so an unmapped backing
        // fault preserves `MemoryAccessKind::Read` identity.
        let p0 = self.translate(vaddr, AccessType::Read, sregs)?;
        let _stripe = atomic_ram::lock_split_stripes(p0 as usize, usize::from(size));
        let mut buf = [0u8; 8];
        self.read(vaddr, &mut buf[..usize::from(size)], sregs)?;
        self.preflight_operand_write(vaddr, usize::from(size), sregs)?;
        let mask = if size == 8 {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        };
        let old = u64::from_le_bytes(buf) & mask;
        let matched = predicate(old);
        let new = if matched {
            old.wrapping_add(addend) & mask
        } else {
            old
        };
        self.write(vaddr, &new.to_le_bytes()[..usize::from(size)], sregs)?;
        fence(Ordering::SeqCst);
        Ok((old, matched))
    }
}
