//! Read-modify-write operations on RAM.
//!
//! Plain stores of other processors take no lock, so an operation that reads
//! and writes a location has to be one host atomic access, or keep the stores
//! out in between.
use super::{MemoryDomain, Monitor, PhysicalReservation, SlotEntry};
use super::{preflight_read, preflight_write};
use crate::atomic_ram::{
    atomic_cas_128_le_ptr, atomic_cas_le_ptr, atomic_load_le_ptr, contiguous_host_ptr,
};
use crate::riscv::{AtomicOp, MemError, MemResult};
use std::sync::atomic::Ordering;
use vm_memory::GuestMemoryMmap;

/// Apply `operation` to `size` bytes at `host` as one access. Returns the old
/// value and whether a new one was stored.
///
/// # Safety
/// `host` is a multiple of `size` and points to that many bytes of live RAM.
/// `operation` accepts `size`, which is 1, 2, 4, 8 or 16.
unsafe fn exchange(host: *mut u8, size: u8, operation: AtomicOp) -> (u128, bool) {
    if let (
        16,
        AtomicOp::CompareExchange {
            expected,
            replacement,
        },
    ) = (size, operation)
    {
        let halves = |value: u128| (value as u64, (value >> 64) as u64);
        // SAFETY: The caller guarantees alignment and extent.
        let ((low, high), stored) =
            unsafe { atomic_cas_128_le_ptr(host, halves(expected), halves(replacement)) };
        return (u128::from(low) | u128::from(high) << 64, stored);
    }
    let width = usize::from(size);
    // SAFETY: The caller guarantees alignment and extent.
    let mut old = unsafe { atomic_load_le_ptr(host, width, Ordering::Relaxed) };
    loop {
        let Some(new) = operation.replacement(u128::from(old), size) else {
            return (u128::from(old), false);
        };
        // SAFETY: As above.
        let (seen, stored) = unsafe {
            atomic_cas_le_ptr(
                host,
                width,
                old,
                new as u64,
                Ordering::SeqCst,
                Ordering::Relaxed,
            )
        };
        if stored {
            return (u128::from(old), true);
        }
        old = seen;
    }
}

impl MemoryDomain {
    /// The pages of at most 16 bytes at `address`.
    pub(super) fn spanned_pages(&self, address: u64, size: usize) -> Option<PhysicalReservation> {
        const PAGE_MASK: usize = !0xfff;
        let mut pages = PhysicalReservation {
            logical: super::Reservation { address, size: 1 },
            granule: 1,
            granules: [0; 16],
            count: 0,
        };
        for offset in 0..size as u64 {
            let host = Self::physical_address(&self._backing, address.checked_add(offset)?)?;
            let known = &pages.granules[..usize::from(pages.count)];
            if !known
                .iter()
                .any(|granule| granule & PAGE_MASK == host & PAGE_MASK)
            {
                *pages.granules.get_mut(usize::from(pages.count))? = host;
                pages.count += 1;
            }
        }
        Some(pages)
    }

    /// Send every reported store to `pages` to the locks of the domain while
    /// the result is alive. The caller holds these locks.
    pub(super) fn exclude_stores(&self, pages: PhysicalReservation) -> SlotEntry {
        let trackers = self.allocations.iter();
        let slot = SlotEntry::new(trackers.map(|a| (a.key, a.trackers.clone())).collect());
        slot.set(Some(pages));
        slot
    }
}

impl Monitor {
    pub fn atomic(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        size: u8,
        operation: AtomicOp,
    ) -> MemResult<u128> {
        operation.validate(address, size)?;
        self.modify(memory, address, size, operation)
    }

    /// Add to a number of 1, 2, 4 or 8 bytes. It can have any alignment.
    pub fn atomic_add(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        size: u8,
        addend: u64,
    ) -> MemResult<()> {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err(MemError::OutOfBounds {
                addr: address,
                size: usize::from(size),
            });
        }
        self.modify(memory, address, size, AtomicOp::Add(addend))
            .map(drop)
    }

    /// Perform an operation that accepts `size`.
    fn modify(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        size: u8,
        operation: AtomicOp,
    ) -> MemResult<u128> {
        let length = usize::from(size);
        let refused = MemError::OutOfBounds {
            addr: address,
            size: length,
        };
        // Admission cannot perform a device callback or mutate RAM. Both
        // permissions apply even when a Zacas comparison later misses.
        preflight_read(memory, address, length).map_err(|_| refused)?;
        preflight_write(memory, address, length).map_err(|_| refused)?;
        let host = contiguous_host_ptr(memory, address, length)
            .filter(|&host| (host as usize).is_multiple_of(length));
        let old = match host {
            Some(host) => self.exchange_reported(host, size, operation),
            None => self.exchange_locked(memory, address, size, operation),
        };
        let old = old.ok_or(refused)?;
        self.domain.notify_code_pages(memory, address, length);
        self.count_report(memory, address);
        Ok(old)
    }

    /// Perform `operation` with one host access.
    fn exchange_reported(&self, host: *mut u8, size: u8, operation: AtomicOp) -> Option<u128> {
        let (address, length) = (host as usize, usize::from(size));
        if let Some(_writer) = self.domain.begin_unobserved_write(address, length) {
            // SAFETY: The operation accepts `size`, and `modify` checked that
            // as many aligned bytes of RAM, which the domain keeps mapped,
            // begin at `host`.
            return Some(unsafe { exchange(host, size, operation) }.0);
        }
        let mut wakes = Vec::new();
        let old = {
            let mut guards = self.domain.lock();
            // Compiled code could store between the exchange and its report.
            guards.close_granules_at(address, length);
            // SAFETY: As above.
            let (old, stored) = unsafe { exchange(host, size, operation) };
            if stored {
                self.domain.invalidate_physical_collecting(
                    &mut guards,
                    address,
                    length,
                    &mut wakes,
                );
            }
            old
        };
        super::notify_invalidated_kicks(wakes);
        Some(old)
    }

    /// Perform `operation` on bytes that one host access cannot reach.
    fn exchange_locked(
        &self,
        memory: &GuestMemoryMmap,
        address: u64,
        size: u8,
        operation: AtomicOp,
    ) -> Option<u128> {
        let length = usize::from(size);
        let pages = self.domain.spanned_pages(address, length)?;
        let mut wakes = Vec::new();
        let old = {
            let mut guards = self.domain.lock_reporting(Some(&self.slot), &pages);
            guards.close_pages_of(&pages);
            let _excluded = self.domain.exclude_stores(pages);
            let mut bytes = [0; 16];
            super::atomic_ram::read_bytes_relaxed(memory, address, &mut bytes[..length]).ok()?;
            let old = u128::from_le_bytes(bytes);
            if let Some(new) = operation.replacement(old, size) {
                self.domain
                    .invalidate_collecting(&mut guards, address, length, &mut wakes);
                let new = new.to_le_bytes();
                super::atomic_ram::write_bytes_relaxed(memory, address, &new[..length]).ok()?;
            }
            old
        };
        super::notify_invalidated_kicks(wakes);
        Some(old)
    }
}

#[cfg(test)]
mod tests {
    use super::super::write_watch::gate::without_watches;
    use super::*;
    use std::sync::atomic::AtomicBool;
    use vm_memory::GuestAddress;

    /// Compare a counter in the lower half of a word, which stores advance, with
    /// what the storing processor reads back while `count` adds to the upper
    /// half with atomic operations. Returns the number of lost stores.
    fn lost_stores(memory: &GuestMemoryMmap, word: u64, count: impl Fn() + Sync) -> u32 {
        const ROUNDS: u16 = 20_000;
        let domain = MemoryDomain::for_memory(memory);
        let running = AtomicBool::new(true);
        std::thread::scope(|scope| {
            let owner = scope.spawn(|| {
                let mut lost = 0;
                for owner in 1..=ROUNDS {
                    domain.write(memory, word, &owner.to_le_bytes()).unwrap();
                    let mut seen = [0; 2];
                    crate::atomic_ram::read_bytes_relaxed(memory, word, &mut seen).unwrap();
                    lost += u32::from(u16::from_le_bytes(seen) != owner);
                }
                running.store(false, Ordering::Release);
                lost
            });
            while running.load(Ordering::Acquire) {
                count();
            }
            owner.join().unwrap()
        })
    }

    #[test]
    fn atomics_do_not_undo_concurrent_stores_to_the_same_word() {
        // The second word crosses two regions, which are not adjacent in host
        // memory.
        let ranges = [(GuestAddress(0), 0x1002), (GuestAddress(0x1002), 0x1000)];
        let memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        let monitor = MemoryDomain::for_memory(&memory).register();
        for word in [0x80, 0x1000] {
            let lost = lost_stores(&memory, word, || {
                let ticket = AtomicOp::Add(1 << 16);
                monitor.atomic(&memory, word, 4, ticket).unwrap();
            });
            assert_eq!(lost, 0, "{word:#x}");
        }
    }

    #[test]
    fn additions_with_any_alignment_are_atomic() {
        const ADDITIONS: u64 = 5000;
        let ranges = [(GuestAddress(0), 0x1002), (GuestAddress(0x1002), 0x1000)];
        let memory = GuestMemoryMmap::from_ranges(&ranges).unwrap();
        let domain = MemoryDomain::for_memory(&memory);
        for (address, size) in [(0x80, 2), (0x91, 2), (0x1001, 2), (0xa4, 4), (0xb3, 4)] {
            std::thread::scope(|scope| {
                for _ in 0..2 {
                    scope.spawn(|| {
                        let monitor = domain.register();
                        for _ in 0..ADDITIONS {
                            monitor.atomic_add(&memory, address, size, 0x101).unwrap();
                        }
                    });
                }
            });
            let mut sum = [0; 8];
            let bytes = &mut sum[..usize::from(size)];
            crate::atomic_ram::read_bytes_relaxed(&memory, address, bytes).unwrap();
            let expected = 2 * ADDITIONS * 0x101 & (1 << (8 * size)) - 1;
            assert_eq!(u64::from_le_bytes(sum), expected, "{size} at {address:#x}");
        }
        let monitor = domain.register();
        assert!(monitor.atomic_add(&memory, 0x80, 3, 1).is_err());
        assert!(monitor.atomic_add(&memory, 0x2001, 2, 1).is_err());
    }

    /// Reports of atomic additions let the processors store to the page
    /// directly again.
    #[test]
    fn additions_do_not_keep_a_page_in_the_reporting_mode() {
        let _gate = without_watches();
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap();
        let domain = MemoryDomain::for_memory(&memory);
        let monitors = [domain.register(), domain.register()];
        let page = contiguous_host_ptr(&memory, 0x1000, 1).unwrap() as usize;
        monitors[0].begin_direct_stores();
        assert!(monitors[0].admits_direct_stores(page));
        monitors[0].end_direct_stores();
        monitors[1].read_exclusive(&memory, 0x1000, 4).unwrap();
        monitors[1].clear();
        monitors[0].begin_direct_stores();
        assert!(!monitors[0].admits_direct_stores(page));
        for _ in 0..256 {
            monitors[0].atomic_add(&memory, 0x1010, 2, 1).unwrap();
        }
        assert!(monitors[0].admits_direct_stores(page));
    }

    #[test]
    fn device_operations_do_not_undo_concurrent_stores_to_the_same_word() {
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap();
        let domain = MemoryDomain::for_memory(&memory);
        let lost = lost_stores(&memory, 0x80, || {
            let ticket = crate::mmio::MmioRmwOp::Add {
                value: 1 << 16,
                carry: false,
            };
            domain.read_modify_write(&memory, 0x80, 4, ticket).unwrap();
        });
        assert_eq!(lost, 0);
    }

    #[test]
    fn wide_comparisons_return_the_old_value_and_store_on_a_match() {
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap();
        let monitor = MemoryDomain::for_memory(&memory).register();
        let first = u128::from_le_bytes(std::array::from_fn(|index| index as u8));
        let mut memory_value = 0;
        for (expected, replacement) in [(0, first), (1, 7), (first, !first), (first, 3)] {
            let operation = AtomicOp::CompareExchange {
                expected,
                replacement,
            };
            let old = monitor.atomic(&memory, 0x40, 16, operation).unwrap();
            assert_eq!(old, memory_value);
            if old == expected {
                memory_value = replacement;
            }
            let mut bytes = [0; 16];
            monitor.read(&memory, 0x40, &mut bytes).unwrap();
            assert_eq!(u128::from_le_bytes(bytes), memory_value);
        }
    }
}
