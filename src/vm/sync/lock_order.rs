//! Global 12-tier lock-rank discipline and debug-mode inversion detector.
//!
//! All locks acquired across RAX's multithreaded VM, device, memory, JIT, and
//! user-mode paths MUST obey strictly ascending [`LockRank`] order (or equal
//! rank only when explicitly ordered by canonical key, such as ascending CPU
//! ID, ascending host address, or ascending stripe index).
//!
//! In debug and test builds (`cfg(any(debug_assertions, test))`), acquiring a
//! [`RankedMutex`] or [`RankedRwLock`] out of rank order panics immediately
//! with the full held-lock stack. In release builds without `debug_assertions`,
//! the rank wrapper compiles down to a zero-overhead `Mutex` / `RwLock`.

use std::ops::{Deref, DerefMut};
use std::sync::{
    LockResult, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
    TryLockError, TryLockResult,
};

/// Canonical global lock ranks across all RAX subsystems.
///
/// Lower numeric values MUST be acquired BEFORE higher numeric values.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LockRank {
    /// Tier 0: Process-wide fork / exec / VM teardown lifecycle serialization.
    ForkExecLifecycle = 0,
    /// Tier 1: Stop-the-world [`crate::vm::sync::QuiesceBarrier`] exclusive owner.
    Quiesce = 1,
    /// Tier 2: AddressSpace VMA/Extents or VMM topology/membership locks.
    AddressSpaceOrTopology = 2,
    /// Tier 3: Bus or PCI topology routing `RwLock`.
    BusTopology = 3,
    /// Tier 4: Individual device models (PL011, PCI endpoints, PC devices, AsyncIoPool).
    DeviceModel = 4,
    /// Tier 5: Shared interrupt controllers (IOAPIC, GICD, PLIC, PIC).
    SharedIrqController = 5,
    /// Tier 6: Per-CPU interrupt controllers (LAPIC[0..N], GICR[0..N], CLINT).
    PerCpuController = 6,
    /// Tier 7: User-mode sync wait buckets (futex, ulock, psynch, WaitOnAddress).
    SyncBucket = 7,
    /// Tier 8: Shared JIT `CodeCache`, `CodePageDirectory`, or `ExecSlab`.
    CodeCacheOrSlab = 8,
    /// Tier 9: `MemoryDomain` reservation stripes or split-lock atomic stripes.
    MemoryStripe = 9,
    /// Tier 10: Individual exclusive `Monitor` slot lock.
    MonitorSlot = 10,
    /// Tier 11: Leaf observability sinks, EBR retirement bags, or waiter condvars.
    Leaf = 11,
}

#[cfg(any(debug_assertions, test))]
mod tracker {
    use super::LockRank;
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug)]
    struct HeldLock {
        rank: LockRank,
        key: u64,
        name: &'static str,
    }

    thread_local! {
        static HELD_LOCKS: RefCell<Vec<HeldLock>> = const { RefCell::new(Vec::new()) };
    }

    pub(super) struct RankToken {
        rank: LockRank,
        key: u64,
        name: &'static str,
    }

    impl RankToken {
        #[inline]
        pub(super) fn acquire(rank: LockRank, key: u64, name: &'static str) -> Self {
            HELD_LOCKS.with(|stack| {
                let mut held = stack.borrow_mut();
                if let Some(&top) = held.last() {
                    let valid = rank > top.rank || (rank == top.rank && key > top.key);
                    assert!(
                        valid,
                        "RAX lock-rank violation: attempting to acquire `{name}` \
                         (rank {:?}={}, key {key:#x}) while holding `{}` \
                         (rank {:?}={}, key {:#x}); full held stack: {:?}",
                        rank,
                        rank as u8,
                        top.name,
                        top.rank,
                        top.rank as u8,
                        top.key,
                        *held,
                    );
                }
                held.push(HeldLock { rank, key, name });
            });
            Self { rank, key, name }
        }
    }

    impl Drop for RankToken {
        fn drop(&mut self) {
            HELD_LOCKS.with(|stack| {
                let mut held = stack.borrow_mut();
                // Allow out-of-order release (common with Rust guard drops),
                // removing the topmost matching entry.
                if let Some(pos) = held
                    .iter()
                    .rposition(|e| e.rank == self.rank && e.key == self.key && e.name == self.name)
                {
                    held.remove(pos);
                }
            });
        }
    }

    /// Record a manually managed lock acquisition in debug/test builds.
    #[inline]
    pub fn track(rank: LockRank, key: u64, name: &'static str) -> RankGuard {
        RankGuard(Some(RankToken::acquire(rank, key, name)))
    }

    /// RAII guard for manually tracked raw `Mutex` / `RwLock` acquisitions.
    pub struct RankGuard(Option<RankToken>);
}

#[cfg(not(any(debug_assertions, test)))]
mod tracker {
    use super::LockRank;

    pub(super) struct RankToken;

    impl RankToken {
        #[inline(always)]
        pub(super) fn acquire(_rank: LockRank, _key: u64, _name: &'static str) -> Self {
            Self
        }
    }

    #[inline(always)]
    pub fn track(_rank: LockRank, _key: u64, _name: &'static str) -> RankGuard {
        RankGuard
    }

    pub struct RankGuard;
}

pub use tracker::{RankGuard, track};

/// `Mutex<T>` annotated with a [`LockRank`] and tie-breaker key.
#[derive(Debug)]
pub struct RankedMutex<T> {
    inner: Mutex<T>,
    rank: LockRank,
    key: u64,
    name: &'static str,
}

pub struct RankedMutexGuard<'a, T> {
    guard: MutexGuard<'a, T>,
    _token: tracker::RankToken,
}

impl<T> Deref for RankedMutexGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl<T> DerefMut for RankedMutexGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl<T> RankedMutex<T> {
    #[inline]
    pub const fn new(value: T, rank: LockRank, key: u64, name: &'static str) -> Self {
        Self {
            inner: Mutex::new(value),
            rank,
            key,
            name,
        }
    }

    #[inline]
    pub fn lock(&self) -> LockResult<RankedMutexGuard<'_, T>> {
        let token = tracker::RankToken::acquire(self.rank, self.key, self.name);
        match self.inner.lock() {
            Ok(guard) => Ok(RankedMutexGuard {
                guard,
                _token: token,
            }),
            Err(poison) => Err(PoisonError::new(RankedMutexGuard {
                guard: poison.into_inner(),
                _token: token,
            })),
        }
    }

    #[inline]
    pub fn try_lock(&self) -> TryLockResult<RankedMutexGuard<'_, T>> {
        match self.inner.try_lock() {
            Ok(guard) => {
                let token = tracker::RankToken::acquire(self.rank, self.key, self.name);
                Ok(RankedMutexGuard {
                    guard,
                    _token: token,
                })
            }
            Err(TryLockError::WouldBlock) => Err(TryLockError::WouldBlock),
            Err(TryLockError::Poisoned(poison)) => {
                let token = tracker::RankToken::acquire(self.rank, self.key, self.name);
                Err(TryLockError::Poisoned(PoisonError::new(RankedMutexGuard {
                    guard: poison.into_inner(),
                    _token: token,
                })))
            }
        }
    }

    #[inline]
    pub fn get_mut(&mut self) -> LockResult<&mut T> {
        self.inner.get_mut()
    }

    #[inline]
    pub fn clear_poison(&self) {
        self.inner.clear_poison();
    }
}

/// `RwLock<T>` annotated with a [`LockRank`] and tie-breaker key.
#[derive(Debug)]
pub struct RankedRwLock<T> {
    inner: RwLock<T>,
    rank: LockRank,
    key: u64,
    name: &'static str,
}

pub struct RankedRwLockReadGuard<'a, T> {
    guard: RwLockReadGuard<'a, T>,
    _token: tracker::RankToken,
}

pub struct RankedRwLockWriteGuard<'a, T> {
    guard: RwLockWriteGuard<'a, T>,
    _token: tracker::RankToken,
}

impl<T> Deref for RankedRwLockReadGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl<T> Deref for RankedRwLockWriteGuard<'_, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl<T> DerefMut for RankedRwLockWriteGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl<T> RankedRwLock<T> {
    #[inline]
    pub const fn new(value: T, rank: LockRank, key: u64, name: &'static str) -> Self {
        Self {
            inner: RwLock::new(value),
            rank,
            key,
            name,
        }
    }

    #[inline]
    pub fn read(&self) -> LockResult<RankedRwLockReadGuard<'_, T>> {
        let token = tracker::RankToken::acquire(self.rank, self.key, self.name);
        match self.inner.read() {
            Ok(guard) => Ok(RankedRwLockReadGuard {
                guard,
                _token: token,
            }),
            Err(poison) => Err(PoisonError::new(RankedRwLockReadGuard {
                guard: poison.into_inner(),
                _token: token,
            })),
        }
    }

    #[inline]
    pub fn write(&self) -> LockResult<RankedRwLockWriteGuard<'_, T>> {
        let token = tracker::RankToken::acquire(self.rank, self.key, self.name);
        match self.inner.write() {
            Ok(guard) => Ok(RankedRwLockWriteGuard {
                guard,
                _token: token,
            }),
            Err(poison) => Err(PoisonError::new(RankedRwLockWriteGuard {
                guard: poison.into_inner(),
                _token: token,
            })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascending_ranks_and_keys_succeed() {
        let bus = RankedRwLock::new(1u32, LockRank::BusTopology, 0, "bus");
        let dev = RankedMutex::new(2u32, LockRank::DeviceModel, 0, "dev");
        let stripe0 = RankedMutex::new(3u32, LockRank::MemoryStripe, 0, "stripe0");
        let stripe1 = RankedMutex::new(4u32, LockRank::MemoryStripe, 1, "stripe1");

        let _b = bus.read().unwrap();
        let _d = dev.lock().unwrap();
        let _s0 = stripe0.lock().unwrap();
        let _s1 = stripe1.lock().unwrap();
    }

    #[test]
    #[should_panic(expected = "RAX lock-rank violation")]
    fn descending_rank_panics_in_debug() {
        let high = RankedMutex::new(1u32, LockRank::MemoryStripe, 0, "stripe");
        let low = RankedMutex::new(2u32, LockRank::DeviceModel, 0, "device");

        let _h = high.lock().unwrap();
        let _l = low.lock().unwrap();
    }

    #[test]
    #[should_panic(expected = "RAX lock-rank violation")]
    fn same_rank_descending_key_panics_in_debug() {
        let stripe1 = RankedMutex::new(1u32, LockRank::MemoryStripe, 1, "stripe1");
        let stripe0 = RankedMutex::new(2u32, LockRank::MemoryStripe, 0, "stripe0");

        let _s1 = stripe1.lock().unwrap();
        let _s0 = stripe0.lock().unwrap();
    }
}
