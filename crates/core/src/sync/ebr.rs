//! Zero-dependency Epoch-Based Reclamation (EBR / QSBR) for lock-free readers.
//!
//! Used by:
//! 1. `ExecSlab` (SMIR JIT): deferring reclamation of invalidated executable
//!    code blocks until every executing vCPU passes a quiescent point.
//! 2. `user::mm::AddressSpace`: deferring `FrameArena::free` and extent `munmap`
//!    after `munmap`/`mprotect`/`mremap`/COW until all sibling host threads
//!    have flushed their JIT fast-TLBs and left their pinned read epochs.
//!
//! Design:
//! - Three circular retirement bags indexed by `epoch % 3`.
//! - Each participating thread registers a cache-line-padded [`AtomicU64`] slot
//!   storing either `UNPINNED` (`u64::MAX`) or the global epoch observed at pin.
//! - Reclaiming bag `(global_epoch - 2) % 3` is sound as soon as every live
//!   participant slot is either `UNPINNED` or `>= global_epoch - 1` (standard
//!   3-epoch Fraser/Crossbeam EBR invariant).
//! - Space complexity: $O(P)$ slots + deferred closures; pin/unpin is $O(1)$
//!   lock-free.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex};

const UNPINNED: u64 = u64::MAX;

#[repr(align(64))]
struct ParticipantSlot {
    epoch: AtomicU64,
    active: AtomicUsize,
}

impl ParticipantSlot {
    fn new() -> Self {
        Self {
            epoch: AtomicU64::new(UNPINNED),
            active: AtomicUsize::new(1),
        }
    }
}

type DeferredFn = Box<dyn FnOnce() + Send + 'static>;

/// Shared epoch reclamation domain.
pub struct EpochDomain {
    global_epoch: AtomicU64,
    participant_count: AtomicUsize,
    slots: Mutex<Vec<Arc<ParticipantSlot>>>,
    bags: [Mutex<Vec<DeferredFn>>; 3],
    advance_lock: Mutex<()>,
}

impl std::fmt::Debug for EpochDomain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EpochDomain")
            .field("global_epoch", &self.global_epoch.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Default for EpochDomain {
    fn default() -> Self {
        Self::new()
    }
}

impl EpochDomain {
    pub fn new() -> Self {
        Self {
            global_epoch: AtomicU64::new(2),
            participant_count: AtomicUsize::new(0),
            slots: Mutex::new(Vec::new()),
            bags: [
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
                Mutex::new(Vec::new()),
            ],
            advance_lock: Mutex::new(()),
        }
    }

    /// Fast O(1) lock-free check for whether any concurrent reader threads are
    /// currently registered with this domain.
    #[inline]
    pub fn has_participants(&self) -> bool {
        self.participant_count.load(Ordering::Acquire) > 0
    }

    /// Register a long-lived reader thread (e.g. a vCPU or user-mode worker).
    pub fn register(self: &Arc<Self>) -> EpochParticipant {
        let slot = Arc::new(ParticipantSlot::new());
        {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slots.retain(|s| s.active.load(Ordering::Acquire) != 0);
            slots.push(slot.clone());
        }
        self.participant_count.fetch_add(1, Ordering::AcqRel);
        EpochParticipant {
            domain: self.clone(),
            slot,
        }
    }

    /// Schedule `f` to run only after all currently pinned readers have
    /// unpinned or advanced past the current epoch.
    pub fn defer<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let e = self.global_epoch.load(Ordering::Acquire);
        {
            let mut bag = self.bags[(e % 3) as usize]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            bag.push(Box::new(f));
        }
        self.try_advance();
    }

    /// Attempt to advance the global epoch and execute any safely reclaimable
    /// deferred callbacks outside internal locks. Returns the number of
    /// callbacks executed.
    pub fn try_advance(&self) -> usize {
        let Ok(_adv) = self.advance_lock.try_lock() else {
            return 0;
        };
        self.advance_locked()
    }

    /// Force-advance as far as currently unpinned/caught-up readers permit.
    /// Useful after a `QuiesceBarrier` or before shutdown/checkpoint.
    pub fn collect_all(&self) -> usize {
        let _adv = self
            .advance_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut total = 0;
        for _ in 0..3 {
            let ran = self.advance_locked();
            total += ran;
            if ran == 0 && !self.has_pending_bags() {
                break;
            }
        }
        total
    }

    fn has_pending_bags(&self) -> bool {
        self.bags.iter().any(|b| {
            !b.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
        })
    }

    fn advance_locked(&self) -> usize {
        let current = self.global_epoch.load(Ordering::Acquire);
        // Ensure our scan of participant epochs happens after any prior
        // pointer unpublishing by the caller.
        fence(Ordering::SeqCst);

        let all_caught_up = {
            let mut slots = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slots.retain(|s| s.active.load(Ordering::Acquire) != 0);
            slots.iter().all(|s| {
                let pe = s.epoch.load(Ordering::Acquire);
                pe == UNPINNED || pe >= current
            })
        };

        if !all_caught_up {
            return 0;
        }

        let next = current.wrapping_add(1);
        self.global_epoch.store(next, Ordering::Release);

        // Bag `(next - 2) % 3` (which is `(current - 1) % 3`) was populated
        // strictly before every live reader observed `current`, so no live
        // reader can still hold a reference to objects in that bag.
        let reclaim_idx = ((next.wrapping_sub(2)) % 3) as usize;
        let to_run: Vec<DeferredFn> = {
            let mut bag = self.bags[reclaim_idx]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *bag)
        };

        let count = to_run.len();
        for f in to_run {
            f();
        }
        count
    }
}

impl Drop for EpochDomain {
    fn drop(&mut self) {
        // When the final `Arc<EpochDomain>` drops, all participants are gone;
        // drain every remaining retirement bag cleanly.
        for bag in &self.bags {
            let items: Vec<DeferredFn> = {
                let mut g = bag
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                std::mem::take(&mut *g)
            };
            for f in items {
                f();
            }
        }
    }
}

/// Per-thread participant handle for [`EpochDomain`].
pub struct EpochParticipant {
    domain: Arc<EpochDomain>,
    slot: Arc<ParticipantSlot>,
}

impl EpochParticipant {
    /// Pin the calling thread into the current epoch. While [`EpochGuard`] is
    /// alive, no object deferred via [`EpochDomain::defer`] during or after
    /// this pin can be reclaimed.
    #[inline]
    pub fn pin(&self) -> EpochGuard<'_> {
        let e = self.domain.global_epoch.load(Ordering::Relaxed);
        self.slot.epoch.store(e, Ordering::Relaxed);
        // Full fence ensures the pinned epoch is visible before any subsequent
        // lock-free loads of shared pointers (Dekker pair with advance_locked).
        fence(Ordering::SeqCst);
        EpochGuard { participant: self }
    }

    /// Quiescent-point heartbeat: unpins and re-pins if convenient, or advances
    /// global reclamation if no readers lag.
    #[inline]
    pub fn try_collect(&self) {
        let _ = self.domain.try_advance();
    }
}

impl Drop for EpochParticipant {
    fn drop(&mut self) {
        self.slot.epoch.store(UNPINNED, Ordering::Release);
        self.slot.active.store(0, Ordering::Release);
        self.domain.participant_count.fetch_sub(1, Ordering::AcqRel);
    }
}

/// RAII pin guard for an [`EpochParticipant`].
pub struct EpochGuard<'a> {
    participant: &'a EpochParticipant,
}

impl Drop for EpochGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.participant
            .slot
            .epoch
            .store(UNPINNED, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_reader_blocks_reclamation_until_unpin() {
        let domain = Arc::new(EpochDomain::new());
        let reader = domain.register();
        let freed = Arc::new(AtomicUsize::new(0));

        let guard = reader.pin();
        let f = freed.clone();
        domain.defer(move || {
            f.fetch_add(1, Ordering::SeqCst);
        });

        // Must NOT reclaim while reader holds the epoch guard.
        for _ in 0..5 {
            domain.collect_all();
        }
        assert_eq!(freed.load(Ordering::SeqCst), 0);

        drop(guard);
        domain.collect_all();
        assert_eq!(freed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn concurrent_readers_and_writers_reclaim_everything_safely() {
        let domain = Arc::new(EpochDomain::new());
        let freed = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let mut readers = Vec::new();
        for _ in 0..4 {
            let d = domain.clone();
            let dn = done.clone();
            readers.push(std::thread::spawn(move || {
                let p = d.register();
                while !dn.load(Ordering::Relaxed) {
                    let _g = p.pin();
                    std::hint::spin_loop();
                }
            }));
        }

        for _ in 0..500 {
            let f = freed.clone();
            domain.defer(move || {
                f.fetch_add(1, Ordering::Relaxed);
            });
        }

        done.store(true, Ordering::Release);
        for r in readers {
            r.join().unwrap();
        }
        domain.collect_all();
        assert_eq!(freed.load(Ordering::SeqCst), 500);
    }
}
