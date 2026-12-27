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
//! - [`EpochDomain::synchronize`] waits for the readers that are pinned at the
//!   time, as a TLB shootdown waits for the processors that it has interrupted.
//! - Space complexity: $O(P)$ slots + deferred closures; pin/unpin is $O(1)$
//!   lock-free.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::kick::VcpuKick;

const UNPINNED: u64 = u64::MAX;

#[repr(align(64))]
struct ParticipantSlot {
    epoch: AtomicU64,
    active: AtomicUsize,
    /// Pinned sections so far.
    pins: AtomicU64,
    /// [`thread_mark`] of the thread that has pinned last.
    thread: AtomicUsize,
    /// See [`EpochParticipant::set_kick`].
    kick: Mutex<Option<Arc<VcpuKick>>>,
}

impl ParticipantSlot {
    fn new() -> Self {
        Self {
            epoch: AtomicU64::new(UNPINNED),
            active: AtomicUsize::new(1),
            pins: AtomicU64::new(0),
            thread: AtomicUsize::new(0),
            kick: Mutex::new(None),
        }
    }
}

/// A number that no other living thread has.
fn thread_mark() -> usize {
    thread_local!(static MARK: Cell<u8> = const { Cell::new(0) });
    MARK.with(|mark| std::ptr::from_ref(mark).addr())
}

/// A pinned section for which [`EpochDomain::synchronize`] waits.
struct PinnedReader {
    slot: Arc<ParticipantSlot>,
    pins: u64,
    kick: Option<Arc<VcpuKick>>,
}

impl PinnedReader {
    fn wait(&self, request: u32) {
        /// Iterations without a call of the host. A guest that runs answers
        /// after its next branch.
        const SPINS: u32 = 2000;
        const YIELDS: u32 = SPINS + 100;
        let mut tries = 0u32;
        while self.is_pinned() && !self.has_answered(request) {
            tries = tries.saturating_add(1);
            match tries {
                ..=SPINS => std::hint::spin_loop(),
                ..=YIELDS => std::thread::yield_now(),
                _ => std::thread::sleep(Duration::from_micros(20)),
            }
        }
    }

    fn is_pinned(&self) -> bool {
        self.slot.epoch.load(Ordering::Acquire) != UNPINNED
            && self.slot.pins.load(Ordering::Acquire) == self.pins
    }

    fn has_answered(&self, request: u32) -> bool {
        request != 0
            && self
                .kick
                .as_ref()
                .is_some_and(|kick| kick.peek() & request == 0)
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

    /// Wait until no reader depends on what the calling thread has removed or
    /// changed before this call. Each reader that is pinned now has to leave its
    /// pinned section, or to take the bits `request` from its kick, which the
    /// caller has raised before. A reader takes them before it looks at the
    /// shared state again.
    ///
    /// The section of the calling thread itself does not count. The caller must
    /// not hold a lock that a pinned reader waits for.
    pub fn synchronize(&self, request: u32) {
        // Pairs with the fence of `EpochParticipant::pin`: a reader that is not
        // seen as pinned here sees the change.
        fence(Ordering::SeqCst);
        if !self.has_participants() {
            return;
        }
        let own = thread_mark();
        let readers: Vec<PinnedReader> = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .filter_map(|slot| {
                // The count comes before the epoch. A section that begins after this
                // load sees the change, and its new count tells not to wait for it.
                let pins = slot.pins.load(Ordering::Acquire);
                let is_pinned = slot.active.load(Ordering::Acquire) != 0
                    && slot.epoch.load(Ordering::Acquire) != UNPINNED
                    && slot.thread.load(Ordering::Relaxed) != own;
                is_pinned.then(|| PinnedReader {
                    slot: slot.clone(),
                    pins,
                    kick: slot
                        .kick
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone(),
                })
            })
            .collect();
        for reader in readers {
            reader.wait(request);
        }
        // What the readers did before their answers happened before this.
        fence(Ordering::SeqCst);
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
    /// Name the kick of the CPU that runs in the pinned sections. It lets
    /// [`EpochDomain::synchronize`] continue when the CPU has taken a request,
    /// without waiting for the end of the section.
    pub fn set_kick(&self, kick: &Arc<VcpuKick>) {
        let mut current = self
            .slot
            .kick
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !current.as_ref().is_some_and(|old| Arc::ptr_eq(old, kick)) {
            *current = Some(kick.clone());
        }
    }

    /// Pin the calling thread into the current epoch. While [`EpochGuard`] is
    /// alive, no object deferred via [`EpochDomain::defer`] during or after
    /// this pin can be reclaimed.
    #[inline]
    pub fn pin(&self) -> EpochGuard<'_> {
        let slot = &*self.slot;
        slot.thread.store(thread_mark(), Ordering::Relaxed);
        // A thread that waits for the last section takes a new count for its end,
        // and has to see everything that the section did.
        slot.pins.fetch_add(1, Ordering::Release);
        let e = self.domain.global_epoch.load(Ordering::Relaxed);
        // A thread that sees the epoch also sees the count and the mark.
        slot.epoch.store(e, Ordering::Release);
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

    /// Runs `synchronize` on another thread and returns when it waits for the
    /// current section of `reader`.
    fn synchronizing(reader: &EpochParticipant, request: u32) -> std::thread::JoinHandle<()> {
        let domain = reader.domain.clone();
        let waiter = std::thread::spawn(move || domain.synchronize(request));
        // The domain and the reader own the slot, and so does the thread that waits
        // for it. A busy host can start that thread late.
        let start = std::time::Instant::now();
        while Arc::strong_count(&reader.slot) < 3 {
            assert!(start.elapsed() < Duration::from_secs(60), "no wait");
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        waiter
    }

    #[test]
    fn synchronization_waits_for_the_sections_of_the_time_of_the_call() {
        let domain = Arc::new(EpochDomain::new());
        domain.synchronize(0);
        let reader = domain.register();
        let idle = domain.register();
        let other = domain.clone();
        std::thread::spawn(move || other.synchronize(0))
            .join()
            .unwrap();

        let guard = reader.pin();
        // The caller does not wait for itself.
        domain.synchronize(0);
        let waiter = synchronizing(&reader, 0);
        assert!(!waiter.is_finished());
        drop(guard);
        waiter.join().unwrap();

        // A new section of the same reader sees the change.
        let guard = reader.pin();
        let waiter = synchronizing(&reader, 0);
        assert!(!waiter.is_finished());
        drop(guard);
        let _guard = reader.pin();
        waiter.join().unwrap();
        drop(idle);
    }

    /// A reader that leaves one section and enters the next one at once must not
    /// hide the last stores of the first one from the thread that waits.
    #[test]
    fn a_synchronized_change_ends_the_stores_of_earlier_sections() {
        const ROUNDS: u64 = 20_000;
        /// Alone in its cache line, so that a store to it can take longer than
        /// one to the slot of the reader.
        #[repr(align(128))]
        struct Cell(AtomicU64);

        let domain = Arc::new(EpochDomain::new());
        let is_open = Arc::new(Cell(AtomicU64::new(0)));
        let value = Arc::new(Cell(AtomicU64::new(0)));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..2)
            .map(|_| {
                let reader = domain.register();
                let (is_open, value, done) = (is_open.clone(), value.clone(), done.clone());
                std::thread::spawn(move || {
                    let mut stored = 0;
                    while !done.load(Ordering::Relaxed) {
                        let _guard = reader.pin();
                        if is_open.0.load(Ordering::Relaxed) != 0 {
                            stored += 1;
                            value.0.store(stored, Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        for round in 0..ROUNDS {
            is_open.0.store(1, Ordering::Relaxed);
            for _ in 0..round % 64 {
                std::hint::spin_loop();
            }
            is_open.0.store(0, Ordering::Relaxed);
            domain.synchronize(0);
            let last = value.0.load(Ordering::Relaxed);
            for _ in 0..32 {
                std::hint::spin_loop();
                assert_eq!(value.0.load(Ordering::Relaxed), last, "round {round}");
            }
        }
        done.store(true, Ordering::Relaxed);
        for reader in readers {
            reader.join().unwrap();
        }
    }

    #[test]
    fn a_reader_can_answer_without_leaving_its_section() {
        use crate::sync::kick_bits::{SMC, TLB};
        let domain = Arc::new(EpochDomain::new());
        let reader = domain.register();
        let kick = Arc::new(VcpuKick::new());
        reader.set_kick(&kick);
        let guard = reader.pin();

        kick.raise(TLB | SMC);
        let waiter = synchronizing(&reader, TLB | SMC);
        assert!(!waiter.is_finished());
        kick.take(SMC);
        std::thread::sleep(Duration::from_millis(20));
        assert!(!waiter.is_finished(), "one of the requests is open");
        kick.take(TLB);
        waiter.join().unwrap();

        // Without a request, nothing but the end of the section counts.
        let waiter = synchronizing(&reader, 0);
        assert!(!waiter.is_finished());
        drop(guard);
        waiter.join().unwrap();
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
