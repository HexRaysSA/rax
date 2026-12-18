//! Safe-point stop-the-world [`QuiesceBarrier`] for multithreaded VMs and
//! user-mode processes.
//!
//! Used by checkpoint/snapshot capture, GDB all-stop, live memory/device
//! remapping, `execve` (`de_thread`), safe `fork()`, and VM reset.
//!
//! Protocol:
//! - Each participating worker thread registers a [`QuiesceParticipant`] while
//!   alive (unregistering automatically on drop, or marking itself temporarily
//!   inactive while parked outside guest execution).
//! - Calling [`QuiesceBarrier::enter_stop_the_world`] acquires the rank-1
//!   exclusive stop lock, broadcasts [`kick_bits::QUIESCE`] to all registered
//!   participants, and waits until every active peer parks at its safe-point
//!   ([`QuiesceParticipant::poll_safepoint`]).
//! - Re-entrant safety: if a participating thread itself initiates a
//!   stop-the-world request (`caller_is_participant == true`), it excludes
//!   itself from the peer count and parks properly if another participant won
//!   the stop lock first (avoiding mutual deadlock when two vCPUs trigger a
//!   breakpoint or `execve` simultaneously!).

use super::kick::{VcpuKick, kick_bits};
use super::lock_order::{LockRank, RankedMutex, RankedMutexGuard};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

struct BarrierState {
    /// Total participants currently considered "active" (must reach safepoint).
    active: usize,
    /// Number of active participants currently parked inside `park_at_safepoint`.
    parked: usize,
    /// Monotonic stop epoch; incremented when a stop-the-world guard releases.
    epoch: u64,
    /// Registered kicks to wake peers when stop-the-world begins.
    kicks: Vec<Weak<VcpuKick>>,
}

/// Coordinates safe-point pausing across N concurrent vCPU / guest threads.
pub struct QuiesceBarrier {
    /// Serializes exclusive stop-the-world initiators at rank 1.
    exclusive: RankedMutex<()>,
    /// Fast atomic flag polled outside locks on every vCPU loop turn.
    stop_requested: AtomicBool,
    /// Mirrors `state.epoch` for fast diagnostics.
    epoch_atomic: AtomicU64,
    /// Number of nested active participants (fast atomic check).
    active_atomic: AtomicUsize,
    state: Mutex<BarrierState>,
    all_parked_cv: Condvar,
    resume_cv: Condvar,
}

impl std::fmt::Debug for QuiesceBarrier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuiesceBarrier")
            .field(
                "stop_requested",
                &self.stop_requested.load(Ordering::Relaxed),
            )
            .field("epoch", &self.epoch_atomic.load(Ordering::Relaxed))
            .field("active", &self.active_atomic.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Default for QuiesceBarrier {
    fn default() -> Self {
        Self::new()
    }
}

impl QuiesceBarrier {
    pub fn new() -> Self {
        Self {
            exclusive: RankedMutex::new((), LockRank::Quiesce, 0, "quiesce_exclusive"),
            stop_requested: AtomicBool::new(false),
            epoch_atomic: AtomicU64::new(0),
            active_atomic: AtomicUsize::new(0),
            state: Mutex::new(BarrierState {
                active: 0,
                parked: 0,
                epoch: 0,
                kicks: Vec::new(),
            }),
            all_parked_cv: Condvar::new(),
            resume_cv: Condvar::new(),
        }
    }

    /// Fast lock-free check indicating whether a stop-the-world pause is requested.
    #[inline]
    pub fn is_stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }

    /// Current quiesce epoch (monotonically increases after each completed stop).
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch_atomic.load(Ordering::Acquire)
    }

    /// Register a participating worker thread together with its [`VcpuKick`].
    pub fn register(self: &Arc<Self>, kick: Arc<VcpuKick>) -> QuiesceParticipant {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Wait if a stop-the-world is already active before entering the active set.
        while self.stop_requested.load(Ordering::Acquire) {
            st = self
                .resume_cv
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        st.active += 1;
        self.active_atomic.store(st.active, Ordering::Release);
        st.kicks.retain(|w| w.strong_count() > 0);
        st.kicks.push(Arc::downgrade(&kick));
        drop(st);
        QuiesceParticipant {
            barrier: self.clone(),
            kick,
            active: true,
        }
    }

    /// Pause all active participating threads at their safe-points.
    ///
    /// Use this variant from an **external** coordinator thread (e.g. console
    /// hotkey, signal thread, GDB server, C API `rax_vm_pause_all`) that is NOT
    /// registered as a [`QuiesceParticipant`].
    pub fn enter_stop_the_world(&self) -> QuiesceGuard<'_> {
        let exclusive_guard = self
            .exclusive
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.stop_peers(exclusive_guard, false)
    }

    /// Pause all *other* active participating threads when invoked FROM a
    /// registered [`QuiesceParticipant`] (e.g. a guest thread calling `execve`
    /// or `fork`, or a vCPU hitting an all-stop GDB breakpoint).
    ///
    /// If two participants invoke this concurrently, the loser yields into its
    /// own safepoint first so the winner completes cleanly with zero deadlock!
    pub fn enter_from_participant(&self, participant: &mut QuiesceParticipant) -> QuiesceGuard<'_> {
        debug_assert!(participant.active);
        loop {
            match self.exclusive.try_lock() {
                Ok(exclusive_guard) => {
                    return self.stop_peers(exclusive_guard, true);
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    // Another initiator already holds `exclusive`. If it has set
                    // `stop_requested`, park at our safepoint so it can finish!
                    if self.stop_requested.load(Ordering::Acquire) {
                        participant.poll_safepoint();
                    } else {
                        std::thread::yield_now();
                    }
                }
                Err(std::sync::TryLockError::Poisoned(poison)) => {
                    return self.stop_peers(poison.into_inner(), true);
                }
            }
        }
    }

    fn stop_peers<'a>(
        &'a self,
        exclusive_guard: RankedMutexGuard<'a, ()>,
        caller_is_active_participant: bool,
    ) -> QuiesceGuard<'a> {
        // Snapshot kicks and assert stop_requested.
        let kicks: Vec<Arc<VcpuKick>> = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.stop_requested.store(true, Ordering::Release);
            st.kicks.retain(|w| w.strong_count() > 0);
            st.kicks.iter().filter_map(Weak::upgrade).collect()
        };

        // Kick all peers outside the state lock.
        for kick in &kicks {
            kick.raise(kick_bits::QUIESCE);
        }

        // Wait until every active peer is parked.
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            let target = if caller_is_active_participant {
                st.active.saturating_sub(1)
            } else {
                st.active
            };
            if st.parked >= target {
                break;
            }
            st = self
                .all_parked_cv
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        drop(st);

        QuiesceGuard {
            barrier: self,
            _exclusive: exclusive_guard,
        }
    }
}

/// RAII guard proving that every peer participant is stopped at a safe-point.
/// Dropping the guard resumes all parked participants.
pub struct QuiesceGuard<'a> {
    barrier: &'a QuiesceBarrier,
    _exclusive: RankedMutexGuard<'a, ()>,
}

impl Drop for QuiesceGuard<'_> {
    fn drop(&mut self) {
        let mut st = self
            .barrier
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.epoch = st.epoch.wrapping_add(1);
        self.barrier.epoch_atomic.store(st.epoch, Ordering::Release);
        self.barrier.stop_requested.store(false, Ordering::Release);
        self.barrier.resume_cv.notify_all();
    }
}

/// Per-thread registration handle for [`QuiesceBarrier`].
pub struct QuiesceParticipant {
    barrier: Arc<QuiesceBarrier>,
    kick: Arc<VcpuKick>,
    active: bool,
}

impl QuiesceParticipant {
    /// Poll the barrier at a clean instruction/syscall boundary.
    ///
    /// Fast path is a single relaxed atomic load when no stop is requested.
    #[inline]
    pub fn poll_safepoint(&self) {
        if !self.barrier.stop_requested.load(Ordering::Acquire) {
            return;
        }
        self.park_at_safepoint();
    }

    #[cold]
    fn park_at_safepoint(&self) {
        debug_assert!(self.active);
        let mut st = self
            .barrier
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !self.barrier.stop_requested.load(Ordering::Acquire) {
            self.kick.clear(kick_bits::QUIESCE);
            return;
        }
        st.parked += 1;
        self.barrier.all_parked_cv.notify_all();

        // A new stop can acquire exclusive before we reacquire state. That
        // initiator already counted us as parked, so remain parked across
        // epochs until the current stop releases under this same lock.
        while self.barrier.stop_requested.load(Ordering::Acquire) {
            st = self
                .barrier
                .resume_cv
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        st.parked -= 1;
        self.kick.clear(kick_bits::QUIESCE);
    }

    /// Temporarily step out of the active participant set (e.g. while parked
    /// in an unbounded `HLT`/`WFI`/`futex` sleep) so stop-the-world operations
    /// do not wait on this thread.
    pub fn enter_inactive(&mut self) {
        if !self.active {
            return;
        }
        let mut st = self
            .barrier
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.active -= 1;
        self.barrier
            .active_atomic
            .store(st.active, Ordering::Release);
        self.active = false;
        self.barrier.all_parked_cv.notify_all();
    }

    /// Re-enter the active participant set before resuming guest execution.
    /// Blocks cleanly if a stop-the-world pause is currently active.
    pub fn leave_inactive(&mut self) {
        if self.active {
            return;
        }
        let mut st = self
            .barrier
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while self.barrier.stop_requested.load(Ordering::Acquire) {
            st = self
                .barrier
                .resume_cv
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        st.active += 1;
        self.barrier
            .active_atomic
            .store(st.active, Ordering::Release);
        self.active = true;
        self.kick.clear(kick_bits::QUIESCE);
    }
}

impl Drop for QuiesceParticipant {
    fn drop(&mut self) {
        self.enter_inactive();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn external_quiesce_pauses_all_workers_and_resumes_cleanly() {
        let barrier = Arc::new(QuiesceBarrier::new());
        let running = Arc::new(AtomicBool::new(true));
        let in_guest = Arc::new(AtomicUsize::new(0));
        let ready = Arc::new(std::sync::Barrier::new(5));
        let mut handles = Vec::new();

        for _ in 0..4 {
            let b = barrier.clone();
            let r = running.clone();
            let g = in_guest.clone();
            let ready = ready.clone();
            handles.push(std::thread::spawn(move || {
                let kick = Arc::new(VcpuKick::new());
                let p = b.register(kick.clone());
                ready.wait();
                while r.load(Ordering::Relaxed) {
                    g.fetch_add(1, Ordering::AcqRel);
                    for _ in 0..64 {
                        if kick.is_pending() {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    g.fetch_sub(1, Ordering::AcqRel);
                    p.poll_safepoint();
                }
            }));
        }

        ready.wait();
        for _ in 0..1000 {
            let _guard = barrier.enter_stop_the_world();
            std::thread::yield_now();
            // Every worker must be outside guest execution while guard is held.
            assert_eq!(in_guest.load(Ordering::Acquire), 0);
        }

        running.store(false, Ordering::Release);
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn simultaneous_participant_stops_never_deadlock() {
        let barrier = Arc::new(QuiesceBarrier::new());
        let start = Arc::new(std::sync::Barrier::new(4));
        let mut handles = Vec::new();

        for _ in 0..4 {
            let b = barrier.clone();
            let s = start.clone();
            handles.push(std::thread::spawn(move || {
                let kick = Arc::new(VcpuKick::new());
                let mut p = b.register(kick);
                s.wait();
                for _ in 0..15 {
                    let _guard = b.enter_from_participant(&mut p);
                    std::thread::yield_now();
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(barrier.epoch(), 60);
    }
}
