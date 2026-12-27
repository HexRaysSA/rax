//! Cross-thread asynchronous vCPU/guest-thread kick and idle-parking primitive.
//!
//! [`VcpuKick`] bridges three execution regimes:
//! 1. **Native JIT code**: polls `*bits_ptr()` (one relaxed 32-bit load on
//!    backward edges / chain hops) to exit to Rust within microseconds.
//! 2. **Hardware virtualization / blocking syscalls**: invokes an optional
//!    registered [`BackendKick`] (KVM `immediate_exit` + `SIGRT` `pthread_kill`,
//!    Intel HVF `hv_vcpu_interrupt`, ARM64 HVF `hv_vcpus_exit`, or Unix
//!    user-mode wake pipe/`eventfd`).
//! 3. **Parked/halted software vCPUs**: sleeps zero-CPU on a `Condvar` while
//!    halted (`HLT`, `WFI`, `WFE`, `MWAIT`, offline AP/hart) and wakes
//!    immediately on [`VcpuKick::raise`].

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Bitmask flags delivered through [`VcpuKick`].
pub mod kick_bits {
    /// Maskable interrupt / SGI / CLINT MSIP pending.
    pub const IRQ: u32 = 1 << 0;
    /// Inter-processor control event (NMI, INIT, SIPI, PSCI, SBI HSM).
    pub const IPI: u32 = 1 << 1;
    /// Remote TLB shootdown required (e.g. `TLBI IS`, `SFENCE.VMA`, `munmap`).
    pub const TLB: u32 = 1 << 2;
    /// Remote self-modifying code / executable page change (`IC`, `FENCE.I`, `mprotect`).
    pub const SMC: u32 = 1 << 3;
    /// Stop-the-world quiesce barrier requested (checkpoint, GDB all-stop, `execve`/`fork`).
    pub const QUIESCE: u32 = 1 << 4;
    /// Debugger break, async Ctrl-C, watchpoint, or single-step control change.
    pub const DEBUG: u32 = 1 << 5;
    /// User-mode asynchronous signal, APC, or suspend request.
    pub const SIGNAL: u32 = 1 << 6;
    /// Shutdown, `exit_group`, `TerminateProcess`, or `rax_emu_stop`.
    pub const STOP: u32 = 1 << 7;
    /// Generic wait wakeup (`SEV`, exclusive monitor clear, `MONITOR`/`MWAIT` store).
    pub const WAKE: u32 = 1 << 8;
    /// Host pointers for direct stores became invalid, for example because
    /// another processor reserves a page.
    pub const STORES: u32 = 1 << 9;
    /// Requests for which another thread can wait.
    pub const ANSWERED: u32 = TLB | SMC | STORES;
    /// Transient run-loop notifications cleared on vCPU turn/slice entry.
    /// Control bits (`QUIESCE`, `DEBUG`, `SIGNAL`, `STOP`) remain sticky until
    /// their owning protocol consumes them.
    pub const RUN_NOTIFICATIONS: u32 = IRQ | IPI | TLB | SMC | WAKE | STORES;
}

/// Optional host-backend callback to break an in-flight kernel/hypervisor entry.
pub trait BackendKick: Send + Sync {
    /// Deliver an asynchronous wakeup to the target thread.
    ///
    /// Implementations must be safe to invoke from any thread and must not
    /// acquire locks that could deadlock against the kicked vCPU.
    fn kick_backend(&self);
}

/// Cache-line-padded per-vCPU / per-guest-thread kick and park coordinator.
#[repr(align(64))]
pub struct VcpuKick {
    /// Atomic bitmask polled by JIT backedges, interpreter loops, and wake checks.
    bits: AtomicU32,
    /// Monotonic notification counter preventing lost wakeups on `wait_cv`.
    seq: AtomicU32,
    /// See [`Self::begin_direct_stores`].
    stores_directly: AtomicBool,
    wait_lock: Mutex<()>,
    wait_cv: Condvar,
    backend: RwLock<Option<Arc<dyn BackendKick>>>,
}

impl std::fmt::Debug for VcpuKick {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VcpuKick")
            .field("bits", &self.bits.load(Ordering::Relaxed))
            .field("seq", &self.seq.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Default for VcpuKick {
    fn default() -> Self {
        Self::new()
    }
}

impl VcpuKick {
    /// Create a quiescent kick handle with no pending reasons.
    pub fn new() -> Self {
        Self {
            bits: AtomicU32::new(0),
            seq: AtomicU32::new(0),
            stores_directly: AtomicBool::new(false),
            wait_lock: Mutex::new(()),
            wait_cv: Condvar::new(),
            backend: RwLock::new(None),
        }
    }

    /// Raw pointer to the atomic reason bitmask for native JIT safepoints.
    ///
    /// Valid for the lifetime of the enclosing `Arc<VcpuKick>`.
    #[inline]
    pub fn bits_ptr(&self) -> *const AtomicU32 {
        &self.bits as *const AtomicU32
    }

    /// Snapshot pending kick reasons without clearing them.
    #[inline]
    pub fn peek(&self) -> u32 {
        self.bits.load(Ordering::Acquire)
    }

    /// Fast relaxed check used on hot interpreter / JIT chaining boundaries.
    #[inline]
    pub fn is_pending(&self) -> bool {
        self.bits.load(Ordering::Relaxed) != 0
    }

    /// Atomically read and clear the requested `mask` bits, returning the
    /// subset of bits in `mask` that were set.
    ///
    /// Taking [`kick_bits::ANSWERED`] is a full memory barrier: the thread that
    /// has raised one of them can wait for the answer, see
    /// [`EpochDomain::synchronize`](super::EpochDomain::synchronize).
    #[inline]
    pub fn take(&self, mask: u32) -> u32 {
        Self::answer(self.bits.fetch_and(!mask, Ordering::AcqRel)) & mask
    }

    /// Atomically drain and return all pending kick bits.
    #[inline]
    pub fn take_all(&self) -> u32 {
        Self::answer(self.bits.swap(0, Ordering::AcqRel))
    }

    #[inline]
    fn answer(taken: u32) -> u32 {
        if taken & kick_bits::ANSWERED != 0 {
            fence(Ordering::SeqCst);
        }
        taken
    }

    /// Clear specific bits (e.g. clearing `STOP` on resume after `rax_emu_stop`).
    #[inline]
    pub fn clear(&self, mask: u32) {
        self.bits.fetch_and(!mask, Ordering::Release);
    }

    /// Announce that this vCPU enters code that stores through host pointers and
    /// does not look at the reasons before each store. Returns the reasons that
    /// are pending. With [`kick_bits::TLB`] among them, the vCPU has to drop its
    /// pointers before it stores: [`Self::may_store_with_old_pointers`] has
    /// possibly missed the announcement.
    #[inline]
    pub fn begin_direct_stores(&self) -> u32 {
        // Both accesses are sequentially consistent, so the load cannot come first.
        self.stores_directly.store(true, Ordering::SeqCst);
        self.bits.load(Ordering::SeqCst)
    }

    /// End the code that [`Self::begin_direct_stores`] has announced.
    #[inline]
    pub fn end_direct_stores(&self) {
        self.stores_directly.store(false, Ordering::Release);
    }

    /// Whether the vCPU can still store through a host pointer from before the
    /// last [`kick_bits::TLB`] that the calling thread knows to be raised.
    pub fn may_store_with_old_pointers(&self) -> bool {
        // The request was raised before. With `Self::begin_direct_stores`, either
        // this thread sees the announcement or the vCPU sees the request.
        fence(Ordering::SeqCst);
        self.stores_directly.load(Ordering::SeqCst)
            && self.bits.load(Ordering::SeqCst) & kick_bits::TLB != 0
    }

    /// Register or replace the host backend kick callback (e.g. KVM or HVF).
    pub fn set_backend(&self, backend: Option<Arc<dyn BackendKick>>) {
        if let Ok(mut guard) = self.backend.write() {
            *guard = backend;
        }
    }

    /// Raise one or more [`kick_bits`] flags and wake any parked or
    /// native-executing thread immediately.
    pub fn raise(&self, mask: u32) {
        if mask == 0 {
            return;
        }
        self.bits.fetch_or(mask, Ordering::Release);
        self.seq.fetch_add(1, Ordering::Release);

        // Clone the backend handle outside the wait_lock so kick_backend never
        // runs under wait_lock.
        let backend = self.backend.read().ok().and_then(|g| g.clone());
        if let Some(b) = backend {
            b.kick_backend();
        }

        // Briefly lock wait_lock before notify_all to eliminate lost wakeups
        // against threads transitioning into wait_until_kicked.
        let _guard = self
            .wait_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.wait_cv.notify_all();
    }

    /// Notify parked waiters without setting a sticky reason bit (useful when
    /// external state such as a timer or IRQ line changed).
    pub fn notify_waiters(&self) {
        self.seq.fetch_add(1, Ordering::Release);
        let backend = self.backend.read().ok().and_then(|g| g.clone());
        if let Some(b) = backend {
            b.kick_backend();
        }
        let _guard = self
            .wait_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.wait_cv.notify_all();
    }

    /// Park the calling thread until any bit in `wake_mask` becomes set or
    /// `timeout` expires. Returns the observed bits (without clearing them).
    pub fn wait_until(&self, wake_mask: u32, timeout: Option<Duration>) -> u32 {
        let observed = self.bits.load(Ordering::Acquire);
        if observed & wake_mask != 0 {
            return observed;
        }
        if timeout == Some(Duration::ZERO) {
            return observed;
        }

        let deadline = timeout.and_then(|d| Instant::now().checked_add(d));
        let mut guard = self
            .wait_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        loop {
            let observed = self.bits.load(Ordering::Acquire);
            if observed & wake_mask != 0 {
                return observed;
            }
            match deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return self.bits.load(Ordering::Acquire);
                    }
                    let (g, _) = self
                        .wait_cv
                        .wait_timeout(guard, dl.saturating_duration_since(now))
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard = g;
                }
                None => {
                    guard = self
                        .wait_cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
        }
    }
}

/// Static zero kick flag used by standalone single-threaded unit/JIT tests
/// that do not attach a [`VcpuKick`].
static NEVER_KICKED: AtomicU32 = AtomicU32::new(0);

/// Pointer to an immutable zero `AtomicU32` for standalone JIT contexts.
#[inline]
pub fn never_kicked_ptr() -> *const AtomicU32 {
    &NEVER_KICKED as *const AtomicU32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct CountingBackend(Arc<AtomicUsize>);
    impl BackendKick for CountingBackend {
        fn kick_backend(&self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn raise_wakes_parked_thread_and_invokes_backend() {
        let kick = Arc::new(VcpuKick::new());
        let calls = Arc::new(AtomicUsize::new(0));
        kick.set_backend(Some(Arc::new(CountingBackend(calls.clone()))));

        let k2 = kick.clone();
        let handle = std::thread::spawn(move || {
            k2.wait_until(
                kick_bits::IRQ | kick_bits::STOP,
                Some(Duration::from_secs(5)),
            )
        });

        std::thread::sleep(Duration::from_millis(5));
        kick.raise(kick_bits::IRQ);

        let bits = handle.join().unwrap();
        assert_ne!(bits & kick_bits::IRQ, 0);
        assert_eq!(kick.take(kick_bits::IRQ), kick_bits::IRQ);
        assert_eq!(kick.peek(), 0);
        assert!(calls.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn old_pointers_end_with_the_code_or_the_request() {
        let kick = VcpuKick::new();
        kick.raise(kick_bits::TLB);
        assert!(!kick.may_store_with_old_pointers(), "nothing runs");
        assert_eq!(kick.begin_direct_stores(), kick_bits::TLB);
        assert!(kick.may_store_with_old_pointers());
        kick.end_direct_stores();
        assert!(!kick.may_store_with_old_pointers());

        assert_eq!(kick.take(kick_bits::TLB), kick_bits::TLB);
        assert_eq!(kick.begin_direct_stores(), 0);
        assert!(!kick.may_store_with_old_pointers(), "no request");
        kick.raise(kick_bits::TLB);
        assert!(kick.may_store_with_old_pointers());
        kick.take(kick_bits::TLB);
        assert!(!kick.may_store_with_old_pointers());
    }

    #[test]
    fn timeout_returns_promptly_without_kick() {
        let kick = VcpuKick::new();
        let start = Instant::now();
        let bits = kick.wait_until(kick_bits::STOP, Some(Duration::from_millis(10)));
        assert_eq!(bits, 0);
        assert!(start.elapsed() < Duration::from_secs(1));
    }
}
