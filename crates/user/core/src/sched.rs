//! Shared scheduling primitives for host-parallel and deterministic user-mode
//! personalities (`LinuxProcess`, `DarwinProcess`, `WindowsProcess`).
//!
//! - [`UserThreadingMode`]: re-exports [`rax_core::guest::ThreadingMode`]
//!   (`Auto`, `Parallel`, `Deterministic`).
//! - [`CpuSlotAllocator`]: lock-free 64-CPU bitset assigning distinct virtual
//!   `cpu_id` / `mm_cid` slots to concurrently executing guest threads (for
//!   Linux `rseq`, `getcpu`, `sched_getaffinity`, Darwin `commpage`/`hw.ncpu`,
//!   and Windows `PEB.NumberOfProcessors`).
//! - [`WakePipe`]: non-blocking wakeup pipe for interrupting host `poll(2)` on
//!   cross-thread signals, `exit_group`, `execve`, or [`QuiesceBarrier`].

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex};

/// Threading policy shared across VM and user-mode personalities.
pub use rax_core::guest::ThreadingMode as UserThreadingMode;
/// Declarations of host threads and processes that run guest threads at the
/// same time. x86 guest threads then keep total store order.
pub use rax_memory::ordering::{OrderingScope, run_guest, share_with_processes};

/// Maximum number of virtual CPUs represented by [`CpuSlotAllocator`].
pub const MAX_VIRTUAL_CPUS: u32 = 64;

/// Lock-free virtual CPU / `mm_cid` slot allocator.
///
/// Each concurrently executing guest thread acquires a [`CpuSlotGuard`] whose
/// `cpu_id` lies in `0..max_cpus`. If more than `max_cpus` guest threads run
/// simultaneously, oversubscribed threads receive a deterministic round-robin
/// slot without blocking.
#[derive(Debug)]
pub struct CpuSlotAllocator {
    max_cpus: u32,
    busy_mask: AtomicU64,
    rr_cursor: AtomicU32,
    waiters: AtomicU32,
    wait_mu: Mutex<()>,
    wait_cv: Condvar,
}

impl CpuSlotAllocator {
    /// Create an allocator exposing `cpus` virtual CPUs (clamped to `1..=64`).
    pub fn new(cpus: u32) -> Self {
        Self {
            max_cpus: cpus.clamp(1, MAX_VIRTUAL_CPUS),
            busy_mask: AtomicU64::new(0),
            rr_cursor: AtomicU32::new(0),
            waiters: AtomicU32::new(0),
            wait_mu: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    /// Configured number of virtual CPUs (`1..=64`).
    #[inline]
    pub fn max_cpus(&self) -> u32 {
        self.max_cpus
    }

    /// Full bitmask of configured CPUs (`(1 << max_cpus) - 1`, or `u64::MAX` for 64).
    #[inline]
    pub fn online_mask(&self) -> u64 {
        if self.max_cpus >= 64 {
            u64::MAX
        } else {
            (1u64 << self.max_cpus) - 1
        }
    }

    /// Currently occupied virtual CPU bitmask.
    #[inline]
    pub fn active_mask(&self) -> u64 {
        self.busy_mask.load(Ordering::Acquire)
    }

    /// Acquire a virtual CPU slot. Releases the bit automatically on drop if
    /// an exclusive slot was claimed.
    pub fn acquire(self: &Arc<Self>) -> CpuSlotGuard {
        self.acquire_for_mask(self.online_mask())
    }

    /// Acquire a virtual CPU slot restricted to `allowed_mask` (intersected
    /// with online CPUs).
    ///
    /// - When `effective.count_ones() > 1` (unpinned / multi-CPU): claims any
    ///   free slot lock-free, falling back to non-blocking round-robin if
    ///   oversubscribed.
    /// - When `effective.count_ones() == 1` (explicitly pinned to a single
    ///   virtual CPU via `sched_setaffinity`, e.g. for `rseq` same-CPU
    ///   preemption): enforces genuine per-CPU mutual exclusion on that slot
    ///   until the current occupant yields.
    pub fn acquire_for_mask(self: &Arc<Self>, allowed_mask: u64) -> CpuSlotGuard {
        let online = self.online_mask();
        let effective = {
            let m = allowed_mask & online;
            if m == 0 { online } else { m }
        };
        let pinned_single = effective.count_ones() == 1 && self.max_cpus > 1;
        loop {
            let mut cur = self.busy_mask.load(Ordering::Relaxed);
            loop {
                let free = (!cur) & effective;
                if free == 0 {
                    if !pinned_single {
                        // Oversubscribed multi-CPU: pick round-robin among set bits.
                        let count = effective.count_ones();
                        let pick = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % count;
                        let mut rem = effective;
                        for _ in 0..pick {
                            rem &= rem - 1;
                        }
                        let slot = rem.trailing_zeros();
                        return CpuSlotGuard {
                            allocator: self.clone(),
                            cpu_id: slot,
                            owned_bit: false,
                        };
                    }
                    break;
                }
                let bit_idx = free.trailing_zeros();
                let bit = 1u64 << bit_idx;
                match self.busy_mask.compare_exchange_weak(
                    cur,
                    cur | bit,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        return CpuSlotGuard {
                            allocator: self.clone(),
                            cpu_id: bit_idx,
                            owned_bit: true,
                        };
                    }
                    Err(observed) => cur = observed,
                }
            }

            // Pinned single-CPU exclusion: sleep on Condvar until occupant releases.
            self.waiters.fetch_add(1, Ordering::SeqCst);
            let guard = self.wait_mu.lock().unwrap_or_else(|e| e.into_inner());
            if ((!self.busy_mask.load(Ordering::Acquire)) & effective) == 0 {
                let _ = self
                    .wait_cv
                    .wait_timeout(guard, std::time::Duration::from_millis(5));
            }
            self.waiters.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// RAII handle for a virtual CPU slot allocated by [`CpuSlotAllocator`].
#[derive(Debug)]
pub struct CpuSlotGuard {
    allocator: Arc<CpuSlotAllocator>,
    cpu_id: u32,
    owned_bit: bool,
}

impl CpuSlotGuard {
    /// Assigned virtual CPU index (`0..max_cpus`).
    #[inline]
    pub fn cpu_id(&self) -> u32 {
        self.cpu_id
    }

    /// Assigned Linux `mm_cid` concurrency ID (mirrors `cpu_id`).
    #[inline]
    pub fn mm_cid(&self) -> u32 {
        self.cpu_id
    }
}

impl Drop for CpuSlotGuard {
    fn drop(&mut self) {
        if self.owned_bit {
            let bit = 1u64 << self.cpu_id;
            self.allocator.busy_mask.fetch_and(!bit, Ordering::Release);
            fence(Ordering::SeqCst);
            if self.allocator.waiters.load(Ordering::Acquire) != 0 {
                let _g = self
                    .allocator
                    .wait_mu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.allocator.wait_cv.notify_all();
            }
        }
    }
}

/// Resolve the effective virtual CPU count for a user-mode process given an
/// explicit `--cpus` override and threading mode.
pub fn resolve_virtual_cpus(requested: Option<u32>, mode: UserThreadingMode) -> u32 {
    if let Some(n) = requested {
        return n.clamp(1, MAX_VIRTUAL_CPUS);
    }
    match mode {
        UserThreadingMode::Deterministic => 1,
        UserThreadingMode::Auto | UserThreadingMode::Parallel => {
            std::thread::available_parallelism()
                .map(|n| n.get().min(MAX_VIRTUAL_CPUS as usize) as u32)
                .unwrap_or(1)
                .max(1)
        }
    }
}

/// Non-blocking self-pipe for interrupting host `poll(2)` / blocking I/O waits
/// when a sibling thread sends a signal, exits the process, or requests
/// stop-the-world quiescence.
#[cfg(unix)]
#[derive(Debug)]
pub struct WakePipe {
    read_fd: std::os::fd::RawFd,
    write_fd: std::os::fd::RawFd,
}

#[cfg(unix)]
impl WakePipe {
    /// Create a non-blocking, close-on-exec wake pipe.
    pub fn new() -> std::io::Result<Self> {
        let mut fds = [-1 as libc::c_int; 2];
        // SAFETY: `fds` is a valid 2-int buffer for `pipe(2)`.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        for fd in fds {
            // SAFETY: valid open pipe descriptors returned by `pipe(2)`.
            unsafe {
                let flags = libc::fcntl(fd, libc::F_GETFL);
                if flags >= 0 {
                    libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
                }
                let fd_flags = libc::fcntl(fd, libc::F_GETFD);
                if fd_flags >= 0 {
                    libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC);
                }
            }
        }
        Ok(Self {
            read_fd: fds[0],
            write_fd: fds[1],
        })
    }

    /// Raw read-end descriptor suitable for `poll(2)`.
    #[inline]
    pub fn read_raw_fd(&self) -> std::os::fd::RawFd {
        self.read_fd
    }

    /// Wake any thread currently polling [`Self::read_raw_fd`]. Safe to call
    /// concurrently from multiple threads; ignores `EAGAIN` if already signaled.
    #[inline]
    pub fn signal(&self) {
        let byte = [1u8; 1];
        // SAFETY: `write_fd` is open and non-blocking for the lifetime of `self`.
        unsafe {
            let _ = libc::write(self.write_fd, byte.as_ptr().cast(), 1);
        }
    }

    /// Drain all pending wake bytes so subsequent `poll(2)` calls sleep cleanly.
    #[inline]
    pub fn drain(&self) {
        let mut buf = [0u8; 64];
        loop {
            // SAFETY: `read_fd` is open and non-blocking for the lifetime of `self`.
            let n = unsafe { libc::read(self.read_fd, buf.as_mut_ptr().cast(), buf.len()) };
            if n <= 0 {
                break;
            }
        }
    }
}

#[cfg(unix)]
impl Drop for WakePipe {
    fn drop(&mut self) {
        // SAFETY: owned descriptors created by `WakePipe::new`.
        unsafe {
            libc::close(self.read_fd);
            libc::close(self.write_fd);
        }
    }
}

/// Stub wake pipe for non-Unix hosts.
#[cfg(not(unix))]
#[derive(Debug, Default)]
pub struct WakePipe;

#[cfg(not(unix))]
impl WakePipe {
    pub fn new() -> std::io::Result<Self> {
        Ok(Self)
    }
    pub fn signal(&self) {}
    pub fn drain(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_slot_allocator_assigns_distinct_ids_and_reuses_on_drop() {
        let alloc = Arc::new(CpuSlotAllocator::new(4));
        assert_eq!(alloc.max_cpus(), 4);
        assert_eq!(alloc.online_mask(), 0b1111);

        let g0 = alloc.acquire();
        let g1 = alloc.acquire();
        let g2 = alloc.acquire();
        let g3 = alloc.acquire();
        assert_eq!(
            [g0.cpu_id(), g1.cpu_id(), g2.cpu_id(), g3.cpu_id()],
            [0, 1, 2, 3]
        );
        assert_eq!(alloc.active_mask(), 0b1111);

        // Oversubscribed acquisition stays within 0..4 without blocking.
        let g_over = alloc.acquire();
        assert!(g_over.cpu_id() < 4);
        drop(g_over);
        assert_eq!(alloc.active_mask(), 0b1111);

        // Dropping slot 1 makes bit 1 available immediately.
        drop(g1);
        assert_eq!(alloc.active_mask(), 0b1101);
        let g1_reused = alloc.acquire();
        assert_eq!(g1_reused.cpu_id(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn wake_pipe_signals_polls_and_drains() {
        let pipe = WakePipe::new().unwrap();
        pipe.signal();
        let mut pfd = libc::pollfd {
            fd: pipe.read_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, 100) };
        assert_eq!(rc, 1);
        assert_ne!(pfd.revents & libc::POLLIN, 0);
        pipe.drain();
        pfd.revents = 0;
        let rc2 = unsafe { libc::poll(&mut pfd, 1, 0) };
        assert_eq!(rc2, 0);
    }
}
