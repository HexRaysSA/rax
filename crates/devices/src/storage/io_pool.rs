//! Bounded asynchronous host I/O worker pool for DMA-capable devices
//! (NVMe, AHCI, Virtio block/net, etc.).
//!
//! In [`ThreadingMode::Parallel`](rax_core::guest::ThreadingMode::Parallel) / wall-clock SMP mode, blocking host file
//! I/O (`pread`/`pwrite`/`fsync`) and DMA transfers can be offloaded to a
//! bounded pool of `"rax-io-{i}"` worker threads so vCPU threads never stall
//! on host storage latency. In [`ThreadingMode::Deterministic`](rax_core::guest::ThreadingMode::Deterministic) mode (or when
//! `io_threads == 0`), [`AsyncIoPool::sync`] executes every job inline on the
//! submitting thread so execution order remains 100% deterministic.
//!
//! [`AsyncIoPool::flush`] blocks until every submitted job has completed and
//! its DMA/completion effects are visible — called by the VMM under
//! [`QuiesceBarrier`](rax_core::sync::QuiesceBarrier) before checkpoints,
//! resets, and teardown.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type IoJob = Box<dyn FnOnce() + Send + 'static>;

struct QueueInner {
    queue: VecDeque<IoJob>,
    closed: bool,
}

struct SharedQueue {
    inner: Mutex<QueueInner>,
    ready_cv: Condvar,
}

impl SharedQueue {
    fn new() -> Self {
        Self {
            inner: Mutex::new(QueueInner {
                queue: VecDeque::new(),
                closed: false,
            }),
            ready_cv: Condvar::new(),
        }
    }

    fn push(&self, job: IoJob) -> Result<(), IoJob> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            return Err(job);
        }
        guard.queue.push_back(job);
        self.ready_cv.notify_one();
        Ok(())
    }

    fn pop_blocking(&self) -> Option<IoJob> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(job) = guard.queue.pop_front() {
                return Some(job);
            }
            if guard.closed {
                return None;
            }
            guard = self.ready_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn close(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        self.ready_cv.notify_all();
    }
}

enum PoolMode {
    Sync,
    Parallel {
        queue: Arc<SharedQueue>,
        workers: Vec<JoinHandle<()>>,
    },
}

struct FlushState {
    inflight: AtomicUsize,
    drain_mu: Mutex<()>,
    drain_cv: Condvar,
    closed: AtomicBool,
}

impl FlushState {
    fn new() -> Self {
        Self {
            inflight: AtomicUsize::new(0),
            drain_mu: Mutex::new(()),
            drain_cv: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }

    fn begin_job(&self) {
        self.inflight.fetch_add(1, Ordering::AcqRel);
    }

    fn finish_job(&self) {
        let prev = self.inflight.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            let _guard = self.drain_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.drain_cv.notify_all();
        }
    }

    fn wait_drained(&self) {
        if self.inflight.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self.drain_mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.inflight.load(Ordering::Acquire) != 0 {
            guard = self.drain_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Shared handle to submit jobs into an [`AsyncIoPool`] without retaining
/// ownership of the worker join handles.
#[derive(Clone)]
pub struct IoPoolHandle {
    queue: Option<Arc<SharedQueue>>,
    state: Arc<FlushState>,
}

impl IoPoolHandle {
    /// Submit a job. In parallel mode it runs on a worker thread; in sync mode
    /// (or after pool shutdown) it runs inline on the caller thread.
    pub fn submit<F>(&self, job: F)
    where
        F: FnOnce() + Send + 'static,
    {
        if let Some(queue) = &self.queue {
            if !self.state.closed.load(Ordering::Acquire) {
                self.state.begin_job();
                let state = self.state.clone();
                let wrapped: IoJob = Box::new(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    state.finish_job();
                    if let Err(payload) = result {
                        tracing::error!("async I/O worker job panicked");
                        let _ = payload;
                    }
                });
                if let Err(fallback) = queue.push(wrapped) {
                    // Pool shut down concurrently: run inline (note `fallback`
                    // already decrements inflight via `finish_job`).
                    fallback();
                }
                return;
            }
        }
        job();
    }

    /// Wait until all previously submitted jobs have finished.
    pub fn flush(&self) {
        self.state.wait_drained();
    }

    /// Number of currently in-flight asynchronous jobs.
    pub fn inflight(&self) -> usize {
        self.state.inflight.load(Ordering::Acquire)
    }

    /// Whether this handle dispatches onto background worker threads.
    pub fn is_parallel(&self) -> bool {
        self.queue.is_some()
    }
}

/// Bounded asynchronous host I/O worker pool.
pub struct AsyncIoPool {
    mode: PoolMode,
    state: Arc<FlushState>,
}

impl AsyncIoPool {
    /// Create a synchronous (inline) pool for deterministic execution or tests.
    pub fn sync() -> Self {
        Self {
            mode: PoolMode::Sync,
            state: Arc::new(FlushState::new()),
        }
    }

    /// Create a parallel worker pool with `threads` background workers.
    /// Passing `0` returns [`Self::sync`].
    pub fn new(threads: usize) -> std::io::Result<Self> {
        if threads == 0 {
            return Ok(Self::sync());
        }
        let threads = threads.min(64);
        let state = Arc::new(FlushState::new());
        let queue = Arc::new(SharedQueue::new());
        let mut workers = Vec::with_capacity(threads);
        for id in 0..threads {
            let q = queue.clone();
            let handle = std::thread::Builder::new()
                .name(format!("rax-io-{id}"))
                .spawn(move || {
                    while let Some(job) = q.pop_blocking() {
                        job();
                    }
                })?;
            workers.push(handle);
        }
        Ok(Self {
            mode: PoolMode::Parallel { queue, workers },
            state,
        })
    }

    /// Clone a lightweight submission handle.
    pub fn handle(&self) -> IoPoolHandle {
        let queue = match &self.mode {
            PoolMode::Sync => None,
            PoolMode::Parallel { queue, .. } => Some(queue.clone()),
        };
        IoPoolHandle {
            queue,
            state: self.state.clone(),
        }
    }

    /// Block until every in-flight job completes.
    pub fn flush(&self) {
        self.state.wait_drained();
    }

    /// Number of currently queued or executing jobs.
    pub fn inflight(&self) -> usize {
        self.state.inflight.load(Ordering::Acquire)
    }

    /// Whether this pool runs jobs on background worker threads.
    pub fn is_parallel(&self) -> bool {
        matches!(self.mode, PoolMode::Parallel { .. })
    }
}

impl Drop for AsyncIoPool {
    fn drop(&mut self) {
        self.state.closed.store(true, Ordering::Release);
        if let PoolMode::Parallel { queue, workers } = &mut self.mode {
            queue.close();
            for handle in workers.drain(..) {
                let _ = handle.join();
            }
        }
        self.state.wait_drained();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn sync_pool_runs_inline_and_reports_zero_inflight() {
        let pool = AsyncIoPool::sync();
        assert!(!pool.is_parallel());
        let handle = pool.handle();
        let counter = Arc::new(AtomicU64::new(0));
        let c = counter.clone();
        handle.submit(move || {
            c.fetch_add(7, Ordering::SeqCst);
        });
        assert_eq!(counter.load(Ordering::SeqCst), 7);
        assert_eq!(pool.inflight(), 0);
        pool.flush();
    }

    #[test]
    fn parallel_pool_completes_all_jobs_and_flushes_cleanly() {
        let pool = AsyncIoPool::new(4).unwrap();
        assert!(pool.is_parallel());
        let handle = pool.handle();
        let sum = Arc::new(AtomicU64::new(0));
        for i in 1..=256u64 {
            let s = sum.clone();
            handle.submit(move || {
                s.fetch_add(i, Ordering::Relaxed);
            });
        }
        pool.flush();
        assert_eq!(pool.inflight(), 0);
        assert_eq!(sum.load(Ordering::SeqCst), 256 * 257 / 2);
    }

    #[test]
    fn pool_drop_does_not_deadlock_while_handle_survives() {
        let pool = AsyncIoPool::new(2).unwrap();
        let surviving_handle = pool.handle();
        let done = Arc::new(AtomicU64::new(0));
        let d = done.clone();
        surviving_handle.submit(move || {
            d.fetch_add(1, Ordering::SeqCst);
        });
        // Dropping `pool` while `surviving_handle` is still alive must close
        // the queue, drain queued work, and join all worker threads cleanly.
        drop(pool);
        assert_eq!(done.load(Ordering::SeqCst), 1);

        // Late submission after pool drop falls back to synchronous inline execution.
        let d2 = done.clone();
        surviving_handle.submit(move || {
            d2.fetch_add(10, Ordering::SeqCst);
        });
        assert_eq!(done.load(Ordering::SeqCst), 11);
        surviving_handle.flush();
    }
}
