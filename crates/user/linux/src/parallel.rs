//! Host-parallel 1:1 OS-thread execution engine for [`LinuxProcess`].
//!
//! When [`UserThreadingMode::Parallel`] or [`UserThreadingMode::Auto`] runs a
//! Linux process with more than one live guest thread, each guest TID executes
//! on its own OS thread (`"rax-linux-{tid}"`) inside a scoped thread pool:
//!
//! - **Hot guest execution**: runs completely off-lock against the lock-free
//!   [`AddressSpace`] page table, atomic RAM operations, per-thread EBR epoch
//!   pin ([`EpochDomain`]), and lock-free virtual `cpu_id`/`mm_cid` slot
//!   ([`CpuSlotAllocator`]).
//! - **Kernel trap / syscall boundary**: acquires the process kernel mutex
//!   briefly to dispatch system calls, signals, `rseq` updates, and thread
//!   lifecycle transitions; releases it immediately before returning to user
//!   mode or sleeping.
//! - **Event-driven blocking waits**: sleeping threads never hold the kernel
//!   mutex and never spin. Futex waits block directly on their per-waiter
//!   [`Wake`] [`Condvar`], descriptor waits block in `poll(2)` multiplexed with
//!   a per-thread [`WakePipe`], and process-state waits (`vfork`, `wait4`,
//!   timers) block on the shared `state_cv` [`Condvar`].
//! - **Cross-thread signals & stop-the-world transitions**: [`ParallelInboxes`]
//!   routes thread-directed `tgkill`/`tkill` signals and [`VcpuKick`] wakes to
//!   off-lock executing workers without false `ESRCH`. `execve` and `exit_group`
//!   interrupt every sibling via `WakePipe`, `FutexTable::interrupt_all()`, and
//!   `VcpuKick::STOP` and join all workers cleanly.

use rax_core::time::{Duration, Instant};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::arch::CpuEvent;
use super::futex::Wake;
use super::process::{ExitStatus, LinuxProcess, Thread};
use super::scheduling::After;
use super::signal::SigInfo;
use super::signal::deliver::recalc_sigpending;
use super::wait::{self, Resume};
use rax_core::sync::{QuiesceBarrier, VcpuKick, kick_bits};
use rax_user_core::fork::ParallelForkGuard;
use rax_user_core::sched::{CpuSlotAllocator, WakePipe};

struct WorkerMeta {
    comm: Vec<u8>,
    comm_dirty: bool,
    sigmask: u64,
    cpu_id: u32,
    cpu_affinity: u64,
    affinity_dirty: bool,
    sysvsem_id: usize,
    seccomp: super::seccomp::Seccomp,
    no_new_privs: bool,
    seccomp_dirty: bool,
}

struct WorkerInbox {
    kick: Arc<VcpuKick>,
    wake_pipe: Arc<WakePipe>,
    sched: Arc<Mutex<super::priority::Sched>>,
    signals: Mutex<Vec<SigInfo>>,
    meta: Mutex<WorkerMeta>,
    alive: AtomicBool,
}

/// Shared registry of off-lock worker threads for asynchronous cross-thread
/// signal delivery (`tgkill`/`tkill`), wakeups, and live-thread accounting.
pub struct ParallelInboxes {
    workers: Mutex<HashMap<i32, Arc<WorkerInbox>>>,
}

impl std::fmt::Debug for ParallelInboxes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.workers.lock().map(|m| m.len()).unwrap_or(0);
        f.debug_struct("ParallelInboxes")
            .field("workers", &count)
            .finish()
    }
}

impl ParallelInboxes {
    fn new() -> Self {
        Self {
            workers: Mutex::new(HashMap::new()),
        }
    }

    fn register(
        &self,
        tid: i32,
        kick: Arc<VcpuKick>,
        wake_pipe: Arc<WakePipe>,
        sched: Arc<Mutex<super::priority::Sched>>,
        comm: Vec<u8>,
        sigmask: u64,
        cpu_id: u32,
        cpu_affinity: u64,
        sysvsem_id: usize,
        seccomp: super::seccomp::Seccomp,
        no_new_privs: bool,
    ) -> Arc<WorkerInbox> {
        let inbox = Arc::new(WorkerInbox {
            kick,
            wake_pipe,
            sched,
            signals: Mutex::new(Vec::new()),
            meta: Mutex::new(WorkerMeta {
                comm,
                comm_dirty: false,
                sigmask,
                cpu_id,
                cpu_affinity,
                affinity_dirty: false,
                sysvsem_id,
                seccomp,
                no_new_privs,
                seccomp_dirty: false,
            }),
            alive: AtomicBool::new(true),
        });
        let mut map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(tid, inbox.clone());
        inbox
    }

    fn unregister(&self, tid: i32) {
        let mut map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(inbox) = map.remove(&tid) {
            inbox.alive.store(false, Ordering::Release);
        }
    }

    /// Whether `tid` is a live worker thread currently managed by the parallel pool.
    pub(crate) fn has_tid(&self, tid: i32) -> bool {
        let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&tid)
            .is_some_and(|w| w.alive.load(Ordering::Acquire))
    }

    /// Number of other live worker threads besides `exclude_tid`.
    pub(crate) fn other_live_count(&self, exclude_tid: i32) -> usize {
        let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .filter(|&(&tid, ref w)| tid != exclude_tid && w.alive.load(Ordering::Acquire))
            .count()
    }

    /// Enqueue a thread-directed signal (`tgkill`/`tkill`) for a worker thread
    /// currently executing user code off-lock and kick it immediately.
    pub(crate) fn deliver_signal(&self, tid: i32, info: SigInfo) -> bool {
        let target = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.get(&tid).cloned()
        };
        let Some(inbox) = target else {
            return false;
        };
        if !inbox.alive.load(Ordering::Acquire) {
            return false;
        }
        inbox
            .signals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(info);
        inbox.kick.raise(kick_bits::SIGNAL);
        inbox.wake_pipe.signal();
        true
    }

    /// All live worker TIDs currently registered in the parallel pool.
    pub(crate) fn live_tids(&self) -> Vec<i32> {
        let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .filter_map(|(&tid, w)| w.alive.load(Ordering::Acquire).then_some(tid))
            .collect()
    }

    /// Live `Sched` handle of an off-lock worker by TID.
    pub(crate) fn sched_of(&self, tid: i32) -> Option<Arc<Mutex<super::priority::Sched>>> {
        let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        let inbox = map.get(&tid)?;
        inbox
            .alive
            .load(Ordering::Acquire)
            .then(|| inbox.sched.clone())
    }

    /// Snapshot of all live off-lock workers' `(tid, Arc<Mutex<Sched>>)`.
    pub(crate) fn live_scheds(&self) -> Vec<(i32, Arc<Mutex<super::priority::Sched>>)> {
        let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .filter_map(|(&tid, w)| {
                w.alive
                    .load(Ordering::Acquire)
                    .then(|| (tid, w.sched.clone()))
            })
            .collect()
    }

    /// Snapshot an off-lock worker's SysV semaphore undo-list identity (`0` if none).
    pub(crate) fn sysvsem_id(&self, tid: i32) -> usize {
        let target = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.get(&tid).cloned()
        };
        let Some(inbox) = target else {
            return 0;
        };
        if !inbox.alive.load(Ordering::Acquire) {
            return 0;
        }
        inbox
            .meta
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .sysvsem_id
    }

    /// Whether any live off-lock worker besides `exclude_tid` holds a SysV undo list.
    pub(crate) fn any_other_sysvsem(&self, exclude_tid: i32) -> bool {
        let targets: Vec<Arc<WorkerInbox>> = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.iter()
                .filter_map(|(&tid, w)| {
                    (tid != exclude_tid && w.alive.load(Ordering::Acquire)).then(|| w.clone())
                })
                .collect()
        };
        targets
            .into_iter()
            .any(|w| w.meta.lock().unwrap_or_else(|e| e.into_inner()).sysvsem_id != 0)
    }

    /// Check whether every live off-lock worker besides `exclude_tid` can accept
    /// `SECCOMP_FILTER_FLAG_TSYNC` from `mine`; returns the first conflicting TID.
    pub(crate) fn tsync_check(
        &self,
        exclude_tid: i32,
        mine: &super::seccomp::Seccomp,
    ) -> Option<i32> {
        let targets: Vec<(i32, Arc<WorkerInbox>)> = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.iter()
                .filter_map(|(&tid, w)| {
                    (tid != exclude_tid && w.alive.load(Ordering::Acquire))
                        .then(|| (tid, w.clone()))
                })
                .collect()
        };
        for (tid, inbox) in targets {
            let meta = inbox.meta.lock().unwrap_or_else(|e| e.into_inner());
            let ok = meta.seccomp.mode == super::seccomp::MODE_DISABLED
                || (meta.seccomp.mode == super::seccomp::MODE_FILTER && meta.seccomp.within(mine));
            if !ok {
                return Some(tid);
            }
        }
        None
    }

    /// Propagate a `SECCOMP_FILTER_FLAG_TSYNC` filter chain and `no_new_privs`
    /// to every live off-lock worker besides `exclude_tid`.
    pub(crate) fn tsync_apply(&self, exclude_tid: i32, chain: &super::seccomp::Seccomp, nnp: bool) {
        let targets: Vec<Arc<WorkerInbox>> = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.iter()
                .filter_map(|(&tid, w)| {
                    (tid != exclude_tid && w.alive.load(Ordering::Acquire)).then(|| w.clone())
                })
                .collect()
        };
        for inbox in targets {
            let mut meta = inbox.meta.lock().unwrap_or_else(|e| e.into_inner());
            meta.seccomp = chain.clone();
            meta.no_new_privs |= nnp;
            meta.seccomp_dirty = true;
        }
    }

    /// Read an off-lock worker's CPU affinity mask.
    pub(crate) fn get_affinity(&self, tid: i32) -> Option<u64> {
        let target = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.get(&tid).cloned()
        }?;
        if !target.alive.load(Ordering::Acquire) {
            return None;
        }
        Some(
            target
                .meta
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cpu_affinity,
        )
    }

    /// Update an off-lock worker's CPU affinity mask.
    pub(crate) fn set_affinity(&self, tid: i32, mask: u64) {
        let target = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.get(&tid).cloned()
        };
        if let Some(inbox) = target
            && inbox.alive.load(Ordering::Acquire)
        {
            let mut meta = inbox.meta.lock().unwrap_or_else(|e| e.into_inner());
            meta.cpu_affinity = mask;
            meta.affinity_dirty = true;
        }
    }

    /// Snapshot an off-lock worker's `comm` name by TID.
    pub(crate) fn get_comm(&self, tid: i32) -> Option<Vec<u8>> {
        let target = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.get(&tid).cloned()
        }?;
        if !target.alive.load(Ordering::Acquire) {
            return None;
        }
        Some(
            target
                .meta
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .comm
                .clone(),
        )
    }

    /// Update an off-lock worker's `comm` name by TID (`comm_write`).
    pub(crate) fn set_comm(&self, tid: i32, name: Vec<u8>) -> bool {
        let target = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.get(&tid).cloned()
        };
        let Some(inbox) = target else {
            return false;
        };
        if !inbox.alive.load(Ordering::Acquire) {
            return false;
        }
        let mut meta = inbox.meta.lock().unwrap_or_else(|e| e.into_inner());
        meta.comm = name;
        meta.comm_dirty = true;
        true
    }

    /// Kick a single registered worker thread by TID and ring its wake pipe.
    pub(crate) fn kick_tid(&self, tid: i32, bits: u32) {
        let target = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.get(&tid).cloned()
        };
        if let Some(inbox) = target
            && inbox.alive.load(Ordering::Acquire)
        {
            inbox.kick.raise(bits);
            inbox.wake_pipe.signal();
        }
    }

    /// Kick every registered worker thread with `bits` and signal their wake pipes.
    pub(crate) fn broadcast_kick(&self, bits: u32) {
        let targets: Vec<Arc<WorkerInbox>> = {
            let map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            map.values().cloned().collect()
        };
        for inbox in targets {
            inbox.kick.raise(bits);
            inbox.wake_pipe.signal();
        }
    }
}

/// Outcome of a parallel execution epoch.
pub(super) enum ParallelOutcome {
    /// Process reached a terminal exit status (handled by `drive_local`).
    Exited,
    /// Process performed `execve` (or spawned in-process guest children) and
    /// returned to single-threaded execution.
    ContinueLocal,
    /// Caller cancelled execution.
    Cancelled,
}

/// Run a multi-threaded `LinuxProcess` across true 1:1 host OS threads until
/// exit, `execve`, cancellation, or an in-process child requires cooperative
/// handoff.
pub(super) fn run_parallel(
    process: &mut LinuxProcess,
    cancelled: Option<&AtomicBool>,
) -> ParallelOutcome {
    let _fork_guard = ParallelForkGuard::enter();

    let inboxes = Arc::new(ParallelInboxes::new());
    process.state.parallel_inboxes = Some(inboxes.clone());

    let space = process.state.space.clone();
    let futex = process.state.futex.clone();
    let cpu_slots = process.state.cpu_slots.clone();
    let initial_exec_id = process.state.exec_id;
    let slice_insns = process.state.config.slice_insns;

    struct PendingWorker {
        thread: Thread,
        wake_pipe: Arc<WakePipe>,
        inbox: Arc<WorkerInbox>,
    }

    // Extract every initial thread and register EVERY worker in `inboxes`
    // synchronously BEFORE spawning any OS thread so there is zero startup
    // visibility gap for `end_thread`/`tgkill`/`procfs`/`lock_pi`.
    let initial_threads: Vec<Thread> = std::mem::take(&mut process.threads);
    let mut initial_tids = HashSet::with_capacity(initial_threads.len());
    let mut initial_workers = Vec::with_capacity(initial_threads.len());
    for t in initial_threads {
        let tid = t.tid;
        // Clear any stale kick bits left from a previous parallel epoch or
        // quiesce-for-fork before launching workers.
        let _ = t.kick.take_all();
        initial_tids.insert(tid);
        let wake_pipe = Arc::new(
            WakePipe::new().unwrap_or_else(|_| panic!("failed to create Linux worker wake pipe")),
        );
        let inbox = inboxes.register(
            tid,
            t.kick.clone(),
            wake_pipe.clone(),
            t.sched.clone(),
            t.comm.clone(),
            t.sigmask,
            t.cpu_id,
            t.cpu_affinity,
            t.sysvsem.as_ref().map_or(0, |l| l.id()),
            t.seccomp.clone(),
            t.no_new_privs,
        );
        initial_workers.push(PendingWorker {
            thread: t,
            wake_pipe,
            inbox,
        });
    }

    // SAFETY-by-construction: `std::thread::scope` joins EVERY worker before
    // returning, and we swap `LinuxProcess` in/out using a thin `Mutex<&mut LinuxProcess>`
    // — zero ownership tricks needed inside `std::thread::scope`!
    let proc_mutex = Mutex::new(process);
    let quiesce = Arc::new(QuiesceBarrier::new());
    let state_cv = Condvar::new();
    let spawned_tids = Mutex::new(initial_tids);
    let spawn_queue: Mutex<Vec<PendingWorker>> = Mutex::new(Vec::new());
    let active_workers = AtomicUsize::new(initial_workers.len());
    let stop_all = AtomicBool::new(false);
    let reexec_triggered = AtomicBool::new(false);

    struct ScopedCtx<'ctx, 'proc> {
        proc: &'ctx Mutex<&'proc mut LinuxProcess>,
        space: rax_user_core::mm::AddressSpace,
        futex: Arc<super::futex::FutexTable>,
        cpu_slots: Arc<CpuSlotAllocator>,
        inboxes: Arc<ParallelInboxes>,
        quiesce: Arc<QuiesceBarrier>,
        state_cv: &'ctx Condvar,
        spawned_tids: &'ctx Mutex<HashSet<i32>>,
        spawn_queue: &'ctx Mutex<Vec<PendingWorker>>,
        active_workers: &'ctx AtomicUsize,
        stop_all: &'ctx AtomicBool,
        reexec_triggered: &'ctx AtomicBool,
        initial_exec_id: u64,
        slice_insns: u64,
        cancelled: Option<&'ctx AtomicBool>,
    }

    impl ScopedCtx<'_, '_> {
        fn wake_all(&self, bits: u32) {
            self.futex.interrupt_all();
            self.inboxes.broadcast_kick(bits);
            self.state_cv.notify_all();
        }
    }

    let ctx = ScopedCtx {
        proc: &proc_mutex,
        space,
        futex,
        cpu_slots,
        inboxes: inboxes.clone(),
        quiesce,
        state_cv: &state_cv,
        spawned_tids: &spawned_tids,
        spawn_queue: &spawn_queue,
        active_workers: &active_workers,
        stop_all: &stop_all,
        reexec_triggered: &reexec_triggered,
        initial_exec_id,
        slice_insns,
        cancelled,
    };

    fn worker_main(ctx: &ScopedCtx<'_, '_>, pending: PendingWorker) {
        let PendingWorker {
            thread: initial,
            wake_pipe,
            inbox,
        } = pending;
        let _ordering = rax_user_core::sched::run_guest(None, true);
        let tid = initial.tid;
        let kick = initial.kick.clone();
        let mut thread_opt = Some(initial);
        ctx.space.register_kick(&kick);
        let ebr = ctx.space.ebr_domain().register();
        let mut q_part = ctx.quiesce.register(kick.clone());
        rax_observability::memtrace::set_current_actor_id(tid as u32);
        rax_user_core::trace::set_current_tid(Some(tid));

        'worker: loop {
            if ctx.stop_all.load(Ordering::Acquire)
                || ctx.cancelled.is_some_and(|c| c.load(Ordering::Acquire))
            {
                break 'worker;
            }
            if ctx.quiesce.is_stop_requested() {
                q_part.poll_safepoint();
            }

            // ---- Pre-entry: drain async inbox signals, deliver signals, rseq ----
            let (step, trap) = {
                let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
                let proc: &mut LinuxProcess = &mut *guard;

                if proc.state.exit.is_some()
                    || proc.state.exec_id != ctx.initial_exec_id
                    || proc.state.fork_quiesce_tid.is_some()
                    || !proc.state.children.list.is_empty()
                    || !proc.state.children.orphans.is_empty()
                    || !super::ptrace::link_fds(&proc.state).is_empty()
                {
                    if proc.state.exec_id != ctx.initial_exec_id {
                        ctx.reexec_triggered.store(true, Ordering::Release);
                    }
                    ctx.stop_all.store(true, Ordering::Release);
                    ctx.wake_all(kick_bits::STOP);
                    break 'worker;
                }

                // Drain thread-directed signals and async comm updates delivered while off-lock.
                let mut thread = thread_opt.take().expect("worker holds thread");
                {
                    let mut meta = inbox.meta.lock().unwrap_or_else(|e| e.into_inner());
                    if meta.comm_dirty {
                        thread.comm = meta.comm.clone();
                        meta.comm_dirty = false;
                    } else {
                        meta.comm = thread.comm.clone();
                    }
                    if meta.affinity_dirty {
                        thread.cpu_affinity = meta.cpu_affinity;
                        meta.affinity_dirty = false;
                    } else {
                        meta.cpu_affinity = thread.cpu_affinity;
                    }
                    if meta.seccomp_dirty {
                        thread.seccomp = meta.seccomp.clone();
                        thread.no_new_privs |= meta.no_new_privs;
                        meta.seccomp_dirty = false;
                    } else {
                        meta.seccomp = thread.seccomp.clone();
                        meta.no_new_privs = thread.no_new_privs;
                    }
                    meta.sigmask = thread.sigmask;
                    meta.cpu_id = thread.cpu_id;
                    meta.sysvsem_id = thread.sysvsem.as_ref().map_or(0, |l| l.id());
                }
                {
                    let mut incoming = inbox.signals.lock().unwrap_or_else(|e| e.into_inner());
                    for info in incoming.drain(..) {
                        thread.pending.enqueue(info);
                    }
                    thread.sigpending = recalc_sigpending(&proc.state, &thread);
                }

                // Temporarily place our thread at the end of `proc.threads` so
                // every existing signal/ptrace/rseq/syscall routine runs verbatim.
                let idx = proc.threads.len();
                proc.threads.push(thread);

                proc.collect_async(None);
                if proc.state.exit.is_some() {
                    ctx.stop_all.store(true, Ordering::Release);
                    ctx.wake_all(kick_bits::STOP);
                    break 'worker;
                }

                // If the thread is blocked or ptrace-parked, handle resume or wait!
                if super::ptrace::tracee::resumed_in_call(&proc.threads[idx]) {
                    let after = proc.resume_in_call(idx);
                    extract_new_threads(ctx, proc);
                    if after == After::Gone || proc.state.exit.is_some() {
                        if proc.state.exit.is_some() || proc.state.exec_id != ctx.initial_exec_id {
                            if proc.state.exec_id != ctx.initial_exec_id {
                                ctx.reexec_triggered.store(true, Ordering::Release);
                            }
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                        }
                        break 'worker;
                    }
                    let Some(pos) = proc.threads.iter().position(|t| t.tid == tid) else {
                        break 'worker;
                    };
                    thread_opt = Some(proc.threads.remove(pos));
                    continue 'worker;
                }

                if proc.threads[idx].blocked.is_some() {
                    let now = Instant::now();
                    wait::poll_ready(proc.threads[idx].blocked.iter_mut());
                    let can_wake = proc.threads[idx]
                        .blocked
                        .as_ref()
                        .is_some_and(|b| b.can_wake(proc.threads[idx].sigpending, now));
                    if can_wake {
                        let after = proc.resume(idx);
                        extract_new_threads(ctx, proc);
                        ctx.state_cv.notify_all();
                        if proc.state.exec_id != ctx.initial_exec_id {
                            ctx.reexec_triggered.store(true, Ordering::Release);
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                            break 'worker;
                        }
                        if after == After::Gone || proc.state.exit.is_some() {
                            if proc.state.exit.is_some() {
                                ctx.stop_all.store(true, Ordering::Release);
                                ctx.wake_all(kick_bits::STOP);
                            }
                            break 'worker;
                        }
                        let Some(pos) = proc.threads.iter().position(|t| t.tid == tid) else {
                            break 'worker;
                        };
                        thread_opt = Some(proc.threads.remove(pos));
                        continue 'worker;
                    }

                    // Sleep completely off-lock until woken!
                    let (futex_wake, fds, deadline) = {
                        let b = proc.threads[idx].blocked.as_ref().unwrap();
                        let fw = match &b.resume {
                            Resume::Futex(fw) => Some(fw.wake.clone()),
                            _ => None,
                        };
                        let dl = match (proc.state.timer_deadline(), b.wait.deadline) {
                            (Some(a), Some(b)) => Some(a.min(b)),
                            (a, b) => a.or(b),
                        };
                        (fw, b.wait.fds.clone(), dl)
                    };
                    let seen_int = futex_wake.as_ref().map_or(0, Wake::interrupt_seq);
                    q_part.enter_inactive();
                    drop(guard);

                    sleep_worker(
                        &kick,
                        &wake_pipe,
                        futex_wake.as_ref(),
                        seen_int,
                        &fds,
                        deadline,
                        ctx,
                    );

                    wake_pipe.drain();
                    q_part.leave_inactive();

                    // Re-extract our thread on the next iteration, unless an
                    // exit/execve/handoff already replaced `proc.threads` (e.g.
                    // a sibling called `execve` and renamed its thread to `pid`).
                    let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
                    if ctx.stop_all.load(Ordering::Acquire)
                        || guard.state.exit.is_some()
                        || guard.state.exec_id != ctx.initial_exec_id
                    {
                        break 'worker;
                    }
                    let Some(pos) = guard.threads.iter().position(|t| t.tid == tid) else {
                        break 'worker;
                    };
                    thread_opt = Some(guard.threads.remove(pos));
                    continue 'worker;
                }

                // Deliver pending signals before returning to user mode.
                proc.deliver_signals(idx);
                if proc.state.exit.is_some() {
                    ctx.stop_all.store(true, Ordering::Release);
                    ctx.wake_all(kick_bits::STOP);
                    break 'worker;
                }
                let Some(pos) = proc.threads.iter().position(|t| t.tid == tid) else {
                    break 'worker;
                };
                if super::ptrace::tracee::parked(&proc.threads[pos]) {
                    q_part.enter_inactive();
                    drop(guard);
                    sleep_worker(&kick, &wake_pipe, None, 0, &[], None, ctx);
                    wake_pipe.drain();
                    q_part.leave_inactive();
                    let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
                    if ctx.stop_all.load(Ordering::Acquire)
                        || guard.state.exit.is_some()
                        || guard.state.exec_id != ctx.initial_exec_id
                    {
                        break 'worker;
                    }
                    let Some(pos) = guard.threads.iter().position(|t| t.tid == tid) else {
                        break 'worker;
                    };
                    thread_opt = Some(guard.threads.remove(pos));
                    continue 'worker;
                }

                // Enforce pinned affinity on `cpu_id` before `rseq_exit` without
                // blocking while holding `ctx.proc`.
                let allowed = proc.threads[pos].cpu_affinity & ctx.cpu_slots.online_mask();
                if allowed != 0 && (allowed & (1u64 << proc.threads[pos].cpu_id)) == 0 {
                    proc.threads[pos].cpu_id = allowed.trailing_zeros();
                    if let Some(r) = &mut proc.threads[pos].rseq {
                        r.ids_changed = true;
                        r.sched_switch = true;
                    }
                }

                if !proc.rseq_exit(pos) {
                    if proc.state.exit.is_some() {
                        ctx.stop_all.store(true, Ordering::Release);
                        ctx.wake_all(kick_bits::STOP);
                        break 'worker;
                    }
                    let Some(pos2) = proc.threads.iter().position(|t| t.tid == tid) else {
                        break 'worker;
                    };
                    thread_opt = Some(proc.threads.remove(pos2));
                    continue 'worker;
                }

                let mode = super::ptrace::tracee::mode(&proc.threads[pos]);
                let step = mode.step;
                let trap = step && (!mode.block || proc.threads[pos].cpu.branch_ahead());
                let removed = proc.threads.remove(pos);
                {
                    let mut meta = inbox.meta.lock().unwrap_or_else(|e| e.into_inner());
                    if !meta.comm_dirty {
                        meta.comm = removed.comm.clone();
                    }
                    meta.sigmask = removed.sigmask;
                    meta.cpu_id = removed.cpu_id;
                    meta.sysvsem_id = removed.sysvsem.as_ref().map_or(0, |l| l.id());
                    if !meta.seccomp_dirty {
                        meta.seccomp = removed.seccomp.clone();
                        meta.no_new_privs = removed.no_new_privs;
                    }
                }
                thread_opt = Some(removed);
                (step, trap)
            };

            let mut thread = thread_opt.take().expect("worker holds thread");

            // ---- Hot User-Mode Execution (ZERO locks held!) ----
            let affinity = thread.cpu_affinity;
            let pinned_single = (affinity & ctx.cpu_slots.online_mask()).count_ones() == 1
                && ctx.cpu_slots.max_cpus() > 1;
            let cpu_slot = ctx.cpu_slots.acquire_for_mask(affinity);
            if thread.cpu_id != cpu_slot.cpu_id() {
                thread.cpu_id = cpu_slot.cpu_id();
                if let Some(r) = &mut thread.rseq {
                    let _ =
                        super::rseq::set_ids(&ctx.space, r.addr, thread.cpu_id, 0, thread.cpu_id);
                }
            }

            let pending_kicks = kick.take_all();
            if (pending_kicks & (kick_bits::TLB | kick_bits::SMC)) != 0 {
                thread.cpu.refresh_native_code();
            }
            if (pending_kicks & kick_bits::STOP) != 0 {
                thread_opt = Some(thread);
                drop(cpu_slot);
                break 'worker;
            }

            let ebr_pin = ebr.pin();
            let event = if step {
                thread.cpu.step()
            } else {
                thread.cpu.run(ctx.slice_insns)
            };
            drop(ebr_pin);
            drop(cpu_slot);
            if pinned_single && matches!(event, CpuEvent::Yield) {
                // Give another thread pinned to the same single virtual CPU an
                // immediate turn (real Linux single-CPU preemption behavior).
                std::thread::yield_now();
            }

            let irq = !matches!(
                event,
                CpuEvent::Syscall { .. }
                    | CpuEvent::ArmOabiSyscall { .. }
                    | CpuEvent::CompatSyscall { .. }
            );
            super::rseq::left_user(&mut thread, irq);

            // ---- Post-execution Kernel Handling ----
            {
                let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
                let proc: &mut LinuxProcess = &mut *guard;

                if proc.state.exit.is_some()
                    || proc.state.exec_id != ctx.initial_exec_id
                    || proc.state.fork_quiesce_tid.is_some()
                    || !super::ptrace::link_fds(&proc.state).is_empty()
                {
                    if proc.state.exec_id != ctx.initial_exec_id {
                        ctx.reexec_triggered.store(true, Ordering::Release);
                    } else {
                        proc.threads.push(thread);
                    }
                    ctx.stop_all.store(true, Ordering::Release);
                    ctx.wake_all(kick_bits::STOP);
                    break 'worker;
                }

                let idx = proc.threads.len();
                proc.threads.push(thread);

                match event {
                    CpuEvent::Syscall { nr, args } => {
                        let after = proc.enter_syscall(idx, nr, args);
                        if proc.state.exec_id != ctx.initial_exec_id {
                            ctx.reexec_triggered.store(true, Ordering::Release);
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                            break 'worker;
                        }
                        if proc.state.fork_quiesce_tid.is_some()
                            || !proc.state.children.list.is_empty()
                            || !proc.state.children.orphans.is_empty()
                            || !super::ptrace::link_fds(&proc.state).is_empty()
                        {
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                            break 'worker;
                        }
                        extract_new_threads(ctx, proc);
                        ctx.state_cv.notify_all();
                        if after == After::Gone || proc.state.exit.is_some() {
                            if proc.state.exit.is_some() {
                                ctx.stop_all.store(true, Ordering::Release);
                                ctx.wake_all(kick_bits::STOP);
                            }
                            break 'worker;
                        }
                    }
                    CpuEvent::ArmOabiSyscall { nr, args } => {
                        let after = proc.enter_syscall_abi(idx, nr, args, true);
                        if proc.state.exec_id != ctx.initial_exec_id {
                            ctx.reexec_triggered.store(true, Ordering::Release);
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                            break 'worker;
                        }
                        if proc.state.fork_quiesce_tid.is_some()
                            || !proc.state.children.list.is_empty()
                            || !proc.state.children.orphans.is_empty()
                            || !super::ptrace::link_fds(&proc.state).is_empty()
                        {
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                            break 'worker;
                        }
                        extract_new_threads(ctx, proc);
                        ctx.state_cv.notify_all();
                        if after == After::Gone || proc.state.exit.is_some() {
                            if proc.state.exit.is_some() {
                                ctx.stop_all.store(true, Ordering::Release);
                                ctx.wake_all(kick_bits::STOP);
                            }
                            break 'worker;
                        }
                    }
                    CpuEvent::CompatSyscall { nr, args } => {
                        let after = proc.enter_compat(idx, nr, args);
                        if proc.state.exec_id != ctx.initial_exec_id {
                            ctx.reexec_triggered.store(true, Ordering::Release);
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                            break 'worker;
                        }
                        if proc.state.fork_quiesce_tid.is_some()
                            || !proc.state.children.list.is_empty()
                            || !proc.state.children.orphans.is_empty()
                            || !super::ptrace::link_fds(&proc.state).is_empty()
                        {
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                            break 'worker;
                        }
                        extract_new_threads(ctx, proc);
                        ctx.state_cv.notify_all();
                        if after == After::Gone || proc.state.exit.is_some() {
                            if proc.state.exit.is_some() {
                                ctx.stop_all.store(true, Ordering::Release);
                                ctx.wake_all(kick_bits::STOP);
                            }
                            break 'worker;
                        }
                    }
                    CpuEvent::Signal(info, update) => {
                        proc.trap_signal(idx, info, update);
                        if proc.state.exit.is_some() {
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                            break 'worker;
                        }
                    }
                    CpuEvent::Yield if trap => {
                        proc.step_trap(idx);
                    }
                    CpuEvent::Yield => {
                        // Preemption boundary: mark rseq switch so critical sections restart if needed.
                        super::rseq::switched(&mut proc.threads[idx]);
                    }
                    CpuEvent::Internal(why) => {
                        let pc = proc.threads[idx].cpu.pc();
                        proc.state.exit = Some(ExitStatus::Internal(format!("{why} (pc {pc:#x})")));
                        ctx.stop_all.store(true, Ordering::Release);
                        ctx.wake_all(kick_bits::STOP);
                        break 'worker;
                    }
                }

                let Some(pos) = proc.threads.iter().position(|t| t.tid == tid) else {
                    break 'worker;
                };
                thread_opt = Some(proc.threads.remove(pos));
            }
        }

        // Return thread if we still own it (e.g. on cancellation or stop_all).
        if let Some(thread) = thread_opt {
            let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
            if !ctx.reexec_triggered.load(Ordering::Acquire) {
                guard.threads.push(thread);
            }
        }
        q_part.enter_inactive();
        rax_user_core::trace::set_current_tid(None);
        rax_observability::memtrace::set_current_actor_id(0);
        ctx.inboxes.unregister(tid);
        if ctx.active_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            ctx.state_cv.notify_all();
        }
    }

    fn extract_new_threads(ctx: &ScopedCtx<'_, '_>, proc: &mut LinuxProcess) {
        let mut known = ctx.spawned_tids.lock().unwrap_or_else(|e| e.into_inner());
        let mut fresh = Vec::new();
        let mut i = 0;
        while i < proc.threads.len() {
            if !known.contains(&proc.threads[i].tid) {
                let t = proc.threads.remove(i);
                let tid = t.tid;
                known.insert(tid);
                let wake_pipe = Arc::new(
                    WakePipe::new()
                        .unwrap_or_else(|_| panic!("failed to create Linux worker wake pipe")),
                );
                let inbox = ctx.inboxes.register(
                    tid,
                    t.kick.clone(),
                    wake_pipe.clone(),
                    t.sched.clone(),
                    t.comm.clone(),
                    t.sigmask,
                    t.cpu_id,
                    t.cpu_affinity,
                    t.sysvsem.as_ref().map_or(0, |l| l.id()),
                    t.seccomp.clone(),
                    t.no_new_privs,
                );
                fresh.push(PendingWorker {
                    thread: t,
                    wake_pipe,
                    inbox,
                });
            } else {
                i += 1;
            }
        }
        drop(known);
        if !fresh.is_empty() {
            ctx.active_workers.fetch_add(fresh.len(), Ordering::AcqRel);
            ctx.spawn_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(fresh);
            ctx.state_cv.notify_all();
        }
    }

    fn sleep_worker(
        kick: &VcpuKick,
        wake_pipe: &WakePipe,
        futex_wake: Option<&Wake>,
        seen_int: u32,
        fds: &[(rax_user_core::readiness::Descriptor, bool, bool)],
        deadline: Option<Instant>,
        ctx: &ScopedCtx<'_, '_>,
    ) {
        if ctx.stop_all.load(Ordering::Acquire)
            || ctx.cancelled.is_some_and(|c| c.load(Ordering::Acquire))
            || kick.is_pending()
        {
            return;
        }
        if let Some(fw) = futex_wake {
            fw.wait_until(seen_int, deadline);
            return;
        }
        #[cfg(unix)]
        if !fds.is_empty() {
            use std::os::fd::AsRawFd;
            let mut pfds: Vec<libc::pollfd> = Vec::with_capacity(fds.len() + 1);
            for (desc, r, w) in fds {
                let mut events = 0i16;
                if *r {
                    events |= libc::POLLIN;
                }
                if *w {
                    events |= libc::POLLOUT;
                }
                pfds.push(libc::pollfd {
                    fd: desc.as_raw_fd(),
                    events,
                    revents: 0,
                });
            }
            pfds.push(libc::pollfd {
                fd: wake_pipe.read_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
            let timeout_ms = match deadline {
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        0
                    } else {
                        ((dl - now).as_millis() as i32).clamp(1, 50)
                    }
                }
                None => 50,
            };
            // SAFETY: `pfds` is a valid contiguous array of `pollfd` entries.
            unsafe {
                let _ = libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, timeout_ms);
            }
            return;
        }
        #[cfg(not(unix))]
        let _ = (wake_pipe, fds);

        let guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
        if ctx.stop_all.load(Ordering::Acquire)
            || ctx.cancelled.is_some_and(|c| c.load(Ordering::Acquire))
            || kick.is_pending()
        {
            return;
        }
        let wait_dur = match deadline {
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    return;
                }
                (dl - now).min(Duration::from_millis(20))
            }
            None => Duration::from_millis(20),
        };
        let _ = ctx.state_cv.wait_timeout(guard, wait_dur);
    }

    let ctx_ref = &ctx;
    std::thread::scope(|scope| {
        for w in initial_workers {
            let tid = w.thread.tid;
            let _ = std::thread::Builder::new()
                .name(format!("rax-linux-{tid}"))
                .spawn_scoped(scope, move || worker_main(ctx_ref, w));
        }

        // Coordinator loop: spawn any newly cloned threads until all workers exit.
        loop {
            let new_workers: Vec<PendingWorker> = {
                let mut q = ctx_ref
                    .spawn_queue
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *q)
            };
            for w in new_workers {
                let tid = w.thread.tid;
                let _ = std::thread::Builder::new()
                    .name(format!("rax-linux-{tid}"))
                    .spawn_scoped(scope, move || worker_main(ctx_ref, w));
            }
            if ctx_ref.active_workers.load(Ordering::Acquire) == 0 {
                break;
            }
            if ctx_ref.cancelled.is_some_and(|c| c.load(Ordering::Acquire)) {
                ctx_ref.stop_all.store(true, Ordering::Release);
                ctx_ref.wake_all(kick_bits::STOP);
            }
            let guard = ctx_ref.proc.lock().unwrap_or_else(|e| e.into_inner());
            if ctx_ref.active_workers.load(Ordering::Acquire) == 0 {
                break;
            }
            let has_spawn = !ctx_ref
                .spawn_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty();
            if !has_spawn {
                let _ = ctx_ref
                    .state_cv
                    .wait_timeout(guard, Duration::from_millis(20));
            }
        }
    });
    drop(ctx);

    // Clear parallel inbox registry, drain stale stop/quiesce kicks, and restore process state.
    let proc_inner = proc_mutex.into_inner().unwrap_or_else(|e| e.into_inner());
    proc_inner.state.parallel_inboxes = None;
    for t in &proc_inner.threads {
        let _ = t.kick.take_all();
    }
    // Reclaim any EBR-deferred frames now that all worker participants dropped.
    proc_inner.state.space.ebr_domain().collect_all();

    if cancelled.is_some_and(|c| c.load(Ordering::Acquire)) && proc_inner.state.exit.is_none() {
        ParallelOutcome::Cancelled
    } else if proc_inner.state.exit.is_some() {
        ParallelOutcome::Exited
    } else {
        ParallelOutcome::ContinueLocal
    }
}
