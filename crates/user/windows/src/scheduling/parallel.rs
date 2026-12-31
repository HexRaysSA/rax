//! Host-parallel 1:1 OS-thread execution engine for [`WindowsProcess`].
//!
//! When [`UserThreadingMode::Parallel`] or [`UserThreadingMode::Auto`] executes
//! a multi-threaded Windows guest process, each guest thread (`tid`) executes
//! its user-mode instructions concurrently on its own scoped OS thread
//! (`"rax-win-{tid}"`):
//!
//! - **Hot user-mode execution**: runs completely off-lock against the
//!   lock-free [`AddressSpace`] page table, atomic guest RAM helpers, a
//!   per-thread [`EpochDomain`] EBR pin, a virtual [`CpuSlotAllocator`] slot,
//!   and an interruptible [`VcpuKick`] handle registered for cross-thread
//!   SMC/TLB invalidation and quiesce wakes.
//! - **Kernel / HLE frontier**: acquires the process mutex to execute built-in
//!   DLL services, NT syscalls, exceptions, and wait polling, then immediately
//!   notifies `state_cv` so waiting siblings wake without a 1 ms polling delay.
//! - **Deadlock-free single-leader quiesce**: cross-thread services that inspect
//!   or mutate `Proc.threads` (`SuspendThread`, `QueueUserAPC`,
//!   `GetThreadContext`, `LoadLibrary`, `ExitProcess`, raw NT syscalls, etc.)
//!   acquire `quiesce_owner`, kick every in-flight worker, and wait until all
//!   off-lock threads have returned their [`Thread`] into `Proc.threads` before
//!   dispatching, guaranteeing 100% visibility and zero thread-table races.

use rax_core::time::{Duration, Instant};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::{
    Scheduler, apply_outcome, begin_apcs, handle_stop, next_deadline, run_cpu, shutdown,
    tick_timers,
};
use crate::arch::{CpuStop, WinArch};
use crate::hle::dispatch::{self, Outcome};
use crate::process::{ExitStatus, Proc, ThreadState};
use crate::sync;
use crate::traps::Trap;
use rax_core::error::MemoryAccessKind;
use rax_core::sync::{VcpuKick, kick_bits};
use rax_user_core::sched::{CpuSlotAllocator, UserThreadingMode};

/// Maximum fallback wait slice when kernel waitable timers or threadpool
/// wait-packets are active. When no timers are armed, workers sleep
/// indefinitely on `state_cv` until signaled (zero polling overhead).
const TIMER_POLL_CAP: Duration = Duration::from_millis(5);

/// Result of a parallel execution pass over a root Windows process.
pub(crate) enum ParallelExit {
    /// Process reached a terminal exit status.
    Complete(ExitStatus),
    /// A guest child process was spawned; yield back to `family::Scheduler`.
    HasChildren,
    /// Caller cancelled execution.
    Cancelled,
}

/// Returns whether the given process configuration should use host-parallel
/// 1:1 execution when multiple guest threads are live.
pub(crate) fn should_run_parallel(p: &Proc) -> bool {
    match p.cfg.threading_mode {
        UserThreadingMode::Deterministic => false,
        UserThreadingMode::Parallel => true,
        UserThreadingMode::Auto => {
            if p.cfg.seed.is_some() && p.cfg.cpus.is_none() {
                false
            } else {
                p.threads.len() > 1
            }
        }
    }
}

/// Returns `true` if `stop` can safely run against `Proc` while sibling threads
/// continue executing user-mode code off-lock (i.e. it will not look up or
/// mutate another live thread inside `Proc.threads`).
fn stop_is_fast_local(p: &Proc, stop: &CpuStop) -> bool {
    match stop {
        CpuStop::Yield => true,
        CpuStop::Fault(f)
            if f.access == MemoryAccessKind::Fetch
                && f.addr == f.pc
                && f.kind == rax_user_cpu::AccessFaultKind::Permission =>
        {
            match p.traps.lookup(f.pc) {
                Some(Trap::Entry(api)) => matches!(
                    api.name,
                    "WaitForSingleObject"
                        | "WaitForSingleObjectEx"
                        | "WaitForMultipleObjects"
                        | "WaitForMultipleObjectsEx"
                        | "SignalObjectAndWait"
                        | "Sleep"
                        | "SleepEx"
                        | "SwitchToThread"
                        | "SetEvent"
                        | "ResetEvent"
                        | "PulseEvent"
                        | "ReleaseMutex"
                        | "ReleaseSemaphore"
                        | "EnterCriticalSection"
                        | "TryEnterCriticalSection"
                        | "LeaveCriticalSection"
                        | "InitializeCriticalSection"
                        | "InitializeCriticalSectionAndSpinCount"
                        | "InitializeCriticalSectionEx"
                        | "DeleteCriticalSection"
                        | "RtlEnterCriticalSection"
                        | "RtlTryEnterCriticalSection"
                        | "RtlLeaveCriticalSection"
                        | "AcquireSRWLockExclusive"
                        | "AcquireSRWLockShared"
                        | "TryAcquireSRWLockExclusive"
                        | "TryAcquireSRWLockShared"
                        | "ReleaseSRWLockExclusive"
                        | "ReleaseSRWLockShared"
                        | "RtlAcquireSRWLockExclusive"
                        | "RtlAcquireSRWLockShared"
                        | "RtlReleaseSRWLockExclusive"
                        | "RtlReleaseSRWLockShared"
                        | "SleepConditionVariableCS"
                        | "SleepConditionVariableSRW"
                        | "WakeConditionVariable"
                        | "WakeAllConditionVariable"
                        | "RtlSleepConditionVariableCS"
                        | "RtlSleepConditionVariableSRW"
                        | "RtlWakeConditionVariable"
                        | "RtlWakeAllConditionVariable"
                        | "WaitOnAddress"
                        | "WakeByAddressSingle"
                        | "WakeByAddressAll"
                        | "RtlWaitOnAddress"
                        | "RtlWakeAddressSingle"
                        | "RtlWakeAddressAll"
                        | "GetCurrentThreadId"
                        | "GetCurrentProcessId"
                        | "GetLastError"
                        | "SetLastError"
                        | "TlsGetValue"
                        | "TlsSetValue"
                        | "FlsGetValue"
                        | "FlsSetValue"
                        | "HeapAlloc"
                        | "HeapFree"
                        | "HeapReAlloc"
                        | "HeapSize"
                        | "GetProcessHeap"
                        | "VirtualAlloc"
                        | "VirtualFree"
                        | "VirtualProtect"
                        | "QueryPerformanceCounter"
                        | "QueryPerformanceFrequency"
                        | "GetTickCount"
                        | "GetTickCount64"
                        | "GetSystemTime"
                        | "GetSystemTimeAsFileTime"
                        | "GetSystemTimePreciseAsFileTime"
                        | "ReadFile"
                        | "WriteFile"
                        | "GetStdHandle"
                ),
                _ => false,
            }
        }
        _ => false,
    }
}

struct Shared<'a> {
    proc: &'a mut Proc,
    last_exit: u32,
    in_flight: HashMap<u32, Arc<VcpuKick>>,
    quiesce_owner: Option<u32>,
    spawned: HashSet<u32>,
    pending_spawns: Vec<u32>,
    main_tid: Option<u32>,
    main_attached: bool,
    stop_all: bool,
    yield_for_children: bool,
}

impl Shared<'_> {
    fn kick_all_in_flight(&self, bits: u32) {
        for kick in self.in_flight.values() {
            kick.raise(bits);
        }
    }

    /// Whether the process has come to its end, also because the caller was its
    /// last thread.
    fn is_over(&mut self) -> bool {
        let has_ended = self.proc.exit_code.is_some() || self.proc.failure.is_some();
        let is_empty = self.proc.threads.is_empty() && self.in_flight.is_empty();
        if is_empty && !has_ended {
            self.proc.end(self.last_exit);
        }
        is_empty || has_ended
    }

    fn enqueue_new_threads(&mut self) -> bool {
        let mut added = false;
        for &tid in self.proc.threads.keys() {
            if self.spawned.insert(tid) {
                self.pending_spawns.push(tid);
                added = true;
            }
        }
        added
    }

    fn thread_can_pass_startup_gate(
        &self,
        tid: u32,
        main: bool,
        attached: bool,
        obj: crate::objects::ObjId,
    ) -> bool {
        if self.main_attached || main || attached {
            return true;
        }
        let _ = tid;
        self.proc
            .objects
            .thread_creation_flags(obj)
            .is_some_and(|flags| flags & 0x20 != 0)
    }
}

struct SyncState<'a> {
    inner: Mutex<Shared<'a>>,
    state_cv: Condvar,
    quiesce_cv: Condvar,
    spawn_cv: Condvar,
    space: rax_user_core::mm::AddressSpace,
    cpu_slots: Arc<CpuSlotAllocator>,
    slice_insns: u64,
    cancelled: Option<&'a AtomicBool>,
}

/// Runs `proc` across true 1:1 host OS threads (`"rax-win-{tid}"`) until exit,
/// cancellation, or child-process creation.
pub(crate) fn run_parallel(
    proc: &mut Proc,
    root_sched: &mut Scheduler,
    cancelled: Option<&AtomicBool>,
) -> ParallelExit {
    if let Some(status) = &root_sched.terminal {
        return ParallelExit::Complete(status.clone());
    }
    let space = proc.space.clone();
    let slice_insns = proc.cfg.slice_insns.max(1);
    let cpu_slots = Arc::new(CpuSlotAllocator::new(proc.virtual_cpus));

    let main_tid = proc.threads.values().find(|t| t.main).map(|t| t.tid);
    let main_attached = proc
        .threads
        .values()
        .find(|t| t.main)
        .map_or(true, |t| t.attached);
    let initial_tids: Vec<u32> = proc.threads.keys().copied().collect();
    let spawned: HashSet<u32> = initial_tids.iter().copied().collect();

    let shared = SyncState {
        inner: Mutex::new(Shared {
            proc,
            last_exit: root_sched.last_exit,
            in_flight: HashMap::new(),
            quiesce_owner: None,
            spawned,
            pending_spawns: Vec::new(),
            main_tid,
            main_attached,
            stop_all: false,
            yield_for_children: false,
        }),
        state_cv: Condvar::new(),
        quiesce_cv: Condvar::new(),
        spawn_cv: Condvar::new(),
        space,
        cpu_slots,
        slice_insns,
        cancelled,
    };

    std::thread::scope(|scope| {
        let mut live_workers = 0usize;
        for tid in initial_tids {
            spawn_worker(scope, &shared, tid);
            live_workers += 1;
        }

        // Coordinator loop: spawns OS threads for newly created guest threads
        // and drives periodic wakeups if cancellation is signaled externally.
        let mut guard = shared.inner.lock().unwrap();
        loop {
            while let Some(tid) = guard.pending_spawns.pop() {
                spawn_worker(scope, &shared, tid);
                live_workers += 1;
            }
            if shared
                .cancelled
                .is_some_and(|flag| flag.load(Ordering::Acquire))
                && !guard.stop_all
            {
                guard.stop_all = true;
                guard.kick_all_in_flight(kick_bits::STOP);
                shared.state_cv.notify_all();
            }
            let done = guard.stop_all
                || guard.yield_for_children
                || guard.proc.exit_code.is_some()
                || guard.proc.failure.is_some()
                || (guard.proc.threads.is_empty() && guard.in_flight.is_empty());
            if done {
                guard.stop_all = true;
                guard.kick_all_in_flight(kick_bits::STOP);
                shared.state_cv.notify_all();
                shared.quiesce_cv.notify_all();
                break;
            }
            if shared.cancelled.is_some() {
                let (next, _) = shared.spawn_cv.wait_timeout(guard, TIMER_POLL_CAP).unwrap();
                guard = next;
            } else {
                guard = shared.spawn_cv.wait(guard).unwrap();
            }
        }
        let _ = live_workers;
        drop(guard);
    });

    // All worker threads have joined; exclusive access to `proc` is restored.
    let inner = shared.inner.into_inner().unwrap();
    inner.proc.parallel_in_flight = 0;
    root_sched.last_exit = inner.last_exit;

    if inner.yield_for_children && inner.proc.exit_code.is_none() && inner.proc.failure.is_none() {
        return ParallelExit::HasChildren;
    }
    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire))
        && inner.proc.exit_code.is_none()
        && inner.proc.failure.is_none()
    {
        return ParallelExit::Cancelled;
    }
    if let Some(message) = inner.proc.failure.clone() {
        let status = ExitStatus::Internal(message);
        root_sched.terminal = Some(status.clone());
        return ParallelExit::Complete(status);
    }
    let code = inner.proc.exit_code.unwrap_or(inner.last_exit);
    let status = shutdown(inner.proc, code);
    root_sched.terminal = Some(status.clone());
    ParallelExit::Complete(status)
}

fn spawn_worker<'scope, 'env, 'a>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    shared: &'env SyncState<'a>,
    tid: u32,
) {
    let builder = std::thread::Builder::new().name(format!("rax-win-{tid:x}"));
    let res = builder.spawn_scoped(scope, move || worker_loop(shared, tid));
    if res.is_err() {
        // Fallback if OS thread creation hits a host limit: signal failure cleanly.
        let mut g = shared.inner.lock().unwrap();
        g.proc
            .fail(format!("failed to spawn host thread for Windows TID {tid}"));
        g.stop_all = true;
        g.kick_all_in_flight(kick_bits::STOP);
        shared.state_cv.notify_all();
        shared.spawn_cv.notify_all();
    }
}

fn acquire_quiesce<'ctx, 'proc>(
    shared: &'ctx SyncState<'proc>,
    mut guard: std::sync::MutexGuard<'ctx, Shared<'proc>>,
    tid: u32,
) -> std::sync::MutexGuard<'ctx, Shared<'proc>> {
    while guard.quiesce_owner.is_some() && guard.quiesce_owner != Some(tid) {
        guard = shared.state_cv.wait(guard).unwrap();
    }
    guard.quiesce_owner = Some(tid);
    guard.kick_all_in_flight(kick_bits::QUIESCE);
    while !guard.in_flight.is_empty() {
        guard = shared.quiesce_cv.wait(guard).unwrap();
    }
    guard
}

fn release_quiesce(shared: &SyncState<'_>, guard: &mut Shared<'_>, tid: u32) {
    if guard.quiesce_owner == Some(tid) {
        guard.quiesce_owner = None;
        shared.state_cv.notify_all();
    }
}

fn worker_loop(shared: &SyncState<'_>, tid: u32) {
    let _ordering = rax_user_core::sched::run_guest(None, true);
    let _recorded = rax_user_cpu::recording::Worker;
    // Another fiber of the thread has another CPU.
    let mut kick = Arc::new(VcpuKick::new());
    let ebr_part = shared.space.ebr_domain().register();

    loop {
        let mut g = shared.inner.lock().unwrap();

        // Wait if another thread currently owns a stop-the-world quiesce barrier.
        while g.quiesce_owner.is_some() && g.quiesce_owner != Some(tid) && !g.stop_all {
            g = shared.state_cv.wait(g).unwrap();
        }

        if g.stop_all
            || g.yield_for_children
            || g.proc.exit_code.is_some()
            || g.proc.failure.is_some()
        {
            shared.spawn_cv.notify_all();
            return;
        }
        if shared
            .cancelled
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            g.stop_all = true;
            g.kick_all_in_flight(kick_bits::STOP);
            shared.state_cv.notify_all();
            shared.spawn_cv.notify_all();
            return;
        }

        // Refresh process-wide memory notifications, timers, and wait packets.
        let limit = g.proc.vm.commit_limit();
        let committed = g.proc.vm.committed_bytes();
        g.proc
            .objects
            .refresh_memory_notifications(limit.saturating_sub(committed), limit);
        let now = Instant::now();
        if let Err(error) = tick_timers(g.proc, now) {
            g.proc.fail(format!("timer expiration failed: {error}"));
            g.stop_all = true;
            g.kick_all_in_flight(kick_bits::STOP);
            shared.state_cv.notify_all();
            shared.spawn_cv.notify_all();
            return;
        }
        if let Err(error) = sync::pump_wait_packets(g.proc) {
            g.proc
                .fail(format!("wait-packet notification failed: {error:?}"));
            g.stop_all = true;
            g.kick_all_in_flight(kick_bits::STOP);
            shared.state_cv.notify_all();
            shared.spawn_cv.notify_all();
            return;
        }
        if let Err(error) = crate::dll::threadpool::poll_event_waits(g.proc) {
            g.proc.fail(error);
            g.stop_all = true;
            g.kick_all_in_flight(kick_bits::STOP);
            shared.state_cv.notify_all();
            shared.spawn_cv.notify_all();
            return;
        }

        // Fetch our thread from `Proc.threads`. If already destroyed (e.g.
        // terminated by `ExitProcess`), exit this OS worker cleanly.
        let Some(mut t) = g.proc.threads.remove(&tid) else {
            if g.proc.threads.is_empty() && g.in_flight.is_empty() {
                g.stop_all = true;
                shared.spawn_cv.notify_all();
            }
            return;
        };
        g.proc.record_thread(tid);

        // 1. Check termination, already-exited, suspension, startup gate, or wait state.
        if let Some(code) = t.terminate.take() {
            if let ThreadState::Waiting(wait) = &t.state {
                if let Err(error) = sync::on_cancel(g.proc, tid, wait) {
                    g.proc.threads.insert(tid, t);
                    g.proc
                        .fail(format!("thread cancellation failed: {error:?}"));
                    g.stop_all = true;
                    shared.state_cv.notify_all();
                    shared.spawn_cv.notify_all();
                    return;
                }
            }
            // Quiesce before final teardown so last-thread check sees exact state.
            g.proc.threads.insert(tid, t);
            g = acquire_quiesce(shared, g, tid);
            let Some(t) = g.proc.threads.remove(&tid) else {
                release_quiesce(shared, &mut g, tid);
                return;
            };
            let mut last_exit = g.last_exit;
            apply_outcome(g.proc, t, Outcome::ThreadTerminate(code), &mut last_exit);
            g.last_exit = last_exit;
            release_quiesce(shared, &mut g, tid);
            if g.is_over() {
                g.stop_all = true;
            }
            shared.state_cv.notify_all();
            shared.spawn_cv.notify_all();
            return;
        }

        if let ThreadState::Exited(code) = t.state {
            g.proc.threads.insert(tid, t);
            g = acquire_quiesce(shared, g, tid);
            let Some(t) = g.proc.threads.remove(&tid) else {
                release_quiesce(shared, &mut g, tid);
                return;
            };
            let mut last_exit = g.last_exit;
            apply_outcome(g.proc, t, Outcome::ThreadExit(code), &mut last_exit);
            g.last_exit = last_exit;
            let exited = !g.proc.threads.contains_key(&tid);
            if g.is_over() {
                g.stop_all = true;
            }
            release_quiesce(shared, &mut g, tid);
            shared.state_cv.notify_all();
            shared.spawn_cv.notify_all();
            if exited || g.stop_all {
                return;
            }
            continue;
        }

        if t.suspend > 0 || !g.thread_can_pass_startup_gate(tid, t.main, t.attached, t.obj) {
            g.proc.threads.insert(tid, t);
            drop(shared.state_cv.wait(g).unwrap());
            continue;
        }

        if let ThreadState::Waiting(wait) = &t.state {
            let wait_clone = wait.clone();
            match sync::poll(g.proc, tid, &wait_clone, now, !t.apcs.is_empty()) {
                Ok(Some(status)) => {
                    if let Err(error) = sync::on_cancel(g.proc, tid, &wait_clone) {
                        g.proc.threads.insert(tid, t);
                        g.proc
                            .fail(format!("completed wait cleanup failed: {error:?}"));
                        g.stop_all = true;
                        shared.state_cv.notify_all();
                        shared.spawn_cv.notify_all();
                        return;
                    }
                    t.state = ThreadState::Ready;
                    let outcome = if let sync::Wait::PostedMessage {
                        output,
                        minimum,
                        maximum,
                    } = wait_clone
                    {
                        crate::process::services::resume_posted_message(
                            g.proc, &mut t, output, minimum, maximum,
                        )
                    } else if status == sync::WAIT_IO_COMPLETION && !t.apcs.is_empty() {
                        begin_apcs(g.proc, &mut t, Some(status))
                    } else {
                        dispatch::wait_complete(g.proc, &mut t, status)
                    };
                    let mut last_exit = g.last_exit;
                    apply_outcome(g.proc, t, outcome, &mut last_exit);
                    g.last_exit = last_exit;
                    if g.enqueue_new_threads() {
                        shared.spawn_cv.notify_all();
                    }
                    shared.state_cv.notify_all();
                    continue;
                }
                Ok(None) => {
                    // Event-driven sleep: put `Thread` back into `Proc.threads`
                    // so siblings/quiesce can inspect or signal it cleanly, then
                    // sleep on `state_cv` until signaled or the next deadline.
                    let deadline = wait_clone
                        .deadline()
                        .into_iter()
                        .chain(next_deadline(g.proc))
                        .min();
                    g.proc.threads.insert(tid, t);
                    if let Some(at) = deadline {
                        let delay = at.saturating_duration_since(Instant::now());
                        if !delay.is_zero() {
                            let _ = shared
                                .state_cv
                                .wait_timeout(g, delay.min(TIMER_POLL_CAP))
                                .unwrap();
                        }
                    } else if shared.cancelled.is_some() {
                        let _ = shared.state_cv.wait_timeout(g, TIMER_POLL_CAP).unwrap();
                    } else {
                        drop(shared.state_cv.wait(g).unwrap());
                    }
                    continue;
                }
                Err(error) => {
                    if let Err(cleanup) = sync::on_cancel(g.proc, tid, &wait_clone) {
                        g.proc.threads.insert(tid, t);
                        g.proc.fail(format!(
                            "faulted wait cleanup failed: {cleanup:?}; original: {error:?}"
                        ));
                        g.stop_all = true;
                        shared.state_cv.notify_all();
                        shared.spawn_cv.notify_all();
                        return;
                    }
                    t.state = ThreadState::Ready;
                    let outcome = dispatch::wait_failed(g.proc, &mut t, error);
                    let mut last_exit = g.last_exit;
                    apply_outcome(g.proc, t, outcome, &mut last_exit);
                    g.last_exit = last_exit;
                    shared.state_cv.notify_all();
                    continue;
                }
            }
        }

        // 2. Refresh startup debug & observe resume.
        if let Err(status) = crate::process::native_start::refresh_startup_debug(g.proc, &mut t) {
            g.proc.failure = Some(format!(
                "native startup debug context failed: {status:#010x}"
            ));
            g.proc.threads.insert(tid, t);
            g.stop_all = true;
            shared.state_cv.notify_all();
            shared.spawn_cv.notify_all();
            return;
        }
        crate::process::native_start::observe_resume(g.proc, &mut t);

        if t.main && t.attached && !g.main_attached {
            g.main_attached = true;
            shared.state_cv.notify_all();
        }

        // 3. Handle immediate pre-run wait completion or thread-start APC delivery.
        if let Some(status) = t.wait_status.take() {
            let outcome = dispatch::wait_complete(g.proc, &mut t, status);
            let mut last_exit = g.last_exit;
            apply_outcome(g.proc, t, outcome, &mut last_exit);
            g.last_exit = last_exit;
            if g.enqueue_new_threads() {
                shared.spawn_cv.notify_all();
            }
            shared.state_cv.notify_all();
            continue;
        }
        if t.cpu.pc() == g.proc.traps.thread_start() && !t.apcs.is_empty() {
            let outcome = begin_apcs(g.proc, &mut t, None);
            let mut last_exit = g.last_exit;
            apply_outcome(g.proc, t, outcome, &mut last_exit);
            g.last_exit = last_exit;
            if g.enqueue_new_threads() {
                shared.spawn_cv.notify_all();
            }
            shared.state_cv.notify_all();
            continue;
        }

        // 4. Hybrid ARM64EC/code-bitmap threads execute routed slices under lock;
        //    all ordinary x86, x64, and ARM64 threads run completely OFF-LOCK!
        let is_hybrid = g.proc.arch == WinArch::X64
            && (g.proc.modules.has_hybrid_code()
                || g.proc.vm.has_code_bitmap()
                || t.cpu.is_arm64ec());

        let begun = rax_core::timing::tsc();
        let stop = if is_hybrid {
            run_cpu(g.proc, &mut t.cpu, shared.slice_insns)
        } else {
            if !Arc::ptr_eq(&kick, t.cpu.kick()) {
                kick = Arc::clone(t.cpu.kick());
                shared.space.register_kick(&kick);
                ebr_part.set_kick(&kick);
            }
            // Pause and stop requests so far are obeyed: this thread holds the
            // lock. A later one stays in the kick and ends the run.
            kick.take_all();
            g.in_flight.insert(tid, Arc::clone(&kick));
            g.proc.parallel_in_flight = g.in_flight.len();
            drop(g);

            // === TRUE PARALLEL OFF-LOCK USER-MODE EXECUTION ===
            let _slot = shared.cpu_slots.acquire();
            let _ebr_pin = ebr_part.pin();
            let stop = t.cpu.run(shared.slice_insns);
            drop(_ebr_pin);
            drop(_slot);

            // Re-acquire kernel mutex and unregister from `in_flight`.
            g = shared.inner.lock().unwrap();
            g.in_flight.remove(&tid);
            g.proc.parallel_in_flight = g.in_flight.len();
            if g.in_flight.is_empty() {
                shared.quiesce_cv.notify_all();
            }
            stop
        };
        t.cycles += rax_core::timing::tsc().wrapping_sub(begun);

        // If a sibling is quiescing right now (e.g. SuspendThread / ExitProcess),
        // park our `Thread` in `Proc.threads` immediately before processing a
        // pure Yield, or wait for the quiesce to finish!
        if g.quiesce_owner.is_some() && g.quiesce_owner != Some(tid) {
            if matches!(stop, CpuStop::Yield) {
                g.proc.threads.insert(tid, t);
                shared.quiesce_cv.notify_all();
                while g.quiesce_owner.is_some() && !g.stop_all {
                    g = shared.state_cv.wait(g).unwrap();
                }
                continue;
            }
            // For a real trap/fault/syscall while someone else owns quiesce,
            // park `t` briefly so their quiesce completes, wait for release,
            // then re-take `t` and handle `stop` cleanly!
            g.proc.threads.insert(tid, t);
            shared.quiesce_cv.notify_all();
            while g.quiesce_owner.is_some() && !g.stop_all {
                g = shared.state_cv.wait(g).unwrap();
            }
            if g.stop_all || g.proc.exit_code.is_some() || g.proc.failure.is_some() {
                return;
            }
            let Some(restored) = g.proc.threads.remove(&tid) else {
                return;
            };
            t = restored;
        }

        // Fast path: pure time-slice yield touches zero shared state!
        if matches!(stop, CpuStop::Yield) {
            g.proc.threads.insert(tid, t);
            continue;
        }

        // If `stop` may inspect or mutate other live threads (`SuspendThread`,
        // `QueueUserAPC`, `LoadLibrary`, `ExitProcess`, raw NT syscalls, etc.),
        // quiesce all in-flight siblings first so `Proc.threads` is complete.
        let mut holds_quiesce = false;
        if !stop_is_fast_local(g.proc, &stop) && !g.in_flight.is_empty() {
            g.proc.threads.insert(tid, t);
            g = acquire_quiesce(shared, g, tid);
            holds_quiesce = true;
            if g.stop_all || g.proc.exit_code.is_some() || g.proc.failure.is_some() {
                release_quiesce(shared, &mut g, tid);
                return;
            }
            let Some(restored) = g.proc.threads.remove(&tid) else {
                release_quiesce(shared, &mut g, tid);
                return;
            };
            t = restored;
        }

        let outcome = handle_stop(g.proc, &mut t, stop);

        // If an ordinary fast-path call produced a process-wide or final-thread
        // exit while siblings are still in flight, quiesce before `apply_outcome`
        // so peer teardown sees every thread in `Proc.threads`!
        let needs_exit_quiesce = matches!(
            outcome,
            Outcome::ProcessExit(_)
                | Outcome::ProcessTerminate(_)
                | Outcome::ThreadExit(_)
                | Outcome::ThreadTerminate(_)
        );
        if needs_exit_quiesce && !holds_quiesce && !g.in_flight.is_empty() {
            g.proc.threads.insert(tid, t);
            g = acquire_quiesce(shared, g, tid);
            holds_quiesce = true;
            let Some(restored) = g.proc.threads.remove(&tid) else {
                release_quiesce(shared, &mut g, tid);
                return;
            };
            t = restored;
        }

        let mut last_exit = g.last_exit;
        apply_outcome(g.proc, t, outcome, &mut last_exit);
        g.last_exit = last_exit;

        if let Some(mtid) = g.main_tid
            && !g.main_attached
            && g.proc.threads.get(&mtid).is_some_and(|mt| mt.attached)
        {
            g.main_attached = true;
        }

        if g.proc.children.has_newborn() {
            g.yield_for_children = true;
            g.stop_all = true;
            g.kick_all_in_flight(kick_bits::STOP);
            shared.spawn_cv.notify_all();
        }
        if g.enqueue_new_threads() {
            shared.spawn_cv.notify_all();
        }

        let thread_gone = !g.proc.threads.contains_key(&tid);
        if g.is_over() {
            g.stop_all = true;
            g.kick_all_in_flight(kick_bits::STOP);
            shared.spawn_cv.notify_all();
        }

        if holds_quiesce {
            release_quiesce(shared, &mut g, tid);
        }
        shared.state_cv.notify_all();

        if thread_gone || g.stop_all {
            return;
        }
    }
}
