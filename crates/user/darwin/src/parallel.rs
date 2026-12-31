//! Host-parallel 1:1 OS-thread execution engine for [`DarwinProcess`].
//!
//! - Each live guest thread (`tid`) executes guest instructions off-lock on
//!   its own `"rax-darwin-{tid}"` OS thread against the lock-free
//!   [`AddressSpace`](rax_user_core::mm::AddressSpace), pinned with
//!   [`EpochDomain`](rax_core::sync::ebr::EpochDomain) and assigned a virtual CPU
//!   slot via [`CpuSlotAllocator`].
//! - Syscalls, Mach traps, MIG servers, exceptions, signals, `ulock`, and
//!   `psynch` acquire the process mutex briefly and notify sleeping sibling
//!   threads via `state_cv` + per-thread [`WakePipe`].
//! - Such a kernel entry needs every thread at an instruction boundary, because
//!   it may address any of them. It waits [`PATIENCE`] for the slices that run,
//!   and then ends them with [`kick_bits::QUIESCE`].
//! - `execve`, `exit`, `fork` (in host-service mode), and task suspension
//!   cleanly drain and join every worker thread before handing control back to
//!   [`DarwinProcess`], guaranteeing zero POSIX multithreaded-`fork()` hazards.

use rax_core::time::{Duration, Instant};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::process::{DarwinProcess, ExitStatus, Thread};
use super::scheduling::UserSlice;
use super::signal;
use super::syscall;
use rax_core::sync::{VcpuKick, kick_bits};
use rax_user_core::fork::ParallelForkGuard;
use rax_user_core::sched::{CpuSlotAllocator, WakePipe};

pub(super) enum ParallelOutcome {
    Exited,
    ContinueLocal,
    Cancelled,
}

/// How long a thread that has left the guest waits for the others before it
/// calls them. Threads that make many system calls leave by themselves in this
/// time, and only one that computes loses the rest of its slice.
const PATIENCE: Duration = Duration::from_micros(20);

struct WorkerWake {
    kick: Arc<VcpuKick>,
    wake_pipe: Arc<WakePipe>,
}

/// Run a multi-threaded `DarwinProcess` across true 1:1 host OS threads until
/// exit, `execve`, host-`fork` quiesce, cancellation, or cooperative handoff.
pub(super) fn run_parallel(
    process: &mut DarwinProcess,
    cancelled: Option<&AtomicBool>,
) -> ParallelOutcome {
    let _fork_guard = ParallelForkGuard::enter();
    #[cfg(target_os = "macos")]
    super::bridge::mirror::before_workers(&mut process.proc);

    let space = process.proc.space.clone();
    let cpu_slots = Arc::new(CpuSlotAllocator::new(u32::from(
        process.proc.machine.ncpus.max(1),
    )));
    let slice_insns = process.proc.config.slice_insns;

    // Queue identities only. A thread stays visible to kernel services until
    // its worker actually starts a slice, including during host thread startup.
    let initial_threads: Vec<u64> = process.proc.threads.keys().copied().collect();
    let initial_tids: HashSet<_> = initial_threads.iter().copied().collect();

    struct Scheduler<'a> {
        process: &'a mut DarwinProcess,
        /// The kicks of the CPUs in the guest.
        running: Vec<Arc<VcpuKick>>,
        /// Threads that have left the guest and wait for the others.
        returning: usize,
    }
    let proc_mutex = Mutex::new(Scheduler {
        process,
        running: Vec::new(),
        returning: 0,
    });
    let state_cv = Condvar::new();
    let workers_map: Mutex<HashMap<u64, WorkerWake>> = Mutex::new(HashMap::new());
    let spawned_tids = Mutex::new(initial_tids);
    let spawn_queue: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let active_workers = AtomicUsize::new(initial_threads.len());
    let stop_all = AtomicBool::new(false);

    struct ScopedCtx<'ctx, 'proc> {
        proc: &'ctx Mutex<Scheduler<'proc>>,
        space: rax_user_core::mm::AddressSpace,
        cpu_slots: Arc<CpuSlotAllocator>,
        state_cv: &'ctx Condvar,
        workers_map: &'ctx Mutex<HashMap<u64, WorkerWake>>,
        spawned_tids: &'ctx Mutex<HashSet<u64>>,
        spawn_queue: &'ctx Mutex<Vec<u64>>,
        active_workers: &'ctx AtomicUsize,
        stop_all: &'ctx AtomicBool,
        slice_insns: u64,
        cancelled: Option<&'ctx AtomicBool>,
    }

    impl ScopedCtx<'_, '_> {
        fn wake_all(&self, bits: u32) {
            let targets: Vec<(Arc<VcpuKick>, Arc<WakePipe>)> = {
                let map = self.workers_map.lock().unwrap_or_else(|e| e.into_inner());
                map.values()
                    .map(|w| (w.kick.clone(), w.wake_pipe.clone()))
                    .collect()
            };
            for (k, p) in targets {
                k.raise(bits);
                p.signal();
            }
            self.state_cv.notify_all();
        }
    }

    let ctx = ScopedCtx {
        proc: &proc_mutex,
        space,
        cpu_slots,
        state_cv: &state_cv,
        workers_map: &workers_map,
        spawned_tids: &spawned_tids,
        spawn_queue: &spawn_queue,
        active_workers: &active_workers,
        stop_all: &stop_all,
        slice_insns,
        cancelled,
    };

    fn queue_new_threads(ctx: &ScopedCtx<'_, '_>, proc: &mut DarwinProcess) {
        let mut known = ctx.spawned_tids.lock().unwrap_or_else(|e| e.into_inner());
        let new_tids: Vec<u64> = proc
            .proc
            .threads
            .keys()
            .copied()
            .filter(|tid| !known.contains(tid))
            .collect();
        known.extend(new_tids.iter().copied());
        drop(known);
        if !new_tids.is_empty() {
            ctx.active_workers
                .fetch_add(new_tids.len(), Ordering::AcqRel);
            ctx.spawn_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(new_tids);
            ctx.state_cv.notify_all();
        }
    }

    fn sleep_worker(
        wake_pipe: &WakePipe,
        fds: &[(i32, bool, bool)],
        deadline: Option<Instant>,
        ctx: &ScopedCtx<'_, '_>,
    ) {
        if ctx.stop_all.load(Ordering::Acquire)
            || ctx.cancelled.is_some_and(|c| c.load(Ordering::Acquire))
        {
            return;
        }
        #[cfg(unix)]
        if !fds.is_empty() {
            let mut pfds: Vec<libc::pollfd> = Vec::with_capacity(fds.len() + 1);
            for &(fd, r, w) in fds {
                let mut events = 0i16;
                if r {
                    events |= libc::POLLIN;
                }
                if w {
                    events |= libc::POLLOUT;
                }
                pfds.push(libc::pollfd {
                    fd,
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
                        ((dl - now).as_millis() as i32).clamp(1, 20)
                    }
                }
                None => 20,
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

    fn worker_main(ctx: &ScopedCtx<'_, '_>, tid: u64) {
        let _ordering = rax_user_core::sched::run_guest(None, true);
        let _recorded = rax_user_cpu::recording::Worker;
        // `thread_set_state` and `setcontext` replace the CPU of a thread.
        let mut kick = Arc::new(VcpuKick::new());
        let wake_pipe =
            Arc::new(WakePipe::new().expect("failed to create Darwin worker wake pipe"));
        let ebr = ctx.space.ebr_domain().register();
        let publish = |kick: &Arc<VcpuKick>| {
            let mut map = ctx.workers_map.lock().unwrap_or_else(|e| e.into_inner());
            let wake = WorkerWake {
                kick: kick.clone(),
                wake_pipe: wake_pipe.clone(),
            };
            map.insert(tid, wake);
        };
        publish(&kick);

        'worker: loop {
            // This iteration answers the requests so far. A later one stays in
            // the kick and ends the run.
            let requests = kick.take_all();
            if requests & kick_bits::STOP != 0
                || ctx.stop_all.load(Ordering::Acquire)
                || ctx.cancelled.is_some_and(|c| c.load(Ordering::Acquire))
            {
                break 'worker;
            }

            // ---- Pre-entry: timers, kevent, posted wakes, sleep check ----
            let (mut thread, slice) = {
                let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
                while guard.returning != 0 {
                    guard = ctx.state_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                let dp = &mut *guard.process;

                if dp.proc.exit.is_some()
                    || dp.proc.exec.is_some()
                    || dp.proc.parallel_quiesce_requested
                    || !dp.proc.spawned.is_empty()
                {
                    ctx.stop_all.store(true, Ordering::Release);
                    ctx.wake_all(kick_bits::STOP);
                    break 'worker;
                }

                // Pump process timers, kevents, bridges, and posted wakes.
                signal::timer::expire_real(&mut dp.proc);
                syscall::mach::timer::expire(&mut dp.proc);
                super::kevent::pump(&mut dp.proc);
                super::bridge::pump(&mut dp.proc);
                super::workq::redrive(&mut dp.proc);
                dp.deliver_posted();
                dp.poll_waits();
                syscall::bsd::file::lifetime::progress(&mut dp.proc);
                queue_new_threads(ctx, dp);

                let Some(mut t) = dp.proc.threads.remove(&tid) else {
                    break 'worker;
                };
                dp.proc.record_thread(tid);

                if t.exited {
                    dp.proc.task.dead_times.0 += t.mach.user_ns;
                    dp.proc.task.dead_times.1 += t.mach.system_ns;
                    syscall::bsd::pthread::reap(&mut dp.proc, &mut t);
                    ctx.state_cv.notify_all();
                    break 'worker;
                }

                if !t.runnable() || dp.execution_suspended_pub() {
                    let (fds, deadline) = t
                        .wait
                        .as_ref()
                        .map(|w| (w.fds.clone(), w.deadline))
                        .unwrap_or_default();
                    dp.proc.threads.insert(tid, t);
                    // The coordinator owns host signals (including SIGCHLD)
                    // and ptrace. Once all workers are parked, let its idle
                    // loop wait for those sources as well as guest deadlines.
                    if dp.proc.threads.len() == ctx.active_workers.load(Ordering::Acquire)
                        && (dp.execution_suspended_pub()
                            || !dp.proc.threads.values().any(Thread::runnable))
                    {
                        ctx.stop_all.store(true, Ordering::Release);
                        ctx.wake_all(kick_bits::STOP);
                        break 'worker;
                    }
                    drop(guard);

                    sleep_worker(&wake_pipe, &fds, deadline, ctx);

                    wake_pipe.drain();

                    continue 'worker;
                }

                t.woken = false;
                t.wait = None;
                if t.mach.exception.is_none()
                    && t.resume.is_none()
                    && t.sig.pending & !t.sig.mask != 0
                {
                    signal::ast(&mut dp.proc, &mut t);
                    if t.exited || dp.proc.exit.is_some() {
                        if t.exited {
                            dp.proc.task.dead_times.0 += t.mach.user_ns;
                            dp.proc.task.dead_times.1 += t.mach.system_ns;
                            syscall::bsd::pthread::reap(&mut dp.proc, &mut t);
                        } else {
                            dp.proc.threads.insert(tid, t);
                        }
                        if dp.proc.exit.is_some() {
                            ctx.stop_all.store(true, Ordering::Release);
                            ctx.wake_all(kick_bits::STOP);
                        }
                        break 'worker;
                    }
                    if t.wait.is_some() || !t.runnable() {
                        dp.proc.threads.insert(tid, t);
                        continue 'worker;
                    }
                }
                t.mach.csw += 1;
                super::workq::run_pending(&mut dp.proc, &mut t);
                let slice = UserSlice::capture(&dp.proc, &t);
                if !Arc::ptr_eq(&kick, t.cpu.kick()) {
                    kick = t.cpu.kick().clone();
                    kick.take_all();
                    ctx.space.register_kick(&kick);
                    ebr.set_kick(&kick);
                    publish(&kick);
                }
                guard.running.push(kick.clone());
                (t, slice)
            };

            // Run user code outside the process mutex.
            let trap = {
                let cpu_slot = ctx.cpu_slots.acquire();
                let ebr_pin = ebr.pin();
                let tr = slice.run(&mut thread, ctx.slice_insns);
                drop(ebr_pin);
                drop(cpu_slot);
                tr
            };

            // ---- Post-execution Kernel Handling ----
            {
                let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
                // Peer-directed traps (thread_suspend, get/set_state, signals)
                // require a complete thread table. Publish every completed
                // slice and block new entries until all in-flight CPUs have
                // reached a boundary. Waiting releases the process mutex.
                guard.process.proc.threads.insert(tid, thread);
                guard.running.retain(|running| !Arc::ptr_eq(running, &kick));
                guard.returning += 1;
                if guard.running.is_empty() {
                    ctx.state_cv.notify_all();
                }
                let mut has_called = false;
                while !guard.running.is_empty() {
                    if has_called {
                        guard = ctx.state_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                    guard = ctx
                        .state_cv
                        .wait_timeout_while(guard, PATIENCE, |state| !state.running.is_empty())
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                    // The bit stays in the kick until the next iteration of
                    // the thread, which cannot enter the guest before that.
                    for running in &guard.running {
                        running.raise(kick_bits::QUIESCE);
                    }
                    has_called = true;
                }
                guard.returning -= 1;
                if guard.returning == 0 {
                    ctx.state_cv.notify_all();
                }
                let dp = &mut *guard.process;
                let Some(mut thread) = dp.proc.threads.remove(&tid) else {
                    break 'worker;
                };

                dp.finish_slice(&mut thread, slice, trap);
                if thread.wait.is_none() && !thread.exited && dp.proc.exit.is_none() {
                    signal::ast(&mut dp.proc, &mut thread);
                    super::exception::guard_ast(&mut dp.proc, &mut thread);
                }
                dp.deliver_posted();
                queue_new_threads(ctx, dp);
                ctx.state_cv.notify_all();
                // Wake any sleeping peers if posted events or signals occurred.
                let targets: Vec<Arc<WakePipe>> = {
                    let map = ctx.workers_map.lock().unwrap_or_else(|e| e.into_inner());
                    map.iter()
                        .filter(|&(&other, _)| other != tid)
                        .map(|(_, w)| w.wake_pipe.clone())
                        .collect()
                };
                for p in targets {
                    p.signal();
                }

                if dp.proc.exit.is_some()
                    || dp.proc.exec.is_some()
                    || dp.proc.parallel_quiesce_requested
                    || !dp.proc.spawned.is_empty()
                {
                    if !thread.exited {
                        dp.proc.threads.insert(thread.tid, thread);
                    } else {
                        dp.proc.task.dead_times.0 += thread.mach.user_ns;
                        dp.proc.task.dead_times.1 += thread.mach.system_ns;
                        syscall::bsd::pthread::reap(&mut dp.proc, &mut thread);
                    }
                    ctx.stop_all.store(true, Ordering::Release);
                    ctx.wake_all(kick_bits::STOP);
                    break 'worker;
                }

                if thread.exited {
                    dp.proc.task.dead_times.0 += thread.mach.user_ns;
                    dp.proc.task.dead_times.1 += thread.mach.system_ns;
                    syscall::bsd::pthread::reap(&mut dp.proc, &mut thread);
                    break 'worker;
                }
                // Keep parked threads visible to workq redrive and peer wakes
                // across every lock handoff, including the first after a trap.
                dp.proc.threads.insert(tid, thread);
            }
        }

        {
            let mut map = ctx.workers_map.lock().unwrap_or_else(|e| e.into_inner());
            map.remove(&tid);
        }
        if ctx.active_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            ctx.state_cv.notify_all();
        }
    }

    let ctx_ref = &ctx;
    std::thread::scope(|scope| {
        for tid in initial_threads {
            let _ = std::thread::Builder::new()
                .name(format!("rax-darwin-{tid}"))
                .spawn_scoped(scope, move || worker_main(ctx_ref, tid));
        }

        loop {
            let new_threads: Vec<u64> = {
                let mut q = ctx_ref
                    .spawn_queue
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *q)
            };
            for tid in new_threads {
                let _ = std::thread::Builder::new()
                    .name(format!("rax-darwin-{tid}"))
                    .spawn_scoped(scope, move || worker_main(ctx_ref, tid));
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

    let dp = proc_mutex
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .process;
    // The local scheduler consumes a pending fork retry after all joins.
    dp.proc.space.ebr_domain().collect_all();
    if dp.proc.threads.is_empty() && dp.proc.exit.is_none() && dp.proc.exec.is_none() {
        dp.proc.exit_with(ExitStatus::Exited(0));
    }

    if cancelled.is_some_and(|c| c.load(Ordering::Acquire)) && dp.proc.exit.is_none() {
        ParallelOutcome::Cancelled
    } else if dp.proc.exit.is_some() {
        ParallelOutcome::Exited
    } else {
        ParallelOutcome::ContinueLocal
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::DarwinAbi;
    use crate::tests::harness::process;
    use crate::wait::{Wait, WaitKey};

    #[test]
    fn child_wait_returns_to_coordinator_and_can_be_woken() {
        let mut dp = process(DarwinAbi::Arm64);
        let thread = dp.proc.threads.values_mut().next().unwrap();
        thread.wait = Some(Wait::key(WaitKey::Child, None));
        thread.woken = false;
        let cancelled = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let (done, receiver) = std::sync::mpsc::channel();
            let cancel = &cancelled;
            scope.spawn(move || {
                if receiver.recv_timeout(Duration::from_secs(5)).is_err() {
                    cancel.store(true, Ordering::Release);
                }
            });
            let outcome = run_parallel(&mut dp, Some(cancel));
            let _ = done.send(());
            assert!(matches!(outcome, ParallelOutcome::ContinueLocal));
        });
        assert_eq!(dp.proc.threads.len(), 1);
        assert_eq!(dp.proc.wake(WaitKey::Child, 1), 1);
    }

    #[test]
    fn worker_join_preserves_host_fork_retry() {
        let mut dp = process(DarwinAbi::X86_64);
        dp.proc.parallel_quiesce_requested = true;
        assert!(matches!(
            run_parallel(&mut dp, None),
            ParallelOutcome::ContinueLocal
        ));
        assert!(dp.proc.parallel_quiesce_requested);
        assert_eq!(dp.proc.threads.len(), 1);
    }
}
