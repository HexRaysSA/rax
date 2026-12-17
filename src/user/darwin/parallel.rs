//! Host-parallel 1:1 OS-thread execution engine for [`DarwinProcess`].
//!
//! Mirrors [`crate::user::linux::parallel`] for XNU/Darwin guests:
//! - Each live guest thread (`tid`) executes guest instructions off-lock on
//!   its own `"rax-darwin-{tid}"` OS thread against the lock-free
//!   [`AddressSpace`], pinned with [`EpochDomain`] and assigned a virtual CPU
//!   slot via [`CpuSlotAllocator`].
//! - Syscalls, Mach traps, MIG servers, exceptions, signals, `ulock`, and
//!   `psynch` acquire the process mutex briefly and notify sleeping sibling
//!   threads via `state_cv` + per-thread [`WakePipe`].
//! - `execve`, `exit`, `fork` (in host-service mode), and task suspension
//!   cleanly drain and join every worker thread before handing control back to
//!   [`DarwinProcess`], guaranteeing zero POSIX multithreaded-`fork()` hazards.

use crate::host::time::{Duration, Instant};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::arch::Trap;
use super::process::{DarwinProcess, ExitStatus, Thread};
use super::signal;
use super::syscall;
use crate::user::linux::syscall::child::fork_server::ParallelForkGuard;
use crate::user::sched::{CpuSlotAllocator, WakePipe};
use crate::vm::sync::{QuiesceBarrier, VcpuKick, kick_bits};

pub(super) enum ParallelOutcome {
    Exited,
    ContinueLocal,
    Cancelled,
}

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

    let space = process.proc.space.clone();
    let cpu_slots = Arc::new(CpuSlotAllocator::new(u32::from(
        process.proc.machine.ncpus.max(1),
    )));
    let slice_insns = process.proc.config.slice_insns;

    let initial_threads: Vec<Thread> = std::mem::take(&mut process.proc.threads)
        .into_values()
        .collect();
    let mut initial_tids = HashSet::with_capacity(initial_threads.len());
    for t in &initial_threads {
        initial_tids.insert(t.tid);
    }

    let proc_mutex = Mutex::new(process);
    let quiesce = Arc::new(QuiesceBarrier::new());
    let state_cv = Condvar::new();
    let workers_map: Mutex<HashMap<u64, WorkerWake>> = Mutex::new(HashMap::new());
    let spawned_tids = Mutex::new(initial_tids);
    let spawn_queue: Mutex<Vec<Thread>> = Mutex::new(Vec::new());
    let active_workers = AtomicUsize::new(initial_threads.len());
    let stop_all = AtomicBool::new(false);

    struct ScopedCtx<'ctx, 'proc> {
        proc: &'ctx Mutex<&'proc mut DarwinProcess>,
        space: crate::user::mm::AddressSpace,
        cpu_slots: Arc<CpuSlotAllocator>,
        quiesce: Arc<QuiesceBarrier>,
        state_cv: &'ctx Condvar,
        workers_map: &'ctx Mutex<HashMap<u64, WorkerWake>>,
        spawned_tids: &'ctx Mutex<HashSet<u64>>,
        spawn_queue: &'ctx Mutex<Vec<Thread>>,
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
        quiesce,
        state_cv: &state_cv,
        workers_map: &workers_map,
        spawned_tids: &spawned_tids,
        spawn_queue: &spawn_queue,
        active_workers: &active_workers,
        stop_all: &stop_all,
        slice_insns,
        cancelled,
    };

    fn extract_new_threads(ctx: &ScopedCtx<'_, '_>, proc: &mut DarwinProcess) {
        let mut known = ctx.spawned_tids.lock().unwrap_or_else(|e| e.into_inner());
        let new_tids: Vec<u64> = proc
            .proc
            .threads
            .keys()
            .copied()
            .filter(|tid| !known.contains(tid))
            .collect();
        let mut fresh = Vec::with_capacity(new_tids.len());
        for tid in new_tids {
            if let Some(t) = proc.proc.threads.remove(&tid) {
                known.insert(tid);
                fresh.push(t);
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

    fn worker_main(ctx: &ScopedCtx<'_, '_>, initial: Thread) {
        let tid = initial.tid;
        let mut thread_opt = Some(initial);
        let kick = Arc::new(VcpuKick::new());
        ctx.space.register_kick(&kick);
        let wake_pipe = Arc::new(
            WakePipe::new().expect("failed to create Darwin worker wake pipe"),
        );
        {
            let mut map = ctx.workers_map.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(
                tid,
                WorkerWake {
                    kick: kick.clone(),
                    wake_pipe: wake_pipe.clone(),
                },
            );
        }
        let ebr = ctx.space.ebr_domain().register();
        let mut q_part = ctx.quiesce.register(kick.clone());

        'worker: loop {
            if ctx.stop_all.load(Ordering::Acquire)
                || ctx.cancelled.is_some_and(|c| c.load(Ordering::Acquire))
            {
                break 'worker;
            }
            if ctx.quiesce.is_stop_requested() {
                q_part.poll_safepoint();
            }

            // ---- Pre-entry: timers, kevent, posted wakes, sleep check ----
            let (continuing, exception_pending) = {
                let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
                let dp: &mut DarwinProcess = &mut *guard;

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
                if let Some(t) = thread_opt.take() {
                    dp.proc.threads.insert(tid, t);
                }
                dp.deliver_posted();
                dp.poll_waits();
                syscall::bsd::file::lifetime::progress(&mut dp.proc);
                extract_new_threads(ctx, dp);

                let Some(mut t) = dp.proc.threads.remove(&tid) else {
                    break 'worker;
                };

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
                    q_part.enter_inactive();
                    drop(guard);

                    sleep_worker(&wake_pipe, &fds, deadline, ctx);

                    wake_pipe.drain();
                    q_part.leave_inactive();

                    let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(t_back) = guard.proc.threads.remove(&tid) else {
                        break 'worker;
                    };
                    thread_opt = Some(t_back);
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
                        thread_opt = Some(t);
                        continue 'worker;
                    }
                }
                t.mach.csw += 1;
                super::workq::run_pending(&mut dp.proc, &mut t);
                let continuing = t.mach.exception.is_none() && t.pending_unix.is_some();
                let exc = t.mach.exception.is_some();
                thread_opt = Some(t);
                (continuing, exc)
            };

            let mut thread = thread_opt.take().expect("worker holds thread");

            // ---- Hot User-Mode Execution (ZERO locks held!) ----
            let trap = if exception_pending || continuing {
                None
            } else {
                let cpu_slot = ctx.cpu_slots.acquire();
                let pending_kicks = kick.take_all();
                if (pending_kicks & (kick_bits::TLB | kick_bits::SMC)) != 0 {
                    thread.cpu.discard_native_code();
                }
                if (pending_kicks & kick_bits::STOP) != 0 {
                    thread_opt = Some(thread);
                    drop(cpu_slot);
                    break 'worker;
                }
                let ebr_pin = ebr.pin();
                let tr = thread.cpu.run(ctx.slice_insns);
                drop(ebr_pin);
                drop(cpu_slot);
                Some(tr)
            };

            // ---- Post-execution Kernel Handling ----
            {
                let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
                let dp: &mut DarwinProcess = &mut *guard;

                match trap {
                    Some(Trap::Yield) => {}
                    Some(tr) => dp.handle_trap_pub(&mut thread, tr),
                    None if continuing => syscall::resume_unix(&mut dp.proc, &mut thread),
                    None => super::exception::resume(&mut dp.proc, &mut thread),
                }
                if let Some(g) = dp.proc.guard_ast.take() {
                    super::exception::post_guard(&mut thread.mach.guard_ast, g);
                }
                if thread.wait.is_none() && !thread.exited && dp.proc.exit.is_none() {
                    signal::ast(&mut dp.proc, &mut thread);
                    super::exception::guard_ast(&mut dp.proc, &mut thread);
                }
                dp.deliver_posted();
                extract_new_threads(ctx, dp);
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
                thread_opt = Some(thread);
            }
        }

        if let Some(thread) = thread_opt {
            let mut guard = ctx.proc.lock().unwrap_or_else(|e| e.into_inner());
            if !thread.exited {
                guard.proc.threads.insert(thread.tid, thread);
            }
        }
        q_part.enter_inactive();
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
        for t in initial_threads {
            let tid = t.tid;
            let _ = std::thread::Builder::new()
                .name(format!("rax-darwin-{tid}"))
                .spawn_scoped(scope, move || worker_main(ctx_ref, t));
        }

        loop {
            let new_threads: Vec<Thread> = {
                let mut q = ctx_ref
                    .spawn_queue
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *q)
            };
            for t in new_threads {
                let tid = t.tid;
                let _ = std::thread::Builder::new()
                    .name(format!("rax-darwin-{tid}"))
                    .spawn_scoped(scope, move || worker_main(ctx_ref, t));
            }
            if ctx_ref.active_workers.load(Ordering::Acquire) == 0 {
                break;
            }
            if ctx_ref
                .cancelled
                .is_some_and(|c| c.load(Ordering::Acquire))
            {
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

    let dp = proc_mutex.into_inner().unwrap_or_else(|e| e.into_inner());
    dp.proc.parallel_quiesce_requested = false;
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
