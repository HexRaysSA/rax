//! Thread scheduling: slices, image swaps, waits, and bounded execution.
//!
//! On the cooperative scheduler every thread of a process runs on one host
//! thread: the scheduler takes the thread to run out of the process, runs it
//! for a slice, handles the trap that ended the slice, and puts it back. A
//! call that must sleep parks its thread ([`super::wait`]); when every thread
//! sleeps the host blocks in `poll` until one can continue. An image that
//! `execve` prepared ([`super::exec::Swap`]) replaces the process when the
//! call that made it returns. `parallel` runs the threads of a host-backed
//! process on their own host threads, and `process::family` schedules the
//! processes of a closed session.

use rax_core::time::Instant;
use std::sync::atomic::{AtomicBool, Ordering};

use super::abi::DarwinAbi;
use super::arch::{DarwinCpu, Trap};
use super::process::{DarwinProcess, ExitStatus, Proc, Thread, family};
use super::signal;
use super::syscall;
use super::wait;
#[cfg(unix)]
use super::wait::WaitKey;

mod stepping;

/// Result of a bounded scheduling call; nonterminal results retain all guest
/// threads and kernel continuations for resumption.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunStatus {
    /// The requested scheduler turns were consumed (not retired instructions).
    BudgetExhausted,
    /// No thread is ready after polling; no idle host sleep was performed.
    Blocked,
    /// Cancellation was observed at a scheduler boundary.
    Cancelled,
    /// Cached terminal status; no further guest work will execute.
    Complete(ExitStatus),
}

/// A different selected guest thread discards its Arm local reservation,
/// including when it is selected only to complete kernel work. A budget yield
/// followed by selection of the same thread is not a context switch.
pub(super) fn clear_exclusive_on_switch(previous: u64, selected: u64, cpu: &mut DarwinCpu) {
    if previous == selected {
        return;
    }
    if let DarwinCpu::Arm64(cpu) = cpu {
        cpu.core_mut().clear_exclusive_monitor();
    }
}

/// Capture debug state before releasing the process lock. A resumed BSD
/// call can complete a pending x86 single step without executing user code.
pub(super) struct UserSlice {
    step: stepping::Step,
    stepping: bool,
    continuing: bool,
    deterministic: bool,
}

impl UserSlice {
    pub(super) fn capture(proc: &Proc, thread: &Thread) -> Self {
        let step = stepping::Step::capture(proc, thread);
        Self {
            stepping: step.enabled(thread),
            step,
            continuing: thread.mach.exception.is_none() && thread.pending_unix.is_some(),
            deterministic: proc.config.threading_mode
                == rax_user_core::sched::UserThreadingMode::Deterministic,
        }
    }

    pub(super) fn run(&self, thread: &mut Thread, budget: u64) -> Option<Trap> {
        if thread.mach.exception.is_some() || self.continuing {
            None
        } else if self.stepping {
            self.step.enter_user(thread);
            Some(thread.cpu.step())
        } else if self.deterministic {
            Some(thread.cpu.run_deterministic(budget))
        } else {
            Some(thread.cpu.run(budget))
        }
    }
}

impl DarwinProcess {
    /// Runs the process until it exits, sleeping on the host while guests wait.
    pub fn run(&mut self) -> ExitStatus {
        match self.drive_session(None, None) {
            RunStatus::Complete(status) => status,
            _ => unreachable!("unbounded scheduler only returns a terminal status"),
        }
    }

    /// Runs at most `max_turns` scheduler turns without sleeping in the idle
    /// scheduler. Thread order and continuations survive each return. Turns
    /// are not retired instructions and host-service handlers may block; this
    /// is a cooperative boundary, not a hard host-time limit. Zero does no
    /// work and only reports an already finalized terminal status.
    pub fn run_slice(&mut self, max_turns: u64, cancelled: &AtomicBool) -> RunStatus {
        if max_turns == 0 {
            return self
                .terminal
                .clone()
                .map(RunStatus::Complete)
                .unwrap_or(RunStatus::BudgetExhausted);
        }
        self.drive_session(Some(max_turns), Some(cancelled))
    }

    fn drive_session(&mut self, turns: Option<u64>, cancelled: Option<&AtomicBool>) -> RunStatus {
        if self.proc.family.is_none() {
            return self.drive(turns, cancelled);
        }
        let mut family = std::mem::take(&mut self.family);
        let status = family.drive(self, turns, cancelled);
        self.family = family;
        status
    }

    pub(super) fn drive(
        &mut self,
        mut turns: Option<u64>,
        cancelled: Option<&AtomicBool>,
    ) -> RunStatus {
        loop {
            if let Some(status) = &self.terminal {
                return RunStatus::Complete(status.clone());
            }
            if let Some(status) = self.proc.exit.clone() {
                #[cfg(unix)]
                if let Some(fds) = syscall::bsd::ptrace::exit_wait(&mut self.proc) {
                    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        return RunStatus::Cancelled;
                    }
                    if turns.is_some() {
                        return RunStatus::Blocked;
                    }
                    super::wait::sleep(&fds, None);
                    continue;
                }
                #[cfg(unix)]
                if let Some(fd) = syscall::bsd::ptrace::flush_exit_output(&mut self.proc) {
                    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        return RunStatus::Cancelled;
                    }
                    if turns.is_some() {
                        return RunStatus::Blocked;
                    }
                    super::wait::sleep(&[(fd, false, true)], None);
                    continue;
                }
                #[cfg(unix)]
                syscall::bsd::ptrace::record_exit(&self.proc.tracing, &status);
                #[cfg(unix)]
                syscall::bsd::ptrace::finalize_registry(&mut self.proc.tracing);
                self.terminal = Some(status.clone());
                return RunStatus::Complete(status);
            }
            if turns == Some(0) {
                return RunStatus::BudgetExhausted;
            }
            if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return RunStatus::Cancelled;
            }
            if let Some(remaining) = &mut turns {
                *remaining -= 1;
            }
            #[cfg(unix)]
            if self.proc.config.host_services {
                // The host catches SIGCONT only while the guest does (after
                // a sigaction, an exec, or a spawn's defaults).
                signal::host::sync_sigcont(
                    self.proc.sigacts.catch & signal::bit(signal::SIGCONT) != 0
                        || syscall::bsd::ptrace::job_stopped(&self.proc.tracing),
                );
            }
            #[cfg(unix)]
            let host_signals = if self.proc.config.host_services {
                signal::host::take()
            } else {
                Vec::new()
            };
            #[cfg(unix)]
            if host_signals.iter().any(|(sig, _)| *sig == signal::SIGCONT) {
                syscall::bsd::ptrace::poll_discovery(&mut self.proc);
            }
            #[cfg(unix)]
            for (sig, origin) in host_signals {
                if sig == signal::SIGCONT
                    && syscall::bsd::ptrace::consume_host_wake(&mut self.proc.tracing, origin.pid)
                {
                    continue;
                }
                if sig == signal::SIGCHLD {
                    // A child changed state: waiters look again.
                    self.proc.post(WaitKey::Child);
                    if self.proc.hidden.remove(&origin.pid)
                        || syscall::bsd::ptrace::host_child_event(
                            &mut self.proc,
                            origin.pid,
                            origin.code,
                        )
                        || (origin.code == 5
                            && syscall::bsd::ptrace::duplicate_host_stop(
                                &mut self.proc.tracing,
                                origin.pid,
                            ))
                        || !signal::child_changed(&mut self.proc, &origin)
                    {
                        continue;
                    }
                }
                signal::psignal(&mut self.proc, None, sig, origin);
            }
            signal::timer::expire_real(&mut self.proc);
            syscall::mach::timer::expire(&mut self.proc);
            #[cfg(unix)]
            syscall::bsd::ptrace::pump(&mut self.proc, None);
            if self.proc.exit.is_some() {
                continue;
            }
            // Kernel event sources of the workqueue kqueue and workloops,
            // then threads for the work queue's requests.
            super::kevent::pump(&mut self.proc);
            // Messages the host sent the guest's exported ports.
            super::bridge::pump(&mut self.proc);
            super::workq::redrive(&mut self.proc);
            self.deliver_posted();
            self.poll_waits();
            syscall::bsd::file::lifetime::progress(&mut self.proc);
            // After host fork, Rust scoped-thread joins can access inherited
            // libdispatch semaphores whose Mach rights died at fork. Keep the
            // child on this scheduler, even across a guest exec.
            if turns.is_none()
                && !(cfg!(target_os = "macos") && super::bridge::is_fork_child())
                && !self.execution_suspended()
                && self
                    .proc
                    .threads
                    .values()
                    .filter(|t| t.runnable())
                    .nth(1)
                    .is_some()
                && self.proc.config.threading_mode
                    != rax_user_core::sched::UserThreadingMode::Deterministic
                && self.proc.family.is_none()
                && self.proc.spawned.is_empty()
                && !self.proc.parallel_quiesce_requested
            {
                match super::parallel::run_parallel(self, cancelled) {
                    super::parallel::ParallelOutcome::Cancelled => return RunStatus::Cancelled,
                    super::parallel::ParallelOutcome::Exited
                    | super::parallel::ParallelOutcome::ContinueLocal => {
                        if let Some(swap) = self.proc.exec.take() {
                            self.swap(*swap);
                        }
                        continue;
                    }
                }
            }
            let Some(tid) = self.next_runnable() else {
                if self.proc.threads.values().all(|t| t.exited) {
                    self.proc.exit_with(ExitStatus::Exited(0));
                    continue;
                }
                if turns.is_some() {
                    return RunStatus::Blocked;
                }
                self.idle();
                continue;
            };
            let previous = self.last;
            self.last = tid;
            let mut thread = self
                .proc
                .threads
                .remove(&tid)
                .expect("runnable thread exists");
            clear_exclusive_on_switch(previous, tid, &mut thread.cpu);
            thread.woken = false;
            thread.wait = None;
            #[cfg(unix)]
            if thread.mach.exception.is_none()
                && !syscall::bsd::ptrace::resume_before_verdict(&self.proc, &mut thread)
                && (syscall::bsd::ptrace::needs_signal_ast(&self.proc.tracing, &thread)
                    || (thread.resume.is_none() && thread.sig.pending & !thread.sig.mask != 0))
            {
                signal::ast(&mut self.proc, &mut thread);
                if self.execution_suspended()
                    || syscall::bsd::ptrace::thread_suspended(&self.proc.tracing, &thread)
                    || thread.wait.is_some()
                    || self.proc.exit.is_some()
                    || thread.exited
                {
                    if !thread.exited {
                        self.proc.threads.insert(tid, thread);
                    }
                    continue;
                }
            }
            thread.mach.csw += 1;
            // A workqueue thread given a request sets itself up first.
            super::workq::run_pending(&mut self.proc, &mut thread);
            let t0 = thread_cpu_ns();
            let slice = UserSlice::capture(&self.proc, &thread);
            let continuing = slice.continuing;
            // The scheduler has obeyed earlier requests.
            thread.cpu.kick().take_all();
            self.proc.record_thread(thread.tid);
            let trap = slice.run(&mut thread, self.proc.config.slice_insns);
            let t1 = thread_cpu_ns();
            self.finish_slice(&mut thread, slice, trap);
            let t2 = thread_cpu_ns();
            let (user, system) = if continuing {
                (0, t2.saturating_sub(t0))
            } else {
                (t1.saturating_sub(t0), t2.saturating_sub(t1))
            };
            thread.mach.user_ns += user;
            thread.mach.system_ns += system;
            if let Some(mut swap) = self.proc.exec.take() {
                // BSD CPU time follows the process through exec. RSS, faults
                // and previously reaped children's usage belong to the old image.
                if !self.proc.config.host_services {
                    swap.proc.exec_cpu_ns = self.proc.usage_cpu_ns(Some(&thread));
                }
                self.swap(*swap);
                continue;
            }
            signal::timer::charge(&mut self.proc, &mut thread, user, system);
            // Back to user mode: deliver the thread's signals (bsd_ast),
            // then raise its guard violation.
            if thread.wait.is_none() {
                signal::ast(&mut self.proc, &mut thread);
                super::exception::guard_ast(&mut self.proc, &mut thread);
            }
            if thread.exited {
                self.proc.task.dead_times.0 += thread.mach.user_ns;
                self.proc.task.dead_times.1 += thread.mach.system_ns;
                syscall::bsd::pthread::reap(&mut self.proc, &mut thread);
            }
            if !thread.exited {
                // A forked child's thread has a new ID.
                self.last = thread.tid;
                self.proc.threads.insert(thread.tid, thread);
            }
            // Threads another thread terminated (thread_terminate) end now.
            let ended: Vec<u64> = self
                .proc
                .threads
                .values()
                .filter(|t| t.exited)
                .map(|t| t.tid)
                .collect();
            for tid in ended {
                let mut t = self.proc.threads.remove(&tid).expect("listed thread");
                self.proc.task.dead_times.0 += t.mach.user_ns;
                self.proc.task.dead_times.1 += t.mach.system_ns;
                syscall::bsd::pthread::reap(&mut self.proc, &mut t);
            }
        }
    }

    /// Replaces the process image with `swap`'s (the old one's threads,
    /// memory, and ports end here).
    pub(super) fn swap(&mut self, swap: super::exec::Swap) {
        #[cfg(unix)]
        if self.proc.config.host_services
            && let Some(dir) = &swap.chdir
        {
            use std::os::fd::AsRawFd;
            // SAFETY: fchdir on a live directory descriptor.
            unsafe { libc::fchdir(dir.as_raw_fd()) };
        }
        // Darwin applies undo adjustments when the old process image exits.
        self.proc.release_sysv_semaphores();
        let old = std::mem::replace(&mut self.proc, swap.proc);
        drop(old);
        if let Some(member) = &self.proc.family {
            member.mark_execed(&self.proc);
        }
        self.last = 0;
        #[cfg(unix)]
        if self.proc.tracing.tracer.is_some() {
            let origin = signal::Origin::own(&self.proc);
            signal::psignal(&mut self.proc, None, signal::SIGTRAP, origin);
            let tid = self.proc.threads.iter().find_map(|(&tid, thread)| {
                (thread.sig.pending & !thread.sig.mask & signal::bit(signal::SIGTRAP) != 0)
                    .then_some(tid)
            });
            if let Some(tid) = tid {
                let mut thread = self.proc.threads.remove(&tid).expect("listed thread");
                signal::ast(&mut self.proc, &mut thread);
                if !thread.exited {
                    self.proc.threads.insert(tid, thread);
                }
            }
        }
        if swap.suspend {
            // POSIX_SPAWN_START_SUSPENDED: stopped before it runs.
            if let Some(member) = &mut self.proc.family {
                member.suspend_startup();
            } else {
                let tid = self.proc.threads.keys().next().copied().unwrap_or(0);
                signal::stop(&mut self.proc, signal::SIGSTOP, tid);
            }
        }
    }

    pub(super) fn execution_suspended_pub(&self) -> bool {
        self.execution_suspended()
    }

    pub(super) fn finish_slice(
        &mut self,
        thread: &mut Thread,
        slice: UserSlice,
        trap: Option<Trap>,
    ) {
        let stepped_instruction = slice.step.completed(thread, trap.as_ref());
        match trap {
            Some(Trap::Yield) if slice.stepping => {}
            Some(trap) => self.handle(thread, trap),
            None if slice.continuing => syscall::resume_unix(&mut self.proc, thread),
            None => super::exception::resume(&mut self.proc, thread),
        }
        if stepped_instruction
            && thread.wait.is_none()
            && !thread.exited
            && self.proc.exit.is_none()
            && self.proc.exec.is_none()
            && slice.step.enabled(thread)
        {
            #[cfg(unix)]
            syscall::bsd::ptrace::stepped(&mut self.proc.tracing, thread);
            super::exception::raise_single_step_with_syndrome(
                &mut self.proc,
                thread,
                slice.step.arm_syndrome,
            );
        }
        if let Some(g) = self.proc.guard_ast.take() {
            super::exception::post_guard(&mut thread.mach.guard_ast, g);
        }
    }

    fn execution_suspended(&self) -> bool {
        self.proc.task.suspension.is_stopped()
            || self
                .proc
                .family
                .as_ref()
                .is_some_and(family::Member::job_stopped)
    }

    /// The next runnable thread after the one that ran last.
    fn next_runnable(&self) -> Option<u64> {
        if self.execution_suspended() {
            return None;
        }
        let runnable = |thread: &Thread| {
            if !thread.runnable() {
                return false;
            }
            #[cfg(unix)]
            if syscall::bsd::ptrace::thread_suspended(&self.proc.tracing, thread) {
                return false;
            }
            true
        };
        let after = self
            .proc
            .threads
            .range(self.last + 1..)
            .find(|(_, t)| runnable(t))
            .map(|(&id, _)| id);
        after.or_else(|| {
            self.proc
                .threads
                .range(..=self.last)
                .find(|(_, t)| runnable(t))
                .map(|(&id, _)| id)
        })
    }

    /// Marks threads whose waits the posted events end as woken.
    pub(super) fn deliver_posted(&mut self) {
        if self.proc.posted.is_empty() {
            return;
        }
        let posted = std::mem::take(&mut self.proc.posted);
        for t in self.proc.threads.values_mut() {
            if let Some(w) = &t.wait
                && w.keys.iter().any(|k| posted.contains(k))
            {
                t.woken = true;
            }
        }
    }

    /// Sleeps until some thread's wait may be over.
    fn idle(&mut self) {
        let mut fds = Vec::new();
        #[cfg(unix)]
        fds.extend(syscall::bsd::ptrace::wait_fds(&self.proc.tracing));
        let mut deadline: Option<Instant> = self.proc.itimers.real_at;
        #[cfg(unix)]
        if let Some(d) = syscall::bsd::ptrace::connection_deadline(&self.proc.tracing) {
            deadline = Some(deadline.map_or(d, |c| c.min(d)));
        }
        if let Some(d) = self.proc.mk_timers.next_deadline() {
            deadline = Some(deadline.map_or(d, |c| c.min(d)));
        }
        for t in self.proc.threads.values() {
            if let Some(w) = &t.wait {
                fds.extend_from_slice(&w.fds);
                if let Some(d) = w.deadline {
                    deadline = Some(deadline.map_or(d, |c| c.min(d)));
                }
            }
        }
        // The workqueue kqueue's and workloops' sources.
        let (kfds, kdeadline) = super::kevent::autonomous_wait(&self.proc);
        fds.extend(kfds);
        if let Some(d) = kdeadline {
            deadline = Some(deadline.map_or(d, |c| c.min(d)));
        }
        // So do messages from the host's services.
        if let Some(fd) = self.proc.bridge.fd() {
            fds.push((fd, true, false));
        }
        // Forwarded host signals wake the process too.
        #[cfg(unix)]
        let wake = if self.proc.config.host_services {
            signal::host::wake_fd()
        } else {
            None
        };
        #[cfg(not(unix))]
        let wake: Option<i32> = None;
        if let Some(fd) = wake {
            fds.push((fd, true, false));
        }
        if fds.is_empty() && deadline.is_none() {
            // Nothing can ever wake a thread: every thread waits for an
            // event only another thread of this process could post.
            self.proc.exit_with(ExitStatus::Internal(
                "deadlock: every thread waits for an event no thread can post".into(),
            ));
            return;
        }
        let ready = wait::sleep(&fds, deadline);
        #[cfg(unix)]
        if wake.is_some() && ready.last() == Some(&true) {
            // A forwarded host signal (or a stale wake byte): the next pass
            // takes the signal.
            signal::host::drain();
        }
        self.wake_ready(&fds, &ready);
    }

    pub(super) fn idle_deadline(&self) -> Option<Instant> {
        let stopped = self
            .proc
            .family
            .as_ref()
            .is_some_and(family::Member::job_stopped);
        self.proc
            .threads
            .values()
            .filter(|_| !stopped)
            .filter_map(|thread| thread.wait.as_ref().and_then(|wait| wait.deadline))
            .chain(self.proc.itimers.real_at)
            .chain(self.proc.mk_timers.next_deadline())
            .chain(super::kevent::autonomous_wait(&self.proc).1)
            .min()
    }

    /// Wakes, while other threads keep running, the sleeping threads whose
    /// waits are over: their deadlines passed or their descriptors ready
    /// (a poll that does not block). `idle` does the same when no thread
    /// can run; without this a thread that never sleeps would keep every
    /// other thread asleep.
    pub(super) fn poll_waits(&mut self) {
        let mut fds = Vec::new();
        let mut any = false;
        for t in self.proc.threads.values() {
            if let Some(w) = t.wait.as_ref().filter(|_| !t.woken) {
                any = true;
                fds.extend_from_slice(&w.fds);
            }
        }
        if !any {
            return;
        }
        let ready = if fds.is_empty() {
            Vec::new()
        } else {
            wait::sleep(&fds, Some(Instant::now()))
        };
        self.wake_ready(&fds, &ready);
    }

    /// Marks woken the threads whose deadlines have passed or one of whose
    /// descriptors (among `fds`) `ready` reports.
    fn wake_ready(&mut self, fds: &[(i32, bool, bool)], ready: &[bool]) {
        let now = Instant::now();
        for t in self.proc.threads.values_mut() {
            if let Some(w) = &t.wait {
                let fd_ready = w
                    .fds
                    .iter()
                    .any(|f| fds.iter().position(|g| g == f).is_some_and(|i| ready[i]));
                if fd_ready
                    || w.pipes.iter().any(|p| p.ready())
                    || t.posix_sem_wait
                        .as_ref()
                        .is_some_and(syscall::bsd::sem::PendingWait::ready)
                    || t.sysv_msg_wait
                        .as_ref()
                        .is_some_and(syscall::bsd::msg::PendingWait::ready)
                    || t.sysv_sem_wait
                        .as_ref()
                        .is_some_and(syscall::bsd::sysv_sem::PendingWait::ready)
                    || w.deadline.is_some_and(|d| d <= now)
                {
                    t.woken = true;
                }
            }
        }
    }

    /// Handles the trap that ended a slice.
    fn handle(&mut self, thread: &mut Thread, trap: Trap) {
        match trap {
            Trap::Yield => {
                // The time slice ended with a timer interrupt: on x86-64 its
                // vector (LAPIC_DEFAULT_INTERRUPT_BASE + LAPIC_TIMER_INTERRUPT)
                // is the entry's trap number; arm64 keeps the last
                // synchronous exception's syndrome.
                if self.proc.abi == DarwinAbi::X86_64 {
                    thread.sig.entry.trapno = 0xdd;
                    thread.sig.entry.err = 0;
                }
            }
            Trap::Internal(why) => self.proc.exit_with(ExitStatus::Internal(why)),
            Trap::Exception(exc) => {
                if self.proc.config.strace {
                    eprintln!("[{:#x}] exception {exc:?}", thread.tid);
                }
                super::exception::raise_fault(&mut self.proc, thread, &exc);
            }
            Trap::BadSyscall { number } => {
                if self.proc.config.strace {
                    eprintln!("[{:#x}] invalid system call {number:#x}", thread.tid);
                }
                syscall::entered(self.proc.abi, thread);
                super::exception::raise_syscall(&mut self.proc, thread, number);
            }
            other => syscall::dispatch(&mut self.proc, thread, other),
        }
    }
}

/// CPU time the host thread has used, in nanoseconds
/// (`CLOCK_THREAD_CPUTIME_ID`): every guest thread runs on it, so the
/// difference across a slice is that guest thread's time.
fn thread_cpu_ns() -> u64 {
    rax_user_core::clock::read(rax_user_core::clock::HostClock::ThreadCpu)
        .map(|(seconds, nanos)| {
            (seconds as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(nanos as u64)
        })
        .unwrap_or(0)
}
