//! Thread scheduling.
//!
//! Every thread of a process runs on one emulated CPU (the CPU 0 that
//! `sched_getaffinity` reports), in time slices, round-robin in thread-list
//! order: a thread runs until its slice ends (an instruction budget on
//! AArch64 and RV64, about 1 ms on x86-64), it sleeps in a system call, it
//! yields (`sched_yield`), or it exits. Only one guest instruction stream
//! executes at a time, so guest atomic instructions stay atomic and a
//! program's interleaving depends only on its slice boundaries.
//!
//! A system call that must sleep parks its thread (see
//! [`wait`](super::wait)). When every thread is parked the host sleeps in
//! [`wait::sleep`] until an event can wake one; when nothing can, the
//! process ends with a deadlock diagnostic (with host signals forwarded, a
//! signal can always arrive, so the process waits as it would on Linux).

use rax_core::time::Instant;
use std::sync::atomic::{AtomicBool, Ordering};

use super::arch::{CpuEvent, GuestCpu};
use super::children::{ChildEvent, exited_status, signaled_status};
use super::futex;
use super::process::{ExitStatus, LinuxProcess, Peers, Threads};
use super::ptrace::Exiting;
use super::signal::SigInfo;
use super::signal::deliver::retarget_shared_pending;
use super::syscall::{self, Call, Outcome};
use super::wait::{self, Blocked, Resume};

/// Where the scheduler continues after a thread's system call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum After {
    /// The thread continues its slice.
    Stay,
    /// The thread gave up the CPU (it sleeps or yields).
    Next,
    /// The thread exited; the next thread took its place in the list.
    Gone,
}

impl After {
    /// The list index to continue from after thread `idx`.
    fn from(self, idx: usize) -> usize {
        match self {
            After::Stay | After::Gone => idx,
            After::Next => idx + 1,
        }
    }
}

/// Result of a bounded scheduling call. Nonterminal results keep all threads
/// and kernel continuations available to the next call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunStatus {
    /// The requested scheduler turns were consumed (not retired instructions).
    BudgetExhausted,
    /// No thread is ready after polling; the scheduler did not sleep on the host.
    Blocked,
    /// Cancellation was observed at a scheduler boundary.
    Cancelled,
    /// Cached terminal status; repeated calls do not repeat exit cleanup.
    Complete(ExitStatus),
}

#[derive(Clone, Copy)]
enum SwitchKind {
    Voluntary,
    Involuntary,
}

#[derive(Clone, Copy)]
struct RunnableSwitch {
    tid: i32,
    kind: SwitchKind,
}

#[derive(Default)]
pub(super) struct Scheduler {
    current: usize,
    child_cursor: usize,
    // A blocked syscall or ptrace continuation also selects a guest thread.
    // This differs from ProcState::last_user, which governs rseq transitions.
    last_selected: Option<i32>,
    // Count a runnable switch when the scheduler selects another task.
    runnable_switch: Option<RunnableSwitch>,
    terminal: Option<ExitStatus>,
}

impl LinuxProcess {
    /// Runs until the process exits, sleeping on the host while guests wait.
    pub fn run(&mut self) -> ExitStatus {
        match self.drive(None, None) {
            RunStatus::Complete(status) => status,
            _ => unreachable!("unbounded scheduler only returns a terminal status"),
        }
    }

    /// Runs at most `max_turns` scheduler turns, preserving scheduling order
    /// across calls. A turn may execute instructions or a kernel continuation;
    /// this is not an instruction budget or a hard host-time limit. Existing
    /// host-service handlers may block. A zero budget does no work, even when
    /// cancelled; an already finalized process returns its cached status.
    pub fn run_slice(&mut self, max_turns: u64, cancelled: &AtomicBool) -> RunStatus {
        if max_turns == 0 {
            return self
                .scheduler
                .terminal
                .clone()
                .map(RunStatus::Complete)
                .unwrap_or(RunStatus::BudgetExhausted);
        }
        self.drive(Some(max_turns), Some(cancelled))
    }

    fn drive(&mut self, mut turns: Option<u64>, cancelled: Option<&AtomicBool>) -> RunStatus {
        if self.state.config.host_services {
            return self.drive_local(turns, cancelled);
        }
        loop {
            match self.guest_turn(cancelled) {
                RunStatus::Complete(status) => {
                    // The initial process owns the closed embedding's lifetime.
                    self.state.children.list.clear();
                    self.state.children.orphans.clear();
                    return RunStatus::Complete(status);
                }
                RunStatus::BudgetExhausted => {
                    if let Some(left) = &mut turns {
                        *left -= 1;
                        if *left == 0 {
                            if self.state.exit.is_some() {
                                continue;
                            }
                            return RunStatus::BudgetExhausted;
                        }
                    }
                }
                RunStatus::Blocked if turns.is_none() => {
                    if let Err(dead) = self.idle() {
                        self.state.exit = Some(ExitStatus::Internal(dead.message()));
                    }
                }
                other => return other,
            }
        }
    }

    // One global turn, with round-robin order between a process, its child
    // subtrees, and descendants reparented to the synthetic init. A
    // blocked subtree does not prevent another subtree from progressing.
    fn guest_turn(&mut self, cancelled: Option<&AtomicBool>) -> RunStatus {
        if self.state.exit.is_some() {
            return self.drive_local(Some(0), cancelled);
        }
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return RunStatus::Cancelled;
        }
        let slots = 1 + self.state.children.list.len() + self.state.children.orphans.len();
        for _ in 0..slots {
            let current = self.scheduler.child_cursor % slots;
            self.scheduler.child_cursor = (current + 1) % slots;
            if current == 0 {
                let status = self.drive_local(Some(1), cancelled);
                if status != RunStatus::Blocked {
                    return status;
                }
                // An asynchronous child notification can reap a record even
                // when no thread becomes ready.
                let remaining =
                    1 + self.state.children.list.len() + self.state.children.orphans.len();
                if remaining != slots {
                    self.scheduler.child_cursor = 0;
                    return RunStatus::BudgetExhausted;
                }
            } else {
                let status = self.guest_child_turn(current - 1, cancelled);
                if status != RunStatus::Blocked {
                    return status;
                }
            }
        }
        RunStatus::Blocked
    }

    fn guest_child_turn(&mut self, index: usize, cancelled: Option<&AtomicBool>) -> RunStatus {
        let children = &mut self.state.children;
        let orphan = index >= children.list.len();
        let (list, index) = if orphan {
            let index = index - children.list.len();
            (&mut children.orphans, index)
        } else {
            (&mut children.list, index)
        };
        let Some(child) = list.get_mut(index) else {
            return RunStatus::Blocked;
        };
        let Some(process) = child.guest.as_mut() else {
            return RunStatus::Blocked;
        };
        let before_stop = process.state.group_stop;
        let before_exec = process.state.exec_id;
        let status = process.guest_turn(cancelled);
        let after_stop = process.state.group_stop;
        let pid = child.pid;
        if !orphan && !child.released && process.state.exec_id != before_exec {
            child.released = true;
            // Exec releases the spawning thread without a SIGCHLD or wait
            // status. A later exit will notify the other child waiters.
            if let Some(blocked) = self
                .threads
                .iter_mut()
                .find(|thread| thread.tid == child.creator)
                .and_then(|thread| thread.blocked.as_mut())
                && blocked.resume == (Resume::VforkChild { pid })
            {
                blocked.woken = true;
            }
        }
        match status {
            RunStatus::Complete(ExitStatus::Internal(error)) => {
                self.state.exit = Some(ExitStatus::Internal(format!(
                    "guest process {pid}: {error}"
                )));
                RunStatus::BudgetExhausted
            }
            RunStatus::Complete(exit) => {
                let descendants = child.finish_guest(exit);
                if orphan {
                    children.orphans.remove(index);
                } else {
                    children.guest_event(ChildEvent::Exited(pid));
                }
                children.inherit_orphans(descendants);
                RunStatus::BudgetExhausted
            }
            _ if !orphan && before_stop != after_stop => {
                child.stopped = after_stop;
                child.continued = after_stop.is_none();
                child.guest_uid = Some(process.state.creds.0);
                let event = match after_stop {
                    Some(sig) => ChildEvent::Stopped(pid, sig),
                    None => ChildEvent::Continued(pid),
                };
                children.guest_event(event);
                RunStatus::BudgetExhausted
            }
            _ => status,
        }
    }

    fn drive_local(&mut self, mut turns: Option<u64>, cancelled: Option<&AtomicBool>) -> RunStatus {
        let slice = self.state.config.slice_insns;
        loop {
            if let Some(status) = &self.scheduler.terminal {
                return RunStatus::Complete(status.clone());
            }
            if self.state.exit.is_some() {
                // exit_mm releases each outgoing thread's futex state.
                let clear_shared_tids = matches!(self.state.exit, Some(ExitStatus::Exited(_)))
                    && self.state.shares_mm();
                for thread in &mut self.threads {
                    futex::exit_thread(&self.state, thread);
                    syscall::ipc::exit_closed_task(&self.state, thread);
                    if clear_shared_tids {
                        futex::clear_child_tid(&self.state, thread.clear_child_tid);
                    }
                }
                // exit_mmap: the System V attaches go before the parent
                // can see the exit.
                super::syscall::ipc::exit(&mut self.state);
                self.state
                    .exec_keep
                    .retain(|entry| !entry.is::<super::exec::WorkspaceExecutable>());
                // exit_mm and exit_files: the process's files close.
                #[cfg(unix)]
                if let Some(h) = &self.state.fsnotify {
                    h.exit();
                }
            }
            if self.state.exit.is_some() {
                // exit_notify: tracers learn of their threads' ends.
                self.report_exits();
            }
            if let Some(status) = &self.state.exit {
                #[cfg(unix)]
                if let Some(me) = self.state.forked.take() {
                    finish_forked(me, status);
                }
                self.scheduler.terminal = Some(status.clone());
                return RunStatus::Complete(status.clone());
            }
            if turns.is_none()
                && self.threads.len() > 1
                && self.state.fork_quiesce_tid.is_none()
                && self.state.config.threading_mode
                    != rax_user_core::sched::UserThreadingMode::Deterministic
                && self.state.children.list.is_empty()
                && self.state.children.orphans.is_empty()
                && super::ptrace::link_fds(&self.state).is_empty()
            {
                match super::parallel::run_parallel(self, cancelled) {
                    super::parallel::ParallelOutcome::Cancelled => return RunStatus::Cancelled,
                    super::parallel::ParallelOutcome::Exited
                    | super::parallel::ParallelOutcome::ContinueLocal => continue,
                }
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
            self.collect_async(None);
            if self.state.exit.is_some() {
                continue;
            }
            if let Some(fork_tid) = self.state.fork_quiesce_tid.take()
                && let Some(pos) = self.threads.iter().position(|t| t.tid == fork_tid)
            {
                self.scheduler.current = pos;
            }
            let Some(idx) = self.pick(self.scheduler.current) else {
                if turns.is_some() {
                    return RunStatus::Blocked;
                }
                if let Err(dead) = self.idle() {
                    self.state.exit = Some(ExitStatus::Internal(dead.message()));
                }
                continue;
            };
            let tid = self.threads[idx].tid;
            if let Some(switch) = self.scheduler.runnable_switch.take()
                && switch.tid != tid
                && let Some(thread) = self.threads.iter_mut().find(|t| t.tid == switch.tid)
            {
                match switch.kind {
                    SwitchKind::Voluntary => {
                        thread.nvcsw = thread.nvcsw.wrapping_add(1);
                        self.state.nvcsw = self.state.nvcsw.wrapping_add(1);
                    }
                    SwitchKind::Involuntary => {
                        thread.nivcsw = thread.nivcsw.wrapping_add(1);
                        self.state.nivcsw = self.state.nivcsw.wrapping_add(1);
                    }
                }
            }
            if !self.state.config.host_services
                && self.state.children.select_guest_process(self.state.pid)
            {
                // Another process can have run even though this process is
                // returning to the same thread.
                self.scheduler.last_selected = None;
                self.state.last_user = None;
            }
            clear_exclusive_on_switch(&mut self.threads[idx], self.scheduler.last_selected);
            self.scheduler.last_selected = Some(tid);
            self.scheduler.current = idx;
            // A system call its tracer stopped goes on once resumed.
            if super::ptrace::tracee::resumed_in_call(&self.threads[idx]) {
                self.scheduler.current = self.resume_in_call(idx).from(idx);
                continue;
            }
            if self.threads[idx].blocked.is_some() {
                self.scheduler.current = self.resume(idx).from(idx);
                continue;
            }
            // The return to user mode: restart processing and signals,
            // then restartable sequences.
            if self.state.last_user != Some(tid) {
                super::rseq::switched(&mut self.threads[idx]);
            }
            self.deliver_signals(idx);
            if self.state.exit.is_some()
                || (!self.state.config.host_services && self.state.group_stop.is_some())
            {
                continue;
            }
            // A group exit its tracer stopped may have ended other threads.
            let Some(idx) = self.threads.iter().position(|t| t.tid == tid) else {
                continue;
            };
            self.scheduler.current = idx;
            // Stopped for its tracer: it runs again once resumed.
            if super::ptrace::tracee::parked(&self.threads[idx]) {
                self.scheduler.current = idx + 1;
                continue;
            }
            if !self.rseq_exit(idx) {
                continue;
            }
            self.state.last_user = Some(tid);
            // A stepping thread runs one instruction at a time; a block
            // step traps only after one that branches.
            let mode = super::ptrace::tracee::mode(&self.threads[idx]);
            let step = mode.step;
            let trap = step && (!mode.block || self.threads[idx].cpu.branch_ahead());
            let cpu_start = self.state.cpu_stamp();
            let deterministic = self.state.config.threading_mode
                == rax_user_core::sched::UserThreadingMode::Deterministic;
            let event = if step {
                self.threads[idx].cpu.step()
            } else if deterministic {
                self.threads[idx].cpu.run_deterministic(slice)
            } else {
                self.threads[idx].cpu.run(slice)
            };
            self.state.charge_cpu(
                &mut self.threads[idx],
                cpu_start,
                super::process::usage::CpuMode::User,
            );
            let irq = !matches!(
                event,
                CpuEvent::Syscall { .. }
                    | CpuEvent::ArmOabiSyscall { .. }
                    | CpuEvent::CompatSyscall { .. }
            );
            super::rseq::left_user(&mut self.threads[idx], irq);
            match event {
                CpuEvent::Syscall { nr, args } => {
                    self.scheduler.current = self.enter_syscall(idx, nr, args).from(idx);
                }
                CpuEvent::ArmOabiSyscall { nr, args } => {
                    self.scheduler.current = self.enter_syscall_abi(idx, nr, args, true).from(idx);
                }
                CpuEvent::CompatSyscall { nr, args } => {
                    self.scheduler.current = self.enter_compat(idx, nr, args).from(idx);
                }
                CpuEvent::Signal(info, update) => self.trap_signal(idx, info, update),
                CpuEvent::Yield if trap => self.step_trap(idx),
                CpuEvent::Yield => {
                    self.scheduler.runnable_switch = Some(RunnableSwitch {
                        tid,
                        kind: SwitchKind::Involuntary,
                    });
                    self.scheduler.current = idx + 1;
                }
                CpuEvent::Internal(why) => {
                    let pc = self.threads[idx].cpu.pc();
                    self.state.exit = Some(ExitStatus::Internal(format!("{why} (pc {pc:#x})")));
                }
            }
        }
    }

    /// The rseq work of the return to user mode for thread `idx`; a failure
    /// forces `SIGSEGV`, which is delivered before the thread runs. False
    /// when the process ended.
    pub(super) fn rseq_exit(&mut self, idx: usize) -> bool {
        let (abi, task) = (self.state.abi, self.state.abi.task_size());
        if super::rseq::exit_to_user(&self.state.space, abi, task, &mut self.threads[idx]) {
            return true;
        }
        let mut th = Threads::split(&mut self.threads, Some(idx));
        let info = SigInfo::kernel(super::signal::SIGSEGV);
        super::signal::deliver::force_signal(
            &mut self.state,
            &mut th,
            info,
            super::signal::deliver::ForceMode::Current,
        );
        self.deliver_signals(idx);
        self.state.exit.is_none()
    }

    /// The thread to run next, starting at `start`: the thread there if it
    /// is not asleep (it continues its slice), else the first in list order
    /// that is runnable or whose sleep can end.
    fn pick(&mut self, start: usize) -> Option<usize> {
        if !self.state.config.host_services && self.state.group_stop.is_some() {
            return None;
        }
        let n = self.threads.len();
        if n == 0 {
            return None;
        }
        let start = start % n;
        let parked = super::ptrace::tracee::parked;
        if self.threads[start].blocked.is_none() && !parked(&self.threads[start]) {
            return Some(start);
        }
        wait::poll_ready(self.threads.iter_mut().filter_map(|t| t.blocked.as_mut()));
        let now = Instant::now();
        (0..n).map(|i| (start + i) % n).find(|&i| {
            let t = &self.threads[i];
            !parked(t)
                && t.blocked
                    .as_ref()
                    .is_none_or(|b| b.can_wake(t.sigpending, now))
        })
    }

    /// Every thread sleeps: waits on the host for the earliest event that
    /// can wake one.
    fn idle(&mut self) -> Result<(), wait::Deadlock> {
        // A tracing message (a request, a resumption, a stop) wakes it.
        let mut fds = super::ptrace::link_fds(&self.state);
        let mut deadline = self.state.timer_deadline();
        // A stopped thread's sleep waits for its tracer first (a vfork
        // parent at its event stop).
        let parked = super::ptrace::tracee::parked;
        let sleeping = self.threads.iter().filter(|t| !parked(t));
        for b in sleeping.filter_map(|t| t.blocked.as_ref()) {
            fds.extend_from_slice(&b.wait.fds);
            deadline = match (deadline, b.wait.deadline) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
        }
        if !self.state.config.host_services {
            deadline = deadline
                .into_iter()
                .chain(self.guest_children_deadline())
                .min();
        }
        wait::sleep(&fds, deadline)
    }

    fn guest_children_deadline(&self) -> Option<Instant> {
        let children = &self.state.children;
        children
            .list
            .iter()
            .chain(&children.orphans)
            .filter_map(|child| child.guest.as_deref())
            .filter_map(|process| process.guest_deadline())
            .min()
    }

    fn guest_deadline(&self) -> Option<Instant> {
        self.state
            .timer_deadline()
            .into_iter()
            .chain(
                self.threads
                    .iter()
                    .filter_map(|thread| thread.blocked.as_ref().and_then(|b| b.wait.deadline)),
            )
            .chain(self.guest_children_deadline())
            .min()
    }

    /// Dispatches the call thread `idx` sleeps in again.
    pub(super) fn resume(&mut self, idx: usize) -> After {
        let b = self.threads[idx].blocked.take().expect("thread sleeps");
        let call = Call {
            nr: b.nr,
            args: b.args,
            resume: Some(b.resume),
            woken: b.woken,
            recheck: false,
        };
        self.syscall(idx, call)
    }

    /// Runs a system call of thread `idx` and applies its outcome.
    pub fn syscall(&mut self, idx: usize, call: Call) -> After {
        let (nr, args) = (call.nr, call.args);
        let outcome = self.dispatch_call(idx, call);
        self.apply(idx, nr, args, outcome)
    }

    fn dispatch_call(&mut self, idx: usize, call: Call) -> Outcome {
        let start = self.state.cpu_stamp();
        let mut spawned = Vec::new();
        let (lo, rest) = self.threads.split_at_mut(idx);
        let (thread, hi) = rest.split_first_mut().expect("thread index is valid");
        let result = syscall::dispatch(
            &mut self.state,
            thread,
            Peers { lo, hi },
            &mut spawned,
            call,
        );
        self.state
            .charge_cpu(thread, start, super::process::usage::CpuMode::System);
        self.threads.extend(spawned);
        result
    }

    /// Applies a system call's outcome to thread `idx`, then the exit work
    /// of a call that returns (its tracer's exit stop).
    pub(super) fn apply(&mut self, idx: usize, nr: u64, args: [u64; 6], outcome: Outcome) -> After {
        match outcome {
            Outcome::Return(value) => {
                self.threads[idx].cpu.set_syscall_result(value);
                // An event (clone's) comes before the exit work.
                if self.call_event(idx) || self.syscall_exit_work(idx) {
                    return After::Next;
                }
            }
            Outcome::Yield(value) => {
                self.threads[idx].cpu.set_syscall_result(value);
                self.syscall_exit_work(idx);
                self.scheduler.runnable_switch = Some(RunnableSwitch {
                    tid: self.threads[idx].tid,
                    kind: SwitchKind::Voluntary,
                });
                return After::Next;
            }
            Outcome::Unchanged => {
                // The call replaced the register state (rt_sigreturn):
                // nothing is left to restart.
                self.threads[idx].syscall = None;
                if self.syscall_exit_work(idx) {
                    return After::Next;
                }
            }
            Outcome::Block(wait, resume) => {
                self.state.nvcsw = self.state.nvcsw.wrapping_add(1);
                self.threads[idx].nvcsw = self.threads[idx].nvcsw.wrapping_add(1);
                self.threads[idx].blocked = Some(Blocked {
                    nr,
                    args,
                    wait,
                    resume,
                    woken: false,
                    ready: false,
                });
                // An event due before the call sleeps (vfork's).
                self.call_event(idx);
                return After::Next;
            }
            Outcome::ExitThread(code) => {
                if self.exit_event(idx, (code & 0xff) << 8, Exiting::Thread(code)) {
                    return After::Next;
                }
                self.exit_thread(idx, code);
                return After::Gone;
            }
            Outcome::KillThread(sig) => {
                if self.exit_event(idx, sig, Exiting::Killed(sig)) {
                    return After::Next;
                }
                self.end_thread(idx, signaled_status(sig, false));
                return After::Gone;
            }
            Outcome::ExitGroup(code) => {
                if self.group_exit_event(idx, (code & 0xff) << 8, Exiting::Group(code)) {
                    return After::Next;
                }
                self.state.exit = Some(ExitStatus::Exited(code));
            }
            Outcome::SeccompTrace(data) => {
                self.seccomp_stop(idx, data);
                return After::Next;
            }
            Outcome::Exec(image) => {
                self.commit_exec(idx, *image.0);
                // The exit work follows the event stop, if it stopped.
                if !super::ptrace::tracee::parked(&self.threads[0]) {
                    self.syscall_exit_work(0);
                }
                return After::Gone;
            }
            Outcome::Forked(me) => {
                // The new process has only the thread that forked, with
                // counters starting at zero as they do after fork(2).
                self.state.nvcsw = 0;
                self.state.nivcsw = 0;
                self.scheduler.runnable_switch = None;
                let mut t = self.threads.swap_remove(idx);
                t.nvcsw = 0;
                t.nivcsw = 0;
                self.threads.clear();
                self.threads.push(t);
                self.threads[0].cpu.set_syscall_result(0);
                self.threads[0].cpu.discard_native_code();
                self.state.forked = Some(me);
                return After::Gone;
            }
            Outcome::Fatal(why) => {
                self.state.exit = Some(ExitStatus::Internal(why));
            }
        }
        After::Stay
    }

    /// Dispatches a system call of thread `idx` and, while it sleeps, waits
    /// on the host and dispatches it again, returning its final outcome
    /// without applying it (other threads do not run). Tests and embedders
    /// use it to drive calls directly.
    pub fn dispatch_to_completion(&mut self, idx: usize, nr: u64, args: [u64; 6]) -> Outcome {
        let mut call = Call::new(nr, args);
        loop {
            let outcome = self.dispatch_call(idx, call);
            let Outcome::Block(wait, resume) = outcome else {
                return outcome;
            };
            self.threads[idx].blocked = Some(Blocked {
                nr,
                args,
                wait,
                resume,
                woken: false,
                ready: false,
            });
            loop {
                self.collect_async(None);
                let deadline = self.state.timer_deadline();
                let t = &mut self.threads[idx];
                wait::poll_ready(t.blocked.iter_mut());
                let b = t.blocked.as_ref().expect("thread sleeps");
                if b.can_wake(t.sigpending, Instant::now()) {
                    break;
                }
                let fds = b.wait.fds.clone();
                let deadline = match (deadline, b.wait.deadline) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                if let Err(dead) = wait::sleep(&fds, deadline) {
                    self.threads[idx].blocked = None;
                    return Outcome::Fatal(dead.message());
                }
            }
            let b = self.threads[idx].blocked.take().expect("thread sleeps");
            call = Call {
                nr,
                args,
                resume: Some(b.resume),
                woken: b.woken,
                recheck: false,
            };
        }
    }

    /// Dispatches again the call of every sleeping thread whose sleep can
    /// end now, applying the outcomes; returns how many ran. Tests use it to
    /// step threads without running guest code.
    pub fn wake_sleepers(&mut self) -> usize {
        self.collect_async(None);
        wait::poll_ready(self.threads.iter_mut().filter_map(|t| t.blocked.as_mut()));
        let now = Instant::now();
        let mut ran = 0;
        let mut i = 0;
        while i < self.threads.len() {
            let t = &self.threads[i];
            if !super::ptrace::tracee::parked(t)
                && t.blocked
                    .as_ref()
                    .is_some_and(|b| b.can_wake(t.sigpending, now))
            {
                ran += 1;
                if self.resume(i) == After::Gone {
                    continue;
                }
            }
            i += 1;
        }
        ran
    }

    /// `do_exit` for thread `idx` (`exit`): process signals it would have
    /// taken go to other threads (`exit_signals`); its robust futexes are
    /// marked and its PI futexes handed on (`futex_exit_release`); its
    /// `clear_child_tid` word is cleared and woken while other threads
    /// remain (`mm_release`), as is a `CLONE_VFORK` parent. The last
    /// thread's exit ends the process with that thread's code
    /// (`synchronize_group_exit`).
    pub fn exit_thread(&mut self, idx: usize, code: i32) {
        self.end_thread(idx, exited_status(code));
    }

    /// `do_exit` for thread `idx` with wait status `status` (its
    /// `exit_code`): as [`LinuxProcess::exit_thread`], a status of a death by
    /// signal ending the process, when the thread is its last, as that
    /// signal would.
    pub fn end_thread(&mut self, idx: usize, status: i32) {
        // exit_notify: its tracer learns of it.
        super::ptrace::tracee::gone(&mut self.state, &self.threads[idx], status);
        let t = &self.threads[idx];
        let (tid, clear, vfork_parent, mask, pc) = (
            t.tid,
            t.clear_child_tid,
            t.vfork_parent,
            t.sigmask,
            t.cpu.pc(),
        );
        futex::exit_thread(&self.state, t);
        let in_flight_others = self
            .state
            .parallel_inboxes
            .as_ref()
            .map_or(0, |m| m.other_live_count(tid));
        let others = self.threads.len() > 1 || in_flight_others > 0;
        syscall::ipc::exit_closed_task(&self.state, &mut self.threads[idx]);
        let undo = self.threads[idx].sysvsem.take();
        {
            let mut th = Threads::split(&mut self.threads, Some(idx));
            if others && th.current().is_some_and(|t| t.sigpending) {
                retarget_shared_pending(&self.state, &mut th, !mask);
            }
            if others || self.state.shares_mm() && status & 0x7f == 0 {
                futex::clear_child_tid(&self.state, clear);
            }
            if let Some(parent) = vfork_parent
                && let Some(b) = th.get_mut(parent).and_then(|t| t.blocked.as_mut())
            {
                b.woken = true;
            }
        }
        self.threads.remove(idx);
        if !self.state.config.host_services {
            self.state.fds.collect_rights();
        }
        // exit_sem while other threads go on (the process's exit applies
        // what remains).
        if let Some(undo) = undo
            && others
        {
            let holders = self.threads.iter().any(|t| t.sysvsem.is_some());
            syscall::ipc::leave_undo_list(&mut self.state, &undo, holders);
        }
        // A thread other than the leader is released as it exits: its
        // pidfds report it gone, and their pollers look again.
        if tid != self.state.pid
            && self
                .state
                .pidfds
                .task_ended(self.state.pid, tid, Some(status))
        {
            for b in self.threads.iter_mut().filter_map(|t| t.blocked.as_mut()) {
                if matches!(b.resume, wait::Resume::Until(_)) {
                    b.woken = true;
                }
            }
        }
        // forget_original_parent: its children pass to the first live
        // thread (find_new_reaper), whose __WNOTHREAD waits then see them.
        if let Some(heir) = self.threads.first().map(|t| t.tid) {
            for ch in self.state.children.list.iter_mut() {
                if ch.creator == tid {
                    ch.creator = heir;
                }
            }
        }
        if self.threads.is_empty() && in_flight_others == 0 {
            self.state.exit = Some(match status & 0x7f {
                0 => ExitStatus::Exited((status >> 8) & 0xff),
                sig => ExitStatus::Signaled {
                    info: SigInfo::kernel(sig),
                    pc,
                    core: false,
                },
            });
        } else if tid == self.state.pid {
            self.state.leader_exit = Some(mask);
        }
    }
}

/// A host instruction-budget boundary is not an Arm exception return. Only a
/// different guest thread being selected clears a retained AArch64 local
/// monitor; reselecting the same thread leaves its reservation intact. This
/// includes a peer selected for kernel-side work without a user-mode run.
pub(super) fn clear_exclusive_on_switch(
    t: &mut super::process::Thread,
    last_selected: Option<i32>,
) -> bool {
    if last_selected == Some(t.tid) {
        return false;
    }
    if let GuestCpu::Aarch64(cpu) = &mut t.cpu {
        cpu.core_mut().clear_exclusive_monitor();
    }
    true
}

/// Ends a forked emulator process as its guest process ended: the Linux
/// wait status goes to the parent through the status pipe, then the host
/// process ends the same way (by the signal when it does not dump core, so
/// host observers see it) without running the parent's cleanup.
#[cfg(unix)]
fn finish_forked(me: super::children::ForkedSelf, status: &ExitStatus) -> ! {
    let (wait_status, code) = match status {
        ExitStatus::Exited(code) => (exited_status(*code), code & 0xff),
        ExitStatus::Signaled { info, core, .. } => {
            // No core file is written, so the wait status never carries
            // the core-dump flag (coredump_finish sets it only for a
            // written dump).
            let status = signaled_status(info.signo, false);
            if !core {
                me.exit(status);
                super::host::die_by_signal(info.signo);
            }
            (status, 128 + info.signo)
        }
        ExitStatus::Internal(why) => {
            eprintln!(
                "rax-user: pid {}: emulator error: {why}",
                super::host::pid()
            );
            (exited_status(125), 125)
        }
    };
    me.exit(wait_status);
    super::host::exit_now(code)
}
