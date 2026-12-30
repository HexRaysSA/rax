//! Entered BSD calls own their scalar arguments and completion until return.
use super::super::abi;
use super::super::arch::{DarwinCpu, SysResult};
use super::super::process::{Proc, Thread};
use super::super::recording;
use super::{Ctx, bsd, finish, trace, util};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingUnix {
    pub(crate) nr: u32,
    pub(crate) args: [u64; 8],
    /// Original trap successor, used for kernel progress identity. The
    /// mutable CPU PC independently selects where user execution returns.
    pub(crate) pc: u64,
    /// An operation completed by another thread while this thread was parked.
    pub(crate) completed: Option<SysResult>,
    /// Return registers are prepared or replaced by a completed state write.
    pub(crate) result_prepared: bool,
    /// Guarded opens and writes retain their cookie across a possible wait.
    pub(crate) guard_cookie: Option<u64>,
}

pub(super) fn start_unix(proc: &mut Proc, thread: &mut Thread, nr: u32, args: [u64; 8], pc: u64) {
    let entry = PendingUnix {
        nr,
        args,
        pc,
        completed: None,
        result_prepared: false,
        guard_cookie: None,
    };
    thread.pending_unix = Some(entry);
    service(proc, thread, entry);
}

/// Continue the entered service without decoding instructions or user registers.
/// One bounded record is retained per thread, with no entry-time allocation.
pub(crate) fn resume_unix(proc: &mut Proc, thread: &mut Thread) {
    let entry = thread
        .pending_unix
        .expect("scheduler selected an entered BSD call");
    if entry.result_prepared {
        // A later Mach state write is authoritative after return preparation.
        thread.pending_unix = None;
        thread.file_io = None;
        let has_failed = matches!(entry.completed, Some(Err(_)));
        recording::returned(thread.tid, entry.nr.into(), &thread.cpu, has_failed);
        return;
    }
    service(proc, thread, entry);
}

/// Commit an entered operation completed by another thread. Native ARM64
/// exposes its prepared result while held; x86 prepares it on kernel return.
pub(crate) fn complete_unix(thread: &mut Thread, result: SysResult) {
    thread.file_io = None;
    let entry = thread
        .pending_unix
        .as_mut()
        .expect("completed entered call");
    entry.completed = Some(result);
    if matches!(&thread.cpu, DarwinCpu::Arm64(_)) {
        thread
            .cpu
            .set_unix_result(abi::bsd_syscall(entry.nr).ret, result);
        entry.result_prepared = true;
        thread.resume = None;
        thread.sig.uflags &= !super::super::signal::uflag::NOTCANCELPT;
    }
    thread.wait = None;
    thread.woken = true;
}

/// Kernel pipe and FIFO I/O can finish while a Mach suspension holds user return.
pub(crate) fn ready_file_io(proc: &mut Proc, thread: &mut Thread) {
    let entry = thread.pending_unix.expect("entered file operation");
    if thread
        .file_io
        .as_ref()
        .is_some_and(|entered| entered.file.queued_end(entered.read).is_some())
    {
        thread.wait = None;
        thread.woken = false;
    }
    let mut ctx = Ctx {
        proc,
        thread,
        nr: i64::from(entry.nr),
        pc: entry.pc,
    };
    let result = bsd::call(&mut ctx, entry.nr, &entry.args);
    if result == Err(super::super::abi::Errno::ERESTART) && ctx.thread.wait.is_some() {
        return;
    }
    complete_unix(ctx.thread, result);
}

/// A successful general-register write after completion supplies the user
/// return state, including an unchanged snapshot written back by a debugger.
pub(crate) fn user_state_written(thread: &mut Thread) {
    if let Some(entry) = &mut thread.pending_unix
        && entry.completed.is_some()
    {
        entry.result_prepared = true;
        thread.resume = None;
        thread.sig.uflags &= !super::super::signal::uflag::NOTCANCELPT;
    }
}

fn service(proc: &mut Proc, thread: &mut Thread, entry: PendingUnix) {
    let PendingUnix {
        nr,
        args,
        pc,
        completed,
        ..
    } = entry;
    // Host-backed posix_spawn also forks. Defer both calls before file
    // actions or descriptor allocation, retaining the already decoded entry
    // until the coordinator has joined every worker. Another local thread
    // can run first, so only this service consumes the quiesce request.
    if proc.config.host_services
        && matches!(nr, abi::tables::nr::FORK | abi::tables::nr::POSIX_SPAWN)
    {
        proc.parallel_quiesce_requested = rax_user_core::fork::is_parallel_active();
        if proc.parallel_quiesce_requested {
            return;
        }
    }
    let sc = abi::bsd_syscall(nr);
    if thread
        .resume
        .is_some_and(|r| r.pc != pc || r.call != i64::from(nr))
    {
        thread.resume = None;
    }
    // __pthread_testcancel clears this for cancellation points. A parked
    // continuation remains inside the same kernel entry until final return.
    thread.sig.uflags |= super::super::signal::uflag::NOTCANCELPT;
    // Taken before the service runs; a resumed entry is still parked at its
    // trap, so its registers still show the caller.
    let site = trace::CallSite::capture(proc, thread, pc);
    let mut ctx = Ctx {
        proc,
        thread,
        nr: i64::from(nr),
        pc,
    };
    let result = completed.unwrap_or_else(|| bsd::call(&mut ctx, nr, &args));
    if ctx.thread.wait.is_none() {
        ctx.thread.sig.uflags &= !super::super::signal::uflag::NOTCANCELPT;
    }
    if ctx.proc.config.strace {
        let args = &args[..sc.nargs as usize];
        util::trace_unix(&ctx, site.as_ref(), sc.name, args, &result);
    }
    finish(ctx.thread, nr, sc.ret, result);
}
