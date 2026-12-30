//! Kernel entry: BSD system calls, Mach traps, and machine-dependent calls.
//!
//! [`dispatch`] handles one kernel entry of a thread: it decodes the call
//! from the registers, fetches the arguments the call's `sysent` entry
//! declares, runs the handler with a [`Ctx`], and writes the result back in
//! the machine's convention ([`DarwinCpu::set_unix_result`]). A handler
//! that must sleep registers a [`Wait`]. BSD calls retain a decoded
//! kernel entry independently of saved user registers; Mach and other entry paths
//! retain their existing instruction-restart behavior.
//!
//! [`DarwinCpu::set_unix_result`]: super::arch::DarwinCpu::set_unix_result

pub mod bsd;
pub mod mach;
pub mod mdep;
pub mod mem;
pub mod trace;
pub mod util;

mod continuation;
pub(crate) use continuation::ready_file_io;
pub(crate) use continuation::{PendingUnix, complete_unix, resume_unix, user_state_written};

use super::abi::{self, Errno, Kind};
use super::arch::{SysResult, Trap};
use super::process::{Proc, Thread};
use super::recording;
use super::wait::{Resume, Wait};

pub use util::Ctx;

/// `ESR_EL1` of `SVC #0x80` from AArch64 EL0: EC 0x15, IL, the immediate.
const ESR_SVC_0X80: u32 = (0x15 << 26) | (1 << 25) | 0x80;

/// `T_SYSCALL`: the x86-64 trap number of a `SYSCALL` entry
/// (`osfmk/i386/trap.h`, `hndl_syscall`).
const T_SYSCALL: u32 = 0x85;

/// Records a system-call entry in `thread`'s exception state (FAR and
/// CR2 keep the last fault's).
pub fn entered(abi: abi::DarwinAbi, thread: &mut Thread) {
    let entry = &mut thread.sig.entry;
    match abi {
        abi::DarwinAbi::Arm64 => entry.esr = ESR_SVC_0X80,
        abi::DarwinAbi::X86_64 => {
            entry.trapno = T_SYSCALL;
            entry.err = 0;
        }
    }
}

/// Handles one kernel entry of `thread`.
pub fn dispatch(proc: &mut Proc, thread: &mut Thread, trap: Trap) {
    entered(proc.abi, thread);
    match trap {
        Trap::Unix { code } => unix(proc, thread, code),
        Trap::Mach { nr } => mach::trap(proc, thread, nr),
        Trap::Machdep { nr } => {
            let argument = thread.cpu.reg(7); // RDI
            immediate(thread, nr.into(), "machdep", &[argument], |thread| {
                mdep::machdep(proc, thread, nr);
            });
        }
        Trap::Platform { code } => {
            let argument = thread.cpu.reg(0);
            let name = "platform_syscall";
            immediate(thread, code.into(), name, &[argument], |thread| {
                mdep::platform(proc, thread, code);
            });
        }
        Trap::Diag { .. } => immediate(thread, 0, "diagCall64", &[], |thread| {
            // Without the diagnostics boot-arg every selector fails with 0.
            thread.cpu.set_reg(0, 0);
        }),
        Trap::AbsoluteTime => immediate(thread, -3, "mach_absolute_time", &[], |thread| {
            thread.cpu.set_reg(0, mach::absolute_time(proc.abi));
        }),
        Trap::ContinuousTime => immediate(thread, -4, "mach_continuous_time", &[], |thread| {
            thread.cpu.set_reg(0, mach::absolute_time(proc.abi));
        }),
        Trap::Exception(_) | Trap::BadSyscall { .. } | Trap::Yield | Trap::Internal(_) => {}
    }
}

/// Carries out a call that neither waits nor fails, and tells a recording.
fn immediate(
    thread: &mut Thread,
    number: i64,
    name: &str,
    arguments: &[u64],
    call: impl FnOnce(&mut Thread),
) {
    recording::called(thread.tid, number, name, arguments);
    call(thread);
    recording::returned(thread.tid, number, &thread.cpu, false);
}

/// A BSD system call.
fn unix(proc: &mut Proc, thread: &mut Thread, code: u32) {
    let (nr, indirect) = if code == 0 {
        (thread.cpu.indirect_number(), true)
    } else {
        (code, false)
    };
    let sc = abi::bsd_syscall(nr);
    let pc = thread.cpu.pc();
    proc.task.syscalls.1 += 1;
    let args = match sc.kind {
        Kind::Call => thread.cpu.unix_args(sc.nargs as usize, indirect),
        _ => Ok([0; 8]),
    };
    let known = match (sc.kind, &args) {
        (Kind::Call, Ok(args)) => &args[..sc.nargs as usize],
        _ => &[],
    };
    let name = if sc.kind == Kind::Nosys { "" } else { sc.name };
    recording::called(thread.tid, nr.into(), name, known);
    let result = match sc.kind {
        Kind::Nosys => {
            // nosys: SIGSYS to the thread (default action: terminate with
            // a core dump), and ENOSYS should it return.
            if proc.config.strace {
                let site = trace::CallSite::capture(proc, thread, pc);
                trace::print(thread.tid, site.as_ref(), &format!("nosys({nr})"));
            }
            let (tid, origin) = (thread.tid, super::signal::Origin::own(proc));
            super::signal::psignal_thread(proc, Some(thread), tid, super::signal::SIGSYS, origin);
            Err(Errno::ENOSYS)
        }
        Kind::Enosys => Err(Errno::ENOSYS),
        Kind::Call => match args {
            Err(e) => Err(e),
            Ok(args) => return continuation::start_unix(proc, thread, nr, args, pc),
        },
    };
    finish(thread, nr, sc.ret, result);
}

/// Writes the result of BSD call `nr` and parks the thread when it sleeps.
fn finish(thread: &mut Thread, nr: u32, ret: abi::Ret, result: SysResult) {
    // A parked kernel service has not returned ERESTART to user mode. Its
    // saved state remains independently writable by a Mach debugger.
    if result == Err(Errno::ERESTART) && thread.wait.is_some() && thread.pending_unix.is_some() {
        return;
    }
    thread.pending_unix = None;
    thread.file_io = None;
    thread.posix_sem_wait = None;
    thread.sysv_msg_wait = None;
    thread.sysv_sem_wait = None;
    thread.pending_spawn = None;
    if result != Err(Errno::ERESTART) || thread.wait.is_none() {
        thread.resume = None;
    }
    thread.cpu.set_unix_result(ret, result);
    // The program does not see the other two.
    if !matches!(result, Err(Errno::ERESTART | Errno::EJUSTRETURN)) {
        recording::returned(thread.tid, nr.into(), &thread.cpu, result.is_err());
    }
}

/// Parks the running thread on `wait`, keeping `deadline` for the restart.
///
/// An interruptible wait does not begin while a signal is deliverable
/// (`msleep` with `PCATCH`): the call fails with `EINTR`, or returns
/// `ERESTART` without a wait so that it runs again after the handler when
/// the action has `SA_RESTART` (see [`interrupted`]).
pub fn sleep(ctx: &mut Ctx<'_>, mut wait: Wait) -> SysResult {
    if wait.interruptible
        && let Some(e) = super::signal::sleep_interruption(ctx.proc, ctx.thread)
    {
        ctx.thread.resume = None;
        return Err(e);
    }
    wait.seq = crate::wait::next_seq();
    ctx.thread.resume = Some(Resume {
        pc: ctx.pc,
        call: ctx.nr,
        deadline: wait.deadline,
        step: 0,
    });
    ctx.thread.wait = Some(wait);
    Err(Errno::ERESTART)
}

/// Whether a [`sleep`] result is a signal's interruption rather than a
/// parked wait.
pub fn interrupted(ctx: &Ctx<'_>, r: &SysResult) -> bool {
    match r {
        Err(Errno::EINTR) => true,
        Err(Errno::ERESTART) => ctx.thread.wait.is_none(),
        _ => false,
    }
}

/// [`sleep`] for calls that are never restarted after a handler
/// (`select`, `poll`: "not restarted after signals"): `ERESTART` becomes
/// `EINTR`.
pub fn sleep_no_restart(ctx: &mut Ctx<'_>, wait: Wait) -> SysResult {
    match sleep(ctx, wait) {
        Err(Errno::ERESTART) if ctx.thread.wait.is_none() => Err(Errno::EINTR),
        r => r,
    }
}
