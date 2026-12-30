//! SIGINT through a self-pipe.
//!
//! The signal handler only writes to a pipe. A thread reads the pipe and
//! decides what each signal means, so no policy runs in signal context.

use std::io::{self, PipeReader, PipeWriter, Read};
use std::os::fd::{AsRawFd, IntoRawFd};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::thread;
use std::time::Instant;

use crate::terminal::{self, InterruptCallback};

use super::{SAME_REQUEST, already_registered, spawn_callback};

#[cfg(any(target_os = "illumos", target_os = "solaris"))]
use libc::___errno as errno_location;
#[cfg(any(
    target_os = "android",
    target_os = "cygwin",
    target_os = "netbsd",
    target_os = "openbsd"
))]
use libc::__errno as errno_location;
#[cfg(not(any(
    target_vendor = "apple",
    target_os = "android",
    target_os = "cygwin",
    target_os = "freebsd",
    target_os = "haiku",
    target_os = "illumos",
    target_os = "netbsd",
    target_os = "openbsd",
    target_os = "solaris"
)))]
use libc::__errno_location as errno_location;
#[cfg(any(target_vendor = "apple", target_os = "freebsd"))]
use libc::__error as errno_location;
#[cfg(target_os = "haiku")]
use libc::_errnop as errno_location;

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests;

/// The write end of the pipe, or -1 while SIGINT is not caught here.
static WAKE: AtomicI32 = AtomicI32::new(-1);

/// The process that registered the callback. Only its threads read the pipe,
/// while a child of `fork` inherits the handler and the write end.
static OWNER: AtomicI32 = AtomicI32::new(0);

pub(super) fn register(callback: impl FnOnce() + Send + 'static) -> io::Result<()> {
    // Held until SIGINT is caught, so that entering raw mode sees either no
    // registration at all or a complete one.
    let mut stage = terminal::interrupt_callback();
    if *stage != InterruptCallback::Unregistered {
        return Err(already_registered());
    }

    // Both ends are close-on-exec. Dropping the write end on a later error
    // ends the waiting thread, which in turn ends the callback thread.
    let (interrupts, wake) = io::pipe()?;
    set_nonblocking(&wake)?;

    let start = spawn_callback(move || {
        callback();
        *terminal::interrupt_callback() = InterruptCallback::Registered;
    })?;
    let (accepting, accepted) = mpsc::sync_channel(1);
    thread::Builder::new()
        .name("rax-sigint".into())
        .spawn(move || wait(interrupts, start, accepting))?;

    OWNER.store(process_id(), Ordering::Release);
    WAKE.store(wake.as_raw_fd(), Ordering::Release);
    if let Err(error) = catch_interrupts() {
        WAKE.store(-1, Ordering::Release);
        return Err(error);
    }

    // The handler may run until the process ends, so the descriptor stays open.
    let _ = wake.into_raw_fd();
    *stage = InterruptCallback::Registered;
    drop(stage);

    // Until the waiting thread accepts SIGINT, every thread may block it, and
    // one that arrives becomes pending for the main thread on macOS. Taking it
    // is therefore the last step. The thread always accepts here, because the
    // registration is complete.
    let _ = accepted.recv();
    take_pending_interrupt();
    Ok(())
}

/// A full pipe must not block the signal handler. It holds enough interrupts
/// already.
fn set_nonblocking(wake: &PipeWriter) -> io::Result<()> {
    let descriptor = wake.as_raw_fd();

    // SAFETY: both commands take integer arguments, and `wake` keeps the
    // descriptor open.
    unsafe {
        let flags = libc::fcntl(descriptor, libc::F_GETFL);
        if flags == -1 || libc::fcntl(descriptor, libc::F_SETFL, flags | libc::O_NONBLOCK) == -1 {
            return Err(io::Error::last_os_error());
        }
    }

    Ok(())
}

/// Route SIGINT to [`on_sigint`], replacing the disposition of
/// `terminal::install_restore_hooks` if raw mode came first.
fn catch_interrupts() -> io::Result<()> {
    // SAFETY: `action` is a zeroed sigaction with the handler, the flags and
    // an empty mask set. The handler has the signature that an action without
    // SA_SIGINFO needs, is async-signal-safe, and lives as long as the process.
    let status = unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = on_sigint as *const () as libc::sighandler_t;
        // Blocking system calls elsewhere in the process continue instead of
        // failing with EINTR.
        action.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        libc::sigaction(libc::SIGINT, &action, std::ptr::null_mut())
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }

    Ok(())
}

/// The ID of this process, also in a signal handler that interrupts `fork`.
#[cfg(not(target_vendor = "apple"))]
fn process_id() -> libc::pid_t {
    // SAFETY: getpid takes nothing and always succeeds.
    unsafe { libc::getpid() }
}

/// The ID of this process, also in a signal handler that interrupts `fork`.
///
/// `getpid` keeps the ID in memory, and a child of `fork` has the copy of its
/// parent until `fork` clears it there, a few instructions after the child
/// began. A handler that runs before these instructions would take the child
/// for its parent, so this asks the kernel.
#[cfg(target_vendor = "apple")]
fn process_id() -> libc::pid_t {
    /// `SYS_getpid` in `<sys/syscall.h>`.
    const GET_PROCESS_ID: libc::c_int = 20;

    // SAFETY: the system call takes nothing, always succeeds, and returns an
    // integer. `syscall` only enters the kernel, so a handler may call it.
    unsafe { syscall(GET_PROCESS_ID) }
}

#[cfg(target_vendor = "apple")]
unsafe extern "C" {
    /// The `libc` crate does not declare it for these systems.
    fn syscall(number: libc::c_int, ...) -> libc::c_int;
}

/// The handler is async-signal-safe: it loads lock-free atomics, calls only
/// [`process_id`] and functions that POSIX lists as such, and leaves `errno` as
/// the interrupted code had it.
extern "C" fn on_sigint(_signal: libc::c_int) {
    let byte = 1u8;

    // SAFETY: errno_location returns the calling thread's errno, which is
    // valid for as long as the thread runs. `byte` is readable for one byte,
    // and `write` rejects a negative descriptor. The other calls take integers.
    unsafe {
        let errno = errno_location();
        let saved = *errno;
        let process = process_id();

        if process == OWNER.load(Ordering::Acquire) {
            libc::write(WAKE.load(Ordering::Acquire), (&raw const byte).cast(), 1);
        } else {
            // This is a child of fork, and the pipe leads to its parent.
            // SIGINT is blocked in its own handler, so the second one takes
            // the default action as soon as the handler returns.
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            libc::kill(process, libc::SIGINT);
        }

        *errno = saved;
    }
}

/// Start the callback for the first interrupt, and end the process for one
/// that arrives after [`SAME_REQUEST`]. `accepting` gets one message as soon as
/// this thread can receive SIGINT.
fn wait(mut interrupts: PipeReader, start: SyncSender<()>, accepting: SyncSender<()>) {
    // `register` holds this lock until SIGINT is caught. A blocked SIGINT may
    // already be pending, and must not be delivered before that.
    if *terminal::interrupt_callback() == InterruptCallback::Unregistered {
        return;
    }
    accept_interrupts();
    let _ = accepting.send(());

    if !next_interrupt(&mut interrupts) {
        return;
    }

    let first = Instant::now();
    {
        // A thread that is entering or leaving raw mode completes that before
        // this lock is acquired, and none enters it afterwards.
        let mut stage = terminal::interrupt_callback();
        *stage = InterruptCallback::Running;
        terminal::restore_terminal();
    }
    let _ = start.send(());

    while next_interrupt(&mut interrupts) {
        if first.elapsed() >= SAME_REQUEST {
            end_process();
        }
    }
}

/// Let this thread receive SIGINT, and return the mask it had. A process can be
/// started with the signal blocked, and then every other thread has inherited
/// that.
fn accept_interrupts() -> libc::sigset_t {
    // SAFETY: the calls initialize both signal sets, and change only the mask
    // of this thread.
    unsafe {
        let mut interrupt: libc::sigset_t = std::mem::zeroed();
        let mut previous: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut interrupt);
        libc::sigaddset(&mut interrupt, libc::SIGINT);
        libc::pthread_sigmask(libc::SIG_UNBLOCK, &interrupt, &mut previous);
        previous
    }
}

/// Handle a blocked SIGINT that is pending for this thread alone, which the
/// thread in [`wait`] cannot receive. macOS queues a signal for the process that
/// way: if every thread blocks it, only the main thread can take it later
/// (`get_signalthread` in XNU's `bsd/kern/kern_sig.c`).
fn take_pending_interrupt() {
    // POSIX delivers a pending signal before the call that unblocks it returns.
    let previous = accept_interrupts();

    // SAFETY: `previous` is the mask that this thread had, and only its mask
    // changes.
    unsafe {
        libc::pthread_sigmask(libc::SIG_SETMASK, &previous, std::ptr::null_mut());
    }
}

/// Wait for one interrupt. False means that registration failed and closed the
/// write end.
fn next_interrupt(interrupts: &mut PipeReader) -> bool {
    interrupts.read_exact(&mut [0]).is_ok()
}

/// End the process as an uncaught SIGINT would, so its parent sees the signal.
pub(super) fn end_process() -> ! {
    // Held until the process ends, so that no thread enters raw mode in the
    // meantime. A callback that hangs cannot hold this lock: the crate takes it
    // only inside its own calls, which return at once while a callback runs.
    let _callback = terminal::interrupt_callback();
    terminal::restore_terminal();

    // SAFETY: the calls take integers.
    unsafe {
        libc::signal(libc::SIGINT, libc::SIG_DFL);
        accept_interrupts();
        libc::raise(libc::SIGINT);

        // The kernel discards the signal for the first process of a PID
        // namespace, such as the entry point of a container.
        libc::_exit(128 + libc::SIGINT)
    }
}
