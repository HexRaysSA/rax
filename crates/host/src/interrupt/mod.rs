//! One callback for the user's request to stop the process: SIGINT on Unix, a
//! console control event on Windows.
//!
//! The callback runs on an ordinary thread, so it may allocate, take locks and
//! end the process with [`std::process::exit`]. The terminal is back in its
//! original mode when it starts and cannot enter raw mode while it runs.
//!
//! The first interrupt starts the callback. An interrupt within
//! [`SAME_REQUEST`] of the first one belongs to the same request and is
//! ignored, because programs such as `timeout` signal both their child and the
//! child's process group. Later interrupts take their default effect: they
//! restore the terminal and end the process, whether the callback is still
//! running or has returned. A callback that hangs therefore cannot make the
//! process immune to Ctrl+C.
//!
//! A callback that panics ends the process with exit code 101, so the request
//! to stop is not lost with it. `eprintln!` panics when the reader of stderr has
//! gone, which one Ctrl+C causes in a pipeline such as `rax 2>&1 | tee log`. A
//! callback that writes messages should therefore ignore write errors.
//!
//! Registration replaces what the process inherited for SIGINT. A process that
//! starts with SIGINT ignored, such as a shell background job, or with SIGINT
//! blocked therefore runs the callback as well. A blocked SIGINT that arrived
//! before registration counts as the first interrupt. macOS keeps it for the
//! main thread, so a program has to register there to see it.
//!
//! The callback belongs to the process that registered it. In a child that
//! `fork` created without a following `exec`, SIGINT takes its default action
//! and leaves the terminal alone, because the parent still uses it. Such a child
//! cannot register a callback of its own.
//!
//! wasm hosts have no signals, and this module does not exist there.

use std::io;
use std::panic::{self, AssertUnwindSafe};
use std::process;
use std::sync::mpsc::{self, SyncSender};
use std::thread;
use std::time::Duration;

#[cfg(unix)]
mod unix;
#[cfg(windows)]
mod windows;

#[cfg(unix)]
use unix as platform;
#[cfg(windows)]
use windows as platform;

/// How long after the first interrupt further ones count as the same request.
const SAME_REQUEST: Duration = Duration::from_secs(1);

/// The exit code of a process whose callback panicked. A Rust program ends with
/// the same code when its main thread panics.
const CALLBACK_PANICKED: i32 = 101;

/// Run `callback` once when the user interrupts the process. If it panics, the
/// process ends with exit code 101. Every interrupt that arrives after this
/// function has returned is handled, whichever signals the other threads block.
///
/// A process has one callback. A second registration fails with
/// [`io::ErrorKind::AlreadyExists`], also after the first callback has run.
/// When registration fails for any other reason, interrupts keep the effect
/// they had before the call.
pub fn on_interrupt(callback: impl FnOnce() + Send + 'static) -> io::Result<()> {
    platform::register(callback)
}

/// Ends the process as an interrupt does that nobody handles, so that its parent
/// sees the reason. A program calls this after it has finished its work because
/// of [`on_interrupt`]. Destructors do not run.
pub fn end_process() -> ! {
    platform::end_process()
}

fn already_registered() -> io::Error {
    io::Error::new(
        io::ErrorKind::AlreadyExists,
        "an interrupt callback is already registered",
    )
}

/// Start the thread that runs `callback` after one message, which the sender
/// gives once the terminal is restored. If the sender is dropped first, which
/// is how a failed registration withdraws, the thread ends without running it.
fn spawn_callback(callback: impl FnOnce() + Send + 'static) -> io::Result<SyncSender<()>> {
    let (start, started) = mpsc::sync_channel(1);

    thread::Builder::new()
        .name("rax-interrupt".into())
        .spawn(move || {
            if started.recv().is_err() {
                return;
            }

            // Nothing can observe what a panicking callback leaves behind,
            // because the process ends. The terminal needs no restoration: it
            // cannot enter raw mode before the callback has returned.
            let result = panic::catch_unwind(AssertUnwindSafe(callback));
            if result.is_err() {
                process::exit(CALLBACK_PANICKED);
            }
        })?;

    Ok(start)
}
