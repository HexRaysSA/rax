//! Console control events: Ctrl+C, Ctrl+Break, console close, logoff and
//! shutdown. The system calls the handler on a thread it creates for the event.

use std::io;
use std::sync::mpsc::SyncSender;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use super::{SAME_REQUEST, already_registered, spawn_callback};

#[cfg(test)]
mod tests;

const CTRL_C_EVENT: u32 = 0;
const CTRL_BREAK_EVENT: u32 = 1;

const FALSE: i32 = 0;
const TRUE: i32 = 1;

type HandlerRoutine = unsafe extern "system" fn(event: u32) -> i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetConsoleCtrlHandler(handler: Option<HandlerRoutine>, add: i32) -> i32;
}

struct Registration {
    /// Starts the callback. `None` until registration has succeeded.
    start: Option<SyncSender<()>>,
    /// When the first event arrived.
    first: Option<Instant>,
    /// Whether the callback has returned.
    finished: bool,
}

static REGISTRATION: Mutex<Registration> = Mutex::new(Registration {
    start: None,
    first: None,
    finished: false,
});

/// Signalled when `finished` becomes true.
static FINISHED: Condvar = Condvar::new();

fn registration() -> MutexGuard<'static, Registration> {
    REGISTRATION.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(super) fn register(callback: impl FnOnce() + Send + 'static) -> io::Result<()> {
    // An event that arrives before `start` is stored waits for this lock.
    let mut registration = registration();
    if registration.start.is_some() {
        return Err(already_registered());
    }

    let start = spawn_callback(move || {
        callback();
        self::registration().finished = true;
        FINISHED.notify_all();
    })?;

    // SAFETY: `on_event` has the HandlerRoutine signature, does not unwind,
    // and lives as long as the process.
    if unsafe { SetConsoleCtrlHandler(Some(on_event), TRUE) } == FALSE {
        return Err(io::Error::last_os_error());
    }

    registration.start = Some(start);
    Ok(())
}

/// End the process with the code that the default handler gives it.
pub(super) fn end_process() -> ! {
    const STATUS_CONTROL_C_EXIT: u32 = 0xC000_013A;
    std::process::exit(STATUS_CONTROL_C_EXIT as i32)
}

/// TRUE means that the event was handled. FALSE passes it to the default
/// handler, which ends the process with STATUS_CONTROL_C_EXIT.
unsafe extern "system" fn on_event(event: u32) -> i32 {
    let mut registration = registration();
    let elapsed = match registration.first {
        Some(first) => first.elapsed(),
        None => {
            registration.first = Some(Instant::now());
            if let Some(start) = &registration.start {
                let _ = start.send(());
            }
            std::time::Duration::ZERO
        }
    };

    if matches!(event, CTRL_C_EVENT | CTRL_BREAK_EVENT) {
        return if elapsed >= SAME_REQUEST { FALSE } else { TRUE };
    }

    // The system ends the process as soon as a close, logoff or shutdown
    // handler returns, and by itself after a timeout, so give the callback
    // that time.
    while !registration.finished {
        registration = FINISHED
            .wait(registration)
            .unwrap_or_else(PoisonError::into_inner);
    }

    TRUE
}
