//! What becomes of a recording or a profile when the user interrupts the run.

use std::io::{self, Write as _};
use std::sync::atomic::{AtomicBool, Ordering};

use rax::vm::runtime::request_quit;
use rax_host::interrupt::{end_process, on_interrupt};

/// Whether the user has interrupted a recorded run.
static IS_INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Prepares for an interrupt. A recorded machine stops, so that the recording
/// can be completed, and the process has to call [`end_if_interrupted`]
/// afterwards. Otherwise a profile is exported at once.
pub fn prepare(is_recorded: bool) -> io::Result<()> {
    let registered = if is_recorded {
        on_interrupt(|| {
            IS_INTERRUPTED.store(true, Ordering::Release);
            request_quit();
        })
    } else {
        prepare_profile()
    };
    registered.map_err(|error| {
        let message = format!("cannot handle Ctrl+C: {error}");
        io::Error::new(error.kind(), message)
    })
}

/// The same Ctrl+C may have ended the reader of stderr, or the reader may have
/// stalled, so the export comes first and a failure to print is ignored.
#[cfg(feature = "profiling")]
fn prepare_profile() -> io::Result<()> {
    on_interrupt(|| {
        rax::observability::profiling::shutdown();
        let _ = writeln!(
            io::stderr(),
            "\n[profiling] Caught SIGINT, shutting down..."
        );
        std::process::exit(0);
    })
}

#[cfg(not(feature = "profiling"))]
fn prepare_profile() -> io::Result<()> {
    Ok(())
}

/// Ends the process as an interrupt does, if there was one.
pub fn end_if_interrupted() {
    if IS_INTERRUPTED.load(Ordering::Acquire) {
        let _ = io::stdout().flush();
        end_process();
    }
}
