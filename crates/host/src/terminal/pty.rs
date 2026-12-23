//! Exercise the real terminal guard without changing the test runner's stdin.

use super::{RawTty, restore_terminal};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::process::Command;

/// The local flags that raw mode clears and an interactive terminal has set.
const COOKED: libc::tcflag_t = libc::ICANON | libc::ECHO | libc::ISIG;

/// Open a new pseudoterminal and return its master and slave ends.
pub(crate) fn open() -> (OwnedFd, OwnedFd) {
    let mut master = -1;
    let mut slave = -1;

    // SAFETY: openpty receives distinct output slots. On success each new
    // descriptor is transferred to exactly one owner.
    unsafe {
        let status = libc::openpty(
            &mut master,
            &mut slave,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(status, 0, "{}", std::io::Error::last_os_error());
        (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave))
    }
}

pub(crate) fn settings(terminal: &impl AsRawFd) -> libc::termios {
    // SAFETY: termios holds only integers, for which zero is valid. It must
    // start as zero, because musl has room for more control characters than
    // the kernel stores and leaves the others alone.
    unsafe {
        let mut value: libc::termios = std::mem::zeroed();
        assert_eq!(libc::tcgetattr(terminal.as_raw_fd(), &mut value), 0);
        value
    }
}

pub(crate) fn is_raw(settings: &libc::termios) -> bool {
    settings.c_lflag & COOKED == 0
}

pub(crate) fn assert_restored(restored: &libc::termios, original: &libc::termios) {
    // macOS may set PENDIN when canonical input resumes. It reports
    // pending input state and is independent of the saved mode settings.
    #[cfg(target_os = "macos")]
    let mode_mask = !libc::PENDIN;
    #[cfg(target_os = "linux")]
    let mode_mask = libc::tcflag_t::MAX;

    assert_ne!(original.c_lflag & COOKED, 0);
    assert_eq!(restored.c_lflag & mode_mask, original.c_lflag & mode_mask);
    assert_eq!(restored.c_iflag, original.c_iflag);
    assert_eq!(restored.c_cc, original.c_cc);
}

fn check_restore() {
    let stdin = std::io::stdin();
    let original = settings(&stdin);
    let guard = RawTty::enable();
    assert!(is_raw(&settings(&stdin)));

    restore_terminal();
    let restored = settings(&stdin);
    assert_restored(&restored, &original);

    drop(guard);
    assert_eq!(settings(&stdin).c_lflag, restored.c_lflag);
}

#[test]
fn restores_pseudoterminal_before_guard_drop() {
    const CHILD: &str = "RAX_HOST_PTY_CHILD";

    if std::env::var_os(CHILD).is_some() {
        check_restore();
        return;
    }

    let (_master, slave) = open();
    let output = Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg("terminal::pty::restores_pseudoterminal_before_guard_drop")
        .env(CHILD, "1")
        .stdin(slave)
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{output:?}");
    assert!(stdout.contains("1 passed"), "{stdout}");
}
