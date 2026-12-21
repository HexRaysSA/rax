//! Exercise the real terminal guard without changing the test runner's stdin.

use super::{RawTty, restore_terminal};
use std::os::fd::{FromRawFd, OwnedFd};
use std::process::Command;

fn settings() -> libc::termios {
    let mut value = std::mem::MaybeUninit::uninit();

    // SAFETY: A successful tcgetattr initializes the supplied termios.
    unsafe {
        assert_eq!(libc::tcgetattr(libc::STDIN_FILENO, value.as_mut_ptr()), 0);
        value.assume_init()
    }
}

fn check_restore() {
    let original = settings();
    let guard = RawTty::enable();
    let raw = settings();
    let mask = libc::ICANON | libc::ECHO | libc::ISIG;

    assert_ne!(original.c_lflag & mask, 0);
    assert_eq!(raw.c_lflag & mask, 0);

    restore_terminal();
    let restored = settings();
    // macOS may set PENDIN when canonical input resumes. It reports
    // pending input state and is independent of the saved mode settings.
    #[cfg(target_os = "macos")]
    let mode_mask = !libc::PENDIN;
    #[cfg(target_os = "linux")]
    let mode_mask = libc::tcflag_t::MAX;

    assert_eq!(restored.c_lflag & mode_mask, original.c_lflag & mode_mask);
    assert_eq!(restored.c_iflag, original.c_iflag);
    assert_eq!(restored.c_cc, original.c_cc);

    drop(guard);
    assert_eq!(settings().c_lflag, restored.c_lflag);
}

#[test]
fn restores_pseudoterminal_before_guard_drop() {
    const CHILD: &str = "RAX_HOST_PTY_CHILD";

    if std::env::var_os(CHILD).is_some() {
        check_restore();
        return;
    }

    let mut master = -1;
    let mut slave = -1;

    // SAFETY: openpty receives distinct output slots. On success each new
    // descriptor is transferred to exactly one owner.
    let (_master, slave) = unsafe {
        let status = libc::openpty(
            &mut master,
            &mut slave,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(status, 0, "{}", std::io::Error::last_os_error());
        (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave))
    };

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
