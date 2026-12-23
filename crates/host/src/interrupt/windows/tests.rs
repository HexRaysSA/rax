//! Real console control events. Each case runs in a child process with its own
//! console, so an event reaches neither the test runner nor another case.

use std::os::windows::process::CommandExt;
use std::process::{self, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use super::super::{CALLBACK_PANICKED, on_interrupt};
use super::*;

const CHILD: &str = "RAX_HOST_INTERRUPT_CHILD";
const CALLED: i32 = 42;

const CTRL_CLOSE_EVENT: u32 = 2;
/// The child gets a console without a window.
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const STATUS_CONTROL_C_EXIT: i32 = 0xc000_013a_u32 as i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GenerateConsoleCtrlEvent(event: u32, process_group: u32) -> i32;
}

fn is_child() -> bool {
    std::env::var_os(CHILD).is_some()
}

/// A process inherits from its parent whether Ctrl+C is ignored.
fn accept_ctrl_c() {
    // SAFETY: without a handler the call only changes that attribute.
    let status = unsafe { SetConsoleCtrlHandler(None, FALSE) };
    assert_ne!(status, FALSE, "{}", io::Error::last_os_error());
}

/// Send Ctrl+C to this process.
fn interrupt_self() {
    // SAFETY: the call takes integers. Group 0 is every process on the console.
    let status = unsafe { GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0) };
    assert_ne!(status, FALSE, "{}", io::Error::last_os_error());
}

/// Run the test `name` again in a child process and return its exit code. The
/// output is not captured, because the host process of the new console could
/// inherit the pipe and keep it open after the child has ended.
fn run(name: &str) -> Option<i32> {
    Command::new(std::env::current_exe().unwrap())
        .arg("--exact")
        .arg(format!("interrupt::windows::tests::{name}"))
        .env(CHILD, "1")
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap()
        .code()
}

#[test]
fn event_runs_the_first_callback() {
    if is_child() {
        on_interrupt(|| process::exit(CALLED)).unwrap();
        let error = on_interrupt(|| process::exit(1)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        accept_ctrl_c();
        interrupt_self();
        thread::sleep(Duration::from_secs(60));
        return;
    }

    assert_eq!(run("event_runs_the_first_callback"), Some(CALLED));
}

#[test]
fn panicking_callback_ends_the_process_with_a_failure() {
    if is_child() {
        on_interrupt(|| panic!("the callback panics")).unwrap();
        accept_ctrl_c();
        interrupt_self();
        thread::sleep(Duration::from_secs(60));
        return;
    }

    assert_eq!(
        run("panicking_callback_ends_the_process_with_a_failure"),
        Some(CALLBACK_PANICKED)
    );
}

#[test]
fn repeated_events_end_a_process_whose_callback_hangs() {
    if is_child() {
        on_interrupt(|| thread::sleep(Duration::from_secs(60))).unwrap();
        accept_ctrl_c();
        for _ in 0..6_000 {
            interrupt_self();
            thread::sleep(Duration::from_millis(10));
        }
        return;
    }

    assert_eq!(
        run("repeated_events_end_a_process_whose_callback_hangs"),
        Some(STATUS_CONTROL_C_EXIT)
    );
}

#[test]
fn close_event_waits_for_the_callback() {
    if is_child() {
        let finished = Arc::new(AtomicBool::new(false));
        let callback_finished = Arc::clone(&finished);
        on_interrupt(move || callback_finished.store(true, Ordering::Release)).unwrap();

        // The system would end the process after a real close event.
        // SAFETY: the handler accepts any event on any thread.
        assert_eq!(unsafe { on_event(CTRL_CLOSE_EVENT) }, TRUE);
        assert!(finished.load(Ordering::Acquire));
        process::exit(CALLED);
    }

    assert_eq!(run("close_event_waits_for_the_callback"), Some(CALLED));
}
