//! Real signals, each case in a child process, because the disposition of
//! SIGINT and the one registration belong to a whole process.
//!
//! A child reports its progress on stderr, which the test harness does not
//! write to, and the parent reads those reports before it sends a signal.

use std::io::{BufRead, BufReader, Write};
use std::os::fd::OwnedFd;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{self, Child, ChildStderr, Command, ExitStatus, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::{Barrier, mpsc};
use std::time::Duration;

use super::super::{CALLBACK_PANICKED, on_interrupt};
use super::*;
use crate::terminal::{RawTty, pty};

/// Set in a child process. The value selects a variant of the case.
const CHILD: &str = "RAX_HOST_INTERRUPT_CHILD";

/// Exit codes of a callback, distinct from those of the test harness.
const CALLED: i32 = 42;
const UNEXPECTED: i32 = 43;

/// The longest wait in a child process. Whatever a child waits for happens at
/// once, so only a lost signal reaches the limit, and the test then fails.
const LIMIT: Duration = Duration::from_secs(60);

fn variant() -> Option<String> {
    std::env::var(CHILD).ok()
}

fn report(message: &str) {
    eprintln!("{message}");
}

/// Wait for a signal that ends the process.
fn block() -> ! {
    thread::sleep(LIMIT);
    process::exit(UNEXPECTED)
}

fn wait_for(event: &mpsc::Receiver<()>) {
    event.recv_timeout(LIMIT).unwrap();
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    let started = Instant::now();
    while !condition() {
        assert!(started.elapsed() < LIMIT);
        thread::yield_now();
    }
}

fn stdin_is_raw() -> bool {
    pty::is_raw(&pty::settings(&io::stdin()))
}

/// Send SIGINT to a process that has not been waited for.
fn interrupt(process: u32) {
    // SAFETY: kill takes integers.
    let status = unsafe { libc::kill(process as libc::pid_t, libc::SIGINT) };
    assert_eq!(status, 0, "{}", io::Error::last_os_error());
}

/// End the child from its callback, checking that the terminal came first.
fn exit_if_restored() {
    process::exit(if stdin_is_raw() { UNEXPECTED } else { CALLED });
}

struct Case {
    child: Child,
    /// `None` once the reader of the child's stderr has gone.
    reports: Option<BufReader<ChildStderr>>,
}

impl Case {
    /// Run the test `name` again in a child process.
    fn start(name: &str, variant: &str, stdin: impl Into<Stdio>) -> Self {
        Self::start_with(name, variant, stdin, |_| {})
    }

    fn start_with(
        name: &str,
        variant: &str,
        stdin: impl Into<Stdio>,
        configure: impl FnOnce(&mut Command),
    ) -> Self {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .arg("--exact")
            .arg(format!("interrupt::unix::tests::{name}"))
            .arg("--nocapture")
            .env(CHILD, variant)
            .env_remove("RUST_MIN_STACK")
            .stdin(stdin)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        configure(&mut command);

        let mut child = command.spawn().unwrap();
        let reports = Some(BufReader::new(child.stderr.take().unwrap()));

        Self { child, reports }
    }

    /// Wait until the child reports `message`.
    fn expect(&mut self, message: &str) {
        let reports = self.reports.as_mut().unwrap();
        let mut seen = String::new();
        loop {
            let start = seen.len();
            let length = reports.read_line(&mut seen).unwrap();
            assert_ne!(length, 0, "no {message:?} before the end of: {seen}");
            if seen[start..].trim_end() == message {
                return;
            }
        }
    }

    /// Make every later write to the child's stderr fail with EPIPE.
    fn stop_reading(&mut self) {
        self.reports = None;
    }

    fn interrupt(&self) {
        interrupt(self.child.id());
    }

    fn finish(mut self) -> ExitStatus {
        self.child.wait().unwrap()
    }

    /// Interrupt like a user who presses Ctrl+C until the process ends.
    fn interrupt_until_it_ends(mut self) -> ExitStatus {
        loop {
            self.interrupt();
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}

/// A pseudoterminal for the stdin of a [`Case`].
struct Terminal {
    _master: OwnedFd,
    slave: OwnedFd,
    original: libc::termios,
}

impl Terminal {
    fn open() -> Self {
        let (master, slave) = pty::open();
        let original = pty::settings(&slave);

        Self {
            _master: master,
            slave,
            original,
        }
    }

    fn stdin(&self) -> OwnedFd {
        self.slave.try_clone().unwrap()
    }

    fn is_raw(&self) -> bool {
        pty::is_raw(&pty::settings(&self.slave))
    }

    fn assert_restored(&self) {
        pty::assert_restored(&pty::settings(&self.slave), &self.original);
    }
}

#[test]
fn callback_runs_with_piped_stdin() {
    if variant().is_some() {
        on_interrupt(|| process::exit(CALLED)).unwrap();
        let _raw = RawTty::enable();
        report("ready");
        block();
    }

    let mut case = Case::start("callback_runs_with_piped_stdin", "", Stdio::piped());
    case.expect("ready");
    case.interrupt();
    assert_eq!(case.finish().code(), Some(CALLED));
}

/// A program that ends its work after an interrupt still tells its parent of it.
#[test]
fn a_program_can_end_as_interrupted_when_it_is_ready() {
    if let Some(variant) = variant() {
        let (sender, interrupted) = std::sync::mpsc::channel();
        on_interrupt(move || sender.send(()).unwrap()).unwrap();
        if variant == "blocked" {
            // SAFETY: the calls initialize the set and change the mask of this
            // thread only.
            unsafe {
                let mut interrupt: libc::sigset_t = std::mem::zeroed();
                libc::sigemptyset(&mut interrupt);
                libc::sigaddset(&mut interrupt, libc::SIGINT);
                libc::pthread_sigmask(libc::SIG_BLOCK, &interrupt, std::ptr::null_mut());
            }
        }
        report("ready");
        interrupted.recv().unwrap();
        report("done");
        super::super::end_process();
    }

    for variant in ["", "blocked"] {
        let name = "a_program_can_end_as_interrupted_when_it_is_ready";
        let mut case = Case::start(name, variant, Stdio::null());
        case.expect("ready");
        case.interrupt();
        case.expect("done");
        assert_eq!(case.finish().signal(), Some(libc::SIGINT), "{variant}");
    }
}

#[test]
fn callback_runs_after_the_terminal_is_restored() {
    if let Some(order) = variant() {
        let _raw = match order.as_str() {
            "callback first" => {
                on_interrupt(exit_if_restored).unwrap();
                RawTty::enable()
            }
            "terminal first" => {
                let raw = RawTty::enable();
                on_interrupt(exit_if_restored).unwrap();
                raw
            }
            _ => {
                let together = Barrier::new(2);
                thread::scope(|scope| {
                    scope.spawn(|| {
                        together.wait();
                        on_interrupt(exit_if_restored).unwrap();
                    });
                    together.wait();
                    RawTty::enable()
                })
            }
        };
        report("ready");
        block();
    }

    for order in ["callback first", "terminal first", "together"] {
        let terminal = Terminal::open();
        let mut case = Case::start(
            "callback_runs_after_the_terminal_is_restored",
            order,
            terminal.stdin(),
        );
        case.expect("ready");
        assert!(terminal.is_raw(), "{order}");
        case.interrupt();
        assert_eq!(case.finish().code(), Some(CALLED), "{order}");
        terminal.assert_restored();
    }
}

#[test]
fn callback_waits_for_a_thread_that_leaves_raw_mode() {
    if variant().is_some() {
        on_interrupt(exit_if_restored).unwrap();
        report("ready");
        let started = Instant::now();
        while started.elapsed() < LIMIT {
            drop(RawTty::enable());
        }
        process::exit(UNEXPECTED);
    }

    for _ in 0..32 {
        let terminal = Terminal::open();
        let mut case = Case::start(
            "callback_waits_for_a_thread_that_leaves_raw_mode",
            "",
            terminal.stdin(),
        );
        case.expect("ready");
        case.interrupt();
        assert_eq!(case.finish().code(), Some(CALLED));
        terminal.assert_restored();
    }
}

#[test]
fn panicking_callback_ends_the_process_with_a_failure() {
    if variant().is_some() {
        on_interrupt(|| panic!("the callback panics")).unwrap();
        let _raw = RawTty::enable();
        report("ready");
        block();
    }

    let terminal = Terminal::open();
    let mut case = Case::start(
        "panicking_callback_ends_the_process_with_a_failure",
        "",
        terminal.stdin(),
    );
    case.expect("ready");
    assert!(terminal.is_raw());
    case.interrupt();
    case.expect("the callback panics");
    assert_eq!(case.finish().code(), Some(CALLBACK_PANICKED));
    terminal.assert_restored();
}

#[test]
fn callback_ends_the_process_without_a_reader_of_its_messages() {
    if let Some(message) = variant() {
        on_interrupt(move || {
            // A process that another test is starting has a copy of the read
            // end until it calls exec.
            wait_until(|| writeln!(io::stderr(), "still read").is_err());
            if message == "required" {
                eprintln!("stopping");
            }
            process::exit(CALLED);
        })
        .unwrap();
        let _raw = RawTty::enable();
        report("ready");
        block();
    }

    fn check(message: &str, stdin: impl Into<Stdio>, code: i32) {
        let mut case = Case::start(
            "callback_ends_the_process_without_a_reader_of_its_messages",
            message,
            stdin,
        );
        case.expect("ready");
        case.stop_reading();
        case.interrupt();
        assert_eq!(case.finish().code(), Some(code), "{message}");
    }

    // eprintln! panics when it cannot write.
    for (message, code) in [("required", CALLBACK_PANICKED), ("optional", CALLED)] {
        check(message, Stdio::piped(), code);

        let terminal = Terminal::open();
        check(message, terminal.stdin(), code);
        terminal.assert_restored();
    }
}

#[test]
fn interrupts_blocked_at_the_start_reach_the_callback() {
    /// The signals that the calling thread blocks after a change to its mask.
    /// This is async-signal-safe.
    fn change_mask(how: libc::c_int, signal: Option<libc::c_int>) -> libc::sigset_t {
        // SAFETY: the calls initialize one set and store the mask in another.
        unsafe {
            let mut change: libc::sigset_t = std::mem::zeroed();
            let mut blocked: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut change);
            if let Some(signal) = signal {
                libc::sigaddset(&mut change, signal);
            }
            libc::pthread_sigmask(how, &change, std::ptr::null_mut());
            libc::pthread_sigmask(libc::SIG_BLOCK, std::ptr::null(), &mut blocked);
            blocked
        }
    }

    fn assert_blocked() {
        let blocked = change_mask(libc::SIG_BLOCK, None);
        // SAFETY: `blocked` is initialized.
        assert_eq!(unsafe { libc::sigismember(&blocked, libc::SIGINT) }, 1);
    }

    /// Keep this thread and those it starts on one processor. They then run only
    /// when this one waits for them, so a missing wait shows every time.
    #[cfg(target_os = "linux")]
    fn share_one_processor() {
        // SAFETY: the calls change and read one initialized set, and otherwise
        // affect only the calling thread and those that it starts.
        unsafe {
            let mut processor: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(libc::sched_getcpu() as usize, &mut processor);
            let status = libc::sched_setaffinity(0, size_of_val(&processor), &processor);
            assert_eq!(status, 0, "{}", io::Error::last_os_error());
        }
    }

    /// Linux keeps a signal that every thread blocks until one of them accepts
    /// it, which hides a registration that returns too early. The masks show it.
    #[cfg(target_os = "linux")]
    fn assert_a_thread_accepts_interrupts() {
        let interrupt = 1u64 << (libc::SIGINT - 1);
        let accepts = std::fs::read_dir("/proc/self/task").unwrap().any(|task| {
            let status = std::fs::read_to_string(task.unwrap().path().join("status")).unwrap();
            let blocked = status
                .lines()
                .find_map(|line| line.strip_prefix("SigBlk:"))
                .unwrap();
            u64::from_str_radix(blocked.trim(), 16).unwrap() & interrupt == 0
        });
        assert!(accepts, "every thread blocks SIGINT");
    }

    if let Some(order) = variant() {
        assert_blocked();
        #[cfg(target_os = "linux")]
        share_one_processor();

        match order.as_str() {
            "pending for the thread" => {
                // SAFETY: this thread is running, and the signal is valid.
                let status = unsafe { libc::pthread_kill(libc::pthread_self(), libc::SIGINT) };
                assert_eq!(status, 0);
            }
            "pending for the process" => interrupt(process::id()),
            _ => {}
        }
        on_interrupt(|| process::exit(CALLED)).unwrap();
        #[cfg(target_os = "linux")]
        assert_a_thread_accepts_interrupts();
        if order == "as registration returns" {
            interrupt(process::id());
        }
        assert_blocked();
        report("ready");
        block();
    }

    // Where every thread blocks a signal for the process, macOS queues it for
    // the main thread. That thread registers in RAX, but it only waits for the
    // test here, so a signal for the process cannot come first on macOS.
    let orders: &[&str] = if cfg!(target_os = "macos") {
        &[
            "pending for the thread",
            "as registration returns",
            "after registration",
        ]
    } else {
        &[
            "pending for the thread",
            "pending for the process",
            "as registration returns",
            "after registration",
        ]
    };

    for &order in orders {
        let mut case = Case::start_with(
            "interrupts_blocked_at_the_start_reach_the_callback",
            order,
            Stdio::null(),
            |command| {
                // SAFETY: the closure only calls async-signal-safe functions.
                unsafe {
                    command.pre_exec(|| {
                        change_mask(libc::SIG_BLOCK, Some(libc::SIGINT));
                        Ok(())
                    });
                }
            },
        );
        if order == "after registration" {
            case.expect("ready");
            case.interrupt();
        }
        assert_eq!(case.finish().code(), Some(CALLED), "{order}");
    }
}

#[test]
fn interrupt_of_a_forked_child_leaves_its_parent_alone() {
    static CHILD_ENDED: AtomicBool = AtomicBool::new(false);

    /// `fork` without what the C library does in the child, which therefore
    /// stays as a signal finds it that arrives as soon as the child exists:
    /// `getpid` returns the ID of its parent.
    ///
    /// # Safety
    ///
    /// The child only makes system calls.
    #[cfg(target_os = "macos")]
    unsafe fn fork_without_library() -> libc::pid_t {
        /// `SYS_fork` in `<sys/syscall.h>`.
        const FORK: libc::c_int = 2;

        // SAFETY: the calls take nothing or an integer, and the caller keeps to
        // system calls in the child.
        unsafe {
            // From here on, the library has the ID in memory.
            let parent = libc::getpid();
            let result = syscall(FORK);
            // The system call returns the ID of the other process in both.
            if process_id() == parent {
                return result;
            }
            if libc::getpid() != parent {
                libc::_exit(UNEXPECTED);
            }
        }
        0
    }

    #[cfg(not(target_os = "macos"))]
    use libc::fork as fork_without_library;

    if let Some(way) = variant() {
        on_interrupt(|| {
            process::exit(if CHILD_ENDED.load(Ordering::Acquire) {
                CALLED
            } else {
                UNEXPECTED
            })
        })
        .unwrap();
        let _raw = RawTty::enable();

        // SAFETY: the child of this multithreaded process only calls
        // async-signal-safe functions, and ends within the alarm.
        let forked = unsafe {
            if way == "without the library" {
                fork_without_library()
            } else {
                libc::fork()
            }
        };
        if forked == 0 {
            // SAFETY: alarm and pause are async-signal-safe and take no pointers.
            unsafe {
                libc::alarm(10);
                loop {
                    libc::pause();
                }
            }
        }
        assert!(forked > 0, "{}", io::Error::last_os_error());

        interrupt(forked as u32);
        let mut status = 0;
        // SAFETY: waitpid stores one integer.
        assert_eq!(unsafe { libc::waitpid(forked, &mut status, 0) }, forked);
        assert_eq!(
            ExitStatus::from_raw(status).signal(),
            Some(libc::SIGINT),
            "{status:#x}"
        );
        // The terminal belongs to the parent, which still uses it.
        assert!(stdin_is_raw());

        CHILD_ENDED.store(true, Ordering::Release);
        report("ready");
        block();
    }

    for way in ["fork", "without the library"] {
        let terminal = Terminal::open();
        let mut case = Case::start(
            "interrupt_of_a_forked_child_leaves_its_parent_alone",
            way,
            terminal.stdin(),
        );
        case.expect("ready");
        case.interrupt();
        assert_eq!(case.finish().code(), Some(CALLED), "{way}");
        terminal.assert_restored();
    }
}

#[test]
fn raw_mode_is_refused_while_the_callback_runs() {
    if variant().is_some() {
        let (started, callback_started) = mpsc::channel();
        let (attempted, raw_mode_attempted) = mpsc::channel();
        on_interrupt(move || {
            started.send(()).unwrap();
            wait_for(&raw_mode_attempted);
            exit_if_restored();
        })
        .unwrap();
        report("ready");
        wait_for(&callback_started);
        let _raw = RawTty::enable();
        attempted.send(()).unwrap();
        block();
    }

    let terminal = Terminal::open();
    let mut case = Case::start(
        "raw_mode_is_refused_while_the_callback_runs",
        "",
        terminal.stdin(),
    );
    case.expect("ready");
    case.interrupt();
    assert_eq!(case.finish().code(), Some(CALLED));
    terminal.assert_restored();
}

#[test]
fn second_registration_fails_and_leaves_the_first() {
    if variant().is_some() {
        on_interrupt(|| process::exit(CALLED)).unwrap();
        let error = on_interrupt(|| process::exit(UNEXPECTED)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        report("ready");
        block();
    }

    let mut case = Case::start(
        "second_registration_fails_and_leaves_the_first",
        "",
        Stdio::null(),
    );
    case.expect("ready");
    case.interrupt();
    assert_eq!(case.finish().code(), Some(CALLED));
}

#[test]
fn interrupt_without_a_callback_restores_the_terminal_and_kills() {
    if variant().is_some() {
        let _raw = RawTty::enable();
        report("ready");
        block();
    }

    let terminal = Terminal::open();
    let mut case = Case::start(
        "interrupt_without_a_callback_restores_the_terminal_and_kills",
        "",
        terminal.stdin(),
    );
    case.expect("ready");
    assert!(terminal.is_raw());
    case.interrupt();
    assert_eq!(case.finish().signal(), Some(libc::SIGINT));
    terminal.assert_restored();
}

#[test]
fn repeated_interrupts_end_a_process_whose_callback_hangs() {
    if variant().is_some() {
        on_interrupt(|| {
            // Neither call may keep a lock that ending the process needs.
            let _refused = RawTty::enable();
            on_interrupt(|| {}).unwrap_err();
            report("callback");
            block();
        })
        .unwrap();
        let _raw = RawTty::enable();
        report("ready");
        block();
    }

    let terminal = Terminal::open();
    let mut case = Case::start(
        "repeated_interrupts_end_a_process_whose_callback_hangs",
        "",
        terminal.stdin(),
    );
    case.expect("ready");
    assert!(terminal.is_raw());

    let first = Instant::now();
    case.interrupt();
    case.expect("callback");
    let status = case.interrupt_until_it_ends();
    assert!(first.elapsed() >= SAME_REQUEST);
    assert_eq!(status.signal(), Some(libc::SIGINT));
    terminal.assert_restored();
}

#[test]
fn interrupts_after_the_callback_returned_end_the_process() {
    if variant().is_some() {
        let (finished, callback_finished) = mpsc::channel();
        on_interrupt(move || finished.send(()).unwrap()).unwrap();
        report("ready");
        wait_for(&callback_finished);

        // Raw mode is available again soon after the callback returns.
        let mut raw = None;
        wait_until(|| {
            raw = Some(RawTty::enable());
            stdin_is_raw()
        });
        report("raw again");
        block();
    }

    let terminal = Terminal::open();
    let mut case = Case::start(
        "interrupts_after_the_callback_returned_end_the_process",
        "",
        terminal.stdin(),
    );
    case.expect("ready");
    case.interrupt();
    case.expect("raw again");
    assert!(terminal.is_raw());
    assert_eq!(case.interrupt_until_it_ends().signal(), Some(libc::SIGINT));
    terminal.assert_restored();
}

#[test]
fn terminal_stays_restored_while_an_interrupt_ends_the_process() {
    if let Some(use_of_terminal) = variant() {
        let (finished, callback_finished) = mpsc::channel();
        on_interrupt(move || finished.send(()).unwrap()).unwrap();
        report("ready");
        wait_for(&callback_finished);
        thread::sleep(SAME_REQUEST);
        report("the next interrupt is fatal");

        let started = Instant::now();
        while started.elapsed() < LIMIT {
            let raw = RawTty::enable();
            if use_of_terminal == "stays raw" {
                wait_until(|| !stdin_is_raw());
                std::mem::forget(raw);
            }
        }
        process::exit(UNEXPECTED);
    }

    // Without the lock, only some of the processes would lose the race.
    let cases: Vec<_> = ["stays raw", "leaves raw mode"]
        .repeat(8)
        .into_iter()
        .map(|use_of_terminal| {
            let terminal = Terminal::open();
            let mut case = Case::start(
                "terminal_stays_restored_while_an_interrupt_ends_the_process",
                use_of_terminal,
                terminal.stdin(),
            );
            case.expect("ready");
            case.interrupt();
            (use_of_terminal, terminal, case)
        })
        .collect();

    let left_raw: Vec<_> = cases
        .into_iter()
        .filter_map(|(use_of_terminal, terminal, mut case)| {
            case.expect("the next interrupt is fatal");
            thread::sleep(Duration::from_millis(5));
            case.interrupt();
            assert_eq!(case.finish().signal(), Some(libc::SIGINT));
            terminal.is_raw().then_some(use_of_terminal)
        })
        .collect();
    assert!(left_raw.is_empty(), "{left_raw:?}");
}

// macOS reports no byte count for the write end of a pipe.
#[cfg(target_os = "linux")]
#[test]
fn a_burst_of_interrupts_is_one_request() {
    fn interrupt_self() {
        // SAFETY: raise takes an integer. The handler has written its byte
        // when the call returns.
        assert_eq!(unsafe { libc::raise(libc::SIGINT) }, 0);
    }

    fn unread_interrupts() -> libc::c_int {
        let mut count = 0;
        // SAFETY: FIONREAD stores one int through the pointer.
        let status =
            unsafe { libc::ioctl(WAKE.load(Ordering::Acquire), libc::FIONREAD, &mut count) };
        assert_eq!(status, 0, "{}", io::Error::last_os_error());
        count
    }

    if variant().is_some() {
        let (started, callback_started) = mpsc::channel();
        let (survived, burst_survived) = mpsc::channel();
        on_interrupt(move || {
            started.send(()).unwrap();
            wait_for(&burst_survived);
            process::exit(CALLED);
        })
        .unwrap();
        interrupt_self();
        wait_for(&callback_started);
        // Reading the third interrupt means that the second one is settled.
        interrupt_self();
        interrupt_self();
        wait_until(|| unread_interrupts() == 0);
        survived.send(()).unwrap();
        block();
    }

    loop {
        let started = Instant::now();
        let status =
            Case::start("a_burst_of_interrupts_is_one_request", "", Stdio::null()).finish();
        if status.signal() == Some(libc::SIGINT) && started.elapsed() >= SAME_REQUEST {
            // The host stalled for so long that the burst was not one.
            continue;
        }
        assert_eq!(status.code(), Some(CALLED), "{status}");
        return;
    }
}

#[cfg(target_os = "linux")]
#[test]
fn failed_registration_leaves_nothing_behind() {
    fn disposition() -> libc::sighandler_t {
        // SAFETY: a null new action only queries, into a writable sigaction.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            assert_eq!(
                libc::sigaction(libc::SIGINT, std::ptr::null(), &mut action),
                0
            );
            action.sa_sigaction
        }
    }

    fn threads() -> usize {
        std::fs::read_dir("/proc/self/task").unwrap().count()
    }

    fn address_space() -> libc::rlim_t {
        let sizes = std::fs::read_to_string("/proc/self/statm").unwrap();
        let pages: libc::rlim_t = sizes.split(' ').next().unwrap().parse().unwrap();
        // SAFETY: sysconf takes an integer.
        pages * unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as libc::rlim_t
    }

    if variant().is_some() {
        let original = disposition();
        let running = threads();
        // Room for the 2 MiB stack of the callback thread, but not for that
        // of the waiting thread as well.
        let one_stack = 3 << 20;
        let mut limits = vec![(libc::RLIMIT_NOFILE, 0, libc::EMFILE)];
        // The address and thread sanitizers reserve terabytes, map memory of
        // their own for each thread, and end the process if they cannot.
        let has_sanitizer = address_space() > 1 << 40;
        if !has_sanitizer {
            limits.push((libc::RLIMIT_AS, 1, libc::EAGAIN));
            limits.push((libc::RLIMIT_AS, address_space() + one_stack, libc::EAGAIN));
        }

        for (resource, limit, errno) in limits {
            let current = || {
                // SAFETY: getrlimit stores into one writable rlimit.
                unsafe {
                    let mut limits: libc::rlimit = std::mem::zeroed();
                    assert_eq!(libc::getrlimit(resource, &mut limits), 0);
                    limits
                }
            };
            let apply = |limits: libc::rlimit| {
                // SAFETY: setrlimit reads one initialized rlimit.
                assert_eq!(unsafe { libc::setrlimit(resource, &limits) }, 0);
            };

            let saved = current();
            apply(libc::rlimit {
                rlim_cur: limit,
                ..saved
            });
            if current().rlim_cur != limit {
                // The user mode of QEMU accepts RLIMIT_AS without applying it.
                continue;
            }
            let result = on_interrupt(|| process::exit(UNEXPECTED));
            apply(saved);

            assert_eq!(result.unwrap_err().raw_os_error(), Some(errno));
            assert_eq!(disposition(), original);
            assert_eq!(WAKE.load(Ordering::Acquire), -1);
            wait_until(|| threads() == running);
        }

        on_interrupt(|| process::exit(CALLED)).unwrap();
        report("ready");
        block();
    }

    let mut case = Case::start(
        "failed_registration_leaves_nothing_behind",
        "",
        Stdio::null(),
    );
    case.expect("ready");
    case.interrupt();
    assert_eq!(case.finish().code(), Some(CALLED));
}

#[test]
fn handler_does_not_block_leak_or_break_system_calls() {
    if variant().is_some() {
        on_interrupt(|| process::exit(CALLED)).unwrap();
        let wake = WAKE.load(Ordering::Acquire);

        // SAFETY: the commands only query, sigaction stores into a writable
        // sigaction, and registration leaves the descriptor open.
        unsafe {
            assert_ne!(libc::fcntl(wake, libc::F_GETFL) & libc::O_NONBLOCK, 0);
            assert_ne!(libc::fcntl(wake, libc::F_GETFD) & libc::FD_CLOEXEC, 0);
            let mut action: libc::sigaction = std::mem::zeroed();
            assert_eq!(
                libc::sigaction(libc::SIGINT, std::ptr::null(), &mut action),
                0
            );
            assert_ne!(action.sa_flags & libc::SA_RESTART, 0);
        }
        report("ready");
        block();
    }

    let mut case = Case::start(
        "handler_does_not_block_leak_or_break_system_calls",
        "",
        Stdio::null(),
    );
    case.expect("ready");
    case.interrupt();
    assert_eq!(case.finish().code(), Some(CALLED));
}

#[test]
fn handler_preserves_errno() {
    // Only child processes register, so here the write fails with EBADF.
    assert_eq!(WAKE.load(Ordering::Acquire), -1);
    OWNER.store(process::id() as libc::pid_t, Ordering::Release);

    // SAFETY: errno_location is this thread's errno.
    unsafe {
        *errno_location() = libc::ERANGE;
    }
    on_sigint(libc::SIGINT);
    assert_eq!(
        io::Error::last_os_error().raw_os_error(),
        Some(libc::ERANGE)
    );
}
