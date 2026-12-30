//! Tells an active recording what the emulated kernel does for the program.

use super::abi::LinuxAbi;
use super::abi::errno_table::EINTR;
use super::process::{ExitStatus, Thread};
use super::signal::deliver::restart::is_restart;
use super::signal::info::Layout;
use super::signal::{SigInfo, signal_name};
use super::syscall::Outcome;
use rax_user_cpu::recording::{Call, Cause, End, Exception, Return, SystemEvent, tell};

/// Highest number of an error (`MAX_ERRNO`).
const MAX_ERRNO: u64 = 4095;

/// Thread `tid` has made a system call.
pub(crate) fn called(tid: i32, name: Option<&str>, number: u64, arguments: &[u64; 6]) {
    tell(|| {
        SystemEvent::Called(Call {
            context: tid as u64,
            number: Some(number),
            name: name.unwrap_or_default().into(),
            arguments: arguments.to_vec(),
        })
    });
}

/// What has become of a call of thread `tid`, which has created `threads`.
pub(crate) fn dispatched(
    abi: LinuxAbi,
    tid: i32,
    number: u64,
    outcome: &Outcome,
    threads: &[Thread],
) {
    for thread in threads {
        let context = thread.tid as u64;
        tell(|| SystemEvent::ThreadStarted { context });
    }
    match outcome {
        // The program does not see these results.
        Outcome::Return(value) if is_restart(*value) => {}
        Outcome::Return(value) | Outcome::Yield(value) => returned(abi, tid, number, *value),
        Outcome::Exec(_) | Outcome::Forked(_) => returned(abi, tid, number, 0),
        _ => {}
    }
}

/// A signal handler runs before a system call that it has interrupted returns.
pub(crate) fn interrupted(abi: LinuxAbi, tid: i32, number: u64) {
    returned(abi, tid, number, -i64::from(EINTR) as u64);
}

fn returned(abi: LinuxAbi, tid: i32, number: u64, value: u64) {
    let mask = match abi.word_size() {
        4 => u64::from(u32::MAX),
        _ => u64::MAX,
    };
    tell(|| {
        SystemEvent::Returned(Return {
            context: tid as u64,
            number: Some(number),
            value: value & mask,
            has_failed: value.wrapping_neg().wrapping_sub(1) < MAX_ERRNO,
        })
    });
}

/// Thread `tid` continues with the handler of a signal instead of at `source`.
pub(crate) fn signal(tid: i32, info: &SigInfo, source: u64) {
    let has_address = matches!(info.layout(), Layout::Fault | Layout::FaultMceErr);
    tell(|| {
        SystemEvent::Exception(Exception {
            context: tid as u64,
            cause: Cause::Signal,
            number: info.signo as u64,
            name: signal_name(info.signo),
            detail: i64::from(info.code) as u64,
            address: has_address.then(|| info.addr()),
            source,
        })
    });
}

/// The signal handler of thread `tid` has returned.
pub(crate) fn resumed(tid: i32) {
    let context = tid as u64;
    tell(|| SystemEvent::Resumed { context });
}

/// Thread `tid` has ended with a wait status.
pub(crate) fn thread_ended(tid: i32, status: i32) {
    let end = match status & 0x7f {
        0 => End::Exited((status >> 8 & 0xff) as u64),
        signal => End::Killed(signal as u64),
    };
    let context = tid as u64;
    tell(|| SystemEvent::ThreadEnded { context, end });
}

pub(crate) fn process_ended(pid: i32, status: &ExitStatus) {
    let end = match status {
        ExitStatus::Exited(code) => End::Exited((code & 0xff) as u64),
        ExitStatus::Signaled { info, .. } => End::Killed(info.signo as u64),
        // The program does not end here.
        ExitStatus::Internal(_) => return,
    };
    let process = pid as u64;
    tell(|| SystemEvent::ProcessEnded { process, end });
}
