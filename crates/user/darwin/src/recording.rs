//! Tells an active recording what the emulated kernel does for the program.

use super::arch::DarwinCpu;
use super::exception::Raised;
use super::mach::exception::exc;
use super::process::ExitStatus;
use super::signal::{self, Signal};
use rax_user_cpu::recording::{Call, Cause, End, Exception, Return, SystemEvent, tell};

/// Thread `tid` has made a call: number `number` of the BSD calls, or the
/// negative number of a Mach trap. The name tells which other table a call
/// belongs to. It is empty if the kernel does not have the call.
pub(crate) fn called(tid: u64, number: i64, name: &str, arguments: &[u64]) {
    tell(|| {
        SystemEvent::Called(Call {
            context: tid,
            number: Some(number as u64),
            name: name.into(),
            arguments: arguments.to_vec(),
        })
    });
}

/// The call has set the registers of the thread to its result.
pub(crate) fn returned(tid: u64, number: i64, cpu: &DarwinCpu, has_failed: bool) {
    answered(tid, number, cpu.reg(0), has_failed);
}

/// `execve` succeeds without a result, because the program that called it is
/// gone. The recording has a zero for it.
pub(crate) fn replaced(tid: u64, number: i64) {
    answered(tid, number, 0, false);
}

fn answered(tid: u64, number: i64, value: u64, has_failed: bool) {
    tell(|| {
        SystemEvent::Returned(Return {
            context: tid,
            number: Some(number as u64),
            value,
            has_failed,
        })
    });
}

/// Thread `tid` continues with the handler of `signal` instead of at `source`.
/// `code` and `address` are those of its `siginfo_t`.
pub(crate) fn signal(tid: u64, signal: Signal, code: i32, address: u64, source: u64) {
    let has_address = matches!(signal, signal::SIGSEGV | signal::SIGBUS);
    tell(|| {
        SystemEvent::Exception(Exception {
            context: tid,
            cause: Cause::Signal,
            number: signal as u64,
            name: signal::name(signal),
            detail: i64::from(code) as u64,
            address: has_address.then_some(address),
            source,
        })
    });
}

/// Thread `tid` waits at `source` for the program that handles its exception.
pub(crate) fn exception(tid: u64, raised: &Raised, source: u64) {
    let (cause, name) = match raised.exception {
        exc::BAD_ACCESS => (Cause::Instruction, "EXC_BAD_ACCESS"),
        exc::BAD_INSTRUCTION => (Cause::Instruction, "EXC_BAD_INSTRUCTION"),
        exc::ARITHMETIC => (Cause::Instruction, "EXC_ARITHMETIC"),
        exc::BREAKPOINT => (Cause::Instruction, "EXC_BREAKPOINT"),
        exc::SOFTWARE => (Cause::Call, "EXC_SOFTWARE"),
        exc::SYSCALL => (Cause::Call, "EXC_SYSCALL"),
        exc::GUARD => (Cause::Call, "EXC_GUARD"),
        _ => (Cause::Unknown, ""),
    };
    let has_address = raised.exception == exc::BAD_ACCESS;
    tell(|| {
        SystemEvent::Exception(Exception {
            context: tid,
            cause,
            number: raised.exception as u64,
            name: name.into(),
            detail: raised.codes[0] as u64,
            address: has_address.then_some(raised.codes[1] as u64),
            source,
        })
    });
}

/// Thread `tid` goes on with the state that its handler has left.
pub(crate) fn resumed(tid: u64) {
    tell(|| SystemEvent::Resumed { context: tid });
}

pub(crate) fn thread_started(tid: u64) {
    tell(|| SystemEvent::ThreadStarted { context: tid });
}

/// The threads of the kernel end without a status.
pub(crate) fn thread_ended(tid: u64) {
    let end = End::Exited(0);
    tell(|| SystemEvent::ThreadEnded { context: tid, end });
}

pub(crate) fn process_ended(pid: i32, status: &ExitStatus) {
    let end = match status {
        ExitStatus::Exited(code) => End::Exited((code & 0xff) as u64),
        ExitStatus::Signaled { signo, .. } => End::Killed(*signo as u64),
        // The program does not end here.
        ExitStatus::Internal(_) => return,
    };
    let process = pid as u64;
    tell(|| SystemEvent::ProcessEnded { process, end });
}
