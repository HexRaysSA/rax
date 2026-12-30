//! Tells an active recording what the emulator does for the program: system
//! services, and functions of the DLLs that it provides.

use super::context::{ExceptionRecord, RegContext};
use super::hle::args::read_arg;
use super::hle::dispatch::CallSite;
use super::hle::{Api, Arg, Value};
use super::nt::status::{
    STATUS_ACCESS_VIOLATION, STATUS_GUARD_PAGE_VIOLATION, STATUS_STACK_OVERFLOW,
};
use super::process::{Proc, Thread};
use super::scheduling::STATUS_IN_PAGE_ERROR;
use super::seh::exception_name;
use super::traps::Trap;
use rax_user_cpu::recording::{Call, End, Exception, Return, SystemEvent, is_active, tell};

pub(crate) use rax_user_cpu::recording::Cause;

/// The thread has called a system service. Its arguments are known if there is
/// an `api` for it, and are found with the stack pointer `sp`.
pub(crate) fn service_called(
    p: &Proc,
    t: &Thread,
    number: u32,
    name: &str,
    api: Option<&Api>,
    sp: u64,
) {
    tell(|| {
        SystemEvent::Called(Call {
            context: t.tid.into(),
            number: Some(number.into()),
            name: name.into(),
            arguments: api.map_or_else(Vec::new, |api| arguments(p, t, api, sp)),
        })
    });
}

/// A system service returns an `NTSTATUS`.
pub(crate) fn service_returned(tid: u32, number: u32, status: u64) {
    tell(|| {
        SystemEvent::Returned(Return {
            context: tid.into(),
            number: Some(number.into()),
            value: status,
            // Severity 3.
            has_failed: status >> 30 & 3 == 3,
        })
    });
}

/// A service of Win32k returns, perhaps after functions of the program have
/// run for it.
pub(crate) fn gui_service_returned(tid: u32, value: u64) {
    answered(tid, value);
}

/// The thread has called an exported function.
pub(crate) fn function_called(p: &Proc, t: &Thread, site: &CallSite) {
    tell(|| {
        let module = p.modules.by_address(site.entry_pc);
        let module = module.map_or("?", |(_, module)| module.name.as_str());
        SystemEvent::Called(Call {
            context: t.tid.into(),
            number: None,
            name: format!("{module}!{}", site.api.name),
            arguments: arguments(p, t, site.api, site.entry_sp),
        })
    });
}

/// An exported function returns.
pub(crate) fn function_returned(p: &Proc, t: &Thread, site: &CallSite, value: Value) {
    if is_active() && is_function(p, site) {
        answered(
            t.tid,
            match value {
                Value::None => 0,
                Value::Int(value) | Value::I64(value) => value,
                Value::F64(value) => value.to_bits(),
                Value::F32(value) => value.to_bits().into(),
            },
        );
    }
}

/// A thread that had an exception in an exported function returns from it, with
/// the registers that the handler has left.
pub(crate) fn function_left(t: &Thread) {
    answered(t.tid, t.cpu.gpr(0));
}

/// The thread gets the registers of a context back, usually that of its last
/// exception, from the function at `site`.
pub(crate) fn function_resumed(p: &Proc, t: &Thread, site: &CallSite) {
    let ends_handler = std::ptr::eq(site.api, &super::seh::DISPATCHER)
        || super::scheduling::is_apc_dispatcher(site.api);
    if is_active() && (ends_handler || is_function(p, site)) {
        resumed(t.tid);
    }
}

pub(crate) fn resumed(tid: u32) {
    let context = tid.into();
    tell(|| SystemEvent::Resumed { context });
}

fn answered(tid: u32, value: u64) {
    tell(|| {
        SystemEvent::Returned(Return {
            context: tid.into(),
            number: None,
            value,
            has_failed: false,
        })
    });
}

/// Whether the emulator is at `site` because the program has called it there.
fn is_function(p: &Proc, site: &CallSite) -> bool {
    matches!(
        p.traps.lookup(site.entry_pc),
        Some(Trap::Entry(api)) if std::ptr::eq(api, site.api)
    )
}

/// The arguments up to the first one that cannot be read.
fn arguments(p: &Proc, t: &Thread, api: &Api, sp: u64) -> Vec<u64> {
    let read = |index| {
        let value = read_arg(&t.cpu, &p.space, sp, api.args, api.conv, index).ok()?;
        Some(match api.args[index] {
            // The upper half of a register is not a part of it.
            Arg::I32 | Arg::F32 => value & u64::from(u32::MAX),
            _ => value,
        })
    };
    (0..api.args.len()).map_while(read).collect()
}

/// The thread gets an exception in `context`.
pub(crate) fn exception(tid: u32, cause: Cause, record: &ExceptionRecord, context: &RegContext) {
    let has_address = matches!(
        record.code,
        STATUS_ACCESS_VIOLATION
            | STATUS_GUARD_PAGE_VIOLATION
            | STATUS_IN_PAGE_ERROR
            | STATUS_STACK_OVERFLOW
    );
    tell(|| {
        SystemEvent::Exception(Exception {
            context: tid.into(),
            cause,
            number: record.code.into(),
            name: exception_name(record.code).unwrap_or_default().into(),
            detail: record.params.first().copied().unwrap_or_default(),
            address: record.params.get(1).copied().filter(|_| has_address),
            source: context.pc(),
        })
    });
}

/// The thread runs its asynchronous procedure calls instead of going on at
/// `source`.
pub(crate) fn procedure_calls(tid: u32, source: u64) {
    tell(|| {
        SystemEvent::Exception(Exception {
            context: tid.into(),
            cause: Cause::Signal,
            name: "APC".into(),
            source,
            ..Exception::default()
        })
    });
}

pub(crate) fn thread_started(tid: u32) {
    let context = tid.into();
    tell(|| SystemEvent::ThreadStarted { context });
}

pub(crate) fn thread_ended(tid: u32, code: u32) {
    let (context, end) = (tid.into(), End::Exited(code.into()));
    tell(|| SystemEvent::ThreadEnded { context, end });
}

/// An exception that nothing handles also ends a process with a code.
pub(crate) fn process_ended(pid: u32, code: u32) {
    let (process, end) = (pid.into(), End::Exited(code.into()));
    tell(|| SystemEvent::ProcessEnded { process, end });
}
