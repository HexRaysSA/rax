//! Guest thread identity, opening rights and measured native/WoW64 capture order.
use super::client_open;
use super::query::{guard_result, write_guard_result};
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiErr, ApiResult, Ctx, Flow};
use crate::user::windows::nt::status::*;
use crate::user::windows::nt::status_to_error;
use crate::user::windows::objects::{ObjId, Object};
use crate::user::windows::security::thread::Access;

pub(super) fn open(c: &mut Ctx) -> ApiResult {
    let result = checked(c);
    if c.arch() == WinArch::X86 {
        write_guard_result(c, result)
    } else {
        guard_result(c, result)
    }
}

fn checked(c: &mut Ctx) -> ApiResult {
    let request = match client_open::capture(c)? {
        Ok(request) => request,
        Err(status) => return Flow::ret(status.into()),
    };
    if !request.attributes_present {
        return Flow::ret(STATUS_ACCESS_VIOLATION.into());
    }
    let Some((pid, tid)) = request.client.filter(|_| request.name == 0) else {
        return Flow::ret(STATUS_INVALID_PARAMETER_MIX.into());
    };
    if pid != 0 && pid != u64::from(c.p.pid) {
        return Flow::ret(STATUS_INVALID_CID.into());
    }
    let Some(id) = thread_by_id(c, tid) else {
        return Flow::ret(STATUS_INVALID_CID.into());
    };
    if request.flags & 0xb0 != 0 {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    let grant = match thread_access(c)?.grant(request.desired) {
        Ok(grant) => grant,
        Err(status) => return Flow::ret(status.into()),
    };
    client_open::publish(c, request.output, id, request.flags, grant)
}

pub(super) fn open_win32(c: &mut Ctx) -> ApiResult {
    let (desired, inherit, tid) = (c.u32(0)?, c.bool(1)?, c.i32(2)?);
    let Some(id) = thread_by_id(c, c.arch().ptr(i64::from(tid) as u64)) else {
        return c.fail(status_to_error(STATUS_INVALID_CID), 0);
    };
    let grant = match thread_access(c)?.grant(desired) {
        Ok(grant) => grant,
        Err(status) => return c.fail(status_to_error(status), 0),
    };
    let Some(handle) = c.p.objects.open_access(id, inherit, grant) else {
        return c.fail(status_to_error(STATUS_INSUFFICIENT_RESOURCES), 0);
    };
    Flow::ret(u64::from(handle))
}

fn thread_by_id(c: &Ctx, tid: u64) -> Option<ObjId> {
    // Exited objects remain discoverable while handles/waits retain them. The
    // current thread is absent from p.threads during dispatch, so that map is
    // neither the identity namespace nor the object lifetime authority.
    c.p.objects.iter().find_map(|(id, object)| {
        matches!(object, Object::Thread { tid: target, .. } if u64::from(*target) == tid & !3)
            .then_some(id)
    })
}

fn thread_access(c: &Ctx) -> Result<Access, ApiErr> {
    c.p.thread_access
        .as_ref()
        .copied()
        .map_err(|error| c.unsupported(format!("thread opening rights: {error}")))
}
