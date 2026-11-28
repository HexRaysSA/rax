//! NT timeout capture precedes handle/access checks and dispatcher acquisition.
use super::query::guard_result;
use crate::user::windows::hle::{ApiErr, ApiResult, Ctx, Flow};
use crate::user::windows::memory::{Mem, MemFault};
use crate::user::windows::nt::status::*;
use crate::user::windows::objects::ObjId;
use crate::user::windows::sync::{self, NativeDeadline, Wait, WaitTargetError};
use std::collections::HashSet;

pub(super) fn single(c: &mut Ctx) -> ApiResult {
    let result = single_checked(c);
    wait_result(c, result)
}

pub(super) fn multiple(c: &mut Ctx) -> ApiResult {
    let result = multiple_checked(c);
    wait_result(c, result)
}

fn wait_result(c: &mut Ctx, result: ApiResult) -> ApiResult {
    match guard_result(c, result) {
        Err(ApiErr::Fault(_)) => Flow::ret(STATUS_ACCESS_VIOLATION.into()),
        result => result,
    }
}

fn capture_timeout(c: &Ctx, timeout: u64) -> Result<Option<i64>, MemFault> {
    // Unaligned LARGE_INTEGER pointers are accepted; reads may consume a guard.
    if timeout == 0 {
        Ok(None)
    } else {
        c.mem().u64(timeout).map(|bits| Some(bits as i64))
    }
}

fn single_checked(c: &mut Ctx) -> ApiResult {
    let (handle, alertable, timeout) = (c.ptr(0)?, c.u32(1)? as u8 != 0, c.ptr(2)?);
    let ticks = capture_timeout(c, timeout)?;
    let id = match sync::wait_object(c.p, c.t, handle) {
        Ok(id) => id,
        Err(error) => return target_error(c, error),
    };
    wait(c, vec![id], false, alertable, ticks)
}

fn multiple_checked(c: &mut Ctx) -> ApiResult {
    let count = c.u32(0)?;
    if !(1..=64).contains(&count) {
        return Flow::ret(STATUS_INVALID_PARAMETER_1.into());
    }
    let all = match c.u32(2)? {
        0 => true,
        1 => false,
        _ => return Flow::ret(STATUS_INVALID_PARAMETER_3.into()),
    };
    let (array, alertable, timeout) = (c.ptr(1)?, c.u32(3)? as u8 != 0, c.ptr(4)?);
    let ticks = capture_timeout(c, timeout)?;
    let width = c.psize() as usize;
    let bytes = c.mem().bytes(array, count as usize * width)?;
    let mut objects = Vec::with_capacity(count as usize);
    for word in bytes.chunks_exact(width) {
        let handle = if width == 4 {
            u64::from(u32::from_le_bytes(word.try_into().unwrap()))
        } else {
            u64::from_le_bytes(word.try_into().unwrap())
        };
        // The multi-object NT service requires object-table handles.
        match sync::wait_handle(c.p, handle) {
            Ok(id) => objects.push(id),
            Err(error) => return target_error(c, error),
        }
    }
    // Wait-all rejects aliases of the same dispatcher object. Wait-any keeps
    // them in the input order so the first signaled index can be returned.
    if all && objects.iter().copied().collect::<HashSet<_>>().len() != objects.len() {
        return Flow::ret(STATUS_INVALID_PARAMETER_MIX.into());
    }
    wait(c, objects, all, alertable, ticks)
}

fn target_error(c: &Ctx, error: WaitTargetError) -> ApiResult {
    match error {
        WaitTargetError::InvalidHandle => Flow::ret(STATUS_INVALID_HANDLE.into()),
        WaitTargetError::AccessDenied => Flow::ret(STATUS_ACCESS_DENIED.into()),
        WaitTargetError::Unsupported => {
            Err(c.unsupported("native wait object outside the modeled dispatcher profile"))
        }
    }
}

fn wait(
    c: &mut Ctx,
    objects: Vec<ObjId>,
    all: bool,
    alertable: bool,
    ticks: Option<i64>,
) -> ApiResult {
    let apc = alertable && !c.t.apcs.is_empty();
    if !apc {
        if let Some(status) = sync::try_objects(c.p, c.t.tid, &objects, all)? {
            return Flow::ret(status);
        }
        if ticks == Some(0) {
            return Flow::ret(STATUS_TIMEOUT.into());
        }
    }
    let deadline = ticks
        .map(NativeDeadline::new)
        .transpose()
        .map_err(|error| ApiErr::Internal(format!("native wait clock: {error}")))?;
    if !apc {
        if let Some(deadline) = &deadline {
            if deadline.expired()? {
                return Flow::ret(STATUS_TIMEOUT.into());
            }
        }
    }
    Flow::block(
        Wait::NativeObjects {
            objs: objects,
            all,
            deadline,
            alertable,
        },
        |_, status| Flow::ret(status),
    )
}
