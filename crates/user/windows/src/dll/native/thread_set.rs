//! Measured ThreadSchedulerSharedDataSlot (57), native24 B / WoW64 12 B.
//! ThreadBasePriority (3) and ThreadHideFromDebugger (17) follow the Wine
//! conformance test
//! `docs/specifications/windows/native-processor-features/wine-info.c`.
//! ThreadNameInformation (38) has the PHNT layout and no reference test.
use super::query::{guard_result, probe_write};
use crate::arch::WinArch;
use crate::hle::{ApiResult, Ctx, Flow};
use crate::memory::Mem;
use crate::nt::status::*;
use crate::objects::{ObjId, Object};
use crate::process::thread::ThreadState;

pub(super) fn information(c: &mut Ctx) -> ApiResult {
    let result = checked(c);
    guard_result(c, result)
}
fn checked(c: &mut Ctx) -> ApiResult {
    let (handle, class, input, length) = (c.ptr(0)?, c.u32(1)?, c.ptr(2)?, c.u32(3)?);
    if class == 3 && c.arch() != WinArch::X86 {
        return base_priority(c, handle, input, length);
    }
    if class == 38 && c.arch() != WinArch::X86 {
        return name(c, handle, input, length);
    }
    if class == 17 {
        return hide(c, handle, length);
    }
    if class != 57 {
        return Err(c.unsupported(format!("NtSetInformationThread class {class}")));
    }
    let wow = c.arch() == WinArch::X86;
    let size = if wow { 12 } else { 24 };
    if !wow && length != 0 {
        if input % 4 != 0 {
            return Flow::ret(STATUS_DATATYPE_MISALIGNMENT.into());
        }
        if input
            .checked_add(u64::from(length))
            .is_none_or(|end| end > c.p.vm.high())
        {
            return Flow::ret(STATUS_ACCESS_VIOLATION.into());
        }
        probe_write(c, input, length as usize)?;
    }
    if length != size {
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    let mut data = [0; 24];
    c.mem().rd(input, &mut data[..size as usize])?;
    let action = u32::from_le_bytes(data[..4].try_into().unwrap());
    let offset = if wow { 4 } else { 8 };
    let n = c.psize() as usize;
    let mut raw = [0; 8];
    raw[..n].copy_from_slice(&data[offset..offset + n]);
    let owner = u64::from_le_bytes(raw);
    let status = apply(c, handle, action, owner, &mut data, offset + n)?;
    if wow {
        // The wrapper copies all 12 converted bytes even on a kernel status
        // failure. A fault can override the status after assignment/release.
        c.mem().wr(input, &data[..12])?;
    } else if status == STATUS_SUCCESS && action == 0 {
        c.mem().wr(input + 16, &data[16..24])?;
    }
    Flow::ret(status.into())
}
/// The record is a UNICODE_STRING.
fn name(c: &mut Ctx, handle: u64, input: u64, length: u32) -> ApiResult {
    if length != 16 {
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    if input % 4 != 0 {
        return Flow::ret(STATUS_DATATYPE_MISALIGNMENT.into());
    }
    let bytes = c.mem().u16(input)?;
    if bytes % 2 != 0 {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    let mut text = vec![0; bytes.into()];
    let buffer = c.mem().u64(input + 8)?;
    c.mem().rd(buffer, &mut text)?;
    let id = match target(c, handle, 0x420) {
        Ok(id) => id,
        Err(status) => return Flow::ret(status.into()),
    };
    if !c.p.objects.set_thread_name(id, text) {
        return Err(c.unsupported("name of an external thread"));
    }
    Flow::ret(STATUS_SUCCESS.into())
}
/// The increment that `SetThreadPriority` passes on, with the same values. The
/// real-time values need a priority class that the guest process cannot have.
fn base_priority(c: &mut Ctx, handle: u64, input: u64, length: u32) -> ApiResult {
    if length != 4 {
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    if input % 4 != 0 {
        return Flow::ret(STATUS_DATATYPE_MISALIGNMENT.into());
    }
    let priority = c.mem().u32(input)? as i32;
    if !matches!(priority, -15 | -2..=2 | 15) {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    let id = match target(c, handle, 0x20) {
        Ok(id) => id,
        Err(status) => return Flow::ret(status.into()),
    };
    let thread = if id == c.t.obj {
        Some(&mut *c.t)
    } else {
        c.p.threads.values_mut().find(|thread| thread.obj == id)
    };
    match thread {
        Some(thread) if !matches!(thread.state, ThreadState::Exited(_)) => {
            thread.relative_priority = priority;
            Flow::ret(STATUS_SUCCESS.into())
        }
        _ => Err(c.unsupported("base priority of an ended or external thread")),
    }
}
/// The class has no input record. The guest has no debugger to hide from, so
/// the flag is only what `NtQueryInformationThread` reports.
fn hide(c: &mut Ctx, handle: u64, length: u32) -> ApiResult {
    if length != 0 {
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    let id = match target(c, handle, 0x20) {
        Ok(id) => id,
        Err(status) => return Flow::ret(status.into()),
    };
    if !c.p.objects.hide_thread(id) {
        return Err(c.unsupported("thread hidden state belongs to an external process"));
    }
    Flow::ret(STATUS_SUCCESS.into())
}
/// The thread of a handle that has one of the rights in `allowed`:
/// THREAD_SET_INFORMATION (0x20), THREAD_SET_LIMITED_INFORMATION (0x400).
fn target(c: &Ctx, handle: u64, allowed: u32) -> Result<ObjId, u32> {
    if handle == c.arch().ptr(u64::MAX - 1) {
        return Ok(c.t.obj);
    }
    if handle == c.arch().ptr(u64::MAX) {
        return Err(STATUS_OBJECT_TYPE_MISMATCH);
    }
    let id = c.p.objects.id(handle).ok_or(STATUS_INVALID_HANDLE)?;
    if !matches!(c.p.objects.obj(id), Some(Object::Thread { .. })) {
        return Err(STATUS_OBJECT_TYPE_MISMATCH);
    }
    if c.p.objects.access(handle).unwrap_or(0) & allowed == 0 {
        return Err(STATUS_ACCESS_DENIED);
    }
    Ok(id)
}
fn apply(
    c: &mut Ctx,
    handle: u64,
    action: u32,
    owner: u64,
    data: &mut [u8; 24],
    slot_at: usize,
) -> Result<u32, crate::hle::ApiErr> {
    let tid = if handle == c.arch().ptr(u64::MAX - 1) {
        c.t.tid
    } else if handle == c.arch().ptr(u64::MAX) {
        return Ok(STATUS_OBJECT_TYPE_MISMATCH);
    } else {
        match c.p.objects.get(handle) {
            None => return Ok(STATUS_INVALID_HANDLE),
            Some(Object::Thread { tid, .. }) => {
                if c.p.objects.access(handle).unwrap_or(0) & 0x20 == 0 {
                    return Ok(STATUS_ACCESS_DENIED);
                }
                *tid
            }
            Some(_) => return Ok(STATUS_OBJECT_TYPE_MISMATCH),
        }
    };
    if action > 1 {
        return Ok(STATUS_NOT_SUPPORTED);
    }
    if action == 1 {
        if tid != c.t.tid {
            return Ok(STATUS_NOT_SUPPORTED);
        }
        c.p.objects.free_scheduler_slot(tid);
        return Ok(STATUS_SUCCESS);
    }
    if c.arch() != WinArch::X86 && matches!(owner, u64::MAX | 0xfffffffffffffffe) {
        return Ok(STATUS_OBJECT_TYPE_MISMATCH);
    }
    let Some(id) = c.p.objects.id(owner) else {
        return Ok(STATUS_INVALID_HANDLE);
    };
    match c.p.objects.obj(id) {
        Some(Object::SchedulerSharedData { pid, .. }) => {
            if c.p.objects.access(owner).unwrap_or(0) & 1 == 0 {
                return Ok(STATUS_ACCESS_DENIED);
            }
            if *pid != c.p.pid {
                return Err(c.unsupported("scheduler slot owner in another process"));
            }
        }
        Some(_) => return Ok(STATUS_OBJECT_TYPE_MISMATCH),
        None => return Ok(STATUS_INVALID_HANDLE),
    }
    if tid != c.t.tid {
        return Ok(STATUS_NOT_SUPPORTED);
    }
    match c.p.objects.assign_scheduler_slot(&mut c.p.vm, id, tid) {
        Ok(slot) => {
            let n = c.psize() as usize;
            data[slot_at..slot_at + n].copy_from_slice(&slot.to_le_bytes()[..n]);
            Ok(STATUS_SUCCESS)
        }
        Err(status) => Ok(status),
    }
}
