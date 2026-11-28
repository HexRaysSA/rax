//! Native object metadata queries resolve guest-owned handles.
//!
//! Class 0 returns the public layout from the Windows SDK. The class 4
//! layout and API declaration are retained with the independent 29704 corpus in `docs/specifications/windows/native-object-handle-flags`.
//! Guest pointers and handles never cross into a host NtQueryObject call.

use super::query::{
    guard_result, probe_destinations, probe_write, return_length, write_guard_result,
};
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiResult, Ctx, Flow};
use crate::user::windows::memory::{Mem, MemFault};
use crate::user::windows::nt::status::{
    STATUS_ACCESS_VIOLATION, STATUS_DATATYPE_MISALIGNMENT, STATUS_INFO_LENGTH_MISMATCH,
    STATUS_INVALID_HANDLE, STATUS_INVALID_INFO_CLASS, STATUS_SUCCESS,
};
use crate::user::windows::objects::{CURRENT_PROCESS, CURRENT_THREAD, Object};

mod file_name;
#[cfg(test)]
pub(crate) use file_name::query_with as object_name_replay;

const OBJECT_BASIC_INFORMATION: u32 = 0;
const OBJECT_BASIC_BYTES: u32 = 56;
const OBJECT_NAME_INFORMATION: u32 = 1;
const OBJECT_HANDLE_FLAG_INFORMATION: u32 = 4;

pub(super) fn query(c: &mut Ctx) -> ApiResult {
    let result = checked(c);
    guard_result(c, result)
}

fn checked(c: &mut Ctx) -> ApiResult {
    let (handle, class, output, length, returned) =
        (c.ptr(0)?, c.u32(1)?, c.ptr(2)?, c.u32(3)?, c.ptr(4)?);
    if class == OBJECT_BASIC_INFORMATION {
        return basic(c, handle, output, length, returned);
    }
    if class == OBJECT_NAME_INFORMATION {
        return file_name::query(c, handle, output, length, returned);
    }
    if class < OBJECT_HANDLE_FLAG_INFORMATION {
        return Err(c.unsupported(format!("NtQueryObject information class {class}")));
    }
    // The measured WoW64 thunk rejects unknown classes without entering the
    // native service or visiting either caller destination.
    if c.arch() == WinArch::X86 && class != OBJECT_HANDLE_FLAG_INFORMATION {
        return Flow::ret(STATUS_INVALID_INFO_CLASS.into());
    }
    // Native class4 accepts byte alignment. Other classes require ULONG
    // alignment, even when the class or handle will subsequently be rejected.
    if length != 0 {
        if class != OBJECT_HANDLE_FLAG_INFORMATION && output % 4 != 0 {
            return Flow::ret(STATUS_DATATYPE_MISALIGNMENT.into());
        }
        probe_write(c, output, length as usize)?;
    }
    if returned != 0 {
        probe_write(c, returned, 4)?;
    }
    let flags = if handle == c.arch().ptr(CURRENT_PROCESS) || handle == c.arch().ptr(CURRENT_THREAD)
    {
        0
    } else if let Some(flags) = c.p.objects.flags(handle) {
        flags
    } else {
        return Flow::ret(STATUS_INVALID_HANDLE.into());
    };
    if class != OBJECT_HANDLE_FLAG_INFORMATION {
        return Flow::ret(STATUS_INVALID_INFO_CLASS.into());
    }
    let status = if length < 2 {
        STATUS_INFO_LENGTH_MISMATCH
    } else {
        c.mem()
            .wr(output, &[(flags & 1) as u8, ((flags >> 1) & 1) as u8])?;
        STATUS_SUCCESS
    };
    // Native output precedes ReturnLength, including aliases into the record.
    // Invalid handles leave both destinations intact; short valid queries
    // leave the record intact and report its required two-byte size.
    return_length(c, returned, 2)?;
    Flow::ret(status.into())
}

fn basic(c: &mut Ctx, handle: u64, output: u64, length: u32, returned: u64) -> ApiResult {
    let wow = c.arch() == WinArch::X86;
    if !wow && let Some(status) = probe_destinations(c, output, length, returned)? {
        return Flow::ret(status.into());
    }
    let status = if wow && output == 0 && length != 0 {
        STATUS_ACCESS_VIOLATION
    } else {
        match basic_body(c, handle, output, length) {
            Ok(status) => status,
            // A fault copying the WoW64 record aborts its length copyback.
            Err(fault) if wow => return write_guard_result(c, Err(fault.into())),
            Err(fault) => return Err(fault.into()),
        }
    };
    if wow {
        // WoW64 copies its zero-initialized local length back on failure too.
        // Failure to store the optional caller length preserves the status.
        let bytes = if status == STATUS_SUCCESS {
            OBJECT_BASIC_BYTES
        } else {
            0
        };
        if let Err(fault) = return_length(c, returned, bytes) {
            let _ = write_guard_result(c, Err(fault.into()));
        }
    } else if status == STATUS_SUCCESS {
        return_length(c, returned, OBJECT_BASIC_BYTES)?;
    }
    Flow::ret(status.into())
}

/// Writes the four public fields of PUBLIC_OBJECT_BASIC_INFORMATION.
/// Counts describe this guest object table and its references.
fn basic_body(c: &Ctx, handle: u64, output: u64, length: u32) -> Result<u32, MemFault> {
    let objects = &c.p.objects;
    let (id, attributes, access) = if handle == c.arch().ptr(CURRENT_THREAD) {
        (Some(c.t.obj), 0, super::object_duplicate::ALL_ACCESS)
    } else if handle == c.arch().ptr(CURRENT_PROCESS) {
        let id = objects.iter().find_map(|(id, object)| {
            matches!(object, Object::Process { pid, .. } if *pid == c.p.pid).then_some(id)
        });
        (id, 0, super::object_duplicate::ALL_ACCESS)
    } else if let (Some(id), Some(flags), Some(access)) = (
        objects.id(handle),
        objects.flags(handle),
        objects.access(handle),
    ) {
        // OBJ_INHERIT and OBJ_PROTECT_CLOSE reverse the Win32 bit positions.
        (Some(id), ((flags & 1) << 1) | ((flags & 2) >> 1), access)
    } else {
        return Ok(STATUS_INVALID_HANDLE);
    };
    let Some(id) = id else {
        return Ok(STATUS_INVALID_HANDLE);
    };
    if length != OBJECT_BASIC_BYTES {
        return Ok(STATUS_INFO_LENGTH_MISMATCH);
    }
    let Some((handle_count, pointer_count)) = objects.object_basic_counts(id) else {
        return Ok(STATUS_INVALID_HANDLE);
    };

    let mut data = [0; OBJECT_BASIC_BYTES as usize];
    for (field, value) in
        data.chunks_exact_mut(4)
            .zip([attributes, access, handle_count, pointer_count])
    {
        field.copy_from_slice(&value.to_le_bytes());
    }
    c.mem().wr(output, &data)?;
    Ok(STATUS_SUCCESS)
}
