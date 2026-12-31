//! ProcessDebugObjectHandle (30) and ProcessDebugFlags (31) for a guest without
//! a debugger, which is the only profile this personality has.
//!
//! No debug object gives a null handle and `STATUS_PORT_NOT_SET`, and the flags
//! word is the inverse of `NoDebugInherit`, so it is 1. Unlike class 7 these
//! classes have no native capture. Results and the order of the length, handle
//! and output checks follow the Wine conformance test
//! `docs/specifications/windows/native-processor-features/wine-info.c`. WoW64
//! converts the handle through its own path and stays unsupported.

use super::super::query::{probe_write, return_length, write_guard_result};
use super::{PROCESS_QUERY_INFORMATION, current_process_status};
use crate::hle::{ApiResult, Ctx, Flow};
use crate::memory::Mem;
use crate::nt::status::{STATUS_INFO_LENGTH_MISMATCH, STATUS_PORT_NOT_SET, STATUS_SUCCESS};

pub(super) const HANDLE_CLASS: u32 = 30;
pub(super) const FLAGS_CLASS: u32 = 31;

pub(super) fn query(
    c: &mut Ctx,
    class: u32,
    handle: u64,
    output: u64,
    length: u32,
    returned: u64,
) -> ApiResult {
    let result = checked(c, class, handle, output, length, returned);
    write_guard_result(c, result)
}

fn checked(
    c: &mut Ctx,
    class: u32,
    handle: u64,
    output: u64,
    length: u32,
    returned: u64,
) -> ApiResult {
    let (required, status) = if class == HANDLE_CLASS {
        (c.psize() as u32, STATUS_PORT_NOT_SET)
    } else {
        (4, STATUS_SUCCESS)
    };
    if length != required {
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    let target = current_process_status(
        c,
        handle,
        PROCESS_QUERY_INFORMATION,
        "process debug object query",
    )?;
    if target != STATUS_SUCCESS {
        return Flow::ret(target.into());
    }
    probe_write(c, output, required as usize)?;
    if class == HANDLE_CLASS {
        c.write_ptr(output, 0)?;
    } else {
        c.mem().w32(output, 1)?;
    }
    return_length(c, returned, required)?;
    Flow::ret(status.into())
}
