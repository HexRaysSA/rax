//! Build29683 process services; no guest request reaches host NT.
use super::query::{probe_write, write_guard_result};
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiErr, ApiResult, Ctx, Flow};
use crate::user::windows::memory::Mem;
use crate::user::windows::nt::status::*;
use crate::user::windows::objects::Object;

mod dynamic_table;
mod execute_flags;

pub(super) const PROCESS_FAULT_INFORMATION: u32 = 63;

pub(super) fn information(c: &mut Ctx) -> ApiResult {
    let result = checked(c);
    write_guard_result(c, result)
}

fn checked(c: &mut Ctx) -> ApiResult {
    let (process, class, output, length) = (c.ptr(0)?, c.u32(1)?, c.ptr(2)?, c.u32(3)?);
    if class == 12 {
        return super::process_query::error_mode::set(c, process, output, length);
    }
    if class == 34 {
        return execute_flags::information(c, process, output, length);
    }
    if class == 53 {
        return dynamic_table::information(c, process, output, length);
    }
    if class == 49 {
        return super::process_console::set(c, process, output, length);
    }
    if class == 35 {
        return super::process_tls::information(c, process, output, length);
    }
    if class == PROCESS_FAULT_INFORMATION {
        return fault_information(c, process, output, length);
    }
    if class == super::process_handle_close::CLASS {
        return super::process_handle_close::set(c, process, output, length);
    }
    if class != 112 {
        return Err(c.unsupported(format!("NtSetInformationProcess class {class}")));
    }
    let wow = c.arch() == WinArch::X86;
    if !wow && length != 0 && output % 4 != 0 {
        return Flow::ret(STATUS_DATATYPE_MISALIGNMENT.into());
    }
    if !wow
        && length != 0
        && output
            .checked_add(u64::from(length))
            .is_none_or(|end| end > c.p.vm.high())
    {
        return Flow::ret(STATUS_ACCESS_VIOLATION.into());
    }
    if u64::from(length) != c.psize() {
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    let status = process_status(c, process)?;
    if status != STATUS_SUCCESS {
        return Flow::ret(status.into());
    }
    if !wow {
        probe_write(c, output, 8)?;
    }
    // The native operation is output-only. Caller contents never influence
    // the owner, fixed grant1 or noninheritable handle flags.
    let Some(id) = c.p.objects.try_create(Object::SchedulerSharedData {
        pid: c.p.pid,
        data: Default::default(),
    }) else {
        return Flow::ret(STATUS_INSUFFICIENT_RESOURCES.into());
    };
    let Some(handle) = c.p.objects.open_access(id, false, 1) else {
        c.p.objects.release(id);
        return Flow::ret(STATUS_INSUFFICIENT_RESOURCES.into());
    };
    if let Err(fault) = c.write_ptr(output, handle.into()) {
        // WoW64's successful kernel birth precedes its caller copy. A copy
        // fault leaves the unreturned handle live, as captured by exact handle
        // inventories. Native64 has already probed its stable destination.
        if !wow {
            let _ = c.p.objects.close(handle.into());
        }
        return Err(fault.into());
    }
    Flow::ret(STATUS_SUCCESS.into())
}

fn fault_information(c: &mut Ctx, handle: u64, input: u64, length: u32) -> ApiResult {
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    if length != 0 {
        if input % 4 != 0 {
            return Flow::ret(STATUS_DATATYPE_MISALIGNMENT.into());
        }
        if c.arch() != WinArch::X86
            && input
                .checked_add(u64::from(length))
                .is_none_or(|end| end > c.p.vm.high())
        {
            return Flow::ret(STATUS_ACCESS_VIOLATION.into());
        }
    }
    if length != 8 {
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    let status = super::process_query::current_process_status(
        c,
        handle,
        PROCESS_SET_INFORMATION,
        "ProcessFaultInformation",
    )?;
    if status != STATUS_SUCCESS {
        return Flow::ret(status.into());
    }
    // The mandatory copy includes the reserved ULONG. Its contents do not
    // select a fault operation, but the caller must be able to read it.
    let mut record = [0; 8];
    c.mem().rd(input, &mut record)?;
    let flags = u32::from_le_bytes(record[..4].try_into().unwrap());
    c.p.seh.record_process_fault(flags);
    Flow::ret(STATUS_SUCCESS.into())
}

fn process_status(c: &Ctx, handle: u64) -> Result<u32, ApiErr> {
    if handle == c.arch().ptr(u64::MAX) {
        return Ok(STATUS_SUCCESS);
    }
    if handle == c.arch().ptr(u64::MAX - 1) {
        return Ok(STATUS_OBJECT_TYPE_MISMATCH);
    }
    match c.p.objects.get(handle) {
        None => Ok(STATUS_INVALID_HANDLE),
        Some(Object::Process { pid, .. }) => {
            if c.p.objects.access(handle).unwrap_or(0) & 0x200 == 0 {
                Ok(STATUS_ACCESS_DENIED)
            } else if *pid != c.p.pid {
                Err(c.unsupported("scheduler shared data for another process"))
            } else {
                Ok(STATUS_SUCCESS)
            }
        }
        Some(_) => Ok(STATUS_OBJECT_TYPE_MISMATCH),
    }
}
