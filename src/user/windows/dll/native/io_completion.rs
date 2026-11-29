//! Process-local I/O completion objects, including Win32 packet delivery.
//! Probe order, flags and unsigned concurrency follow the installed build29683
//! captures. Packet operations and runnable-thread accounting are separate APIs.
use super::object_create::{self, Attributes};
use super::query::{guard_result, probe_write};
use crate::host::time::{Duration, Instant};
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiErr, ApiResult, Arg::*, Conv::Stdcall, Ctx, Export, Flow};
use crate::user::windows::memory::Mem;
use crate::user::windows::nt::{error::*, status::*, status_to_error};
use crate::user::windows::objects::{CompletionPacket, ObjId, Object};
use crate::user::windows::sync::Wait;

const KIND: &str = "I/O completion";
const ALL_ACCESS: u32 = 0x1f0003;
const MODIFY_STATE: u32 = 2;

pub(in crate::user::windows::dll) static WIN32_EXPORTS: &[Export] = &[
    Export::func(
        "CreateIoCompletionPort",
        Stdcall,
        &[Ptr, Ptr, Ptr, I32],
        win32_create,
    ),
    Export::func(
        "GetQueuedCompletionStatus",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, I32],
        win32_dequeue,
    ),
    Export::func(
        "PostQueuedCompletionStatus",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr],
        win32_post,
    ),
];

pub(in crate::user::windows::dll) static KERNEL32_FORWARDS: &[Export] = &[
    Export::forward(
        "CreateIoCompletionPort",
        "KERNELBASE.CreateIoCompletionPort",
    ),
    Export::forward(
        "GetQueuedCompletionStatus",
        "KERNELBASE.GetQueuedCompletionStatus",
    ),
    Export::forward(
        "PostQueuedCompletionStatus",
        "KERNELBASE.PostQueuedCompletionStatus",
    ),
];

pub(super) fn create(c: &mut Ctx) -> ApiResult {
    let result = checked(c);
    guard_result(c, result)
}

fn checked(c: &mut Ctx) -> ApiResult {
    let (out, access, address, concurrency) = (c.ptr(0)?, c.u32(1)?, c.ptr(2)?, c.u32(3)?);
    let wow = c.arch() == WinArch::X86;
    if !wow {
        // Native PHANDLE permits byte alignment, but probes its entire width
        // before inspecting OBJECT_ATTRIBUTES. WoW64 converts attributes first.
        probe_write(c, out, c.psize() as usize)?;
    }
    let attrs = match object_create::capture(c, address, KIND)? {
        Ok(attrs) => attrs,
        Err(status) => return Flow::ret(status.into()),
    };
    if wow {
        probe_write(c, out, 4)?;
    }
    let result = construct(c, out, access, concurrency, attrs);
    object_create::wow_failure(c, out, &result)?;
    result
}

fn construct(c: &mut Ctx, out: u64, access: u32, concurrency: u32, attrs: Attributes) -> ApiResult {
    // Unlike an event, a completion port rejects OBJ_PERMANENT (0x10).
    if attrs.flags & !0x1EE2 != 0 {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    object_create::supported_attributes(c, &attrs, KIND)?;
    if attrs.root != 0 {
        return Flow::ret(STATUS_OBJECT_NAME_INVALID.into());
    }
    let grant = object_create::desired_access(c, access, KIND)?;
    object_create::publish(c, out, attrs.flags & 2 != 0, grant, port(concurrency))
}

fn port(concurrency: u32) -> Object {
    Object::CompletionPort {
        queue: Default::default(),
        // The guest has one processor. Preserve every explicit nonzero ULONG.
        concurrency: concurrency.max(1),
    }
}

fn win32_create(c: &mut Ctx) -> ApiResult {
    let (file, existing, concurrency) = (c.ptr(0)?, c.ptr(1)?, c.u32(3)?);
    if file != c.arch().ptr(u64::MAX) {
        return match c.p.objects.get(file) {
            None => c.fail(ERROR_INVALID_HANDLE, 0),
            Some(Object::File(file)) if !file.overlapped => c.fail(ERROR_INVALID_PARAMETER, 0),
            Some(_) => c.fail(ERROR_NOT_SUPPORTED, 0),
        };
    }
    if existing != 0 {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    let Some(id) = c.p.objects.try_create(port(concurrency)) else {
        return c.fail(ERROR_NO_SYSTEM_RESOURCES, 0);
    };
    if let Some(handle) = c.p.objects.open_access(id, false, ALL_ACCESS) {
        Flow::ret(handle.into())
    } else {
        c.p.objects.release(id);
        c.fail(ERROR_NO_SYSTEM_RESOURCES, 0)
    }
}

fn win32_post(c: &mut Ctx) -> ApiResult {
    let (handle, count, key, apc) = (c.ptr(0)?, c.u32(1)?, c.ptr(2)?, c.ptr(3)?);
    let object = match checked_port(c, handle) {
        Ok(object) => object,
        Err(error) => return c.fail(error, 0),
    };
    let Some(Object::CompletionPort { queue, .. }) = c.p.objects.obj_mut(object) else {
        return Err(ApiErr::Internal(
            "completion port disappeared during post".into(),
        ));
    };
    if queue.try_reserve(1).is_err() {
        return c.fail(ERROR_NO_SYSTEM_RESOURCES, 0);
    }
    queue.push_back(CompletionPacket::new(
        key,
        apc,
        STATUS_SUCCESS,
        count.into(),
    ));
    Flow::bool(true)
}

fn checked_port(c: &Ctx, handle: u64) -> Result<ObjId, u32> {
    let Some(object) = c.p.objects.id(handle) else {
        return Err(ERROR_INVALID_HANDLE);
    };
    if !matches!(c.p.objects.obj(object), Some(Object::CompletionPort { .. })) {
        return Err(ERROR_INVALID_HANDLE);
    }
    if c.p.objects.access(handle).unwrap_or(0) & MODIFY_STATE == 0 {
        return Err(ERROR_ACCESS_DENIED);
    }
    Ok(object)
}

fn win32_dequeue(c: &mut Ctx) -> ApiResult {
    let handle = c.ptr(0)?;
    let outputs = CompletionOutputs {
        bytes: c.ptr(1)?,
        key: c.ptr(2)?,
        overlapped: c.ptr(3)?,
    };
    let timeout = c.u32(4)?;
    let object = match checked_port(c, handle) {
        Ok(object) => object,
        Err(error) => return outputs.fail(c, error),
    };
    if let Some(result) = outputs.take(c, object) {
        return result;
    }
    if timeout == 0 {
        return outputs.fail(c, WAIT_TIMEOUT);
    }
    let deadline = if timeout == u32::MAX {
        None
    } else {
        let Some(deadline) = Instant::now().checked_add(Duration::from_millis(timeout.into()))
        else {
            return outputs.fail(c, ERROR_NOT_SUPPORTED);
        };
        Some(deadline)
    };
    Flow::block(
        Wait::CompletionPort {
            handle,
            object,
            deadline,
        },
        move |c, status| {
            if status == 0 {
                outputs
                    .take(c, object)
                    .ok_or_else(|| ApiErr::Internal("ready completion port is empty".into()))?
            } else {
                outputs.fail(c, status_to_error(status as u32))
            }
        },
    )
}

struct CompletionOutputs {
    bytes: u64,
    key: u64,
    overlapped: u64,
}

impl CompletionOutputs {
    fn fail(&self, c: &mut Ctx, error: u32) -> ApiResult {
        c.write_ptr(self.overlapped, 0)?;
        c.fail(error, 0)
    }

    fn take(&self, c: &mut Ctx, object: ObjId) -> Option<ApiResult> {
        let Some(Object::CompletionPort { queue, .. }) = c.p.objects.obj(object) else {
            return None;
        };
        let packet = *queue.front()?;
        Some(self.publish(c, object, packet))
    }

    fn publish(&self, c: &mut Ctx, object: ObjId, packet: CompletionPacket) -> ApiResult {
        probe_write(c, self.key, c.psize() as usize)?;
        probe_write(c, self.overlapped, c.psize() as usize)?;
        probe_write(c, self.bytes, 4)?;
        c.write_ptr(self.key, packet.key)?;
        c.write_ptr(self.overlapped, packet.apc)?;
        c.mem().w32(self.bytes, packet.information as u32)?;
        // No guest thread can remove the inspected packet during publication.
        let _ = c.p.objects.dequeue_completion(object);
        if (packet.status as i32) < 0 {
            c.fail(status_to_error(packet.status), 0)
        } else {
            Flow::bool(true)
        }
    }
}
