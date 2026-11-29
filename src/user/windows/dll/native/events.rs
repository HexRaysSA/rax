//! Native events use the same reference-counted objects as Win32 waits.
//! Kernel probe order and WoW64 conversion follow the recorded build29683
//! profile in docs/specifications/windows/native-events, not a host NT call.
mod named;
mod open;
pub(super) use open::open;

use super::object_create::{self, Attributes};
use super::query::{guard_result, probe_destinations, probe_write, return_length};
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiErr, ApiResult, Ctx, Flow};
use crate::user::windows::memory::Mem;
use crate::user::windows::nt::status::*;
use crate::user::windows::objects::{ObjId, Object};
use crate::user::windows::security::event::{
    DACL_AUTO_INHERIT_REQ, DACL_AUTO_INHERITED, DACL_DEFAULTED, DACL_PRESENT, DACL_PROTECTED,
    DESCRIPTOR_HEADER_SIZE, EventSecurity, HIGH_INTEGRITY_SACL, SACL_PRESENT, SELF_RELATIVE,
    TOKEN_MANDATORY_POLICY,
};

const QUERY_STATE: u32 = 1;
const MODIFY_STATE: u32 = 2;

pub(super) fn create(c: &mut Ctx) -> ApiResult {
    let result = create_checked(c);
    guard_result(c, result)
}
fn create_checked(c: &mut Ctx) -> ApiResult {
    let (out, access, address, kind, initial) =
        (c.ptr(0)?, c.u32(1)?, c.ptr(2)?, c.u32(3)?, c.u32(4)? as u8);
    let wow = c.arch() == WinArch::X86;
    if !wow {
        // PHANDLE accepts byte alignment, and its full guest pointer width is
        // probed before EventType or any attributes are inspected.
        probe_write(c, out, c.psize() as usize)?;
        if kind > 1 {
            return Flow::ret(STATUS_INVALID_PARAMETER.into());
        }
    }
    let attrs = match object_create::capture_fields(c, address)? {
        Ok(attrs) => attrs,
        Err(status) => return Flow::ret(status.into()),
    };
    if attrs.name != 0
        && c.p.object_namespace.is_selected()
        && !(c.p.cfg.gameos_analysis && attrs.root == 0 && c.mem().u16(attrs.name)? == 0)
    {
        return named::create(c, out, access, kind, initial, attrs);
    }
    let security = if wow {
        let security = capture_security(c, &attrs)?;
        probe_write(c, out, 4)?;
        security
    } else if attrs.flags & !0x1EF2 == 0 {
        capture_security(c, &attrs)?
    } else {
        None
    };
    let result = create_object(c, out, access, kind, initial, attrs, security);
    object_create::wow_failure(c, out, &result)?;
    result
}

fn capture_security(c: &Ctx, attrs: &Attributes) -> Result<Option<EventSecurity>, ApiErr> {
    const OBJ_INHERIT: u32 = 2;
    const OBJ_CASE_INSENSITIVE: u32 = 0x40;
    if attrs.security == 0
        || attrs.root != 0
        || attrs.name != 0
        || attrs.qos != 0
        || attrs.flags & !(OBJ_INHERIT | OBJ_CASE_INSENSITIVE) != 0
    {
        object_create::supported_attributes(c, attrs, "event")?;
        return Ok(None);
    }
    capture_descriptor(c, attrs.security, false).map(Some)
}

fn capture_descriptor(c: &Ctx, address: u64, named: bool) -> Result<EventSecurity, ApiErr> {
    const SUPPORTED_CONTROL: u16 = SELF_RELATIVE
        | DACL_PRESENT
        | SACL_PRESENT
        | DACL_DEFAULTED
        | DACL_PROTECTED
        | DACL_AUTO_INHERIT_REQ
        | DACL_AUTO_INHERITED;
    let unsupported = || c.unsupported("NT event security descriptor");
    let end = |start: u64, bytes: u64| {
        start
            .checked_add(bytes - 1)
            .filter(|&last| c.arch().ptr(last) == last)
            .ok_or_else(unsupported)
    };
    end(address, DESCRIPTOR_HEADER_SIZE as u64)?;
    let mut header = [0; DESCRIPTOR_HEADER_SIZE];
    c.mem().rd(address, &mut header)?;
    let control = u16::from_le_bytes([header[2], header[3]]);
    if header[..2] != [1, 0] || control & DACL_PRESENT == 0 || control & !SUPPORTED_CONTROL != 0 {
        return Err(unsupported());
    }
    let (sacl_addr, dacl_addr) = if control & SELF_RELATIVE != 0 {
        if header[4..12] != [0; 8] {
            return Err(unsupported());
        }
        let address_for = |field: &[u8]| {
            let offset = u32::from_le_bytes(field.try_into().unwrap());
            if offset == 0 {
                return Ok(0);
            }
            if offset < DESCRIPTOR_HEADER_SIZE as u32 || offset % 4 != 0 {
                return Err(unsupported());
            }
            address
                .checked_add(u64::from(offset))
                .ok_or_else(unsupported)
        };
        (address_for(&header[12..16])?, address_for(&header[16..20])?)
    } else {
        let width = c.psize();
        end(address, 5 * width)?;
        let owner = address + width;
        if c.read_ptr(owner)? != 0 || c.read_ptr(owner + width)? != 0 {
            return Err(unsupported());
        }
        (
            c.read_ptr(owner + width * 2)?,
            c.read_ptr(owner + width * 3)?,
        )
    };
    let high_integrity = match (control & SACL_PRESENT != 0, sacl_addr) {
        (false, 0) => false,
        (true, pointer) if named && pointer != 0 => {
            end(pointer, HIGH_INTEGRITY_SACL.len() as u64)?;
            let mut actual = [0; HIGH_INTEGRITY_SACL.len()];
            c.mem().rd(pointer, &mut actual)?;
            if actual != HIGH_INTEGRITY_SACL {
                return Err(unsupported());
            }
            true
        }
        _ => return Err(unsupported()),
    };
    let acl = if dacl_addr == 0 {
        None
    } else {
        end(dacl_addr, 8)?;
        let mut bytes = c.mem().bytes(dacl_addr, 8)?;
        let size = usize::from(u16::from_le_bytes([bytes[2], bytes[3]]));
        if size < bytes.len() {
            return Err(unsupported());
        }
        end(dacl_addr, size as u64)?;
        if size > bytes.len() {
            bytes.resize(size, 0);
            c.mem().rd(dacl_addr + 8, &mut bytes[8..])?;
        }
        Some(bytes)
    };
    // The guest has no thread-token attachment service. The installed
    // primary subject owns default owner/group selection for this event.
    let subject =
        c.p.objects
            .primary_token_subject()
            .ok_or_else(unsupported)?;
    EventSecurity::capture(
        &subject,
        acl.as_deref(),
        control & DACL_PROTECTED != 0,
        high_integrity,
    )
    .ok_or_else(unsupported)
}

fn create_object(
    c: &mut Ctx,
    out: u64,
    access: u32,
    kind: u32,
    initial: u8,
    attrs: Attributes,
    security: Option<EventSecurity>,
) -> ApiResult {
    if kind > 1 || attrs.flags & !0x1EF2 != 0 {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    if attrs.root != 0 {
        return Flow::ret(STATUS_OBJECT_NAME_INVALID.into());
    }
    let grant = object_create::desired_access(c, access, "event")?;
    let event = Object::Event {
        manual: kind == 0,
        signaled: i32::from(initial),
    };
    let inherit = attrs.flags & 2 != 0;
    if let Some(security) = security {
        let Some(id) = c.p.objects.try_create(event) else {
            return Flow::ret(STATUS_INSUFFICIENT_RESOURCES.into());
        };
        c.p.objects.set_event_security(id, security);
        object_create::publish_created(c, out, inherit, grant, id)
    } else {
        object_create::publish(c, out, inherit, grant, event)
    }
}

pub(super) fn set(c: &mut Ctx) -> ApiResult {
    state(c, 1)
}
pub(super) fn reset(c: &mut Ctx) -> ApiResult {
    state(c, 0)
}
fn state(c: &mut Ctx, value: i32) -> ApiResult {
    let result = state_checked(c, value);
    guard_result(c, result)
}
pub(super) fn clear(c: &mut Ctx) -> ApiResult {
    let result = (|| {
        let handle = c.ptr(0)?;
        state_for_handle(c, handle, 0, 0)
    })();
    guard_result(c, result)
}
fn state_checked(c: &mut Ctx, value: i32) -> ApiResult {
    let (handle, previous) = (c.ptr(0)?, c.ptr(1)?);
    state_for_handle(c, handle, previous, value)
}
fn state_for_handle(c: &mut Ctx, handle: u64, previous: u64, value: i32) -> ApiResult {
    if previous != 0 {
        probe_write(c, previous, 4)?;
    }
    let id = match event_id(c, handle, MODIFY_STATE) {
        Ok(id) => id,
        Err(status) => return Flow::ret(status.into()),
    };
    let Some(Object::Event { signaled, .. }) = c.p.objects.obj_mut(id) else {
        unreachable!("checked event type")
    };
    let old = *signaled;
    *signaled = value;
    if previous != 0 {
        c.mem().w32(previous, old as u32)?;
    }
    Flow::ret(0)
}

fn event_id(c: &Ctx, handle: u64, access: u32) -> Result<ObjId, u32> {
    // Pseudo process and thread handles are valid objects of another type.
    if handle == c.arch().ptr(u64::MAX) || handle == c.arch().ptr(u64::MAX - 1) {
        return Err(STATUS_OBJECT_TYPE_MISMATCH);
    }
    let id = c.p.objects.id(handle).ok_or(STATUS_INVALID_HANDLE)?;
    if !matches!(c.p.objects.obj(id), Some(Object::Event { .. })) {
        return Err(STATUS_OBJECT_TYPE_MISMATCH);
    }
    if c.p.objects.access(handle).unwrap_or(0) & access == 0 {
        return Err(STATUS_ACCESS_DENIED);
    }
    Ok(id)
}

pub(super) fn query(c: &mut Ctx) -> ApiResult {
    let result = query_checked(c);
    guard_result(c, result)
}

fn query_checked(c: &Ctx) -> ApiResult {
    const EVENT_BASIC_INFORMATION_BYTES: u32 = 8;
    let (handle, class, output, length, returned) =
        (c.ptr(0)?, c.u32(1)?, c.ptr(2)?, c.u32(3)?, c.ptr(4)?);
    if class != 0 {
        return Flow::ret(STATUS_INVALID_INFO_CLASS.into());
    }
    if length != EVENT_BASIC_INFORMATION_BYTES {
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    if let Some(status) = probe_destinations(c, output, length, returned)? {
        return Flow::ret(status.into());
    }
    let id = match event_id(c, handle, QUERY_STATE) {
        Ok(id) => id,
        Err(status) => return Flow::ret(status.into()),
    };
    let Some(Object::Event { manual, signaled }) = c.p.objects.obj(id) else {
        unreachable!("checked event type");
    };
    let mut record = [0; EVENT_BASIC_INFORMATION_BYTES as usize];
    record[..4].copy_from_slice(&u32::from(!*manual).to_le_bytes());
    record[4..].copy_from_slice(&signaled.to_le_bytes());
    c.mem().wr(output, &record)?;
    return_length(c, returned, EVENT_BASIC_INFORMATION_BYTES)?;
    Flow::ret(STATUS_SUCCESS.into())
}
