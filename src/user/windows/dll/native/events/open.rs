//! Open guest-owned events through the measured NT object-manager contract.
use super::super::named_object::{self, Checked, Failure, attributes, finish_with, status};
use super::super::object_create;
use super::super::query::probe_write;
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiResult, Ctx};
use crate::user::windows::nt::status::*;
use crate::user::windows::objects::{ObjId, Object};
use crate::user::windows::security::AccessError;

const ALL_ACCESS: u32 = 0x001F_0003;
const MAXIMUM_ALLOWED: u32 = 0x0200_0000;
const SYSTEM_SECURITY: u32 = 0x0100_0000;
const ALLOWED_ATTRIBUTES: u32 = 0x1ED2;

pub(in super::super) fn open(c: &mut Ctx) -> ApiResult {
    let result = open_checked(c);
    finish_with(c, result, c.arch() == WinArch::X86)
}

fn open_checked(c: &mut Ctx) -> Checked<u32> {
    let (output, desired, address) = (c.ptr(0)?, c.u32(1)?, c.ptr(2)?);
    let wow = c.arch() == WinArch::X86;
    if !wow {
        probe_write(c, output, c.psize() as usize)?;
    }
    let (captured, pending_name) = attributes::capture_event_open(c, address, wow)?;
    if wow {
        probe_write(c, output, 4)?;
    }
    let result = open_object(c, desired, captured, pending_name);
    let (code, handle) = match result {
        Ok(handle) => (STATUS_SUCCESS, Some(handle)),
        Err(Failure::Status(code)) => (code, None),
        Err(error) => return Err(error),
    };
    // The compatibility thunk copies a zero native HANDLE on kernel errors.
    // Attribute-conversion faults and unsupported policy never reach this copy.
    if handle.is_some() || wow {
        if let Err(fault) = c.write_ptr(output, handle.map_or(0, u64::from)) {
            if let Some(handle) = handle {
                let _ = c.p.objects.close(u64::from(handle));
            }
            return Err(fault.into());
        }
    }
    Ok(code)
}

fn open_object(
    c: &mut Ctx,
    desired: u32,
    attrs: Option<attributes::Attributes>,
    pending_name: Option<u32>,
) -> Checked<u32> {
    let attrs = attrs.ok_or(Failure::Status(STATUS_INVALID_PARAMETER))?;
    if attrs.flags & !0x1EF2 != 0 {
        return status(STATUS_INVALID_PARAMETER);
    }
    if let Some(code) = pending_name {
        return status(code);
    }
    if attrs.flags & !ALLOWED_ATTRIBUTES != 0 {
        return status(STATUS_INVALID_PARAMETER);
    }
    attributes::supported(c, &attrs, "event")?;
    if attrs.root == 0
        && let Some(name) = attrs.name.as_deref()
        && let Some(result) =
            c.p.object_namespace
                .lsa_authentication_name(name, attrs.flags)
    {
        result.map_err(Failure::Status)?;
        if attrs.flags & !0x42 != 0 {
            return Err(c
                .unsupported("unselected LSA authentication event open flags")
                .into());
        }
        return match desired {
            0x0010_0000 => {
                c.p.objects
                    .open_lsa_authentication_event(attrs.flags & 2 != 0)
                    .ok_or(Failure::Status(STATUS_INSUFFICIENT_RESOURCES))
            }
            0 | 2 => status(STATUS_ACCESS_DENIED),
            _ => Err(c
                .unsupported("unselected LSA authentication event access mask")
                .into()),
        };
    }
    let Some(name) = named_object::event_name(c, &attrs)? else {
        return status(STATUS_OBJECT_PATH_SYNTAX_BAD);
    };
    let inherit = attrs.flags & 2 != 0;
    if let Some(condition) = name.memory_notification() {
        let grant = event_access(c, desired)?;
        let limit = c.p.vm.commit_limit();
        return c
            .p
            .objects
            .open_memory_notification(
                condition,
                limit.saturating_sub(c.p.vm.committed_bytes()),
                limit,
                inherit,
                grant,
            )
            .ok_or(Failure::Status(STATUS_INSUFFICIENT_RESOURCES));
    }
    let id =
        c.p.objects
            .by_native_name(&name)
            .ok_or(Failure::Status(STATUS_OBJECT_NAME_NOT_FOUND))?;
    if !matches!(c.p.objects.obj(id), Some(Object::Event { .. })) {
        return status(STATUS_OBJECT_TYPE_MISMATCH);
    }
    let grant = existing_access(c, id, desired)?;
    c.p.objects
        .open_access(id, inherit, grant)
        .ok_or(Failure::Status(STATUS_INSUFFICIENT_RESOURCES))
}

pub(super) fn existing_access(c: &Ctx, id: ObjId, desired: u32) -> Checked<u32> {
    let default = event_access(c, desired)?;
    match c.p.objects.event_open_access(id, desired) {
        Some(Ok(grant)) => Ok(grant),
        Some(Err(AccessError::Status(code))) => status(code),
        Some(Err(AccessError::Unavailable(reason))) => Err(c.unsupported(reason).into()),
        None => Ok(default),
    }
}

fn event_access(c: &Ctx, desired: u32) -> Checked<u32> {
    let requested = desired & 0x0FFF_FFFF;
    // Object-manager illegal bits precede privilege checks. Other unsupported
    // object-specific bits are denied rather than silently removed by mapping.
    if requested & !0x031F_FFFF != 0 {
        return status(STATUS_ACCESS_DENIED);
    }
    let grant = object_create::desired_access(c, desired, "event")?;
    if requested & !(ALL_ACCESS | MAXIMUM_ALLOWED | SYSTEM_SECURITY) != 0 || grant == 0 {
        return status(STATUS_ACCESS_DENIED);
    }
    Ok(grant)
}
