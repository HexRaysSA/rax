//! Creation and reopening in the installed guest's named object directories.
use super::super::named_object::{self, Checked, Failure, attributes, status};
use super::super::object_create::{self, Attributes};
use super::super::query::probe_write;
use super::{TOKEN_MANDATORY_POLICY, capture_descriptor, open};
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiResult, Ctx, Flow};
use crate::user::windows::nt::status::*;
use crate::user::windows::objects::Object;
use crate::user::windows::security::{AccessError, event::EventSecurity};

const OBJ_INHERIT: u32 = 2;
const OBJ_CASE_INSENSITIVE: u32 = 0x40;
const OBJ_OPENIF: u32 = 0x80;

pub(super) fn create(
    c: &mut Ctx,
    output: u64,
    access: u32,
    kind: u32,
    initial: u8,
    attrs: Attributes,
) -> ApiResult {
    let wow = c.arch() == WinArch::X86;
    let (name, pending) = match attributes::event_name(c, attrs.name, wow) {
        Ok(value) => value,
        Err(Failure::Status(code)) => return Flow::ret(code.into()),
        Err(Failure::Api(error)) => return Err(error),
    };
    if wow {
        probe_write(c, output, 4)?;
    }
    let result = match publish(c, output, access, kind, initial, attrs, (name, pending)) {
        Ok(code) | Err(Failure::Status(code)) => Flow::ret(code.into()),
        Err(Failure::Api(error)) => return Err(error),
    };
    object_create::wow_failure(c, output, &result)?;
    result
}

fn publish(
    c: &mut Ctx,
    output: u64,
    access: u32,
    kind: u32,
    initial: u8,
    attrs: Attributes,
    (units, pending): (Option<Vec<u16>>, Option<u32>),
) -> Checked<u32> {
    if kind > 1 || attrs.flags & !0x1EF2 != 0 {
        return status(STATUS_INVALID_PARAMETER);
    }
    if let Some(code) = pending {
        return status(code);
    }
    if attrs.qos != 0 || attrs.flags & !(OBJ_INHERIT | OBJ_CASE_INSENSITIVE | OBJ_OPENIF) != 0 {
        return Err(c.unsupported("NT named event object attributes").into());
    }
    let Some(name) =
        named_object::resolve_name(c, attrs.root, units.as_deref(), attrs.flags, false, "event")?
    else {
        return status(STATUS_OBJECT_NAME_INVALID);
    };
    let inherit = attrs.flags & OBJ_INHERIT != 0;
    let (id, grant, existed) = if let Some(id) = c.p.objects.by_native_name(&name) {
        if !matches!(c.p.objects.obj(id), Some(Object::Event { .. })) {
            return status(STATUS_OBJECT_TYPE_MISMATCH);
        }
        if attrs.flags & OBJ_OPENIF == 0 {
            return status(STATUS_OBJECT_NAME_COLLISION);
        }
        (id, open::existing_access(c, id, access)?, true)
    } else {
        let grant = object_create::desired_access(c, access, "event")?;
        let security = if attrs.security != 0 {
            let security = capture_descriptor(c, attrs.security, true)?;
            let subject = c.p.objects.primary_token_subject().ok_or_else(|| {
                c.unsupported(
                    "NT named event creation requires the selected guest security subject",
                )
            })?;
            let policy = c.p.objects.primary_token_scalar(TOKEN_MANDATORY_POLICY);
            match security.allows_creation(&subject, policy) {
                Ok(()) => security,
                Err(AccessError::Status(code)) => return status(code),
                Err(AccessError::Unavailable(reason)) => return Err(c.unsupported(reason).into()),
            }
        } else {
            c.p.objects
                .primary_token_subject()
                .and_then(|subject| EventSecurity::from_default(&subject))
                .ok_or_else(|| c.unsupported("NT named event default security descriptor"))?
        };
        let event = Object::Event {
            manual: kind == 0,
            signaled: i32::from(initial),
        };
        let (id, existed) =
            c.p.objects
                .try_create_native_named(name, event)
                .ok_or(Failure::Status(STATUS_INSUFFICIENT_RESOURCES))?;
        debug_assert!(!existed, "the same turn checked the guest object namespace");
        c.p.objects.set_event_security(id, security);
        (id, grant, false)
    };
    let Some(handle) = c.p.objects.open_access(id, inherit, grant) else {
        if !existed {
            c.p.objects.release(id);
        }
        return status(STATUS_INSUFFICIENT_RESOURCES);
    };
    if let Err(error) = c.write_ptr(output, u64::from(handle)) {
        let _ = c.p.objects.close(u64::from(handle));
        return Err(error.into());
    }
    Ok(if existed {
        STATUS_OBJECT_NAME_EXISTS
    } else {
        STATUS_SUCCESS
    })
}
