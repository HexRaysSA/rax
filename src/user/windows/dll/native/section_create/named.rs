//! Temporary pagefile names share the isolated guest object namespace.
use super::super::access_check::{Capture, capture_section_descriptor};
use super::super::named_object::{self, Checked, Failure, status};
use crate::user::windows::hle::{ApiResult, Ctx, Flow};
use crate::user::windows::nt::status::*;
use crate::user::windows::object_namespace::{Directory, NativeName};
use crate::user::windows::objects::{ObjId, Object};
use crate::user::windows::security::section::{self, Access, AccessError};
use crate::user::windows::security::token::pointer_records::Class;
use std::sync::Arc;

const SE_CREATE_GLOBAL_PRIVILEGE: u64 = 30;
pub(super) const OBJECT_NAME_EXISTS: u32 = 0x4000_0000;

pub(super) fn existing(c: &Ctx, name: &NativeName) -> Checked<Option<ObjId>> {
    let Some(id) = c.p.objects.by_native_name(name) else {
        return Ok(None);
    };
    if !matches!(c.p.objects.obj(id), Some(Object::Mapping { .. })) {
        return status(STATUS_OBJECT_TYPE_MISMATCH);
    }
    Ok(Some(id))
}

pub(super) fn capture_security(c: &Ctx, address: u64) -> Checked<Access> {
    let captured = match capture_section_descriptor(c, address)? {
        Capture::Descriptor(descriptor) => descriptor,
        Capture::Status(code) => return status(code),
    };
    let subject = c.p.objects.primary_token_subject().ok_or_else(|| {
        c.unsupported("named section security requires the selected guest subject")
    })?;
    if subject.app_container || !subject.restricted.is_empty() {
        return Err(c
            .unsupported("restricted named section security subject")
            .into());
    }
    let owner = subject
        .token_pointer_records
        .get(Class::Owner)
        .ok_or_else(|| {
            c.unsupported("named section security requires the guest's default owner")
        })?;
    if captured
        .owner
        .as_deref()
        .is_some_and(|supplied| supplied != owner)
    {
        return Err(c.unsupported("nondefault named section owner").into());
    }
    let dacl = captured
        .dacl
        .ok_or_else(|| c.unsupported("named section security requires a classic DACL"))?;
    Access::new(owner.to_vec(), dacl).ok_or_else(|| {
        c.unsupported("unsupported classic named section DACL")
            .into()
    })
}

pub(super) fn open_access(c: &Ctx, id: ObjId, access: u32) -> Checked<u32> {
    // Validate the same access bits for sections with default security. Keep
    // MAXIMUM_ALLOWED in the request when an explicit ACL owns the grant.
    let default = super::grant(c, access)?;
    match c
        .p
        .objects
        .section_open_access(id, section::map_open_access(access))
    {
        Some(Ok(grant)) => Ok(grant),
        Some(Err(AccessError::Status(code))) => status(code),
        Some(Err(AccessError::Unavailable(reason))) => Err(c.unsupported(reason).into()),
        None => Ok(default),
    }
}

pub(super) fn check_global_creation(c: &Ctx, name: &NativeName) -> Checked<()> {
    if !name.is_global() {
        return Ok(());
    }
    let session = c.p.objects.primary_token_session_id().ok_or_else(|| {
        c.unsupported("NT global pagefile section requires the selected token session")
    })?;
    if session == 0 {
        return Ok(());
    }
    let subject = c.p.objects.primary_token_subject().ok_or_else(|| {
        c.unsupported("NT global pagefile section requires captured token privileges")
    })?;
    if subject.privilege(SE_CREATE_GLOBAL_PRIVILEGE) {
        Ok(())
    } else {
        status(STATUS_PRIVILEGE_NOT_HELD)
    }
}

pub(in super::super) fn open(
    c: &mut Ctx,
    root: Option<Arc<Directory>>,
    units: &[u16],
    flags: u32,
    access: u32,
) -> Checked<Option<u32>> {
    // The installed section resolver owns paths outside the guest-created
    // namespace. Preserve its errors and access checks if no guest name exists.
    let Ok(name) = c.p.object_namespace.named(root, units, flags) else {
        return Ok(None);
    };
    let Some(id) = existing(c, &name)? else {
        return Ok(None);
    };
    if flags & 0x120 != 0 {
        return status(STATUS_INVALID_PARAMETER);
    }
    let grant = open_access(c, id, access)?;
    c.p.objects
        .open_access(id, flags & 2 != 0, grant)
        .map(Some)
        .ok_or(Failure::Status(STATUS_INSUFFICIENT_RESOURCES))
}

pub(super) fn publish(
    c: &mut Ctx,
    out: u64,
    inherit: bool,
    grant: u32,
    id: ObjId,
    already_existed: bool,
) -> ApiResult {
    let Some(handle) = c.p.objects.open_access(id, inherit, grant) else {
        if !already_existed {
            c.p.objects.release(id);
        }
        return Flow::ret(STATUS_INSUFFICIENT_RESOURCES.into());
    };
    if let Err(fault) = c.write_ptr(out, u64::from(handle)) {
        let _ = c.p.objects.close(u64::from(handle));
        return Err(fault.into());
    }
    Flow::ret(
        if already_existed {
            OBJECT_NAME_EXISTS
        } else {
            STATUS_SUCCESS
        }
        .into(),
    )
}

pub(super) fn api_error(error: Failure) -> ApiResult {
    match error {
        Failure::Status(code) => Ok(named_object::nt_return(code)),
        Failure::Api(error) => Err(error),
    }
}
