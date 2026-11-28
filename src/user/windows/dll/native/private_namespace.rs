//! Private namespace services operate on the guest's own object table.
use super::named_object::{self, Checked, status};
use super::object_create;
use super::query::probe_write;
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiResult, Ctx, Flow};
use crate::user::windows::memory::Mem;
use crate::user::windows::nt::status::*;
use crate::user::windows::object_namespace::private_boundary::{
    self, Boundary, CaptureError, HEADER_BYTES,
};
use crate::user::windows::objects::Object;

pub(super) fn create(c: &mut Ctx) -> ApiResult {
    service(c, false)
}

pub(super) fn open(c: &mut Ctx) -> ApiResult {
    service(c, true)
}

fn service(c: &mut Ctx, opening: bool) -> ApiResult {
    let output = c.ptr(0)?;
    let wow = c.arch() == WinArch::X86;
    let result = checked(c, output, opening);
    let result = named_object::finish_flow(c, result, wow);
    if wow && output != 0 {
        object_create::wow_failure(c, output, &result)?;
    }
    result
}

fn checked(c: &mut Ctx, output: u64, opening: bool) -> Checked<Flow> {
    let desired = c.u32(1)?;
    let attributes = c.ptr(2)?;
    let address = c.ptr(3)?;
    let attrs = match object_create::capture_fields(c, attributes)? {
        Ok(fields) => fields,
        Err(code) => return status(code),
    };
    probe_write(c, output, c.psize() as usize)?;
    if attrs.flags & !0x42 != 0 || attrs.root != 0 || attrs.qos != 0 {
        return Err(c.unsupported("private namespace object attributes").into());
    }
    if !opening && attrs.name != 0 {
        return status(STATUS_OBJECT_NAME_INVALID);
    }

    let boundary = capture_boundary(c, address)?;
    let existing = c.p.objects.private_namespace(&boundary);
    if opening && existing.is_none() {
        return status(STATUS_OBJECT_PATH_NOT_FOUND);
    }
    let subject = c.p.objects.primary_token_subject().ok_or_else(|| {
        c.unsupported("private namespace operation requires the selected guest subject")
    })?;
    match boundary.admits(&subject) {
        Some(true) => {}
        Some(false) => return status(STATUS_ACCESS_DENIED),
        None => return Err(c.unsupported("private namespace boundary subject").into()),
    }

    let inherit = attrs.flags & 2 != 0;
    if let Some(id) = existing {
        if !opening {
            return status(STATUS_OBJECT_NAME_COLLISION);
        }
        let Some(Object::Directory(directory)) = c.p.objects.obj(id) else {
            unreachable!("private namespace identity refers to its own directory")
        };
        use crate::user::windows::security::AccessError;
        let grant = match directory.grant_private(&subject, desired) {
            Ok(grant) => grant,
            Err(AccessError::Status(code)) => {
                c.write_ptr(output, 0)?;
                return status(code);
            }
            Err(AccessError::Unavailable(reason)) => return Err(c.unsupported(reason).into()),
        };
        let Some(handle) = c.p.objects.open_access(id, inherit, grant) else {
            return status(STATUS_INSUFFICIENT_RESOURCES);
        };
        if let Err(fault) = c.write_ptr(output, u64::from(handle)) {
            let _ = c.p.objects.close(u64::from(handle));
            return Err(fault.into());
        }
        return Ok(named_object::nt_return(STATUS_SUCCESS));
    }

    let security = if attrs.security != 0 {
        Some(super::access_check::capture_classic_owned_dacl(
            c,
            attrs.security,
            &subject,
        )?)
    } else {
        None
    };
    let directory =
        c.p.object_namespace
            .make_private_directory(boundary, security)
            .ok_or_else(|| c.unsupported("selected guest NT name case table unavailable"))?;
    let grant = directory
        .grant(desired, false)
        .map_err(named_object::Failure::Status)?;
    let Some(id) = c.p.objects.create_private_namespace(directory) else {
        return status(STATUS_INSUFFICIENT_RESOURCES);
    };
    object_create::publish_created(c, output, inherit, grant, id).map_err(Into::into)
}

fn capture_boundary(c: &Ctx, address: u64) -> Checked<Boundary> {
    if address == 0 {
        return status(STATUS_INVALID_PARAMETER);
    }
    if address % 4 != 0 {
        return status(STATUS_DATATYPE_MISALIGNMENT);
    }
    let mem = c.mem();
    let mut header = [0; HEADER_BYTES];
    mem.rd(address, &mut header)?;
    let size = private_boundary::extent(&header).map_err(|error| capture_error(c, error))?;
    let bytes = mem.bytes(address, size)?;
    Boundary::from_bytes(&bytes).map_err(|error| capture_error(c, error))
}

fn capture_error(c: &Ctx, error: CaptureError) -> named_object::Failure {
    match error {
        CaptureError::Invalid => named_object::Failure::Status(STATUS_INVALID_PARAMETER),
        CaptureError::Unmodeled => c.unsupported("private namespace boundary flags").into(),
    }
}

pub(super) fn delete(c: &mut Ctx) -> ApiResult {
    let handle = c.ptr(0)?;
    let result = unlink(c, handle);
    named_object::finish(c, result)
}

fn unlink(c: &mut Ctx, handle: u64) -> Checked<u32> {
    const DELETE: u32 = 0x0001_0000;
    let id =
        c.p.objects
            .id(handle)
            .ok_or(named_object::Failure::Status(STATUS_INVALID_HANDLE))?;
    let Some(Object::Directory(directory)) = c.p.objects.obj(id) else {
        return status(STATUS_OBJECT_TYPE_MISMATCH);
    };
    let Some(private) = directory.private.as_ref() else {
        return status(STATUS_OBJECT_TYPE_MISMATCH);
    };
    if c.p.objects.access(handle).unwrap_or_default() & DELETE == 0 {
        return status(STATUS_ACCESS_DENIED);
    }
    let subject = c.p.objects.primary_token_subject().ok_or_else(|| {
        c.unsupported("private namespace delete requires the selected guest subject")
    })?;
    match private.boundary.admits(&subject) {
        Some(true) => {}
        Some(false) => return status(STATUS_ACCESS_DENIED),
        None => return Err(c.unsupported("private namespace boundary subject").into()),
    }
    if !c.p.objects.unlink_private_namespace(id) {
        return status(STATUS_OBJECT_PATH_NOT_FOUND);
    }
    Ok(STATUS_SUCCESS)
}
