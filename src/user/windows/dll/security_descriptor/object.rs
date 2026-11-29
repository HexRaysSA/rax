//! Construction and inspection of self-relative guest security descriptors.

use super::{DACL_PRESENT, SELF_RELATIVE, probe};
use crate::user::windows::hle::{ApiErr, ApiResult, Arg::*, Conv::Stdcall, Ctx, Export, Flow};
use crate::user::windows::memory::Mem;
use crate::user::windows::nt::{error::ERROR_INVALID_SECURITY_DESCR, status::*};
use crate::user::windows::objects::Object;
use crate::user::windows::security::{Mapping, token::pointer_records::Class};

pub(in crate::user::windows::dll) static NATIVE_EXPORTS: &[Export] = &[
    Export::func(
        "RtlNewSecurityObjectEx",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, I32, I32, Ptr, Ptr],
        new_object,
    ),
    Export::func("RtlDeleteSecurityObject", Stdcall, &[Ptr], delete_object),
];

pub(in crate::user::windows::dll) static QUERY_EXPORTS: &[Export] = &[
    Export::func("IsValidSecurityDescriptor", Stdcall, &[Ptr], valid),
    Export::func("GetSecurityDescriptorLength", Stdcall, &[Ptr], length),
    Export::func(
        "GetSecurityDescriptorControl",
        Stdcall,
        &[Ptr, Ptr, Ptr],
        control,
    ),
];

pub(in crate::user::windows::dll) static QUERY_FORWARDS: &[Export] = &[
    Export::forward(
        "IsValidSecurityDescriptor",
        "KERNELBASE.IsValidSecurityDescriptor",
    ),
    Export::forward(
        "GetSecurityDescriptorLength",
        "KERNELBASE.GetSecurityDescriptorLength",
    ),
    Export::forward(
        "GetSecurityDescriptorControl",
        "KERNELBASE.GetSecurityDescriptorControl",
    ),
];

const SACL_PRESENT: u16 = 0x0010;
const DACL_AUTO_INHERITED: u16 = 0x0400;
const DACL_PROTECTED: u16 = 0x1000;
const HEADER_BYTES: usize = 20;

#[derive(Default)]
struct Descriptor {
    control: u16,
    components: [Option<Vec<u8>>; 4],
}

impl Descriptor {
    fn capture(c: &Ctx, address: u64) -> Result<Option<Self>, ApiErr> {
        if address == 0 || address % 4 != 0 || c.mem().u8(address)? != 1 {
            return Ok(None);
        }
        let control = c.mem().u16(address + 2)?;
        let relative = control & SELF_RELATIVE != 0;
        let width = if relative { 4 } else { c.psize() };
        let mut descriptor = Self {
            control,
            ..Self::default()
        };
        for (index, component) in descriptor.components.iter_mut().enumerate() {
            if (index == 2 && control & SACL_PRESENT == 0)
                || (index == 3 && control & DACL_PRESENT == 0)
            {
                continue;
            }
            let slot = address + (index as u64 + 1) * width;
            let pointer = c.mem().ptr(slot, width)?;
            if pointer == 0 {
                continue;
            }
            let data = if relative {
                let Some(actual) = address.checked_add(pointer) else {
                    return Ok(None);
                };
                if pointer < HEADER_BYTES as u64 || pointer % 4 != 0 {
                    return Ok(None);
                }
                actual
            } else {
                pointer
            };
            let length = if index < 2 {
                let header = c.mem().u16(data)?.to_le_bytes();
                if header[0] != 1 || header[1] > 15 {
                    return Ok(None);
                }
                8 + usize::from(header[1]) * 4
            } else {
                usize::from(c.mem().u16(data + 2)?)
            };
            let bytes = c.mem().bytes(data, length)?;
            if index >= 2 && ace_ranges(&bytes).is_none() {
                return Ok(None);
            }
            *component = Some(bytes);
        }
        Ok(Some(descriptor))
    }

    fn relative(&self) -> Vec<u8> {
        let mut result = vec![0; HEADER_BYTES];
        result[0] = 1;
        result[2..4].copy_from_slice(&(self.control | SELF_RELATIVE).to_le_bytes());
        for (index, component) in self.components.iter().enumerate() {
            if let Some(component) = component {
                let field = 4 + index * 4;
                let offset = result.len() as u32;
                result[field..field + 4].copy_from_slice(&offset.to_le_bytes());
                result.extend_from_slice(component);
            }
        }
        result
    }
}

fn ace_ranges(acl: &[u8]) -> Option<Vec<std::ops::Range<usize>>> {
    let header = acl.get(..8)?;
    if !matches!(header[0], 2..=4) || acl.len() % 4 != 0 {
        return None;
    }
    let count = u16::from_le_bytes([header[4], header[5]]);
    if usize::from(count) > (acl.len() - 8) / 4 {
        return None;
    }
    let mut ranges = Vec::with_capacity(usize::from(count));
    let mut start = 8;
    for _ in 0..count {
        let ace = acl.get(start..start + 4)?;
        let length = usize::from(u16::from_le_bytes([ace[2], ace[3]]));
        let end = start + length;
        if length < 4 || length % 4 != 0 || end > acl.len() {
            return None;
        }
        ranges.push(start..end);
        start = end;
    }
    Some(ranges)
}

fn new_object(c: &mut Ctx) -> ApiResult {
    let (parent, creator, output, class, container, flags, token, mapping) = (
        c.ptr(0)?,
        c.ptr(1)?,
        c.ptr(2)?,
        c.ptr(3)?,
        c.u32(4)? as u8,
        c.u32(5)?,
        c.ptr(6)?,
        c.ptr(7)?,
    );
    if !c.p.cfg.gameos_analysis || class != 0 || container != 0 || flags & !0x19 != 0 {
        return Err(c.unsupported("security object outside the portable RPC endpoint profile"));
    }
    let subject = match c.p.objects.get(token) {
        Some(Object::PrimaryToken) => c.p.objects.primary_token_subject(),
        Some(Object::ImpersonationToken(subject)) => Some(subject.clone()),
        Some(_) => return Flow::ret(STATUS_OBJECT_TYPE_MISMATCH.into()),
        None => return Flow::ret(STATUS_INVALID_HANDLE.into()),
    };
    if c.p.objects.access(token).unwrap_or(0) & 8 == 0 {
        return Flow::ret(STATUS_ACCESS_DENIED.into());
    }
    let (Some(parent), Some(mut descriptor)) = (
        Descriptor::capture(c, parent)?,
        Descriptor::capture(c, creator)?,
    ) else {
        return Flow::ret(STATUS_INVALID_SECURITY_DESCR.into());
    };
    if (parent.control | descriptor.control) & SACL_PRESENT != 0 {
        return Err(c.unsupported("portable RPC descriptor SACL"));
    }
    if flags & 1 != 0 && descriptor.control & DACL_PROTECTED == 0 {
        if let Some(acl) = &parent.components[3]
            && ace_ranges(acl)
                .is_some_and(|ranges| ranges.iter().any(|r| acl[r.start + 1] & 1 != 0))
        {
            return Err(c.unsupported("portable RPC directory has inheritable file ACEs"));
        }
        descriptor.control |= DACL_AUTO_INHERITED;
    }
    // The standalone guest uses LocalService as its RPC endpoint creator when
    // there is no captured Windows token. This is descriptor metadata only.
    const LOCAL_SERVICE: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 19, 0, 0, 0];
    for (index, class) in [Class::Owner, Class::PrimaryGroup].into_iter().enumerate() {
        let sid = subject
            .as_ref()
            .and_then(|subject| subject.token_pointer_records.get(class))
            .unwrap_or(&LOCAL_SERVICE);
        if let Some(supplied) = &descriptor.components[index] {
            if flags & 0x10 == 0 && supplied != sid {
                return Flow::ret(STATUS_ACCESS_DENIED.into());
            }
        } else {
            descriptor.components[index] = Some(sid.to_vec());
        }
    }
    let mapping = Mapping([
        c.mem().u32(mapping)?,
        c.mem().u32(mapping + 4)?,
        c.mem().u32(mapping + 8)?,
        c.mem().u32(mapping + 12)?,
    ]);
    if let Some(acl) = &mut descriptor.components[3] {
        let Some(ranges) = ace_ranges(acl) else {
            return Flow::ret(STATUS_INVALID_SECURITY_DESCR.into());
        };
        for range in ranges {
            let ace = &mut acl[range];
            if !matches!(ace[0], 0 | 1)
                || ace.len() < 16
                || !crate::user::windows::security::sid(&ace[8..])
                    .is_some_and(|sid| sid.len() == ace.len() - 8)
            {
                return Err(c.unsupported("portable RPC descriptor requires classic ACEs"));
            }
            let access = u32::from_le_bytes([ace[4], ace[5], ace[6], ace[7]]);
            ace[4..8].copy_from_slice(&mapping.apply(access).to_le_bytes());
        }
    }
    let bytes = descriptor.relative();
    probe(c, output, c.psize() as usize)?;
    let heap = c.p.process_heap;
    let Some(address) =
        c.p.heaps
            .alloc(&mut c.p.vm, heap, bytes.len() as u64, false)
    else {
        return Flow::ret(STATUS_NO_MEMORY.into());
    };
    if let Err(fault) = c
        .mem()
        .wr(address, &bytes)
        .and_then(|()| c.write_ptr(output, address))
    {
        let _ = c.p.heaps.free(heap, address);
        return Err(fault.into());
    }
    Flow::ret(STATUS_SUCCESS.into())
}

fn delete_object(c: &mut Ctx) -> ApiResult {
    let output = c.ptr(0)?;
    let address = c.read_ptr(output)?;
    probe(c, output, c.psize() as usize)?;
    if address != 0 && c.p.heaps.free(c.p.process_heap, address).is_err() {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    c.write_ptr(output, 0)?;
    Flow::ret(STATUS_SUCCESS.into())
}

fn valid(c: &mut Ctx) -> ApiResult {
    match Descriptor::capture(c, c.ptr(0)?)? {
        Some(_) => Flow::bool(true),
        None => c.fail(ERROR_INVALID_SECURITY_DESCR, 0),
    }
}

fn length(c: &mut Ctx) -> ApiResult {
    let Some(descriptor) = Descriptor::capture(c, c.ptr(0)?)? else {
        return c.fail(ERROR_INVALID_SECURITY_DESCR, 0);
    };
    let header = if descriptor.control & SELF_RELATIVE != 0 {
        HEADER_BYTES
    } else {
        5 * c.psize() as usize
    };
    let data: usize = descriptor.components.iter().flatten().map(Vec::len).sum();
    Flow::ret((header + data) as u64)
}

fn control(c: &mut Ctx) -> ApiResult {
    let (descriptor, control, revision) = (c.ptr(0)?, c.ptr(1)?, c.ptr(2)?);
    let revision_value = c.mem().u8(descriptor)?;
    if revision_value != 1 {
        return c.fail(ERROR_INVALID_SECURITY_DESCR, 0);
    }
    let value = c.mem().u16(descriptor + 2)?;
    probe(c, control, 2)?;
    probe(c, revision, 4)?;
    c.mem().w16(control, value)?;
    c.mem().w32(revision, u32::from(revision_value))?;
    Flow::bool(true)
}
