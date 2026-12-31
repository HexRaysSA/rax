//! Class 2 follows the measured native64 and WoW64 filename conversion paths.
use super::{RegistryThunk, process_status};
use crate::arch::WinArch;
use crate::dll::native::query::probe_write;
use crate::dll::native::unicode_name::write_inline;
use crate::hle::{ApiResult, Ctx, Flow};
use crate::memory::{AllocKind, Mem, MemFault, mem, prot};
use crate::nt::status::*;

pub(super) fn query(
    c: &mut Ctx,
    process: u64,
    address: u64,
    output: u64,
    length: u64,
    returned: u64,
) -> ApiResult {
    let wow = c.arch() == WinArch::X86;
    let profile = profile(c, ProfileUse::MappedFilename)?;
    let check_alignment_first = matches!(profile, Profile::Amd64 | Profile::Arm64Paired26200);
    // The filename converter reads its optional slot before dispatch. A read
    // fault consumes its guard and disables publication. A readable readonly
    // slot instead survives capture and can fail at the final caller store.
    let returned = if wow && returned != 0 {
        match c.read_ptr(returned) {
            Ok(_) => returned,
            Err(fault) => {
                c.p.vm.take_guard(fault.addr);
                0
            }
        }
    } else {
        returned
    };
    if address >= c.p.vm.high() && (wow || !check_alignment_first) {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    if !wow {
        if length != 0 {
            if output % 8 != 0 {
                return Flow::ret(STATUS_DATATYPE_MISALIGNMENT.into());
            }
            if address >= c.p.vm.high() {
                return Flow::ret(STATUS_INVALID_PARAMETER.into());
            }
            if output >= c.p.vm.high() || length > c.p.vm.high() - output {
                return Flow::ret(STATUS_ACCESS_VIOLATION.into());
            }
            let bytes = usize::try_from(length).map_err(|_| MemFault {
                addr: output,
                write: true,
            })?;
            probe_write(c, output, bytes)?;
        }
        if returned != 0 {
            if returned >= c.p.vm.high() || 8 > c.p.vm.high() - returned {
                return Flow::ret(STATUS_ACCESS_VIOLATION.into());
            }
            probe_write(c, returned, 8)?;
        }
    }
    if address >= c.p.vm.high() {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    let finish = |c: &Ctx, status: u32, bytes: Option<u64>| -> ApiResult {
        if returned != 0
            && let Some(bytes) = bytes
        {
            c.write_ptr(returned, bytes)?;
        }
        Flow::ret(status.into())
    };
    let unchanged = wow.then_some(length + 8);
    let status = process_status(c, process)?;
    if status != STATUS_SUCCESS {
        return finish(c, status, unchanged);
    }
    let Some(allocation) = c.p.vm.allocation(address) else {
        return finish(c, STATUS_INVALID_ADDRESS, unchanged);
    };
    if !matches!(allocation.kind, AllocKind::Image | AllocKind::Mapped) {
        return finish(c, STATUS_INVALID_ADDRESS, unchanged);
    }
    let name = match c.p.vm.mapped_filename(address) {
        Err(error) => Some(
            module_name(c, address)
                .ok_or_else(|| c.unsupported(format!("mapped filename: {error}")))?,
        ),
        Ok(name) => name,
    };
    let Some(name) = name else {
        return finish(c, STATUS_FILE_INVALID, unchanged);
    };
    if profile == Profile::Arm64Paired26200 && !local_disk_name(&name) {
        return Err(c.unsupported("mapped filename local-volume profile excludes this device"));
    }
    if name.is_empty() || name.len() > 32766 || name.contains(&0) {
        return Err(c.unsupported("mapped filename exceeds the NT string profile"));
    }
    let header = 2 * c.psize();
    let required = header + 2 * (name.len() as u64 + 1);
    if length < header {
        return finish(c, STATUS_INFO_LENGTH_MISMATCH, Some(required));
    }
    if length < required {
        if !wow {
            return short_native(c, output, length, returned, &name, required, profile);
        }
        let device = device_length(&name);
        let capacity = if profile.byte_counted_name(&name) {
            length - header
        } else {
            (length - header) & !1
        };
        if capacity == (device as u64 + 1) * 2 {
            return finish(c, STATUS_OBJECT_PATH_INVALID, Some(0));
        }
        return finish(c, STATUS_BUFFER_OVERFLOW, Some(required));
    }
    if wow {
        copy_wow(c, output, length, &name, profile)?;
    } else {
        if matches!(profile, Profile::Amd64 | Profile::Arm64Paired26200) {
            c.mem().w32(output + 4, 0)?;
        }
        write_inline(c, output, &name)?;
    }
    finish(c, STATUS_SUCCESS, Some(required))
}

/// Without installed libraries a module has no native file behind it. Its name
/// is then the guest's own path on the volume of the drive letter, numbered as
/// in `GetFinalPathNameByHandle`.
fn module_name(c: &Ctx, address: u64) -> Option<Vec<u16>> {
    if c.p.native.is_some() {
        return None;
    }
    let (_, module) = c.p.modules.by_address(address)?;
    let (drive, path) = module.path.split_once(':')?;
    let &[letter @ (b'A'..=b'Z' | b'a'..=b'z')] = drive.as_bytes() else {
        return None;
    };
    let number = letter.to_ascii_uppercase() - b'A' + 1;
    let name = format!(r"\Device\HarddiskVolume{number}{path}");
    Some(name.encode_utf16().collect())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Profile {
    Arm64,
    Arm64MupBytes,
    Arm64Paired26200,
    Amd64,
}

impl Profile {
    fn byte_counted_name(self, name: &[u16]) -> bool {
        // The actual NT device identity selects the captured MUP behavior.
        let mup = br"\Device\Mup\";
        self == Self::Arm64MupBytes
            && name.len() >= mup.len()
            && name
                .iter()
                .zip(mup)
                .all(|(&unit, &byte)| unit == u16::from(byte))
    }
}

enum ProfileUse {
    MappedFilename,
    RegistryCopy(RegistryThunk),
}

fn profile(c: &Ctx, operation: ProfileUse) -> Result<Profile, crate::hle::ApiErr> {
    let Some(native) = &c.p.native else {
        return Ok(Profile::Arm64);
    };
    match (
        native.version.major,
        native.version.minor,
        native.version.build,
        native.object_namespace.native_machine,
        operation,
    ) {
        (10, 0, 26200, Some(0xaa64), ProfileUse::MappedFilename)
            if matches!(c.arch(), WinArch::Arm64 | WinArch::X86) =>
        {
            Ok(Profile::Arm64Paired26200)
        }
        (10, 0, 26200, Some(0xaa64), ProfileUse::RegistryCopy(RegistryThunk::KeyEnumeration))
            if c.arch() == WinArch::X86 =>
        {
            Ok(Profile::Arm64Paired26200)
        }
        (10, 0, 29695 | 29698, Some(0xaa64), _) => Ok(Profile::Arm64),
        (10, 0, 29704, Some(0xaa64), _)
        | (10, 0, 29708, Some(0xaa64), ProfileUse::MappedFilename) => Ok(Profile::Arm64MupBytes),
        (10, 0, 20348 | 26100, Some(0x8664), _) => Ok(Profile::Amd64),
        _ => Err(c.unsupported("mapped filename kernel copy profile is not captured")),
    }
}

fn copy_wow(
    c: &mut Ctx,
    output: u64,
    length: u64,
    name: &[u16],
    profile: Profile,
) -> Result<(), crate::hle::ApiErr> {
    let encoded: Vec<u8> = name
        .iter()
        .copied()
        .chain([0])
        .flat_map(u16::to_le_bytes)
        .collect();
    // Capture caller permissions before creating private conversion storage.
    // Otherwise an invalid caller address could become the allocator's next
    // temporary base and falsely become a writable destination. Probes do not
    // consume guards; the reached copy fault below retains the measured order.
    let blocks = copy_blocks(&encoded, profile, output + 8);
    let operations = [(output, 2), (output + 2, 2), (output + 4, 4)]
        .into_iter()
        .chain(
            blocks
                .iter()
                .map(|(offset, block)| (output + 8 + offset, block.len())),
        );
    let blocked = operations
        .enumerate()
        .find_map(|(index, (address, bytes))| {
            probe_write(c, address, bytes)
                .err()
                .map(|fault| (index, fault))
        });
    // The native temporary pointer can remain in a partially copied 32-bit
    // header. Give it guest-owned backing, retire it on every path, and fix
    // Buffer only after the entire converted record has reached the caller.
    let size = length + 8;
    let base = c
        .p
        .vm
        .allocate(None, size, mem::RESERVE | mem::COMMIT, prot::READWRITE)
        .map_err(|error| c.unsupported(format!("mapped filename conversion storage: {error:?}")))?
        .0;
    let result = (|| {
        c.mem().put_wstr(base + 16, name)?;
        let bytes = (name.len() * 2) as u16;
        let store = |index, address, data: &[u8]| -> Result<(), MemFault> {
            if let Some((blocked, fault)) = blocked
                && blocked == index
            {
                return Err(fault);
            }
            c.mem().wr(address, data)
        };
        store(0, output, &bytes.to_le_bytes())?;
        store(1, output + 2, &(bytes + 2).to_le_bytes())?;
        store(2, output + 4, &((base + 16) as u32).to_le_bytes())?;
        // Retain the measured vector-store order, including overlap and
        // destination alignment; a fault publishes only preceding stores.
        for (index, (offset, block)) in blocks.iter().enumerate() {
            store(index + 3, output + 8 + offset, block)?;
        }
        c.write_ptr(output + 4, output + 8)?;
        Ok(())
    })();
    c.p.vm.release(base).map_err(|error| {
        c.unsupported(format!("mapped filename conversion retirement: {error:?}"))
    })?;
    result
}

// Store order follows the installed ARM64 NTDLL memcpy body and the native
// byte-boundary observations. Paired vector stores can expose their first
// 16-byte element before the second element faults.
/// Copy through the captured native runtime's store sequence. Each store is
/// probed as one operation, preserving faults across a page boundary.
pub(super) fn copy_thunk_bytes(
    c: &Ctx,
    output: u64,
    bytes: &[u8],
    operation: RegistryThunk,
) -> Result<(), crate::hle::ApiErr> {
    let profile = profile(c, ProfileUse::RegistryCopy(operation))?;
    for (offset, block) in copy_blocks(bytes, profile, output) {
        c.mem().wr(output + offset, block)?;
    }
    Ok(())
}

fn copy_blocks(encoded: &[u8], profile: Profile, destination: u64) -> Vec<(u64, &[u8])> {
    let n = encoded.len();
    let mut stores = Vec::new();
    let mut push = |offset: usize, size: usize| {
        stores.push((offset as u64, &encoded[offset..offset + size]));
    };
    if profile == Profile::Amd64 && n > 32 {
        push(0, 16);
        let mut offset = ((16 - (destination & 15)) & 15) as usize;
        let mut remaining = n - offset;
        while remaining >= 32 {
            push(offset, 16);
            offset += 16;
            remaining -= 16;
        }
        // The last vector precedes the remaining leading vector. Alignment
        // therefore affects the prefix visible when that final store faults.
        push(n - 16, 16);
        if remaining > 16 {
            push(offset, 16);
        }
        return stores;
    }
    // On build 26200, the measured filename and enumeration conversions
    // publish paired 16-byte stores together.
    let paired = profile == Profile::Arm64Paired26200;
    let push_pair = |push: &mut dyn FnMut(usize, usize), offset: usize| {
        if paired {
            push(offset, 32);
        } else {
            push(offset, 16);
            push(offset + 16, 16);
        }
    };
    match n {
        0 => {}
        1..=3 => {
            push(0, 1);
            push(n / 2, 1);
            push(n - 1, 1);
        }
        4..=7 => {
            push(0, 4);
            push(n - 4, 4);
        }
        8..=15 => {
            push(0, 8);
            push(n - 8, 8);
        }
        16..=32 => {
            push(0, 16);
            push(n - 16, 16);
        }
        33..=64 => {
            push_pair(&mut push, 0);
            push_pair(&mut push, n - 32);
        }
        65..=128 => {
            if n > 96 {
                push_pair(&mut push, n - 64);
            }
            push_pair(&mut push, 0);
            push_pair(&mut push, 32);
            push_pair(&mut push, n - 32);
        }
        _ => {
            // The native conversion string begins at a 16-byte-aligned owned
            // buffer; its 32-bit caller destination cannot overlap that input.
            push(0, 16);
            let mut base = 0;
            loop {
                push_pair(&mut push, base + 16);
                push_pair(&mut push, base + 48);
                if n - base <= 144 {
                    break;
                }
                base += 64;
            }
            push_pair(&mut push, n - 64);
            push_pair(&mut push, n - 32);
        }
    }
    stores
}

fn short_native(
    c: &Ctx,
    output: u64,
    length: u64,
    returned: u64,
    name: &[u16],
    required: u64,
    profile: Profile,
) -> ApiResult {
    let header = 16;
    let device = device_length(name);
    let capacity = ((length - header) / 2) as usize;
    if capacity > device {
        let copied = (capacity - 1).min(name.len());
        // Paired 29704 and 29708 controls select byte lengths from the MUP
        // device identity. Local NTFS mappings truncate to whole UTF-16 units.
        let copied_bytes = if profile.byte_counted_name(name) {
            ((length - header - 2) as usize).min(name.len() * 2)
        } else {
            copied * 2
        };
        if copied_bytes % 2 == 0 {
            write_inline(c, output, &name[..copied_bytes / 2])?;
        } else {
            let bytes: Vec<_> = name
                .iter()
                .flat_map(|unit| unit.to_le_bytes())
                .take(copied_bytes)
                .collect();
            c.mem().w16(output, copied_bytes as u16)?;
            c.mem().w16(output + 2, copied_bytes as u16 + 2)?;
            c.write_ptr(output + 8, output + header)?;
            c.mem().wr(output + header, &bytes)?;
            c.mem().w16(output + header + copied_bytes as u64, 0)?;
        }
        if copied_bytes == device * 2 {
            if returned != 0 {
                c.write_ptr(returned, 0)?;
            }
            return Flow::ret(STATUS_OBJECT_PATH_INVALID.into());
        }
    }
    if returned != 0 {
        c.write_ptr(returned, required)?;
    }
    Flow::ret(STATUS_BUFFER_OVERFLOW.into())
}

fn local_disk_name(name: &[u16]) -> bool {
    let prefix = br"\Device\HarddiskVolume";
    if name.len() <= prefix.len()
        || !name
            .iter()
            .zip(prefix)
            .all(|(&unit, &byte)| unit == u16::from(byte))
    {
        return false;
    }
    let suffix = &name[prefix.len()..];
    let digits = suffix
        .iter()
        .take_while(|&&unit| (48..=57).contains(&unit))
        .count();
    digits != 0 && suffix.get(digits) == Some(&92) && suffix.len() > digits + 1
}

fn device_length(name: &[u16]) -> usize {
    name.iter()
        .enumerate()
        .filter(|(_, unit)| **unit == b'\\' as u16)
        .nth(2)
        .map(|(at, _)| at)
        .unwrap_or(name.len())
}
