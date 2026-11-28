//! Extended system queries for processor topology and installed architectures.
//!
//! PHNT documents the class 73 USHORT group input and the class 107
//! relationship input. Probe/conversion ordering comes from native runs.
//! See `docs/specifications/windows/native-processor-groups/` and
//! `docs/specifications/windows/native-numa-node/` for class 107.

use super::process_query::process_query_target;
use super::query::{guard_result, probe_write, return_length};
use crate::user::windows::arch::WinArch;
use crate::user::windows::hle::{ApiErr, ApiResult, Ctx, Flow};
use crate::user::windows::memory::Mem;
use crate::user::windows::native::SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES2;
use crate::user::windows::nt::status::{
    STATUS_ACCESS_VIOLATION, STATUS_BUFFER_TOO_SMALL, STATUS_DATATYPE_MISALIGNMENT,
    STATUS_INFO_LENGTH_MISMATCH, STATUS_INVALID_PARAMETER,
};
use crate::user::windows::process::processor::{
    RELATION_NUMA_NODE, RELATION_PROCESSOR_CORE, RELATION_PROCESSOR_PACKAGE,
    legacy_topology_records,
};

pub(super) const SYSTEM_LOGICAL_PROCESSOR_INFORMATION: u32 = 73;
const SYSTEM_LOGICAL_PROCESSOR_AND_GROUP_INFORMATION: u32 = 107;
const RELATION_GROUP: u32 = 4;
const RELATION_NUMA_NODE_EX: u32 = 6;

fn user_span(c: &Ctx, address: u64, bytes: u32) -> bool {
    address
        .checked_add(u64::from(bytes))
        .is_some_and(|end| end <= c.p.vm.high())
}

pub(super) fn current_processor(_c: &mut Ctx) -> ApiResult {
    // The Windows guest scheduler and topology expose a single logical CPU.
    Flow::ret(0)
}

pub(super) fn information(c: &mut Ctx) -> ApiResult {
    let result = query(c);
    guard_result(c, result)
}

fn query(c: &mut Ctx) -> ApiResult {
    let (class, input, input_bytes, output, output_bytes, returned) = (
        c.u32(0)?,
        c.ptr(1)?,
        c.u32(2)?,
        c.ptr(3)?,
        c.u32(4)?,
        c.ptr(5)?,
    );
    let supported_architectures = class == SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES2;
    if supported_architectures && c.arch() == WinArch::X86 {
        if input == 0 {
            return Flow::ret(STATUS_INVALID_PARAMETER.into());
        }
        // The installed WoW64 thunk always captures a four-byte handle,
        // including unaligned input and a declared length of zero or ULONG_MAX.
        let handle = u64::from(c.mem().u32(input)?);
        if let Some(status) = probe_extended_destinations(c, output, output_bytes, returned)? {
            return Flow::ret(status.into());
        }
        return query_supported_architectures(c, handle, output, output_bytes, returned);
    }
    // Native64 rejects absent input before any destination probe.
    if input == 0 || input_bytes == 0 {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    let input_alignment = match class {
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION => 2,
        SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES2 => 8,
        _ => 4,
    };
    if input % input_alignment != 0 {
        return Flow::ret(STATUS_DATATYPE_MISALIGNMENT.into());
    }
    if c.arch() != WinArch::X86 {
        // ProbeForRead's address-range check does not touch input pages. The
        // WoW64 wrapper captures only the relationship DWORD, including when
        // the supplied input length is ULONG_MAX.
        if !user_span(c, input, input_bytes) {
            // No input page was touched, so a guard at its first byte must
            // remain armed. Returning a memory fault would consume that guard.
            return Flow::ret(STATUS_ACCESS_VIOLATION.into());
        }
        if let Some(status) = probe_extended_destinations(c, output, output_bytes, returned)? {
            return Flow::ret(status.into());
        }
    }
    if supported_architectures {
        if input_bytes != 8 {
            return Flow::ret(STATUS_INVALID_PARAMETER.into());
        }
        let handle = c.mem().u64(input)?;
        return query_supported_architectures(c, handle, output, output_bytes, returned);
    }
    if class == SYSTEM_LOGICAL_PROCESSOR_INFORMATION {
        // WoW64 supplies a private output buffer for the native call, but
        // preserves a null caller output with a nonzero length.
        if c.arch() == WinArch::X86 && output == 0 && output_bytes != 0 {
            return Flow::ret(STATUS_ACCESS_VIOLATION.into());
        }
        if input_bytes < 2 || c.mem().u16(input)? != 0 {
            return Flow::ret(STATUS_INVALID_PARAMETER.into());
        }
        return legacy_records(c, output, output_bytes, returned);
    }
    if class != SYSTEM_LOGICAL_PROCESSOR_AND_GROUP_INFORMATION {
        return Err(c.unsupported(format!("NtQuerySystemInformationEx class {class}")));
    }
    if input_bytes < 4 {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    // Capture before output/ReturnLength writes, including input aliases.
    let relationship = c.mem().u32(input)?;
    match relationship {
        RELATION_GROUP => group(c, output, output_bytes, returned),
        RELATION_NUMA_NODE | RELATION_NUMA_NODE_EX => numa_node(c, output, output_bytes, returned),
        _ => Err(c.unsupported(format!(
            "NtQuerySystemInformationEx class {class} relationship {relationship}"
        ))),
    }
}

pub(super) fn legacy_records(c: &Ctx, output: u64, output_bytes: u32, returned: u64) -> ApiResult {
    let relationships = [
        RELATION_PROCESSOR_PACKAGE,
        RELATION_PROCESSOR_CORE,
        RELATION_NUMA_NODE,
    ];
    let (records, stride) = legacy_topology_records(c.arch(), relationships);
    let required = (stride * relationships.len()) as u32;
    let short = output_bytes < required;
    // Native64 publishes as many complete records as fit. WoW64 converts a
    // private native64 buffer and publishes records only on success.
    if c.arch() == WinArch::X86 {
        if !short {
            // The converted affinity is visible first. A fault during the
            // union store leaves the relationship DWORD untouched.
            for (index, record) in records[..required as usize]
                .chunks_exact(stride)
                .enumerate()
            {
                let address = output + (index * stride) as u64;
                c.mem().wr(address, &record[..4])?;
                c.mem().wr(address + 8, &record[8..])?;
                c.mem().wr(address + 4, &record[4..8])?;
            }
        }
    } else {
        let complete_bytes = (output_bytes.min(required) as usize / stride) * stride;
        c.mem().wr(output, &records[..complete_bytes])?;
    }
    return_length(c, returned, required)?;
    Flow::ret(if short {
        STATUS_INFO_LENGTH_MISMATCH.into()
    } else {
        0
    })
}

fn probe_extended_destinations(
    c: &Ctx,
    output: u64,
    output_bytes: u32,
    returned: u64,
) -> Result<Option<u32>, ApiErr> {
    if output_bytes != 0 {
        if output % 4 != 0 {
            return Ok(Some(STATUS_DATATYPE_MISALIGNMENT));
        }
        if !user_span(c, output, output_bytes) {
            return Ok(Some(STATUS_ACCESS_VIOLATION));
        }
        probe_write(c, output, output_bytes as usize)?;
    }
    if returned != 0 {
        // ReturnLength is touched directly. A first-page guard wins even
        // when the four-byte store crosses the user-address limit.
        probe_write(c, returned, 4)?;
    }
    Ok(None)
}

// Class 230's handle, probe, copy, and ReturnLength order is measured in
// docs/specifications/windows/native-supported-processor-architectures/.
fn query_supported_architectures(
    c: &Ctx,
    handle: u64,
    output: u64,
    output_bytes: u32,
    returned: u64,
) -> ApiResult {
    const PROCESS_QUERY_ACCESS: u32 = 0x0400 | 0x1000;
    let process = if handle == 0 {
        false
    } else {
        match process_query_target(c, handle, PROCESS_QUERY_ACCESS) {
            Ok(pid) if pid == c.p.pid => true,
            Ok(_) => {
                return Err(c.unsupported("supported processor architectures for another process"));
            }
            Err(status) => return Flow::ret(status.into()),
        }
    };
    let snapshot = c.p.supported_architectures.as_ref().map_err(|reason| {
        c.unsupported(format!(
            "supported processor architectures unavailable: {reason}"
        ))
    })?;
    let data = if process {
        &snapshot.current_process
    } else {
        &snapshot.system
    };
    let required = data.len() as u32;
    if output_bytes < required {
        return_length(c, returned, required)?;
        return Flow::ret(STATUS_BUFFER_TOO_SMALL.into());
    }
    c.mem().wr(output, data)?;
    return_length(c, returned, required)?;
    Flow::ret(0)
}

fn numa_node(c: &mut Ctx, output: u64, output_bytes: u32, returned: u64) -> ApiResult {
    let required: u32 = if c.arch() == WinArch::X86 { 44 } else { 48 };
    if output_bytes < required {
        return_length(c, returned, required)?;
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    // Both requests return RelationNumaNode. A single group agrees with the
    // existing group query, class55 affinity and PEB processor count.
    if c.arch() == WinArch::X86 {
        // The matching installed WoW64 converter publishes these fields in
        // this order, including the initially zero 12-byte GROUP_AFFINITY.
        // Preserve partial writes on page faults; header/length come last.
        c.mem().w32(output + 8, 0)?;
        c.mem().wr(output + 12, &[0; 16])?;
        c.mem().w16(output + 28, 0)?;
        c.mem().w16(output + 30, 1)?;
        c.mem().w64(output + 32, 0)?;
        c.mem().w32(output + 40, 0)?;
        c.mem().w16(output + 36, 0)?;
        c.mem().w32(output + 32, 1)?;
        let mut header = [0u8; 8];
        header[..4].copy_from_slice(&RELATION_NUMA_NODE.to_le_bytes());
        header[4..].copy_from_slice(&required.to_le_bytes());
        c.mem().wr(output, &header)?;
    } else {
        let mut data = [0u8; 48];
        data[..4].copy_from_slice(&RELATION_NUMA_NODE.to_le_bytes());
        data[4..8].copy_from_slice(&required.to_le_bytes());
        data[30..32].copy_from_slice(&1u16.to_le_bytes());
        data[32] = 1;
        c.mem().wr(output, &data)?;
    }
    return_length(c, returned, required)?;
    Flow::ret(0)
}

fn group(c: &mut Ctx, output: u64, output_bytes: u32, returned: u64) -> ApiResult {
    let required = if c.arch() == WinArch::X86 { 76 } else { 80 };
    if output_bytes < required {
        return_length(c, returned, required)?;
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    // One guest CPU agrees with PEB.NumberOfProcessors and the existing
    // SystemBasicInformation active mask. Host counts/affinity are not copied.
    if c.arch() == WinArch::X86 {
        // Recorded WoW64 conversion order. Separate writes retain precisely
        // the observed partial publication when the next guest page faults.
        c.mem().w32(output + 8, 0x0001_0001)?;
        c.mem().wr(output + 12, &[0; 16])?;
        c.mem().w32(output + 28, 0)?;
        c.mem().w8(output + 32, 1)?;
        c.mem().w8(output + 33, 1)?;
        c.mem().w32(output + 72, 1)?;
        c.mem().wr(output + 34, &[0; 38])?;
        c.mem().w32(output, RELATION_GROUP)?;
        c.mem().w32(output + 4, required)?;
    } else {
        let mut data = [0u8; 80];
        data[..4].copy_from_slice(&RELATION_GROUP.to_le_bytes());
        data[4..8].copy_from_slice(&required.to_le_bytes());
        data[8..12].copy_from_slice(&[1, 0, 1, 0]);
        data[32..34].copy_from_slice(&[1, 1]);
        data[72] = 1;
        c.mem().wr(output, &data)?;
    }
    return_length(c, returned, required)?;
    Flow::ret(0)
}
