//! Checked system queries made by installed NTDLL initialization.
//!
//! The four-argument API is documented at
//! <https://learn.microsoft.com/windows/win32/api/winternl/nf-winternl-ntquerysysteminformation>.
//! Classes 0, 50, 55, 62, 197 and 250's private layouts, lengths, alignment and WoW64 ordering
//! are native observations on Windows 10.0.29683.1000, recorded in
//! `crates/user/windows/src/native-runtime.md`. Native responses use process-owned
//! metadata captured independently of guest requests.

use super::topology::{self, SYSTEM_LOGICAL_PROCESSOR_INFORMATION};
use crate::arch::WinArch;
use crate::hle::{ApiErr, ApiResult, Ctx, Flow};
use crate::memory::{ALLOCATION_GRANULARITY, Mem, MemFault, prot};
use crate::nt::status::{
    STATUS_ACCESS_VIOLATION, STATUS_DATATYPE_MISALIGNMENT, STATUS_GUARD_PAGE_VIOLATION,
    STATUS_INFO_LENGTH_MISMATCH, STATUS_INVALID_INFO_CLASS, STATUS_INVALID_PARAMETER,
    STATUS_NO_MEMORY,
};
use rax_core::error::MemoryAccessKind;
use rax_user_core::mm::PAGE_SIZE;
use vm_memory::{Address, GuestMemory};

mod code_integrity;
mod code_integrity_policies;
mod code_integrity_policy;
mod flush;
mod memory_usage;
mod policy;
mod processor;
mod secure_boot_policy;

use crate::native::{
    CURRENT_TIME_ZONE_INFORMATION_BYTES, SYSTEM_CURRENT_TIME_ZONE_INFORMATION,
    SYSTEM_SECURE_BOOT_POLICY_INFORMATION,
};
#[cfg(test)]
pub(crate) use memory_usage::information_with as memory_usage_replay;

const SYSTEM_BASIC_INFORMATION: u32 = 0;
const SYSTEM_PROCESSOR_INFORMATION: u32 = 1;
const SYSTEM_EMULATION_BASIC_INFORMATION: u32 = 62;
const SYSTEM_EMULATION_PROCESSOR_INFORMATION: u32 = 63;
const SYSTEM_NATIVE_BASIC_INFORMATION: u32 = 114;
const SYSTEM_KERNEL_DEBUGGER_INFORMATION: u32 = 35;
const SYSTEM_RANGE_START_INFORMATION: u32 = 50;
const SYSTEM_NUMA_PROCESSOR_MAP: u32 = 55;
const SYSTEM_NUMA_AVAILABLE_MEMORY: u32 = 60;
const SYSTEM_HYPERVISOR_SHARED_PAGE_INFORMATION: u32 = 197;
const SYSTEM_PROCESSOR_FEATURES_BITMAP_INFORMATION: u32 = 250;
const SYSTEM_CODE_INTEGRITY_INFORMATION: u32 = 103;
const SYSTEM_CODE_INTEGRITY_POLICY_INFORMATION: u32 = 164;
const SYSTEM_CODE_INTEGRITY_POLICIES_FULL_INFORMATION: u32 = 189;
const SYSTEM_FLUSH_INFORMATION: u32 = 192;
const SYSTEM_POLICY_INFORMATION: u32 = 134;
pub(super) const WOW64_LENGTH_FAILURE: u32 = 0xFFFF_FFFC;

pub(super) fn probe_write(c: &Ctx, address: u64, bytes: usize) -> Result<(), MemFault> {
    c.mem()
        .probe(address, bytes, MemoryAccessKind::Write)
        .map_err(|fault| MemFault {
            addr: fault.address,
            write: true,
        })
}

pub(super) fn return_length(c: &Ctx, address: u64, bytes: u32) -> Result<(), MemFault> {
    if address != 0 {
        c.mem().w32(address, bytes)?;
    }
    Ok(())
}

pub(super) fn system_information(c: &mut Ctx) -> ApiResult {
    let result = query(c);
    guard_result(c, result)
}

pub(super) fn wow64_information(c: &mut Ctx) -> ApiResult {
    let result = query_wow64_native(c);
    guard_result(c, result)
}

pub(super) fn probe_destinations(
    c: &Ctx,
    output: u64,
    length: u32,
    returned: u64,
) -> Result<Option<u32>, ApiErr> {
    if length != 0 {
        if output % 4 != 0 {
            return Ok(Some(STATUS_DATATYPE_MISALIGNMENT));
        }
        probe_write(c, output, length as usize)?;
    }
    if returned != 0 {
        probe_write(c, returned, 4)?;
    }
    Ok(None)
}

fn query_wow64_native(c: &mut Ctx) -> ApiResult {
    let (class, output, length, returned) = (c.u32(0)?, c.ptr(1)?, c.u32(2)?, c.ptr(3)?);
    match class {
        SYSTEM_BASIC_INFORMATION | SYSTEM_EMULATION_BASIC_INFORMATION => {
            let high = if class == SYSTEM_BASIC_INFORMATION {
                native_user_limit(c)?
            } else {
                c.p.vm.high()
            };
            basic_record(c, output, length, returned, 4, high)
        }
        SYSTEM_PROCESSOR_INFORMATION
        | SYSTEM_EMULATION_PROCESSOR_INFORMATION
        | SYSTEM_NATIVE_BASIC_INFORMATION => {
            // These entries forward both caller destinations to native64;
            // basic classes above instead convert a private native record.
            if let Some(status) = probe_destinations(c, output, length, returned)? {
                return Flow::ret(status.into());
            }
            if class == SYSTEM_NATIVE_BASIC_INFORMATION {
                let high = native_user_limit(c)?;
                basic_record(c, output, length, returned, 8, high)
            } else {
                processor::query(c, class, output, length, returned, true)
            }
        }
        _ => Flow::ret(STATUS_INVALID_INFO_CLASS.into()),
    }
}

fn native_user_limit(c: &Ctx) -> Result<u64, ApiErr> {
    let arch = crate::process::processor::native_arch(c.p)
        .map_err(|status| c.unsupported(format!("native system architecture: {status:#x}")))?;
    Ok(crate::abi::layout::user_limit(arch, true))
}

pub(super) fn guard_result(c: &mut Ctx, result: ApiResult) -> ApiResult {
    if let Err(ApiErr::Fault(fault)) = &result
        && c.p.vm.take_guard(fault.addr)
    {
        return Flow::ret(STATUS_GUARD_PAGE_VIOLATION.into());
    }
    result
}

/// Write protection precedes guard visitation for direct caller stores.
pub(super) fn write_guard_result(c: &mut Ctx, result: ApiResult) -> ApiResult {
    // Native write validation denies READONLY|GUARD without visiting its
    // guard. A writable guarded page instead consumes one reached guard.
    if let Err(ApiErr::Fault(fault)) = &result
        && fault.write
        && let Some(region) = c.p.vm.query(fault.addr)
        && region.protect & prot::GUARD != 0
        && !matches!(
            region.protect & 0xff,
            prot::READWRITE | prot::WRITECOPY | prot::EXECUTE_READWRITE | prot::EXECUTE_WRITECOPY
        )
    {
        return Flow::ret(STATUS_ACCESS_VIOLATION.into());
    }
    guard_result(c, result)
}

fn query(c: &mut Ctx) -> ApiResult {
    let (class, output, length, returned) = (c.u32(0)?, c.ptr(1)?, c.u32(2)?, c.ptr(3)?);
    if class == 182 {
        return memory_usage::information(c);
    }
    if class == SYSTEM_POLICY_INFORMATION && c.arch() == WinArch::X86 {
        return policy::wow64(c, output, returned);
    }
    if class == SYSTEM_CODE_INTEGRITY_POLICY_INFORMATION && c.arch() == WinArch::X86 {
        return code_integrity_policy::wow64(c, output, length, returned);
    }
    if class == SYSTEM_FLUSH_INFORMATION && c.arch() == WinArch::X86 {
        return flush::wow64(c, output, length, returned);
    }
    if matches!(
        class,
        SYSTEM_PROCESSOR_FEATURES_BITMAP_INFORMATION
            | SYSTEM_NATIVE_BASIC_INFORMATION
            | SYSTEM_LOGICAL_PROCESSOR_INFORMATION
    ) && c.arch() == WinArch::X86
    {
        // The recorded WoW64 wrapper rejects this class before either probe;
        // it leaves ReturnLength intact. Legacy topology is available to
        // WoW64 through the extended entry only.
        return Flow::ret(STATUS_INVALID_INFO_CLASS.into());
    }
    // Native 64-bit entry probes both destinations before class/length dispatch.
    // Its output alignment is ULONG alignment (4), not pointer alignment (8).
    // Most WoW64 wrappers instead copy converted output first. Class55 passes
    // the original output/length to the native query, with a private ReturnLength.
    // Classes103 and189 forward both destinations without a converted record.
    if c.arch() != WinArch::X86
        || matches!(
            class,
            SYSTEM_NUMA_PROCESSOR_MAP
                | SYSTEM_CURRENT_TIME_ZONE_INFORMATION
                | SYSTEM_CODE_INTEGRITY_INFORMATION
                | SYSTEM_CODE_INTEGRITY_POLICIES_FULL_INFORMATION
                | SYSTEM_PROCESSOR_INFORMATION
                | SYSTEM_EMULATION_PROCESSOR_INFORMATION
        )
    {
        if length != 0 {
            if output % 4 != 0 {
                return Flow::ret(STATUS_DATATYPE_MISALIGNMENT.into());
            }
            if c.arch() != WinArch::X86
                && matches!(
                    class,
                    SYSTEM_HYPERVISOR_SHARED_PAGE_INFORMATION
                        | SYSTEM_NUMA_PROCESSOR_MAP
                        | SYSTEM_LOGICAL_PROCESSOR_INFORMATION
                )
                && output
                    .checked_add(u64::from(length))
                    .is_none_or(|end| end > c.p.vm.high())
            {
                // The measured native entries reject an upper user
                // span without touching its guard. ReturnLength is instead
                // touched directly below, including a crossing four-byte store.
                return Flow::ret(STATUS_ACCESS_VIOLATION.into());
            }
            probe_write(c, output, length as usize)?;
        }
        if (c.arch() != WinArch::X86
            || matches!(
                class,
                SYSTEM_CURRENT_TIME_ZONE_INFORMATION
                    | SYSTEM_CODE_INTEGRITY_INFORMATION
                    | SYSTEM_CODE_INTEGRITY_POLICIES_FULL_INFORMATION
                    | SYSTEM_PROCESSOR_INFORMATION
                    | SYSTEM_EMULATION_PROCESSOR_INFORMATION
            ))
            && returned != 0
        {
            probe_write(c, returned, 4)?;
        }
    }
    match class {
        SYSTEM_BASIC_INFORMATION | SYSTEM_EMULATION_BASIC_INFORMATION => {
            basic_information(c, output, length, returned)
        }
        SYSTEM_NATIVE_BASIC_INFORMATION => basic_information(c, output, length, returned),
        SYSTEM_PROCESSOR_INFORMATION | SYSTEM_EMULATION_PROCESSOR_INFORMATION => {
            processor::query(c, class, output, length, returned, false)
        }
        SYSTEM_KERNEL_DEBUGGER_INFORMATION if c.arch() != WinArch::X86 => {
            kernel_debugger(c, output, length, returned)
        }
        SYSTEM_RANGE_START_INFORMATION => range_start(c, output, length, returned),
        SYSTEM_CURRENT_TIME_ZONE_INFORMATION => current_time_zone(c, output, length, returned),
        SYSTEM_NUMA_PROCESSOR_MAP => numa_processor_map(c, output, length, returned),
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION => {
            topology::legacy_records(c, output, length, returned)
        }
        SYSTEM_NUMA_AVAILABLE_MEMORY if super::super::gameos::enabled(c) => {
            numa_available_memory(c, output, length, returned)
        }
        SYSTEM_HYPERVISOR_SHARED_PAGE_INFORMATION => {
            hypervisor_shared_page(c, output, length, returned)
        }
        SYSTEM_PROCESSOR_FEATURES_BITMAP_INFORMATION => {
            processor_features(c, output, length, returned)
        }
        SYSTEM_CODE_INTEGRITY_INFORMATION => code_integrity::query(c, output, length, returned),
        SYSTEM_CODE_INTEGRITY_POLICY_INFORMATION => {
            code_integrity_policy::query(c, output, length, returned)
        }
        SYSTEM_CODE_INTEGRITY_POLICIES_FULL_INFORMATION => {
            code_integrity_policies::query(c, output, length, returned)
        }
        SYSTEM_SECURE_BOOT_POLICY_INFORMATION => {
            secure_boot_policy::query(c, output, length, returned)
        }
        SYSTEM_FLUSH_INFORMATION => flush::query(c, output, length, returned),
        SYSTEM_POLICY_INFORMATION => policy::native(c, output, length, returned),
        _ => Err(c.unsupported(format!("NtQuerySystemInformation class {class}"))),
    }
}

fn current_time_zone(c: &mut Ctx, output: u64, length: u32, returned: u64) -> ApiResult {
    let bytes = CURRENT_TIME_ZONE_INFORMATION_BYTES as u32;
    if length < bytes {
        return_length(c, returned, bytes)?;
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    let record =
        c.p.current_time_zone.as_ref().map_err(|reason| {
            c.unsupported(format!("SystemCurrentTimeZoneInformation: {reason}"))
        })?;
    c.mem().wr(output, record)?;
    return_length(c, returned, bytes)?;
    Flow::ret(0)
}

fn numa_processor_map(c: &mut Ctx, output: u64, length: u32, returned: u64) -> ApiResult {
    if length < 4 {
        // WoW64's native ReturnLength is private and is not copied on failure.
        if c.arch() != WinArch::X86 {
            return_length(c, returned, 4)?;
        }
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    // The existing guest has node0, group0, and one processor. HighestNodeNumber
    // is a four-byte query on its own; Reserved and unused array entries survive.
    c.mem().w32(output, 0)?;
    let required = if length >= 24 {
        let mut affinity = [0u8; 16];
        affinity[0] = 1;
        c.mem().wr(output + 8, &affinity)?;
        // Selected WoW64 converts this record in place, leaving its final four
        // native bytes intact, but reports the 12-byte converted affinity size.
        if c.arch() == WinArch::X86 { 20 } else { 24 }
    } else {
        4
    };
    return_length(c, returned, required)?;
    Flow::ret(0)
}

fn numa_available_memory(c: &mut Ctx, output: u64, length: u32, returned: u64) -> ApiResult {
    // The portable profile has one node. The x64 consumer reads the highest
    // node number at offset 0 and each available-byte count at 8 + node * 8.
    const RECORD_BYTES: u32 = 16;
    if length < RECORD_BYTES {
        return_length(c, returned, RECORD_BYTES)?;
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    let usage = match c.p.vm.memory_usage() {
        Ok(usage) => usage,
        Err(err) => return Flow::ret(err.status().into()),
    };
    c.mem().w32(output, 0)?;
    c.mem().w64(output + 8, usage.available_bytes)?;
    return_length(c, returned, RECORD_BYTES)?;
    Flow::ret(0)
}

fn hypervisor_shared_page(c: &mut Ctx, output: u64, length: u32, returned: u64) -> ApiResult {
    if c.arch() == WinArch::X86 && output == 0 && length != 0 {
        // WoW64's null-output conversion precedes the short-length check and
        // publishes its observed translated error length before the fault.
        return_length(c, returned, WOW64_LENGTH_FAILURE)?;
        return Err(MemFault {
            addr: 0,
            write: true,
        }
        .into());
    }
    if c.arch() == WinArch::X86 && length != 0 {
        // Selected WoW64 reserves align_up(length + 4, 16) bytes before
        // either destination is touched; its heap fallback adds a 16-byte
        // list node and raises STATUS_NO_MEMORY on allocation failure. Model
        // temporary backing within the guest's no-paging-file budget, without
        // allocating host storage or exposing a native scratch address.
        let capture = ((u64::from(length) + 19) & !15) + 16;
        let charge = (capture + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        if charge > c.p.vm.commit_limit() - c.p.vm.committed_bytes()
            || charge > c.p.vm.high() - c.p.vm.low()
        {
            return Flow::ret(STATUS_NO_MEMORY.into());
        }
    }
    let required = c.psize() as u32;
    if length < required {
        return_length(c, returned, required)?;
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    // The guest has no hypervisor timing-page mapping. PHNT specifies NULL
    // for that profile. Never publish or dereference a host virtual address.
    // WoW64 writes only its converted pointer, then ReturnLength; native64
    // already probed both destinations and the entire supplied output span.
    c.write_ptr(output, 0)?;
    return_length(c, returned, required)?;
    Flow::ret(0)
}

fn processor_features(c: &mut Ctx, output: u64, length: u32, returned: u64) -> ApiResult {
    const BYTES: usize = 16;
    // Native entry already probed the entire supplied extent and ReturnLength.
    // This profile accepts >=16 bytes in ULONG64 multiples but writes only 16.
    if length < BYTES as u32 || length % 8 != 0 {
        return_length(c, returned, BYTES as u32)?;
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    let mut bitmap = [0u8; BYTES];
    for bit in 0..BYTES * 8 {
        // The baseline 64 PF entries reside in KUSER_SHARED_DATA. Bitmap bit
        // zero describes PF 64; shifting baseline flags here would be wrong.
        if crate::dll::processor_feature_present(&c.t.cpu, 64 + bit as u32) {
            bitmap[bit / 8] |= 1 << (bit % 8);
        }
    }
    c.mem().wr(output, &bitmap)?;
    return_length(c, returned, BYTES as u32)?;
    Flow::ret(0)
}

/// SystemKernelDebuggerInformation of a system without a kernel debugger:
/// `KernelDebuggerEnabled` is false and `KernelDebuggerNotPresent` is true.
/// Lengths follow the Wine conformance test
/// `docs/specifications/windows/native-processor-features/wine-info.c`; there is
/// no native capture. The WoW64 length failure is unknown and unsupported.
fn kernel_debugger(c: &mut Ctx, output: u64, length: u32, returned: u64) -> ApiResult {
    const RECORD: [u8; 2] = [0, 1];
    let bytes = RECORD.len() as u32;
    if length < bytes {
        return_length(c, returned, bytes)?;
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    c.mem().wr(output, &RECORD)?;
    return_length(c, returned, bytes)?;
    Flow::ret(0)
}

fn range_start(c: &mut Ctx, output: u64, length: u32, returned: u64) -> ApiResult {
    if length != c.psize() as u32 {
        let required = if c.arch() == WinArch::X86 {
            WOW64_LENGTH_FAILURE
        } else {
            c.psize() as u32
        };
        return_length(c, returned, required)?;
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    if c.arch() == WinArch::X86 && output == 0 {
        return_length(c, returned, WOW64_LENGTH_FAILURE)?;
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    let range = match c.arch() {
        WinArch::X86 => c.p.vm.high(),
        _ => 0xFFFF_8000_0000_0000,
    };
    c.write_ptr(output, range)?;
    return_length(c, returned, c.psize() as u32)?;
    Flow::ret(0)
}

fn basic_information(c: &mut Ctx, output: u64, length: u32, returned: u64) -> ApiResult {
    basic_record(c, output, length, returned, c.psize(), c.p.vm.high())
}

fn basic_record(
    c: &mut Ctx,
    output: u64,
    length: u32,
    returned: u64,
    width: u64,
    high: u64,
) -> ApiResult {
    let converted = width == 4;
    let required = if converted { 44 } else { 64 };
    if length != required {
        return_length(c, returned, required)?;
        return Flow::ret(STATUS_INFO_LENGTH_MISMATCH.into());
    }
    if converted && output == 0 {
        // Observed WoW64 conversion of the null-output error's native length.
        return_length(c, returned, 0xFFFF_FFEC)?;
        return Err(MemFault {
            addr: 0,
            write: true,
        }
        .into());
    }
    // WoW64 probes just the converted fields; its last three padding bytes
    // may be inaccessible and are never written. 64-bit entry probed all 64.
    let written = if converted { 41 } else { 64 };
    probe_write(c, output, written)?;
    let pages = u32::try_from(c.p.vm.commit_limit() / PAGE_SIZE)
        .map_err(|_| c.unsupported("SystemBasicInformation physical page count exceeds ULONG"))?;
    let highest = u32::try_from(c.p.space.physical_memory().last_addr().raw_value() / PAGE_SIZE)
        .map_err(|_| c.unsupported("SystemBasicInformation physical frame extent exceeds ULONG"))?;
    let mut data = [0u8; 64];
    // The reserved span is the recorded private profile, not public SDK fields.
    // Guest timer granularity: 1 ms = 10,000 units of 100 ns. One virtual CPU,
    // no paging file, and usable backing pages (excluding reserved frames).
    for (index, value) in [
        0,
        10_000,
        PAGE_SIZE as u32,
        pages,
        0,
        highest,
        ALLOCATION_GRANULARITY as u32,
    ]
    .into_iter()
    .enumerate()
    {
        data[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let ncpus = c.p.virtual_cpus.max(1);
    let first = if converted { 28 } else { 32 };
    let width = width as usize;
    let mask_bits = ncpus.min((width * 8) as u32);
    let active_mask = if mask_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << mask_bits) - 1
    };
    for (index, value) in [c.p.vm.low(), high - 1, active_mask]
        .into_iter()
        .enumerate()
    {
        let at = first + index * width;
        data[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
    }
    data[first + 3 * width] = ncpus.min(u32::from(u8::MAX)) as u8;
    if !converted
        && c.p.native.is_some()
        && crate::process::processor::native_arch(c.p)
            .map_err(|status| c.unsupported(format!("native system architecture: {status:#x}")))?
            == WinArch::X64
    {
        // Both captured AMD64 kernels preserve native structure padding;
        // the ARM64 kernel zeros it. Never read host memory for padding.
        c.mem().wr(output, &data[..28])?;
        c.mem().wr(output + 32, &data[32..57])?;
    } else {
        c.mem().wr(output, &data[..written])?;
    }
    return_length(c, returned, required)?;
    Flow::ret(0)
}
