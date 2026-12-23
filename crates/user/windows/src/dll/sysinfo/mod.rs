//! Processor-feature and system-time queries the MSVC CRT makes at startup and
//! on its fail-fast paths.
//!
//! `IsProcessorFeaturePresent` answers from the guest CPU this process runs
//! on: the x86 answers are read from the vCPU's own CPUID model, so code that
//! asks Windows and code that executes CPUID see the same machine. A feature
//! the model cannot vouch for answers FALSE. `GetSystemTimeAsFileTime`
//! samples the host's wall clock, as the existing tick and performance
//! counters sample the host's clocks; the process seed does not make clocks
//! deterministic.

use super::super::abi::layout::{KUSER_SHARED_DATA, kuser};
use super::super::arch::{WinArch, WinCpu};
use super::super::hle::{ApiErr, ApiResult, Arg::*, Conv::Stdcall, Ctx, Export, Flow};
use super::super::memory::{ALLOCATION_GRANULARITY, Mem};
use super::super::nt::error::{
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, ERROR_MORE_DATA, ERROR_NOACCESS,
};
use super::super::nt::status::{
    STATUS_INVALID_BUFFER_SIZE, STATUS_INVALID_PARAMETER, STATUS_NOT_SUPPORTED, STATUS_SUCCESS,
};
use super::super::process::processor::{
    RELATION_NUMA_NODE, RELATION_PROCESSOR_CORE, RELATION_PROCESSOR_PACKAGE,
    legacy_topology_records, native_arch, x86_signature,
};
use rax_user_core::mm::PAGE_SIZE;

/// Appended to KERNEL32 and KERNELBASE after the existing tables, so their
/// synthetic ordinals and trap slots keep their indices.
pub(super) static EXPORTS: &[Export] = &[
    Export::func(
        "IsProcessorFeaturePresent",
        Stdcall,
        &[I32],
        is_processor_feature_present,
    ),
    Export::func(
        "GetSystemTimeAsFileTime",
        Stdcall,
        &[Ptr],
        system_time_as_file_time,
    ),
];

pub(super) static PRECISE_TIME_EXPORTS: &[Export] = &[Export::func(
    "GetSystemTimePreciseAsFileTime",
    Stdcall,
    &[Ptr],
    system_time_as_file_time,
)];

pub(super) static PRECISE_TIME_FORWARDS: &[Export] = &[Export::forward(
    "GetSystemTimePreciseAsFileTime",
    "KERNELBASE.GetSystemTimePreciseAsFileTime",
)];

/// `RtlCaptureContext` is an NTDLL export that KERNEL32 forwards; KERNELBASE
/// reaches it through the rtlsupport API set, which already resolves to NTDLL.
pub(super) static KERNEL32_FORWARDS: &[Export] = &[Export::forward(
    "RtlCaptureContext",
    "NTDLL.RtlCaptureContext",
)];

pub(super) static SYSTEM_PATH_EXPORTS: &[Export] = &[Export::func(
    "GetSystemDirectoryW",
    Stdcall,
    &[Ptr, I32],
    system_directory_w,
)];

pub(super) static WINDOWS_DIRECTORY_EXPORTS: &[Export] = &[Export::func(
    "GetSystemWindowsDirectoryW",
    Stdcall,
    &[Ptr, I32],
    system_windows_directory_w,
)];

pub(super) static SYSTEM_INFO_EXPORTS: &[Export] = &[
    Export::func("GetSystemInfo", Stdcall, &[Ptr], get_system_info),
    Export::func(
        "GetNativeSystemInfo",
        Stdcall,
        &[Ptr],
        get_native_system_info,
    ),
];

pub(super) static MEMORY_STATUS_EXPORTS: &[Export] = &[Export::func(
    "GlobalMemoryStatusEx",
    Stdcall,
    &[Ptr],
    global_memory_status_ex,
)];

pub(super) static MEMORY_STATUS_FORWARDS: &[Export] = &[Export::forward(
    "GlobalMemoryStatusEx",
    "KERNELBASE.GlobalMemoryStatusEx",
)];

fn global_memory_status_ex(c: &mut Ctx) -> ApiResult {
    const SIZE: u32 = 64;
    let output = c.ptr(0)?;
    if output == 0 || c.mem().u32(output)? != SIZE {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    let Ok(usage) = c.p.vm.memory_usage() else {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    };
    let load = (u128::from(usage.committed_bytes) * 100)
        .checked_div(u128::from(usage.total_physical_bytes))
        .unwrap_or(0) as u32;
    let mut record = [0; SIZE as usize];
    record[..4].copy_from_slice(&SIZE.to_le_bytes());
    record[4..8].copy_from_slice(&load.to_le_bytes());
    for (slot, value) in record[8..].chunks_exact_mut(8).zip([
        usage.total_physical_bytes,
        usage.available_bytes,
        usage.commit_limit_bytes,
        usage.available_bytes,
        c.p.vm.high() - c.p.vm.low(),
        c.p.vm.available_address_bytes(),
        0,
    ]) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
    c.mem().wr(output, &record)?;
    Flow::bool(true)
}

pub(super) static COMPUTER_NAME_EXPORTS: &[Export] = &[Export::func(
    "GetComputerNameExW",
    Stdcall,
    &[I32, Ptr, Ptr],
    get_computer_name_ex_w,
)];

pub(super) static COMPUTER_NAME_FORWARDS: &[Export] = &[Export::forward(
    "GetComputerNameExW",
    "KERNELBASE.GetComputerNameExW",
)];

fn get_computer_name_ex_w(c: &mut Ctx) -> ApiResult {
    let (kind, output, size) = (c.u32(0)?, c.ptr(1)?, c.ptr(2)?);
    if kind >= 8 || size == 0 {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    let qualified = &c.p.cfg.computer_name;
    let (host, domain) = qualified.split_once('.').unwrap_or((qualified, ""));
    // This process profile has one machine name and no cluster aliases.
    let name = match kind % 4 {
        0 | 1 => host,
        2 => domain,
        _ => qualified,
    };
    let name: Vec<u16> = name.encode_utf16().collect();
    let length = name.len() as u32;
    if c.mem().u32(size)? <= length {
        c.mem().w32(size, length + 1)?;
        return c.fail(ERROR_MORE_DATA, 0);
    }
    if output == 0 {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    c.mem().put_wstr(output, &name)?;
    c.mem().w32(size, length)?;
    Flow::bool(true)
}

pub(super) static TOPOLOGY_EXPORTS: &[Export] = &[Export::func(
    "GetLogicalProcessorInformation",
    Stdcall,
    &[Ptr, Ptr],
    get_logical_processor_information,
)];

pub(super) static XSTATE_EXPORTS: &[Export] = &[Export::func(
    "GetEnabledXStateFeatures",
    Stdcall,
    &[],
    get_enabled_xstate_features,
)];

pub(super) static XSTATE_FORWARDS: &[Export] = &[Export::forward(
    "GetEnabledXStateFeatures",
    "KERNELBASE.GetEnabledXStateFeatures",
)];

fn get_enabled_xstate_features(c: &mut Ctx) -> ApiResult {
    // Use the guest OS-enabled feature mask, with KernelBase's legacy
    // floating-point/SIMD mask when extended state is unavailable.
    let mask = match &c.t.cpu {
        WinCpu::X86(cpu, _) if bit(cpu.vcpu().cpuid(1, 0).2, 27) => cpu.vcpu().xcr0(),
        _ => 3,
    };
    Flow::ret64(mask)
}

pub(super) static NTDLL_VERSION_EXPORTS: &[Export] = &[Export::func(
    "RtlGetVersion",
    Stdcall,
    &[Ptr],
    rtl_get_version,
)];

pub(super) static WIN32_VERSION_EXPORTS: &[Export] = &[
    Export::func("GetVersionExA", Stdcall, &[Ptr], get_version_ex_a),
    Export::func("GetVersionExW", Stdcall, &[Ptr], get_version_ex_w),
];

pub(super) static WIN32_VERSION_FORWARDS: &[Export] = &[
    Export::forward("GetVersionExA", "KERNELBASE.GetVersionExA"),
    Export::forward("GetVersionExW", "KERNELBASE.GetVersionExW"),
];

pub(super) static NTDLL_PRODUCT_TYPE_EXPORTS: &[Export] = &[Export::func(
    "RtlGetNtProductType",
    Stdcall,
    &[Ptr],
    rtl_get_nt_product_type,
)];

fn rtl_get_nt_product_type(c: &mut Ctx) -> ApiResult {
    let output = c.ptr(0)?;
    let valid = c
        .mem()
        .u8(KUSER_SHARED_DATA + kuser::PRODUCT_TYPE_IS_VALID)?
        != 0;
    let product = if valid {
        c.mem().u32(KUSER_SHARED_DATA + kuser::NT_PRODUCT_TYPE)?
    } else {
        1 // NtProductWinNt fallback when there is no product type.
    };
    c.mem().w32(output, product)?;
    Flow::bool(valid)
}

pub(super) static NTDLL_GLOBAL_DATA_EXPORTS: &[Export] = &[Export::func(
    "RtlGetSystemGlobalData",
    Stdcall,
    &[I32, Ptr, I32],
    rtl_get_system_global_data,
)];

pub(super) static NTDLL_CPU_NUMBER_EXPORTS: &[Export] = &[Export::func(
    "RtlGetCurrentProcessorNumberEx",
    Stdcall,
    &[Ptr],
    current_processor_number_ex,
)];

pub(super) static NTDLL_DEVICE_FAMILY_EXPORTS: &[Export] = &[Export::func(
    "RtlGetDeviceFamilyInfoEnum",
    Stdcall,
    &[Ptr, Ptr, Ptr],
    device_family_info,
)];

pub(super) static STATE_SEPARATION_EXPORTS: &[Export] = &[Export::func(
    "RtlIsStateSeparationEnabled",
    Stdcall,
    &[],
    is_state_separation_enabled,
)];

fn is_state_separation_enabled(c: &mut Ctx) -> ApiResult {
    const STATE_SEPARATION_ENABLED: u32 = 1 << 10;
    let flags = c.mem().u32(KUSER_SHARED_DATA + kuser::SHARED_DATA_FLAGS)?;
    Flow::ret(u64::from(flags & STATE_SEPARATION_ENABLED != 0))
}

fn device_family_info(c: &mut Ctx) -> ApiResult {
    const DESKTOP: u32 = 3;
    const XBOX: u32 = 5;
    let (version, family, form) = (c.ptr(0)?, c.ptr(1)?, c.ptr(2)?);
    let config = &c.p.cfg.version;
    if version != 0 {
        let packed = (u64::from(config.major) << 48)
            | (u64::from(config.minor) << 32)
            | (u64::from(config.build) << 16);
        c.mem().w64(version, packed)?;
    }
    if family != 0 {
        let value = if super::gameos::enabled(c) {
            XBOX
        } else {
            DESKTOP
        };
        c.mem().w32(family, value)?;
    }
    if form != 0 {
        c.mem().w32(form, 0)?; // No OEM form factor is configured.
    }
    Flow::void()
}

pub(super) static CPU_NUMBER_FORWARDS: &[Export] = &[Export::forward(
    "GetCurrentProcessorNumberEx",
    "NTDLL.RtlGetCurrentProcessorNumberEx",
)];

fn current_processor_number_ex(c: &mut Ctx) -> ApiResult {
    // A single virtual logical processor occupies group 0, number 0.
    c.mem().w32(c.ptr(0)?, 0)?;
    Flow::void()
}

fn rtl_get_system_global_data(c: &mut Ctx) -> ApiResult {
    match c.u32(0)? {
        1 => {} // GlobalDataIdRngSeedVersion
        2..=18 => return Flow::ret(STATUS_NOT_SUPPORTED.into()),
        _ => return Flow::ret(STATUS_INVALID_PARAMETER.into()),
    }
    if c.u32(2)? != 8 {
        return Flow::ret(STATUS_INVALID_BUFFER_SIZE.into());
    }
    let version = c.mem().u64(KUSER_SHARED_DATA + kuser::RNG_SEED_VERSION)?;
    c.mem().w64(c.ptr(1)?, version)?;
    Flow::ret(STATUS_SUCCESS.into())
}

const VERSION_ANSI_SIZE: usize = 148;
const VERSION_WIDE_SIZE: usize = 276;
const VERSION_TAIL_SIZE: usize = 8;

fn rtl_get_version(c: &mut Ctx) -> ApiResult {
    let out = c.ptr(0)?;
    let size = c.mem().u32(out)? as usize;
    const BASE_SIZE: usize = VERSION_WIDE_SIZE;
    const EXTENDED_SIZE: usize = BASE_SIZE + VERSION_TAIL_SIZE;
    if !matches!(size, BASE_SIZE | EXTENDED_SIZE) {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }

    let mut bytes = [0u8; EXTENDED_SIZE];
    bytes[..20].copy_from_slice(&version_header(c, size));
    if size == EXTENDED_SIZE {
        bytes[282] = c.p.cfg.version.product_type;
    }
    c.mem().wr(out, &bytes[..size])?;
    Flow::ret(STATUS_SUCCESS.into())
}

fn version_header(c: &Ctx, size: usize) -> [u8; 20] {
    let version = &c.p.cfg.version;
    let mut bytes = [0; 20];
    for (output, value) in
        bytes
            .chunks_exact_mut(4)
            .zip([size as u32, version.major, version.minor, version.build, 2])
    {
        output.copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn get_version_ex_a(c: &mut Ctx) -> ApiResult {
    get_version_ex(c, VERSION_ANSI_SIZE, 1)
}

fn get_version_ex_w(c: &mut Ctx) -> ApiResult {
    get_version_ex(c, VERSION_WIDE_SIZE, 2)
}

fn get_version_ex(c: &mut Ctx, base_size: usize, terminator_size: usize) -> ApiResult {
    let out = c.ptr(0)?;
    let size = c.mem().u32(out)? as usize;
    let extended = size == base_size + VERSION_TAIL_SIZE;
    if size != base_size && !extended {
        return c.fail(ERROR_INSUFFICIENT_BUFFER, 0);
    }

    // The configured profile has no service pack or manifest-dependent version override.
    let mut prefix = [0; 22];
    prefix[..20].copy_from_slice(&version_header(c, size));
    c.mem().wr(out, &prefix[..20 + terminator_size])?;
    if extended {
        let mut tail = [0; VERSION_TAIL_SIZE];
        tail[6] = c.p.cfg.version.product_type;
        c.mem().wr(out + base_size as u64, &tail)?;
    }
    Flow::bool(true)
}

fn get_system_info(c: &mut Ctx) -> ApiResult {
    system_info(c, c.arch())
}

fn get_native_system_info(c: &mut Ctx) -> ApiResult {
    let mut arch = c.arch();
    if arch == WinArch::X86 && native_arch(c.p) == Ok(WinArch::X64) {
        arch = WinArch::X64;
    }
    system_info(c, arch)
}

fn system_info(c: &mut Ctx, arch: WinArch) -> ApiResult {
    let out = c.ptr(0)?;
    let (level, revision) = match &c.t.cpu {
        WinCpu::X86(cpu, _) => x86_signature(cpu.vcpu().cpuid(1, 0).0),
        WinCpu::Arm64Ec(ec) => x86_signature(ec.x64().vcpu().cpuid(1, 0).0),
        WinCpu::Arm64(_) => (0, 0),
    };
    let processor_type: u32 = match arch {
        WinArch::X86 if level <= 4 => u32::from(level) * 100 + 86,
        WinArch::X86 => 586,
        WinArch::X64 => 8664,
        WinArch::Arm64 => 0,
    };
    let width = c.psize() as usize;
    let ncpus = c.p.virtual_cpus.max(1);
    let mask_bits = ncpus.min((width * 8) as u32);
    let active_mask = if mask_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << mask_bits) - 1
    };
    let mut bytes = [0u8; 48];
    bytes[..2].copy_from_slice(&arch.processor_architecture().to_le_bytes());
    bytes[4..8].copy_from_slice(&(PAGE_SIZE as u32).to_le_bytes());
    for (index, value) in [c.p.vm.low(), c.p.vm.high() - 1, active_mask]
        .into_iter()
        .enumerate()
    {
        let offset = 8 + index * width;
        bytes[offset..offset + width].copy_from_slice(&value.to_le_bytes()[..width]);
    }
    let tail = 8 + 3 * width;
    bytes[tail..tail + 4].copy_from_slice(&ncpus.to_le_bytes());
    bytes[tail + 4..tail + 8].copy_from_slice(&processor_type.to_le_bytes());
    bytes[tail + 8..tail + 12].copy_from_slice(&(ALLOCATION_GRANULARITY as u32).to_le_bytes());
    bytes[tail + 12..tail + 14].copy_from_slice(&level.to_le_bytes());
    bytes[tail + 14..tail + 16].copy_from_slice(&revision.to_le_bytes());
    c.mem().wr(out, &bytes[..tail + 16])?;
    Flow::void()
}

fn get_logical_processor_information(c: &mut Ctx) -> ApiResult {
    let (output, length) = (c.ptr(0)?, c.ptr(1)?);
    if length == 0 {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    // Keep the HLE API's established relationship order.
    let relationships = [
        RELATION_PROCESSOR_CORE,
        RELATION_NUMA_NODE,
        RELATION_PROCESSOR_PACKAGE,
    ];
    let (records, stride) = legacy_topology_records(c.arch(), relationships);
    let required = (stride * relationships.len()) as u32;
    if c.mem().u32(length)? < required {
        c.mem().w32(length, required)?;
        return c.fail(ERROR_INSUFFICIENT_BUFFER, 0);
    }
    if output == 0 || output % 4 != 0 {
        return c.fail(ERROR_NOACCESS, 0);
    }
    let bytes = &records[..required as usize];
    if let Err(fault) = c.mem().wr(output, bytes) {
        c.p.vm.take_guard(fault.addr);
        return c.fail(ERROR_NOACCESS, 0);
    }
    c.mem().w32(length, required)?;
    Flow::bool(true)
}

fn system_directory_w(c: &mut Ctx) -> ApiResult {
    let directory: Vec<u16> = super::super::loader::system_dir(c.arch())
        .encode_utf16()
        .collect();
    write_directory_w(c, &directory)
}

fn system_windows_directory_w(c: &mut Ctx) -> ApiResult {
    let directory = c
        .mem()
        .wstr(KUSER_SHARED_DATA + kuser::NT_SYSTEM_ROOT, 260)?;
    write_directory_w(c, &directory)
}

fn write_directory_w(c: &mut Ctx, directory: &[u16]) -> ApiResult {
    let (out, capacity) = (c.ptr(0)?, c.u32(1)? as usize);
    if capacity <= directory.len() {
        return Flow::ret(directory.len() as u64 + 1);
    }
    c.mem().put_wstr(out, directory)?;
    Flow::ret(directory.len() as u64)
}

// The PF_* indices from winnt.h that this implementation answers.
const PF_COMPARE_EXCHANGE_DOUBLE: u32 = 2;
const PF_MMX_INSTRUCTIONS_AVAILABLE: u32 = 3;
const PF_XMMI_INSTRUCTIONS_AVAILABLE: u32 = 6;
const PF_3DNOW_INSTRUCTIONS_AVAILABLE: u32 = 7;
const PF_RDTSC_INSTRUCTION_AVAILABLE: u32 = 8;
const PF_PAE_ENABLED: u32 = 9;
const PF_XMMI64_INSTRUCTIONS_AVAILABLE: u32 = 10;
const PF_NX_ENABLED: u32 = 12;
const PF_SSE3_INSTRUCTIONS_AVAILABLE: u32 = 13;
const PF_COMPARE_EXCHANGE128: u32 = 14;
const PF_XSAVE_ENABLED: u32 = 17;
const PF_ARM_VFP_32_REGISTERS_AVAILABLE: u32 = 18;
const PF_ARM_NEON_INSTRUCTIONS_AVAILABLE: u32 = 19;
const PF_FASTFAIL_AVAILABLE: u32 = 23;
const PF_ARM_DIVIDE_INSTRUCTION_AVAILABLE: u32 = 24;
const PF_ARM_64BIT_LOADSTORE_ATOMIC: u32 = 25;
const PF_ARM_FMAC_INSTRUCTIONS_AVAILABLE: u32 = 27;
const PF_RDRAND_INSTRUCTION_AVAILABLE: u32 = 28;
const PF_ARM_V8_INSTRUCTIONS_AVAILABLE: u32 = 29;
const PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE: u32 = 30;
const PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE: u32 = 31;
const PF_RDTSCP_INSTRUCTION_AVAILABLE: u32 = 32;
const PF_RDPID_INSTRUCTION_AVAILABLE: u32 = 33;
const PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE: u32 = 34;
const PF_SSSE3_INSTRUCTIONS_AVAILABLE: u32 = 36;
const PF_SSE4_1_INSTRUCTIONS_AVAILABLE: u32 = 37;
const PF_SSE4_2_INSTRUCTIONS_AVAILABLE: u32 = 38;
const PF_AVX_INSTRUCTIONS_AVAILABLE: u32 = 39;
const PF_AVX2_INSTRUCTIONS_AVAILABLE: u32 = 40;
const PF_AVX512F_INSTRUCTIONS_AVAILABLE: u32 = 41;

/// Seconds between 1601-01-01 (the FILETIME epoch) and 1970-01-01.

fn bit(value: u32, index: u32) -> bool {
    value & (1 << index) != 0
}

/// The answer for an x86 or x64 guest, from `cpuid(leaf, subleaf)`.
pub(super) fn x86_feature(
    feature: u32,
    x64: bool,
    cpuid: impl Fn(u32, u32) -> (u32, u32, u32, u32),
) -> bool {
    let (_, _, ecx1, edx1) = cpuid(1, 0);
    let (_, ebx7, ecx7, _) = cpuid(7, 0);
    let (_, _, _, edx_ext) = cpuid(0x8000_0001, 0);
    let os_xsave = bit(ecx1, 27);
    let avx = bit(ecx1, 28) && os_xsave;
    match feature {
        PF_COMPARE_EXCHANGE_DOUBLE => bit(edx1, 8),
        PF_MMX_INSTRUCTIONS_AVAILABLE => bit(edx1, 23),
        PF_XMMI_INSTRUCTIONS_AVAILABLE => bit(edx1, 25),
        PF_3DNOW_INSTRUCTIONS_AVAILABLE => bit(edx_ext, 31),
        PF_RDTSC_INSTRUCTION_AVAILABLE => bit(edx1, 4),
        // Windows enforces NX, and PAE with it, on every supported build.
        PF_PAE_ENABLED | PF_NX_ENABLED => true,
        PF_XMMI64_INSTRUCTIONS_AVAILABLE => bit(edx1, 26),
        PF_SSE3_INSTRUCTIONS_AVAILABLE => bit(ecx1, 0),
        PF_COMPARE_EXCHANGE128 => x64 && bit(ecx1, 13),
        PF_XSAVE_ENABLED => bit(ecx1, 26) && os_xsave,
        // `int 0x29` fails fast in this personality, as on Windows 8 and later.
        PF_FASTFAIL_AVAILABLE => true,
        PF_RDRAND_INSTRUCTION_AVAILABLE => bit(ecx1, 30),
        PF_RDTSCP_INSTRUCTION_AVAILABLE => bit(edx_ext, 27),
        PF_RDPID_INSTRUCTION_AVAILABLE => bit(ecx7, 22),
        PF_SSSE3_INSTRUCTIONS_AVAILABLE => bit(ecx1, 9),
        PF_SSE4_1_INSTRUCTIONS_AVAILABLE => bit(ecx1, 19),
        PF_SSE4_2_INSTRUCTIONS_AVAILABLE => bit(ecx1, 20),
        PF_AVX_INSTRUCTIONS_AVAILABLE => avx,
        PF_AVX2_INSTRUCTIONS_AVAILABLE => avx && bit(ebx7, 5),
        PF_AVX512F_INSTRUCTIONS_AVAILABLE => avx && bit(ebx7, 16),
        _ => false,
    }
}

/// The answer for an ARM64 guest: the ARMv8 baseline Windows requires plus
/// what the A64 user CPU implements (FP and Advanced SIMD, AES and SHA,
/// CRC32, and the LSE atomics).
pub(super) fn arm64_feature(feature: u32) -> bool {
    matches!(
        feature,
        PF_ARM_VFP_32_REGISTERS_AVAILABLE
            | PF_ARM_NEON_INSTRUCTIONS_AVAILABLE
            | PF_FASTFAIL_AVAILABLE
            | PF_ARM_DIVIDE_INSTRUCTION_AVAILABLE
            | PF_ARM_64BIT_LOADSTORE_ATOMIC
            | PF_ARM_FMAC_INSTRUCTIONS_AVAILABLE
            | PF_ARM_V8_INSTRUCTIONS_AVAILABLE
            | PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE
            | PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE
            | PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE
    )
}

pub(super) fn is_processor_feature_present(c: &mut Ctx) -> ApiResult {
    let feature = c.u32(0)?;
    Flow::bool(processor_feature_present(&c.t.cpu, feature))
}

/// One guest CPU policy for the API, shared-data bytes, and extended bitmap.
/// Unrecognized indices, including the currently unadvertised extended
/// features 64 and above, are false. Never import host CPU capabilities.
pub(crate) fn processor_feature_present(cpu: &WinCpu, feature: u32) -> bool {
    match cpu {
        WinCpu::X86(cpu, arch) => {
            let vcpu = cpu.vcpu();
            x86_feature(feature, *arch == WinArch::X64, |leaf, sub| {
                vcpu.cpuid(leaf, sub)
            })
        }
        WinCpu::Arm64(_) => arm64_feature(feature),
        WinCpu::Arm64Ec(ec) => {
            x86_feature(feature, true, |leaf, sub| ec.x64().vcpu().cpuid(leaf, sub))
        }
    }
}

pub(super) use super::super::nt::time::file_time;

fn system_time_as_file_time(c: &mut Ctx) -> ApiResult {
    let out = c.ptr(0)?;
    let name = c.api.name;
    let (seconds, nanoseconds) =
        rax_user_core::clock::read(rax_user_core::clock::HostClock::Realtime)
            .map_err(|error| ApiErr::Internal(format!("{name}: {error}")))?;
    let ticks = file_time(seconds, nanoseconds)
        .ok_or_else(|| ApiErr::Internal(format!("{name}: the host clock is before 1601")))?;
    c.mem().w64(out, ticks)?;
    Flow::void()
}

#[cfg(test)]
mod tests;
