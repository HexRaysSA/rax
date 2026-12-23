//! Win32 process, virtual-memory, heap, loader, console, and TLS services.

use super::super::abi::layout::offsets;
use super::super::heap::{HEAP_GENERATE_EXCEPTIONS, HeapError};
use super::super::hle::{ApiErr, ApiResult, Archs, Arg::*, Conv::Stdcall, Ctx, Export, Flow};
use super::super::memory::Mem;
use super::super::nt::error::*;

mod error_mode;

/// Appended separately so existing synthetic ordinals remain stable.
pub(super) static ERROR_MODE_EXPORTS: &[Export] = &[
    Export::func("GetErrorMode", Stdcall, &[], error_mode::get),
    Export::func("SetErrorMode", Stdcall, &[I32], error_mode::set),
];

pub(super) static FAIL_FAST_EXPORTS: &[Export] = &[Export::func(
    "RaiseFailFastException",
    Stdcall,
    &[Ptr, Ptr, I32],
    raise_fail_fast_exception,
)];

pub(super) static FAIL_FAST_FORWARDS: &[Export] = &[Export::forward(
    "RaiseFailFastException",
    "KERNELBASE.RaiseFailFastException",
)];

pub(super) static PROCESS_WRITE_BARRIER_EXPORTS: &[Export] = &[Export::func(
    "FlushProcessWriteBuffers",
    Stdcall,
    &[],
    super::native::flush_process_write_buffers,
)];

pub(super) static PROCESS_SESSION_EXPORTS: &[Export] = &[Export::func(
    "ProcessIdToSessionId",
    Stdcall,
    &[I32, Ptr],
    process_id_to_session_id,
)];

pub(super) static PROCESS_SESSION_FORWARDS: &[Export] = &[Export::forward(
    "ProcessIdToSessionId",
    "KERNELBASE.ProcessIdToSessionId",
)];

pub(super) static NTDLL_LAST_ERROR_EXPORTS: &[Export] = &[
    Export::func("RtlGetLastWin32Error", Stdcall, &[], get_last_error),
    Export::func("RtlSetLastWin32Error", Stdcall, &[I32], set_last_error),
];

pub(super) static STARTUP_INFO_EXPORTS: &[Export] = &[Export::func(
    "GetStartupInfoW",
    Stdcall,
    &[Ptr],
    get_startup_info_w,
)];

pub(super) static EXPORTS: &[Export] = &[
    Export::func("ExitProcess", Stdcall, &[I32], exit_process),
    Export::func("ExitThread", Stdcall, &[I32], exit_thread),
    Export::func("TerminateProcess", Stdcall, &[Ptr, I32], terminate_process),
    Export::func("GetLastError", Stdcall, &[], get_last_error),
    Export::func("SetLastError", Stdcall, &[I32], set_last_error),
    Export::func("GetCurrentProcess", Stdcall, &[], current_process),
    Export::func("GetCurrentThread", Stdcall, &[], current_thread),
    Export::func("GetCurrentProcessId", Stdcall, &[], process_id),
    Export::func("GetCurrentThreadId", Stdcall, &[], thread_id),
    Export::func(
        "VirtualAlloc",
        Stdcall,
        &[Ptr, Ptr, I32, I32],
        virtual_alloc,
    ),
    Export::func("VirtualFree", Stdcall, &[Ptr, Ptr, I32], virtual_free),
    Export::func(
        "VirtualProtect",
        Stdcall,
        &[Ptr, Ptr, I32, Ptr],
        virtual_protect,
    ),
    Export::func("VirtualQuery", Stdcall, &[Ptr, Ptr, Ptr], virtual_query),
    Export::func(
        "FlushInstructionCache",
        Stdcall,
        &[Ptr, Ptr, Ptr],
        flush_icache,
    ),
    Export::func("GetProcessHeap", Stdcall, &[], process_heap),
    Export::func("HeapCreate", Stdcall, &[I32, Ptr, Ptr], heap_create),
    Export::func("HeapDestroy", Stdcall, &[Ptr], heap_destroy),
    Export::func("HeapAlloc", Stdcall, &[Ptr, I32, Ptr], heap_alloc),
    Export::func("HeapFree", Stdcall, &[Ptr, I32, Ptr], heap_free),
    Export::func("HeapSize", Stdcall, &[Ptr, I32, Ptr], heap_size),
    Export::func("HeapReAlloc", Stdcall, &[Ptr, I32, Ptr, Ptr], heap_realloc),
    Export::func("GetStdHandle", Stdcall, &[I32], get_std_handle),
    Export::func("SetStdHandle", Stdcall, &[I32, Ptr], set_std_handle),
    Export::func("GetCommandLineW", Stdcall, &[], command_line_w),
    Export::func("GetCommandLineA", Stdcall, &[], command_line_a),
    Export::func("TlsAlloc", Stdcall, &[], tls_alloc),
    Export::func("TlsFree", Stdcall, &[I32], tls_free),
    Export::func("TlsGetValue", Stdcall, &[I32], tls_get),
    Export::func("TlsSetValue", Stdcall, &[I32, Ptr], tls_set),
    Export::func("GetTickCount", Stdcall, &[], tick_count),
    Export::func("GetTickCount64", Stdcall, &[], tick_count64),
    Export::func(
        "QueryPerformanceCounter",
        Stdcall,
        &[Ptr],
        performance_counter,
    ),
    Export::func(
        "QueryPerformanceFrequency",
        Stdcall,
        &[Ptr],
        performance_frequency,
    ),
    Export::func("IsDebuggerPresent", Stdcall, &[], is_debugger_present),
    Export::func(
        "RaiseException",
        Stdcall,
        &[I32, I32, I32, Ptr],
        raise_exception,
    ),
    Export::func("SetUnhandledExceptionFilter", Stdcall, &[Ptr], set_filter),
    Export::func("AddVectoredExceptionHandler", Stdcall, &[I32, Ptr], add_veh),
    Export::func(
        "RemoveVectoredExceptionHandler",
        Stdcall,
        &[Ptr],
        remove_veh,
    ),
];

/// Appended after the existing KERNEL32/KERNELBASE export tables so their
/// synthetic ordinals and function trap slots retain their previous indices.
pub(super) static VCH_EXPORTS: &[Export] = &[
    Export::func("AddVectoredContinueHandler", Stdcall, &[I32, Ptr], add_vch),
    Export::func("RemoveVectoredContinueHandler", Stdcall, &[Ptr], remove_vch),
];

/// Public PE32 x86 `KERNEL32!RtlUnwind`; not implicitly exposed by KERNELBASE.
pub(super) static X86_SEH_EXPORTS: &[Export] = &[Export::func(
    "RtlUnwind",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr],
    crate::seh::x86::rtl_unwind,
)
.only(Archs::X86)];

fn exit_process(c: &mut Ctx) -> ApiResult {
    Ok(Flow::ExitProcess(c.u32(0)?))
}
fn exit_thread(c: &mut Ctx) -> ApiResult {
    Ok(Flow::ExitThread(c.u32(0)?))
}
fn terminate_process(c: &mut Ctx) -> ApiResult {
    let (handle, code) = (c.ptr(0)?, c.u32(1)?);
    if handle == c.arch().ptr(u64::MAX) {
        return Ok(Flow::TerminateProcess(code));
    }
    match c.p.objects.get(handle) {
        Some(super::super::objects::Object::Process { pid, exit_code }) if *pid == c.p.pid => {
            if exit_code.is_some() || c.p.objects.access(handle).unwrap_or(0) & 1 == 0 {
                return c.fail(ERROR_ACCESS_DENIED, 0);
            }
            Ok(Flow::TerminateProcess(code))
        }
        _ => c.fail(ERROR_INVALID_HANDLE, 0),
    }
}
fn get_last_error(c: &mut Ctx) -> ApiResult {
    Flow::ret(u64::from(c.last_error()?))
}
fn set_last_error(c: &mut Ctx) -> ApiResult {
    c.set_last_error(c.u32(0)?)?;
    Flow::void()
}
fn current_process(_: &mut Ctx) -> ApiResult {
    Flow::ret(u64::MAX)
}
fn current_thread(_: &mut Ctx) -> ApiResult {
    Flow::ret(u64::MAX - 1)
}
fn process_id(c: &mut Ctx) -> ApiResult {
    Flow::ret(u64::from(c.p.pid))
}
fn process_id_to_session_id(c: &mut Ctx) -> ApiResult {
    let (pid, output) = (c.u32(0)?, c.ptr(1)?);
    if output == 0 {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    let session = if pid == c.p.pid {
        c.mem().u32(c.p.peb + offsets(c.arch()).peb_session_id)?
    } else if let Some(session) = c.p.children.with_process(pid, |child| {
        child.objects.wnf_queries().map_or(0, |q| q.session)
    }) {
        session
    } else {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    };
    c.mem().w32(output, session)?;
    Flow::bool(true)
}
fn thread_id(c: &mut Ctx) -> ApiResult {
    Flow::ret(u64::from(c.t.tid))
}
fn virtual_alloc(c: &mut Ctx) -> ApiResult {
    let (base, size, flags, protect) = (c.ptr(0)?, c.ptr(1)?, c.u32(2)?, c.u32(3)?);
    match c
        .p
        .vm
        .allocate((base != 0).then_some(base), size, flags, protect)
    {
        Ok((addr, _)) => Flow::ret(addr),
        Err(e) => c.fail(super::super::nt::status_to_error(e.status()), 0),
    }
}
fn virtual_free(c: &mut Ctx) -> ApiResult {
    let (base, size, flags) = (c.ptr(0)?, c.ptr(1)?, c.u32(2)?);
    match c.p.vm.free(base, size, flags) {
        Ok(_) => Flow::bool(true),
        Err(e) => c.fail(super::super::nt::status_to_error(e.status()), 0),
    }
}
fn virtual_protect(c: &mut Ctx) -> ApiResult {
    let (addr, size, protect, old) = (c.ptr(0)?, c.ptr(1)?, c.u32(2)?, c.ptr(3)?);
    // Validate the output before mutating page protections.
    let bytes = c.mem().bytes(old, 4)?;
    c.mem().wr(old, &bytes)?;
    match c.p.vm.protect(addr, size, protect) {
        Ok(value) => {
            c.mem().w32(old, value)?;
            Flow::bool(true)
        }
        Err(e) => c.fail(super::super::nt::status_to_error(e.status()), 0),
    }
}
fn virtual_query(c: &mut Ctx) -> ApiResult {
    let (addr, out, len) = (c.ptr(0)?, c.ptr(1)?, c.ptr(2)?);
    let size = if c.arch().is64() { 48 } else { 28 };
    if len < size {
        return c.fail(ERROR_BAD_LENGTH, 0);
    }
    let Some(r) = c.p.vm.query(addr) else {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    };
    let mut bytes = vec![0; size as usize];
    let mut put = |off: usize, value: u64, width: usize| {
        bytes[off..off + width].copy_from_slice(&value.to_le_bytes()[..width])
    };
    if c.arch().is64() {
        put(0, r.base, 8);
        put(8, r.allocation_base, 8);
        put(16, r.allocation_protect.into(), 4);
        put(24, r.size, 8);
        put(32, r.state.into(), 4);
        put(36, r.protect.into(), 4);
        put(40, r.kind.into(), 4);
    } else {
        put(0, r.base, 4);
        put(4, r.allocation_base, 4);
        put(8, r.allocation_protect.into(), 4);
        put(12, r.size, 4);
        put(16, r.state.into(), 4);
        put(20, r.protect.into(), 4);
        put(24, r.kind.into(), 4);
    }
    c.mem().wr(out, &bytes)?;
    Flow::ret(size)
}
fn flush_icache(c: &mut Ctx) -> ApiResult {
    super::native::instruction_cache::win32(c)
}
fn process_heap(c: &mut Ctx) -> ApiResult {
    Flow::ret(c.p.process_heap)
}
fn heap_create(c: &mut Ctx) -> ApiResult {
    let (flags, initial, maximum) = (c.u32(0)?, c.ptr(1)?, c.ptr(2)?);
    match c.p.heaps.create(&mut c.p.vm, flags, initial, maximum) {
        Some(handle) => Flow::ret(handle),
        None => c.fail(ERROR_NOT_ENOUGH_MEMORY, 0),
    }
}
fn heap_destroy(c: &mut Ctx) -> ApiResult {
    let handle = c.ptr(0)?;
    if handle == c.p.process_heap {
        return c.fail(ERROR_INVALID_HANDLE, 0);
    }
    Flow::bool(c.p.heaps.destroy(&mut c.p.vm, handle))
}
fn heap_alloc(c: &mut Ctx) -> ApiResult {
    let (handle, flags, size) = (c.ptr(0)?, c.u32(1)?, c.ptr(2)?);
    let result =
        c.p.heaps
            .alloc_checked(&mut c.p.vm, handle, size, flags & 8 != 0);
    match result {
        Ok(addr) => Flow::ret(addr),
        Err(HeapError::MemoryFault(fault)) => Err(fault.into()),
        Err(HeapError::BadHeap | HeapError::BadBlock) => Ok(Flow::TerminateProcess(
            super::super::nt::status::STATUS_HEAP_CORRUPTION,
        )),
        Err(HeapError::NoMemory) => heap_failure(c, handle, flags),
    }
}

pub(super) static NTDLL_HEAP_EXPORTS: &[Export] = &[
    Export::func("RtlAllocateHeap", Stdcall, &[Ptr, I32, Ptr], heap_alloc),
    Export::func("RtlFreeHeap", Stdcall, &[Ptr, I32, Ptr], heap_free),
    Export::func("RtlSizeHeap", Stdcall, &[Ptr, I32, Ptr], heap_size),
    Export::func(
        "RtlReAllocateHeap",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr],
        heap_realloc,
    ),
];

pub(super) static LOCAL_MEMORY_EXPORTS: &[Export] = &[
    Export::func("LocalAlloc", Stdcall, &[I32, Ptr], local_alloc),
    Export::func("LocalFree", Stdcall, &[Ptr], fixed_memory_free),
];

pub(super) static GLOBAL_MEMORY_EXPORTS: &[Export] = &[
    Export::func("GlobalAlloc", Stdcall, &[I32, Ptr], global_alloc),
    Export::func("GlobalFree", Stdcall, &[Ptr], fixed_memory_free),
];

fn local_alloc(c: &mut Ctx) -> ApiResult {
    let (flags, size) = (c.u32(0)?, c.ptr(1)?);
    fixed_memory_alloc(c, flags, size, 0x0f72)
}

fn global_alloc(c: &mut Ctx) -> ApiResult {
    let (flags, size) = (c.u32(0)?, c.ptr(1)?);
    fixed_memory_alloc(c, flags, size.max(1), 0x7f72)
}

fn fixed_memory_alloc(c: &mut Ctx, flags: u32, size: u64, valid_flags: u32) -> ApiResult {
    const MOVEABLE: u32 = 0x2;
    const ZEROINIT: u32 = 0x40;
    if flags & !valid_flags != 0 {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    if flags & MOVEABLE != 0 {
        return Err(c.unsupported(format!("{} movable handles", c.api.name)));
    }
    let heap = c.p.process_heap;
    match c
        .p
        .heaps
        .alloc_checked(&mut c.p.vm, heap, size, flags & ZEROINIT != 0)
    {
        Ok(address) => Flow::ret(address),
        Err(HeapError::MemoryFault(fault)) => Err(fault.into()),
        Err(_) => c.fail(ERROR_NOT_ENOUGH_MEMORY, 0),
    }
}

fn fixed_memory_free(c: &mut Ctx) -> ApiResult {
    let address = c.ptr(0)?;
    if address == 0 || c.p.heaps.free(c.p.process_heap, address).is_ok() {
        return Flow::ret(0);
    }
    c.fail(ERROR_INVALID_HANDLE, address)
}

fn heap_failure(c: &mut Ctx, heap: u64, flags: u32) -> ApiResult {
    if (flags | c.p.heaps.flags(heap).unwrap_or(0)) & HEAP_GENERATE_EXCEPTIONS != 0 {
        Ok(Flow::Raise(super::super::context::ExceptionRecord::new(
            super::super::nt::status::STATUS_NO_MEMORY,
            0,
            Vec::new(),
        )))
    } else {
        // HeapAlloc/HeapReAlloc do not set the calling thread's last error.
        Flow::ret(0)
    }
}
fn heap_free(c: &mut Ctx) -> ApiResult {
    let (heap, addr) = (c.ptr(0)?, c.ptr(2)?);
    if addr == 0 {
        return Flow::bool(true);
    }
    match c.p.heaps.free(heap, addr) {
        Ok(()) => Flow::bool(true),
        Err(_) => Ok(Flow::TerminateProcess(
            super::super::nt::status::STATUS_HEAP_CORRUPTION,
        )),
    }
}
fn heap_size(c: &mut Ctx) -> ApiResult {
    let (heap, addr) = (c.ptr(0)?, c.ptr(2)?);
    Flow::ret(c.p.heaps.size(heap, addr).unwrap_or(u64::MAX))
}
fn heap_realloc(c: &mut Ctx) -> ApiResult {
    let (heap, flags, addr, size) = (c.ptr(0)?, c.u32(1)?, c.ptr(2)?, c.ptr(3)?);
    match c.p.heaps.realloc(
        &mut c.p.vm,
        heap,
        addr,
        size,
        flags & 0x10 != 0,
        flags & 8 != 0,
    ) {
        Ok(value) => Flow::ret(value),
        Err(HeapError::MemoryFault(fault)) => Err(fault.into()),
        Err(HeapError::BadHeap | HeapError::BadBlock) => Ok(Flow::TerminateProcess(
            super::super::nt::status::STATUS_HEAP_CORRUPTION,
        )),
        Err(HeapError::NoMemory) => heap_failure(c, heap, flags),
    }
}
fn std_offset(c: &Ctx, value: u32) -> Option<u64> {
    let o = offsets(c.arch());
    match value {
        0xFFFF_FFF6 => Some(o.pp_std_input),
        0xFFFF_FFF5 => Some(o.pp_std_output),
        0xFFFF_FFF4 => Some(o.pp_std_error),
        _ => None,
    }
}
fn get_std_handle(c: &mut Ctx) -> ApiResult {
    let value = c.u32(0)?;
    let Some(off) = std_offset(c, value) else {
        return c.fail(ERROR_INVALID_PARAMETER, u64::MAX);
    };
    Flow::ret(c.read_ptr(c.p.current_parameters()? + off)?)
}
fn set_std_handle(c: &mut Ctx) -> ApiResult {
    let (value, handle) = (c.u32(0)?, c.ptr(1)?);
    let Some(off) = std_offset(c, value) else {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    };
    c.write_ptr(c.p.current_parameters()? + off, handle)?;
    Flow::bool(true)
}
fn get_startup_info_w(c: &mut Ctx) -> ApiResult {
    let output = c.ptr(0)?;
    let params = c.p.current_parameters()?;
    let layout = offsets(c.arch());
    let width = c.psize();
    params
        .checked_add(layout.pp_runtime_data + 2 * width - 1)
        .filter(|&last| c.arch().ptr(last) == last)
        .ok_or(super::super::memory::MemFault {
            addr: params,
            write: false,
        })?;
    let scalar = 4 * width;
    let tail = (scalar + 36).next_multiple_of(width);
    let size = tail + 4 * width;
    c.mem().w32(output, size as u32)?;
    // STARTUPINFOW stores the three live UNICODE_STRING buffer pointers.
    for (i, off) in [
        layout.pp_shell_info,
        layout.pp_desktop_info,
        layout.pp_window_title,
    ]
    .into_iter()
    .enumerate()
    {
        c.write_ptr(
            output + (i as u64 + 1) * width,
            c.read_ptr(params + off + width)?,
        )?;
    }
    // Seven consecutive ULONGs in RTL_USER_PROCESS_PARAMETERS precede WindowFlags.
    for i in 0..7 {
        let value = c.mem().u32(params + layout.pp_window_flags - (7 - i) * 4)?;
        c.mem().w32(output + scalar + i * 4, value)?;
    }
    let flags = c.mem().u32(params + layout.pp_window_flags)?;
    c.mem().w32(output + scalar + 28, flags)?;
    c.mem().w16(
        output + scalar + 32,
        c.mem().u16(params + layout.pp_show_window_flags)?,
    )?;
    c.mem().w16(
        output + scalar + 34,
        c.mem().u16(params + layout.pp_runtime_data)?,
    )?;
    c.write_ptr(
        output + tail,
        c.read_ptr(params + layout.pp_runtime_data + width)?,
    )?;
    if flags & 0x700 != 0 {
        // STARTF_USESTDHANDLES, STARTF_USEHOTKEY and STARTF_SHELLPRIVATE.
        for (i, off) in [
            layout.pp_std_input,
            layout.pp_std_output,
            layout.pp_std_error,
        ]
        .into_iter()
        .enumerate()
        {
            c.write_ptr(
                output + tail + (i as u64 + 1) * width,
                c.read_ptr(params + off)?,
            )?;
        }
    }
    Flow::void()
}

fn command_line_w(c: &mut Ctx) -> ApiResult {
    Flow::ret(
        c.read_ptr(c.p.current_parameters()? + offsets(c.arch()).pp_command_line + c.psize())?,
    )
}
fn command_line_a(c: &mut Ctx) -> ApiResult {
    if let Some(address) = c.p.ansi_command_line {
        return Flow::ret(address);
    }
    let address =
        c.read_ptr(c.p.current_parameters()? + offsets(c.arch()).pp_command_line + c.psize())?;
    let wide = c.mem().wstr(address, 32768)?;
    // The personality's named process ACP profile is Windows-1252 best fit.
    let bytes = super::crt::startup::encode_process_ansi(&wide);
    let Some(out) =
        c.p.heaps
            .alloc(&mut c.p.vm, c.p.process_heap, bytes.len() as u64 + 1, false)
    else {
        return c.fail(ERROR_NOT_ENOUGH_MEMORY, 0);
    };
    if let Err(fault) = c.mem().put_cstr(out, &bytes) {
        // A committed heap free block can retain guest-changed protection.
        // Do not publish or leak the block when that write faults.
        c.p.heaps.free(c.p.process_heap, out).map_err(|error| {
            ApiErr::Internal(format!("GetCommandLineA heap rollback failed: {error:?}"))
        })?;
        return Err(fault.into());
    }
    c.p.ansi_command_line = Some(out);
    Flow::ret(out)
}
fn tls_alloc(c: &mut Ctx) -> ApiResult {
    Flow::ret(c.p.tls.alloc().map_or(0xFFFF_FFFF, u64::from))
}
/// TLS array addressing follows the guest pointer width. x86 effective-address
/// addition wraps at 32 bits; a wrapped address is still checked by Mem, even
/// when it is zero. On 64-bit guests overflow is an inaccessible address, not
/// a host integer overflow. `write` describes the subsequent slot access.
fn tls_expansion_address(
    arch: super::super::arch::WinArch,
    array: u64,
    slot: u32,
    write: bool,
) -> Result<u64, super::super::memory::MemFault> {
    let fault = super::super::memory::MemFault {
        addr: u64::MAX,
        write,
    };
    let offset = u64::from(slot.checked_sub(64).ok_or(fault)?) * arch.ptr_size();
    if arch == super::super::arch::WinArch::X86 {
        Ok(u64::from((array as u32).wrapping_add(offset as u32)))
    } else {
        array.checked_add(offset).ok_or(fault)
    }
}

fn tls_slot(
    c: &mut Ctx,
    slot: u32,
    allocate: bool,
    write: bool,
) -> Result<Option<u64>, super::super::hle::ApiErr> {
    let o = offsets(c.arch());
    if slot < 64 {
        return Ok(Some(c.t.teb + o.teb_tls_slots + u64::from(slot) * o.ptr));
    }
    let pointer = c.t.teb + o.teb_tls_expansion_slots;
    let mut array = c.read_ptr(pointer)?;
    if array == 0 && allocate {
        // Host-tracked addresses, not mutable guest TLS pointers, determine
        // thread teardown. Reserve tracking capacity before publication.
        c.t.tls_blocks.try_reserve(1).map_err(|_| {
            super::super::hle::ApiErr::Raise(super::super::context::ExceptionRecord::new(
                super::super::nt::status::STATUS_NO_MEMORY,
                c.entry_pc,
                vec![],
            ))
        })?;
        array =
            c.p.heaps
                .alloc_checked(&mut c.p.vm, c.p.process_heap, 1024 * o.ptr, true)
                .map_err(|error| match error {
                    HeapError::MemoryFault(fault) => super::super::hle::ApiErr::Fault(fault),
                    HeapError::NoMemory => super::super::hle::ApiErr::Raise(
                        super::super::context::ExceptionRecord::new(
                            super::super::nt::status::STATUS_NO_MEMORY,
                            c.entry_pc,
                            vec![],
                        ),
                    ),
                    _ => super::super::hle::ApiErr::Internal("invalid process heap for TLS".into()),
                })?;
        if let Err(fault) = c.write_ptr(pointer, array) {
            // This block has not been published to the guest TEB or any
            // other TLS owner. Keep a failed publication from leaking it.
            let _ = c.p.heaps.free(c.p.process_heap, array);
            return Err(fault.into());
        }
        c.t.tls_blocks.push(array);
    }
    Ok(if array == 0 {
        None
    } else {
        Some(tls_expansion_address(c.arch(), array, slot, write)?)
    })
}
fn tls_free(c: &mut Ctx) -> ApiResult {
    let slot = c.u32(0)?;
    if !c.p.tls.free(slot) {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    let o = offsets(c.arch());
    if let Some(address) = tls_slot(c, slot, false, true)? {
        c.write_ptr(address, 0)?;
    }
    for thread in c.p.threads.values() {
        let address = if slot < 64 {
            Some(thread.teb + o.teb_tls_slots + u64::from(slot) * o.ptr)
        } else {
            let array = c.read_ptr(thread.teb + o.teb_tls_expansion_slots)?;
            if array == 0 {
                None
            } else {
                Some(tls_expansion_address(c.arch(), array, slot, true)?)
            }
        };
        if let Some(address) = address {
            c.write_ptr(address, 0)?;
        }
    }
    Flow::bool(true)
}
fn tls_get(c: &mut Ctx) -> ApiResult {
    let slot = c.u32(0)?;
    if !c.p.tls.allocated(slot) {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    let value = match tls_slot(c, slot, false, false)? {
        None => 0,
        Some(address) => c.read_ptr(address)?,
    };
    c.set_last_error(0)?;
    Flow::ret(value)
}
fn tls_set(c: &mut Ctx) -> ApiResult {
    let (slot, value) = (c.u32(0)?, c.ptr(1)?);
    if !c.p.tls.allocated(slot) {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    let address = tls_slot(c, slot, true, true)?.ok_or_else(|| {
        super::super::hle::ApiErr::Internal("TLS expansion allocation was not published".into())
    })?;
    c.write_ptr(address, value)?;
    Flow::bool(true)
}
fn tick_count(c: &mut Ctx) -> ApiResult {
    Flow::ret(c.p.uptime_ms() as u32 as u64)
}
fn tick_count64(c: &mut Ctx) -> ApiResult {
    Flow::ret64(c.p.uptime_ms())
}
fn performance_counter(c: &mut Ctx) -> ApiResult {
    let out = c.ptr(0)?;
    let counter =
        c.p.performance_clock
            .counter(c.p.start_time)
            .map_err(|error| c.unsupported(format!("performance clock: {error}")))?;
    c.mem().w64(out, counter)?;
    Flow::bool(true)
}
fn performance_frequency(c: &mut Ctx) -> ApiResult {
    let out = c.ptr(0)?;
    c.mem().w64(out, c.p.performance_clock.frequency())?;
    Flow::bool(true)
}
fn is_debugger_present(_: &mut Ctx) -> ApiResult {
    Flow::bool(false)
}

pub(super) static DEBUG_STRING_EXPORTS: &[Export] = &[Export::func(
    "OutputDebugStringA",
    Stdcall,
    &[Ptr],
    output_debug_string_a,
)];

pub(super) static DEBUG_STRING_FORWARDS: &[Export] = &[Export::forward(
    "OutputDebugStringA",
    "KERNELBASE.OutputDebugStringA",
)];

fn output_debug_string_a(c: &mut Ctx) -> ApiResult {
    let address = c.ptr(0)?;
    let observer = tracing::enabled!(target: "rax::windows::debug_string", tracing::Level::DEBUG);
    // An optional diagnostic observer must not introduce guest faults.
    if address != 0
        && (c.p.cfg.trace || observer)
        && let Ok(bytes) = c.mem().cstr(address, 4096)
    {
        let message = String::from_utf8_lossy(&bytes);
        if c.p.cfg.trace {
            eprintln!("[{:04x}] debugger message {message:?}", c.t.tid);
        }
        tracing::debug!(target: "rax::windows::debug_string", %message);
    }
    Flow::void()
}
fn raise_exception(c: &mut Ctx) -> ApiResult {
    let (code, flags, count, args) = (c.u32(0)?, c.u32(1)?, c.u32(2)?, c.ptr(3)?);
    if count > 15 {
        return c.fail(ERROR_INVALID_PARAMETER, 0);
    }
    let mut values = Vec::new();
    for i in 0..count {
        values.push(c.read_ptr(args + u64::from(i) * c.psize())?);
    }
    let mut record = super::super::context::ExceptionRecord::new(code, c.entry_pc + 8, values);
    record.flags = flags & 1;
    Ok(Flow::Raise(record))
}
fn raise_fail_fast_exception(c: &mut Ctx) -> ApiResult {
    use super::super::context::EXCEPTION_NONCONTINUABLE;
    use super::super::nt::status::STATUS_FAIL_FAST_EXCEPTION;

    let (record, flags) = (c.ptr(0)?, c.u32(2)?);
    let code = if record == 0 {
        STATUS_FAIL_FAST_EXCEPTION
    } else {
        let code = c.mem().u32(record)?;
        let flags_field = record + 4;
        let exception_flags = c.mem().u32(flags_field)? | EXCEPTION_NONCONTINUABLE;
        c.mem().w32(flags_field, exception_flags)?;
        if flags & 1 != 0 {
            c.write_ptr(record + 8 + c.psize(), c.ret_addr)?;
        }
        code
    };
    // The portable process terminates directly with the exception code.
    // The context and reporting flags apply to an external crash reporter.
    Ok(Flow::TerminateProcess(code))
}
fn set_filter(c: &mut Ctx) -> ApiResult {
    let handler = c.ptr(0)?;
    let prev = std::mem::replace(&mut c.p.seh.unhandled_filter, handler);
    Flow::ret(prev)
}
fn add_veh(c: &mut Ctx) -> ApiResult {
    add_vectored(c, false)
}
fn add_vch(c: &mut Ctx) -> ApiResult {
    add_vectored(c, true)
}
fn add_vectored(c: &mut Ctx, continuing: bool) -> ApiResult {
    let (first, handler) = (c.u32(0)? != 0, c.ptr(1)?);
    if handler == 0 {
        return Flow::ret(0);
    }
    // Handles are opaque guest pointers. Never publish a handle that wraps,
    // truncates on x86, or collides with either registration family.
    let Some(handle) = c.p.seh.next_handle.checked_add(4).filter(|&handle| {
        handle != 0
            && c.arch().ptr(handle) == handle
            && c.p
                .seh
                .veh
                .iter()
                .chain(&c.p.seh.vch)
                .all(|(registered, _)| *registered != handle)
    }) else {
        return Flow::ret(0);
    };
    c.p.seh.next_handle = handle;
    let registrations = if continuing {
        &mut c.p.seh.vch
    } else {
        &mut c.p.seh.veh
    };
    if first {
        registrations.insert(0, (handle, handler));
    } else {
        registrations.push((handle, handler));
    }
    Flow::ret(handle)
}
fn remove_veh(c: &mut Ctx) -> ApiResult {
    remove_vectored(c, false)
}
fn remove_vch(c: &mut Ctx) -> ApiResult {
    remove_vectored(c, true)
}
fn remove_vectored(c: &mut Ctx, continuing: bool) -> ApiResult {
    let handle = c.ptr(0)?;
    let registrations = if continuing {
        &mut c.p.seh.vch
    } else {
        &mut c.p.seh.veh
    };
    let Some(index) = registrations
        .iter()
        .position(|(registered, _)| *registered == handle)
    else {
        return Flow::bool(false);
    };
    registrations.remove(index);
    Flow::bool(true)
}

#[cfg(test)]
mod vch_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hle::{Item, Value};
    use crate::memory::prot;
    use crate::process::{WindowsConfig, WindowsProcess};
    use rax_user_core::mm::PAGE_SIZE;

    #[test]
    fn live_parameter_replacement_controls_win32_startup_information_all_abis() {
        use crate::arch::WinArch;
        for arch in WinArch::ALL {
            let image: &[u8] = match arch {
                WinArch::X86 => {
                    include_bytes!(
                        "../../../../../../tests/fixtures/user/windows/bin/x86/smoke.exe"
                    )
                }
                WinArch::X64 => {
                    include_bytes!(
                        "../../../../../../tests/fixtures/user/windows/bin/x64/smoke.exe"
                    )
                }
                WinArch::Arm64 => {
                    include_bytes!(
                        "../../../../../../tests/fixtures/user/windows/bin/arm64/smoke.exe"
                    )
                }
            };
            let mut config = WindowsConfig::new("old-command.exe", vec![]);
            config.seed = Some(1);
            config.arena_bytes = 64 << 20;
            let mut process = WindowsProcess::spawn_image(config, image.to_vec()).unwrap();
            let p = process.state_mut();
            let o = offsets(arch);
            let original = p.params;
            let header = p.space.bytes(original, o.pp_size as usize).unwrap();
            let replacement = p
                .heaps
                .alloc(&mut p.vm, p.process_heap, o.pp_size + 128, true)
                .unwrap();
            p.space.wr(replacement, &header).unwrap();
            let command = "new-command.exe /d /c exit 37";
            let buffer = replacement + o.pp_size;
            p.space
                .put_wstr(buffer, &command.encode_utf16().collect::<Vec<_>>())
                .unwrap();
            p.space
                .wptr(replacement + o.pp_command_line + o.ptr, o.ptr, buffer)
                .unwrap();
            p.space
                .wptr(p.peb + o.peb_process_parameters, o.ptr, replacement)
                .unwrap();
            p.space
                .wr(original, &vec![0xDD; o.pp_size as usize])
                .unwrap();
            let tid = *p.threads.keys().next().unwrap();
            let mut thread = p.threads.remove(&tid).unwrap();
            let sp = thread.cpu.sp();
            let api = |name| {
                EXPORTS
                    .iter()
                    .chain(STARTUP_INFO_EXPORTS)
                    .find_map(|export| match &export.item {
                        Item::Func(api) if api.name == name => Some(api),
                        _ => None,
                    })
                    .unwrap()
            };
            let mut c = Ctx {
                p,
                t: &mut thread,
                api: api("GetCommandLineW"),
                entry_pc: 0,
                entry_sp: sp,
                ret_addr: 0,
                cursor: sp,
            };
            let integer = |flow| match flow {
                Flow::Ret(Value::Int(value)) => value,
                _ => panic!("integer API result expected"),
            };
            assert_eq!(integer(command_line_w(&mut c).unwrap()), buffer);
            c.api = api("GetCommandLineA");
            let narrow = integer(command_line_a(&mut c).unwrap());
            assert_eq!(
                c.mem().bytes(narrow, command.len() + 1).unwrap(),
                [command.as_bytes(), &[0]].concat()
            );
            for (index, (selector, offset)) in [
                (-10i32, o.pp_std_input),
                (-11, o.pp_std_output),
                (-12, o.pp_std_error),
            ]
            .into_iter()
            .enumerate()
            {
                let handle = 0x1234_0000 + index as u64;
                c.api = api("SetStdHandle");
                for (index, value) in [u64::from(selector as u32), handle].into_iter().enumerate() {
                    match arch {
                        WinArch::X86 => c
                            .mem()
                            .w32(sp + 4 + index as u64 * 4, value as u32)
                            .unwrap(),
                        WinArch::X64 => c.t.cpu.set_gpr([1, 2][index], value),
                        WinArch::Arm64 => c.t.cpu.set_gpr(index, value),
                    }
                }
                assert_eq!(integer(set_std_handle(&mut c).unwrap()), 1);
                assert_eq!(c.read_ptr(replacement + offset).unwrap(), handle);
                c.api = api("GetStdHandle");
                assert_eq!(integer(get_std_handle(&mut c).unwrap()), handle);
            }
            let info =
                c.p.heaps
                    .alloc(&mut c.p.vm, c.p.process_heap, 128, true)
                    .unwrap();
            let (size, flags_offset, show_offset, std_offset) = if arch.is64() {
                (104, 0x3c, 0x40, 0x50)
            } else {
                (68, 0x2c, 0x30, 0x38)
            };
            c.write_ptr(replacement + o.pp_window_title + o.ptr, buffer)
                .unwrap();
            c.mem()
                .w32(replacement + o.pp_show_window_flags, 0xabcd_0042)
                .unwrap();
            c.mem().wr(info, &[0xd7; 104]).unwrap();
            match arch {
                WinArch::X86 => c.mem().w32(sp + 4, info as u32).unwrap(),
                WinArch::X64 => c.t.cpu.set_gpr(1, info),
                WinArch::Arm64 => c.t.cpu.set_gpr(0, info),
            };
            c.api = api("GetStartupInfoW");
            for (flags, expected_input) in
                [(0, arch.ptr(0xd7d7_d7d7_d7d7_d7d7)), (0x101, 0x1234_0000)]
            {
                c.mem().w32(replacement + o.pp_window_flags, flags).unwrap();
                assert!(matches!(
                    get_startup_info_w(&mut c).unwrap(),
                    Flow::Ret(Value::None)
                ));
                assert_eq!(c.mem().u32(info).unwrap(), size);
                assert_eq!(c.read_ptr(info + 3 * o.ptr).unwrap(), buffer);
                assert_eq!(c.mem().u32(info + flags_offset).unwrap(), flags);
                assert_eq!(c.mem().u16(info + show_offset).unwrap(), 0x42);
                assert_eq!(c.read_ptr(info + std_offset).unwrap(), expected_input);
            }
            c.write_ptr(c.p.peb + o.peb_process_parameters, 0).unwrap();
            c.api = api("GetCommandLineW");
            assert!(matches!(command_line_w(&mut c), Err(ApiErr::Fault(_))));
        }
    }

    fn command_line_trial(arch: crate::arch::WinArch, command: &str, expected: &[u8]) {
        use crate::arch::WinArch;
        let image: &[u8] = match arch {
            WinArch::X86 => {
                include_bytes!("../../../../../../tests/fixtures/user/windows/bin/x86/smoke.exe")
            }
            WinArch::X64 => {
                include_bytes!("../../../../../../tests/fixtures/user/windows/bin/x64/smoke.exe")
            }
            WinArch::Arm64 => {
                include_bytes!("../../../../../../tests/fixtures/user/windows/bin/arm64/smoke.exe")
            }
        };
        let mut config = WindowsConfig::new("command-line-test.exe", vec![]);
        config.command_line = Some(command.into());
        config.seed = Some(1);
        config.arena_bytes = 64 << 20;
        let mut process = WindowsProcess::spawn_image(config, image.to_vec()).unwrap();
        let p = process.state_mut();
        let tid = *p.threads.keys().next().unwrap();
        let mut t = p.threads.remove(&tid).unwrap();
        let api = EXPORTS
            .iter()
            .find_map(|export| match &export.item {
                Item::Func(api) if api.name == "GetCommandLineA" => Some(api),
                _ => None,
            })
            .unwrap();
        let sp = t.cpu.sp();
        let mut c = Ctx {
            p,
            t: &mut t,
            api,
            entry_pc: 0,
            entry_sp: sp,
            ret_addr: 0,
            cursor: sp,
        };
        c.set_last_error(0x1234_5678).unwrap();
        let pointer = |flow| match flow {
            Flow::Ret(Value::Int(pointer)) => pointer,
            _ => panic!("GetCommandLineA must return a pointer"),
        };
        let field = c.p.current_parameters().unwrap() + offsets(arch).pp_command_line + c.psize();
        let wide = c.read_ptr(field).unwrap();
        let before = c.p.heaps.blocks(c.p.process_heap);
        c.write_ptr(field, 0).unwrap();
        assert!(matches!(
            command_line_a(&mut c),
            Err(crate::hle::ApiErr::Fault(_))
        ));
        assert!(c.p.ansi_command_line.is_none());
        assert_eq!(c.p.heaps.blocks(c.p.process_heap), before);
        c.write_ptr(field, wide).unwrap();
        let heap = c.p.process_heap;
        let _pad =
            c.p.heaps
                .alloc(&mut c.p.vm, heap, 2 * PAGE_SIZE, false)
                .unwrap();
        let _lower = c.p.heaps.alloc(&mut c.p.vm, heap, 16, false).unwrap();
        let target =
            c.p.heaps
                .alloc(&mut c.p.vm, heap, expected.len() as u64 + 1, false)
                .unwrap();
        let _upper = c.p.heaps.alloc(&mut c.p.vm, heap, 16, false).unwrap();
        assert_ne!(
            target / PAGE_SIZE,
            wide / PAGE_SIZE,
            "{arch}: protected target aliases source"
        );
        c.p.heaps.free(heap, target).unwrap();
        let before = c.p.heaps.blocks(heap);
        c.p.vm
            .protect(target, expected.len() as u64 + 1, prot::NOACCESS)
            .unwrap();
        assert!(matches!(
            command_line_a(&mut c),
            Err(crate::hle::ApiErr::Fault(fault)) if fault.addr == target && fault.write
        ));
        assert!(c.p.ansi_command_line.is_none());
        assert_eq!(
            c.p.heaps.blocks(heap),
            before,
            "{arch}: failed write leaked a block"
        );
        c.p.vm
            .protect(target, expected.len() as u64 + 1, prot::READWRITE)
            .unwrap();
        let first = pointer(command_line_a(&mut c).unwrap());
        assert_eq!(
            first, target,
            "{arch}: retry did not reuse the rolled-back block"
        );
        assert_eq!(
            c.mem().cstr(first, expected.len() + 1).unwrap(),
            expected,
            "{arch}"
        );
        assert_eq!(
            c.mem().bytes(first + expected.len() as u64, 1).unwrap(),
            [0]
        );
        let blocks = c.p.heaps.blocks(c.p.process_heap);
        let second = pointer(command_line_a(&mut c).unwrap());
        assert_eq!(
            second, first,
            "{arch}: process-owned pointer must be stable"
        );
        assert_eq!(
            c.p.heaps.blocks(c.p.process_heap),
            blocks,
            "{arch}: repeated call allocated"
        );
        assert_eq!(c.last_error().unwrap(), 0x1234_5678);
    }

    #[test]
    fn get_command_line_a_ascii_pointer_is_process_owned_all_abis() {
        for arch in crate::arch::WinArch::ALL {
            command_line_trial(arch, "p.exe plain", b"p.exe plain");
        }
    }

    #[test]
    fn get_command_line_a_cp1252_best_fit_all_abis() {
        for arch in crate::arch::WinArch::ALL {
            command_line_trial(
                arch,
                "p.exe \u{0100}\u{FF02}\u{2010}\u{20AC}\u{4E00}",
                b"p.exe A\"-\x80?",
            );
        }
    }

    #[test]
    fn terminate_process_checks_current_handles_and_remains_distinct_from_exit_all_abis() {
        use crate::arch::WinArch;
        use crate::objects::Object;
        for arch in WinArch::ALL {
            let image: &[u8] = match arch {
                WinArch::X86 => {
                    include_bytes!(
                        "../../../../../../tests/fixtures/user/windows/bin/x86/smoke.exe"
                    )
                }
                WinArch::X64 => {
                    include_bytes!(
                        "../../../../../../tests/fixtures/user/windows/bin/x64/smoke.exe"
                    )
                }
                WinArch::Arm64 => {
                    include_bytes!(
                        "../../../../../../tests/fixtures/user/windows/bin/arm64/smoke.exe"
                    )
                }
            };
            let mut config = WindowsConfig::new("terminate-test.exe", vec![]);
            config.seed = Some(1);
            config.arena_bytes = 64 << 20;
            let mut process = WindowsProcess::spawn_image(config, image.to_vec()).unwrap();
            let p = process.state_mut();
            let tid = *p.threads.keys().next().unwrap();
            let mut t = p.threads.remove(&tid).unwrap();
            let sp = t.cpu.sp();
            let current = p.objects.create(Object::Process {
                pid: p.pid,
                exit_code: None,
            });
            let granted = p.objects.open_access(current, false, 1).unwrap();
            let denied = p.objects.open_access(current, false, 0).unwrap();
            let dead = p.objects.insert(Object::Process {
                pid: p.pid,
                exit_code: Some(1),
            });
            let foreign = p.objects.insert(Object::Process {
                pid: p.pid + 1,
                exit_code: None,
            });
            let wrong = p.objects.insert(Object::Event {
                manual: true,
                signaled: 0,
            });
            let api = |name| {
                EXPORTS
                    .iter()
                    .find_map(|e| match &e.item {
                        Item::Func(api) if api.name == name => Some(api),
                        _ => None,
                    })
                    .unwrap()
            };
            for (handle, error) in [
                (arch.ptr(u64::MAX), None),
                (u64::from(granted), None),
                (u64::from(denied), Some(ERROR_ACCESS_DENIED)),
                (u64::from(dead), Some(ERROR_ACCESS_DENIED)),
                (u64::from(foreign), Some(ERROR_INVALID_HANDLE)),
                (u64::from(wrong), Some(ERROR_INVALID_HANDLE)),
                (0, Some(ERROR_INVALID_HANDLE)),
            ] {
                match arch {
                    WinArch::X86 => {
                        p.space.w32(sp + 4, handle as u32).unwrap();
                        p.space.w32(sp + 8, 0xDEAD_BEEF).unwrap();
                    }
                    WinArch::X64 => {
                        t.cpu.set_gpr(1, handle);
                        t.cpu.set_gpr(2, 0xDEAD_BEEF);
                    }
                    WinArch::Arm64 => {
                        t.cpu.set_gpr(0, handle);
                        t.cpu.set_gpr(1, 0xDEAD_BEEF);
                    }
                }
                let mut c = Ctx {
                    p,
                    t: &mut t,
                    api: api("TerminateProcess"),
                    entry_pc: 0,
                    entry_sp: sp,
                    ret_addr: 0,
                    cursor: sp,
                };
                c.set_last_error(0x1234_5678).unwrap();
                let flow = terminate_process(&mut c).unwrap();
                if let Some(error) = error {
                    assert!(matches!(flow, Flow::Ret(Value::Int(0))), "{arch}");
                    assert_eq!(c.last_error().unwrap(), error);
                } else {
                    assert!(
                        matches!(flow, Flow::TerminateProcess(0xDEAD_BEEF)),
                        "{arch}"
                    );
                    assert_eq!(c.last_error().unwrap(), 0x1234_5678);
                }
            }
            match arch {
                WinArch::X86 => p.space.w32(sp + 4, 0xDEAD_BEEF).unwrap(),
                WinArch::X64 => t.cpu.set_gpr(1, 0xDEAD_BEEF),
                WinArch::Arm64 => t.cpu.set_gpr(0, 0xDEAD_BEEF),
            }
            let mut c = Ctx {
                p,
                t: &mut t,
                api: api("ExitProcess"),
                entry_pc: 0,
                entry_sp: sp,
                ret_addr: 0,
                cursor: sp,
            };
            assert!(
                matches!(
                    exit_process(&mut c).unwrap(),
                    Flow::ExitProcess(0xDEAD_BEEF)
                ),
                "{arch}"
            );
            assert!(c.p.exit_code.is_none());
        }
    }

    #[test]
    fn tls_expansion_address_uses_guest_width_and_checked_64_bit_addition() {
        use crate::arch::WinArch;
        use crate::memory::MemFault;

        for write in [false, true] {
            for arch in [WinArch::X64, WinArch::Arm64] {
                assert_eq!(
                    tls_expansion_address(arch, u64::MAX, 65, write),
                    Err(MemFault {
                        addr: u64::MAX,
                        write
                    })
                );
                assert_eq!(
                    tls_expansion_address(arch, 0x10000, 1087, write),
                    Ok(0x11FF8)
                );
            }
            assert_eq!(
                tls_expansion_address(WinArch::X86, 0xFFFF_FFFC, 65, write),
                Ok(0)
            );
            assert_eq!(
                tls_expansion_address(WinArch::X86, 0xFFFF_FFF8, 67, write),
                Ok(4)
            );
        }
    }

    #[test]
    fn forged_tls_pointer_faults_and_failed_expansion_publication_frees_block() {
        use crate::arch::WinArch;
        use crate::hle::ApiErr;
        use crate::memory::{MemFault, prot};

        for arch in WinArch::ALL {
            let image: &[u8] = match arch {
                WinArch::X86 => {
                    include_bytes!(
                        "../../../../../../tests/fixtures/user/windows/bin/x86/smoke.exe"
                    )
                }
                WinArch::X64 => {
                    include_bytes!(
                        "../../../../../../tests/fixtures/user/windows/bin/x64/smoke.exe"
                    )
                }
                WinArch::Arm64 => {
                    include_bytes!(
                        "../../../../../../tests/fixtures/user/windows/bin/arm64/smoke.exe"
                    )
                }
            };
            let mut config = WindowsConfig::new("tls-api-test.exe", Vec::new());
            config.seed = Some(1);
            config.arena_bytes = 64 << 20;
            let mut process = WindowsProcess::spawn_image(config, image.to_vec()).unwrap();
            let p = process.state_mut();
            for slot in 0..=65 {
                assert_eq!(p.tls.alloc(), Some(slot));
            }
            let tid = *p.threads.keys().next().unwrap();
            let mut t = p.threads.remove(&tid).unwrap();
            let api = |name| {
                EXPORTS
                    .iter()
                    .find_map(|export| match &export.item {
                        Item::Func(api) if api.name == name => Some(api),
                        _ => None,
                    })
                    .unwrap()
            };
            let pointer = t.teb + offsets(arch).teb_tls_expansion_slots;
            let forged = if arch == WinArch::X86 {
                0xFFFF_FFFC
            } else {
                u64::MAX
            };
            let fault_addr = if arch == WinArch::X86 { 0 } else { u64::MAX };
            p.space.wptr(pointer, arch.ptr_size(), forged).unwrap();
            let sp = t.cpu.sp();
            match arch {
                WinArch::X86 => {
                    p.space.w32(sp + 4, 65).unwrap();
                    p.space.w32(sp + 8, 0x1234).unwrap();
                }
                WinArch::X64 => {
                    t.cpu.set_gpr(1, 65);
                    t.cpu.set_gpr(2, 0x1234);
                }
                WinArch::Arm64 => {
                    t.cpu.set_gpr(0, 65);
                    t.cpu.set_gpr(1, 0x1234);
                }
            }
            let mut c = Ctx {
                p,
                t: &mut t,
                api: api("TlsGetValue"),
                entry_pc: 0,
                entry_sp: sp,
                ret_addr: 0,
                cursor: sp,
            };
            assert!(
                matches!(tls_get(&mut c), Err(ApiErr::Fault(MemFault { addr, write: false })) if addr == fault_addr)
            );
            c.api = api("TlsSetValue");
            assert!(
                matches!(tls_set(&mut c), Err(ApiErr::Fault(MemFault { addr, write: true })) if addr == fault_addr)
            );

            // The expansion pointer is readable but cannot be published.
            c.write_ptr(pointer, 0).unwrap();
            let before = c.p.heaps.blocks(c.p.process_heap);
            c.p.vm
                .protect(pointer, arch.ptr_size(), prot::READONLY)
                .unwrap();
            assert!(
                matches!(tls_set(&mut c), Err(ApiErr::Fault(MemFault { addr, write: true })) if addr == pointer)
            );
            assert_eq!(
                c.p.heaps.blocks(c.p.process_heap),
                before,
                "{arch}: unpublished expansion block leaked"
            );
            assert_eq!(c.read_ptr(pointer).unwrap(), 0);

            c.p.vm
                .protect(pointer, arch.ptr_size(), prot::READWRITE)
                .unwrap();
            c.write_ptr(pointer, forged).unwrap();
            c.api = api("TlsFree");
            assert!(
                matches!(tls_free(&mut c), Err(ApiErr::Fault(MemFault { addr, write: true })) if addr == fault_addr)
            );
        }
    }

    #[test]
    fn fixed_local_memory_uses_the_guest_process_heap_and_reports_invalid_free() {
        let mut config = WindowsConfig::new("local-memory.exe", Vec::new());
        config.seed = Some(1);
        config.arena_bytes = 64 << 20;
        let mut process = WindowsProcess::spawn_image(
            config,
            include_bytes!("../../../../../../tests/fixtures/user/windows/bin/x64/smoke.exe")
                .to_vec(),
        )
        .unwrap();
        let p = process.state_mut();
        let mut t = p.threads.pop_first().unwrap().1;
        let Item::Func(allocate) = &LOCAL_MEMORY_EXPORTS[0].item else {
            panic!()
        };
        let Item::Func(free) = &LOCAL_MEMORY_EXPORTS[1].item else {
            panic!()
        };
        let sp = t.cpu.sp();
        let mut c = Ctx {
            p,
            t: &mut t,
            api: allocate,
            entry_pc: 0,
            entry_sp: sp,
            ret_addr: 0,
            cursor: sp,
        };
        c.t.cpu.set_gpr(1, 0x40);
        c.t.cpu.set_gpr(2, 32);
        let Flow::Ret(Value::Int(address)) = local_alloc(&mut c).unwrap() else {
            panic!()
        };
        assert_ne!(address, 0);
        assert_eq!(c.p.heaps.size(c.p.process_heap, address), Ok(32));
        assert_eq!(c.mem().bytes(address, 32).unwrap(), [0; 32]);
        c.api = free;
        c.t.cpu.set_gpr(1, address);
        assert!(matches!(
            fixed_memory_free(&mut c).unwrap(),
            Flow::Ret(Value::Int(0))
        ));
        assert!(
            matches!(fixed_memory_free(&mut c).unwrap(), Flow::Ret(Value::Int(value)) if value == address)
        );
        assert_eq!(c.last_error().unwrap(), ERROR_INVALID_HANDLE);
    }

    #[test]
    fn heap_failure_honors_call_and_creation_exception_flags_without_last_error() {
        let mut config = WindowsConfig::new("heap-api-test.exe", Vec::new());
        config.seed = Some(1);
        config.arena_bytes = 64 << 20;
        let mut process = WindowsProcess::spawn_image(
            config,
            include_bytes!("../../../../../../tests/fixtures/user/windows/bin/x64/smoke.exe")
                .to_vec(),
        )
        .unwrap();
        let p = process.state_mut();
        let tid = *p.threads.keys().next().unwrap();
        let mut t = p.threads.remove(&tid).unwrap();
        let api = EXPORTS
            .iter()
            .find_map(|export| match &export.item {
                Item::Func(api) if api.name == "HeapAlloc" => Some(api),
                _ => None,
            })
            .unwrap();
        let inherited = p
            .heaps
            .create(&mut p.vm, HEAP_GENERATE_EXCEPTIONS, 0, 0)
            .unwrap();
        for (heap, flags, exception) in [
            (p.process_heap, 0, false),
            (p.process_heap, HEAP_GENERATE_EXCEPTIONS, true),
            (inherited, 0, true),
        ] {
            t.cpu.set_gpr(1, heap);
            t.cpu.set_gpr(2, u64::from(flags));
            t.cpu.set_gpr(8, u64::MAX);
            let sp = t.cpu.sp();
            let mut context = Ctx {
                p,
                t: &mut t,
                api,
                entry_pc: 0,
                entry_sp: sp,
                ret_addr: 0,
                cursor: sp,
            };
            context.set_last_error(0x1234_5678).unwrap();
            match heap_alloc(&mut context).unwrap() {
                Flow::Raise(record) if exception => {
                    assert_eq!(
                        record.code,
                        super::super::super::nt::status::STATUS_NO_MEMORY
                    );
                }
                Flow::Ret(Value::Int(0)) if !exception => {}
                _ => panic!("incorrect allocation failure flow"),
            }
            assert_eq!(context.last_error().unwrap(), 0x1234_5678);
        }

        p.vm.protect(t.teb, 0x1000, super::super::super::memory::prot::NOACCESS)
            .unwrap();
        let sp = t.cpu.sp();
        let mut context = Ctx {
            p,
            t: &mut t,
            api,
            entry_pc: 0,
            entry_sp: sp,
            ret_addr: 0,
            cursor: sp,
        };
        assert!(context.last_error().is_err());
        assert!(context.set_last_error(0).is_err());
        assert!(context.fail(ERROR_INVALID_PARAMETER, 0).is_err());
    }
}
