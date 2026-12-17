//! Measured 64-bit USER window creation, callbacks, and destruction.

use super::{
    CallbackFrame, Completion, Mem, Outcome, Proc, Thread, WinArch, failure, input_contexts,
    query_error, selected_user_client_data, window_classes,
};
use crate::user::windows::gui::window_classes::{Class, DEFAULT_IME_ATOM, Name};
use crate::user::windows::gui::windows::{
    Continuation, Creation, DEFAULT_IME_STYLE, DEFAULT_IME_TITLE, OVERLAPPED_STYLE, Phase,
    PropertyOperation, Window, WindowKind,
};
use crate::user::windows::memory::MemFault;
use crate::user::windows::nt::error::{
    ERROR_INVALID_FLAGS, ERROR_INVALID_PARAMETER, ERROR_NOACCESS,
};
use crate::user::windows::nt::status::{STATUS_ACCESS_VIOLATION, STATUS_GUARD_PAGE_VIOLATION};

const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;
const ERROR_CANNOT_FIND_WND_CLASS: u32 = 1407;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const STATUS_BUFFER_TOO_SMALL: u32 = 0xc000_0023;
const HWND_MESSAGE: u64 = u64::MAX - 2;
// These guest HWNDs occupy the reserved slots below the first guest
// allocation. Neither value comes from a host handle lookup.
const DESKTOP_PARENT: u32 = 0x0001_000c;
const MESSAGE_PARENT: u32 = 0x0001_000e;
const GA_PARENT: u32 = 1;
const GA_ROOT: u32 = 2;
const GA_ROOTOWNER: u32 = 3;
const SWP_NOSIZE: u32 = 0x0001;
const SWP_NOMOVE: u32 = 0x0002;
const SWP_NOZORDER: u32 = 0x0004;
const SWP_NOACTIVATE: u32 = 0x0010;
const SWP_NOSENDCHANGING: u32 = 0x0400;
const SWP_KEEP_CURRENT: u32 =
    SWP_NOSIZE | SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOSENDCHANGING;
const CALLBACK_RETURN_BYTES: u32 = 24;
const DEFAULT_IME_HANDLE: u32 = 8;
const THREAD_DEFAULT_IME_HANDLE: u32 = 3;
const THREAD_DEFAULT_INPUT_CONTEXT: u32 = 4;
const THREAD_MESSAGE_TIME: u32 = 9;
const THREAD_IMM_CLIENT_STATE: u32 = 0x0b;
const THREAD_IME_COMPAT_FLAGS: u32 = 0x0d;
const DEFAULT_DIMENSION: i32 = i32::MIN;
const DEFAULT_IME_EXTRA_BYTES: u32 = 8;
pub(super) const FNID_IME: u16 = 0x02a9;
const FNID_DELETED: u16 = 0x4000;
const FNID_DEFWINDOWPROC: u32 = 0x029e;

fn dword(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("callback DWORD"))
}

fn qword(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("callback pointer"))
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

enum CaptureError {
    Fault(MemFault),
    Parameter,
    Unsupported(&'static str),
}

impl From<MemFault> for CaptureError {
    fn from(error: MemFault) -> Self {
        Self::Fault(error)
    }
}

fn report(p: &mut Proc, t: &Thread, error: CaptureError) -> Result<u64, Outcome> {
    match error {
        CaptureError::Fault(fault) if p.vm.take_guard(fault.addr) => query_error(
            p,
            t,
            STATUS_GUARD_PAGE_VIOLATION,
            Some(STATUS_GUARD_PAGE_VIOLATION),
        ),
        CaptureError::Fault(_) => query_error(p, t, ERROR_NOACCESS, Some(STATUS_ACCESS_VIOLATION)),
        CaptureError::Parameter => query_error(p, t, ERROR_INVALID_PARAMETER, None),
        CaptureError::Unsupported(detail) => Err(failure(detail)),
    }
}

fn descriptor(mem: &impl Mem, address: u64) -> Result<(usize, u64), CaptureError> {
    let mut buffer = [0; 16];
    mem.rd(address, &mut buffer)?;
    let length = dword(&buffer, 0);
    let capacity = dword(&buffer, 4);
    if capacity >> 31 != 0 {
        return Err(CaptureError::Unsupported(
            "ANSI window creation has no measured callback profile",
        ));
    }
    if length > capacity || length % 2 != 0 || length > u16::MAX.into() {
        return Err(CaptureError::Parameter);
    }
    Ok(((length / 2) as usize, qword(&buffer, 8)))
}

fn class_argument(mem: &impl Mem, address: u64) -> Result<Name, CaptureError> {
    if let Ok(atom) = u16::try_from(address) {
        return Ok(Name::Ordinal(atom));
    }
    let (length, buffer) = descriptor(mem, address)?;
    if length > 255 {
        return Err(CaptureError::Parameter);
    }
    Ok(Name::Counted(mem.wunits(buffer, length)?))
}

/// The selected ARM64 NTDLL image carries the USER procedure bridge measured in
/// the installed 29708 callback control. Verify the installed code before use.
fn procedure_bridge(p: &Proc) -> Result<u64, Outcome> {
    selected_ntdll_procedure(p, 0x31e500, [0xb0ff_f310, 0x9133_4210, 0xd61f_0200])
}

pub(super) fn ime_procedure(p: &Proc, ansi: bool) -> Result<u64, Outcome> {
    let (rva, branch_target_offset) = if ansi {
        (0x31e5d0, 0x9130_0210)
    } else {
        (0x31e5c0, 0x9130_4210)
    };
    selected_ntdll_procedure(p, rva, [0xb0ff_f310, branch_target_offset, 0xd61f_0200])
}

fn selected_ntdll_procedure(p: &Proc, rva: u64, expected: [u32; 3]) -> Result<u64, Outcome> {
    if p.arch != WinArch::Arm64 {
        return Err(failure(
            "window procedure callbacks lack a selected profile for this architecture",
        ));
    }
    let module = p
        .modules
        .by_name("ntdll.dll")
        .ok_or_else(|| failure("selected NTDLL is absent"))?;
    let address = p.modules.list[module]
        .base
        .checked_add(rva)
        .ok_or_else(|| failure("selected NTDLL procedure bridge address overflow"))?;
    if !expected
        .into_iter()
        .enumerate()
        .all(|(index, instruction)| p.space.u32(address + index as u64 * 4) == Ok(instruction))
    {
        return Err(failure(
            "selected NTDLL procedure bridge differs from the measured profile",
        ));
    }
    Ok(address)
}

pub(super) fn disable_thread_ime(
    p: &mut Proc,
    t: &mut Thread,
    [thread]: [u64; 1],
) -> Result<u64, Outcome> {
    if p.arch != WinArch::Arm64 || thread as u32 != 0 {
        return Err(failure(
            "only the measured current-thread IME disable is supported",
        ));
    }
    let thread = p
        .gui
        .threads
        .get_mut(&t.tid)
        .ok_or_else(|| failure("IME disable requires a converted thread"))?;
    thread.ime_disabled = true;
    if let Some(handle) = thread.default_ime_window {
        return destroy(p, t, [u64::from(handle)]);
    }
    Ok(1)
}

pub(super) fn query(p: &Proc, t: &Thread, [handle, query]: [u64; 2]) -> Result<u64, Outcome> {
    if query as u32 != DEFAULT_IME_HANDLE {
        return Err(failure(format!(
            "unmeasured USER window query {:#x}",
            query as u32
        )));
    }
    if p.arch == WinArch::Arm64 && is_system_root(handle) {
        return Ok(0);
    }
    let Some((_, window)) = p.gui.window_accepting_wildcard_generation(&p.vm, handle) else {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    };
    default_ime_window(p, window.owner)
}

pub(super) fn is_top_level(p: &Proc, t: &Thread, [handle]: [u64; 1]) -> Result<u64, Outcome> {
    let Some((_, window)) = p.gui.window_accepting_wildcard_generation(&p.vm, handle) else {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    };
    Ok(u64::from(matches!(
        window.creation.kind,
        WindowKind::Overlapped { .. } | WindowKind::DefaultIme { .. }
    )))
}

pub(super) fn is_nonclient_dpi_scaling_enabled(
    p: &Proc,
    t: &Thread,
    [handle]: [u64; 1],
) -> Result<u64, Outcome> {
    let Some((_, window)) = p.gui.window_accepting_wildcard_generation(&p.vm, handle) else {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    };
    window
        .nonclient_dpi_scaling(&p.vm)
        .map(u64::from)
        .ok_or_else(|| failure("window non-client DPI context is outside the measured profile"))
}

fn is_system_root(handle: u64) -> bool {
    let raw = handle as u32;
    let system_handle = if raw >> 16 == u32::from(u16::MAX) {
        0x0001_0000 | u32::from(raw as u16)
    } else {
        raw
    };
    matches!(system_handle, DESKTOP_PARENT | MESSAGE_PARENT)
}

pub(super) fn get_ancestor(
    p: &Proc,
    t: &Thread,
    [handle, flags]: [u64; 2],
) -> Result<u64, Outcome> {
    if p.arch != WinArch::Arm64 {
        return Err(failure(
            "window ancestor lookup lacks a selected architecture profile",
        ));
    }
    let window = if is_system_root(handle) {
        None
    } else if let Some(window) = p.gui.window_accepting_wildcard_generation(&p.vm, handle) {
        Some(window)
    } else {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    };

    let value = match (flags as u32, window) {
        (GA_PARENT, Some((_, window))) => match window.creation.kind {
            WindowKind::MessageOnly => MESSAGE_PARENT,
            WindowKind::Overlapped { .. } | WindowKind::DefaultIme { .. } => DESKTOP_PARENT,
        },
        (GA_ROOTOWNER, Some((hwnd, window))) => match window.creation.kind {
            WindowKind::DefaultIme { owner_window, .. } => owner_window,
            _ => hwnd,
        },
        (GA_ROOT, Some((hwnd, _))) => hwnd,
        (GA_PARENT | GA_ROOT | GA_ROOTOWNER, None) => 0,
        _ => return query_error(p, t, ERROR_INVALID_PARAMETER, None),
    };
    Ok(u64::from(value))
}

pub(super) fn set_position(
    p: &Proc,
    t: &Thread,
    [handle, insert_after, _, _, _, _, flags]: [u64; 7],
) -> Result<u64, Outcome> {
    if p.arch != WinArch::Arm64 {
        return Err(failure(
            "window positioning lacks a selected architecture profile",
        ));
    }
    if is_system_root(handle) {
        return Ok(0);
    }
    if p.gui
        .window_accepting_wildcard_generation(&p.vm, handle)
        .is_none()
    {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    }
    let flags = flags as u32;
    if flags & 0x8000_0000 != 0 {
        return query_error(p, t, ERROR_INVALID_FLAGS, None);
    }
    if flags != SWP_KEEP_CURRENT {
        return Err(failure(format!(
            "unmeasured window positioning flags {flags:#x}"
        )));
    }

    // NOZORDER suppresses reordering, but native USER still resolves the
    // insertion handle. The four special values are full-width HWND values.
    if matches!(insert_after as i64, -2..=1) {
        return Ok(1);
    }
    if is_system_root(insert_after) {
        return Ok(0);
    }
    if p.gui
        .window_accepting_wildcard_generation(&p.vm, insert_after)
        .is_none()
    {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    }
    Ok(1)
}

pub(super) fn get_thread_state(
    p: &mut Proc,
    t: &Thread,
    [query]: [u64; 1],
) -> Result<u64, Outcome> {
    match query as u32 {
        THREAD_DEFAULT_IME_HANDLE => default_ime_window(p, t.tid),
        THREAD_DEFAULT_INPUT_CONTEXT => input_contexts::default(p, t),
        THREAD_MESSAGE_TIME if p.arch == WinArch::Arm64 => Ok(u64::from(
            p.gui.threads[&t.tid].messages.last_message_time(),
        )),
        // Installed IMM32 consumes this state during ImmLockClientImc.
        // The selected thread profile returns zero before and after retrieval.
        THREAD_IMM_CLIENT_STATE if p.arch == WinArch::Arm64 => Ok(0),
        // The selected native ARM64 process has no legacy IME compatibility flags.
        THREAD_IME_COMPAT_FLAGS if p.arch == WinArch::Arm64 => Ok(0),
        query => Err(failure(format!(
            "unmeasured USER thread-state query {query:#x}"
        ))),
    }
}

fn default_ime_window(p: &Proc, tid: u32) -> Result<u64, Outcome> {
    let thread = p
        .gui
        .threads
        .get(&tid)
        .filter(|_| p.arch == WinArch::Arm64)
        .ok_or_else(|| failure("default IME window query requires a selected USER thread"))?;
    Ok(u64::from(thread.default_ime_window.unwrap_or_default()))
}

pub(super) fn create(p: &mut Proc, t: &mut Thread, arguments: [u64; 18]) -> Result<u64, Outcome> {
    let [
        extended_style,
        supplied,
        lookup,
        title,
        style,
        x,
        y,
        width,
        height,
        parent,
        menu,
        instance,
        parameter,
        flags,
        expected_version,
        activation,
        policy,
        band,
    ] = arguments;
    if parent != HWND_MESSAGE && parent != 0 && p.gui.window(parent).is_none() {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    }
    let lookup = match class_argument(&p.space, lookup) {
        Ok(value) => value,
        Err(error) => return report(p, t, error),
    };
    let upcase = p.registry.upcase_table();
    if upcase.len() != 65_536 {
        return Err(failure("window creation requires the installed case table"));
    }
    let instance = if instance == 0 {
        p.modules.exe().base
    } else {
        instance
    };
    let Some(class) =
        p.gui
            .class_for_window(&upcase, &lookup, instance, window_classes::user_module(p))
    else {
        return query_error(p, t, ERROR_CANNOT_FIND_WND_CLASS, None);
    };
    if extended_style as u32 != 0
        || menu != 0
        || flags as u32 != 0
        || expected_version as u32 & 0xffff_0000 != 0x4000_0000
        || activation as u32 != 0
        || policy != 0
        || class.definition.ansi_procedure
    {
        return Err(failure(
            "window creation arguments are outside the measured profiles",
        ));
    }
    let geometry = [x as i32, y as i32, width as i32, height as i32];
    let kind = match (parent, style as u32) {
        (HWND_MESSAGE, 0) if matches!(band as u32, 0 | 1) => WindowKind::MessageOnly,
        (0, OVERLAPPED_STYLE)
            if !geometry.contains(&DEFAULT_DIMENSION)
                && geometry[2..].iter().all(|&size| size >= 0)
                && class.definition.record[4..8] == [0; 4]
                && class.definition.record[16..24] == [0; 8]
                && class.definition.record[32..64] == [0; 32]
                && class.definition.record[72..80] == [0; 8]
                && class.definition.menu == [0; 2] =>
        {
            let crate::user::windows::gui::Availability::Available(inputs) = &p
                .native
                .as_ref()
                .ok_or_else(|| failure("overlapped window needs native GUI inputs"))?
                .gui
            else {
                return Err(failure("overlapped window needs native GUI inputs"));
            };
            let limits = *inputs.overlapped_window_limits.as_ref().map_err(failure)?;
            WindowKind::Overlapped {
                limits,
                tracking_size: [geometry[2], geometry[3]],
            }
        }
        _ => {
            return Err(failure(
                "window creation is outside the measured message-only and hidden overlapped profiles",
            ));
        }
    };
    let supplied = match class_argument(&p.space, supplied) {
        Ok(value) => value,
        Err(error) => return report(p, t, error),
    };
    let title = if title == 0 {
        0
    } else {
        match descriptor(&p.space, title).and_then(|(length, address)| {
            p.space.wunits(address, length)?;
            Ok(address)
        }) {
            Ok(address) => address,
            Err(error) => return report(p, t, error),
        }
    };
    procedure_bridge(p)?;
    if matches!(kind, WindowKind::Overlapped { .. }) && !p.gui.threads[&t.tid].ime_disabled {
        ime_procedure(p, false)?;
        input_contexts::default(p, t)?;
    }
    let creation = Creation {
        kind,
        module: instance,
        title,
        class_argument: supplied,
        argument: parameter,
        geometry,
    };
    let handle = open_window(p, t.tid, class, creation)?;
    let phase = if p.gui.theme_hook_started {
        Phase::Measure
    } else {
        p.gui.theme_hook_started = true;
        Phase::LoadTheme
    };
    match deliver(
        p,
        t,
        Continuation {
            handle,
            phase,
            result: u64::from(handle),
        },
    ) {
        Ok(()) => Err(Outcome::Continue),
        Err(outcome) => {
            let _ = p.gui.close_window(&mut p.vm, handle);
            if phase == Phase::LoadTheme {
                p.gui.theme_hook_started = false;
            }
            Err(outcome)
        }
    }
}

fn open_window(
    p: &mut Proc,
    tid: u32,
    class: std::sync::Arc<Class>,
    creation: Creation,
) -> Result<u32, Outcome> {
    let csr = selected_user_client_data(p)?;
    p.gui
        .open_window(&mut p.vm, p.pid, tid, class, creation, &csr)
        .map_err(|error| failure(format!("GUI window data view: {error:?}")))
}

pub(super) fn class_name(
    p: &mut Proc,
    t: &Thread,
    [handle, real, output]: [u64; 3],
) -> Result<u64, Outcome> {
    let message_parent = "Message".encode_utf16().collect::<Vec<_>>();
    let name = if handle == u64::from(MESSAGE_PARENT) && p.gui.theme_hook_started {
        &message_parent
    } else {
        let Some(window) = p.gui.window(handle) else {
            return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
        };
        match &window.class.spelling {
            Name::Counted(name) => name,
            Name::Ordinal(_) => return Err(failure("ordinal class spelling is unavailable")),
        }
    };
    if real != 0 {
        return Err(failure(
            "real class query lacks a measured subclass profile",
        ));
    }
    // Counted Unicode output uses byte lengths while the service result is a
    // character count. Leave room for the NUL and preserve the unused tail.
    let copy = (|| -> Result<Option<usize>, MemFault> {
        let mut record = [0; 16];
        p.space.rd(output, &mut record)?;
        let maximum = u16::from_le_bytes([record[2], record[3]]) as usize;
        if maximum < 4 {
            return Ok(None);
        }
        let units = (maximum / 2 - 1).min(name.len());
        let bytes: Vec<_> = name[..units]
            .iter()
            .copied()
            .chain([0])
            .flat_map(u16::to_le_bytes)
            .collect();
        p.space.wr(qword(&record, 8), &bytes)?;
        p.space.w16(output, (units * 2) as u16)?;
        Ok(Some(units))
    })();
    match copy {
        Ok(Some(units)) => Ok(units as u64),
        Ok(None) => query_error(
            p,
            t,
            ERROR_INSUFFICIENT_BUFFER,
            Some(STATUS_BUFFER_TOO_SMALL),
        ),
        Err(error) => report(p, t, error.into()),
    }
}

pub(super) fn set_window_long_ptr(
    p: &mut Proc,
    t: &Thread,
    [handle, index, value, ansi]: [u64; 4],
) -> Result<u64, Outcome> {
    let index = index as u32 as i32;
    if !matches!(index, -2 | 0) || ansi as u32 != 0 {
        return Err(failure(
            "window-long pointer index or encoding is outside the measured profiles",
        ));
    }
    let handle = handle as u32;
    let Some(window) = p.gui.window(u64::from(handle)) else {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    };
    if index == -2 {
        return p
            .gui
            .set_window_theme_value(&mut p.vm, handle, value)
            .map_err(|error| failure(format!("GUI window theme value: {error:?}")));
    }
    let WindowKind::DefaultIme { client_extra, .. } = window.creation.kind else {
        return Err(failure(
            "window extra storage is outside the measured IME profile",
        ));
    };
    let result = p.space.u64(client_extra).and_then(|previous| {
        p.space.w64(client_extra, value)?;
        Ok(previous)
    });
    match result {
        Ok(previous) => Ok(previous),
        Err(error) => report(p, t, error.into()),
    }
}

pub(super) fn set_window_fnid(
    p: &mut Proc,
    t: &Thread,
    [handle, value]: [u64; 2],
) -> Result<u64, Outcome> {
    let Some((canonical, window)) = p.gui.window_accepting_wildcard_generation(&p.vm, handle)
    else {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    };
    let thread = &p.gui.threads[&t.tid];
    let phase = active_window_phase(thread);
    let value = value as u16;
    if p.arch != WinArch::Arm64
        || thread.default_ime_window != Some(canonical)
        || !matches!(
            (phase, value),
            (Some(Phase::ImeNonClientCreate), FNID_IME)
                | (Some(Phase::ImeNonClientDestroy), FNID_DELETED)
        )
    {
        return Err(failure(
            "window function ID update is outside the measured IME lifecycle",
        ));
    }
    p.gui
        .set_ime_fnid(&mut p.vm, window, value)
        .map_err(|error| failure(format!("default IME function ID write failed: {error:?}")))?;
    Ok(1)
}

fn active_window_phase(thread: &crate::user::windows::gui::ThreadState) -> Option<Phase> {
    match thread.callbacks.last()?.completion {
        Completion::ResumeWindow(pending) => Some(pending.phase),
        _ => None,
    }
}

pub(super) fn message_call(
    p: &mut Proc,
    t: &Thread,
    [handle, message, word, data, result, fnid, ansi]: [u64; 7],
) -> Result<u64, Outcome> {
    let thread = &p.gui.threads[&t.tid];
    let canonical = handle as u32;
    if p.arch != WinArch::Arm64
        || thread.default_ime_window != Some(canonical)
        || word != 0
        || result != 0
        || fnid as u32 != FNID_DEFWINDOWPROC
        || ansi as u32 != 0
    {
        return Err(failure(
            "window message call is outside the measured default IME profile",
        ));
    }
    match (active_window_phase(thread), message as u32) {
        (Some(Phase::ImeNonClientCreate), 0x81) => {
            let expected: Vec<_> = DEFAULT_IME_TITLE.encode_utf16().chain([0]).collect();
            let title = data
                .checked_add(0x38)
                .ok_or_else(|| failure("default IME create arguments overflow"))?;
            let text = p
                .space
                .u64(title)
                .and_then(|text| p.space.wunits(text, expected.len()));
            match text {
                Ok(title) if title == expected => {}
                Ok(_) => {
                    return Err(failure(
                        "default IME title differs from the measured profile",
                    ));
                }
                Err(error) => return report(p, t, error.into()),
            }
            p.gui
                .set_ime_title(&mut p.vm, canonical)
                .map_err(|error| failure(format!("default IME title write failed: {error:?}")))?;
            Ok(1)
        }
        (Some(Phase::ImeNonClientRectangle), 0x83) => {
            // The borderless helper retains its empty window rectangle.
            let mut rectangle = [0; 16];
            match p.space.rd(data, &mut rectangle) {
                Ok(()) if rectangle == [0; 16] => Ok(0),
                Ok(()) => Err(failure(
                    "default IME rectangle differs from the measured profile",
                )),
                Err(error) => report(p, t, error.into()),
            }
        }
        _ => Err(failure(
            "window message call is outside the measured default IME lifecycle",
        )),
    }
}

pub(super) fn get_ime_info(
    p: &mut Proc,
    t: &Thread,
    [address, lookup]: [u64; 2],
) -> Result<u64, Outcome> {
    const BY_KEYBOARD_LAYOUT: u32 = 0;
    const US_ENGLISH: u64 = 0x0409_0409;
    const IME_INFO_EX_BYTES: usize = 0x160;
    if p.arch != WinArch::Arm64 || lookup as u32 != BY_KEYBOARD_LAYOUT {
        return Err(failure(
            "IME information lookup is outside the measured profile",
        ));
    }
    match p.space.u64(address) {
        Ok(US_ENGLISH) => {}
        Ok(_) => return Ok(0),
        Err(error) => return report(p, t, error.into()),
    }

    let mut record = [0; IME_INFO_EX_BYTES];
    put64(&mut record, 0, US_ENGLISH);
    // Default text-services IME capabilities for the measured US layout.
    put32(&mut record, 0x08, 4);
    put32(&mut record, 0x0c, 0x0009_0000);
    put32(&mut record, 0x4c, 2);
    put32(&mut record, 0x50, 0x000a_0000);
    put32(&mut record, 0x54, 0x0004_0000);
    put32(&mut record, 0x15c, 2);
    for (offset, name) in [(0x24, "MSCTFIME UI"), (0xbc, "msctf.dll")] {
        for (target, unit) in record[offset..]
            .chunks_exact_mut(2)
            .zip(name.encode_utf16())
        {
            target.copy_from_slice(&unit.to_le_bytes());
        }
    }
    // The native UI class field can contain process addresses after its NUL.
    // Zero initialization keeps those bytes independent of the native host.
    match p.space.wr(address, &record) {
        Ok(()) => Ok(1),
        Err(error) => report(p, t, error.into()),
    }
}

pub(super) fn property(
    p: &mut Proc,
    t: &Thread,
    [handle, atom]: [u64; 2],
    operation: PropertyOperation,
) -> Result<u64, Outcome> {
    // The native services read HWND's low DWORD and the atom's low WORD.
    let Some(properties) = p.gui.window_properties(handle as u32) else {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    };
    let atom = atom as u16;
    match operation {
        PropertyOperation::Get => Ok(properties.get(&atom).copied().unwrap_or(0)),
        PropertyOperation::Set(_) if atom == 0 => query_error(p, t, ERROR_INVALID_PARAMETER, None),
        PropertyOperation::Set(data) => {
            properties.insert(atom, data);
            Ok(1)
        }
        PropertyOperation::Remove => Ok(properties.remove(&atom).unwrap_or(0)),
    }
}

pub(super) fn destroy(p: &mut Proc, t: &mut Thread, [handle]: [u64; 1]) -> Result<u64, Outcome> {
    let Some(window) = p.gui.window(handle) else {
        return query_error(p, t, ERROR_INVALID_WINDOW_HANDLE, None);
    };
    if window.owner != t.tid || window.destroying {
        return query_error(p, t, 5, None);
    }
    let phase = if matches!(window.creation.kind, WindowKind::DefaultIme { .. }) {
        Phase::ImeBeginDestroy
    } else {
        Phase::BeginDestroy
    };
    procedure_bridge(p)?;
    p.gui
        .start_window_destruction(handle, t.tid)
        .expect("validated window");
    let continuation = Continuation {
        handle: handle as u32,
        phase,
        result: 1,
    };
    deliver(p, t, continuation)?;
    Err(Outcome::Continue)
}

fn fixed_message(window: &Window, bridge: u64, message: u32) -> Vec<u8> {
    let mut bytes = vec![0; 48];
    put64(&mut bytes, 0, window.client_address);
    put32(&mut bytes, 8, message);
    put64(&mut bytes, 0x20, window.class.definition.procedure());
    put64(&mut bytes, 0x28, bridge);
    bytes
}

fn measure(window: &Window, bridge: u64) -> Vec<u8> {
    let mut bytes = vec![0; 80];
    put64(&mut bytes, 0, window.client_address);
    put32(&mut bytes, 8, 0x24);
    let limits = match window.creation.kind {
        WindowKind::MessageOnly => [314, 50, 116, 116, -8, -8, 136, 39, 1524, 866],
        WindowKind::DefaultIme { .. } => unreachable!("IME creation has no MINMAXINFO callback"),
        WindowKind::Overlapped { limits, .. } => limits,
    };
    for (index, value) in limits.into_iter().enumerate() {
        put32(&mut bytes, 0x18 + index * 4, value as u32);
    }
    put64(&mut bytes, 0x40, window.class.definition.procedure());
    put64(&mut bytes, 0x48, bridge);
    bytes
}

fn calculate_rectangle(window: &Window, bridge: u64) -> Vec<u8> {
    let mut bytes = vec![0; 56];
    put64(&mut bytes, 0, window.client_address);
    put32(&mut bytes, 8, 0x83);
    put64(&mut bytes, 0x18, window.class.definition.procedure());
    put64(&mut bytes, 0x20, bridge);
    bytes[0x28..0x38].copy_from_slice(&window.creation.rectangle());
    bytes
}

fn create_message(window: &Window, bridge: u64, message: u32) -> Vec<u8> {
    let mut bytes = vec![0; 0xb0];
    let creation = &window.creation;
    match &creation.class_argument {
        Name::Ordinal(atom) => put64(&mut bytes, 0x88, u64::from(*atom)),
        Name::Counted(class) => {
            put32(&mut bytes, 8, 1);
            put64(&mut bytes, 0x18, 0xa8);
            put64(&mut bytes, 0x88, 0xb0);
            put32(&mut bytes, 0xa8, 0x88);
            bytes.extend(class.iter().copied().chain([0]).flat_map(u16::to_le_bytes));
            bytes.resize(bytes.len().next_multiple_of(8), 0);
        }
    }
    let mut title = creation.title;
    if matches!(creation.kind, WindowKind::DefaultIme { .. }) {
        put32(&mut bytes, 8, 1);
        put64(&mut bytes, 0x18, 0xa8);
        put32(&mut bytes, 0xa8, 0x80);
        title = 0xb0;
        bytes.extend(
            DEFAULT_IME_TITLE
                .encode_utf16()
                .chain([0])
                .flat_map(u16::to_le_bytes),
        );
        bytes.resize(bytes.len().next_multiple_of(8), 0);
    }
    let length = bytes.len() as u32;
    put32(&mut bytes, 0, length);
    put32(&mut bytes, 4, 0x30);
    put64(&mut bytes, 0x28, window.client_address);
    put32(&mut bytes, 0x30, message);
    put64(&mut bytes, 0x40, 1);
    put64(&mut bytes, 0x48, creation.argument);
    put64(&mut bytes, 0x50, creation.module);
    match creation.kind {
        WindowKind::MessageOnly => put64(&mut bytes, 0x60, u64::from(MESSAGE_PARENT)),
        WindowKind::DefaultIme { owner_window, .. } => {
            put64(&mut bytes, 0x60, u64::from(owner_window));
            put32(&mut bytes, 0x78, DEFAULT_IME_STYLE);
        }
        WindowKind::Overlapped { .. } => {
            put32(&mut bytes, 0x78, OVERLAPPED_STYLE);
            put32(&mut bytes, 0x90, 0x100);
        }
    }
    let [x, y, width, height] = creation.geometry;
    for (index, value) in [height, width, y, x].into_iter().enumerate() {
        put32(&mut bytes, 0x68 + index * 4, value as u32);
    }
    put64(&mut bytes, 0x80, title);
    put64(&mut bytes, 0x98, window.class.definition.procedure());
    put64(&mut bytes, 0xa0, bridge);
    bytes
}

fn load_theme(p: &Proc) -> Result<Vec<u8>, Outcome> {
    let runtime = p
        .native
        .as_ref()
        .ok_or_else(|| failure("selected GUI inputs are absent"))?;
    let dll = format!(
        "{}\\uxtheme.dll",
        runtime.guest_directory.trim_end_matches('\\')
    );
    let dll: Vec<_> = dll.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let entry: Vec<_> = "ThemeInitApiHook"
        .encode_utf16()
        .flat_map(u16::to_le_bytes)
        .collect();
    let entry_offset = (0x58 + dll.len() + 2).next_multiple_of(8);
    let length = (entry_offset + entry.len() + 2).next_multiple_of(8);
    let mut bytes = vec![0; length];
    put32(&mut bytes, 0, length as u32);
    put32(&mut bytes, 4, 0x70);
    put32(&mut bytes, 8, 2);
    put64(&mut bytes, 0x18, 0x48);
    put32(
        &mut bytes,
        0x28,
        dll.len() as u32 | ((dll.len() as u32 + 2) << 16),
    );
    put64(&mut bytes, 0x30, 0x58);
    put32(
        &mut bytes,
        0x38,
        entry.len() as u32 | ((entry.len() as u32 + 2) << 16),
    );
    put64(&mut bytes, 0x40, entry_offset as u64);
    put32(&mut bytes, 0x48, 0x30);
    put32(&mut bytes, 0x4c, 0x40);
    bytes[0x58..0x58 + dll.len()].copy_from_slice(&dll);
    bytes[entry_offset..entry_offset + entry.len()].copy_from_slice(&entry);
    Ok(bytes)
}

fn deliver(p: &mut Proc, t: &mut Thread, next: Continuation) -> Result<(), Outcome> {
    let window = p
        .gui
        .window(u64::from(next.handle))
        .ok_or_else(|| failure("pending USER window is unavailable"))?;
    let bridge = procedure_bridge(p)?;
    let callback_handle = match next.phase {
        Phase::ImeNonClientCreate
        | Phase::ImeNonClientRectangle
        | Phase::ImeCreate
        | Phase::ImeSize
        | Phase::ImeMove
        | Phase::ImeStartup
        | Phase::ImeBeginDestroy
        | Phase::ImeDestroy
        | Phase::ImeNonClientDestroy
        | Phase::FreeImeExtra => p.gui.threads[&t.tid]
            .default_ime_window
            .ok_or_else(|| failure("pending default IME window is absent"))?,
        _ => next.handle,
    };
    let callback_window = if callback_handle == next.handle {
        window
    } else {
        p.gui
            .window(u64::from(callback_handle))
            .ok_or_else(|| failure("pending default IME window is unavailable"))?
    };
    let (index, payload) = match next.phase {
        Phase::LoadTheme => (75, load_theme(p)?),
        Phase::AllocateImeExtra => (123, DEFAULT_IME_EXTRA_BYTES.to_le_bytes().to_vec()),
        Phase::FreeImeExtra => {
            let WindowKind::DefaultIme { client_extra, .. } = callback_window.creation.kind else {
                return Err(failure("default IME window extra storage is absent"));
            };
            let mut payload = vec![0; 16];
            put64(&mut payload, 0, callback_window.client_address);
            put64(&mut payload, 8, client_extra);
            (124, payload)
        }
        Phase::Measure => (18, measure(callback_window, bridge)),
        Phase::NonClientCreate | Phase::ImeNonClientCreate => {
            (10, create_message(callback_window, bridge, 0x81))
        }
        Phase::NonClientRectangle | Phase::ImeNonClientRectangle => {
            (21, calculate_rectangle(callback_window, bridge))
        }
        Phase::Create | Phase::ImeCreate => (10, create_message(callback_window, bridge, 1)),
        Phase::ImeSize => (2, fixed_message(callback_window, bridge, 5)),
        Phase::ImeMove => (2, fixed_message(callback_window, bridge, 3)),
        Phase::ImeStartup => {
            let mut payload = fixed_message(callback_window, bridge, 0x287);
            put64(&mut payload, 0x10, 0x21);
            (2, payload)
        }
        Phase::BeginDestroy | Phase::ImeBeginDestroy => {
            (2, fixed_message(callback_window, bridge, 0x90))
        }
        Phase::Destroy | Phase::ImeDestroy => (2, fixed_message(callback_window, bridge, 2)),
        Phase::NonClientDestroy | Phase::ImeNonClientDestroy => {
            (3, fixed_message(callback_window, bridge, 0x82))
        }
    };
    let frame = CallbackFrame::prepare(p, t, t.cpu.sp(), t.cpu.pc(), index, &payload)?;
    let client_info = match next.phase {
        Phase::LoadTheme => None,
        Phase::AllocateImeExtra | Phase::FreeImeExtra => Some([0, 0]),
        _ => Some([u64::from(callback_handle), callback_window.client_address]),
    };
    match frame.enter(p, t, Completion::ResumeWindow(next), client_info) {
        Outcome::Continue => Ok(()),
        outcome => Err(outcome),
    }
}

fn measure_reply(p: &mut Proc, handle: u32, response: &[u8]) -> Result<(), Outcome> {
    let window = p
        .gui
        .window_mut(handle)
        .ok_or_else(|| failure("pending USER window is unavailable"))?;
    let WindowKind::Overlapped { tracking_size, .. } = &mut window.creation.kind else {
        return Ok(());
    };
    let mut limits = [0; 40];
    if qword(response, 8) != limits.len() as u64 {
        return Err(failure(
            "overlapped window callback returned a different MINMAXINFO layout",
        ));
    }
    p.space
        .rd(qword(response, 16), &mut limits)
        .map_err(|error| {
            failure(format!(
                "overlapped window limits are inaccessible: {error:?}"
            ))
        })?;
    for (axis, size) in tracking_size.iter_mut().enumerate() {
        let minimum = dword(&limits, 24 + 4 * axis) as i32;
        let maximum = dword(&limits, 32 + 4 * axis) as i32;
        if minimum < 0 || maximum < minimum {
            return Err(failure(
                "overlapped window callback returned unsupported tracking limits",
            ));
        }
        *size = (*size).clamp(minimum, maximum);
    }
    let [x, y, _, _] = window.creation.geometry;
    if x.checked_add(tracking_size[0]).is_none() || y.checked_add(tracking_size[1]).is_none() {
        return Err(failure(
            "overlapped window rectangle exceeds the measured coordinate range",
        ));
    }
    Ok(())
}

pub(super) fn default_ime_user_module(p: &Proc) -> Option<u64> {
    // Installed NTDLL can map USER32 without an entry in the emulator's
    // module registry. Recover its guest image base from the measured
    // allocation callback and the section that owns the code.
    let table = p.space.u64(p.peb + 0x58).ok()?;
    let target = p.space.u64(table.checked_add(123 * 8)?).ok()?;
    let base = target.checked_sub(0x56000)?;
    if window_classes::user_module(p) == Some(base) {
        return Some(base);
    }
    let view = p.vm.section_view(target)?;
    let name = view
        .section
        .path
        .rsplit(|unit| *unit == u16::from(b'\\'))
        .next()?;
    let (image_base, _, flags) = p.vm.section_image_information(target)?;
    (image_base == base
        && flags & 3 == 0
        && String::from_utf16(name)
            .ok()?
            .eq_ignore_ascii_case("user32.dll")
        && p.space.u32(target.checked_add(0x14)?).ok()? == 0xb940_0002)
        .then_some(base)
}

fn open_default_ime(p: &mut Proc, t: &Thread, owner: u32, extra: u64) -> Result<(), Outcome> {
    let procedure = ime_procedure(p, false)?;
    let module = default_ime_user_module(p)
        .ok_or_else(|| failure("default IME window requires installed USER32"))?;
    let creation = Creation {
        kind: WindowKind::DefaultIme {
            owner_window: owner,
            client_extra: extra,
        },
        module: p.modules.exe().base,
        class_argument: Name::Ordinal(DEFAULT_IME_ATOM),
        title: 0,
        argument: 0,
        geometry: [0; 4],
    };
    let handle = open_window(p, t.tid, Class::default_ime(module, procedure), creation)?;
    p.gui
        .threads
        .get_mut(&t.tid)
        .expect("converted GUI thread")
        .default_ime_window = Some(handle);
    Ok(())
}

fn begin_ime_destruction(p: &mut Proc, t: &Thread, owner: u32) -> Result<Phase, Outcome> {
    let Some(ime) = p.gui.threads[&t.tid].default_ime_window else {
        return Ok(Phase::NonClientDestroy);
    };
    let Some(window) = p.gui.window(u64::from(ime)) else {
        return Err(failure(
            "default IME window is unavailable during destruction",
        ));
    };
    if !matches!(window.creation.kind, WindowKind::DefaultIme { owner_window, .. } if owner_window == owner)
    {
        return Ok(Phase::NonClientDestroy);
    }
    if let Some(survivor) = p.gui.next_ime_owner(t.tid) {
        p.gui
            .move_ime_owner(&mut p.vm, ime, survivor)
            .map_err(|error| failure(format!("default IME owner transfer failed: {error:?}")))?;
        return Ok(Phase::NonClientDestroy);
    }
    p.gui
        .start_window_destruction(u64::from(ime), t.tid)
        .ok_or_else(|| failure("default IME window is already being destroyed"))?;
    Ok(Phase::ImeBeginDestroy)
}

fn set_client_rectangle(p: &mut Proc, handle: u32, result: u64) -> Result<(), Outcome> {
    let mut rectangle = [0; 16];
    p.space
        .rd(result, &mut rectangle)
        .map_err(|error| failure(format!("nonclient rectangle is inaccessible: {error:?}")))?;
    p.gui
        .set_window_client_rectangle(&mut p.vm, handle, rectangle)
        .map_err(|error| failure(format!("nonclient rectangle write failed: {error:?}")))
}

pub(super) fn resume(
    p: &mut Proc,
    t: &mut Thread,
    mut pending: Continuation,
    [output, length, status]: [u64; 3],
) -> Result<u64, Outcome> {
    if pending.phase == Phase::FreeImeExtra {
        if status as u32 as i32 != 0 || length as u32 != 0 || output != 0 {
            return Err(failure(
                "default IME extra storage release returned an unexpected result",
            ));
        }
        let ime = p.gui.threads[&t.tid]
            .default_ime_window
            .ok_or_else(|| failure("released default IME window is absent"))?;
        p.gui
            .close_window(&mut p.vm, ime)
            .map_err(|error| failure(format!("default IME window removal failed: {error:?}")))?;
        if pending.handle == ime {
            return Ok(pending.result);
        }
        pending.phase = Phase::NonClientDestroy;
        deliver(p, t, pending)?;
        return Err(Outcome::Continue);
    }
    if (status as u32 as i32) < 0 || length as u32 != CALLBACK_RETURN_BYTES {
        let _ = p.gui.close_window(&mut p.vm, pending.handle);
        return Err(failure(
            "USER window callback did not return its measured result",
        ));
    }
    let mut response = [0; CALLBACK_RETURN_BYTES as usize];
    p.space.rd(output, &mut response).map_err(|error| {
        failure(format!(
            "USER window callback result is inaccessible: {error:?}"
        ))
    })?;
    let value = qword(&response, 0);
    pending.phase = match pending.phase {
        Phase::LoadTheme => Phase::Measure,
        Phase::Measure => {
            if let Err(outcome) = measure_reply(p, pending.handle, &response) {
                let _ = p.gui.close_window(&mut p.vm, pending.handle);
                return Err(outcome);
            }
            Phase::NonClientCreate
        }
        Phase::NonClientCreate if value == 0 => {
            pending.result = 0;
            p.gui
                .start_window_destruction(u64::from(pending.handle), t.tid);
            Phase::NonClientDestroy
        }
        Phase::NonClientCreate => {
            let thread = &p.gui.threads[&t.tid];
            let window = p
                .gui
                .window(u64::from(pending.handle))
                .ok_or_else(|| failure("pending USER window is unavailable"))?;
            if !thread.ime_disabled
                && thread.default_ime_window.is_none()
                && matches!(window.creation.kind, WindowKind::Overlapped { .. })
            {
                Phase::AllocateImeExtra
            } else {
                Phase::NonClientRectangle
            }
        }
        Phase::AllocateImeExtra => {
            if value == 0 || qword(&response, 8) != 0 || qword(&response, 16) != 0 {
                return Err(failure(
                    "default IME extra storage allocation returned an unexpected result",
                ));
            }
            p.space
                .rd(value, &mut [0; DEFAULT_IME_EXTRA_BYTES as usize])
                .map_err(|error| {
                    failure(format!(
                        "default IME extra storage is inaccessible: {error:?}"
                    ))
                })?;
            open_default_ime(p, t, pending.handle, value)?;
            Phase::ImeNonClientCreate
        }
        Phase::ImeNonClientCreate if value == 0 => {
            return Err(failure(
                "installed default IME procedure rejected nonclient creation",
            ));
        }
        Phase::ImeNonClientCreate => Phase::ImeNonClientRectangle,
        Phase::ImeNonClientRectangle => {
            let ime = p.gui.threads[&t.tid].default_ime_window.ok_or_else(|| {
                failure("default IME window is absent during nonclient calculation")
            })?;
            set_client_rectangle(p, ime, qword(&response, 16))?;
            Phase::ImeCreate
        }
        Phase::ImeCreate if value == u64::MAX => {
            return Err(failure("installed default IME procedure rejected creation"));
        }
        Phase::ImeCreate => Phase::ImeSize,
        Phase::ImeSize => Phase::ImeMove,
        Phase::ImeMove => Phase::ImeStartup,
        Phase::ImeStartup => Phase::NonClientRectangle,
        Phase::NonClientRectangle => {
            set_client_rectangle(p, pending.handle, qword(&response, 16))?;
            Phase::Create
        }
        Phase::Create if value == u64::MAX => {
            pending.result = 0;
            p.gui
                .start_window_destruction(u64::from(pending.handle), t.tid);
            Phase::BeginDestroy
        }
        Phase::Create => return Ok(pending.result),
        Phase::BeginDestroy => Phase::Destroy,
        Phase::Destroy => begin_ime_destruction(p, t, pending.handle)?,
        Phase::ImeBeginDestroy => Phase::ImeDestroy,
        Phase::ImeDestroy => Phase::ImeNonClientDestroy,
        Phase::ImeNonClientDestroy => Phase::FreeImeExtra,
        Phase::FreeImeExtra => unreachable!("handled before the callback response is read"),
        Phase::NonClientDestroy => {
            p.gui
                .close_window(&mut p.vm, pending.handle)
                .map_err(|error| failure(format!("GUI window removal failed: {error:?}")))?;
            return Ok(pending.result);
        }
    };
    deliver(p, t, pending)?;
    Err(Outcome::Continue)
}
