//! PE process construction and Windows process parameters.

use crate::host::time::Instant;
use std::collections::BTreeMap;
use std::fs::File;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::{Proc, SpawnError, WindowsConfig, thread};
use crate::user::image::pe::{IMAGE_FILE_DLL, IMAGE_FILE_LARGE_ADDRESS_AWARE, PeImage};
use crate::user::mm::{AddressSpace, SpaceConfig};
use crate::user::windows::arch::WinArch;
use crate::user::windows::layout::{self, kuser, offsets};
use crate::user::windows::memory::{AllocKind, Mem, VirtualMemory, prot};
use crate::user::windows::objects::{Object, StdStream};
use crate::user::windows::{heap::Heaps, loader};

fn memory(e: impl std::fmt::Display) -> SpawnError {
    SpawnError::Memory(e.to_string())
}

/// PEB identity belongs to the process session, independently of token fields.
fn initialize_session_id(p: &mut Proc) -> Result<(), SpawnError> {
    let session = p.objects.wnf_queries().map_or(0, |queries| queries.session);
    p.space
        .w32(p.peb + offsets(p.arch).peb_session_id, session)
        .map_err(|e| memory(format!("{e:?}")))
}

/// Quotes one argument using the Microsoft C runtime backslash/quote rules.
/// Time and space are O(n) in UTF-8 bytes, with no change to Unicode scalars.
pub fn quote_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
        return arg.to_owned();
    }
    let mut out = String::from("\"");
    let mut slashes = 0;
    for ch in arg.chars() {
        if ch == '\\' {
            slashes += 1;
        } else {
            out.extend(std::iter::repeat_n(
                '\\',
                if ch == '"' { 2 * slashes + 1 } else { slashes },
            ));
            out.push(ch);
            slashes = 0;
        }
    }
    out.extend(std::iter::repeat_n('\\', 2 * slashes));
    out.push('"');
    out
}

/// argv[0] follows the distinct Microsoft C program-name rule: quotes toggle
/// grouping, but backslashes are literal, including before the closing quote.
fn quote_program(arg: &str) -> Result<String, SpawnError> {
    if arg.contains(['"', '\0']) {
        return Err(SpawnError::BadImage(
            "program argument cannot contain a quotation mark or NUL".into(),
        ));
    }
    Ok(if arg.is_empty() || arg.contains([' ', '\t']) {
        format!("\"{arg}\"")
    } else {
        arg.to_owned()
    })
}

impl WindowsConfig {
    /// Default guest environment independent of the host's Unix environment.
    pub fn default_environment(&self, arch: WinArch) -> Vec<(String, String)> {
        vec![
            ("SystemRoot".into(), "C:\\Windows".into()),
            ("WINDIR".into(), "C:\\Windows".into()),
            ("COMSPEC".into(), "C:\\Windows\\System32\\cmd.exe".into()),
            ("PATH".into(), "C:\\Windows\\System32;C:\\Windows".into()),
            ("TEMP".into(), "C:\\Temp".into()),
            ("TMP".into(), "C:\\Temp".into()),
            ("OS".into(), "Windows_NT".into()),
            ("PROCESSOR_ARCHITECTURE".into(), arch.env_name().into()),
            ("NUMBER_OF_PROCESSORS".into(), "1".into()),
            ("USERNAME".into(), self.user_name.clone()),
            ("COMPUTERNAME".into(), self.computer_name.clone()),
        ]
    }
}

fn alloc(p: &mut Proc, size: u64) -> Result<u64, SpawnError> {
    p.heaps
        .alloc(&mut p.vm, p.process_heap, size, true)
        .ok_or_else(|| memory("process heap exhausted"))
}

struct ParameterString {
    field: u64,
    units: Vec<u16>,
    bytes: u16,
}
impl ParameterString {
    fn new(field: u64, value: &str) -> Result<Self, SpawnError> {
        let units: Vec<_> = value.encode_utf16().collect();
        let bytes = units
            .len()
            .checked_mul(2)
            .filter(|n| *n <= 0xfffc)
            .ok_or_else(|| {
                SpawnError::BadImage("process parameter exceeds UNICODE_STRING length".into())
            })?;
        Ok(Self {
            field,
            units,
            bytes: bytes as u16,
        })
    }
}

fn align_parameter(value: u64, alignment: u64) -> Result<u64, SpawnError> {
    value
        .checked_add(alignment - 1)
        .map(|n| n & !(alignment - 1))
        .ok_or_else(|| memory("process-parameter size overflow"))
}

fn params(
    p: &mut Proc,
    image_path: &str,
    inherited_environment: Option<&[u8]>,
    inherited_standard: [Option<u32>; 3],
) -> Result<(), SpawnError> {
    let o = *offsets(p.arch);
    let cwd = String::from_utf16_lossy(&p.cwd);
    let command = if let Some(command) = &p.cfg.command_line {
        command.clone()
    } else {
        let mut command = quote_program(p.cfg.argv0.as_deref().unwrap_or(image_path))?;
        for argument in &p.cfg.args {
            command.push(' ');
            command.push_str(&quote_arg(argument));
        }
        command
    };
    let dll_path = p
        .native
        .as_ref()
        .map(|runtime| runtime.guest_directory.clone())
        .unwrap_or_else(|| loader::system_dir(p.arch).into());
    let strings = [
        ParameterString::new(o.pp_current_directory, &cwd)?,
        ParameterString::new(o.pp_image_path_name, image_path)?,
        ParameterString::new(o.pp_command_line, &command)?,
        ParameterString::new(o.pp_dll_path, &dll_path)?,
    ];
    let at = parameter_record(p, &o, &strings)?;
    p.params = at;
    // Both configured routes provide standard streams without a native guest
    // console session. Match DETACHED_PROCESS with STARTF_USESTDHANDLES rather
    // than asking installed KernelBase to create a ConDrv console server.
    p.space
        .wptr(at + o.pp_console_handle, o.ptr, p.arch.ptr(u64::MAX))
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        .w32(at + o.pp_window_flags, 0x100)
        .map_err(|e| memory(format!("{e:?}")))?;
    for ((stream, off), inherited) in [
        (StdStream::In, o.pp_std_input),
        (StdStream::Out, o.pp_std_output),
        (StdStream::Err, o.pp_std_error),
    ]
    .into_iter()
    .zip(inherited_standard)
    {
        let handle = inherited.unwrap_or_else(|| p.objects.insert(Object::Console(stream)));
        p.space
            .wptr(at + off, o.ptr, u64::from(handle))
            .map_err(|e| memory(format!("{e:?}")))?;
    }
    let configured;
    let block = if let Some(block) = inherited_environment {
        block
    } else {
        configured = environment(p, &dll_path)?;
        &configured
    };
    let buffer = alloc(p, block.len() as u64)?;
    p.space
        .wr(buffer, block)
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        .wptr(at + o.pp_environment, o.ptr, buffer)
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        .wptr(at + o.pp_environment_size, o.ptr, block.len() as u64)
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        .wptr(p.peb + o.peb_process_parameters, o.ptr, at)
        .map_err(|e| memory(format!("{e:?}")))?;
    Ok(())
}

fn parameter_record(
    p: &mut Proc,
    o: &layout::Offsets,
    strings: &[ParameterString],
) -> Result<u64, SpawnError> {
    // Keep the fixed header's ordinary heap-alignment padding zero. Installed
    // build29698 ARM64 RTL reads a pointer at +0x448, immediately after PHNT's
    // 22H2 prefix; placing the first UTF-16 string there makes it a pointer.
    let strings_offset = align_parameter(o.pp_size, 2 * o.ptr)?;
    let mut total = strings_offset;
    for string in strings {
        total = align_parameter(total, o.ptr)?;
        total = total
            .checked_add(u64::from(string.bytes) + 2)
            .ok_or_else(|| memory("process-parameter size overflow"))?;
    }
    total = align_parameter(total, o.ptr)?;
    let declared =
        u32::try_from(total).map_err(|_| memory("process-parameter extent exceeds ULONG"))?;
    // RTL relocates MaximumLength bytes and rebases these Unicode pointers.
    // Every string, including its terminator, must belong to this one block.
    let at = alloc(p, total)?;
    for field in [o.pp_maximum_length, o.pp_length] {
        p.space
            .w32(at + field, declared)
            .map_err(|e| memory(format!("{e:?}")))?;
    }
    p.space
        .w32(at + o.pp_flags, 1)
        .map_err(|e| memory(format!("{e:?}")))?;
    let mut cursor = strings_offset;
    for string in strings {
        cursor = align_parameter(cursor, o.ptr)?;
        let buffer = at + cursor;
        p.space
            .put_wstr(buffer, &string.units)
            .map_err(|e| memory(format!("{e:?}")))?;
        p.space
            .w16(at + string.field, string.bytes)
            .map_err(|e| memory(format!("{e:?}")))?;
        p.space
            .w16(at + string.field + 2, string.bytes + 2)
            .map_err(|e| memory(format!("{e:?}")))?;
        p.space
            .wptr(at + string.field + o.ptr, o.ptr, buffer)
            .map_err(|e| memory(format!("{e:?}")))?;
        cursor += u64::from(string.bytes) + 2;
    }
    Ok(at)
}

/// Create the native-layout parameters for a WoW64 child before publishing its handles.
/// Both records use the child's existing environment allocation and handle table.
pub(super) fn wow64_child_parameters(p: &mut Proc, native_peb: u64) -> Result<u64, SpawnError> {
    let source = p.params;
    let guest = offsets(WinArch::X86);
    let native = offsets(WinArch::X64);
    let memory_error = |fault| memory(format!("{fault:?}"));
    let mut strings = Vec::with_capacity(4);
    for (from, field) in [
        (guest.pp_current_directory, native.pp_current_directory),
        (guest.pp_image_path_name, native.pp_image_path_name),
        (guest.pp_command_line, native.pp_command_line),
        (guest.pp_dll_path, native.pp_dll_path),
    ] {
        let bytes = p.space.u16(source + from).map_err(memory_error)?;
        let pointer = p
            .space
            .u32(source + from + guest.ptr)
            .map_err(memory_error)?;
        let units = p
            .space
            .wunits(u64::from(pointer), usize::from(bytes) / 2)
            .map_err(memory_error)?;
        strings.push(ParameterString {
            field,
            units,
            bytes,
        });
    }
    let destination = parameter_record(p, native, &strings)?;
    for (from, to) in [
        (guest.pp_flags, native.pp_flags),
        (guest.pp_console_flags, native.pp_console_flags),
        (guest.pp_window_flags, native.pp_window_flags),
    ] {
        let value = p.space.u32(source + from).map_err(memory_error)?;
        p.space.w32(destination + to, value).map_err(memory_error)?;
    }
    for (from, to) in [
        (guest.pp_console_handle, native.pp_console_handle),
        (guest.pp_std_input, native.pp_std_input),
        (guest.pp_std_output, native.pp_std_output),
        (guest.pp_std_error, native.pp_std_error),
        (guest.pp_environment, native.pp_environment),
        (guest.pp_environment_size, native.pp_environment_size),
    ] {
        let value = p.space.u32(source + from).map_err(memory_error)?;
        let value = if from == guest.pp_console_handle && value == u32::MAX {
            u64::MAX
        } else {
            u64::from(value)
        };
        p.space.w64(destination + to, value).map_err(memory_error)?;
    }
    p.space
        .w64(native_peb + native.peb_process_parameters, destination)
        .map_err(memory_error)?;
    Ok(destination)
}

fn environment(p: &Proc, dll_path: &str) -> Result<Vec<u8>, SpawnError> {
    let mut env = p
        .cfg
        .env
        .clone()
        .unwrap_or_else(|| p.cfg.default_environment(p.arch));
    if p.cfg.env.is_none() {
        for (name, value) in &mut env {
            if name == "NUMBER_OF_PROCESSORS" {
                *value = p.virtual_cpus.to_string();
            }
        }
    }
    if p.cfg.env.is_none()
        && let Some(runtime) = p.native.as_ref()
    {
        let root = runtime.guest_root.clone();
        for (name, value) in &mut env {
            match name.as_str() {
                "SystemRoot" | "WINDIR" => *value = root.clone(),
                "COMSPEC" => *value = format!("{}\\cmd.exe", runtime.guest_directory),
                "PATH" => *value = format!("{dll_path};{root}"),
                _ => {}
            }
        }
    }
    let mut values = BTreeMap::new();
    for (name, value) in env.into_iter().chain(p.cfg.env_overrides.iter().cloned()) {
        if name.is_empty() || name.contains(['=', '\0']) || value.contains('\0') {
            return Err(SpawnError::BadImage("invalid environment variable".into()));
        }
        values.insert(name.to_uppercase(), (name, value));
    }
    let mut block = Vec::new();
    for (_, (name, value)) in values {
        block.extend(
            format!("{name}={value}")
                .encode_utf16()
                .flat_map(u16::to_le_bytes),
        );
        block.extend([0, 0]);
    }
    if block.is_empty() {
        block.extend([0, 0]);
    }
    block.extend([0, 0]);
    Ok(block)
}

pub(super) fn spawn(config: WindowsConfig) -> Result<Proc, SpawnError> {
    if !config.host_filesystem {
        return Err(SpawnError::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "host filesystem disabled; supply executable bytes",
        )));
    }
    let file = File::open(&config.exe_host_path).map_err(SpawnError::Io)?;
    spawn_file(config, &file, None)
}

pub(super) struct ChildStart<'a> {
    pub pid: u32,
    pub parent_pid: u32,
    pub ids: Arc<AtomicU32>,
    pub environment: &'a [u8],
    pub detect_manifest: bool,
    pub prohibited_characteristics: u16,
    pub io: super::family::ChildIo,
}

pub(super) fn spawn_file(
    config: WindowsConfig,
    file: &File,
    child: Option<ChildStart<'_>>,
) -> Result<Proc, SpawnError> {
    let bytes = if config.host_filesystem {
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut &*file, &mut bytes).map_err(SpawnError::Io)?;
        bytes
    } else {
        // The closed child path supplies a read-only file retained inside
        // the selected system directory. Apply the installed image bound.
        let mut reader = file.try_clone().map_err(SpawnError::Io)?;
        crate::user::windows::native::read_image_file(&mut reader).map_err(SpawnError::Io)?
    };
    spawn_image_file(config, bytes, Some(file), child)
}

pub(super) fn spawn_image(config: WindowsConfig, bytes: Vec<u8>) -> Result<Proc, SpawnError> {
    spawn_image_file(config, bytes, None, None)
}

fn spawn_image_file(
    mut config: WindowsConfig,
    bytes: Vec<u8>,
    file: Option<&File>,
    mut child: Option<ChildStart<'_>>,
) -> Result<Proc, SpawnError> {
    if !config.host_filesystem
        && (config.seed.is_none()
            || config.trace
            || config.guest_image_path.is_none()
            || !matches!(config.console, crate::user::console::Console::Captured(_)))
    {
        return Err(SpawnError::BadImage("closed filesystem configuration requires a seed, guest image path, captured console, and disabled host trace".into()));
    }
    let mut images = BTreeMap::new();
    for (name, bytes) in std::mem::take(&mut config.supplied_dlls) {
        let path = crate::user::windows::fs::full_path(&name, "C:\\")
            .filter(|_| {
                name.as_bytes().get(1) == Some(&b':')
                    && matches!(name.as_bytes().get(2), Some(b'\\' | b'/'))
                    && !name.contains('\0')
            })
            .ok_or_else(|| {
                SpawnError::BadImage("supplied DLL keys must be absolute Windows paths".into())
            })?
            .to_string_path()
            .to_ascii_lowercase();
        if images.insert(path, bytes).is_some() {
            return Err(SpawnError::BadImage(
                "case-colliding supplied DLL paths".into(),
            ));
        }
    }
    config.supplied_dlls = images;
    let pe = PeImage::parse(bytes).map_err(|e| SpawnError::BadImage(e.to_string()))?;
    let h = pe.headers();
    let arch = WinArch::from_machine(h.machine)
        .ok_or_else(|| SpawnError::BadImage(format!("unsupported PE machine {:#x}", h.machine)))?;
    if config.gameos_analysis && (!config.gameos || config.native_libraries || arch != WinArch::X64)
    {
        return Err(SpawnError::BadImage(
            "GameOS analysis requires an x64 guest and built-in Windows libraries".into(),
        ));
    }
    let prohibited = child.as_ref().map_or(IMAGE_FILE_DLL, |child| {
        IMAGE_FILE_DLL | child.prohibited_characteristics
    });
    if h.characteristics & prohibited != 0 {
        return Err(SpawnError::BadImage(
            if h.characteristics & IMAGE_FILE_DLL != 0 {
                "DLL cannot be started as a process executable".into()
            } else {
                "prohibited executable characteristics".into()
            },
        ));
    }
    let native = if config.native_libraries {
        let runtime =
            crate::user::windows::native::NativeRuntime::select(arch).map_err(SpawnError::Io)?;
        if !config.host_filesystem {
            config
                .drives
                .expose_installed_system_drive(&runtime.guest_root)
                .map_err(|reason| SpawnError::BadImage(reason.into()))?;
        }
        config.version = runtime.version.clone();
        Some(runtime)
    } else {
        None
    };
    let flush_information = native.as_ref().map_or_else(
        || Err("SystemFlushInformation requires selected native inputs".into()),
        crate::user::windows::native::flush_information,
    );
    let current_time_zone = if native.is_some() {
        super::super::native::capture_current_time_zone()
    } else {
        Err("current time-zone information requires selected native inputs".into())
    };
    let supported_architectures = native.as_ref().map_or_else(
        || Err("supported processor architectures requires selected native inputs".into()),
        |runtime| crate::user::windows::native::supported_architectures(runtime, arch),
    );
    let thread_access = if native.is_some() {
        crate::user::windows::security::thread::snapshot()
    } else {
        Ok(crate::user::windows::security::thread::Access::modeled())
    };
    let high = layout::user_limit(
        arch,
        h.characteristics & IMAGE_FILE_LARGE_ADDRESS_AWARE != 0,
    );
    // PEB/TEB and KUSER_SHARED_DATA fit below the allocation ceiling even
    // for non-large-address-aware x86: 0x7FFE1000 < 0x7FFF0000.
    let reserved_phys = if arch == WinArch::Arm64 {
        Vec::new()
    } else {
        crate::user::cpu::x86_64::RESERVED_PHYS.to_vec()
    };
    let unavailable: u64 = reserved_phys
        .iter()
        .map(|&(base, len)| config.arena_bytes.saturating_sub(base).min(len))
        .sum();
    let commit_limit = config.arena_bytes.saturating_sub(unavailable);
    let native_high = native
        .as_ref()
        .filter(|_| arch == WinArch::X86)
        .filter(|runtime| {
            super::wow64::wide_process_memory(
                runtime.object_namespace.native_machine,
                (
                    runtime.version.major,
                    runtime.version.minor,
                    runtime.version.build,
                ),
            )
        })
        .map_or(high, |_| layout::user_limit(WinArch::Arm64, true));
    let space = AddressSpace::new(SpaceConfig {
        va_limit: native_high,
        arena_bytes: config.arena_bytes,
        reserved_phys,
    })
    .map_err(memory)?;
    let mut vm = VirtualMemory::new_with_commit_limit(
        space.clone(),
        layout::LOWEST_USER_ADDRESS,
        high,
        commit_limit,
    );
    vm.reserve(
        Some(layout::SYSTEM_AREA),
        layout::SYSTEM_AREA_END - layout::SYSTEM_AREA,
        prot::READWRITE,
        AllocKind::Private,
        false,
        Some(Arc::from("[PEB/TEB]")),
    )
    .map_err(memory)?;
    vm.commit(layout::PEB_ADDRESS, 0x1000, prot::READWRITE)
        .map_err(memory)?;
    vm.reserve(
        Some(layout::KUSER_SHARED_DATA),
        0x1000,
        prot::READONLY,
        AllocKind::Private,
        false,
        Some(Arc::from("[KUSER_SHARED_DATA]")),
    )
    .map_err(memory)?;
    vm.commit(layout::KUSER_SHARED_DATA, 0x1000, prot::READONLY)
        .map_err(memory)?;
    crate::user::windows::system_time::map_shared_data(&space, native.is_some()).map_err(memory)?;
    let image_path = match &config.guest_image_path {
        Some(path) => crate::user::windows::fs::full_path(path, "C:\\")
            .ok_or_else(|| SpawnError::BadImage("invalid guest image path".into()))?
            .to_string_path(),
        None => config.drives.to_windows(&config.exe_host_path),
    };
    if config.guest_image_path.is_some() {
        config.guest_image_path = Some(image_path.clone());
    }
    let cwd = config.cwd.clone().unwrap_or_else(|| {
        if !config.host_filesystem {
            return "C:\\".into();
        }
        config
            .drives
            .to_windows(&std::env::current_dir().unwrap_or_default())
    });
    let cwd = crate::user::windows::fs::full_path(&cwd, "C:\\")
        .ok_or_else(|| SpawnError::BadImage("invalid Windows current directory".into()))?
        .to_string_path();
    let cwd = if cwd.ends_with('\\') {
        cwd
    } else {
        format!("{cwd}\\")
    };
    let seed = match config.seed {
        Some(seed) => seed,
        None => {
            let mut bytes = [0; 8];
            crate::user::entropy::fill(&mut bytes).map_err(SpawnError::Io)?;
            u64::from_le_bytes(bytes)
        }
    };
    let mut registry = native
        .as_ref()
        .map(|r| r.registry.clone())
        .unwrap_or_default();
    if native.is_none() && arch == WinArch::X64 && config.gameos {
        if config.host_filesystem {
            registry
                .mount_game_config(&config.exe_host_path)
                .map_err(SpawnError::Io)?;
        }
        if config.gameos_analysis {
            registry
                .mount_gameos_launch_info()
                .and_then(|()| registry.mount_gameos_offline_network())
                .map_err(SpawnError::Io)?;
        }
    }
    let object_namespace = if let Some(runtime) = &native {
        runtime.object_namespace.clone()
    } else if config.gameos_analysis {
        crate::user::windows::object_namespace::Namespace::gameos_analysis()
            .map_err(SpawnError::Io)?
    } else {
        Default::default()
    };
    let nls = native.as_ref().and_then(|r| r.nls.clone());
    let appcompat = native
        .as_ref()
        .map(|r| r.appcompat.clone())
        .unwrap_or_default();
    let mut objects = child
        .as_mut()
        .map(|child| std::mem::take(&mut child.io.objects))
        .unwrap_or_default();
    if let Some(runtime) = &native {
        objects.select_wnf_catalog(runtime.wnf_catalog.clone());
        if let super::super::gui::Availability::Available(inputs) = &runtime.gui {
            objects
                .assign_desktop(inputs.assigned_desktop.clone())
                .ok_or_else(|| memory("guest assigned-desktop handle allocation failed"))?;
        }
        if let Some(Ok(station)) = runtime.gui.window_station() {
            objects
                .assign_window_station(station.clone())
                .ok_or_else(|| memory("guest assigned-window-station handle allocation failed"))?;
        }
    }
    let performance_clock =
        super::super::performance_clock::PerformanceClock::select(native.is_some())
            .map_err(SpawnError::Io)?;
    let error_mode = super::error_mode::State::select(native.is_some()).map_err(SpawnError::Io)?;
    let quota_limits = super::quota::Limits::select(native.as_ref(), arch);
    let mut modules = loader::Modules::default();
    modules.mapped_win32u = native
        .as_ref()
        .and_then(|runtime| loader::services::MappedWin32u::select(runtime, arch));
    modules.mapped_wow64_kernelbase = native
        .as_ref()
        .and_then(|runtime| loader::services::MappedWow64KernelBase::select(runtime, arch));
    modules.mapped_wow64_user32 = native
        .as_ref()
        .and_then(|runtime| loader::services::MappedWow64User32::select(runtime, arch));
    let virtual_cpus = match config.cpus {
        Some(n) => n.clamp(1, crate::user::sched::MAX_VIRTUAL_CPUS),
        None => match config.threading_mode {
            crate::user::sched::UserThreadingMode::Deterministic => 1,
            crate::user::sched::UserThreadingMode::Auto if config.seed.is_some() => 1,
            crate::user::sched::UserThreadingMode::Auto
            | crate::user::sched::UserThreadingMode::Parallel => {
                crate::user::sched::resolve_virtual_cpus(None, config.threading_mode)
            }
        },
    };
    let mut p = Proc {
        arch,
        space,
        vm,
        cfg: Arc::new(config),
        gameos_com_security_initialized: false,
        gameos_xvc_input_events: [None; 32],
        app_notifications: Default::default(),
        native,
        quota_limits,
        flush_information,
        current_time_zone,
        supported_architectures,
        thread_access,
        image_information: Err("executable has not been mapped"),
        wow64: None,
        teb_arena: Default::default(),
        gui: super::super::gui::State::new(h.subsystem_version),
        registry,
        object_namespace,
        nls,
        appcompat,
        pid: child.as_ref().map_or(4, |child| child.pid),
        parent_pid: child.as_ref().map_or(0, |child| child.parent_pid),
        next_tid: child
            .as_ref()
            .map_or(8, |child| child.ids.load(Ordering::Acquire)),
        family_ids: child.as_ref().map(|child| Arc::clone(&child.ids)),
        virtual_cpus,
        parallel_in_flight: 0,
        children: Default::default(),
        creation_manifest: None,
        peb: layout::PEB_ADDRESS,
        params: 0,
        ansi_command_line: None,
        process_heap: 0,
        modules,
        loader: Default::default(),
        fibers: Default::default(),
        traps: Default::default(),
        objects,
        heaps: Heaps::new(if arch.is64() { 16 } else { 8 }),
        tls: Default::default(),
        seh: Default::default(),
        sync: Default::default(),
        crt: Default::default(),
        threads: BTreeMap::new(),
        exit_code: None,
        failure: None,
        start_time: Instant::now(),
        performance_clock,
        rng: seed,
        // Keep cookie derivation independent of the existing random stream.
        process_cookie: (seed ^ (seed >> 32)) as u32 ^ 0xA5A5_5A5A,
        error_mode,
        raise_um_exception_on_invalid_handle_close: false,
        priority_boost_disabled: false,
        console_host_process: 2,
        cwd: cwd.encode_utf16().collect(),
        exe_stack_reserve: h.stack_reserve,
        exe_stack_commit: h.stack_commit,
    };
    let host_path = p.cfg.exe_host_path.clone();
    loader::load_exe(&mut p, &pe, &host_path, image_path.clone()).map_err(|e| {
        SpawnError::Load {
            status: e.status,
            message: e.message,
        }
    })?;
    if let Some(runtime) = p.native.as_ref() {
        let installed = if file.is_none() {
            runtime.matching_executable(&image_path, pe.bytes())
        } else {
            None
        };
        p.modules.installed_executable =
            installed.is_some() || (file.is_some() && !p.cfg.host_filesystem);
        if let Some(file) = file.or(installed.as_ref())
            && let Some(filename) =
                super::super::mapped_filename::Filename::image(file).map_err(SpawnError::Io)?
        {
            p.vm.record_mapped_filename(p.modules.exe().base, filename)
                .map_err(memory)?;
        }
    }
    p.image_information =
        super::image_information::ImageInformation::capture(&pe, p.modules.exe().entry);
    if child.as_ref().is_some_and(|child| child.detect_manifest) {
        p.creation_manifest = loader::executable_manifest(&p, &pe);
    }
    p.process_heap = p
        .heaps
        .create(&mut p.vm, 0, h.heap_commit, 0)
        .ok_or_else(|| memory("cannot create process heap"))?;
    let o = *offsets(arch);
    if p.cfg.gameos && p.native.is_none() {
        let lock_size = crate::user::windows::sync::cs_size(&p) as u64;
        let lock = p
            .heaps
            .alloc(&mut p.vm, p.process_heap, lock_size, true)
            .ok_or_else(|| memory("cannot allocate the guest loader lock"))?;
        crate::user::windows::sync::cs_init(&mut p, lock, 0).map_err(|error| {
            memory(format!(
                "cannot initialize the guest loader lock: {error:?}"
            ))
        })?;
        p.space
            .wptr(p.peb + o.peb_loader_lock, o.ptr, lock)
            .map_err(|error| memory(format!("cannot publish the guest loader lock: {error:?}")))?;
        p.loader.guest_lock = Some(lock);
    }
    p.space
        .wptr(p.peb + o.peb_image_base, o.ptr, p.modules.exe().base)
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        // Installed RTL constructs its own heap during LdrInitializeThunk.
        // The Rust-map allocator remains private host-loader bookkeeping.
        .wptr(
            p.peb + o.peb_process_heap,
            o.ptr,
            if p.native.is_some() {
                0
            } else {
                p.process_heap
            },
        )
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        .w32(p.peb + o.peb_number_of_processors, p.virtual_cpus)
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        .w32(p.peb + o.peb_os_major, p.cfg.version.major)
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        .w32(p.peb + o.peb_os_minor, p.cfg.version.minor)
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        .w16(p.peb + o.peb_os_build, p.cfg.version.build as u16)
        .map_err(|e| memory(format!("{e:?}")))?;
    p.space
        .w32(p.peb + o.peb_os_platform_id, 2)
        .map_err(|e| memory(format!("{e:?}")))?;
    initialize_session_id(&mut p)?;
    params(
        &mut p,
        &image_path,
        child.as_ref().map(|child| child.environment),
        child.as_ref().map_or([None; 3], |child| child.io.standard),
    )?;
    if let Some(runtime) = p.native.as_ref() {
        let schema = runtime.apisets.bytes.clone();
        let base =
            p.vm.reserve(
                None,
                schema.len() as u64,
                prot::READONLY,
                AllocKind::Private,
                false,
                Some(Arc::from("[ApiSetMap]")),
            )
            .map_err(memory)?;
        p.vm.commit(base, schema.len() as u64, prot::READONLY)
            .map_err(memory)?;
        p.vm.poke(base, &schema)
            .map_err(|e| memory(format!("{e:?}")))?;
        // Modern private PEB layout; native schema header is checked by the
        // Windows integration probe rather than inferred from public padding.
        p.space
            .wptr(p.peb + o.peb_api_set_map, o.ptr, base)
            .map_err(|e| memory(format!("{e:?}")))?;
        let traps =
            p.vm.reserve(
                None,
                0x1000,
                prot::READONLY,
                AllocKind::Private,
                false,
                Some(Arc::from("[native process frontiers]")),
            )
            .map_err(|e| memory(format!("{e:?}")))?;
        p.vm.commit(traps, 0x1000, prot::READONLY).map_err(memory)?;
        p.vm.set_reported(traps, 0x1000, prot::EXECUTE_READ);
        use crate::user::windows::traps::SlotKind;
        let mut slots = vec![
            SlotKind::CallbackReturn,
            SlotKind::ThreadStart,
            SlotKind::FiberStart,
            SlotKind::DispatcherRetry,
        ];
        if p.arch == WinArch::X64 {
            slots.extend((0..8).map(SlotKind::Arm64EcHelper));
        }
        p.traps.add(traps, slots, 0x1000 / 16);
    }
    // Pseudo process handles must resolve independently of whether a real
    // process handle has ever been duplicated. The internal reference keeps
    // this object alive until the entire table is drained at shutdown.
    let process_object = p
        .objects
        .try_create(Object::Process {
            pid: p.pid,
            exit_code: None,
        })
        .ok_or_else(|| memory("process object capacity exhausted"))?;
    p.objects.retain(process_object);
    loader::ldr::init(&mut p).map_err(|e| SpawnError::Load {
        status: e.status,
        message: e.message,
    })?;
    (if p.native.is_some() && h.subsystem == 1 {
        loader::load_dll(&mut p, "ntdll.dll").map(|_| ())
    } else {
        loader::load_system_dlls(&mut p)
    })
    .and_then(|_| loader::finish_exe(&mut p, &pe))
    .map_err(|e| SpawnError::Load {
        status: e.status,
        message: e.message,
    })?;
    if let Some(base) = p.vm.code_bitmap_address().map_err(memory)? {
        // The kernel supplies this guest-owned address before the first RTL
        // instruction. Installed NTDLL initializes its own cached globals.
        p.space
            .wptr(p.peb + o.peb_ec_code_bitmap, o.ptr, base)
            .map_err(|e| memory(format!("{e:?}")))?;
    }
    let shared = layout::KUSER_SHARED_DATA;
    p.vm.poke(
        shared + kuser::QPC_FREQUENCY,
        &p.performance_clock.frequency().to_le_bytes(),
    )
    .map_err(|e| memory(format!("{e:?}")))?;
    let physical_pages = u32::try_from(p.vm.commit_limit() / crate::user::mm::PAGE_SIZE)
        .map_err(|_| memory("Windows physical page count exceeds ULONG"))?;
    for (off, value) in [
        (kuser::NT_BUILD_NUMBER, p.cfg.version.build),
        (kuser::NT_MAJOR_VERSION, p.cfg.version.major),
        (kuser::NT_MINOR_VERSION, p.cfg.version.minor),
        (
            kuser::NT_PRODUCT_TYPE,
            u32::from(p.cfg.version.product_type),
        ),
        (kuser::ACTIVE_PROCESSOR_COUNT, p.virtual_cpus),
        (kuser::NUMBER_OF_PHYSICAL_PAGES, physical_pages),
        (kuser::TICK_COUNT_MULTIPLIER, 1 << 24),
    ] {
        p.vm.poke(shared + off, &value.to_le_bytes())
            .map_err(|e| memory(format!("{e:?}")))?;
    }
    if let Some(generation) = p.nls.as_ref().and_then(|nls| nls.mui_generation()) {
        p.vm.poke(
            shared + kuser::LANG_GENERATION_COUNT,
            &generation.to_le_bytes(),
        )
        .map_err(|e| memory(format!("{e:?}")))?;
    }
    p.vm.poke(shared + kuser::PRODUCT_TYPE_IS_VALID, &[1])
        .map_err(|e| memory(format!("{e:?}")))?;
    p.vm.poke(
        shared + kuser::NATIVE_PROCESSOR_ARCHITECTURE,
        &super::processor::native_arch(&p)
            .map_err(|status| SpawnError::Load {
                status,
                message: "native kernel architecture is not supported".into(),
            })?
            .processor_architecture()
            .to_le_bytes(),
    )
    .map_err(|e| memory(format!("{e:?}")))?;
    let system_root = p
        .native
        .as_ref()
        .map(|runtime| runtime.guest_root.clone())
        .unwrap_or_else(|| "C:\\Windows".into());
    if system_root.encode_utf16().count() >= 260 {
        return Err(memory("Windows root exceeds KUSER_SHARED_DATA capacity"));
    }
    p.vm.poke(
        shared + kuser::NT_SYSTEM_ROOT,
        &format!("{system_root}\0")
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .map_err(|e| memory(format!("{e:?}")))?;
    super::wow64::initialize(&mut p).map_err(|status| SpawnError::Load {
        status,
        message: "cannot initialize guest-owned WoW64 startup state".into(),
    })?;
    super::chpe::initialize(&mut p).map_err(|status| SpawnError::Load {
        status,
        message: "cannot initialize measured guest-owned CHPE creation state".into(),
    })?;
    let entry = p.modules.exe().entry;
    let tid = thread::create(&mut p, entry, 0, 0, true).map_err(|status| SpawnError::Load {
        status,
        message: "cannot create main thread".into(),
    })?;
    // The shared array covers baseline PF indices 0..64. Class 250 covers
    // the separate extended indices 64..192. Use the actual created CPU;
    // the readonly guest page must never expose the host's capabilities.
    let cpu = &p.threads[&tid].cpu;
    let features: [u8; 64] = std::array::from_fn(|feature| {
        u8::from(crate::user::windows::dll::processor_feature_present(
            cpu,
            feature as u32,
        ))
    });
    p.vm.poke(shared + kuser::PROCESSOR_FEATURES, &features)
        .map_err(|e| memory(format!("{e:?}")))?;
    crate::user::windows::system_time::publish(&p.space)
        .map_err(|error| memory(format!("Windows shared system time: {error}")))?;
    Ok(p)
}

#[cfg(test)]
#[path = "start/parameters_tests.rs"]
mod parameters_tests;

#[cfg(test)]
#[path = "start/token_session_id_tests.rs"]
mod token_session_id_tests;

#[cfg(all(test, windows))]
#[path = "start/mui_generation_tests.rs"]
mod mui_generation_tests;

#[cfg(test)]
mod tests {
    use super::{quote_arg, quote_program};
    #[test]
    fn quotes_empty_spaces_quotes_and_trailing_backslashes() {
        assert_eq!(quote_arg(""), "\"\"");
        assert_eq!(quote_arg("plain"), "plain");
        assert_eq!(quote_arg("a b"), "\"a b\"");
        assert_eq!(quote_arg("a\"b"), "\"a\\\"b\"");
        assert_eq!(quote_arg("a b\\"), "\"a b\\\\\"");
    }

    #[test]
    fn program_quoting_does_not_double_literal_trailing_backslashes() {
        assert_eq!(quote_program("a b\\").unwrap(), "\"a b\\\"");
        assert_eq!(quote_program("a b\\\\").unwrap(), "\"a b\\\\\"");
        assert_eq!(quote_program("").unwrap(), "\"\"");
        assert_eq!(quote_program("plain\\").unwrap(), "plain\\");
        assert!(quote_program("a\"b").is_err());
        assert!(quote_program("a\0b").is_err());
    }
}
