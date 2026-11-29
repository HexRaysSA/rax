//! Built-in DLL registry. Unimplemented exports are loader errors rather than
//! fabricated successful operations.

mod appnotify;
pub mod crt;
mod environment;
mod etw;
pub(crate) mod fibers;
mod files;
pub(crate) mod fls;
mod function_table;
mod gameos;
mod handles;
mod kernel;
pub(crate) mod libraries;
mod locks;
mod native;
mod nls;
mod path_strings;
mod pointer_encoding;
mod rtl_string;
mod security_descriptor;
#[cfg(test)]
pub(crate) use native::memory_usage_replay;
#[cfg(test)]
pub(crate) use native::object_name_replay;
#[cfg(test)]
pub(crate) use native::power::information_with as processor_power_information_with;
mod slist;
mod splay;
mod stack_probe;
mod switchback;
mod sysinfo;
mod threading;
pub(crate) mod threadpool;

use super::hle::Export;

pub(crate) use appnotify::AppNotifications;
pub(crate) use files::finish_close;
pub(crate) use native::{WOW64_BASE_CREATE_PROCESS, WOW64_BASE_NLS, WOW64_USER_CONNECT};
pub(crate) use sysinfo::processor_feature_present;

/// Context buffers at the raw kernel boundary can have a different layout
/// from the public logical-process API. Keep their shared input semantics.
pub(crate) fn native_context_service(
    context: &mut super::hle::Ctx,
    arch: super::arch::WinArch,
) -> Option<super::hle::ApiResult> {
    match context.api.name {
        "NtContinue" => Some(native::continue_context_with_arch(context, arch)),
        "NtRaiseException" => Some(native::raise_with_arch(context, arch)),
        "NtGetContextThread" => Some(native::get_thread_context_with_arch(context, arch)),
        "NtSetContextThread" => Some(native::set_thread_context_with_arch(context, arch)),
        _ => None,
    }
}

/// Kernel services share the existing NT implementations, never Rtl helpers.
pub(crate) fn nt_service(
    name: &str,
    arch: super::arch::WinArch,
) -> Option<&'static super::hle::Api> {
    native::EXPORTS
        .iter()
        .chain(native::WAIT_EXPORTS)
        .chain(native::SEMAPHORE_EXPORTS)
        .chain(native::TIMER2_EXPORTS)
        .chain(native::READ_MEMORY_EXPORTS)
        .chain(native::PROCESSOR_FEATURE_EXPORTS)
        .chain(native::NATIVE_SYSTEM_EXPORTS)
        .chain(native::WOW64_CSR_EXPORTS)
        .chain(native::THREAD_OPEN_EXPORTS)
        .chain(native::MEMORY_PREFETCH_EXPORTS)
        .chain(native::KEY_QUERY_EXPORTS)
        .chain(native::KEY_OPEN_EX_EXPORTS)
        .chain(native::KEY_ENUMERATION_EXPORTS)
        .chain(native::KEY_SET_EXPORTS)
        .chain(native::KEY_NOTIFY_EXPORTS)
        .chain(native::EVENT_OPEN_EXPORTS)
        .chain(native::KEY_MULTIPLE_QUERY_EXPORTS)
        .chain(native::FILE_INFORMATION_EXPORTS)
        .chain(native::FILE_STATE_SET_EXPORTS)
        .chain(native::FILE_READ_EXPORTS)
        .chain(native::FILE_DIRECTORY_EXPORTS)
        .chain(native::THREAD_LIFECYCLE_EXPORTS)
        .chain(native::THREAD_CREATE_EXPORTS)
        .chain(native::THREAD_QUERY_EXPORTS)
        .chain(native::FILE_SIGNING_EXPORTS)
        .chain(native::TRACE_EVENT_EXPORTS)
        .chain(native::SIGNING_COMPARE_EXPORTS)
        .chain(native::POWER_INFORMATION_EXPORTS)
        .chain(native::INSTRUCTION_CACHE_EXPORTS)
        .chain(native::ALPC_CONNECT_EXPORTS)
        .chain(native::OBJECT_DUPLICATION_EXPORTS)
        .chain(native::MAPPED_FILE_IDENTITY_EXPORTS)
        .chain(native::EXTENDED_SECTION_VIEW_EXPORTS)
        .chain(native::PROCESS_WRITE_BARRIER_EXPORTS)
        .chain(native::OBJECT_QUERY_EXPORTS)
        .chain(native::THREAD_ALERT_EXPORTS)
        .chain(native::EVENT_CLEAR_EXPORTS)
        .chain(native::THREAD_CONTEXT_EXPORTS)
        .chain(native::PROCESS_FAMILY_EXPORTS)
        .chain(native::KEY_VALUE_ENUMERATION_EXPORTS)
        .chain(native::EXTENDED_SECTION_UNMAP_EXPORTS)
        .chain(native::DELAY_EXPORTS)
        .chain(native::APC_QUEUE_EXPORTS)
        .chain(native::KEY_CREATE_EXPORTS)
        .chain(native::PROCESS_OPEN_EXPORTS)
        .chain(native::INSTALLED_ONLY_SERVICES)
        .chain(native::MULTIPLE_WAIT_EXPORTS)
        .chain(native::EVENT_QUERY_EXPORTS)
        .find_map(|export| {
            if export.name == name
                && export.name.starts_with("Nt")
                && export.archs.has(arch)
                && let super::hle::Item::Func(api) = &export.item
            {
                Some(api)
            } else {
                None
            }
        })
}

/// A synthetic PE DLL and its export tables.
pub struct BuiltinDll {
    /// Case-folded import name.
    pub name: &'static str,
    /// Loader display name.
    pub display: &'static str,
    /// PE subsystem (IMAGE_SUBSYSTEM_WINDOWS_CUI).
    pub subsystem: u16,
    /// Named export tables; the first occurrence of a name takes precedence.
    pub exports: &'static [&'static [Export]],
}

impl std::fmt::Debug for BuiltinDll {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BuiltinDll")
            .field("name", &self.name)
            .finish()
    }
}

static NTDLL: BuiltinDll = BuiltinDll {
    name: "ntdll.dll",
    display: "ntdll.dll",
    subsystem: 3,
    exports: &[
        native::EXPORTS,
        slist::NTDLL_EXPORTS,
        native::WAIT_EXPORTS,
        native::SEMAPHORE_EXPORTS,
        native::TIMER2_EXPORTS,
        native::READ_MEMORY_EXPORTS,
        native::PROCESSOR_FEATURE_EXPORTS,
        native::NATIVE_SYSTEM_EXPORTS,
        native::WOW64_CSR_EXPORTS,
        native::THREAD_OPEN_EXPORTS,
        native::MEMORY_PREFETCH_EXPORTS,
        native::KEY_QUERY_EXPORTS,
        native::KEY_OPEN_EX_EXPORTS,
        native::KEY_ENUMERATION_EXPORTS,
        native::KEY_SET_EXPORTS,
        native::KEY_NOTIFY_EXPORTS,
        native::EVENT_OPEN_EXPORTS,
        native::KEY_MULTIPLE_QUERY_EXPORTS,
        native::FILE_INFORMATION_EXPORTS,
        native::FILE_STATE_SET_EXPORTS,
        native::FILE_READ_EXPORTS,
        native::FILE_DIRECTORY_EXPORTS,
        native::THREAD_LIFECYCLE_EXPORTS,
        native::THREAD_CREATE_EXPORTS,
        native::THREAD_QUERY_EXPORTS,
        native::FILE_SIGNING_EXPORTS,
        native::TRACE_EVENT_EXPORTS,
        native::SIGNING_COMPARE_EXPORTS,
        native::POWER_INFORMATION_EXPORTS,
        native::INSTRUCTION_CACHE_EXPORTS,
        native::ALPC_CONNECT_EXPORTS,
        native::OBJECT_DUPLICATION_EXPORTS,
        native::MAPPED_FILE_IDENTITY_EXPORTS,
        native::EXTENDED_SECTION_VIEW_EXPORTS,
        native::PROCESS_WRITE_BARRIER_EXPORTS,
        native::OBJECT_QUERY_EXPORTS,
        native::THREAD_ALERT_EXPORTS,
        native::EVENT_CLEAR_EXPORTS,
        native::THREAD_CONTEXT_EXPORTS,
        native::PROCESS_FAMILY_EXPORTS,
        native::KEY_VALUE_ENUMERATION_EXPORTS,
        native::EXTENDED_SECTION_UNMAP_EXPORTS,
        native::DELAY_EXPORTS,
        native::APC_QUEUE_EXPORTS,
        native::KEY_CREATE_EXPORTS,
        etw::NTDLL_EXPORTS,
        pointer_encoding::NTDLL_EXPORTS,
        function_table::IMAGE_LOOKUP_EXPORTS,
        locks::NTDLL_CRITICAL_EXPORTS,
        crt::MEMORY_EXPORTS,
        crt::STRING_EXPORTS,
        gameos::EXPORTS,
        rtl_string::EXPORTS,
        libraries::NTDLL_EXPORTS,
        locks::RESOURCE_EXPORTS,
        kernel::NTDLL_HEAP_EXPORTS,
        sysinfo::NTDLL_VERSION_EXPORTS,
        crt::NTDLL_STRING_EXPORTS,
        locks::NTDLL_SRW_FORWARDS,
        gameos::GRAPHICS_EXPORTS,
        locks::NTDLL_ONCE_EXPORTS,
        native::EXTENDED_SECTION_CREATE_EXPORTS,
        kernel::NTDLL_LAST_ERROR_EXPORTS,
        sysinfo::NTDLL_GLOBAL_DATA_EXPORTS,
        sysinfo::NTDLL_CPU_NUMBER_EXPORTS,
        sysinfo::NTDLL_DEVICE_FAMILY_EXPORTS,
        libraries::API_SET_QUERY_EXPORTS,
        native::TOKEN_PACKAGE_EXPORTS,
        libraries::DLL_SHUTDOWN_EXPORTS,
        locks::NTDLL_CRITICAL_QUERY_EXPORTS,
        sysinfo::STATE_SEPARATION_EXPORTS,
        native::PROCESS_OPEN_EXPORTS,
        rtl_string::COMPARE_EXPORTS,
        threadpool::NATIVE_ANALYSIS_EXPORTS,
        gameos::wnf::EXPORTS,
        native::NTDLL_SID_EXPORTS,
        splay::EXPORTS,
        sysinfo::NTDLL_PRODUCT_TYPE_EXPORTS,
        etw::SQM_EXPORTS,
        libraries::IMAGE_OPTIONS_EXPORTS,
        native::APPCONTAINER_PATH_EXPORTS,
        native::IO_CANCEL_EXPORTS,
        native::OBJECT_COMPARE_EXPORTS,
        native::MULTIPLE_WAIT_EXPORTS,
        native::EVENT_QUERY_EXPORTS,
        native::NTDLL_SID_LIFETIME_EXPORTS,
        native::OBJECT_SECURITY_EXPORTS,
        security_descriptor::NATIVE_EXPORTS,
        switchback::EXPORTS,
        stack_probe::EXPORTS,
        native::ALPC_CONNECT_PORT_EXPORTS,
    ],
};
static KERNEL32: BuiltinDll = BuiltinDll {
    name: "kernel32.dll",
    display: "KERNEL32.DLL",
    subsystem: 3,
    exports: &[
        kernel::EXPORTS,
        function_table::EXPORTS,
        kernel::X86_SEH_EXPORTS,
        libraries::EXPORTS,
        fibers::EXPORTS,
        fls::EXPORTS,
        handles::EXPORTS,
        threading::EXPORTS,
        locks::EXPORTS,
        files::EXPORTS,
        kernel::VCH_EXPORTS,
        slist::KERNEL_FORWARDS,
        sysinfo::EXPORTS,
        sysinfo::KERNEL32_FORWARDS,
        kernel::ERROR_MODE_EXPORTS,
        kernel::PROCESS_WRITE_BARRIER_EXPORTS,
        pointer_encoding::KERNEL_FORWARDS,
        threadpool::KERNEL32_FORWARDS,
        locks::ONCE_EXPORTS,
        kernel::LOCAL_MEMORY_EXPORTS,
        sysinfo::SYSTEM_PATH_EXPORTS,
        environment::EXPORTS,
        native::WIN32_PROCESS_QUERY_EXPORTS,
        libraries::FILE_NAME_EXPORTS,
        sysinfo::SYSTEM_INFO_EXPORTS,
        files::ATTRIBUTES_EXPORTS,
        threading::SEMAPHORE_EX_EXPORTS,
        sysinfo::TOPOLOGY_EXPORTS,
        threading::PROCESS_PRIORITY_EXPORTS,
        kernel::STARTUP_INFO_EXPORTS,
        libraries::LOAD_EX_EXPORTS,
        sysinfo::XSTATE_FORWARDS,
        native::WIN32_DEVICE_CONTROL_EXPORTS,
        sysinfo::CPU_NUMBER_FORWARDS,
        threading::SYNC_EX_EXPORTS,
        sysinfo::WINDOWS_DIRECTORY_EXPORTS,
        files::FINAL_PATH_EXPORTS,
        threadpool::KERNEL32_WORK_FORWARDS,
        threadpool::KERNEL32_WAIT_FORWARDS,
        kernel::DEBUG_STRING_FORWARDS,
        threading::OPEN_MAPPING_FORWARDS,
        kernel::PROCESS_SESSION_FORWARDS,
        locks::MANUAL_ONCE_FORWARDS,
        sysinfo::COMPUTER_NAME_FORWARDS,
        threadpool::KERNEL32_CALLBACK_HINT_FORWARDS,
        native::KERNEL32_MITIGATION_FORWARDS,
        kernel::GLOBAL_MEMORY_EXPORTS,
        sysinfo::WIN32_VERSION_FORWARDS,
        threading::THREAD_PRIORITY_FORWARDS,
        threading::THREAD_AFFINITY_FORWARDS,
        native::KERNEL32_THREAD_OPEN_FORWARDS,
        sysinfo::PRECISE_TIME_FORWARDS,
        nls::KERNEL32_FORWARDS,
        native::IO_COMPLETION_FORWARDS,
        kernel::FAIL_FAST_FORWARDS,
        security_descriptor::QUERY_FORWARDS,
        sysinfo::MEMORY_STATUS_FORWARDS,
    ],
};
static KERNELBASE: BuiltinDll = BuiltinDll {
    name: "kernelbase.dll",
    display: "KERNELBASE.dll",
    subsystem: 3,
    exports: &[
        kernel::EXPORTS,
        function_table::EXPORTS,
        libraries::EXPORTS,
        fibers::EXPORTS,
        fls::EXPORTS,
        handles::EXPORTS,
        threading::EXPORTS,
        locks::EXPORTS,
        files::EXPORTS,
        kernel::VCH_EXPORTS,
        slist::KERNEL_FORWARDS,
        sysinfo::EXPORTS,
        kernel::ERROR_MODE_EXPORTS,
        kernel::PROCESS_WRITE_BARRIER_EXPORTS,
        etw::KERNEL_FORWARDS,
        native::WIN32_REGISTRY_EXPORTS,
        pointer_encoding::KERNEL_FORWARDS,
        threadpool::TIMER_EXPORTS,
        crt::KERNELBASE_INIT_FORWARDS,
        crt::KERNELBASE_ONEXIT_EXPORTS,
        locks::ONCE_EXPORTS,
        native::WIN32_TOKEN_EXPORTS,
        kernel::LOCAL_MEMORY_EXPORTS,
        sysinfo::SYSTEM_PATH_EXPORTS,
        path_strings::EXPORTS,
        environment::EXPORTS,
        native::WIN32_PROCESS_QUERY_EXPORTS,
        libraries::FILE_NAME_EXPORTS,
        sysinfo::SYSTEM_INFO_EXPORTS,
        files::ATTRIBUTES_EXPORTS,
        threading::SEMAPHORE_EX_EXPORTS,
        sysinfo::TOPOLOGY_EXPORTS,
        threading::PROCESS_PRIORITY_EXPORTS,
        kernel::STARTUP_INFO_EXPORTS,
        libraries::LOAD_EX_EXPORTS,
        crt::KERNELBASE_TIME_FORWARDS,
        libraries::DELAY_EXPORTS,
        sysinfo::XSTATE_EXPORTS,
        native::WIN32_DEVICE_CONTROL_EXPORTS,
        sysinfo::CPU_NUMBER_FORWARDS,
        threading::SYNC_EX_EXPORTS,
        sysinfo::WINDOWS_DIRECTORY_EXPORTS,
        files::FINAL_PATH_EXPORTS,
        libraries::API_SET_QUERY_FORWARDS,
        threadpool::WORK_EXPORTS,
        native::WIN32_REGISTRY_ENUM_EXPORTS,
        native::WIN32_PROCESS_TOKEN_EXPORTS,
        native::USER_CLASSES_EXPORTS,
        gameos::ANALYSIS_WER_EXPORTS,
        gameos::ANALYSIS_SERVICE_EXPORTS,
        gameos::ANALYSIS_COM_EXPORTS,
        threadpool::WAIT_EXPORTS,
        kernel::DEBUG_STRING_EXPORTS,
        threading::OPEN_MAPPING_EXPORTS,
        native::WIN32_SID_EXPORTS,
        kernel::PROCESS_SESSION_EXPORTS,
        locks::MANUAL_ONCE_EXPORTS,
        native::WELL_KNOWN_SID_EXPORTS,
        gameos::ANALYSIS_DEVELOPER_MODE_EXPORTS,
        sysinfo::COMPUTER_NAME_EXPORTS,
        security_descriptor::EXPORTS,
        native::WIN32_REVERT_EXPORTS,
        gameos::ANALYSIS_EDP_EXPORTS,
        threadpool::CALLBACK_HINT_EXPORTS,
        appnotify::EXPORTS,
        native::WIN32_REGISTRY_CREATE_QUERY_EXPORTS,
        native::WIN32_PROCESS_MITIGATION_EXPORTS,
        kernel::GLOBAL_MEMORY_EXPORTS,
        sysinfo::WIN32_VERSION_EXPORTS,
        threading::THREAD_PRIORITY_EXPORTS,
        threading::THREAD_AFFINITY_EXPORTS,
        native::WIN32_THREAD_OPEN_EXPORTS,
        sysinfo::PRECISE_TIME_EXPORTS,
        nls::EXPORTS,
        native::WIN32_SID_LIFETIME_EXPORTS,
        native::WIN32_IO_COMPLETION_EXPORTS,
        kernel::FAIL_FAST_EXPORTS,
        security_descriptor::QUERY_EXPORTS,
        sysinfo::MEMORY_STATUS_EXPORTS,
    ],
};
static MSVCRT: BuiltinDll = BuiltinDll {
    name: "msvcrt.dll",
    display: "msvcrt.dll",
    subsystem: 3,
    exports: &[
        crt::ALLOCATION_EXPORTS,
        crt::STATE_EXPORTS,
        crt::MEMORY_EXPORTS,
        crt::STRING_EXPORTS,
        crt::INIT_EXPORTS,
        crt::MSVCRT_INIT_EXPORTS,
        crt::MSVCRT_STARTUP_EXPORTS,
        crt::STDIO_EXPORTS,
        crt::MSVCRT_STDIO_EXPORTS,
        crt::NEW_HANDLER_EXPORTS,
        crt::MSVCRT_ONEXIT_EXPORTS,
        crt::MSVCRT_WIDE_BUFFER_FORMAT_EXPORTS,
    ],
};
static UCRTBASE: BuiltinDll = BuiltinDll {
    name: "ucrtbase.dll",
    display: "ucrtbase.dll",
    subsystem: 3,
    exports: &[
        crt::ALLOCATION_EXPORTS,
        crt::STATE_EXPORTS,
        crt::UCRT_STATE_EXPORTS,
        crt::MEMORY_EXPORTS,
        crt::STRING_EXPORTS,
        crt::UCRT_STRING_EXPORTS,
        crt::INIT_EXPORTS,
        crt::UCRT_INIT_EXPORTS,
        crt::UCRT_STARTUP_EXPORTS,
        crt::UCRT_BOOTSTRAP_EXPORTS,
        crt::UCRT_ONEXIT_EXPORTS,
        crt::UCRT_REGISTRATION_EXPORTS,
        crt::UCRT_EXIT_EXPORTS,
        crt::UCRT_FATAL_EXPORTS,
        crt::UCRT_SIGNAL_EXPORTS,
        crt::STDIO_EXPORTS,
        crt::UCRT_STDIO_EXPORTS,
        crt::UCRT_EXCEPTION_FILTER_EXPORTS,
        crt::NEW_HANDLER_EXPORTS,
        crt::UCRT_LOCALE_EXPORTS,
        crt::UCRT_STREAM_BUFFER_EXPORTS,
        crt::UCRT_MATH_EXPORTS,
        crt::UCRT_PRIVATE_FORWARDS,
        crt::UCRT_SECURE_STRING_EXPORTS,
        crt::UCRT_CASE_STRING_EXPORTS,
        crt::UCRT_SCALAR_MATH_EXPORTS,
        crt::UCRT_BUFFER_FORMAT_EXPORTS,
        crt::UCRT_TIME_EXPORTS,
        crt::UCRT_RANDOM_EXPORTS,
        crt::UCRT_RTTI_CLEANUP_EXPORTS,
        crt::UCRT_WIDE_BUFFER_FORMAT_EXPORTS,
        crt::UCRT_BASE_ALLOCATION_FORWARDS,
        crt::UCRT_ALIGNED_ALLOCATION_EXPORTS,
        crt::UCRT_SECURE_BUFFER_FORMAT_EXPORTS,
        crt::UCRT_SECURE_COPY_EXPORTS,
        crt::UCRT_BOUNDED_BUFFER_FORMAT_EXPORTS,
        crt::UCRT_SECURE_WIDE_BUFFER_FORMAT_EXPORTS,
    ],
};
static VCRUNTIME140: BuiltinDll = BuiltinDll {
    name: "vcruntime140.dll",
    display: "VCRUNTIME140.dll",
    subsystem: 3,
    exports: &[crt::VCRUNTIME_MEMORY_EXPORTS, crt::VCRUNTIME_STRING_EXPORTS],
};

/// Legacy compatibility hook; it has always performed no initialization.
///
/// Built-in data is now initialized transactionally by the loader before
/// publication. This retained public function does not repeat or bypass that
/// transaction, and calling it after loading leaves guest-owned cells intact.
#[deprecated(note = "built-in data initialization is owned by the loader transaction")]
pub fn init_data_exports(_: &mut super::process::Proc, _: usize) {}

/// Unpublished, loader-local ownership of a built-in's initialized data.
/// Successful CRT storage belongs to the process, not a native importer's
/// dynamic load journal. Failure before publication must abort this receipt.
pub(crate) enum PreparedDataExports {
    None,
    Crt {
        startup: crt::startup::PreparedStartup,
        stdio: crt::stdio::PreparedStdio,
    },
}

impl PreparedDataExports {
    /// Commits only host ownership after all fallible loader links succeed.
    pub(crate) fn commit(self, p: &mut super::process::Proc) {
        match self {
            Self::None => {}
            Self::Crt { startup, stdio } => {
                startup.commit(p);
                stdio.commit(p);
            }
        }
    }

    /// Releases unpublished storage without consulting guest pointer cells.
    pub(crate) fn abort(
        self,
        p: &mut super::process::Proc,
    ) -> Result<(), super::loader::LoadError> {
        match self {
            Self::None => Ok(()),
            Self::Crt { startup, stdio } => {
                // Attempt both releases even if one detects invalid ownership.
                let a = stdio.abort(p);
                let b = startup.abort(p);
                a.and(b)
            }
        }
    }
}

/// Prepares data after image mapping, before module/LDR/trap publication.
/// The CRT preparer owns cleanup of partial work when returning an error.
pub(crate) fn prepare_data_exports(
    p: &mut super::process::Proc,
    dll: &'static BuiltinDll,
    base: u64,
    symbols: &[(&'static str, super::loader::builtin::BuiltinSym)],
) -> Result<PreparedDataExports, super::loader::LoadError> {
    match dll.name {
        "msvcrt.dll" | "ucrtbase.dll" => {
            let startup = crt::startup::prepare(p, dll, base, symbols)?;
            match crt::stdio::prepare(p, dll, base, symbols) {
                Ok(stdio) => Ok(PreparedDataExports::Crt { startup, stdio }),
                Err(error) => {
                    if let Err(cleanup) = startup.abort(p) {
                        p.fail(format!(
                            "CRT startup rollback: {cleanup:?}; original: {error:?}"
                        ));
                    }
                    Err(error)
                }
            }
        }
        _ => Ok(PreparedDataExports::None),
    }
}

/// Finds a built-in DLL by case-folded import name.
pub fn find(name: &str) -> Option<&'static BuiltinDll> {
    match name {
        "ntdll.dll" => Some(&NTDLL),
        "kernel32.dll" => Some(&KERNEL32),
        "kernelbase.dll" => Some(&KERNELBASE),
        "msvcrt.dll" => Some(&MSVCRT),
        "ucrtbase.dll" => Some(&UCRTBASE),
        "vcruntime140.dll" => Some(&VCRUNTIME140),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user::windows::arch::WinArch;

    #[test]
    fn portable_gameos_product_query_is_separate_from_installed_startup_policy() {
        let name = "NtQueryLicenseValue";
        assert!(nt_service(name, WinArch::Arm64).is_some());
        assert!(nt_service(name, WinArch::X64).is_some());
        assert!(nt_service(name, WinArch::X86).is_some());
        let portable = NTDLL
            .exports
            .iter()
            .flat_map(|table| table.iter())
            .find_map(|export| match &export.item {
                crate::user::windows::hle::Item::Func(api) if export.name == name => Some(api),
                _ => None,
            })
            .unwrap();
        assert!(!std::ptr::eq(
            portable,
            nt_service(name, WinArch::X64).unwrap()
        ));
    }

    #[test]
    fn builtin_tables_have_no_shadowed_architecture_specific_exports() {
        for dll in [
            &NTDLL,
            &KERNEL32,
            &KERNELBASE,
            &MSVCRT,
            &UCRTBASE,
            &VCRUNTIME140,
        ] {
            for arch in WinArch::ALL {
                let mut names = std::collections::HashSet::new();
                for export in dll.exports.iter().flat_map(|table| table.iter()) {
                    if export.archs.has(arch) {
                        assert!(
                            names.insert(export.name),
                            "{} {:?}: {}",
                            dll.name,
                            arch,
                            export.name
                        );
                    }
                }
            }
        }
    }

    /// Every forwarder names a built-in DLL that exports a function by that
    /// name on each architecture the forwarder exists on.
    #[test]
    fn builtin_forwarders_resolve_to_builtin_functions() {
        use crate::user::windows::hle::Item;
        let mut checked = 0;
        for dll in [
            &NTDLL,
            &KERNEL32,
            &KERNELBASE,
            &MSVCRT,
            &UCRTBASE,
            &VCRUNTIME140,
        ] {
            for export in dll.exports.iter().flat_map(|table| table.iter()) {
                let Item::Forward(to) = export.item else {
                    continue;
                };
                let (module, symbol) = to.split_once('.').expect("MODULE.Symbol");
                let target = find(&format!("{}.dll", module.to_ascii_lowercase()))
                    .unwrap_or_else(|| panic!("{}: {} forwards to a missing DLL", dll.name, to));
                for arch in WinArch::ALL {
                    if !export.archs.has(arch) {
                        continue;
                    }
                    let found = target.exports.iter().flat_map(|t| t.iter()).any(|e| {
                        e.name == symbol && e.archs.has(arch) && matches!(e.item, Item::Func(_))
                    });
                    assert!(
                        found,
                        "{} {arch:?}: {} -> {to} dangles",
                        dll.name, export.name
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
    }

    /// A KERNEL32 forwarder binds to the NTDLL function itself, as
    /// GetProcAddress does on Windows.
    #[test]
    fn kernel32_forwarders_bind_to_the_ntdll_addresses() {
        use crate::user::windows::loader::{self, SymRef};
        use crate::user::windows::process::{WindowsConfig, WindowsProcess};
        let mut config = WindowsConfig::new("forward-test.exe", vec![]);
        config.seed = Some(1);
        config.arena_bytes = 64 << 20;
        let mut process = WindowsProcess::spawn_image(
            config,
            include_bytes!("../../../../tests/fixtures/user/windows/bin/x64/smoke.exe").to_vec(),
        )
        .unwrap();
        let p = process.state_mut();
        let kernel32 = loader::load_dll(p, "kernel32.dll").unwrap();
        let ntdll = loader::load_dll(p, "ntdll.dll").unwrap();
        let mut address = |module: usize, name: &str| {
            loader::lookup(p, module, &SymRef::Name(name.as_bytes().to_vec(), None))
                .unwrap()
                .unwrap_or_else(|| panic!("{name} is not exported"))
        };
        for (kernel_name, ntdll_name) in [
            ("RtlCaptureContext", "RtlCaptureContext"),
            ("InitializeSListHead", "RtlInitializeSListHead"),
            ("InterlockedPopEntrySList", "RtlInterlockedPopEntrySList"),
            ("EncodePointer", "RtlEncodePointer"),
            ("DecodePointer", "RtlDecodePointer"),
        ] {
            assert_eq!(
                address(kernel32, kernel_name),
                address(ntdll, ntdll_name),
                "{kernel_name}"
            );
        }
    }

    #[test]
    fn core_crt_contract_binds_to_the_ucrt_initializers() {
        use crate::user::windows::loader::{self, SymRef};
        use crate::user::windows::process::{WindowsConfig, WindowsProcess};
        let mut config = WindowsConfig::new("core-crt.exe", vec![]);
        config.seed = Some(1);
        config.arena_bytes = 64 << 20;
        let mut process = WindowsProcess::spawn_image(
            config,
            include_bytes!("../../../../tests/fixtures/user/windows/bin/x64/smoke.exe").to_vec(),
        )
        .unwrap();
        let p = process.state_mut();
        let core = loader::load_dll(p, "api-ms-win-core-crt-l2-1-0.dll").unwrap();
        let ucrt = loader::load_dll(p, "ucrtbase.dll").unwrap();
        for name in [b"_initterm".as_slice(), b"_initterm_e"] {
            let name = SymRef::Name(name.to_vec(), None);
            let target = loader::lookup(p, ucrt, &name).unwrap().unwrap();
            assert_eq!(loader::lookup(p, core, &name).unwrap(), Some(target));
        }
    }

    #[test]
    fn crt_hosts_are_distinct_and_exports_use_cdecl() {
        use crate::user::windows::hle::{Conv, Item};
        assert!(!std::ptr::eq(
            find("msvcrt.dll").unwrap(),
            find("ucrtbase.dll").unwrap()
        ));
        for dll in [&MSVCRT, &UCRTBASE] {
            assert!(dll.exports.iter().map(|t| t.len()).sum::<usize>() > 30);
            for export in dll.exports.iter().flat_map(|table| table.iter()) {
                if let Item::Func(api) = &export.item {
                    assert_eq!(api.conv, Conv::Cdecl, "{} {}", dll.name, export.name);
                }
            }
            assert!(
                !dll.exports
                    .iter()
                    .flat_map(|t| t.iter())
                    .any(|e| e.name == "printf")
            );
        }
        assert!(
            UCRTBASE
                .exports
                .iter()
                .flat_map(|t| t.iter())
                .any(|e| e.name == "_get_errno")
        );
        assert!(
            !MSVCRT
                .exports
                .iter()
                .flat_map(|t| t.iter())
                .any(|e| e.name == "_get_errno")
        );
        for name in ["strnlen", "wcsnlen"] {
            assert!(
                UCRTBASE
                    .exports
                    .iter()
                    .flat_map(|t| t.iter())
                    .any(|e| e.name == name)
            );
            assert!(
                !MSVCRT
                    .exports
                    .iter()
                    .flat_map(|t| t.iter())
                    .any(|e| e.name == name)
            );
        }
        for dll in [&MSVCRT, &UCRTBASE, &VCRUNTIME140] {
            assert!(
                !dll.exports
                    .iter()
                    .flat_map(|t| t.iter())
                    .any(|e| e.name.starts_with("wmem"))
            );
        }
        let names: std::collections::HashSet<_> = VCRUNTIME140
            .exports
            .iter()
            .flat_map(|t| t.iter())
            .map(|e| e.name)
            .collect();
        assert_eq!(names.len(), 11);
        assert!(names.contains("memcpy") && names.contains("wcschr"));
        assert!(!names.contains("__CxxFrameHandler3"));
    }

    #[test]
    fn initializer_admission_distinguishes_legacy_compatibility_from_ucrt_imports() {
        use crate::user::windows::hle::{Arg, Conv, Item};
        for arch in WinArch::ALL {
            for (dll, expected) in [
                (
                    &MSVCRT,
                    if arch == WinArch::Arm64 {
                        &["_initterm", "_initterm_e"][..]
                    } else {
                        &["_initterm"][..]
                    },
                ),
                (&UCRTBASE, &["_initterm", "_initterm_e"][..]),
                (&VCRUNTIME140, &[][..]),
            ] {
                let found: Vec<_> = dll
                    .exports
                    .iter()
                    .flat_map(|table| table.iter())
                    .filter(|export| export.archs.has(arch) && export.name.starts_with("_initterm"))
                    .map(|export| {
                        let Item::Func(api) = &export.item else {
                            panic!("initializer must be callable");
                        };
                        assert_eq!(api.conv, Conv::Cdecl);
                        assert_eq!(api.args, &[Arg::Ptr, Arg::Ptr]);
                        export.name
                    })
                    .collect();
                assert_eq!(found, expected, "{} {arch:?}", dll.name);
            }
        }
    }
}
