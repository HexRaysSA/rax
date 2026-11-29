//! Native DLL services whose numbers are independent of an NT syscall table.

use super::super::hle::{ApiResult, Archs, Arg::*, Conv::Stdcall, Ctx, Export, Flow};
use super::super::memory::Mem;
use super::super::nt::status::*;

mod access_check;
mod alert;
mod allocate;
mod alpc;
mod alpc_connect;
mod apc_queue;
mod apphelp;
mod client_open;
mod delay;
mod device_control;
pub(super) use device_control::WIN32_EXPORTS as WIN32_DEVICE_CONTROL_EXPORTS;
mod directory;
mod events;
mod file_attributes;
pub(super) use file_attributes::win32_attributes;
mod file_create;
mod file_directory;
mod file_information;
pub(super) mod file_name_origin;
mod file_open;
mod file_pipe;
mod file_read;
mod file_state_set;
mod file_write;
mod gameos_xvc;

pub(super) static IO_CANCEL_EXPORTS: &[Export] = &[Export::func(
    "NtCancelIoFileEx",
    Stdcall,
    &[Ptr, Ptr, Ptr],
    gameos_xvc::cancel_io,
)];

pub(super) static OBJECT_COMPARE_EXPORTS: &[Export] = &[Export::func(
    "NtCompareObjects",
    Stdcall,
    &[Ptr, Ptr],
    object_duplicate::compare,
)];
mod hotpatch;
pub(super) mod instruction_cache;
mod io_completion;
pub(super) use io_completion::{
    KERNEL32_FORWARDS as IO_COMPLETION_FORWARDS, WIN32_EXPORTS as WIN32_IO_COMPLETION_EXPORTS,
};
mod license;
mod memory_cfg;
mod memory_prefetch;
mod mutant;
mod named_object;
mod nls;
mod object_create;
mod object_duplicate;
mod object_query;
mod object_security;
mod private_namespace;
#[cfg(test)]
pub(crate) use object_query::object_name_replay;
mod performance_counter;
pub(crate) mod power;
mod process_basic;
mod process_console;
mod process_create;
mod process_handle_close;
mod process_mitigation;
mod process_open;
mod process_query;
mod process_set;
mod process_tls;
mod process_token;
mod query;
#[cfg(test)]
pub(crate) use query::memory_usage_replay;
mod raise;
mod read_memory;
mod registry;
pub(super) use registry::{
    USER_CLASSES_EXPORTS, WIN32_REGISTRY_CREATE_QUERY_EXPORTS, WIN32_REGISTRY_ENUM_EXPORTS,
    WIN32_REGISTRY_EXPORTS,
};
mod section_create;
mod section_map;
mod section_query;
mod secure_connect;
mod semaphore;
mod signing;
mod symbolic_link;
mod system_time;
mod thread_alert;
mod thread_context;
mod thread_create;
mod thread_lifecycle;
mod thread_open;
mod thread_query;
mod thread_set;
mod timers;
mod token;
mod token_adjust;
mod token_attributes;
mod token_duplicate;
mod token_query;
pub(super) use process_query::{
    KERNEL32_MITIGATION_FORWARDS, WIN32_PROCESS_MITIGATION_EXPORTS, WIN32_PROCESS_QUERY_EXPORTS,
};
pub(super) use token::{WIN32_PROCESS_TOKEN_EXPORTS, WIN32_REVERT_EXPORTS, WIN32_TOKEN_EXPORTS};
pub(super) use token_query::APPCONTAINER_PATH_EXPORTS;
pub(super) use token_query::sid::{
    NTDLL_SID_EXPORTS, NTDLL_SID_LIFETIME_EXPORTS, WELL_KNOWN_SID_EXPORTS, WIN32_SID_EXPORTS,
    WIN32_SID_LIFETIME_EXPORTS,
};
mod topology;
mod trace;
mod trace_event;
mod unicode_name;
mod virtual_memory;
mod volume_query;
mod wait;
mod wait_packet;
mod wnf;
mod wnf_query;
mod worker_factory;
mod wow64_csr;
mod wow64_process_memory;
mod write_memory;

pub(super) static TOKEN_PACKAGE_EXPORTS: &[Export] = &[Export::func(
    "RtlQueryPackageClaims",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
    token_attributes::query_package_claims,
)];

pub(super) static EXPORTS: &[Export] = &[
    Export::func(
        "NtCreateFile",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr, Ptr, I32, I32, I32, I32, Ptr, I32],
        file_create::create,
    ),
    Export::func(
        "NtWriteFile",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, I32, Ptr, Ptr],
        file_write::write,
    ),
    Export::func(
        "NtAlpcSendWaitReceivePort",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
        alpc::send_wait_receive,
    ),
    Export::func(
        "NtOpenFile",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr, I32, I32],
        file_open::open,
    ),
    Export::func(
        "NtDeviceIoControlFile",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, I32, Ptr, I32, Ptr, I32],
        device_control::control,
    ),
    Export::func(
        "NtQueryVolumeInformationFile",
        Stdcall,
        &[Ptr, Ptr, Ptr, I32, I32],
        volume_query::query,
    ),
    Export::func(
        "NtQueryAttributesFile",
        Stdcall,
        &[Ptr, Ptr],
        file_attributes::basic,
    ),
    Export::func(
        "NtQueryInformationByName",
        Stdcall,
        &[Ptr, Ptr, Ptr, I32, I32],
        file_attributes::by_name::query,
    ),
    Export::func(
        "NtQueryFullAttributesFile",
        Stdcall,
        &[Ptr, Ptr],
        file_attributes::full,
    ),
    Export::func(
        "NtCreateMutant",
        Stdcall,
        &[Ptr, I32, Ptr, I32],
        mutant::create,
    ),
    Export::func("NtOpenMutant", Stdcall, &[Ptr, I32, Ptr], mutant::open),
    Export::func("NtReleaseMutant", Stdcall, &[Ptr, Ptr], mutant::release),
    Export::func(
        "NtQueryMutant",
        Stdcall,
        &[Ptr, I32, Ptr, I32, Ptr],
        mutant::query,
    ),
    Export::func(
        "NtApphelpCacheControl",
        Stdcall,
        &[I32, Ptr],
        apphelp::control,
    ),
    Export::func("RtlNtStatusToDosError", Stdcall, &[I32], status_error),
    Export::func(
        "NtTerminateProcess",
        Stdcall,
        &[Ptr, I32],
        terminate_process,
    ),
    Export::func("NtTerminateThread", Stdcall, &[Ptr, I32], terminate_thread),
    Export::func("NtClose", Stdcall, &[Ptr], close),
    // Installed x86 leaf returns with RET12; the fourth PHNT parameter is
    // absent from that ABI. Native64 accepts the declared fourth unused slot.
    Export::func(
        "NtInitializeNlsFiles",
        Stdcall,
        &[Ptr, Ptr, Ptr],
        nls::initialize::initialize,
    )
    .only(Archs::X86),
    Export::func(
        "NtInitializeNlsFiles",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr],
        nls::initialize::initialize,
    )
    .only(Archs::WIN64),
    Export::func(
        "NtConnectPort",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
        secure_connect::connect_plain,
    ),
    Export::func(
        "NtSecureConnectPort",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
        secure_connect::connect,
    ),
    Export::func(
        "NtCreateSection",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr, I32, I32, Ptr],
        section_create::create,
    ),
    Export::func(
        "NtQuerySection",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr, Ptr],
        section_query::query,
    ),
    Export::func(
        "NtCreatePrivateNamespace",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr],
        private_namespace::create,
    ),
    Export::func(
        "NtOpenPrivateNamespace",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr],
        private_namespace::open,
    ),
    Export::func(
        "NtDeletePrivateNamespace",
        Stdcall,
        &[Ptr],
        private_namespace::delete,
    ),
    Export::func(
        "NtOpenDirectoryObject",
        Stdcall,
        &[Ptr, I32, Ptr],
        directory::open,
    ),
    Export::func(
        "NtOpenSymbolicLinkObject",
        Stdcall,
        &[Ptr, I32, Ptr],
        directory::open_link,
    ),
    Export::func(
        "NtQuerySymbolicLinkObject",
        Stdcall,
        &[Ptr, Ptr, Ptr],
        symbolic_link::query,
    ),
    Export::func(
        "NtAllocateVirtualMemory",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, I32, I32],
        alloc,
    ),
    Export::func("NtFreeVirtualMemory", Stdcall, &[Ptr, Ptr, Ptr, I32], free),
    Export::func(
        "NtAllocateVirtualMemoryEx",
        Stdcall,
        &[Ptr, Ptr, Ptr, I32, I32, Ptr, I32],
        allocate::extended,
    ),
    Export::func(
        "NtProtectVirtualMemory",
        Stdcall,
        &[Ptr, Ptr, Ptr, I32, Ptr],
        protect,
    ),
    Export::func("NtContinue", Stdcall, &[Ptr, I32], continue_context),
    Export::func("RtlCaptureContext", Stdcall, &[Ptr], capture_context),
    Export::func("NtRaiseException", Stdcall, &[Ptr, Ptr, I32], raise::raise),
    Export::func(
        "RtlUnwind",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr],
        crate::user::windows::seh::x86::rtl_unwind,
    )
    .only(Archs::X86),
    Export::func(
        "NtQuerySystemInformation",
        Stdcall,
        &[I32, Ptr, I32, Ptr],
        query::system_information,
    ),
    Export::func(
        "NtQuerySystemInformationEx",
        Stdcall,
        &[I32, Ptr, I32, Ptr, I32, Ptr],
        topology::information,
    ),
    Export::func(
        "NtQueryInformationProcess",
        Stdcall,
        &[Ptr, I32, Ptr, I32, Ptr],
        process_query::information,
    ),
    Export::func(
        "NtCreateEvent",
        Stdcall,
        &[Ptr, I32, Ptr, I32, I32],
        events::create,
    ),
    Export::func("NtSetEvent", Stdcall, &[Ptr, Ptr], events::set),
    Export::func("NtResetEvent", Stdcall, &[Ptr, Ptr], events::reset),
    Export::func(
        "NtTraceControl",
        Stdcall,
        &[I32, Ptr, I32, Ptr, I32, Ptr],
        trace::control,
    ),
    Export::func(
        "NtSetWnfProcessNotificationEvent",
        Stdcall,
        &[Ptr],
        wnf::register_event,
    ),
    Export::func(
        "NtSubscribeWnfStateChange",
        Stdcall,
        &[Ptr, I32, I32, Ptr],
        wnf::subscribe,
    ),
    Export::func(
        "NtUnsubscribeWnfStateChange",
        Stdcall,
        &[Ptr],
        wnf::unsubscribe,
    ),
    Export::func(
        "NtCreateIoCompletion",
        Stdcall,
        &[Ptr, I32, Ptr, I32],
        io_completion::create,
    ),
    Export::func(
        "NtCreateWorkerFactory",
        Stdcall,
        &[Ptr, I32, Ptr, Ptr, Ptr, Ptr, Ptr, I32, Ptr, Ptr],
        worker_factory::create,
    ),
    Export::func(
        "NtSetInformationWorkerFactory",
        Stdcall,
        &[Ptr, I32, Ptr, I32],
        worker_factory::set_information,
    ),
    Export::func(
        "NtCreateWaitCompletionPacket",
        Stdcall,
        &[Ptr, I32, Ptr],
        wait_packet::create,
    ),
    Export::func(
        "NtAssociateWaitCompletionPacket",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, I32, Ptr, Ptr],
        wait_packet::associate,
    ),
    Export::func(
        "NtCancelWaitCompletionPacket",
        Stdcall,
        &[Ptr, I32],
        wait_packet::cancel,
    ),
    Export::func(
        "NtCreateTimer2",
        Stdcall,
        &[Ptr, Ptr, Ptr, I32, I32],
        timers::create,
    ),
    Export::func(
        "NtManageHotPatch",
        Stdcall,
        &[I32, Ptr, I32, Ptr],
        hotpatch::manage,
    ),
    Export::func("NtOpenKey", Stdcall, &[Ptr, I32, Ptr], registry::open),
    Export::func(
        "NtQueryValueKey",
        Stdcall,
        &[Ptr, Ptr, I32, Ptr, I32, Ptr],
        registry::query,
    ),
    Export::func(
        "NtGetNlsSectionPtr",
        Stdcall,
        &[I32, I32, Ptr, Ptr, Ptr],
        nls::get,
    ),
    Export::func(
        "NtGetMUIRegistryInfo",
        Stdcall,
        &[I32, Ptr, Ptr],
        nls::mui::query,
    ),
    Export::func("NtUnmapViewOfSection", Stdcall, &[Ptr, Ptr], nls::unmap),
    Export::func(
        "NtQueryVirtualMemory",
        Stdcall,
        &[Ptr, Ptr, I32, Ptr, Ptr, Ptr],
        virtual_memory::query,
    ),
    Export::func(
        "NtSetInformationProcess",
        Stdcall,
        &[Ptr, I32, Ptr, I32],
        process_set::information,
    ),
    Export::func(
        "NtSetInformationThread",
        Stdcall,
        &[Ptr, I32, Ptr, I32],
        thread_set::information,
    ),
    Export::func(
        "NtOpenProcessToken",
        Stdcall,
        &[Ptr, I32, Ptr],
        process_token::open,
    ),
    Export::func(
        "NtOpenThreadToken",
        Stdcall,
        &[Ptr, I32, I32, Ptr],
        token::open_thread,
    ),
    Export::func(
        "NtOpenSection",
        Stdcall,
        &[Ptr, I32, Ptr],
        directory::open_section,
    ),
    Export::func(
        "NtMapViewOfSection",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, I32, I32, I32],
        section_map::map,
    ),
    Export::func(
        "NtQueryPerformanceCounter",
        Stdcall,
        &[Ptr, Ptr],
        performance_counter::query,
    ),
    Export::func("NtQuerySystemTime", Stdcall, &[Ptr], system_time::query),
    Export::func("NtTestAlert", Stdcall, &[], alert::test),
    Export::func(
        "NtAdjustPrivilegesToken",
        Stdcall,
        &[Ptr, I32, Ptr, I32, Ptr, Ptr],
        token_adjust::privileges,
    ),
    Export::func(
        "NtQueryInformationToken",
        Stdcall,
        &[Ptr, I32, Ptr, I32, Ptr],
        token_query::information,
    ),
    Export::func(
        "NtQuerySecurityAttributesToken",
        Stdcall,
        &[Ptr, Ptr, I32, Ptr, I32, Ptr],
        token_attributes::query,
    ),
    Export::func(
        "NtAccessCheck",
        Stdcall,
        &[Ptr, Ptr, I32, Ptr, Ptr, Ptr, Ptr, Ptr],
        access_check::access,
    ),
    Export::func(
        "NtQueryWnfStateData",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
        wnf_query::query,
    ),
];

// Appended after all existing families by the DLL registry, preserving ordinals.
pub(super) static FILE_INFORMATION_EXPORTS: &[Export] = &[Export::func(
    "NtQueryInformationFile",
    Stdcall,
    &[Ptr, Ptr, Ptr, I32, I32],
    file_information::query,
)];

// The registry appends this family last, retaining every existing ordinal.
pub(super) static FILE_STATE_SET_EXPORTS: &[Export] = &[Export::func(
    "NtSetInformationFile",
    Stdcall,
    &[Ptr, Ptr, Ptr, I32, I32],
    file_state_set::set,
)];

// Append this table after all existing NTDLL families to preserve their
// synthetic PE ordinals and trap addresses. Kernel lookup shares this table.
pub(super) static WAIT_EXPORTS: &[Export] = &[Export::func(
    "NtWaitForSingleObject",
    Stdcall,
    &[Ptr, I32, Ptr],
    wait::single,
)];

pub(super) static MULTIPLE_WAIT_EXPORTS: &[Export] = &[Export::func(
    "NtWaitForMultipleObjects",
    Stdcall,
    &[I32, Ptr, I32, I32, Ptr],
    wait::multiple,
)];
// Appended after the native wait table: existing ordinals and trap RVAs stay stable.
pub(super) static SEMAPHORE_EXPORTS: &[Export] = &[
    Export::func(
        "NtCreateSemaphore",
        Stdcall,
        &[Ptr, I32, Ptr, I32, I32],
        semaphore::create,
    ),
    Export::func(
        "NtOpenSemaphore",
        Stdcall,
        &[Ptr, I32, Ptr],
        semaphore::open,
    ),
    Export::func(
        "NtReleaseSemaphore",
        Stdcall,
        &[Ptr, I32, Ptr],
        semaphore::release,
    ),
    Export::func(
        "NtQuerySemaphore",
        Stdcall,
        &[Ptr, I32, Ptr, I32, Ptr],
        semaphore::query,
    ),
];

// Append after every prior family: existing ordinals and trap RVAs are stable.
pub(super) static TIMER2_EXPORTS: &[Export] = &[
    Export::func("NtSetTimer2", Stdcall, &[Ptr, Ptr, Ptr, Ptr], timers::set),
    Export::func("NtCancelTimer2", Stdcall, &[Ptr, Ptr], timers::cancel),
];

fn status_error(c: &mut Ctx) -> ApiResult {
    Flow::ret(u64::from(super::super::nt::status_to_error(c.u32(0)?)))
}
// Keep preceding synthetic PE ordinals and trap addresses unchanged.
pub(super) static READ_MEMORY_EXPORTS: &[Export] = &[Export::func(
    "NtReadVirtualMemory",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr, Ptr],
    read_memory::read,
)];

// Separate tail table: retain every existing synthetic export ordinal.
pub(super) static PROCESSOR_FEATURE_EXPORTS: &[Export] = &[Export::func(
    "NtWow64IsProcessorFeaturePresent",
    Stdcall,
    &[I32],
    super::sysinfo::is_processor_feature_present,
)
.only(Archs::X86)];

// Append a new family so prior ordinals and native service trap slots survive.
pub(super) static NATIVE_SYSTEM_EXPORTS: &[Export] = &[Export::func(
    "NtWow64GetNativeSystemInformation",
    Stdcall,
    &[I32, Ptr, I32, Ptr],
    query::wow64_information,
)
.only(Archs::X86)];

// The installed NTDLL issues this syscall. Keep the synthetic PE export
// ordinals and trap slots where existing callers expect them.
const QUERY_SECURITY_OBJECT: Export = Export::func(
    "NtQuerySecurityObject",
    Stdcall,
    &[Ptr, I32, Ptr, I32, Ptr],
    object_security::query,
);
pub(super) static OBJECT_SECURITY_EXPORTS: &[Export] = &[QUERY_SECURITY_OBJECT];

const CONNECT_ALPC_PORT: Export = Export::func(
    "NtAlpcConnectPort",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr, I32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
    alpc::connect,
);
pub(super) static ALPC_CONNECT_PORT_EXPORTS: &[Export] = &[CONNECT_ALPC_PORT];

pub(super) static INSTALLED_ONLY_SERVICES: &[Export] = &[
    QUERY_SECURITY_OBJECT,
    CONNECT_ALPC_PORT,
    Export::func(
        "NtIsUILanguageComitted",
        Stdcall,
        &[],
        nls::mui::ui_language_commitment,
    )
    .only(Archs::X86),
    Export::func(
        "NtQueryLicenseValue",
        Stdcall,
        &[Ptr, Ptr, Ptr, I32, Ptr],
        license::query_startup_value,
    ),
    Export::func(
        "NtCreateNamedPipeFile",
        Stdcall,
        &[
            Ptr, I32, Ptr, Ptr, I32, I32, I32, I32, I32, I32, I32, I32, I32, Ptr,
        ],
        file_pipe::create,
    )
    .only(Archs::ARM64_X86),
    Export::func(
        "NtOpenThreadTokenEx",
        Stdcall,
        &[Ptr, I32, I32, I32, Ptr],
        token::open_thread_ex,
    )
    .only(Archs::ARM64),
    Export::func(
        "NtOpenProcessTokenEx",
        Stdcall,
        &[Ptr, I32, I32, Ptr],
        process_token::open_ex,
    )
    .only(Archs::ARM64),
    Export::func(
        "NtDuplicateToken",
        Stdcall,
        &[Ptr, I32, Ptr, I32, I32, Ptr],
        token_duplicate::duplicate,
    )
    .only(Archs::WIN64),
    Export::func(
        "NtQueryInstallUILanguage",
        Stdcall,
        &[Ptr],
        nls::mui::installed_ui_language,
    )
    .only(Archs::X86),
    Export::func(
        "NtAlpcQueryInformation",
        Stdcall,
        &[Ptr, I32, Ptr, I32, Ptr],
        alpc::query_information,
    ),
    Export::func(
        "NtWow64GetCurrentProcessorNumber",
        Stdcall,
        &[],
        topology::current_processor,
    )
    .only(Archs::X86),
    Export::func(
        "NtQueryDefaultLocale",
        Stdcall,
        &[I32, Ptr],
        nls::default_locale,
    ),
];

// Tail family preserves existing synthetic export ordinals and trap slots.
// The installed x86 leaf takes five slots, including a scalar length, RET20.
pub(super) static WOW64_CSR_EXPORTS: &[Export] = &[Export::func(
    "NtWow64CsrClientConnectToServer",
    Stdcall,
    &[Ptr, I32, Ptr, I32, Ptr],
    wow64_csr::connect,
)
.only(Archs::X86)];

pub(crate) static WOW64_BASE_NLS: crate::user::windows::hle::Api = crate::user::windows::hle::Api {
    name: "NtWow64CsrBasepNlsGetUserInfo",
    args: &[Ptr, I32],
    conv: Stdcall,
    imp: wow64_csr::base_nls,
};

pub(crate) static WOW64_BASE_CREATE_PROCESS: crate::user::windows::hle::Api =
    crate::user::windows::hle::Api {
        name: "NtWow64CsrBasepCreateProcess2",
        args: &[Ptr],
        conv: Stdcall,
        imp: wow64_csr::create_process,
    };

pub(crate) static WOW64_USER_CONNECT: crate::user::windows::hle::Api =
    crate::user::windows::hle::Api {
        name: "UserConnectToServer",
        args: &[Ptr, Ptr, I32, Ptr],
        conv: Stdcall,
        imp: wow64_csr::user_connect,
    };

// Append to preserve all prior synthetic export ordinals and trap addresses.
pub(super) static THREAD_OPEN_EXPORTS: &[Export] = &[Export::func(
    "NtOpenThread",
    Stdcall,
    &[Ptr, I32, Ptr, Ptr],
    thread_open::open,
)];

pub(super) static WIN32_THREAD_OPEN_EXPORTS: &[Export] = &[Export::func(
    "OpenThread",
    Stdcall,
    &[I32, I32, I32],
    thread_open::open_win32,
)];

pub(super) static KERNEL32_THREAD_OPEN_FORWARDS: &[Export] =
    &[Export::forward("OpenThread", "KERNELBASE.OpenThread")];

// Append a family rather than moving existing synthetic ordinals/trap slots.
pub(super) static MEMORY_PREFETCH_EXPORTS: &[Export] = &[Export::func(
    "NtSetInformationVirtualMemory",
    Stdcall,
    &[Ptr, I32, Ptr, Ptr, Ptr, I32],
    memory_prefetch::set,
)];

// A tail family preserves every preceding synthetic ordinal and trap slot.
pub(super) static KEY_QUERY_EXPORTS: &[Export] = &[Export::func(
    "NtQueryKey",
    Stdcall,
    &[Ptr, I32, Ptr, I32, Ptr],
    registry::query_key,
)];

// Keep existing synthetic ordinals and trap slots stable.
pub(super) static KEY_OPEN_EX_EXPORTS: &[Export] = &[Export::func(
    "NtOpenKeyEx",
    Stdcall,
    &[Ptr, I32, Ptr, I32],
    registry::open_ex,
)];

// Append rather than changing prior synthetic ordinals or syscall slots.
pub(super) static KEY_ENUMERATION_EXPORTS: &[Export] = &[Export::func(
    "NtEnumerateKey",
    Stdcall,
    &[Ptr, I32, I32, Ptr, I32, Ptr],
    registry::enumerate_key,
)];

// A new tail family preserves prior synthetic ordinals and service trap slots.
pub(super) static KEY_SET_EXPORTS: &[Export] = &[Export::func(
    "NtSetInformationKey",
    Stdcall,
    &[Ptr, I32, Ptr, I32],
    registry::set_key,
)];

// Append the ten-slot family without renumbering earlier synthetic exports.
pub(super) static KEY_NOTIFY_EXPORTS: &[Export] = &[Export::func(
    "NtNotifyChangeKey",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr, Ptr, I32, I32, Ptr, I32, I32],
    registry::notify_key,
)];

// Keep every preceding synthetic ordinal and trap slot unchanged.
pub(super) static EVENT_OPEN_EXPORTS: &[Export] = &[Export::func(
    "NtOpenEvent",
    Stdcall,
    &[Ptr, I32, Ptr],
    events::open,
)];

// Append the six-slot query without moving earlier synthetic ordinals.
pub(super) static KEY_MULTIPLE_QUERY_EXPORTS: &[Export] = &[Export::func(
    "NtQueryMultipleValueKey",
    Stdcall,
    &[Ptr, Ptr, I32, Ptr, Ptr, Ptr],
    registry::query_multiple,
)];

// Append this family to the export table without changing earlier ordinals.
pub(super) static EXTENDED_SECTION_UNMAP_EXPORTS: &[Export] = &[Export::func(
    "NtUnmapViewOfSectionEx",
    Stdcall,
    &[Ptr, Ptr, I32],
    nls::unmap_ex,
)];

// Appended to preserve all published synthetic ordinals and trap addresses.
/// Appended to preserve prior synthetic ordinal and trap assignments.
pub(super) static APC_QUEUE_EXPORTS: &[Export] = &[
    Export::func(
        "NtQueueApcThread",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr],
        apc_queue::queue,
    ),
    Export::func(
        "NtQueueApcThreadEx",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
        apc_queue::queue_ex,
    ),
    Export::func(
        "NtQueueApcThreadEx2",
        Stdcall,
        &[Ptr, Ptr, I32, Ptr, Ptr, Ptr, Ptr],
        apc_queue::queue_ex2,
    ),
];

pub(super) static DELAY_EXPORTS: &[Export] = &[Export::func(
    "NtDelayExecution",
    Stdcall,
    &[I32, Ptr],
    delay::execute,
)];

pub(super) static KEY_VALUE_ENUMERATION_EXPORTS: &[Export] = &[Export::func(
    "NtEnumerateValueKey",
    Stdcall,
    &[Ptr, I32, I32, Ptr, I32, Ptr],
    registry::enumerate_value,
)];

fn self_process(c: &Ctx, handle: u64) -> bool {
    handle == c.arch().ptr(u64::MAX)
}
fn terminate_process(c: &mut Ctx) -> ApiResult {
    let (handle, status) = (c.ptr(0)?, c.u32(1)?);
    if !self_process(c, handle) && handle != 0 {
        return Flow::ret(STATUS_INVALID_HANDLE.into());
    }
    Ok(Flow::TerminateProcess(status))
}
fn terminate_thread(c: &mut Ctx) -> ApiResult {
    thread_lifecycle::terminate(c)
}
fn close(c: &mut Ctx) -> ApiResult {
    let handle = c.ptr(0)?;
    if c.p.objects.attached_user_handle(handle) {
        return Flow::ret(STATUS_HANDLE_NOT_CLOSABLE.into());
    }
    Flow::ret(
        if c.p.objects.close(handle).is_ok() {
            STATUS_SUCCESS
        } else {
            STATUS_INVALID_HANDLE
        }
        .into(),
    )
}
fn alloc(c: &mut Ctx) -> ApiResult {
    let width = c.psize();
    alloc_with_width(c, width)
}

fn alloc_wow64(c: &mut Ctx) -> ApiResult {
    wow64_process_memory::selected(c)?;
    let result = alloc_with_width(c, 8);
    query::write_guard_result(c, result)
}

fn alloc_with_width(c: &mut Ctx, width: u64) -> ApiResult {
    use super::super::{memory::VirtualMemory, objects::Object};

    const PROCESS_VM_OPERATION: u32 = 0x08;

    let (handle, base_ptr, zero, size_ptr, flags, protection) = (
        c.ptr(0)?,
        c.ptr(1)?,
        c.arg(2)?,
        c.ptr(3)?,
        c.u32(4)?,
        c.u32(5)?,
    );
    let wide = width != c.psize();
    let child = if !wide && self_process(c, handle) {
        None
    } else {
        let Some(Object::Process { pid, .. }) = c.p.objects.get(handle) else {
            return Flow::ret(STATUS_INVALID_HANDLE.into());
        };
        let current = wide && *pid == c.p.pid;
        if !current && c.p.children.basic(*pid).is_none() {
            return Flow::ret(STATUS_INVALID_HANDLE.into());
        }
        if c.p.objects.access(handle).unwrap_or(0) & PROCESS_VM_OPERATION == 0 {
            return Flow::ret(STATUS_ACCESS_DENIED.into());
        }
        (!current).then_some(*pid)
    };
    if zero != 0 {
        return Err(c.unsupported("NtAllocateVirtualMemory ZeroBits"));
    }
    let (base, size) = (c.mem().ptr(base_ptr, width)?, c.mem().ptr(size_ptr, width)?);
    if wide {
        if size == 0
            || base >= wow64_process_memory::user_limit()
            || base.checked_add(size).is_none()
        {
            return Flow::ret(STATUS_INVALID_PARAMETER.into());
        }
        query::probe_write(c, base_ptr, 8)?;
        query::probe_write(c, size_ptr, 8)?;
    } else {
        c.write_ptr(base_ptr, base)?;
        c.write_ptr(size_ptr, size)?;
    }
    let allocate = |vm: &mut VirtualMemory| {
        let hint = (base != 0).then_some(base);
        if wide {
            vm.allocate_wow64(hint, size, flags, protection)
        } else {
            vm.allocate(hint, size, flags, protection)
        }
    };
    let result = if let Some(pid) = child {
        let Some(result) =
            c.p.children
                .with_process(pid, |target| allocate(&mut target.vm))
        else {
            return Flow::ret(STATUS_PROCESS_IS_TERMINATING.into());
        };
        result
    } else {
        allocate(&mut c.p.vm)
    };
    match result {
        Ok((base, size)) => {
            c.mem().wptr(base_ptr, width, base)?;
            c.mem().wptr(size_ptr, width, size)?;
            Flow::ret(0)
        }
        Err(e) => Flow::ret(e.status().into()),
    }
}
fn free(c: &mut Ctx) -> ApiResult {
    let (handle, base_ptr, size_ptr, flags) = (c.ptr(0)?, c.ptr(1)?, c.ptr(2)?, c.u32(3)?);
    if !self_process(c, handle) {
        return Flow::ret(STATUS_INVALID_HANDLE.into());
    }
    let (base, size) = (c.read_ptr(base_ptr)?, c.read_ptr(size_ptr)?);
    c.write_ptr(base_ptr, base)?;
    c.write_ptr(size_ptr, size)?;
    match c.p.vm.free(base, size, flags) {
        Ok((base, size)) => {
            c.write_ptr(base_ptr, base)?;
            c.write_ptr(size_ptr, size)?;
            Flow::ret(0)
        }
        Err(e) => Flow::ret(e.status().into()),
    }
}
fn protect(c: &mut Ctx) -> ApiResult {
    let (handle, base_ptr, size_ptr, protection, old_ptr) =
        (c.ptr(0)?, c.ptr(1)?, c.ptr(2)?, c.u32(3)?, c.ptr(4)?);
    if !self_process(c, handle) {
        return Flow::ret(STATUS_INVALID_HANDLE.into());
    }
    let (base, size) = (c.read_ptr(base_ptr)?, c.read_ptr(size_ptr)?);
    c.write_ptr(base_ptr, base)?;
    c.write_ptr(size_ptr, size)?;
    c.mem().w32(old_ptr, c.mem().u32(old_ptr)?)?;
    match c.p.vm.protect(base, size, protection) {
        Ok(old) => {
            let start = base & !0xFFF;
            let end = base
                .checked_add(size)
                .and_then(|v| v.checked_add(0xFFF))
                .ok_or(super::super::memory::MemFault {
                    addr: u64::MAX,
                    write: false,
                })?
                & !0xFFF;
            c.write_ptr(base_ptr, start)?;
            c.write_ptr(size_ptr, end - start)?;
            c.mem().w32(old_ptr, old)?;
            Flow::ret(0)
        }
        Err(e) => {
            if e == super::super::memory::VmError::NotCommitted
                && c.p
                    .vm
                    .intersects_image_extension(base, base.saturating_add(size))
            {
                c.mem().w32(old_ptr, super::super::memory::prot::NOACCESS)?;
            }
            if e == super::super::memory::VmError::InvalidParameter4
                && protection & super::super::memory::prot::TARGETS_NO_UPDATE != 0
                || c.p.vm.is_nls_view(base) && e == super::super::memory::VmError::InvalidProtection
                || (c.p.vm.is_data_view(base) || c.p.vm.is_file_view(base))
                    && matches!(
                        e,
                        super::super::memory::VmError::SectionProtection
                            | super::super::memory::VmError::InvalidParameter4
                    )
            {
                c.mem().w32(old_ptr, super::super::memory::prot::NOACCESS)?;
            }
            Flow::ret(e.status().into())
        }
    }
}
fn continue_context(c: &mut Ctx) -> ApiResult {
    continue_context_with_arch(c, c.arch())
}

pub(super) fn continue_context_with_arch(
    c: &mut Ctx,
    arch: super::super::arch::WinArch,
) -> ApiResult {
    // NT BOOLEAN is eight bits. Validate the complete context before any alert
    // or queue mutation; dispatch applies it before starting an APC frame.
    let test_alert = c.u32(1)? as u8 != 0;
    let address = c.ptr(0)?;
    if address % super::super::context::RegContext::align(arch) != 0 {
        return Flow::ret(STATUS_INVALID_PARAMETER.into());
    }
    let context = super::super::context::RegContext::read(c.mem(), arch, address)?;
    thread_context::resume(c, context, test_alert)
}

pub(super) fn raise_with_arch(c: &mut Ctx, arch: super::super::arch::WinArch) -> ApiResult {
    raise::raise_with_arch(c, arch)
}
fn capture_context(c: &mut Ctx) -> ApiResult {
    let addr = c.ptr(0)?;
    let mut context = super::super::context::RegContext::capture(&c.t.cpu);
    context.set_pc(c.ret_addr);
    context.set_sp(
        c.entry_sp
            + if c.arch().is64() {
                if c.arch() == super::super::arch::WinArch::X64 {
                    8
                } else {
                    0
                }
            } else {
                8
            },
    );
    context.write(c.mem(), addr)?;
    Flow::void()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user::windows::arch::WinArch;
    use crate::user::windows::context::{INTEGER, RegContext};
    use crate::user::windows::hle::{ApiErr, Item, Value};
    use crate::user::windows::process::{WindowsConfig, WindowsProcess};

    #[test]
    fn nt_termination_self_paths_are_forced_all_abis() {
        for arch in WinArch::ALL {
            let image: &[u8] = match arch {
                WinArch::X86 => {
                    include_bytes!("../../../../tests/fixtures/user/windows/bin/x86/smoke.exe")
                }
                WinArch::X64 => {
                    include_bytes!("../../../../tests/fixtures/user/windows/bin/x64/smoke.exe")
                }
                WinArch::Arm64 => {
                    include_bytes!("../../../../tests/fixtures/user/windows/bin/arm64/smoke.exe")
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
            for (name, pseudo, process_exit) in [
                ("NtTerminateProcess", arch.ptr(u64::MAX), true),
                ("NtTerminateThread", arch.ptr(u64::MAX - 1), false),
            ] {
                let api = EXPORTS
                    .iter()
                    .find_map(|e| match &e.item {
                        Item::Func(api) if api.name == name => Some(api),
                        _ => None,
                    })
                    .unwrap();
                for handle in [pseudo, 0, 0x1234] {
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
                        api,
                        entry_pc: 0,
                        entry_sp: sp,
                        ret_addr: 0,
                        cursor: sp,
                    };
                    c.set_last_error(0x7654_3210).unwrap();
                    let flow = (api.imp)(&mut c).unwrap();
                    if handle == 0x1234 {
                        assert!(
                            matches!(flow, Flow::Ret(Value::Int(status))
                            if status == u64::from(STATUS_INVALID_HANDLE)),
                            "{arch}: {name}"
                        );
                    } else if process_exit {
                        assert!(
                            matches!(flow, Flow::TerminateProcess(0xDEAD_BEEF)),
                            "{arch}: {name}"
                        );
                    } else {
                        assert!(
                            matches!(flow, Flow::TerminateThread(0xDEAD_BEEF)),
                            "{arch}: {name}"
                        );
                    }
                    assert_eq!(c.last_error().unwrap(), 0x7654_3210);
                }
            }
        }
    }

    #[test]
    fn ntcontinue_validates_state_before_selecting_context_resume_and_alert_check() {
        let mut cfg = WindowsConfig::new("context-api-test.exe", Vec::new());
        cfg.seed = Some(1);
        cfg.arena_bytes = 64 << 20;
        let mut process = WindowsProcess::spawn_image(
            cfg,
            include_bytes!("../../../../tests/fixtures/user/windows/bin/x64/smoke.exe").to_vec(),
        )
        .unwrap();
        let p = process.state_mut();
        let tid = *p.threads.keys().next().unwrap();
        let mut t = p.threads.remove(&tid).unwrap();
        let api = EXPORTS
            .iter()
            .find_map(|export| match &export.item {
                Item::Func(api) if api.name == "NtContinue" => Some(api),
                _ => None,
            })
            .unwrap();
        let sp = t.cpu.sp();
        let address = sp - 0x800;
        let mut saved = RegContext::capture(&t.cpu);
        saved.set_gpr(0, 0x1234_5678);
        saved.set_flags(RegContext::arch_flag(p.arch) | 0x40); // Unsupported XSTATE group.
        saved.write(&p.space, address).unwrap();
        t.cpu.set_gpr(1, address);
        t.cpu.set_gpr(2, 0);
        let old = RegContext::capture(&t.cpu);
        let mut c = Ctx {
            p,
            t: &mut t,
            api,
            entry_pc: 0,
            entry_sp: sp,
            ret_addr: 0,
            cursor: sp,
        };
        assert!(matches!(
            continue_context(&mut c).unwrap(),
            Flow::Ret(Value::Int(status)) if status == u64::from(STATUS_INVALID_PARAMETER)
        ));
        assert_eq!(RegContext::capture(&c.t.cpu).bytes(), old.bytes());
        saved.set_flags(RegContext::arch_flag(c.arch()) | INTEGER);
        saved.write(c.mem(), address).unwrap();
        assert!(matches!(continue_context(&mut c).unwrap(), Flow::Resume(_)));
        c.t.cpu.set_gpr(1, address + 1);
        assert!(matches!(
            continue_context(&mut c).unwrap(),
            Flow::Ret(Value::Int(status)) if status == u64::from(STATUS_INVALID_PARAMETER)
        ));
        c.t.cpu.set_gpr(1, address);
        c.t.cpu.set_gpr(2, 1);
        assert!(matches!(
            continue_context(&mut c).unwrap(),
            Flow::ResumeAlertable(_)
        ));
        c.t.cpu.set_gpr(2, 0);
        c.t.cpu.set_gpr(1, u64::MAX - 15);
        assert!(matches!(continue_context(&mut c), Err(ApiErr::Fault(_))));
    }
}

// Appended to preserve every existing synthetic export ordinal.
pub(super) static FILE_READ_EXPORTS: &[Export] = &[Export::func(
    "NtReadFile",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, I32, Ptr, Ptr],
    file_read::read,
)];

/// Appended family preserves every earlier synthetic NTDLL ordinal and trap RVA.
pub(super) static THREAD_LIFECYCLE_EXPORTS: &[Export] = &[
    Export::func(
        "NtSuspendThread",
        Stdcall,
        &[Ptr, Ptr],
        thread_lifecycle::suspend,
    ),
    Export::func(
        "NtResumeThread",
        Stdcall,
        &[Ptr, Ptr],
        thread_lifecycle::resume,
    ),
];

pub(super) static FILE_DIRECTORY_EXPORTS: &[Export] = &[
    Export::func(
        "NtQueryDirectoryFileEx",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, I32, I32, I32, Ptr],
        file_directory::query_ex,
    ),
    Export::func(
        "NtQueryDirectoryFile",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr, I32, I32, I32, Ptr, I32],
        file_directory::query,
    ),
];

/// Append-only family retains all previously published synthetic ordinals.
pub(super) static THREAD_CREATE_EXPORTS: &[Export] = &[Export::func(
    "NtCreateThreadEx",
    Stdcall,
    &[Ptr, I32, Ptr, Ptr, Ptr, Ptr, I32, Ptr, Ptr, Ptr, Ptr],
    thread_create::create,
)];

/// Append-only: previous synthetic ordinals and trap addresses remain stable.
pub(super) static THREAD_QUERY_EXPORTS: &[Export] = &[Export::func(
    "NtQueryInformationThread",
    Stdcall,
    &[Ptr, I32, Ptr, I32, Ptr],
    thread_query::information,
)];

/// Append-only family preserves prior synthetic ordinals and trap addresses.
pub(super) static FILE_SIGNING_EXPORTS: &[Export] = &[Export::func(
    "NtGetCachedSigningLevel",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
    signing::get,
)];

/// Appended family preserves every prior synthetic ordinal and trap address.
pub(super) static TRACE_EVENT_EXPORTS: &[Export] = &[Export::func(
    "NtTraceEvent",
    Stdcall,
    &[Ptr, I32, I32, Ptr],
    trace_event::event,
)];

/// Keep earlier export families, ordinals and trap addresses unchanged.
pub(super) static SIGNING_COMPARE_EXPORTS: &[Export] = &[Export::func(
    "NtCompareSigningLevels",
    Stdcall,
    &[I32, I32],
    signing::compare,
)];

/// Append-only family keeps earlier ordinals and trap addresses stable.
pub(super) static POWER_INFORMATION_EXPORTS: &[Export] = &[Export::func(
    "NtPowerInformation",
    Stdcall,
    &[I32, Ptr, I32, Ptr, I32],
    power::information,
)];

/// Append-only family keeps earlier ordinals and trap addresses stable.
pub(super) static INSTRUCTION_CACHE_EXPORTS: &[Export] = &[Export::func(
    "NtFlushInstructionCache",
    Stdcall,
    &[Ptr, Ptr, Ptr],
    instruction_cache::flush,
)];

/// Append-only: existing ordinals and trap addresses remain stable.
pub(super) static ALPC_CONNECT_EXPORTS: &[Export] = &[Export::func(
    "NtAlpcConnectPortEx",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr, I32, Ptr, Ptr, Ptr, Ptr, Ptr, Ptr],
    alpc_connect::connect,
)];

/// Append-only: existing ordinals and trap addresses remain stable.
pub(super) static OBJECT_DUPLICATION_EXPORTS: &[Export] = &[Export::func(
    "NtDuplicateObject",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr, I32, I32, I32],
    object_duplicate::duplicate,
)];

pub(super) static MAPPED_FILE_IDENTITY_EXPORTS: &[Export] = &[Export::func(
    "NtAreMappedFilesTheSame",
    Stdcall,
    &[Ptr, Ptr],
    mapped_files_same,
)];

pub(super) static EXTENDED_SECTION_VIEW_EXPORTS: &[Export] = &[Export::func(
    "NtMapViewOfSectionEx",
    Stdcall,
    &[Ptr, Ptr, Ptr, Ptr, Ptr, I32, I32, Ptr, I32],
    section_map::map_ex,
)];

pub(super) static EXTENDED_SECTION_CREATE_EXPORTS: &[Export] = &[Export::func(
    "NtCreateSectionEx",
    Stdcall,
    &[Ptr, I32, Ptr, Ptr, I32, I32, Ptr, Ptr, I32],
    section_create::create_ex,
)];

pub(super) static PROCESS_WRITE_BARRIER_EXPORTS: &[Export] = &[Export::func(
    "NtFlushProcessWriteBuffers",
    Stdcall,
    &[],
    flush_process_write_buffers,
)];

// Append after existing families to preserve their synthetic ordinals and RVAs.
pub(super) static OBJECT_QUERY_EXPORTS: &[Export] = &[Export::func(
    "NtQueryObject",
    Stdcall,
    &[Ptr, I32, Ptr, I32, Ptr],
    object_query::query,
)];

/// Append-only: retain every existing synthetic ordinal and trap address.
pub(super) static THREAD_ALERT_EXPORTS: &[Export] = &[
    Export::func(
        "NtAlertThreadByThreadId",
        Stdcall,
        &[Ptr],
        thread_alert::alert,
    ),
    Export::func(
        "NtWaitForAlertByThreadId",
        Stdcall,
        &[Ptr, Ptr],
        thread_alert::wait,
    ),
    Export::func(
        "NtAlertThreadByThreadIdEx",
        Stdcall,
        &[Ptr, Ptr],
        thread_alert::alert_ex,
    ),
];

/// Appended family preserves all prior synthetic ordinals and trap addresses.
pub(super) static EVENT_CLEAR_EXPORTS: &[Export] =
    &[Export::func("NtClearEvent", Stdcall, &[Ptr], events::clear)];

pub(super) static THREAD_CONTEXT_EXPORTS: &[Export] = &[
    Export::func(
        "NtGetContextThread",
        Stdcall,
        &[Ptr, Ptr],
        thread_context::get,
    ),
    Export::func(
        "NtSetContextThread",
        Stdcall,
        &[Ptr, Ptr],
        thread_context::set,
    ),
];

pub(super) static PROCESS_FAMILY_EXPORTS: &[Export] = &[
    Export::func(
        "NtCreateUserProcess",
        Stdcall,
        &[Ptr, Ptr, I32, I32, Ptr, Ptr, I32, I32, Ptr, Ptr, Ptr],
        process_create::create,
    ),
    Export::func(
        "NtWriteVirtualMemory",
        Stdcall,
        &[Ptr, Ptr, Ptr, Ptr, Ptr],
        write_memory::write,
    ),
    Export::func(
        "NtWow64AllocateVirtualMemory64",
        Stdcall,
        &[Ptr, Ptr, I64, Ptr, I32, I32],
        alloc_wow64,
    )
    .only(Archs::X86),
    Export::func(
        "NtWow64ReadVirtualMemory64",
        Stdcall,
        &[Ptr, I64, Ptr, I64, Ptr],
        wow64_process_memory::read,
    )
    .only(Archs::X86),
    Export::func(
        "NtWow64WriteVirtualMemory64",
        Stdcall,
        &[Ptr, I64, Ptr, I64, Ptr],
        wow64_process_memory::write,
    )
    .only(Archs::X86),
];

pub(super) fn get_thread_context_with_arch(
    c: &mut Ctx,
    arch: super::super::arch::WinArch,
) -> ApiResult {
    thread_context::get_with_arch(c, arch)
}

pub(super) fn set_thread_context_with_arch(
    c: &mut Ctx,
    arch: super::super::arch::WinArch,
) -> ApiResult {
    thread_context::set_with_arch(c, arch)
}

pub(super) fn flush_process_write_buffers(_: &mut Ctx) -> ApiResult {
    // The scheduler executes all guest threads on one host thread. A full
    // fence orders its guest writes before the next guest thread can run.
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    Flow::ret(STATUS_SUCCESS.into())
}

fn mapped_files_same(c: &mut Ctx) -> ApiResult {
    let (image, file) = (c.ptr(0)?, c.ptr(1)?);
    let status = c.p.vm.compare_mapped_files(image, file).map_err(|reason| {
        c.unsupported(format!(
            "NtAreMappedFilesTheSame backing identity: {reason}"
        ))
    })?;
    Flow::ret(status.into())
}

// Append this service without changing existing synthetic exports.
pub(super) static KEY_CREATE_EXPORTS: &[Export] = &[Export::func(
    "NtCreateKey",
    Stdcall,
    &[Ptr, I32, Ptr, I32, Ptr, I32, Ptr],
    registry::create,
)];

// Keep the existing synthetic export ordinals and trap addresses.
pub(super) static PROCESS_OPEN_EXPORTS: &[Export] = &[Export::func(
    "NtOpenProcess",
    Stdcall,
    &[Ptr, I32, Ptr, Ptr],
    process_open::open,
)];

pub(super) static EVENT_QUERY_EXPORTS: &[Export] = &[Export::func(
    "NtQueryEvent",
    Stdcall,
    &[Ptr, I32, Ptr, I32, Ptr],
    events::query,
)];
