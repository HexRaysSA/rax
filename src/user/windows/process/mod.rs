//! Windows processes.
//!
//! [`WindowsProcess::spawn`] does what `CreateProcess` and the loader do
//! before the first instruction of a new process: it maps the executable
//! and its DLLs, builds `KUSER_SHARED_DATA`, the PEB, the process
//! parameters and environment, the loader's module lists, the process
//! heap, and the main thread's stack and TEB. Built-in DLL mode publishes the
//! HLE heap/loader lists and dispatches its synthetic thread-start lifecycle.
//! Installed-library mode keeps those allocations private, starts in installed
//! `LdrInitializeThunk`, and lets RTL initialize the native heap, module lists
//! and TLS before resuming installed `RtlUserThreadStart`. [`WindowsProcess::run`]
//! executes the threads until the process ends or an unsupported service stops it.

mod chpe;
pub(crate) mod family;
pub(crate) mod fiber;
mod fls_exit;
mod hybrid;
pub(crate) mod image_information;
mod lifecycle;
pub(crate) mod native_start;
mod parallel;
pub(crate) mod processor;
mod sched;
mod services;
pub(crate) mod stack;
mod start;
pub(crate) mod thread;
pub(crate) mod wow64;

pub use super::dll::libraries::LoaderState;
pub use fiber::FiberState;
pub use sched::RunStatus;
pub(crate) use sched::{continue_alertable, is_apc_dispatcher};
pub(crate) mod error_mode;
pub(crate) mod quota;
pub(crate) mod registry_notify;
pub use thread::{Thread, ThreadState, UserApc};

use crate::host::time::Instant;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::arch::WinArch;
use super::dll::crt::CrtState;
use super::fs::DriveMap;
use super::heap::Heaps;
use super::loader::Modules;
use super::memory::VirtualMemory;
use super::objects::Objects;
use super::seh::SehState;
use super::sync::SyncState;
use super::tls::TlsState;
use super::traps::Traps;
use crate::user::mm::AddressSpace;

/// Guest instructions per bounded scheduling slice for every CPU adapter.
pub const DEFAULT_SLICE_INSNS: u64 = 1 << 20;
/// Default guest-memory arena: 16 GiB, committed as pages are touched.
pub const DEFAULT_ARENA_BYTES: u64 = 16 << 30;
/// Default embedding arena: 128 MiB; independent of the CLI arena default.
pub const DEFAULT_EMBEDDED_ARENA_BYTES: u64 = 128 << 20;

/// The Windows version the process observes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WinVersion {
    /// Major version.
    pub major: u32,
    /// Minor version.
    pub minor: u32,
    /// Build number.
    pub build: u32,
    /// `VER_NT_WORKSTATION` (1) or a server product type.
    pub product_type: u8,
}

impl Default for WinVersion {
    /// Windows 11 24H2 (10.0.26100), workstation.
    fn default() -> Self {
        WinVersion {
            major: 10,
            minor: 0,
            build: 26100,
            product_type: 1,
        }
    }
}

/// How to start a process.
#[derive(Clone, Debug)]
pub struct WindowsConfig {
    /// Host path of the executable.
    pub exe_host_path: PathBuf,
    /// Guest executable name override, independent of a host filename.
    pub guest_image_path: Option<String>,
    /// Permit filesystem-backed executable, DLL, and guest file access.
    pub host_filesystem: bool,
    /// Select read-only installed DLLs, API-set redirects, and a private
    /// snapshot of fixed NLS/WNF registry metadata and the creator primary
    /// token subject on Windows.
    /// This does not permit general guest host-file access. Defaults to false.
    pub native_libraries: bool,
    /// Provide the portable GameOS guest memory partition namespace.
    pub gameos: bool,
    /// Model an isolated GameOS launch for offline binary analysis.
    pub gameos_analysis: bool,
    /// Explicit console routing (host streams for the CLI by default).
    pub console: crate::user::console::Console,
    /// Supplied DLL bytes indexed by normalized absolute Windows path.
    /// Keys are normalized and checked for case collisions at spawn.
    pub supplied_dlls: BTreeMap<String, Arc<[u8]>>,
    /// Arguments after the program name.
    pub args: Vec<String>,
    /// The program name as it appears in the command line (default: the
    /// executable's Windows path).
    pub argv0: Option<String>,
    /// The complete command line, overriding `argv0` and `args`.
    pub command_line: Option<String>,
    /// Environment variables; `None` selects the default Windows
    /// environment ([`WindowsConfig::default_environment`]).
    pub env: Option<Vec<(String, String)>>,
    /// Variables added to (or replacing ones in) the environment.
    pub env_overrides: Vec<(String, String)>,
    /// Guest current directory as a Windows path (default: the host
    /// current directory through the drive map).
    pub cwd: Option<String>,
    /// Drive letters and the host directories they map to.
    pub drives: DriveMap,
    /// Additional host directories searched for DLLs after the
    /// application directory.
    pub dll_paths: Vec<PathBuf>,
    /// Guest-memory arena size in bytes.
    pub arena_bytes: u64,
    /// Guest instructions per bounded scheduling slice.
    pub slice_insns: u64,
    /// Log every built-in function call to standard error.
    pub trace: bool,
    /// Write every executed guest instruction to this file
    /// ([`crate::user::trace`]).
    pub instruction_trace: Option<PathBuf>,
    /// Seed for the personality's pseudo-random state and security cookies;
    /// `None` initializes that state from host entropy.
    pub seed: Option<u64>,
    /// Reported Windows version.
    pub version: WinVersion,
    /// `GetComputerName`.
    pub computer_name: String,
    /// `GetUserName`.
    pub user_name: String,
    /// Guest-thread scheduling policy (`Auto`, `Parallel`, or `Deterministic`).
    pub threading_mode: crate::user::sched::UserThreadingMode,
    /// Virtual CPU count exposed to the guest (`None` resolves automatically).
    pub cpus: Option<u32>,
}

impl WindowsConfig {
    /// Creates an embedding configuration with no host filesystem access,
    /// finite captured input, bounded output, and a deterministic seed of zero.
    /// Start it with `spawn_image`; DLL bytes may be added to `supplied_dlls`.
    /// The caller can retain a clone of `console` to feed/drain it between runs.
    pub fn embedded(
        guest_image_path: impl Into<String>,
        args: Vec<String>,
        input: Vec<u8>,
        console_capacity: usize,
    ) -> Result<Self, SpawnError> {
        let path = guest_image_path.into();
        let mut config = Self::new(PathBuf::new(), args);
        config.guest_image_path = Some(path);
        config.host_filesystem = false;
        config.arena_bytes = DEFAULT_EMBEDDED_ARENA_BYTES;
        config.console = crate::user::console::Console::Captured(
            crate::user::console::CapturedConsole::new(input, console_capacity)
                .map_err(SpawnError::Io)?,
        );
        config.drives = DriveMap::empty();
        config.cwd = Some("C:\\".into());
        config.seed = Some(0);
        config.threading_mode = crate::user::sched::UserThreadingMode::Deterministic;
        config.cpus = Some(1);
        Ok(config)
    }

    /// A configuration for the executable at `exe` with `args`.
    pub fn new(exe: impl Into<PathBuf>, args: Vec<String>) -> Self {
        WindowsConfig {
            exe_host_path: exe.into(),
            guest_image_path: None,
            host_filesystem: true,
            native_libraries: false,
            gameos: false,
            gameos_analysis: false,
            console: Default::default(),
            supplied_dlls: BTreeMap::new(),
            args,
            argv0: None,
            command_line: None,
            env: None,
            env_overrides: Vec::new(),
            cwd: None,
            drives: DriveMap::default(),
            dll_paths: Vec::new(),
            arena_bytes: DEFAULT_ARENA_BYTES,
            slice_insns: DEFAULT_SLICE_INSNS,
            trace: false,
            instruction_trace: None,
            seed: None,
            version: WinVersion::default(),
            computer_name: "RAX".into(),
            user_name: "user".into(),
            threading_mode: crate::user::sched::UserThreadingMode::Auto,
            cpus: None,
        }
    }
}

/// How a process ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExitStatus {
    /// The process exited with this code (`ExitProcess`, the last thread's
    /// exit, or an unhandled exception's code).
    Exited(u32),
    /// The emulator could not continue.
    Internal(String),
}

impl ExitStatus {
    /// The status a Unix shell reports: the low 8 bits of the exit code,
    /// or 125 for an emulator failure.
    pub fn shell_code(&self) -> i32 {
        match self {
            ExitStatus::Exited(code) => (*code & 0xFF) as i32,
            ExitStatus::Internal(_) => 125,
        }
    }
}

impl std::fmt::Display for ExitStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExitStatus::Exited(code) => match super::seh::exception_name(*code) {
                Some(name) => write!(f, "exited with status {code:#010x} ({name})"),
                None => write!(f, "exited with status {code} ({code:#x})"),
            },
            ExitStatus::Internal(e) => write!(f, "emulator failure: {e}"),
        }
    }
}

/// Why a process could not start.
#[derive(Debug)]
pub enum SpawnError {
    /// The executable could not be read.
    Io(std::io::Error),
    /// The file is not a PE image this personality can run.
    BadImage(String),
    /// Loading failed with an `NTSTATUS` (a missing DLL or export, an
    /// invalid image) and a description.
    Load {
        /// The status `CreateProcess` or the loader reports.
        status: u32,
        /// What failed.
        message: String,
    },
    /// The guest address space could not be built.
    Memory(String),
}

impl std::fmt::Display for SpawnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpawnError::Io(e) => write!(f, "{e}"),
            SpawnError::BadImage(e) => write!(f, "{e}"),
            SpawnError::Load { status, message } => write!(f, "{message} (status {status:#010x})"),
            SpawnError::Memory(e) => write!(f, "cannot build the address space: {e}"),
        }
    }
}

impl std::error::Error for SpawnError {}

impl SpawnError {
    /// The exit code Windows reports for a process that failed to start
    /// (the loader's status, e.g. `STATUS_DLL_NOT_FOUND`), or 126.
    pub fn exit_code(&self) -> u32 {
        match self {
            SpawnError::Load { status, .. } => *status,
            _ => 126,
        }
    }
}

/// Process-wide state that built-in functions operate on.
pub struct Proc {
    /// Architecture.
    pub arch: WinArch,
    /// The address space.
    pub space: AddressSpace,
    /// Allocation state of the address space.
    pub vm: VirtualMemory,
    /// Configuration.
    pub cfg: Arc<WindowsConfig>,
    pub(crate) native: Option<super::native::NativeRuntime>,
    pub(crate) quota_limits: Option<quota::Limits>,
    pub(crate) flush_information: Result<[u8; 32], String>,
    pub(crate) current_time_zone:
        Result<[u8; super::native::CURRENT_TIME_ZONE_INFORMATION_BYTES], String>,
    pub(crate) supported_architectures: Result<super::native::SupportedArchitectures, String>,
    pub(crate) thread_access: Result<super::security::thread::Access, String>,
    pub(crate) image_information: Result<image_information::ImageInformation, &'static str>,
    pub(crate) wow64: Option<wow64::State>,
    pub(crate) teb_arena: thread::teb::Arena,
    pub(crate) gui: super::gui::State,
    pub(crate) registry: super::registry::Registry,
    pub(crate) object_namespace: super::object_namespace::Namespace,
    pub(crate) nls: Option<super::nls::Nls>,
    pub(crate) appcompat: super::appcompat::Catalog,
    /// Process identifier.
    pub pid: u32,
    pub(crate) parent_pid: u32,
    pub(crate) family_ids: Option<Arc<AtomicU32>>,
    pub(crate) virtual_cpus: u32,
    pub(crate) parallel_in_flight: usize,
    pub(crate) children: family::Children,
    pub(crate) creation_manifest: Option<(u64, u32)>,
    /// The PEB.
    pub peb: u64,
    /// Initial owned process-parameter allocation. Installed RTL can relocate
    /// it; live parameter readers follow PEB.ProcessParameters.
    pub params: u64,
    /// Process-owned ANSI command line, materialized on first request.
    pub ansi_command_line: Option<u64>,
    /// Private HLE allocator; only built-in DLL mode publishes it in the PEB.
    /// Installed RTL creates and publishes its own native heap.
    pub process_heap: u64,
    /// Loaded modules.
    pub modules: Modules,
    /// Reentrant DLL-entrypoint serialization and normal-exit lifecycle stages.
    pub loader: LoaderState,
    /// Fiber execution contexts and their host-owned stack/object ledgers.
    pub fibers: FiberState,
    /// Trap slots of built-in DLLs.
    pub traps: Traps,
    /// Kernel objects and the handle table.
    pub objects: Objects,
    /// Heaps.
    pub heaps: Heaps,
    /// TLS and FLS slot allocation.
    pub tls: TlsState,
    /// Exception-dispatch state (vectored handlers, unhandled filter).
    pub seh: SehState,
    /// Address-keyed synchronization (critical sections, SRW locks,
    /// condition variables, `WaitOnAddress`).
    pub sync: SyncState,
    /// C runtime state.
    pub crt: CrtState,
    /// Threads other than the one currently executing built-in code.
    pub threads: BTreeMap<u32, Thread>,
    /// Next thread identifier.
    pub next_tid: u32,
    /// Set when the process is ending: the exit code.
    pub exit_code: Option<u32>,
    /// Set when the emulator cannot continue.
    pub failure: Option<String>,
    /// Process start time.
    pub start_time: Instant,
    /// Counter units and epoch shared by native/public performance timing.
    pub(crate) performance_clock: super::performance_clock::PerformanceClock,
    /// Deterministic pseudo-random state.
    pub rng: u64,
    /// Seed-derived opaque ProcessCookie value, stable across queries/threads.
    /// This compatibility value does not provide a cryptographic guarantee.
    pub(crate) process_cookie: u32,
    /// Mutable native error-mode flags; shared by all threads in this process.
    pub(crate) error_mode: error_mode::State,
    pub(crate) gameos_com_security_initialized: bool,
    pub(crate) gameos_xvc_input_events: [Option<super::objects::ObjId>; 32],
    pub(crate) app_notifications: super::dll::AppNotifications,
    /// ProcessRaiseUMExceptionOnInvalidHandleClose information flag.
    pub(crate) raise_um_exception_on_invalid_handle_close: bool,
    /// Public priority-boost setting for the guest process.
    pub(crate) priority_boost_disabled: bool,
    /// Private ProcessConsoleHostProcess value. The standalone root has no
    /// modeled parent (PID 0); creation therefore starts with owner tag 2.
    /// Native detached initialization replaces it with tag 1 through class49.
    pub(crate) console_host_process: u64,
    /// Current directory (Windows path, with a trailing backslash).
    pub cwd: Vec<u16>,
    /// The executable's `SizeOfStackReserve` (the default thread stack).
    pub exe_stack_reserve: u64,
    /// The executable's `SizeOfStackCommit` (default fiber commitment).
    pub exe_stack_commit: u64,
}

impl Proc {
    /// Resolve the live guest pointer; installed RTL can relocate the initial block.
    /// Synthetic bootstrap/test Proc values without a PEB retain their source.
    pub(crate) fn current_parameters(&self) -> Result<u64, super::memory::MemFault> {
        use super::memory::{Mem, MemFault};

        if self.peb == 0 {
            return Ok(self.params);
        }
        let o = super::layout::offsets(self.arch);
        let address = self
            .peb
            .checked_add(o.peb_process_parameters)
            .ok_or(MemFault {
                addr: self.peb,
                write: false,
            })?;
        self.space.ptr(address, o.ptr)
    }

    /// Reclaims retired scheduler and LPC views with the same allocation
    /// identity at every existing native/HLE/teardown boundary.
    pub(crate) fn reclaim_scheduler_views(&mut self) -> Result<(), super::memory::VmError> {
        self.objects.reclaim_scheduler_views(&mut self.vm)?;
        self.objects.reclaim_lpc_views(&mut self.vm)
    }
    /// A new thread identifier (multiples of 4, as Windows allocates
    /// client IDs from its handle table).
    pub fn alloc_tid(&mut self) -> u32 {
        let t = self.next_client_id();
        self.next_tid = t + 4;
        if let Some(ids) = &self.family_ids {
            ids.fetch_max(self.next_tid, Ordering::AcqRel);
        }
        t
    }

    fn next_client_id(&self) -> u32 {
        if self.next_tid == 0 || self.next_tid & 3 != 0 {
            return self.next_tid;
        }
        self.family_ids
            .as_ref()
            .map_or(self.next_tid, |ids| {
                self.next_tid.max(ids.load(Ordering::Acquire))
            })
    }

    fn allocate_client_id(&mut self) -> Option<u32> {
        let id = self.next_client_id();
        if id == 0 || id & 3 != 0 || id.checked_add(4).is_none() {
            return None;
        }
        Some(self.alloc_tid())
    }

    /// The next pseudo-random 64-bit value (SplitMix64).
    pub fn random(&mut self) -> u64 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Records an emulator failure; the process ends.
    pub fn fail(&mut self, message: impl Into<String>) {
        if self.failure.is_none() {
            self.failure = Some(message.into());
        }
    }

    /// Milliseconds in the process profile's Win32 tick clock.
    pub fn uptime_ms(&self) -> u64 {
        if self.native.is_some()
            && let Some(ticks) = super::system_time::boot_milliseconds()
        {
            return ticks;
        }
        self.start_time.elapsed().as_millis() as u64
    }
}

/// A running Windows process.
pub struct WindowsProcess {
    proc: Proc,
    scheduler: family::Scheduler,
}

fn init_instruction_trace(config: &WindowsConfig) -> Result<(), SpawnError> {
    if let Some(path) = &config.instruction_trace {
        crate::user::trace::init(path).map_err(|e| {
            SpawnError::Io(std::io::Error::new(
                e.kind(),
                format!("{}: {e}", path.display()),
            ))
        })?;
    }
    Ok(())
}

impl WindowsProcess {
    /// Creates the process for `config`.
    pub fn spawn(config: WindowsConfig) -> Result<Self, SpawnError> {
        init_instruction_trace(&config)?;
        start::spawn(config).map(|proc| WindowsProcess {
            proc,
            scheduler: Default::default(),
        })
    }

    /// Starts from supplied executable bytes while retaining the configured
    /// host path for DLL search and guest process parameters.
    pub fn spawn_image(config: WindowsConfig, bytes: Vec<u8>) -> Result<Self, SpawnError> {
        init_instruction_trace(&config)?;
        start::spawn_image(config, bytes).map(|proc| WindowsProcess {
            proc,
            scheduler: Default::default(),
        })
    }

    /// The architecture.
    pub fn arch(&self) -> WinArch {
        self.proc.arch
    }

    /// Runs the process to completion. Embedders must not mutate mappings
    /// through a retained address-space clone concurrently with execution;
    /// see [`crate::user::mm::AddressSpace`]'s concurrency contract.
    pub fn run(&mut self) -> ExitStatus {
        self.scheduler.run(&mut self.proc)
    }

    /// Runs at most `max_turns` scheduler turns without sleeping for guest waits.
    /// Each turn polls pending waits in one process and executes at most
    /// `config.slice_insns` guest instructions (with a minimum of one).
    /// Zero turns leave a live process unchanged. Cancellation is checked between
    /// turns and does not terminate the guest; clear the flag to resume.
    ///
    /// This bounds scheduling work, not elapsed time: a built-in host service
    /// can still block. The caller must supply an appropriate host-I/O policy.
    /// The address-space concurrency contract of [`Self::run`] also applies.
    pub fn run_slice(
        &mut self,
        max_turns: u64,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> RunStatus {
        self.scheduler
            .run_slice(&mut self.proc, max_turns, cancelled)
    }

    /// Process state (for tests and embedders). Retained address-space clones
    /// remain subject to the no-concurrent-mapping-change contract of `run`.
    pub fn state(&self) -> &Proc {
        &self.proc
    }

    /// Mutable process state.
    pub fn state_mut(&mut self) -> &mut Proc {
        &mut self.proc
    }
}

#[cfg(test)]
mod embedded_tests;
