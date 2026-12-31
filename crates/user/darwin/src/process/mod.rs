//! Darwin processes: `exec` setup and process and thread state.
//!
//! [`DarwinProcess::spawn`] does what `execve` does for the first program —
//! create the task's address space and port name space, load the image and
//! `dyld`, and start the main thread — and [`DarwinProcess::run`] executes
//! the process's threads until it exits ([`super::scheduling`]), routing each
//! kernel entry to the system-call layer. `start` builds a process image, the
//! first or one that a later `execve` or spawn runs with the state the process
//! [`Carried`] into it.

use rax_core::time::Instant;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use super::abi::DarwinAbi;
use super::arch::DarwinCpu;
use super::commpage::MachineInfo;
use super::fd::{FdTable, NOFILE_HARD, NOFILE_SOFT};
use super::filesystem::Vfs;
use super::loader::{self, ExecParams, ImageFile, LoadError, LoadedProgram};
use super::mach::ipc::{IpcSpace, KObject, Port, PortName, Right};
use super::mach::task::{TaskState, ThreadMach};
use super::memory::VmLayout;
use super::signal;
use super::syscall;
use super::wait::{Resume, Wait, WaitKey};
use rax_user_core::mm::{AddressSpace, MmError, SpaceConfig};
use rax_user_cpu::recording;

pub use super::scheduling::RunStatus;

pub(crate) mod family;
pub(crate) mod usage;

/// Instructions per scheduling slice for arm64 threads (x86-64 threads
/// yield on the core's own ~1 ms timer).
pub const DEFAULT_SLICE_INSNS: u64 = 1 << 20;

/// Default guest-memory arena: 16 GiB, committed as pages are touched.
pub const DEFAULT_ARENA_BYTES: u64 = 16 << 30;

/// The user address space's upper bound as the page table sees it (the
/// x86-64 commpage lies just below 2^47).
const VA_LIMIT: u64 = 1 << 47;

/// How to start a process.
#[derive(Clone, Debug)]
pub struct DarwinConfig {
    /// Permit legacy host filesystem, process, signal, and Mach services.
    pub host_services: bool,
    /// Immutable guest namespace for a process without host services.
    pub supplied_files: Option<rax_user_core::supplied_fs::Files>,
    /// Public version strings from the same host as the installed runtime.
    pub native_kernel_info: Option<super::runtime_files::NativeKernelInfo>,
    /// Host standard streams or caller-owned captured streams.
    pub console: rax_user_core::console::Console,
    /// `argv`, including `argv[0]`.
    pub argv: Vec<Vec<u8>>,
    /// `envp`.
    pub envp: Vec<Vec<u8>>,
    /// Guest path of the executable (`executable_path=`).
    pub exec_path: String,
    /// Guest root overlay.
    pub root: Option<PathBuf>,
    /// Absolute guest working directory.
    pub cwd: String,
    /// The architecture to run a fat file as (`None`: the host's first).
    pub abi: Option<DarwinAbi>,
    /// Log every system call and trap to standard error.
    pub strace: bool,
    /// With `strace`: dump each Mach message sent and received (header,
    /// descriptors, and at most this many bytes of its contents, of each
    /// out-of-line region, and of its auxiliary data); `None`: no dumps
    /// ([`syscall::mach::dump`]).
    pub strace_messages: Option<usize>,
    /// With `strace`: prefix each traced call with the caller's PC.
    pub strace_pc: bool,
    /// With `strace`: follow each traced call with a frame-pointer
    /// backtrace of at most this many frames; 0: none
    /// ([`syscall::trace`]).
    pub strace_stack: usize,
    /// Write every executed guest instruction to this file
    /// ([`rax_user_core::trace`]).
    pub instruction_trace: Option<PathBuf>,
    /// Seed for the `apple[]` entropy and `getentropy` (default: host).
    pub seed: Option<u64>,
    /// `RLIMIT_STACK` soft limit (default `DFLSSIZ`).
    pub stack_limit: Option<u64>,
    /// Guest-memory arena size in bytes.
    pub arena_bytes: u64,
    /// Instructions per slice (arm64).
    pub slice_insns: u64,
    /// Enable job-control stops. Connected guest children stop cooperatively;
    /// otherwise the guest's default stop action stops the host process
    /// ([`signal::host::stop`]). Off by default for library callers.
    pub host_job_control: bool,
    /// Signal state inherited across `exec` (`None`: a process's initial
    /// state, `siginit`).
    pub inherited: Option<signal::Inherited>,
    /// Host threading policy (`Auto`, `Parallel`, or `Deterministic`).
    pub threading_mode: rax_user_core::sched::UserThreadingMode,
    /// Virtual CPU count advertised via commpage and `sysctl hw.ncpu`.
    pub cpus: Option<u32>,
}

impl DarwinConfig {
    /// A configuration for `exec_path` with `argv`, `envp`, and defaults.
    pub fn new(exec_path: impl Into<String>, argv: Vec<Vec<u8>>, envp: Vec<Vec<u8>>) -> Self {
        let mut config = Self::base(exec_path.into(), argv, envp);
        config.cwd = std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "/".into());
        config
    }

    /// Supplied files, captured streams, virtual identity, deterministic
    /// entropy, and no host-service forwarding.
    pub fn embedded(
        exec_path: impl Into<String>,
        argv: Vec<Vec<u8>>,
        envp: Vec<Vec<u8>>,
        files: rax_user_core::supplied_fs::Files,
        console: rax_user_core::console::CapturedConsole,
    ) -> Self {
        let mut config = Self::base(exec_path.into(), argv, envp);
        config.host_services = false;
        config.supplied_files = Some(files);
        config.console = rax_user_core::console::Console::Captured(console);
        config.seed = Some(0);
        config.threading_mode = rax_user_core::sched::UserThreadingMode::Deterministic;
        config.cpus = Some(1);
        config
    }

    /// Select installed files and snapshot the public kernel version for a closed guest.
    /// Caller-supplied files take precedence in the resulting namespace.
    pub fn select_native_runtime(
        &mut self,
        files: &rax_user_core::supplied_fs::Files,
    ) -> std::io::Result<()> {
        let selected = super::runtime_files::native_for_executable(
            files,
            Some(&self.exec_path),
            !self.host_services,
        )?;
        let kernel_info = super::runtime_files::NativeKernelInfo::capture()?;
        self.supplied_files =
            Some(selected.with_temp_workspace(rax_user_core::supplied_fs::WorkspaceFlavor::Darwin));
        self.native_kernel_info = Some(kernel_info);
        Ok(())
    }

    pub(crate) fn warn_unhandled(&self) -> bool {
        self.host_services && (self.strace || std::env::var_os("RAX_DARWIN_WARN").is_some())
    }

    fn base(exec_path: String, argv: Vec<Vec<u8>>, envp: Vec<Vec<u8>>) -> Self {
        DarwinConfig {
            host_services: true,
            supplied_files: None,
            native_kernel_info: None,
            console: Default::default(),
            argv,
            envp,
            exec_path,
            root: None,
            cwd: "/".into(),
            abi: None,
            strace: false,
            strace_messages: None,
            strace_pc: false,
            strace_stack: 0,
            instruction_trace: None,
            seed: None,
            stack_limit: None,
            arena_bytes: DEFAULT_ARENA_BYTES,
            slice_insns: DEFAULT_SLICE_INSNS,
            host_job_control: false,
            inherited: None,
            threading_mode: rax_user_core::sched::UserThreadingMode::Auto,
            cpus: None,
        }
    }
}

/// How a process ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExitStatus {
    /// `exit(code)`; a parent sees the low 8 bits.
    Exited(i32),
    /// Killed by a signal.
    Signaled {
        /// The signal.
        signo: i32,
        /// Whether its default action dumps core.
        core: bool,
        /// PC of the thread that took it.
        pc: u64,
    },
    /// The emulator could not continue.
    Internal(String),
}

impl ExitStatus {
    /// The status a shell reports: `code & 0xff`, or `128 + signal`.
    pub fn shell_code(&self) -> i32 {
        match self {
            ExitStatus::Exited(c) => c & 0xff,
            ExitStatus::Signaled { signo, .. } => 128 + signo,
            ExitStatus::Internal(_) => 125,
        }
    }
}

impl std::fmt::Display for ExitStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExitStatus::Exited(c) => write!(f, "exited with status {}", c & 0xff),
            ExitStatus::Signaled { signo, core, pc } => write!(
                f,
                "killed by {} at pc {pc:#x}{}",
                signal::name(*signo),
                if *core { " (core not dumped)" } else { "" }
            ),
            ExitStatus::Internal(why) => write!(f, "emulator error: {why}"),
        }
    }
}

/// Why a process could not be started.
#[derive(Debug)]
pub enum SpawnError {
    /// Inconsistent process profile options.
    Configuration(&'static str),
    /// Loading failed.
    Load(LoadError),
    /// The address space could not be created.
    Memory(MmError),
    /// The executable or dynamic linker could not be read.
    Io(String, std::io::Error),
}

impl SpawnError {
    /// The `errno` `execve` would report.
    pub fn errno(&self) -> i32 {
        match self {
            SpawnError::Configuration(_) => super::abi::Errno::EINVAL.0,
            SpawnError::Load(e) => e.errno(),
            SpawnError::Memory(_) => 12,
            SpawnError::Io(_, e) => super::abi::Errno::from_io(e).0,
        }
    }
}

impl std::fmt::Display for SpawnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpawnError::Configuration(why) => {
                write!(f, "invalid Darwin process configuration: {why}")
            }
            SpawnError::Load(e) => write!(f, "{e}"),
            SpawnError::Memory(e) => write!(f, "{e}"),
            SpawnError::Io(p, e) => write!(f, "{p}: {e}"),
        }
    }
}

impl std::error::Error for SpawnError {}

/// A deterministic or host-seeded byte source.
#[derive(Clone, Debug)]
pub struct Entropy {
    state: Option<u64>,
}

impl Entropy {
    /// SplitMix64 from `seed`, or the host's entropy.
    pub fn new(seed: Option<u64>) -> Self {
        Entropy { state: seed }
    }

    pub(crate) fn for_child(&self, pid: i32) -> Self {
        Self::new(
            self.state
                .map(|seed| seed ^ (pid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        )
    }

    /// Checked entropy for architectural keys. Host failure aborts image
    /// activation rather than silently installing zero or partial keys.
    pub(crate) fn try_fill(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        if self.state.is_some() {
            self.fill(buf);
            Ok(())
        } else {
            rax_user_core::entropy::fill(buf)
        }
    }

    /// Fills `buf`.
    pub fn fill(&mut self, buf: &mut [u8]) {
        match &mut self.state {
            Some(s) => {
                for chunk in buf.chunks_mut(8) {
                    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = *s;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    chunk.copy_from_slice(&z.to_le_bytes()[..chunk.len()]);
                }
            }
            None => {
                use std::io::Read;
                if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
                    let _ = f.read_exact(buf);
                }
            }
        }
    }
}

/// Resource limits (`RLIMIT_*`, 0-8) as `(soft, hard)`.
pub type Rlimits = [(u64, u64); 9];

/// `RLIM_INFINITY`.
pub const RLIM_INFINITY: u64 = 0x7fff_ffff_ffff_ffff;

/// A guest thread.
pub struct Thread {
    /// The 64-bit thread ID (`thread_selfid`).
    pub tid: u64,
    /// The fork-surviving thread uses its task's base priority until exec.
    pub(crate) uses_task_priority: bool,
    /// The thread's control port name in the task's space.
    pub port: PortName,
    /// The thread's control port.
    pub kport: Arc<Port>,
    /// The CPU.
    pub cpu: DarwinCpu,
    /// Signal state.
    pub sig: signal::ThreadSig,
    /// The wait a sleeping call registered.
    pub wait: Option<Wait>,
    /// Progress of a restarted call.
    pub resume: Option<Resume>,
    /// An entered BSD service, independent of mutable saved user state.
    pub(crate) pending_unix: Option<syscall::PendingUnix>,
    /// The descriptor reference owned by entered I/O or a waiting dup2.
    pub(crate) file_io: Option<syscall::bsd::file::lifetime::Use>,
    /// A parked POSIX semaphore wait retains its reserved permit.
    pub(crate) posix_sem_wait: Option<syscall::bsd::sem::PendingWait>,
    /// Entered System V message operations can outlive the selected slice.
    pub(crate) sysv_msg_wait: Option<syscall::bsd::msg::PendingWait>,
    pub(crate) sysv_sem_wait: Option<syscall::bsd::sysv_sem::PendingWait>,
    /// The child's scratch process while a spawn file action waits for a lock.
    pub(super) pending_spawn: Option<Box<super::exec::spawn::Pending>>,
    /// The thread's `pthread_t` (its user stack's top), zero for the main
    /// thread until libpthread registers.
    pub pthread: u64,
    /// The thread has exited.
    pub exited: bool,
    /// Something ended the thread's wait (it runs again).
    pub woken: bool,
    /// A targeted wake (`ulock_wake`, a semaphore signal) ended the wait:
    /// the restarted call returns success.
    pub wake_event: bool,
    /// Mach thread state.
    pub mach: ThreadMach,
    /// The thread's name (`PROC_SELFSET_THREADNAME`).
    pub name: Vec<u8>,
    /// psynch wait state.
    pub pw: super::psynch::ThreadPsynch,
    /// The identity the thread assumed (`settid`): user and group.
    pub assumed: Option<(u32, u32)>,
}

impl Thread {
    /// Whether the thread can run now: alive, not suspended, and not
    /// waiting (or woken).
    pub fn runnable(&self) -> bool {
        !self.exited && self.mach.suspend_count == 0 && (self.wait.is_none() || self.woken)
    }
}

/// `bsdthread_register`'s record.
#[derive(Clone, Copy, Debug, Default)]
pub struct PthreadRegistration {
    /// `thread_start`.
    pub thread_start: u64,
    /// `start_wqthread`.
    pub wqthread_start: u64,
    /// `sizeof(struct _pthread)`.
    pub pthread_size: u32,
    /// The `pthread_registration_data` fields.
    pub tsd_offset: u32,
    /// Offset of the return-to-kernel field.
    pub return_to_kernel_offset: u32,
    /// Offset of the mach thread self field.
    pub mach_thread_self_offset: u32,
    /// Offset of the dispatch queue pointer from a thread's TSD base
    /// (`dispatch_queue_offset`).
    pub dispatch_queue_offset: u64,
    /// Where workqueue thread stacks are placed from
    /// (`p_stack_addr_hint`).
    pub stack_addr_hint: u64,
    /// Whether registration happened.
    pub registered: bool,
}

/// Process-wide state shared by all threads.
pub struct Proc {
    /// The ABI.
    pub abi: DarwinAbi,
    /// The address space.
    pub space: AddressSpace,
    /// Where the process may map memory.
    pub vm: VmLayout,
    /// Path resolution.
    pub vfs: Vfs,
    /// Absolute guest working directory.
    pub cwd: Vec<u8>,
    pub(super) cwd_directory: Option<Arc<rax_user_core::supplied_fs::WorkspaceDirectory>>,
    /// Descriptors.
    pub fds: FdTable,
    pub(crate) closers: syscall::bsd::file::lifetime::Closers,
    /// Process ID, virtual when host services are disabled.
    pub pid: i32,
    /// Parent process ID.
    pub ppid: i32,
    /// `(ruid, euid, rgid, egid)`.
    pub creds: (u32, u32, u32, u32),
    /// The loaded program.
    pub program: LoadedProgram,
    /// The configuration the process started with.
    pub config: DarwinConfig,
    /// Set once the process has exited.
    pub exit: Option<ExitStatus>,
    /// The port name space.
    pub ipc: IpcSpace,
    /// The task's control port.
    pub task_port: Arc<Port>,
    /// The host port.
    pub host_port: Arc<Port>,
    /// Threads not running now, by thread ID.
    pub threads: BTreeMap<u64, Thread>,
    /// The next thread ID.
    pub next_tid: u64,
    /// Entropy source.
    pub entropy: Entropy,
    /// The task's immutable arm64 key domain (absent on x86-64).
    pub(crate) pauth: Option<super::pauth::TaskPauth>,
    /// Resource limits.
    pub rlimits: Rlimits,
    pub(super) exec_cpu_ns: (u64, u64),
    pub(crate) child_usage: usage::Usage,
    /// File-creation mask.
    pub umask: u32,
    /// Signal actions.
    pub sigacts: signal::SigActs,
    /// Interval timers.
    pub itimers: signal::timer::ITimers,
    /// Mach timers.
    pub mk_timers: syscall::mach::timer::Timers,
    /// Vouchers.
    pub vouchers: super::mach::voucher::Vouchers,
    /// libpthread's registration.
    pub pthread: PthreadRegistration,
    /// psynch wait queues.
    pub psynch: super::psynch::Table,
    /// kqueues and knote lists.
    pub kq: super::kevent::State,
    /// The work queue.
    pub wq: super::workq::Workqueue,
    /// Children not yet reaped, by pid (host processes).
    pub children: std::collections::BTreeSet<i32>,
    pub(crate) family: Option<family::Member>,
    pub(crate) sysv_attachments: syscall::bsd::sysv_shm::Attachments,
    pub(crate) spawned: Vec<Proc>,
    /// Children the kernel reaped itself (a spawn that failed in the
    /// child): the host's `SIGCHLD` for them is not the guest's.
    pub hidden: std::collections::BTreeSet<i32>,
    /// Machine facts.
    pub machine: MachineInfo,
    /// The shared region, once mapped.
    pub shared_region: Option<super::shared_region::SharedRegion>,
    /// When the process started (for `proc_pidinfo` start times).
    pub started: Instant,
    /// Events posted by the running thread for sleeping ones.
    pub posted: Vec<WaitKey>,
    /// Mach task state.
    pub task: TaskState,
    /// The task's audit token: auid, euid, egid, ruid, rgid, pid, asid,
    /// pidversion (the host process's, as the emulated process is it).
    pub audit: [u32; 8],
    /// A new image to run once the current call returns (`execve`).
    pub exec: Option<Box<super::exec::Swap>>,
    /// `P_EXEC`: the process has executed an image (not so for a forked
    /// child until it does).
    pub execed: bool,
    /// Process tracing flags (`P_LTRACED`, `P_LNOATTACH`, and related state).
    pub(crate) tracing: syscall::bsd::ptrace::State,
    /// A guard violation the running thread raised, for its way back to
    /// user mode.
    pub guard_ast: Option<super::exception::GuardAst>,
    /// The bridge to the host's Mach services.
    pub bridge: super::bridge::Bridge,
    /// The code signing of the image, learned on first use.
    pub codesign: Option<super::codesign::CodeSign>,
    /// Drain workers before a host-backed fork or spawn can enter the kernel.
    pub(crate) parallel_quiesce_requested: bool,
}

impl Proc {
    /// Tells an active recording that the thread `tid` runs next on this host
    /// thread.
    pub(super) fn record_thread(&self, tid: u64) {
        if recording::is_active() {
            let program = self.program.mach_header;
            recording::enter(&self.space, self.pid as u32, tid, program);
        }
    }

    /// Adds a thread that the program has created.
    pub(super) fn start_thread(&mut self, thread: Thread) {
        crate::recording::thread_started(thread.tid);
        self.threads.insert(thread.tid, thread);
    }

    /// The final pathname component the image was executed by.
    pub(crate) fn image_name(&self) -> &[u8] {
        let path = self.program.image.path.as_bytes();
        path.rsplit(|&c| c == b'/').next().unwrap_or(path)
    }

    pub(crate) fn enqueue_child(&mut self, mut child: Proc, suspend: bool) {
        child.family.as_ref().expect("closed child").publish(&child);
        let member = child.family.as_mut().expect("closed child");
        if suspend {
            member.suspend_startup();
        }
        self.spawned.push(child);
    }

    /// Every new thread receives the task's existing keys and enable policy.
    pub(crate) fn new_thread_cpu(&self) -> DarwinCpu {
        let mut cpu = DarwinCpu::new(self.abi, &self.space);
        if let Some(pauth) = &self.pauth {
            pauth.install(&mut cpu);
        }
        cpu
    }

    /// Where a thread's dispatch queue pointer lies after its TSD base
    /// (`thread_dispatchqaddr`).
    pub fn pthread_dispatch_offset(&self) -> u64 {
        self.pthread.dispatch_queue_offset
    }

    /// The name the task's space gives a new send right to `port`.
    pub fn insert_send(&mut self, port: &Arc<Port>) -> PortName {
        port.state.lock().unwrap().srights += 1;
        self.ipc
            .insert(Right::Send(port.clone()))
            .unwrap_or(super::mach::ipc::MACH_PORT_NULL)
    }

    /// Wakes threads sleeping on `key`.
    pub fn post(&mut self, key: WaitKey) {
        self.posted.push(key);
    }

    /// Wakes up to `n` threads sleeping on `key` (in thread order),
    /// marking the wake as the event they waited for. Returns how many.
    pub fn wake(&mut self, key: WaitKey, n: usize) -> usize {
        // The oldest waiters first (FIFO wait queues).
        let mut waiting: Vec<(u64, u64)> = self
            .threads
            .values()
            .filter(|t| !t.woken)
            .filter_map(|t| {
                t.wait
                    .as_ref()
                    .filter(|w| w.keys.contains(&key))
                    .map(|w| (w.seq, t.tid))
            })
            .collect();
        waiting.sort_unstable();
        let mut woken = 0;
        for (_, tid) in waiting.into_iter().take(n) {
            let t = self.threads.get_mut(&tid).expect("listed thread");
            t.woken = true;
            t.wake_event = true;
            woken += 1;
        }
        woken
    }

    /// Wakes the thread with control port `port` if it sleeps on `key`.
    pub fn wake_thread_port(&mut self, key: WaitKey, port: PortName) -> usize {
        for t in self.threads.values_mut() {
            if t.port == port && !t.woken && t.wait.as_ref().is_some_and(|w| w.keys.contains(&key))
            {
                t.woken = true;
                t.wake_event = true;
                return 1;
            }
        }
        0
    }

    pub(super) fn release_sysv_semaphores(&mut self) {
        for thread in self.threads.values_mut() {
            thread.sysv_sem_wait = None;
        }
        if let Some(member) = &self.family {
            member
                .sysv_semaphores()
                .lock()
                .unwrap()
                .apply_undo(self.pid);
        }
    }

    /// Ends the process with `status` (the first exit wins).
    pub fn exit_with(&mut self, status: ExitStatus) {
        if self.exit.is_none() {
            crate::recording::process_ended(self.pid, &status);
            self.exit = Some(status);
            self.sysv_attachments.exit(&self.space);
            self.release_sysv_semaphores();
            syscall::mach::bootstrap::remove_owner(self);
            #[cfg(target_os = "macos")]
            syscall::bsd::file::lifetime::cancel_reads(self);
        }
    }
}

/// A running Darwin process.
pub struct DarwinProcess {
    /// Process-wide state.
    pub proc: Proc,
    /// The thread that ran last (the scheduler continues after it).
    pub(super) last: u64,
    pub(super) terminal: Option<ExitStatus>,
    pub(super) family: family::Scheduler,
}

/// Physical memory the emulated Mac reports (`hw.memsize`,
/// `max_mem_actual`).
pub const MEMSIZE: u64 = 16 << 30;

/// Memory the kernel manages (`max_mem`, `mem_size`;
/// `hw.memsize_usable`): on Apple silicon the physical memory less the
/// firmware carve-outs, modelled as 1/64 of it; on Intel all of it.
pub fn memsize_usable(abi: DarwinAbi) -> u64 {
    match abi {
        DarwinAbi::X86_64 => MEMSIZE,
        DarwinAbi::Arm64 => MEMSIZE - MEMSIZE / 64,
    }
}

/// What a process keeps when it runs a new image (`execve`,
/// `posix_spawn`'s child): its identity and the state the kernel carries
/// into the new image (`proc_exec_switch_task`, `execsigs`, `fdt_exec`,
/// `proc_inherit_itimers`, `ipc_task_init`).
pub struct Carried {
    /// Process and parent IDs.
    pub pid: i32,
    pub ppid: i32,
    /// `(ruid, euid, rgid, egid)`.
    pub creds: (u32, u32, u32, u32),
    /// Working directory.
    pub cwd: Vec<u8>,
    pub(super) cwd_directory: Option<Arc<rax_user_core::supplied_fs::WorkspaceDirectory>>,
    /// File-creation mask.
    pub umask: u32,
    /// Resource limits.
    pub rlimits: Rlimits,
    /// Descriptors (after close-on-exec).
    pub fds: FdTable,
    /// Signal actions (after `execsigs`).
    pub sigacts: signal::SigActs,
    /// The new main thread's signal mask and pending signals.
    pub mask: u32,
    pub pending: u32,
    /// Interval timers.
    pub itimers: signal::timer::ITimers,
    /// Children.
    pub children: std::collections::BTreeSet<i32>,
    pub(crate) family: Option<family::Member>,
    /// The new task's inherited special ports and exception actions.
    pub task: TaskState,
    /// The host port.
    pub host_port: Arc<Port>,
    /// When the process started.
    pub started: Instant,
    /// The audit token (a new pidversion).
    pub audit: [u32; 8],
    /// The entropy source.
    pub entropy: Entropy,
    /// The new main thread's ID.
    pub tid: u64,
}

impl DarwinProcess {
    /// Loads `image` and prepares its main thread, as `execve` does for the
    /// first program.
    pub fn spawn(config: DarwinConfig, image: ImageFile) -> Result<Self, SpawnError> {
        if let Some(path) = &config.instruction_trace {
            rax_user_core::trace::init(path)
                .map_err(|e| SpawnError::Io(path.display().to_string(), e))?;
        }
        Ok(Self::from_proc(start(config, image, None, None)?))
    }

    fn from_proc(proc: Proc) -> Self {
        Self {
            proc,
            last: 0,
            terminal: None,
            family: family::Scheduler::default(),
        }
    }
}

/// Builds a process running `image`: a new one (`exec` of the first
/// program), or with `carried`, the process that execs `image`.
/// A closed exec reuses its validated `supplied_vfs`.
pub(crate) fn start(
    mut config: DarwinConfig,
    mut image: ImageFile,
    carried: Option<Carried>,
    supplied_vfs: Option<&Vfs>,
) -> Result<Proc, SpawnError> {
    let vfs = match supplied_vfs {
        Some(vfs) => vfs.clone(),
        None => super::embedding::prepare(&config, &mut image)?,
    };
    // An exec after a `chdir` resolves the same root.
    config.root.clone_from(&vfs.root);
    #[cfg(not(target_os = "macos"))]
    if config.host_services
        && let Some(root) = &config.root
    {
        use syscall::bsd::sysctl::snapshot;
        snapshot::load(root)
            .map_err(|e| SpawnError::Io(root.join(snapshot::PATH).display().to_string(), e))?;
    }
    let abi = loader::choose_abi(&image.bytes, config.abi)
        .map_err(|e| SpawnError::Load(LoadError::Image(e)))?;
    let reserved = match abi {
        DarwinAbi::X86_64 => rax_user_cpu::x86_64::RESERVED_PHYS.to_vec(),
        DarwinAbi::Arm64 => Vec::new(),
    };
    let space = AddressSpace::new(SpaceConfig {
        va_limit: VA_LIMIT,
        arena_bytes: config.arena_bytes,
        reserved_phys: reserved,
    })
    .map_err(SpawnError::Memory)?;
    if !config.host_services {
        space.track_residency();
    }

    // The task's name space: the main thread's port first (th_port,
    // 0x103), then the task's (0x203), as on macOS.
    let mut ipc = IpcSpace::new();
    let pid = carried.as_ref().map_or_else(
        || {
            if config.host_services {
                std::process::id() as i32
            } else {
                family::ROOT_PID
            }
        },
        |c| c.pid,
    );
    let tid = carried.as_ref().map_or(((pid as u64) << 20) | 1, |c| c.tid);
    let kport = Port::new(KObject::Thread(tid));
    kport.state.lock().unwrap().srights += 1;
    let thread_port = ipc
        .insert(Right::Send(kport.clone()))
        .expect("a fresh space has room");
    let task_port = Port::new(KObject::Task);
    task_port.state.lock().unwrap().srights += 1;
    ipc.insert(Right::Send(task_port.clone()))
        .expect("a fresh space has room");

    let dyld_file = match loader::parse_executable(&image, abi) {
        Ok((_, main)) if main.dylinker.is_some() => Some(
            ImageFile::read_system(loader::DYLD_PATH, &vfs)
                .map_err(|e| SpawnError::Load(LoadError::Dylinker(loader::DYLD_PATH.into(), e)))?,
        ),
        _ => None,
    };
    let (mut entropy, rlimits) = match &carried {
        Some(c) => (c.entropy.clone(), c.rlimits),
        None => (Entropy::new(config.seed), default_rlimits(&config, abi)),
    };
    let mut rand = [0u8; 32];
    entropy.fill(&mut rand);
    let stack_limit = rlimits[3].0;
    let ncpus = rax_user_core::sched::resolve_virtual_cpus(config.cpus, config.threading_mode)
        .clamp(1, rax_user_core::sched::MAX_VIRTUAL_CPUS) as u8;
    let machine = MachineInfo {
        memory_size: MEMSIZE,
        boottime_usec: boottime_usec(),
        ncpus,
    };
    let params = ExecParams {
        argv: &config.argv,
        envp: &config.envp,
        dyld: dyld_file.as_ref(),
        stack_limit,
        entropy: rand,
        thread_port,
        machine,
    };
    let program = loader::load(&space, abi, &image, &params).map_err(SpawnError::Load)?;

    let mut cpu = DarwinCpu::new(abi, &space);
    let pauth = if abi == DarwinAbi::Arm64 {
        let domain = super::pauth::TaskPauth::new(
            &mut entropy,
            super::pauth::uses_abi(program.main.header.cpusubtype),
        )
        .map_err(|error| SpawnError::Io("pointer-authentication keys".into(), error))?;
        domain.install(&mut cpu);
        Some(domain)
    } else {
        None
    };
    if let Some(state) = &program.thread_state {
        cpu.set_thread_state(state);
    }
    cpu.set_pc(program.entry);
    cpu.set_sp(program.sp);

    let vm = VmLayout {
        min: program.vm_min.max(abi.user_page_size()),
        hint: program.mmap_base,
        max: abi.max_address(),
        page: abi.user_page_size(),
    };
    let (mask, pending) = match &carried {
        Some(c) => (c.mask, c.pending),
        None => (config.inherited.map_or(0, |i| i.mask), 0),
    };
    let main = Thread {
        tid,
        uses_task_priority: false,
        port: thread_port,
        kport,
        cpu,
        sig: signal::ThreadSig {
            mask,
            pending,
            ..Default::default()
        },
        wait: None,
        resume: None,
        pending_unix: None,
        file_io: None,
        posix_sem_wait: None,
        sysv_msg_wait: None,
        sysv_sem_wait: None,
        pending_spawn: None,
        pthread: 0,
        exited: false,
        woken: false,
        wake_event: false,
        mach: ThreadMach {
            tag: syscall::bsd::pthread::tag::MAINTHREAD,
            ..Default::default()
        },
        name: Vec::new(),
        pw: Default::default(),
        assumed: None,
    };
    let mut threads = BTreeMap::new();
    threads.insert(tid, main);
    let cwd = match &carried {
        Some(c) => c.cwd.clone(),
        None => config.cwd.clone().into_bytes(),
    };
    let bridge = if config.host_services {
        Default::default()
    } else {
        super::bridge::Bridge::isolated()
    };
    let mut proc = match carried {
        Some(c) => Proc {
            abi,
            space,
            vm,
            vfs,
            cwd,
            cwd_directory: c.cwd_directory,
            fds: c.fds,
            closers: Default::default(),
            pid,
            ppid: c.ppid,
            creds: c.creds,
            program,
            config,
            exit: None,
            ipc,
            task_port,
            host_port: c.host_port,
            threads,
            next_tid: tid + 1,
            entropy,
            pauth,
            rlimits,
            exec_cpu_ns: Default::default(),
            child_usage: Default::default(),
            umask: c.umask,
            sigacts: c.sigacts,
            itimers: c.itimers,
            mk_timers: Default::default(),
            vouchers: Default::default(),
            pthread: PthreadRegistration::default(),
            psynch: Default::default(),
            kq: Default::default(),
            wq: Default::default(),
            children: c.children,
            family: c.family,
            sysv_attachments: Default::default(),
            spawned: Vec::new(),
            hidden: Default::default(),
            machine,
            shared_region: None,
            started: c.started,
            posted: Vec::new(),
            guard_ast: None,
            task: c.task,
            audit: c.audit,
            exec: None,
            execed: true,
            tracing: Default::default(),
            bridge,
            codesign: None,
            parallel_quiesce_requested: false,
        },
        None => {
            let (guest_uid, guest_gid) = rax_user_core::supplied_fs::DARWIN_GUEST_OWNER;
            let guest_creds = (guest_uid, guest_uid, guest_gid, guest_gid);
            // SAFETY: the credential getters take no arguments.
            #[cfg(unix)]
            let creds = if config.host_services {
                unsafe {
                    (
                        libc::getuid(),
                        libc::geteuid(),
                        libc::getgid(),
                        libc::getegid(),
                    )
                }
            } else {
                guest_creds
            };
            #[cfg(not(unix))]
            let creds = guest_creds;
            // SAFETY: umask(2) takes no pointers; the mask is put back at
            // once.
            #[cfg(unix)]
            let umask = if config.host_services {
                unsafe {
                    let m = libc::umask(0o022);
                    libc::umask(m);
                    m as u32
                }
            } else {
                0o022
            };
            #[cfg(not(unix))]
            let umask = 0o022;
            #[cfg(unix)]
            let ppid = if config.host_services {
                // SAFETY: getppid takes no arguments.
                unsafe { libc::getppid() }
            } else {
                0
            };
            #[cfg(not(unix))]
            let ppid = 0;
            let audit = if config.host_services {
                host_audit_token(pid, creds)
            } else {
                [
                    u32::MAX,
                    creds.1,
                    creds.3,
                    creds.0,
                    creds.2,
                    pid as u32,
                    0,
                    1,
                ]
            };
            let fds = match &config.console {
                #[cfg(unix)]
                rax_user_core::console::Console::Host => FdTable::with_stdio(),
                #[cfg(not(unix))]
                rax_user_core::console::Console::Host => {
                    return Err(SpawnError::Configuration(
                        "host standard streams require Unix host services",
                    ));
                }
                rax_user_core::console::Console::Captured(console) => {
                    FdTable::with_captured(console.clone())
                }
            };
            let sigacts = config
                .inherited
                .as_ref()
                .map_or_else(signal::SigActs::default, signal::SigActs::inherited);
            let mut proc = Proc {
                abi,
                space,
                vm,
                cwd_directory: vfs
                    .files()
                    .and_then(|files| {
                        std::str::from_utf8(&cwd)
                            .ok()
                            .and_then(|cwd| files.lookup(cwd).ok())
                    })
                    .and_then(|(_, entry)| entry.workspace_directory().cloned()),
                vfs,
                cwd,
                fds,
                closers: Default::default(),
                pid,
                ppid,
                creds,
                program,
                config,
                exit: None,
                ipc,
                task_port,
                host_port: Port::new(KObject::Host),
                threads,
                next_tid: tid + 1,
                entropy,
                pauth,
                rlimits,
                exec_cpu_ns: Default::default(),
                child_usage: Default::default(),
                umask,
                sigacts,
                itimers: signal::timer::ITimers::default(),
                mk_timers: Default::default(),
                vouchers: Default::default(),
                pthread: PthreadRegistration::default(),
                psynch: Default::default(),
                kq: Default::default(),
                wq: Default::default(),
                children: Default::default(),
                family: None,
                sysv_attachments: Default::default(),
                spawned: Vec::new(),
                hidden: Default::default(),
                machine,
                shared_region: None,
                started: Instant::now(),
                posted: Vec::new(),
                guard_ast: None,
                task: TaskState::default(),
                audit,
                exec: None,
                execed: true,
                tracing: Default::default(),
                bridge,
                codesign: None,
                parallel_quiesce_requested: false,
            };
            super::bridge::start(&mut proc.bridge, &mut proc.task);
            if !proc.config.host_services {
                proc.family = Some(family::Member::root(&proc));
                if proc.config.native_kernel_info.is_some() {
                    syscall::mach::bootstrap::install(&mut proc.task);
                }
            }
            proc
        }
    };
    // `activate_exec_state` clears the image-info registration; the
    // loader records dyld's, or with no dynamic linker it is final.
    proc.task.set_dyld_info(0, 0, false);
    match proc.program.all_image_info {
        Some((addr, size)) => proc.task.set_dyld_info(addr, size, false),
        None => proc.task.set_dyld_info(0, 0, true),
    };
    Ok(proc)
}

/// A new process's resource limits.
fn default_rlimits(config: &DarwinConfig, abi: DarwinAbi) -> Rlimits {
    let stack_limit = config
        .stack_limit
        .unwrap_or_else(|| loader::default_stack_limit(abi));
    let mut rlimits: Rlimits = [(RLIM_INFINITY, RLIM_INFINITY); 9];
    rlimits[3] = (stack_limit, 64 << 20); // RLIMIT_STACK
    rlimits[4] = (0, RLIM_INFINITY); // RLIMIT_CORE
    rlimits[7] = (1_392, 1_392); // RLIMIT_NPROC
    rlimits[8] = (NOFILE_SOFT, NOFILE_HARD); // RLIMIT_NOFILE
    rlimits
}

/// The audit token of the host process the emulated process runs in
/// (`TASK_AUDIT_TOKEN`), with the emulated credentials; elsewhere a
/// token with the default audit user and session and pidversion 1 (the
/// kernel's version numbers are never zero).
pub(crate) fn host_audit_token(pid: i32, creds: (u32, u32, u32, u32)) -> [u32; 8] {
    let (ruid, euid, rgid, egid) = creds;
    let mut t = [u32::MAX, euid, egid, ruid, rgid, pid as u32, 0, 1];
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0u32; 8];
        let mut count: libc::mach_msg_type_number_t = 8;
        // SAFETY: `buf` holds TASK_AUDIT_TOKEN_COUNT (8) integers and
        // `count` says so; the task port is this process's own.
        let kr = unsafe {
            libc::task_info(
                libc::mach_task_self(),
                15,
                buf.as_mut_ptr().cast(),
                &mut count,
            )
        };
        if kr == 0 && count == 8 {
            t[0] = buf[0];
            t[6] = buf[6];
            t[7] = buf[7];
        }
    }
    t
}

/// The emulated machine's boot time in microseconds since the epoch
/// (`kern.boottime`, the commpage's boot time): the wall-clock time at
/// which the emulator's clock read zero, so that uptime, the Mach
/// absolute time, and the boot time agree.
fn boottime_usec() -> u64 {
    let now = rax_core::time::system_now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let up = std::time::Duration::from_nanos(rax_core::timing::elapsed_nanos());
    now.saturating_sub(up).as_micros() as u64
}
