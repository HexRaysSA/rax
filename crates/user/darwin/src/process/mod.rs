//! Darwin processes: `exec` setup and thread execution.
//!
//! [`DarwinProcess::spawn`] does what `execve` does for the first program —
//! create the task's address space and port name space, load the image and
//! `dyld`, and start the main thread — and [`DarwinProcess::run`] executes
//! the process's threads until it exits, routing each kernel entry to the
//! system-call layer. `start` builds a process image, the first or one
//! that a later `execve` or spawn runs with the state the process
//! [`Carried`] into it; the scheduler swaps such an image in when the call
//! that made it returns ([`super::exec::Swap`]).
//!
//! Every thread of a process runs on one host thread; the scheduler takes
//! the thread to run out of the process, runs it for a slice, handles the
//! trap that ended the slice, and puts it back. A call that must sleep
//! parks its thread ([`super::wait`]); when every thread sleeps the host
//! blocks in `poll` until one can continue.

use rax_core::time::Instant;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::abi::DarwinAbi;
use super::arch::{DarwinCpu, Trap};
use super::commpage::MachineInfo;
use super::fd::{FdTable, NOFILE_HARD, NOFILE_SOFT};
use super::loader::{self, ExecParams, ImageFile, LoadError, LoadedProgram};
use super::mach::ipc::{IpcSpace, KObject, Port, PortName, Right};
use super::mach::task::{TaskState, ThreadMach};
use super::signal;
use super::syscall;
use super::vfs::Vfs;
use super::vm::VmLayout;
use super::wait::{self, Resume, Wait, WaitKey};
use rax_user_core::mm::{AddressSpace, MmError, SpaceConfig};

pub(crate) mod embedding;
pub(crate) mod family;
pub(crate) mod usage;

#[cfg(test)]
pub(crate) mod bounded_tests;
#[cfg(test)]
mod continuation_tests;
#[cfg(test)]
mod exclusive_tests;
#[cfg(all(test, unix))]
mod fifo_lifetime_tests;
#[cfg(test)]
mod guarded_fd_tests;
#[cfg(test)]
mod pauth_tests;
#[cfg(all(test, unix))]
mod pipe_drain_tests;
#[cfg(test)]
mod step_tests;
mod stepping;
#[cfg(all(test, unix))]
mod timed_lock_tests;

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

/// Result of a bounded scheduling call; nonterminal results retain all guest
/// threads and kernel continuations for resumption.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunStatus {
    /// The requested scheduler turns were consumed (not retired instructions).
    BudgetExhausted,
    /// No thread is ready after polling; no idle host sleep was performed.
    Blocked,
    /// Cancellation was observed at a scheduler boundary.
    Cancelled,
    /// Cached terminal status; no further guest work will execute.
    Complete(ExitStatus),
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

    fn release_sysv_semaphores(&mut self) {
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
    last: u64,
    terminal: Option<ExitStatus>,
    family: family::Scheduler,
}

/// A different selected guest thread discards its Arm local reservation,
/// including when it is selected only to complete kernel work. A budget yield
/// followed by selection of the same thread is not a context switch.
fn clear_exclusive_on_switch(previous: u64, selected: u64, cpu: &mut DarwinCpu) {
    if previous == selected {
        return;
    }
    if let DarwinCpu::Arm64(cpu) = cpu {
        cpu.core_mut().clear_exclusive_monitor();
    }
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

/// Capture debug state before releasing the process lock. A resumed BSD
/// call can complete a pending x86 single step without executing user code.
pub(super) struct UserSlice {
    step: stepping::Step,
    stepping: bool,
    continuing: bool,
    deterministic: bool,
}

impl UserSlice {
    pub(super) fn capture(proc: &Proc, thread: &Thread) -> Self {
        let step = stepping::Step::capture(proc, thread);
        Self {
            stepping: step.enabled(thread),
            step,
            continuing: thread.mach.exception.is_none() && thread.pending_unix.is_some(),
            deterministic: proc.config.threading_mode
                == rax_user_core::sched::UserThreadingMode::Deterministic,
        }
    }

    pub(super) fn run(&self, thread: &mut Thread, budget: u64) -> Option<Trap> {
        if thread.mach.exception.is_some() || self.continuing {
            None
        } else if self.stepping {
            self.step.enter_user(thread);
            Some(thread.cpu.step())
        } else if self.deterministic {
            Some(thread.cpu.run_deterministic(budget))
        } else {
            Some(thread.cpu.run(budget))
        }
    }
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

    /// Runs the process until it exits, sleeping on the host while guests wait.
    pub fn run(&mut self) -> ExitStatus {
        match self.drive_session(None, None) {
            RunStatus::Complete(status) => status,
            _ => unreachable!("unbounded scheduler only returns a terminal status"),
        }
    }

    /// Runs at most `max_turns` scheduler turns without sleeping in the idle
    /// scheduler. Thread order and continuations survive each return. Turns
    /// are not retired instructions and host-service handlers may block; this
    /// is a cooperative boundary, not a hard host-time limit. Zero does no
    /// work and only reports an already finalized terminal status.
    pub fn run_slice(&mut self, max_turns: u64, cancelled: &AtomicBool) -> RunStatus {
        if max_turns == 0 {
            return self
                .terminal
                .clone()
                .map(RunStatus::Complete)
                .unwrap_or(RunStatus::BudgetExhausted);
        }
        self.drive_session(Some(max_turns), Some(cancelled))
    }

    fn drive_session(&mut self, turns: Option<u64>, cancelled: Option<&AtomicBool>) -> RunStatus {
        if self.proc.family.is_none() {
            return self.drive(turns, cancelled);
        }
        let mut family = std::mem::take(&mut self.family);
        let status = family.drive(self, turns, cancelled);
        self.family = family;
        status
    }

    fn drive(&mut self, mut turns: Option<u64>, cancelled: Option<&AtomicBool>) -> RunStatus {
        loop {
            if let Some(status) = &self.terminal {
                return RunStatus::Complete(status.clone());
            }
            if let Some(status) = self.proc.exit.clone() {
                #[cfg(unix)]
                if let Some(fds) = syscall::bsd::ptrace::exit_wait(&mut self.proc) {
                    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        return RunStatus::Cancelled;
                    }
                    if turns.is_some() {
                        return RunStatus::Blocked;
                    }
                    super::wait::sleep(&fds, None);
                    continue;
                }
                #[cfg(unix)]
                if let Some(fd) = syscall::bsd::ptrace::flush_exit_output(&mut self.proc) {
                    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                        return RunStatus::Cancelled;
                    }
                    if turns.is_some() {
                        return RunStatus::Blocked;
                    }
                    super::wait::sleep(&[(fd, false, true)], None);
                    continue;
                }
                #[cfg(unix)]
                syscall::bsd::ptrace::record_exit(&self.proc.tracing, &status);
                #[cfg(unix)]
                syscall::bsd::ptrace::finalize_registry(&mut self.proc.tracing);
                self.terminal = Some(status.clone());
                return RunStatus::Complete(status);
            }
            if turns == Some(0) {
                return RunStatus::BudgetExhausted;
            }
            if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return RunStatus::Cancelled;
            }
            if let Some(remaining) = &mut turns {
                *remaining -= 1;
            }
            #[cfg(unix)]
            if self.proc.config.host_services {
                // The host catches SIGCONT only while the guest does (after
                // a sigaction, an exec, or a spawn's defaults).
                signal::host::sync_sigcont(
                    self.proc.sigacts.catch & signal::bit(signal::SIGCONT) != 0
                        || syscall::bsd::ptrace::job_stopped(&self.proc.tracing),
                );
            }
            #[cfg(unix)]
            let host_signals = if self.proc.config.host_services {
                signal::host::take()
            } else {
                Vec::new()
            };
            #[cfg(unix)]
            if host_signals.iter().any(|(sig, _)| *sig == signal::SIGCONT) {
                syscall::bsd::ptrace::poll_discovery(&mut self.proc);
            }
            #[cfg(unix)]
            for (sig, origin) in host_signals {
                if sig == signal::SIGCONT
                    && syscall::bsd::ptrace::consume_host_wake(&mut self.proc.tracing, origin.pid)
                {
                    continue;
                }
                if sig == signal::SIGCHLD {
                    // A child changed state: waiters look again.
                    self.proc.post(WaitKey::Child);
                    if self.proc.hidden.remove(&origin.pid)
                        || syscall::bsd::ptrace::host_child_event(
                            &mut self.proc,
                            origin.pid,
                            origin.code,
                        )
                        || (origin.code == 5
                            && syscall::bsd::ptrace::duplicate_host_stop(
                                &mut self.proc.tracing,
                                origin.pid,
                            ))
                        || !signal::child_changed(&mut self.proc, &origin)
                    {
                        continue;
                    }
                }
                signal::psignal(&mut self.proc, None, sig, origin);
            }
            signal::timer::expire_real(&mut self.proc);
            syscall::mach::timer::expire(&mut self.proc);
            #[cfg(unix)]
            syscall::bsd::ptrace::pump(&mut self.proc, None);
            if self.proc.exit.is_some() {
                continue;
            }
            // Kernel event sources of the workqueue kqueue and workloops,
            // then threads for the work queue's requests.
            super::kevent::pump(&mut self.proc);
            // Messages the host sent the guest's exported ports.
            super::bridge::pump(&mut self.proc);
            super::workq::redrive(&mut self.proc);
            self.deliver_posted();
            self.poll_waits();
            syscall::bsd::file::lifetime::progress(&mut self.proc);
            // After host fork, Rust scoped-thread joins can access inherited
            // libdispatch semaphores whose Mach rights died at fork. Keep the
            // child on this scheduler, even across a guest exec.
            if turns.is_none()
                && !(cfg!(target_os = "macos") && super::bridge::is_fork_child())
                && !self.execution_suspended()
                && self
                    .proc
                    .threads
                    .values()
                    .filter(|t| t.runnable())
                    .nth(1)
                    .is_some()
                && self.proc.config.threading_mode
                    != rax_user_core::sched::UserThreadingMode::Deterministic
                && self.proc.family.is_none()
                && self.proc.spawned.is_empty()
                && !self.proc.parallel_quiesce_requested
            {
                match super::parallel::run_parallel(self, cancelled) {
                    super::parallel::ParallelOutcome::Cancelled => return RunStatus::Cancelled,
                    super::parallel::ParallelOutcome::Exited
                    | super::parallel::ParallelOutcome::ContinueLocal => {
                        if let Some(swap) = self.proc.exec.take() {
                            self.swap(*swap);
                        }
                        continue;
                    }
                }
            }
            let Some(tid) = self.next_runnable() else {
                if self.proc.threads.values().all(|t| t.exited) {
                    self.proc.exit_with(ExitStatus::Exited(0));
                    continue;
                }
                if turns.is_some() {
                    return RunStatus::Blocked;
                }
                self.idle();
                continue;
            };
            let previous = self.last;
            self.last = tid;
            let mut thread = self
                .proc
                .threads
                .remove(&tid)
                .expect("runnable thread exists");
            clear_exclusive_on_switch(previous, tid, &mut thread.cpu);
            thread.woken = false;
            thread.wait = None;
            #[cfg(unix)]
            if thread.mach.exception.is_none()
                && !syscall::bsd::ptrace::resume_before_verdict(&self.proc, &mut thread)
                && (syscall::bsd::ptrace::needs_signal_ast(&self.proc.tracing, &thread)
                    || (thread.resume.is_none() && thread.sig.pending & !thread.sig.mask != 0))
            {
                signal::ast(&mut self.proc, &mut thread);
                if self.execution_suspended()
                    || syscall::bsd::ptrace::thread_suspended(&self.proc.tracing, &thread)
                    || thread.wait.is_some()
                    || self.proc.exit.is_some()
                    || thread.exited
                {
                    if !thread.exited {
                        self.proc.threads.insert(tid, thread);
                    }
                    continue;
                }
            }
            thread.mach.csw += 1;
            // A workqueue thread given a request sets itself up first.
            super::workq::run_pending(&mut self.proc, &mut thread);
            let t0 = thread_cpu_ns();
            let slice = UserSlice::capture(&self.proc, &thread);
            let continuing = slice.continuing;
            let trap = slice.run(&mut thread, self.proc.config.slice_insns);
            let t1 = thread_cpu_ns();
            self.finish_slice(&mut thread, slice, trap);
            let t2 = thread_cpu_ns();
            let (user, system) = if continuing {
                (0, t2.saturating_sub(t0))
            } else {
                (t1.saturating_sub(t0), t2.saturating_sub(t1))
            };
            thread.mach.user_ns += user;
            thread.mach.system_ns += system;
            if let Some(mut swap) = self.proc.exec.take() {
                // BSD CPU time follows the process through exec. RSS, faults
                // and previously reaped children's usage belong to the old image.
                if !self.proc.config.host_services {
                    swap.proc.exec_cpu_ns = self.proc.usage_cpu_ns(Some(&thread));
                }
                self.swap(*swap);
                continue;
            }
            signal::timer::charge(&mut self.proc, &mut thread, user, system);
            // Back to user mode: deliver the thread's signals (bsd_ast),
            // then raise its guard violation.
            if thread.wait.is_none() {
                signal::ast(&mut self.proc, &mut thread);
                super::exception::guard_ast(&mut self.proc, &mut thread);
            }
            if thread.exited {
                self.proc.task.dead_times.0 += thread.mach.user_ns;
                self.proc.task.dead_times.1 += thread.mach.system_ns;
                syscall::bsd::pthread::reap(&mut self.proc, &mut thread);
            }
            if !thread.exited {
                // A forked child's thread has a new ID.
                self.last = thread.tid;
                self.proc.threads.insert(thread.tid, thread);
            }
            // Threads another thread terminated (thread_terminate) end now.
            let ended: Vec<u64> = self
                .proc
                .threads
                .values()
                .filter(|t| t.exited)
                .map(|t| t.tid)
                .collect();
            for tid in ended {
                let mut t = self.proc.threads.remove(&tid).expect("listed thread");
                self.proc.task.dead_times.0 += t.mach.user_ns;
                self.proc.task.dead_times.1 += t.mach.system_ns;
                syscall::bsd::pthread::reap(&mut self.proc, &mut t);
            }
        }
    }

    /// Replaces the process image with `swap`'s (the old one's threads,
    /// memory, and ports end here).
    fn swap(&mut self, swap: super::exec::Swap) {
        #[cfg(unix)]
        if self.proc.config.host_services
            && let Some(dir) = &swap.chdir
        {
            use std::os::fd::AsRawFd;
            // SAFETY: fchdir on a live directory descriptor.
            unsafe { libc::fchdir(dir.as_raw_fd()) };
        }
        // Darwin applies undo adjustments when the old process image exits.
        self.proc.release_sysv_semaphores();
        let old = std::mem::replace(&mut self.proc, swap.proc);
        drop(old);
        if let Some(member) = &self.proc.family {
            member.mark_execed(&self.proc);
        }
        self.last = 0;
        #[cfg(unix)]
        if self.proc.tracing.tracer.is_some() {
            let origin = signal::Origin::own(&self.proc);
            signal::psignal(&mut self.proc, None, signal::SIGTRAP, origin);
            let tid = self.proc.threads.iter().find_map(|(&tid, thread)| {
                (thread.sig.pending & !thread.sig.mask & signal::bit(signal::SIGTRAP) != 0)
                    .then_some(tid)
            });
            if let Some(tid) = tid {
                let mut thread = self.proc.threads.remove(&tid).expect("listed thread");
                signal::ast(&mut self.proc, &mut thread);
                if !thread.exited {
                    self.proc.threads.insert(tid, thread);
                }
            }
        }
        if swap.suspend {
            // POSIX_SPAWN_START_SUSPENDED: stopped before it runs.
            if let Some(member) = &mut self.proc.family {
                member.suspend_startup();
            } else {
                let tid = self.proc.threads.keys().next().copied().unwrap_or(0);
                signal::stop(&mut self.proc, signal::SIGSTOP, tid);
            }
        }
    }

    pub(super) fn execution_suspended_pub(&self) -> bool {
        self.execution_suspended()
    }

    pub(super) fn finish_slice(
        &mut self,
        thread: &mut Thread,
        slice: UserSlice,
        trap: Option<Trap>,
    ) {
        let stepped_instruction = slice.step.completed(thread, trap.as_ref());
        match trap {
            Some(Trap::Yield) if slice.stepping => {}
            Some(trap) => self.handle(thread, trap),
            None if slice.continuing => syscall::resume_unix(&mut self.proc, thread),
            None => super::exception::resume(&mut self.proc, thread),
        }
        if stepped_instruction
            && thread.wait.is_none()
            && !thread.exited
            && self.proc.exit.is_none()
            && self.proc.exec.is_none()
            && slice.step.enabled(thread)
        {
            #[cfg(unix)]
            syscall::bsd::ptrace::stepped(&mut self.proc.tracing, thread);
            super::exception::raise_single_step_with_syndrome(
                &mut self.proc,
                thread,
                slice.step.arm_syndrome,
            );
        }
        if let Some(g) = self.proc.guard_ast.take() {
            super::exception::post_guard(&mut thread.mach.guard_ast, g);
        }
    }

    fn execution_suspended(&self) -> bool {
        self.proc.task.suspension.is_stopped()
            || self
                .proc
                .family
                .as_ref()
                .is_some_and(family::Member::job_stopped)
    }

    /// The next runnable thread after the one that ran last.
    fn next_runnable(&self) -> Option<u64> {
        if self.execution_suspended() {
            return None;
        }
        let runnable = |thread: &Thread| {
            if !thread.runnable() {
                return false;
            }
            #[cfg(unix)]
            if syscall::bsd::ptrace::thread_suspended(&self.proc.tracing, thread) {
                return false;
            }
            true
        };
        let after = self
            .proc
            .threads
            .range(self.last + 1..)
            .find(|(_, t)| runnable(t))
            .map(|(&id, _)| id);
        after.or_else(|| {
            self.proc
                .threads
                .range(..=self.last)
                .find(|(_, t)| runnable(t))
                .map(|(&id, _)| id)
        })
    }

    /// Marks threads whose waits the posted events end as woken.
    pub(super) fn deliver_posted(&mut self) {
        if self.proc.posted.is_empty() {
            return;
        }
        let posted = std::mem::take(&mut self.proc.posted);
        for t in self.proc.threads.values_mut() {
            if let Some(w) = &t.wait
                && w.keys.iter().any(|k| posted.contains(k))
            {
                t.woken = true;
            }
        }
    }

    /// Sleeps until some thread's wait may be over.
    fn idle(&mut self) {
        let mut fds = Vec::new();
        #[cfg(unix)]
        fds.extend(syscall::bsd::ptrace::wait_fds(&self.proc.tracing));
        let mut deadline: Option<Instant> = self.proc.itimers.real_at;
        #[cfg(unix)]
        if let Some(d) = syscall::bsd::ptrace::connection_deadline(&self.proc.tracing) {
            deadline = Some(deadline.map_or(d, |c| c.min(d)));
        }
        if let Some(d) = self.proc.mk_timers.next_deadline() {
            deadline = Some(deadline.map_or(d, |c| c.min(d)));
        }
        for t in self.proc.threads.values() {
            if let Some(w) = &t.wait {
                fds.extend_from_slice(&w.fds);
                if let Some(d) = w.deadline {
                    deadline = Some(deadline.map_or(d, |c| c.min(d)));
                }
            }
        }
        // The workqueue kqueue's and workloops' sources.
        let (kfds, kdeadline) = super::kevent::autonomous_wait(&self.proc);
        fds.extend(kfds);
        if let Some(d) = kdeadline {
            deadline = Some(deadline.map_or(d, |c| c.min(d)));
        }
        // So do messages from the host's services.
        if let Some(fd) = self.proc.bridge.fd() {
            fds.push((fd, true, false));
        }
        // Forwarded host signals wake the process too.
        #[cfg(unix)]
        let wake = if self.proc.config.host_services {
            signal::host::wake_fd()
        } else {
            None
        };
        #[cfg(not(unix))]
        let wake: Option<i32> = None;
        if let Some(fd) = wake {
            fds.push((fd, true, false));
        }
        if fds.is_empty() && deadline.is_none() {
            // Nothing can ever wake a thread: every thread waits for an
            // event only another thread of this process could post.
            self.proc.exit_with(ExitStatus::Internal(
                "deadlock: every thread waits for an event no thread can post".into(),
            ));
            return;
        }
        let ready = wait::sleep(&fds, deadline);
        #[cfg(unix)]
        if wake.is_some() && ready.last() == Some(&true) {
            // A forwarded host signal (or a stale wake byte): the next pass
            // takes the signal.
            signal::host::drain();
        }
        self.wake_ready(&fds, &ready);
    }

    fn idle_deadline(&self) -> Option<Instant> {
        let stopped = self
            .proc
            .family
            .as_ref()
            .is_some_and(family::Member::job_stopped);
        self.proc
            .threads
            .values()
            .filter(|_| !stopped)
            .filter_map(|thread| thread.wait.as_ref().and_then(|wait| wait.deadline))
            .chain(self.proc.itimers.real_at)
            .chain(self.proc.mk_timers.next_deadline())
            .chain(super::kevent::autonomous_wait(&self.proc).1)
            .min()
    }

    /// Wakes, while other threads keep running, the sleeping threads whose
    /// waits are over: their deadlines passed or their descriptors ready
    /// (a poll that does not block). `idle` does the same when no thread
    /// can run; without this a thread that never sleeps would keep every
    /// other thread asleep.
    pub(super) fn poll_waits(&mut self) {
        let mut fds = Vec::new();
        let mut any = false;
        for t in self.proc.threads.values() {
            if let Some(w) = t.wait.as_ref().filter(|_| !t.woken) {
                any = true;
                fds.extend_from_slice(&w.fds);
            }
        }
        if !any {
            return;
        }
        let ready = if fds.is_empty() {
            Vec::new()
        } else {
            wait::sleep(&fds, Some(Instant::now()))
        };
        self.wake_ready(&fds, &ready);
    }

    /// Marks woken the threads whose deadlines have passed or one of whose
    /// descriptors (among `fds`) `ready` reports.
    fn wake_ready(&mut self, fds: &[(i32, bool, bool)], ready: &[bool]) {
        let now = Instant::now();
        for t in self.proc.threads.values_mut() {
            if let Some(w) = &t.wait {
                let fd_ready = w
                    .fds
                    .iter()
                    .any(|f| fds.iter().position(|g| g == f).is_some_and(|i| ready[i]));
                if fd_ready
                    || w.pipes.iter().any(|p| p.ready())
                    || t.posix_sem_wait
                        .as_ref()
                        .is_some_and(syscall::bsd::sem::PendingWait::ready)
                    || t.sysv_msg_wait
                        .as_ref()
                        .is_some_and(syscall::bsd::msg::PendingWait::ready)
                    || t.sysv_sem_wait
                        .as_ref()
                        .is_some_and(syscall::bsd::sysv_sem::PendingWait::ready)
                    || w.deadline.is_some_and(|d| d <= now)
                {
                    t.woken = true;
                }
            }
        }
    }

    /// Handles the trap that ended a slice.
    fn handle(&mut self, thread: &mut Thread, trap: Trap) {
        match trap {
            Trap::Yield => {
                // The time slice ended with a timer interrupt: on x86-64 its
                // vector (LAPIC_DEFAULT_INTERRUPT_BASE + LAPIC_TIMER_INTERRUPT)
                // is the entry's trap number; arm64 keeps the last
                // synchronous exception's syndrome.
                if self.proc.abi == DarwinAbi::X86_64 {
                    thread.sig.entry.trapno = 0xdd;
                    thread.sig.entry.err = 0;
                }
            }
            Trap::Internal(why) => self.proc.exit_with(ExitStatus::Internal(why)),
            Trap::Exception(exc) => {
                if self.proc.config.strace {
                    eprintln!("[{:#x}] exception {exc:?}", thread.tid);
                }
                super::exception::raise_fault(&mut self.proc, thread, &exc);
            }
            Trap::BadSyscall { number } => {
                if self.proc.config.strace {
                    eprintln!("[{:#x}] invalid system call {number:#x}", thread.tid);
                }
                syscall::entered(self.proc.abi, thread);
                super::exception::raise_syscall(&mut self.proc, thread, number);
            }
            other => syscall::dispatch(&mut self.proc, thread, other),
        }
    }
}

/// Builds a process running `image`: a new one (`exec` of the first
/// program), or with `carried`, the process that execs `image`.
/// A closed exec reuses its validated `supplied_vfs`.
pub(crate) fn start(
    config: DarwinConfig,
    mut image: ImageFile,
    carried: Option<Carried>,
    supplied_vfs: Option<&Vfs>,
) -> Result<Proc, SpawnError> {
    let vfs = match supplied_vfs {
        Some(vfs) => vfs.clone(),
        None => embedding::prepare(&config, &mut image)?,
    };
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

/// CPU time the host thread has used, in nanoseconds
/// (`CLOCK_THREAD_CPUTIME_ID`): every guest thread runs on it, so the
/// difference across a slice is that guest thread's time.
fn thread_cpu_ns() -> u64 {
    rax_user_core::clock::read(rax_user_core::clock::HostClock::ThreadCpu)
        .map(|(seconds, nanos)| {
            (seconds as u64)
                .saturating_mul(1_000_000_000)
                .saturating_add(nanos as u64)
        })
        .unwrap_or(0)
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
