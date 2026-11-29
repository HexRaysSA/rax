//! Process identities, scheduling, and wait records for a closed Darwin session.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::{DarwinProcess, ExitStatus, Proc, RunStatus, usage::Usage, wait};
use crate::user::darwin::abi::Errno;
use crate::user::darwin::kevent::filters::deliver_vnode;
use crate::user::darwin::signal::{self, frame::code};
use crate::user::darwin::syscall::bsd::{msg, sem, shm, sysv_sem, sysv_shm};
use crate::user::darwin::syscall::mach::fsevents;
use crate::user::darwin::syscall::mach::kmsg::PortWake;
use crate::user::darwin::vfs::ClosedVolume;
use crate::user::darwin::workspace_locks::Locks;
use crate::user::mm::WeakAddressSpace;
use crate::user::supplied_fs::{Entry, Kind, WorkspaceFile};

mod priority;

pub(super) const ROOT_PID: i32 = 1000;
const MAX_CHILDREN: usize = 32;
const CHILD_ARENA_BUDGET: u64 = 2 << 30;

#[derive(Clone)]
pub(crate) struct Member {
    registry: Arc<Mutex<Registry>>,
    pid: i32,
    // The proposed identity is used only when publishing a new child.
    initial: Identity,
    stopped: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct Identity {
    pub(crate) group: i32,
    pub(crate) session: i32,
}

const ROOT_IDENTITY: Identity = Identity {
    group: ROOT_PID,
    session: ROOT_PID,
};

struct Registry {
    next_pid: i32,
    group_sequence: u64,
    root: ProcessEntry,
    children: BTreeMap<i32, ProcessEntry>,
    pending_signals: Vec<Delivery>,
    mach_wakes: Vec<(i32, PortWake)>,
    file_changes: Vec<FileChange>,
    mapped_files: BTreeMap<u64, FileMappings>,
    vnode_wakes: BTreeMap<(i32, u64), u32>,
    job_changes: Vec<JobChange>,
    workspace_locks: Locks,
    shared_memory: shm::Namespace,
    semaphores: sem::Namespace,
    message_queues: Arc<Mutex<msg::Namespace>>,
    sysv_segments: Arc<Mutex<sysv_shm::Namespace>>,
    sysv_semaphores: Arc<Mutex<sysv_sem::Namespace>>,
    bootstrap: crate::user::darwin::syscall::mach::bootstrap::Namespace,
}

/// A write on an open description. The last reference to the description
/// queues the change, including on descriptor replacement, exec and exit.
#[derive(Debug)]
pub struct WrittenFile {
    registry: Weak<Mutex<Registry>>,
    entry: Option<Entry>,
}

impl Drop for WrittenFile {
    fn drop(&mut self) {
        if let Some(registry) = self.registry.upgrade() {
            let entry = self.entry.take().expect("written workspace entry");
            registry
                .lock()
                .unwrap()
                .file_changes
                .push(FileChange::Written(entry));
        }
    }
}

enum FileChange {
    Written(Entry),
    Unmapped(Entry),
}

#[derive(Default)]
struct FileMappings {
    live: usize,
    writable: Option<Entry>,
}

/// One file mapping, including all of its remaining ranges and inherited
/// copies. The vnode stays mapped even when only private or read-only views
/// remain.
#[derive(Debug)]
pub(in crate::user::darwin) struct MappedFile {
    registry: Weak<Mutex<Registry>>,
    ino: u64,
}

impl MappedFile {
    pub(in crate::user::darwin) fn mark_writable(&self, entry: &Entry) {
        if let Some(registry) = self.registry.upgrade() {
            let mut registry = registry.lock().unwrap();
            let file = registry.mapped_files.get_mut(&self.ino).unwrap();
            file.writable = Some(entry.clone());
        }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        if let Some(registry) = self.registry.upgrade() {
            let mut registry = registry.lock().unwrap();
            let file = registry.mapped_files.get_mut(&self.ino).unwrap();
            file.live -= 1;
            if file.live == 0 {
                let file = registry.mapped_files.remove(&self.ino).unwrap();
                if let Some(entry) = file.writable {
                    registry.file_changes.push(FileChange::Unmapped(entry));
                }
            }
        }
    }
}

struct Delivery {
    pid: i32,
    signal: signal::Signal,
    origin: signal::Origin,
}

struct JobChange {
    parent: i32,
    origin: signal::Origin,
}

struct ProcessEntry {
    parent: i32,
    identity: Identity,
    group_joined: u64,
    nice: i32,
    execed: bool,
    image: ProcessImage,
    arguments: ProcessArguments,
    executable: Option<ProcessExecutable>,
    report: Option<Report>,
    job: Job,
}

/// The live executable's guest vnode and process generation.
#[derive(Clone)]
pub(crate) struct ProcessExecutable {
    pub(crate) version: u32,
    path: ExecutablePath,
}

#[derive(Clone)]
enum ExecutablePath {
    Immutable(Arc<str>),
    Workspace(Arc<WorkspaceFile>),
}

impl ProcessExecutable {
    fn from_proc(proc: &Proc) -> Option<Self> {
        let image = &proc.program.image;
        let path = if image.file_id.0 == ClosedVolume::Workspace.device() as u64 {
            let (_, entry) = proc.vfs.lookup(image.vnode_path.as_bytes(), b"/").ok()?;
            let Kind::Workspace(file) = entry.kind else {
                return None;
            };
            if entry.ino != image.file_id.1 {
                return None;
            }
            ExecutablePath::Workspace(file)
        } else {
            ExecutablePath::Immutable(Arc::from(image.vnode_path.as_str()))
        };
        Some(Self {
            version: proc.audit[7],
            path,
        })
    }

    pub(crate) fn path(&self) -> Result<Arc<str>, Errno> {
        match &self.path {
            ExecutablePath::Immutable(path) => Ok(path.clone()),
            ExecutablePath::Workspace(file) => Ok(Arc::from(file.executable_path()?)),
        }
    }
}

/// Layout and access metadata for the live initial stack. The process owns
/// its address space, including writes to its argument strings after exec.
#[derive(Clone)]
pub(crate) struct ProcessArguments {
    pub(crate) space: WeakAddressSpace,
    pub(crate) stack_top: u64,
    pub(crate) page_size: u64,
    pub(crate) length: u64,
    pub(crate) count: u32,
    pub(crate) effective_uid: u32,
    pub(crate) restricted: bool,
}

impl ProcessArguments {
    pub(crate) fn from_proc(proc: &Proc) -> Self {
        let layout = &proc.program.layout;
        Self {
            space: proc.space.downgrade(),
            stack_top: proc.program.stack.top,
            page_size: proc.abi.page_size(),
            length: layout.argslen - crate::user::darwin::stack::EXECUTABLE_KEY.len() as u64,
            count: ((layout.envp_addr - layout.argv_addr) / 8 - 1) as u32,
            effective_uid: proc.creds.1,
            restricted: false,
        }
    }

    fn published(proc: &Proc) -> Self {
        Self {
            restricted: crate::user::darwin::codesign::restricts_argument_environment(proc),
            ..Self::from_proc(proc)
        }
    }
}

/// Data that follows a process image and is still available on its zombie.
#[derive(Clone, Copy)]
pub(crate) struct ProcessImage {
    pub(crate) command: [u8; 17],
    pub(crate) stack_top: u64,
    pub(crate) creds: (u32, u32, u32, u32),
}

impl ProcessImage {
    pub(super) fn from_proc(proc: &Proc) -> Self {
        let mut command = [0; 17];
        let name = proc.image_name();
        let len = name.len().min(command.len() - 1);
        command[..len].copy_from_slice(&name[..len]);
        Self {
            command,
            stack_top: proc.program.stack.top,
            creds: proc.creds,
        }
    }
}

pub(crate) struct ProcessRecord {
    pub(crate) pid: i32,
    pub(crate) parent: i32,
    pub(crate) identity: Identity,
    pub(crate) execed: bool,
    pub(crate) image: ProcessImage,
    pub(crate) state: ProcessState,
}

pub(crate) enum ProcessState {
    Running,
    Stopped(signal::Signal),
    Zombie(i32),
}

impl ProcessEntry {
    fn new(proc: &Proc, identity: Identity, executable: Option<ProcessExecutable>) -> Self {
        Self {
            parent: proc.ppid,
            identity,
            group_joined: 0,
            nice: 0,
            execed: proc.execed,
            image: ProcessImage::from_proc(proc),
            arguments: ProcessArguments::published(proc),
            executable,
            report: None,
            job: Job::Running,
        }
    }

    fn observe(&self, pid: i32, caller: &Proc) -> ProcessRecord {
        let (parent, execed, image) = if pid == caller.pid {
            (caller.ppid, caller.execed, ProcessImage::from_proc(caller))
        } else {
            (self.parent, self.execed, self.image)
        };
        let state = match (self.report, self.job) {
            (Some(report), _) => ProcessState::Zombie(report.status),
            (None, Job::Stopped { signal, .. }) => ProcessState::Stopped(signal),
            _ => ProcessState::Running,
        };
        ProcessRecord {
            pid,
            parent,
            identity: self.identity,
            execed,
            image,
            state,
        }
    }
}

#[derive(Clone, Copy)]
enum Job {
    Running,
    Stopped {
        signal: signal::Signal,
        waited: bool,
    },
    Continued,
}

impl Job {
    fn report(self, wanted: WaitFor) -> Option<Report> {
        match self {
            Self::Stopped {
                signal,
                waited: false,
            } if wanted.stopped => Some(Report::job(signal, code::CLD_STOPPED)),
            Self::Continued if wanted.continued => {
                Some(Report::job(signal::SIGCONT, code::CLD_CONTINUED))
            }
            _ => None,
        }
    }
}

impl Registry {
    fn record_group_join(&mut self) -> u64 {
        self.group_sequence += 1;
        self.group_sequence
    }

    fn live_child(&self, pid: i32) -> Result<&ProcessEntry, Errno> {
        self.children
            .get(&pid)
            .filter(|child| child.report.is_none())
            .ok_or(Errno::ESRCH)
    }

    fn identity(&self, pid: i32) -> Result<Identity, Errno> {
        if pid == ROOT_PID {
            return Ok(ROOT_IDENTITY);
        }
        Ok(self.live_child(pid)?.identity)
    }

    fn group_session(&self, group: i32) -> Option<i32> {
        if group == ROOT_PID {
            return Some(ROOT_PID);
        }
        self.children
            .values()
            .find(|child| child.identity.group == group)
            .map(|child| child.identity.session)
    }

    fn descends_from(&self, mut pid: i32, ancestor: i32) -> bool {
        while let Some(child) = self.children.get(&pid) {
            if child.parent == ancestor {
                return true;
            }
            pid = child.parent;
        }
        false
    }

    fn has_job_control(&self, pid: i32) -> Result<bool, Errno> {
        let identity = self.identity(pid)?;
        // A live member with a parent in another group of the same session
        // keeps this group from becoming orphaned.
        Ok(self.children.values().any(|child| {
            child.report.is_none()
                && child.identity.group == identity.group
                && self.identity(child.parent).is_ok_and(|parent| {
                    parent.session == identity.session && parent.group != identity.group
                })
        }))
    }

    fn record_job(&mut self, pid: i32, job: Job, origin: Option<signal::Origin>) {
        if pid == ROOT_PID {
            self.root.job = job;
            return;
        }
        let Some(child) = self.children.get_mut(&pid) else {
            return;
        };
        child.job = job;
        if let Some(origin) = origin {
            self.job_changes.push(JobChange {
                parent: child.parent,
                origin,
            });
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Selector {
    Any,
    Pid(i32),
    Group(i32),
}

impl Selector {
    fn contains(self, pid: i32, identity: Identity) -> bool {
        match self {
            Self::Any => true,
            Self::Pid(wanted) => wanted == pid,
            Self::Group(wanted) => wanted == identity.group,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct WaitFor {
    pub(crate) exited: bool,
    pub(crate) stopped: bool,
    pub(crate) continued: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct Report {
    pub(crate) status: i32,
    pub(crate) code: i32,
    pub(crate) value: i32,
    pub(crate) usage: Usage,
}

impl Member {
    pub(super) fn root(proc: &Proc) -> Self {
        Self {
            registry: Arc::new(Mutex::new(Registry {
                next_pid: ROOT_PID + 1,
                group_sequence: 0,
                root: ProcessEntry::new(proc, ROOT_IDENTITY, ProcessExecutable::from_proc(proc)),
                children: BTreeMap::new(),
                pending_signals: Vec::new(),
                mach_wakes: Vec::new(),
                file_changes: Vec::new(),
                mapped_files: BTreeMap::new(),
                vnode_wakes: BTreeMap::new(),
                job_changes: Vec::new(),
                workspace_locks: Locks::default(),
                shared_memory: shm::Namespace::default(),
                semaphores: sem::Namespace::default(),
                message_queues: Arc::default(),
                sysv_segments: Arc::default(),
                sysv_semaphores: Arc::default(),
                bootstrap: Default::default(),
            })),
            pid: ROOT_PID,
            initial: ROOT_IDENTITY,
            stopped: false,
        }
    }

    pub(in crate::user::darwin) fn workspace_locks<T>(&self, f: impl FnOnce(&mut Locks) -> T) -> T {
        f(&mut self.registry.lock().unwrap().workspace_locks)
    }

    pub(in crate::user::darwin) fn shared_memory<T>(
        &self,
        f: impl FnOnce(&mut shm::Namespace) -> T,
    ) -> T {
        f(&mut self.registry.lock().unwrap().shared_memory)
    }

    pub(in crate::user::darwin) fn semaphores<T>(
        &self,
        f: impl FnOnce(&mut sem::Namespace) -> T,
    ) -> T {
        f(&mut self.registry.lock().unwrap().semaphores)
    }

    pub(in crate::user::darwin) fn message_queues(&self) -> Arc<Mutex<msg::Namespace>> {
        Arc::clone(&self.registry.lock().unwrap().message_queues)
    }

    pub(in crate::user::darwin) fn sysv_segments(&self) -> Arc<Mutex<sysv_shm::Namespace>> {
        Arc::clone(&self.registry.lock().unwrap().sysv_segments)
    }

    pub(in crate::user::darwin) fn sysv_semaphores(&self) -> Arc<Mutex<sysv_sem::Namespace>> {
        Arc::clone(&self.registry.lock().unwrap().sysv_semaphores)
    }

    pub(in crate::user::darwin) fn bootstrap<T>(
        &self,
        f: impl FnOnce(&mut crate::user::darwin::syscall::mach::bootstrap::Namespace) -> T,
    ) -> T {
        f(&mut self.registry.lock().unwrap().bootstrap)
    }

    pub(crate) fn prepare_child(
        &self,
        arena_bytes: u64,
        process_limit: u64,
        group: Option<i32>,
        setsid: bool,
    ) -> Result<(i32, Self), Errno> {
        let mut registry = self.registry.lock().unwrap();
        let live = registry
            .children
            .values()
            .filter(|c| c.report.is_none())
            .count() as u64;
        if registry.children.len() >= MAX_CHILDREN
            || live + 1 >= process_limit
            || (live + 1).saturating_mul(arena_bytes) > CHILD_ARENA_BUDGET.max(arena_bytes)
        {
            return Err(Errno::EAGAIN);
        }
        let pid = registry.next_pid;
        let mut identity = registry.identity(self.pid)?;
        if let Some(group) = group {
            if group < 0 {
                return Err(Errno::EINVAL);
            }
            identity.group = if group == 0 { pid } else { group };
            if identity.group != pid
                && registry.group_session(identity.group) != Some(identity.session)
            {
                return Err(Errno::EPERM);
            }
        }
        if setsid {
            if identity.group == pid {
                return Err(Errno::EPERM);
            }
            identity = Identity {
                group: pid,
                session: pid,
            };
        }
        registry.next_pid = pid.checked_add(1).ok_or(Errno::EAGAIN)?;
        Ok((
            pid,
            Self {
                registry: Arc::clone(&self.registry),
                pid,
                initial: identity,
                stopped: false,
            },
        ))
    }

    pub(super) fn publish(&self, proc: &Proc) {
        let executable = if proc.execed {
            ProcessExecutable::from_proc(proc)
        } else {
            // Fork inherits the loaded vnode even if its original path disappeared.
            self.process_executable(proc.ppid).ok().map(|mut image| {
                image.version = proc.audit[7];
                image
            })
        };
        let mut entry = ProcessEntry::new(proc, self.initial, executable);
        let mut registry = self.registry.lock().unwrap();
        entry.nice = match proc.ppid {
            1 => 0, // A bootstrap service has no emulated parent to inherit from.
            ROOT_PID => registry.root.nice,
            pid => registry.live_child(pid).expect("live parent").nice,
        };
        entry.group_joined = registry.record_group_join();
        let previous = registry.children.insert(self.pid, entry);
        debug_assert!(previous.is_none());
    }

    pub(crate) fn process_arguments(&self, pid: i32) -> Option<ProcessArguments> {
        let registry = self.registry.lock().unwrap();
        let entry = if pid == ROOT_PID {
            &registry.root
        } else {
            registry.children.get(&pid)?
        };
        entry.report.is_none().then(|| entry.arguments.clone())
    }

    pub(crate) fn process_executable(&self, pid: i32) -> Result<ProcessExecutable, Errno> {
        let registry = self.registry.lock().unwrap();
        let entry = if pid == ROOT_PID {
            &registry.root
        } else {
            registry.live_child(pid)?
        };
        entry.executable.clone().ok_or(Errno::ESRCH)
    }

    /// XNU walks live processes first and visits unreaped zombies last.
    pub(crate) fn process_table(&self, caller: &Proc) -> Vec<ProcessRecord> {
        let registry = self.registry.lock().unwrap();
        let entries = registry
            .children
            .iter()
            .rev()
            .map(|(&pid, entry)| (pid, entry))
            .chain(std::iter::once((ROOT_PID, &registry.root)));
        entries
            .clone()
            .filter(|(_, entry)| entry.report.is_none())
            .chain(entries.filter(|(_, entry)| entry.report.is_some()))
            .map(|(pid, entry)| entry.observe(pid, caller))
            .collect()
    }

    pub(crate) fn report(
        &self,
        parent: i32,
        selector: Selector,
        wanted: WaitFor,
    ) -> Result<Option<(i32, Report)>, Errno> {
        let registry = self.registry.lock().unwrap();
        let mut found = false;
        for (&pid, child) in registry.children.iter().rev() {
            if child.parent != parent || !selector.contains(pid, child.identity) {
                continue;
            }
            found = true;
            let report = match child.report {
                Some(report) => wanted.exited.then_some(report),
                None => child.job.report(wanted),
            };
            if let Some(report) = report {
                return Ok(Some((pid, report)));
            }
        }
        if found { Ok(None) } else { Err(Errno::ECHILD) }
    }

    pub(crate) fn consume_job(&self, pid: i32, report: Report) {
        let mut registry = self.registry.lock().unwrap();
        let child = registry.children.get_mut(&pid).expect("reported child");
        match (&mut child.job, report.code) {
            (Job::Stopped { waited, .. }, code::CLD_STOPPED) => *waited = true,
            (Job::Continued, code::CLD_CONTINUED) => child.job = Job::Running,
            _ => unreachable!("wait report no longer belongs to the child"),
        }
    }

    /// Returns whether any children remain after reaping.
    pub(crate) fn reap(&self, parent: i32, pid: i32) -> bool {
        let mut registry = self.registry.lock().unwrap();
        debug_assert_eq!(registry.children.get(&pid).map(|c| c.parent), Some(parent));
        registry.children.remove(&pid);
        registry.children.values().any(|c| c.parent == parent)
    }

    pub(crate) fn identity(&self, pid: i32) -> Result<Identity, Errno> {
        let pid = if pid == 0 { self.pid } else { pid };
        self.registry.lock().unwrap().identity(pid)
    }

    /// Resolve a closed kill target and enqueue other guest recipients. The
    /// issuing syscall delivers to its own process with its current thread.
    pub(crate) fn send_signal(
        &self,
        pid: i32,
        sig: signal::Signal,
        origin: signal::Origin,
    ) -> Result<bool, Errno> {
        // Keep the closed profile's self-only broadcast and permit the
        // synthetic self PID used by standalone dispatcher tests.
        if pid == -1 || pid == origin.pid {
            return Ok(true);
        }
        let mut registry = self.registry.lock().unwrap();
        let selector = match pid {
            0 => Selector::Group(registry.identity(self.pid)?.group),
            1.. => Selector::Pid(pid),
            _ => Selector::Group(pid.checked_neg().ok_or(Errno::EPERM)?),
        };
        let subjects = std::iter::once((ROOT_PID, ROOT_IDENTITY, true)).chain(
            registry
                .children
                .iter()
                .map(|(&pid, child)| (pid, child.identity, child.report.is_none())),
        );
        let mut matched = false;
        let mut local = false;
        let mut deliveries = Vec::new();
        for (pid, identity, live) in subjects {
            // An unreaped zombie still exists for a positive PID query.
            if !selector.contains(pid, identity) || !live && !matches!(selector, Selector::Pid(_)) {
                continue;
            }
            matched = true;
            local |= pid == self.pid;
            if sig != 0 && live && pid != self.pid {
                deliveries.push(Delivery {
                    pid,
                    signal: sig,
                    origin,
                });
            }
        }
        if !matched {
            return Err(Errno::EPERM);
        }
        registry.pending_signals.extend(deliveries);
        Ok(local)
    }

    pub(crate) fn job_stopped(&self) -> bool {
        self.stopped
    }

    pub(crate) fn stop_job(&mut self, uid: u32, sig: signal::Signal) {
        if self.stopped {
            return;
        }
        let mut registry = self.registry.lock().unwrap();
        if sig != signal::SIGSTOP && !registry.has_job_control(self.pid).unwrap_or(false) {
            return;
        }
        self.stopped = true;
        let report = Report::job(sig, code::CLD_STOPPED);
        registry.record_job(
            self.pid,
            Job::Stopped {
                signal: sig,
                waited: false,
            },
            Some(report.origin(self.pid, uid)),
        );
    }

    pub(super) fn suspend_startup(&mut self) {
        self.stopped = true;
        // START_SUSPENDED reports a stop with status zero, without sending
        // SIGCHLD or waking a wait already blocked on a SETEXEC child.
        self.registry.lock().unwrap().record_job(
            self.pid,
            Job::Stopped {
                signal: 0,
                waited: false,
            },
            None,
        );
    }

    pub(crate) fn resume_job(&mut self, uid: u32, sig: signal::Signal) {
        if !std::mem::take(&mut self.stopped) {
            return;
        }
        let (state, origin) = if sig == signal::SIGCONT {
            let report = Report::job(sig, code::CLD_CONTINUED);
            (Job::Continued, Some(report.origin(self.pid, uid)))
        } else {
            (Job::Running, None)
        };
        self.registry
            .lock()
            .unwrap()
            .record_job(self.pid, state, origin);
    }

    pub(in crate::user::darwin) fn post_mach_wake(&self, event: PortWake) {
        let mut registry = self.registry.lock().unwrap();
        if self.pid != ROOT_PID || !registry.children.is_empty() {
            registry.mach_wakes.push((self.pid, event));
        }
    }

    pub(in crate::user::darwin) fn track_written_file(&self, entry: &Entry) -> WrittenFile {
        WrittenFile {
            registry: Arc::downgrade(&self.registry),
            entry: Some(entry.clone()),
        }
    }

    pub(in crate::user::darwin) fn track_mapped_file(&self, ino: u64) -> Arc<MappedFile> {
        self.registry
            .lock()
            .unwrap()
            .mapped_files
            .entry(ino)
            .or_default()
            .live += 1;
        Arc::new(MappedFile {
            registry: Arc::downgrade(&self.registry),
            ino,
        })
    }

    fn take_file_changes(&self) -> Vec<FileChange> {
        std::mem::take(&mut self.registry.lock().unwrap().file_changes)
    }

    fn take_mach_wakes(&self) -> Vec<(i32, PortWake)> {
        std::mem::take(&mut self.registry.lock().unwrap().mach_wakes)
    }

    pub(in crate::user::darwin) fn post_vnode_wake(&self, ino: u64, notes: u32) {
        let mut registry = self.registry.lock().unwrap();
        if self.pid != ROOT_PID || !registry.children.is_empty() {
            *registry.vnode_wakes.entry((self.pid, ino)).or_default() |= notes;
        }
    }

    fn take_vnode_wakes(&self) -> BTreeMap<(i32, u64), u32> {
        std::mem::take(&mut self.registry.lock().unwrap().vnode_wakes)
    }

    fn take_signals(&self) -> Vec<Delivery> {
        std::mem::take(&mut self.registry.lock().unwrap().pending_signals)
    }

    fn take_job_changes(&self) -> Vec<JobChange> {
        std::mem::take(&mut self.registry.lock().unwrap().job_changes)
    }

    pub(crate) fn setpgid(&self, pid: i32, group: i32) -> Result<(), Errno> {
        let mut registry = self.registry.lock().unwrap();
        let caller_session = registry.identity(self.pid)?.session;
        let pid = if pid == 0 { self.pid } else { pid };
        let target = registry.identity(pid)?;
        if pid != self.pid {
            if !registry.descends_from(pid, self.pid) {
                return Err(Errno::ESRCH);
            }
            if target.session != caller_session {
                return Err(Errno::EPERM);
            }
            if registry.live_child(pid)?.execed {
                return Err(Errno::EACCES);
            }
        }
        if target.session == pid {
            return Err(Errno::EPERM);
        }
        if group < 0 {
            return Err(Errno::EINVAL);
        }
        let group = if group == 0 { pid } else { group };
        if group != pid && registry.group_session(group) != Some(caller_session) {
            return Err(Errno::EPERM);
        }
        if group != target.group {
            let joined = registry.record_group_join();
            let entry = registry.children.get_mut(&pid).expect("live child");
            entry.identity.group = group;
            entry.group_joined = joined;
        }
        Ok(())
    }

    pub(crate) fn setsid(&self) -> Result<i32, Errno> {
        let mut registry = self.registry.lock().unwrap();
        if registry.group_session(self.pid).is_some() {
            return Err(Errno::EPERM);
        }
        let joined = registry.record_group_join();
        let entry = registry.children.get_mut(&self.pid).expect("live child");
        entry.identity = Identity {
            group: self.pid,
            session: self.pid,
        };
        entry.group_joined = joined;
        Ok(self.pid)
    }

    pub(super) fn mark_execed(&self, proc: &Proc) {
        let executable = ProcessExecutable::from_proc(proc);
        let mut registry = self.registry.lock().unwrap();
        let entry = if self.pid == ROOT_PID {
            &mut registry.root
        } else {
            registry.children.get_mut(&self.pid).expect("live child")
        };
        entry.execed = true;
        entry.image = ProcessImage::from_proc(proc);
        entry.arguments = ProcessArguments::published(proc);
        entry.executable = executable;
    }

    fn exit(&self, pid: i32, report: Option<Report>) {
        let mut registry = self.registry.lock().unwrap();
        registry.workspace_locks.exit(pid);
        if let Some(report) = report {
            let child = registry.children.get_mut(&pid).expect("live child");
            child.report = Some(report);
            child.executable = None;
        } else {
            registry.children.remove(&pid);
        }
        // Process 1 has no guest task in this session. It reaps orphans.
        registry.children.retain(|_, child| {
            if child.parent != pid {
                return true;
            }
            child.parent = 1;
            child.report.is_none()
        });
    }
}

impl Report {
    fn job(signal: signal::Signal, code: i32) -> Self {
        Self {
            status: (signal << 8) | 0x7f,
            code,
            value: signal,
            usage: Usage::default(),
        }
    }

    pub(crate) fn is_exit(self) -> bool {
        matches!(
            self.code,
            code::CLD_EXITED | code::CLD_KILLED | code::CLD_DUMPED
        )
    }

    fn origin(self, pid: i32, uid: u32) -> signal::Origin {
        signal::Origin {
            pid,
            uid,
            status: self.status,
            code: self.code,
        }
    }

    fn exit(proc: &Proc, status: ExitStatus) -> Self {
        let (status, code, value) = match status {
            ExitStatus::Exited(value) => ((value & 0xff) << 8, code::CLD_EXITED, value),
            ExitStatus::Signaled { signo, core, .. } => (
                signo | if core { 0x80 } else { 0 },
                if core {
                    code::CLD_DUMPED
                } else {
                    code::CLD_KILLED
                },
                signo,
            ),
            ExitStatus::Internal(_) => unreachable!("internal failure stops the session"),
        };
        let mut usage = proc.own_usage(None);
        usage.add(proc.child_usage);
        Self {
            status,
            code,
            value,
            usage,
        }
    }
}

#[derive(Default)]
pub(super) struct Scheduler {
    active: BTreeMap<i32, DarwinProcess>,
    last: i32,
    blocked: usize,
}

impl Scheduler {
    pub(super) fn drive(
        &mut self,
        root: &mut DarwinProcess,
        turns: Option<u64>,
        cancelled: Option<&AtomicBool>,
    ) -> RunStatus {
        for _ in 0..turns.unwrap_or(u64::MAX) {
            if let Some(status) = &root.terminal {
                return RunStatus::Complete(status.clone());
            }
            if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return RunStatus::Cancelled;
            }
            let next = self
                .active
                .range((self.last + 1)..)
                .next()
                .map(|(&pid, _)| pid);
            let pid = next.unwrap_or(root.proc.pid);
            let process = if pid == root.proc.pid {
                &mut *root
            } else {
                self.active.get_mut(&pid).expect("selected process")
            };
            if self.last != pid
                && let Some(thread) = process.proc.threads.get_mut(&process.last)
            {
                super::clear_exclusive_on_switch(0, thread.tid, &mut thread.cpu);
            }
            self.last = pid;
            let outcome = process.drive(Some(1), cancelled);
            let spawned = std::mem::take(&mut process.proc.spawned);
            let deliveries = process
                .proc
                .family
                .as_ref()
                .expect("closed process")
                .take_signals();
            for child in spawned {
                self.active
                    .insert(child.pid, DarwinProcess::from_proc(child));
            }
            for delivery in deliveries {
                let target = if delivery.pid == ROOT_PID {
                    &mut *root
                } else {
                    self.active
                        .get_mut(&delivery.pid)
                        .expect("live signal target")
                };
                signal::psignal(&mut target.proc, None, delivery.signal, delivery.origin);
            }
            let changes = root
                .proc
                .family
                .as_ref()
                .expect("closed root")
                .take_job_changes();
            for change in changes {
                let parent = if change.parent == root.proc.pid {
                    Some(&mut *root)
                } else {
                    self.active.get_mut(&change.parent)
                };
                if let Some(parent) = parent {
                    self.blocked = 0;
                    parent.proc.post(wait::WaitKey::Child);
                    if change.origin.code == code::CLD_STOPPED && !parent.proc.sigacts.nocldstop {
                        parent.proc.sigacts.origin = change.origin;
                        signal::psignal(&mut parent.proc, None, signal::SIGCHLD, change.origin);
                    }
                }
            }
            match outcome {
                RunStatus::Complete(status) if pid == root.proc.pid => {
                    self.active.clear();
                    return RunStatus::Complete(status);
                }
                RunStatus::Complete(ExitStatus::Internal(error)) => {
                    let status = ExitStatus::Internal(format!("Darwin child {pid}: {error}"));
                    root.proc.exit_with(status.clone());
                    root.terminal = Some(status.clone());
                    self.active.clear();
                    return RunStatus::Complete(status);
                }
                RunStatus::Complete(status) => {
                    self.finish(root, pid, status);
                    self.blocked = 0;
                }
                RunStatus::Cancelled => return RunStatus::Cancelled,
                RunStatus::BudgetExhausted => self.blocked = 0,
                RunStatus::Blocked => self.blocked += 1,
            }
            let file_changes = root
                .proc
                .family
                .as_ref()
                .expect("closed root")
                .take_file_changes();
            // A child may release descriptions and mappings during finish().
            // Use the process that just ran as the event's origin.
            for change in file_changes {
                match change {
                    FileChange::Written(entry) => fsevents::written(&mut root.proc, pid, &entry),
                    FileChange::Unmapped(entry) => fsevents::unmapped(&mut root.proc, pid, &entry),
                }
            }
            let family = root.proc.family.as_ref().expect("closed root");
            let mach_wakes = family.take_mach_wakes();
            let vnode_wakes = family.take_vnode_wakes();
            let ready = family.workspace_locks(Locks::take_wakes);
            for (origin, event) in mach_wakes {
                for target in std::iter::once(&mut *root).chain(self.active.values_mut()) {
                    if target.proc.pid != origin && event.deliver(&mut target.proc, true) {
                        self.blocked = 0;
                    }
                }
            }
            for ((origin, ino), notes) in vnode_wakes {
                for target in std::iter::once(&mut *root).chain(self.active.values_mut()) {
                    if target.proc.pid != origin && deliver_vnode(&mut target.proc, ino, notes) {
                        self.blocked = 0;
                    }
                }
            }
            for (pid, ino) in ready {
                let target = if pid == root.proc.pid {
                    Some(&mut *root)
                } else {
                    self.active.get_mut(&pid)
                };
                if let Some(target) = target {
                    self.blocked = 0;
                    target.proc.post(wait::WaitKey::WorkspaceLock(ino));
                }
            }
            if self.blocked == self.active.len() + 1 {
                self.blocked = 0;
                if turns.is_some() {
                    return RunStatus::Blocked;
                }
                // The closed profile supplies no host wake descriptors.
                let deadline = std::iter::once(&*root)
                    .chain(self.active.values())
                    .filter_map(|process| process.idle_deadline())
                    .min();
                if deadline.is_none() {
                    root.proc.exit_with(ExitStatus::Internal(
                        "deadlock: every guest process is waiting".into(),
                    ));
                } else {
                    wait::sleep(&[], deadline);
                }
            }
        }
        RunStatus::BudgetExhausted
    }

    fn finish(&mut self, root: &mut DarwinProcess, pid: i32, status: ExitStatus) {
        let process = self.active.remove(&pid).expect("finished child");
        let parent = process.proc.ppid;
        let member = process.proc.family.as_ref().expect("closed child");
        let report = Report::exit(&process.proc, status);
        for child in self.active.values_mut().filter(|c| c.proc.ppid == pid) {
            child.proc.ppid = 1;
        }
        let parent = if parent == root.proc.pid {
            Some(root)
        } else {
            self.active.get_mut(&parent)
        };
        member.exit(
            pid,
            parent
                .as_ref()
                .filter(|p| !p.proc.sigacts.nocldwait)
                .map(|_| report),
        );
        if let Some(parent) = parent {
            parent.proc.post(wait::WaitKey::Child);
            if !parent.proc.sigacts.nocldwait {
                let origin = report.origin(pid, process.proc.creds.0);
                signal::psignal(&mut parent.proc, None, signal::SIGCHLD, origin);
            }
        }
    }
}
