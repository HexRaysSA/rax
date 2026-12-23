//! Synthesized `/proc` and `/sys` entries describing the emulated process.
//!
//! The host's `/proc` describes the emulator (on Linux) or does not exist
//! (on macOS), so every entry a guest reads about itself is generated from
//! the personality's state: `/proc/self` and `/proc/<pid>` for the guest's
//! process (as its leader thread shows it), `/proc/self/task/<tid>`,
//! `/proc/thread-self`, and `/proc/<tid>` for each thread, and the handful
//! of system-wide files C libraries and language runtimes consult. Formats
//! follow `fs/proc/task_mmu.c`, `fs/proc/array.c`, and `fs/proc/base.c`.

use std::fmt::Write as _;
use std::sync::Arc;

use super::abi::LinuxAbi;
use super::filesystem::fd::{DirEntry, FileObject, OpenFile, dt};
use super::process::{ProcState, Thread};
use rax_user_core::mm::{Backing, Perms};

mod ids;
pub use ids::ThreadIds;

/// A synthesized entry.
#[derive(Clone, Debug)]
pub enum ProcEntry {
    /// A regular file with this content.
    File(Vec<u8>),
    /// A mount table of the closed guest filesystem.
    MountTable(MountTable),
    /// A System V IPC namespace sequence file.
    Sysvipc(super::ipc::SysvipcFile),
    /// A thread's `comm` file: its name and a newline, writable by the
    /// process's threads (`comm_write`).
    Comm {
        /// The thread.
        tid: i32,
        /// Current content.
        text: Vec<u8>,
    },
    /// A symbolic link with this target.
    Link(String),
    /// A magic link to the executable dentry held by the current image.
    WorkspaceExecutable {
        file: rax_user_core::supplied_fs::Entry,
        target: String,
    },
    /// A magic link to an open workspace file, a console, or a guest pipe.
    Descriptor {
        file: Arc<OpenFile>,
        target: Arc<[u8]>,
    },
    /// A synthesized directory.
    Dir(Directory),
    /// Read-only file served by another emulated process to its tracer.
    TraceeFile { tid: i32, name: String },
}

/// The two views exported by Linux for a task's mount namespace.
#[derive(Clone, Copy, Debug)]
pub enum MountTable {
    Mountinfo,
    Mounts,
}

impl MountTable {
    pub(super) fn from_name(name: &str) -> Option<Self> {
        match name {
            "mountinfo" => Some(Self::Mountinfo),
            "mounts" => Some(Self::Mounts),
            _ => None,
        }
    }
}

pub(super) const MOUNTS_LINK: &str = "/proc/mounts";

/// Contents of a synthesized directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Directory {
    /// Entries resolved during lookup.
    Snapshot(Vec<DirEntry>),
    /// Entries derived from the owning task's descriptor table on each read.
    Descriptors(DescriptorDirectory),
}

/// Identifies the task and entry type of a descriptor directory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorDirectory {
    pub(super) tid: i32,
    kind: DescriptorKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DescriptorKind {
    Link,
    Info,
}

impl DescriptorDirectory {
    pub(super) fn entry(self, offset: u64) -> DirEntry {
        let (ino, dtype, name) = match offset {
            0 => (PROC_INO, dt::DT_DIR, b".".to_vec()),
            1 => (PROC_INO, dt::DT_DIR, b"..".to_vec()),
            _ => {
                let (base, dtype) = match self.kind {
                    DescriptorKind::Link => (PROC_INO + 0x1000, dt::DT_LNK),
                    DescriptorKind::Info => (PROC_INO + 0x2000, dt::DT_REG),
                };
                let fd = offset - 2;
                (base + fd, dtype, fd.to_string().into_bytes())
            }
        };
        DirEntry { ino, dtype, name }
    }
}

/// Well-known inode numbers for synthesized entries (stable, nonzero).
pub(super) const PROC_INO: u64 = 0x5241_5800;
pub(super) const PROC_DEV_MINOR: u32 = 0x16;
const SYSVIPC_INO: u64 = PROC_INO + 0x3000;
const SYSVIPC_FILES: [&str; 3] = ["msg", "sem", "shm"];

pub(super) fn sysvipc_inode(path: &str) -> Option<u64> {
    let path = path.trim_end_matches('/');
    if path == "/proc/sysvipc" {
        return Some(SYSVIPC_INO);
    }
    let name = path.strip_prefix("/proc/sysvipc/")?;
    let index = SYSVIPC_FILES.iter().position(|file| *file == name)?;
    Some(SYSVIPC_INO + 1 + index as u64)
}

fn dir(names: &[&str]) -> ProcEntry {
    directory(PROC_INO, names)
}

fn directory(ino: u64, names: &[&str]) -> ProcEntry {
    directory_with_links(ino, names, &["exe", "cwd", "root"])
}

fn directory_with_links(ino: u64, names: &[&str], links: &[&str]) -> ProcEntry {
    let mut v = vec![
        DirEntry {
            ino,
            dtype: dt::DT_DIR,
            name: b".".to_vec(),
        },
        DirEntry {
            ino: PROC_INO,
            dtype: dt::DT_DIR,
            name: b"..".to_vec(),
        },
    ];
    use super::filesystem::fd::dt::{DT_DIR, DT_LNK, DT_REG};
    for (i, n) in names.iter().enumerate() {
        let dtype = match *n {
            "fd" | "fdinfo" | "task" | "self" | "thread-self" | "sysvipc" => DT_DIR,
            _ if links.contains(n) => DT_LNK,
            _ => DT_REG,
        };
        v.push(DirEntry {
            ino: if *n == "sysvipc" {
                SYSVIPC_INO
            } else {
                ino + 1 + i as u64
            },
            dtype,
            name: n.as_bytes().to_vec(),
        });
    }
    ProcEntry::Dir(Directory::Snapshot(v))
}

/// `/proc/self/maps`.
pub fn maps(p: &ProcState) -> Vec<u8> {
    let mut out = String::new();
    for v in p.space.vma_snapshot() {
        let mut id = v.backing.identity();
        // A System V segment's inode number is its identifier.
        if let Backing::Shared { object, .. } = &v.backing
            && let Some(shmid) = object.sysv_id()
        {
            id.ino = shmid as u64;
        }
        let offset = v.backing.offset();
        let (major, minor) = match &v.backing {
            // Anonymous shared memory is a shmem inode (device 0:1).
            Backing::Shared { object, .. } if object.is_anonymous() => (0, 1),
            _ => (((id.dev >> 8) & 0xfff) as u32, (id.dev & 0xff) as u32),
        };
        let mut line = format!(
            "{:08x}-{:08x} {}{}{}{} {:08x} {:02x}:{:02x} {} ",
            v.start,
            v.end,
            if super::syscall::mem::vm_read(&v) {
                'r'
            } else {
                '-'
            },
            if v.perms.contains(Perms::WRITE) {
                'w'
            } else {
                '-'
            },
            if v.perms.contains(Perms::EXEC) {
                'x'
            } else {
                '-'
            },
            if v.shared { 's' } else { 'p' },
            offset,
            major,
            minor,
            id.ino,
        );
        let name = v.name.as_deref();
        if let Some(name) = name {
            // seq_pad() pads the prefix to 72 columns, then a space.
            while line.len() < 72 {
                line.push(' ');
            }
            line.push(' ');
            line.push_str(name);
        }
        line.push('\n');
        out.push_str(&line);
    }
    out.into_bytes()
}

/// `/proc/self/auxv`: the saved vector as native-endian words.
pub fn auxv(p: &ProcState) -> Vec<u8> {
    p.auxv
        .iter()
        .flat_map(|&(k, v)| k.to_le_bytes().into_iter().chain(v.to_le_bytes()))
        .collect()
}

/// A thread's scheduler state letter (`task_state_array`): sleeping in a
/// system call, or runnable.
fn state(t: &Thread) -> (&'static str, &'static str) {
    if super::ptrace::tracee::parked(t) {
        ("t", "t (tracing stop)")
    } else if t.blocked.is_some() {
        ("S", "S (sleeping)")
    } else {
        ("R", "R (running)")
    }
}

/// `/proc/<pid>/stat` (`do_task_stat`), 52 fields, for thread `t` of a
/// process with `threads` threads.
pub fn stat(p: &ProcState, t: &Thread, threads: usize) -> Vec<u8> {
    stat_entry(p, t, threads, false)
}

fn stat_entry(p: &ProcState, t: &Thread, threads: usize, group: bool) -> Vec<u8> {
    use super::process::usage::MICROS_PER_USER_TICK;
    let closed = !p.config.host_services;
    let group = closed && group;
    let (pid, comm, cpu) = if group {
        (p.pid, &p.comm, p.cpu_usage)
    } else {
        (t.tid, &t.comm, t.cpu_usage)
    };
    let comm = String::from_utf8_lossy(comm);
    let (user, system) = if closed { cpu.micros() } else { (0, 0) };
    let (child_user, child_system, _) = if closed { p.children.reaped } else { (0, 0, 0) };
    let mm = p.mm();
    let st = &mm.stack;
    let prog = &mm.program;
    let vsize: u64 = p.space.vma_snapshot().iter().map(|v| v.end - v.start).sum();
    let rss = p.space.resident_pages();
    let (priority, nice, rt_priority, policy) = {
        let sched = t.sched.lock().unwrap();
        (
            sched.task_prio(),
            sched.nice(),
            sched.rt_priority,
            sched.policy,
        )
    };
    let fields: Vec<String> = vec![
        pid.to_string(),
        format!("({comm})"),
        state(t).0.into(),
        p.ppid.to_string(),
        p.pid.to_string(), // pgrp
        p.pid.to_string(), // session
        "0".into(),        // tty_nr
        "-1".into(),       // tpgid
        "4194304".into(),  // flags (PF_RANDOMIZE clear)
        "0".into(),
        "0".into(),
        "0".into(),
        "0".into(), // min/maj faults
        (user / MICROS_PER_USER_TICK).to_string(),
        (system / MICROS_PER_USER_TICK).to_string(),
        (child_user / MICROS_PER_USER_TICK).to_string(),
        (child_system / MICROS_PER_USER_TICK).to_string(),
        priority.to_string(),
        nice.to_string(),    // priority nice
        threads.to_string(), // num_threads
        "0".into(),          // itrealvalue
        "0".into(),          // starttime
        vsize.to_string(),
        rss.to_string(),
        u64::MAX.to_string(), // rsslim
        prog.start_code.to_string(),
        prog.end_code.to_string(),
        st.stack_bottom.max(st.sp & !0xFFF).to_string(), // startstack
        t.cpu.sp().to_string(),
        t.cpu.pc().to_string(),
        "0".into(),
        "0".into(),
        "0".into(),
        "0".into(), // signal blocked sigignore sigcatch
        "0".into(), // wchan
        "0".into(),
        "0".into(),
        "17".into(), // exit_signal
        "0".into(),  // processor
        rt_priority.to_string(),
        policy.to_string(), // rt_priority policy
        "0".into(),         // delayacct
        "0".into(),
        "0".into(), // guest times
        prog.start_data.to_string(),
        prog.end_data.to_string(),
        mm.start_brk.to_string(),
        st.arg_start.to_string(),
        st.arg_end.to_string(),
        st.env_start.to_string(),
        st.env_end.to_string(),
        "0".into(), // exit_code
    ];
    let mut s = fields.join(" ");
    s.push('\n');
    s.into_bytes()
}

/// The path of an open file (`d_path`), as `/proc/<pid>/fd/<fd>` links to
/// it.
pub fn file_path(p: &ProcState, f: &super::filesystem::fd::OpenFile) -> String {
    match (&f.host_path, &f.object) {
        (Some(h), _) => p.vfs.guest_path_of(h),
        (None, super::filesystem::fd::FileObject::Mqueue(q)) => super::syscall::mqueue::link(q),
        (None, FileObject::Supplied(entry)) => {
            let path = if let Some(file) = entry.workspace_file() {
                file.proc_path().map(Some)
            } else {
                entry.workspace_path()
            };
            path.ok().flatten().unwrap_or_else(|| f.path.clone())
        }
        (None, _) => f.path.clone(),
    }
}

/// `/proc/<pid>/status` (the fields programs commonly parse) for thread
/// `t` of a process with `threads` threads.
pub fn status(p: &ProcState, t: &Thread, threads: usize) -> Vec<u8> {
    let comm = String::from_utf8_lossy(&t.comm);
    let (uid, euid, gid, egid) = p.creds;
    let vsize: u64 = p.space.vma_snapshot().iter().map(|v| v.end - v.start).sum();
    let rss_kb = p.space.resident_pages() * 4;
    let mut s = String::new();
    let _ = writeln!(s, "Name:\t{comm}");
    let _ = writeln!(s, "Umask:\t{:04o}", p.file_creation_mask());
    let _ = writeln!(s, "State:\t{}", state(t).1);
    let _ = writeln!(s, "Tgid:\t{}", p.pid);
    let _ = writeln!(s, "Ngid:\t0");
    let _ = writeln!(s, "Pid:\t{}", t.tid);
    let _ = writeln!(s, "PPid:\t{}", p.ppid);
    let _ = writeln!(s, "TracerPid:\t{}", super::ptrace::tracee::tracer_pid(t));
    let _ = writeln!(s, "Uid:\t{uid}\t{euid}\t{euid}\t{euid}");
    let _ = writeln!(s, "Gid:\t{gid}\t{egid}\t{egid}\t{egid}");
    let _ = writeln!(s, "FDSize:\t64");
    // task_state: the groups, then a space the kernel keeps for
    // compatibility.
    let groups: Vec<String> = p.groups.iter().map(|g| g.to_string()).collect();
    let _ = writeln!(s, "Groups:\t{} ", groups.join(" "));
    let _ = writeln!(s, "VmPeak:\t{:8} kB", vsize / 1024);
    let _ = writeln!(s, "VmSize:\t{:8} kB", vsize / 1024);
    let locked_kb = super::syscall::mlock::locked_pages(p) * 4;
    let _ = writeln!(s, "VmLck:\t{locked_kb:8} kB");
    let pinned_kb = p.mm().pinned_vm.load(std::sync::atomic::Ordering::Relaxed) * 4;
    let _ = writeln!(s, "VmPin:\t{pinned_kb:8} kB");
    let _ = writeln!(s, "VmRSS:\t{:8} kB", rss_kb);
    let _ = writeln!(s, "Threads:\t{threads}");
    // task_sig: queued records against RLIMIT_SIGPENDING, then the pending,
    // blocked, ignored, and caught sets.
    let queued = t.pending.queued() + p.shared_pending.queued();
    let _ = writeln!(s, "SigQ:\t{queued}/{}", p.rlimits[11].0);
    let (mut ignored, mut caught) = (0u64, 0u64);
    for (i, a) in p.signal_actions_snapshot().iter().enumerate() {
        match a.handler {
            super::signal::SIG_DFL => {}
            super::signal::SIG_IGN => ignored |= 1 << i,
            _ => caught |= 1 << i,
        }
    }
    let _ = writeln!(s, "SigPnd:\t{:016x}", t.pending.set());
    let _ = writeln!(s, "ShdPnd:\t{:016x}", p.shared_pending.set());
    let _ = writeln!(s, "SigBlk:\t{:016x}", t.sigmask);
    let _ = writeln!(s, "SigIgn:\t{ignored:016x}");
    let _ = writeln!(s, "SigCgt:\t{caught:016x}");
    // task_seccomp.
    let _ = writeln!(s, "NoNewPrivs:\t{}", u8::from(t.no_new_privs));
    let _ = writeln!(s, "Seccomp:\t{}", t.seccomp.mode);
    let _ = writeln!(s, "Seccomp_filters:\t{}", t.seccomp.count());
    let ncpus = p
        .virtual_cpus
        .clamp(1, rax_user_core::sched::MAX_VIRTUAL_CPUS);
    let cpu_mask: u64 = if ncpus >= 64 {
        u64::MAX
    } else {
        (1u64 << ncpus) - 1
    };
    if ncpus > 32 {
        let _ = writeln!(
            s,
            "Cpus_allowed:\t{:x},{:08x}",
            cpu_mask >> 32,
            cpu_mask as u32
        );
    } else {
        let _ = writeln!(s, "Cpus_allowed:\t{cpu_mask:x}");
    }
    if ncpus <= 1 {
        let _ = writeln!(s, "Cpus_allowed_list:\t0");
    } else {
        let _ = writeln!(s, "Cpus_allowed_list:\t0-{}", ncpus - 1);
    }
    s.into_bytes()
}

/// A `/proc/sys/fs/inotify` limit: the emulated backend's, or the host's
/// when the instances are the host's.
fn inotify_limit(p: &ProcState, path: &str) -> Vec<u8> {
    use super::fsnotify::{MAX_USER_INSTANCES, MAX_USER_WATCHES, queue};
    let name = path.rsplit('/').next().unwrap_or("");
    #[cfg(unix)]
    if p.config.host_services
        && p.fsnotify.is_none()
        && let Ok(v) = std::fs::read(format!("/proc/sys/fs/inotify/{name}"))
    {
        return v;
    }
    let v = match name {
        "max_user_instances" => MAX_USER_INSTANCES as u64,
        "max_user_watches" => MAX_USER_WATCHES as u64,
        _ => queue::MAX_QUEUED,
    };
    format!("{v}\n").into_bytes()
}

/// `/proc/cpuinfo` for `ncpus` emulated CPUs (`1..=64`).
pub fn cpuinfo(abi: LinuxAbi) -> Vec<u8> {
    cpuinfo_for_cpus(abi, 1)
}

/// `/proc/cpuinfo` describing `ncpus` virtual CPUs.
pub fn cpuinfo_for_cpus(abi: LinuxAbi, ncpus: u32) -> Vec<u8> {
    use std::fmt::Write as _;
    let ncpus = ncpus.clamp(1, rax_user_core::sched::MAX_VIRTUAL_CPUS);
    let mut out = String::new();
    for cpu in 0..ncpus {
        match abi {
            LinuxAbi::X86_64 | LinuxAbi::I386 => {
                let _ = write!(
                    out,
                    "processor\t: {cpu}\n\
vendor_id\t: GenuineIntel\n\
cpu family\t: 6\n\
model\t\t: 15\n\
model name\t: RAX x86-64 user-mode CPU\n\
stepping\t: 1\n\
cpu MHz\t\t: 3000.000\n\
physical id\t: 0\n\
siblings\t: {ncpus}\n\
core id\t\t: {cpu}\n\
cpu cores\t: {ncpus}\n\
fpu\t\t: yes\n\
flags\t\t: fpu de pse tsc msr pae cx8 apic sep pge cmov clflush mmx fxsr sse sse2 \
syscall nx rdtscp lm pni pclmulqdq monitor ssse3 fma cx16 pcid sse4_1 sse4_2 movbe \
popcnt aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch fsgsbase bmi1 avx2 bmi2 \
erms invpcid avx512f avx512dq rdseed adx smap avx512ifma clflushopt clwb avx512cd \
sha_ni avx512bw avx512vl\n\
clflush size\t: 64\n\
address sizes\t: 48 bits physical, 48 bits virtual\n\n"
                );
            }
            // arm64's c_show: an ARM task sees the native format unless its
            // personality is PER_LINUX32.
            LinuxAbi::Aarch64 | LinuxAbi::Arm => {
                let _ = write!(
                    out,
                    "processor\t: {cpu}\n\
BogoMIPS\t: 125.00\n\
Features\t: fp asimd aes sha1 sha2 crc32 atomics cpuid\n\
CPU implementer\t: 0x41\n\
CPU architecture: 8\n\
CPU variant\t: 0x0\n\
CPU part\t: 0xd08\n\
CPU revision\t: 3\n\n"
                );
            }
            LinuxAbi::Riscv64 => {
                let _ = write!(
                    out,
                    "processor\t: {cpu}\n\
hart\t\t: {cpu}\n\
isa\t\t: rv64imafdcv\n\
mmu\t\t: sv48\n\
uarch\t\t: rax,user\n\n"
                );
            }
        }
    }
    out.into_bytes()
}

/// Looks up a synthesized path for thread `cur` of a process whose threads
/// are `threads` (in list order, `cur` among them). `guest` is absolute and
/// lexically joined. Returns `None` for paths the personality does not
/// synthesize.
pub fn lookup(p: &ProcState, cur: &Thread, threads: &[&Thread], guest: &str) -> Option<ProcEntry> {
    let path = guest.trim_end_matches('/');
    let find = |tid: i32| threads.iter().copied().find(|t| t.tid == tid);
    // The process directory shows the leader (the caller once the leader
    // has exited).
    let leader = find(p.pid).unwrap_or(cur);
    let under = |prefix: &str| -> Option<&str> {
        let rest = path.strip_prefix(prefix)?;
        (rest.is_empty() || rest.starts_with('/')).then(|| rest.trim_start_matches('/'))
    };
    if let Some(rest) = under("/proc/self") {
        return process_entry(p, leader, threads, rest);
    }
    if let Some(rest) = under("/proc/thread-self") {
        return thread_entry(p, cur, threads, rest, false);
    }
    if let Some(num) = path.strip_prefix("/proc/") {
        let (id, rest) = num.split_once('/').unwrap_or((num, ""));
        if let Ok(id) = id.parse::<i32>() {
            if id == p.pid {
                return process_entry(p, leader, threads, rest);
            }
            if rest == "exe" {
                if let Some(tracee) = p.tracees.get(id).filter(|t| t.stopped.is_some()) {
                    return tracee.exe_path.clone().map(ProcEntry::Link);
                }
            }
            if p.tracees.get(id).is_some()
                && matches!(
                    rest,
                    "maps" | "auxv" | "cmdline" | "environ" | "stat" | "status" | "comm"
                )
            {
                return Some(ProcEntry::TraceeFile {
                    tid: id,
                    name: rest.to_string(),
                });
            }
            if rest
                .strip_prefix("fd/")
                .is_some_and(|n| n.parse::<i32>().is_ok())
                && super::ptrace::link_to(p, id).is_some()
            {
                return Some(ProcEntry::TraceeFile {
                    tid: id,
                    name: rest.to_string(),
                });
            }
            // /proc/<tid> of another thread: not listed, but present.
            if let Some(t) = find(id) {
                return thread_entry(p, t, threads, rest, true);
            }
            return inflight_thread_entry(p, cur, threads, id, rest, true);
        }
    }
    match path {
        "/proc" => {
            let mut names = vec![
                "self",
                "thread-self",
                "cpuinfo",
                "meminfo",
                "uptime",
                "version",
            ];
            if p.ipc.ns.is_closed() {
                names.push("sysvipc");
            }
            if p.vfs.supplied().is_some() {
                names.push("mounts");
            }
            Some(directory_with_links(PROC_INO, &names, &["mounts"]))
        }
        MOUNTS_LINK if p.vfs.supplied().is_some() => Some(ProcEntry::Link("self/mounts".into())),
        "/proc/sysvipc" if p.ipc.ns.is_closed() => Some(directory(SYSVIPC_INO, &SYSVIPC_FILES)),
        "/proc/cpuinfo" => Some(ProcEntry::File(cpuinfo_for_cpus(p.abi, p.virtual_cpus))),
        "/proc/version" => Some(ProcEntry::File(
            format!(
                "Linux version {} (rax-user) #1 SMP PREEMPT_DYNAMIC\n",
                p.config.kernel_release
            )
            .into_bytes(),
        )),
        "/proc/sys/kernel/osrelease" => Some(ProcEntry::File(
            format!("{}\n", p.config.kernel_release).into_bytes(),
        )),
        "/proc/sys/kernel/ostype" => Some(ProcEntry::File(b"Linux\n".to_vec())),
        "/proc/sys/kernel/pid_max" => Some(ProcEntry::File(b"4194304\n".to_vec())),
        // Yama with classic ptrace permissions (syscall::ptrace).
        "/proc/sys/kernel/yama/ptrace_scope" => Some(ProcEntry::File(b"0\n".to_vec())),
        // The kernel log needs CAP_SYSLOG for every action (syscall::admin).
        "/proc/sys/kernel/dmesg_restrict" => Some(ProcEntry::File(b"1\n".to_vec())),
        // The namespace's message queue limits (ipc::mqueue).
        "/proc/sys/fs/mqueue/msg_max" | "/proc/sys/fs/mqueue/msg_default" => {
            Some(ProcEntry::File(b"10\n".to_vec()))
        }
        "/proc/sys/fs/mqueue/msgsize_max" | "/proc/sys/fs/mqueue/msgsize_default" => {
            Some(ProcEntry::File(b"8192\n".to_vec()))
        }
        "/proc/sys/fs/mqueue/queues_max" => Some(ProcEntry::File(b"256\n".to_vec())),
        // The requests AIO contexts may count (aio_max_nr) and count
        // (aio_nr, this process's: syscall::aio).
        "/proc/sys/fs/aio-max-nr" => Some(ProcEntry::File(
            format!("{}\n", super::aio::AIO_MAX_NR).into_bytes(),
        )),
        "/proc/sys/fs/aio-nr" => Some(ProcEntry::File(format!("{}\n", p.aio.aio_nr).into_bytes())),
        "/proc/sys/vm/overcommit_memory" => Some(ProcEntry::File(b"0\n".to_vec())),
        "/proc/sys/vm/mmap_min_addr" => Some(ProcEntry::File(b"65536\n".to_vec())),
        "/proc/sys/fs/inotify/max_user_instances"
        | "/proc/sys/fs/inotify/max_user_watches"
        | "/proc/sys/fs/inotify/max_queued_events" => Some(ProcEntry::File(inotify_limit(p, path))),
        "/proc/uptime" => {
            let (s, ns) = super::host::clock_gettime(super::host::HostClock::Monotonic);
            Some(ProcEntry::File(
                format!("{}.{:02} 0.00\n", s, ns / 10_000_000).into_bytes(),
            ))
        }
        "/proc/meminfo" => {
            let total = p.config.arena_bytes / 1024;
            let used = p.space.resident_pages() * 4;
            Some(ProcEntry::File(
                format!(
                    "MemTotal:       {total:8} kB\nMemFree:        {:8} kB\nMemAvailable:   {:8} kB\n",
                    total - used,
                    total - used
                )
                .into_bytes(),
            ))
        }
        "/sys/devices/system/cpu/online"
        | "/sys/devices/system/cpu/possible"
        | "/sys/devices/system/cpu/present" => {
            let ncpus = p
                .virtual_cpus
                .clamp(1, rax_user_core::sched::MAX_VIRTUAL_CPUS);
            let text = if ncpus <= 1 {
                "0\n".to_string()
            } else {
                format!("0-{}\n", ncpus - 1)
            };
            Some(ProcEntry::File(text.into_bytes()))
        }
        _ => p
            .ipc
            .ns
            .sysvipc(path.strip_prefix("/proc/sysvipc/")?)
            .map(ProcEntry::Sysvipc),
    }
}

/// Whether `guest` lies where this process's `/proc` entries come and go
/// with its descriptors and threads (under `fd/`, `fdinfo/`, or `task/`
/// of `/proc/self`, `/proc/thread-self`, or `/proc/<id>` for its own IDs).
/// [`lookup`] finding nothing there means the entry does not exist: the
/// host's `/proc` would describe the emulator's own descriptors and
/// threads.
pub fn owned(p: &ProcState, threads: &[&Thread], guest: &str) -> bool {
    let path = guest.trim_end_matches('/');
    // A retired virtual TID must not become an unrelated host task's path.
    // Keep exact issued IDs, including sparse clone3 IDs and bare directories.
    // A live guest thread or a known process link retains its existing route.
    let is_live_tid = |id: i32| {
        threads.iter().any(|t| t.tid == id)
            || p.parallel_inboxes.as_ref().is_some_and(|m| m.has_tid(id))
    };
    if let Some(id) = path.strip_prefix("/proc/")
        && let Ok(id) = id.split('/').next().unwrap_or("").parse::<i32>()
        && id != p.pid
        && p.procfs_thread_ids.contains(id)
        && !is_live_tid(id)
        && p.tracees.get(id).is_none()
        && super::ptrace::link_to(p, id).is_none()
    {
        return true;
    }
    let rest = if let Some(r) = path.strip_prefix("/proc/self/") {
        r
    } else if let Some(r) = path.strip_prefix("/proc/thread-self/") {
        r
    } else if let Some((id, r)) = path.strip_prefix("/proc/").and_then(|n| n.split_once('/')) {
        match id.parse::<i32>() {
            Ok(id) if p.tracees.get(id).is_some() || super::ptrace::link_to(p, id).is_some() => {
                return true;
            }
            Ok(id) if id == p.pid || is_live_tid(id) => r,
            _ => return false,
        }
    } else {
        return false;
    };
    ["fd/", "fdinfo/", "task/"]
        .iter()
        .any(|d| rest.starts_with(d))
}

/// Total live thread count across `proc.threads` and any off-lock parallel
/// workers registered in `p.parallel_inboxes`.
fn total_live_threads(p: &ProcState, threads: &[&Thread]) -> usize {
    let mut count = threads.len();
    if let Some(inboxes) = &p.parallel_inboxes {
        for tid in inboxes.live_tids() {
            if !threads.iter().any(|t| t.tid == tid) {
                count += 1;
            }
        }
    }
    count
}

/// Synthesizes `/proc/<tid>/...` or `/proc/self/task/<tid>/...` when `tid` is a
/// live parallel worker currently executing off-lock outside `proc.threads`.
fn inflight_thread_entry(
    p: &ProcState,
    fallback: &Thread,
    all: &[&Thread],
    tid: i32,
    rest: &str,
    process: bool,
) -> Option<ProcEntry> {
    let comm = p.parallel_inboxes.as_ref()?.get_comm(tid)?;
    match rest {
        "comm" => {
            let mut text = comm;
            text.push(b'\n');
            Some(ProcEntry::Comm { tid, text })
        }
        "fd" | "fdinfo" => Some(ProcEntry::Dir(Directory::Descriptors(
            DescriptorDirectory {
                tid,
                kind: if rest == "fd" {
                    DescriptorKind::Link
                } else {
                    DescriptorKind::Info
                },
            },
        ))),
        _ => thread_entry(p, fallback, all, rest, process),
    }
}

/// An entry of the process directory: its `task` directory, or what
/// thread `t` (the leader) shows.
fn process_entry(p: &ProcState, t: &Thread, threads: &[&Thread], rest: &str) -> Option<ProcEntry> {
    if rest == "task" {
        let mut v = dot_entries();
        let mut seen = Vec::with_capacity(threads.len());
        for th in threads {
            seen.push(th.tid);
            v.push(DirEntry {
                ino: PROC_INO + 0x10_0000 + th.tid as u64,
                dtype: super::filesystem::fd::dt::DT_DIR,
                name: th.tid.to_string().into_bytes(),
            });
        }
        if let Some(inboxes) = &p.parallel_inboxes {
            for tid in inboxes.live_tids() {
                if !seen.contains(&tid) {
                    seen.push(tid);
                    v.push(DirEntry {
                        ino: PROC_INO + 0x10_0000 + tid as u64,
                        dtype: super::filesystem::fd::dt::DT_DIR,
                        name: tid.to_string().into_bytes(),
                    });
                }
            }
        }
        return Some(ProcEntry::Dir(Directory::Snapshot(v)));
    }
    if let Some(task) = rest.strip_prefix("task/") {
        let (id, rest) = task.split_once('/').unwrap_or((task, ""));
        let id = id.parse::<i32>().ok()?;
        if let Some(th) = threads.iter().copied().find(|t| t.tid == id) {
            return thread_entry(p, th, threads, rest, false);
        }
        return inflight_thread_entry(p, t, threads, id, rest, false);
    }
    if rest == "stat" {
        return Some(ProcEntry::File(stat_entry(
            p,
            t,
            total_live_threads(p, threads),
            true,
        )));
    }
    // The process's comm is the leader's, kept after it exits.
    if rest == "comm" && t.tid != p.pid {
        let mut text = p.comm.clone();
        text.push(b'\n');
        return Some(ProcEntry::Comm { tid: p.pid, text });
    }
    thread_entry(p, t, threads, rest, true)
}

/// `.` and `..`.
fn dot_entries() -> Vec<DirEntry> {
    vec![
        DirEntry {
            ino: PROC_INO,
            dtype: super::filesystem::fd::dt::DT_DIR,
            name: b".".to_vec(),
        },
        DirEntry {
            ino: PROC_INO,
            dtype: super::filesystem::fd::dt::DT_DIR,
            name: b"..".to_vec(),
        },
    ]
}

/// An entry of thread `t`'s directory (`/proc/<pid>` when `process`, which
/// also lists `task`; `/proc/<pid>/task/<tid>` otherwise).
fn thread_entry(
    p: &ProcState,
    t: &Thread,
    all: &[&Thread],
    rest: &str,
    process: bool,
) -> Option<ProcEntry> {
    let threads = total_live_threads(p, all);
    let file = |v: Vec<u8>| Some(ProcEntry::File(v));
    match rest {
        "" => {
            let mut names = vec![
                "auxv", "cmdline", "comm", "cwd", "environ", "exe", "fd", "fdinfo", "maps", "root",
                "stat", "status",
            ];
            if process {
                names.push("task");
            }
            if p.vfs.supplied().is_some() {
                names.extend(["mountinfo", "mounts"]);
            }
            Some(dir(&names))
        }
        "mountinfo" | "mounts" if p.vfs.supplied().is_some() => {
            MountTable::from_name(rest).map(ProcEntry::MountTable)
        }
        "exe" => Some(
            match p
                .exec_keep
                .iter()
                .find_map(|keep| keep.downcast_ref::<super::exec::WorkspaceExecutable>())
            {
                Some(super::exec::WorkspaceExecutable { entry, .. }) => {
                    ProcEntry::WorkspaceExecutable {
                        file: entry.clone(),
                        target: entry
                            .workspace_file()
                            .expect("executed workspace file")
                            .proc_path()
                            .unwrap_or_else(|_| p.exe_path.clone()),
                    }
                }
                None => ProcEntry::Link(p.exe_path.clone()),
            },
        ),
        "cwd" => Some(ProcEntry::Link(p.working_directory().into_owned())),
        "root" => Some(ProcEntry::Link("/".into())),
        "maps" => file(maps(p)),
        "auxv" => file(auxv(p)),
        "cmdline" => file(p.cmdline.clone()),
        "environ" => file(p.environ.clone()),
        "comm" => {
            let mut text = t.comm.clone();
            text.push(b'\n');
            Some(ProcEntry::Comm { tid: t.tid, text })
        }
        "stat" => file(stat(p, t, threads)),
        "status" => file(status(p, t, threads)),
        "fd" | "fdinfo" => Some(ProcEntry::Dir(Directory::Descriptors(
            DescriptorDirectory {
                tid: t.tid,
                kind: if rest == "fd" {
                    DescriptorKind::Link
                } else {
                    DescriptorKind::Info
                },
            },
        ))),
        _ if rest.starts_with("fdinfo/") => {
            let n = rest.strip_prefix("fdinfo/")?.parse::<i32>().ok()?;
            let own = |tid: i32| {
                all.iter().any(|t| t.tid == tid)
                    || p.parallel_inboxes.as_ref().is_some_and(|m| m.has_tid(tid))
            };
            super::fdinfo::fdinfo(p, &own, n).map(ProcEntry::File)
        }
        _ => {
            let n = rest.strip_prefix("fd/")?.parse::<i32>().ok()?;
            let f = p.fds.get(n).ok()?;
            let file = f.file;
            let target = file
                .memfd
                .as_ref()
                .and_then(|memfd| memfd.workspace_link())
                .cloned()
                .or_else(|| match &file.object {
                    FileObject::Supplied(entry) if entry.workspace_file().is_some() => {
                        Some(file_path(p, &file).into_bytes().into())
                    }
                    FileObject::Console { .. } | FileObject::GuestPipe(_) => {
                        Some(file.path.as_bytes().into())
                    }
                    _ => None,
                });
            if let Some(target) = target {
                return Some(ProcEntry::Descriptor { file, target });
            }
            Some(ProcEntry::Link(file_path(p, &file)))
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn maps_prefix_width_matches_seq_setwidth() {
        // 25 + sizeof(void *) * 6 - 1 = 72 columns before the name's space.
        let prefix = format!(
            "{:08x}-{:08x} {} {:08x} {:02x}:{:02x} {} ",
            0x5555_5555_4000u64, 0x5555_5555_5000u64, "r-xp", 0, 8, 1, 1234
        );
        let mut line = prefix.clone();
        while line.len() < 72 {
            line.push(' ');
        }
        line.push(' ');
        line.push_str("/bin/true");
        assert_eq!(line.find("/bin/true"), Some(73));
    }
}
