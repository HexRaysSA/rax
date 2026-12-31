//! `proc_info` answers on a host without the system call, from `/proc` and
//! the host descriptors behind the guest's.
//!
//! The guest's processes are host processes here too, so a process identifier
//! names the same process on both sides. What the host does not know (task
//! counters of another process, coalitions, socket control blocks) is refused.

use std::os::unix::ffi::OsStrExt;

use super::{Args, Out, call, fdinfo, pidinfo, put_vinfo_stat, stat_vnode_info};
use crate::abi::Errno;
use crate::abi::types::Stat;
use crate::syscall::bsd::proc::closed_unique_id;

/// `PROC_FLAG_LP64`, `PROC_FLAG_SLEADER`, `PROC_FLAG_CTTY`.
const LP64: u32 = 0x10;
const SLEADER: u32 = 0x20;
const CTTY: u32 = 0x40;

/// The process version in the audit token of a host without versions.
const PID_VERSION: u32 = 1;

/// The host's side of `proc_info`: the bytes for the caller's buffer and the
/// call's result.
pub(super) fn answer(a: &Args, size: usize) -> Result<(Vec<u8>, i32), Errno> {
    match a.callnum {
        // The process argument is the filter, the flavor its operand.
        call::LISTPIDS => list(a.pid, a.flavor as u32, a.size, size == 0),
        call::PIDINFO => pidinfo(a, size),
        call::PIDFDINFO if a.pid == std::process::id() as i32 => {
            let record = descriptor(a.flavor, a.arg as i32)?;
            let length = record.len() as i32;
            Ok((record, length))
        }
        call::PIDFDINFO | call::PIDRUSAGE => {
            Process::read(a.pid)?;
            Err(Errno::EPERM)
        }
        _ => Err(Errno::ENOTSUP),
    }
}

/// What `/proc` says about a process.
#[derive(Clone, Debug, Default, PartialEq)]
struct Process {
    pid: i32,
    name: Vec<u8>,
    state: u8,
    ppid: i32,
    pgid: i32,
    session: i32,
    tty: i32,
    tty_pgid: i32,
    nice: i32,
    /// Clock ticks after the host started.
    start: u64,
    /// Real, effective, and saved.
    uid: [u32; 3],
    gid: [u32; 3],
}

impl Process {
    fn read(pid: i32) -> Result<Self, Errno> {
        let file = |name: &str| std::fs::read(format!("/proc/{pid}/{name}"));
        if pid <= 0 {
            return Err(Errno::ESRCH);
        }
        let (stat, status) = file("stat")
            .and_then(|stat| Ok((stat, file("status")?)))
            .map_err(|_| Errno::ESRCH)?;
        Self::parse(&stat, &status).ok_or(Errno::ESRCH)
    }

    /// Reads the contents of `stat` and `status`.
    fn parse(stat: &[u8], status: &[u8]) -> Option<Self> {
        // The name is in parentheses and can have any character in it.
        let open = stat.iter().position(|&byte| byte == b'(')?;
        let close = stat.iter().rposition(|&byte| byte == b')')?;
        let name = stat.get(open + 1..close)?.to_vec();
        let pid = std::str::from_utf8(&stat[..open]).ok()?.trim().parse();
        let fields: Vec<&str> = std::str::from_utf8(&stat[close + 1..])
            .ok()?
            .split_ascii_whitespace()
            .collect();
        // `state` is the third field of the line.
        let number = |field: usize| fields.get(field - 3)?.parse::<i64>().ok();
        let ids = |key: &str| {
            let line = status
                .split(|&byte| byte == b'\n')
                .find_map(|line| line.strip_prefix(key.as_bytes()))?;
            let mut ids = std::str::from_utf8(line)
                .ok()?
                .split_ascii_whitespace()
                .map(|id| id.parse().ok());
            Some([ids.next()??, ids.next()??, ids.next()??])
        };
        Some(Self {
            pid: pid.ok()?,
            name,
            state: *fields.first()?.as_bytes().first()?,
            ppid: number(4)? as i32,
            pgid: number(5)? as i32,
            session: number(6)? as i32,
            tty: number(7)? as i32,
            tty_pgid: number(8)? as i32,
            nice: number(19)? as i32,
            start: number(22)? as u64,
            uid: ids("Uid:")?,
            gid: ids("Gid:")?,
        })
    }

    /// `struct proc_bsdinfo`.
    fn bsdinfo(&self) -> Out {
        let mut o = Out::new(136);
        let status = match self.state {
            b'Z' | b'X' => 5,
            b'T' | b't' => 4,
            _ => 2,
        };
        let flags = LP64
            | if self.session == self.pid { SLEADER } else { 0 }
            | if self.tty != 0 { CTTY } else { 0 };
        // NODEV without a terminal.
        let terminal = if self.tty == 0 { -1 } else { self.tty };
        o.u32(0, flags)
            .u32(4, status)
            .u32(12, self.pid as u32)
            .u32(16, self.ppid as u32)
            .u32(20, self.uid[1])
            .u32(24, self.gid[1])
            .u32(28, self.uid[0])
            .u32(32, self.gid[0])
            .u32(36, self.uid[2])
            .u32(40, self.gid[2])
            .str(48, 16, &self.name)
            .str(64, 32, &self.name)
            .u32(100, self.pgid as u32)
            .u32(108, terminal as u32)
            .u32(112, self.tty_pgid.max(0) as u32)
            .u32(116, self.nice as u32);
        // SAFETY: sysconf takes no pointers.
        let hertz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as u64;
        o.u64(120, boot_time() + self.start / hertz)
            .u64(128, self.start % hertz * 1_000_000 / hertz);
        o
    }

    /// `struct proc_uniqidentifierinfo`, without the executable's UUID.
    fn identifiers(&self) -> Out {
        let mut o = Out::new(56);
        o.u64(16, closed_unique_id(self.pid, PID_VERSION))
            .u64(24, closed_unique_id(self.ppid, PID_VERSION))
            .u32(32, PID_VERSION);
        o
    }
}

/// When the host started, in seconds.
fn boot_time() -> u64 {
    let stat = std::fs::read_to_string("/proc/stat").unwrap_or_default();
    stat.lines()
        .find_map(|line| line.strip_prefix("btime ")?.trim().parse().ok())
        .unwrap_or(0)
}

/// `proc_listpids`: the processes the filter `kind` keeps, as many as fit.
fn list(kind: i32, operand: u32, room: u32, null: bool) -> Result<(Vec<u8>, i32), Errno> {
    let keeps = |process: &Process| match kind {
        1 => Some(true),
        2 => Some(process.pgid as u32 == operand),
        3 => Some(process.tty != 0 && process.tty as u32 == operand),
        4 => Some(process.uid[1] == operand),
        5 => Some(process.uid[0] == operand),
        6 => Some(process.ppid as u32 == operand),
        _ => None,
    };
    keeps(&Process::default()).ok_or(Errno::EINVAL)?;
    let mut pids: Vec<i32> = std::fs::read_dir("/proc")
        .map_err(|_| Errno::ENOTSUP)?
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    // Newest first, as the kernel's list is.
    pids.sort_unstable_by(|a, b| b.cmp(a));
    if null {
        // The kernel leaves room for 20 more.
        return Ok((Vec::new(), (pids.len() as i32 + 20) * 4));
    }
    if room < 4 {
        return Err(Errno::ENOMEM);
    }
    let found: Vec<u8> = pids
        .into_iter()
        .filter(|&pid| kind == 1 || Process::read(pid).is_ok_and(|p| keeps(&p) == Some(true)))
        .take(room as usize / 4)
        .flat_map(i32::to_le_bytes)
        .collect();
    let length = found.len() as i32;
    Ok((found, length))
}

/// `proc_pidinfo`'s records that need no access to the process's memory.
fn pidinfo(a: &Args, size: usize) -> Result<(Vec<u8>, i32), Errno> {
    use pidinfo::f;
    let least = pidinfo::min_size(a.flavor, size == 0).ok_or(Errno::EINVAL)?;
    if a.size < least {
        return Err(Errno::ENOMEM);
    }
    let process = Process::read(a.pid)?;
    let record = match a.flavor {
        f::TBSDINFO => process.bsdinfo(),
        f::SHORTBSDINFO => pidinfo::shorten(&process.bsdinfo()),
        f::UNIQIDENTIFIERINFO => process.identifiers(),
        f::BSDINFOWITHUNIQID => {
            let mut o = Out::new(192);
            o.bytes(0, &process.bsdinfo().0)
                .bytes(136, &process.identifiers().0);
            o
        }
        f::PATHINFO => {
            let path =
                std::fs::read_link(format!("/proc/{}/exe", a.pid)).map_err(|_| Errno::EPERM)?;
            let mut o = Out::new(size);
            o.path(0, size, path.as_os_str().as_bytes());
            // The handler never sets a return value.
            return Ok((o.0, 0));
        }
        f::COALITIONINFO | f::THREADCOUNTS => return Err(Errno::ENOTSUP),
        _ => return Err(Errno::EPERM),
    };
    let length = record.0.len() as i32;
    Ok((record.0, length))
}

/// `proc_pidfdinfo`'s record of this process's descriptor `fd`.
fn descriptor(flavor: i32, fd: i32) -> Result<Vec<u8>, Errno> {
    use fdinfo::{dtype, f};
    let stat = Stat::from_host(&crate::host::fstat(fd)?);
    let (size, kind) = match flavor {
        f::VNODEINFO => (176, dtype::VNODE),
        f::VNODEPATHINFO => (1200, dtype::VNODE),
        f::PIPEINFO => (184, dtype::PIPE),
        _ => return Err(Errno::ENOTSUP),
    };
    let mut o = Out::new(size);
    // SAFETY: F_GETFL and lseek take no pointers.
    let (flags, offset) = unsafe {
        (
            libc::fcntl(fd, libc::F_GETFL),
            libc::lseek(fd, 0, libc::SEEK_CUR),
        )
    };
    // FREAD and FWRITE are the access mode plus one; O_NONBLOCK and O_APPEND
    // have Darwin's values.
    let open = ((flags & libc::O_ACCMODE) + 1) as u32
        | if flags & libc::O_NONBLOCK != 0 { 4 } else { 0 }
        | if flags & libc::O_APPEND != 0 { 8 } else { 0 };
    o.u32(0, open).u64(8, offset.max(0) as u64).u32(16, kind);
    if kind == dtype::PIPE {
        put_vinfo_stat(&mut o, 24, &stat);
        // The pipe's identity; the peer's is not known.
        o.u64(24 + 136, stat.ino);
    } else {
        o.bytes(24, &stat_vnode_info(&stat).0);
    }
    if flavor == f::VNODEPATHINFO {
        let path = crate::host::fd_path(fd).unwrap_or_default();
        o.path(24 + 152, 1024, &path);
    }
    Ok(o.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    const STATUS: &[u8] = b"Name:\tx\nUid:\t501\t0\t502\t0\nGid:\t20\t21\t22\t21\n";

    #[test]
    fn process_names_can_hold_the_delimiters() {
        let line = b"77 (a) b (c)) T 5 77 77 34816 -1 0 1 2 3 4 5 6 7 8 20 -3 1 0 250 9 9";
        let process = Process::parse(line, STATUS).unwrap();
        assert_eq!(process.name, b"a) b (c)");
        assert_eq!((process.pid, process.ppid, process.state), (77, 5, b'T'));
        assert_eq!((process.nice, process.start), (-3, 250));
        let word = |o: &Out, at: usize| u32::from_le_bytes(o.0[at..at + 4].try_into().unwrap());
        let info = process.bsdinfo();
        assert_eq!(word(&info, 0), LP64 | SLEADER | CTTY);
        assert_eq!(word(&info, 4), 4); // SSTOP
        // Effective, real, and saved identifiers.
        assert_eq!([20, 28, 36].map(|at| word(&info, at)), [0, 501, 502]);
        assert_eq!([24, 32, 40].map(|at| word(&info, at)), [21, 20, 22]);
        assert!(Process::parse(b"77 (a) T 5", STATUS).is_none());
        assert!(Process::parse(line, b"Name:\tx\n").is_none());
    }

    #[test]
    fn processes_are_listed_and_described() {
        let own = std::process::id() as i32;
        let args = |callnum, pid, flavor, size| Args {
            callnum,
            pid,
            flavor,
            flags: 0,
            ext_id: 0,
            extended: false,
            arg: 0,
            buffer: 1,
            size,
        };
        let (pids, length) = answer(&args(call::LISTPIDS, 1, 0, 1 << 20), 1 << 20).unwrap();
        assert_eq!(pids.len(), length as usize);
        assert!(pids.chunks(4).any(|pid| pid == own.to_le_bytes()));
        let (one, _) = answer(&args(call::LISTPIDS, 1, 0, 7), 7).unwrap();
        assert_eq!(one.len(), 4);
        assert_eq!(
            answer(&args(call::LISTPIDS, 9, 0, 64), 64),
            Err(Errno::EINVAL)
        );

        let (info, length) = answer(&args(call::PIDINFO, own, 3, 136), 136).unwrap();
        assert_eq!((info.len(), length), (136, 136));
        assert_eq!(info[12..16], own.to_le_bytes());
        assert_eq!(
            answer(&args(call::PIDINFO, own, 3, 135), 135),
            Err(Errno::ENOMEM)
        );
        assert_eq!(
            answer(&args(call::PIDINFO, i32::MAX, 3, 136), 136),
            Err(Errno::ESRCH)
        );
    }

    #[test]
    fn descriptors_have_their_mode_offset_and_path() {
        let path = std::env::temp_dir().join(format!("rax-procfs-{}", std::process::id()));
        std::fs::write(&path, b"contents").unwrap();
        let file = std::fs::File::open(&path).unwrap();
        // SAFETY: lseek takes no pointers.
        assert_eq!(
            unsafe { libc::lseek(file.as_raw_fd(), 3, libc::SEEK_SET) },
            3
        );
        let info = descriptor(2, file.as_raw_fd()).unwrap();
        assert_eq!(info[..4], 1u32.to_le_bytes()); // FREAD
        assert_eq!(info[8..16], 3u64.to_le_bytes());
        let real = std::fs::canonicalize(&path).unwrap();
        assert!(info[176..].starts_with(real.as_os_str().as_bytes()));
        std::fs::remove_file(&path).unwrap();
        let (reader, _writer) = std::io::pipe().unwrap();
        assert_eq!(descriptor(6, reader.as_raw_fd()).unwrap().len(), 184);
        assert_eq!(descriptor(3, reader.as_raw_fd()), Err(Errno::ENOTSUP));
    }
}
