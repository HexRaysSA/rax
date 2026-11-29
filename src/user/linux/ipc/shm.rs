//! System V shared memory segments (`ipc/shm.c`).
//!
//! Every attach maps the same backing object. Hosted namespaces keep
//! named files. A closed namespace keeps nameless backing handles. Attaches are the kernel's: each mapping (VMA) of a segment counts
//! one (`shm_open`, `shm_close`), a fork copies them, `munmap`, `execve`,
//! and exit drop them. A process publishes how many mappings of each
//! segment it has after the calls that change its mappings ([`sync`]);
//! `shm_nattch` is the sum over processes still alive, so a process killed
//! before it could publish its exit stops counting once it is gone. A
//! segment marked for removal (`SHM_DEST`, its key made private) goes when
//! its last attach does.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;

use super::super::abi::errno::Errno;
use super::super::abi::errno_table::*;
use super::{
    Caller, IPC_CREAT, IPC_EXCL, IPC_PRIVATE, IPCMNI, Ids, Namespace, Perm, PermSet, ShmOwner,
    Table, alive, build_id, idx_of, now, seq_of,
};

/// `SHMMIN`, `SHMMNI`, `SHMMAX`, `SHMALL` (the defaults of `shm_init_ns`).
pub const SHMMIN: u64 = 1;
pub const SHMMNI: u32 = 4096;
pub const SHMMAX: u64 = u64::MAX - (1 << 24);
pub const SHMALL: u64 = u64::MAX - (1 << 24);
/// `SHM_DEST`, `SHM_LOCKED`: state bits of the mode.
pub const SHM_DEST: u32 = 0o1000;
pub const SHM_LOCKED: u32 = 0o2000;
/// `shmget` flags.
pub const SHM_HUGETLB: i32 = 0o4000;
/// `SHM_HUGE_SHIFT`, `SHM_HUGE_MASK` (`HUGETLB_FLAG_ENCODE_*`).
const SHM_HUGE_SHIFT: u32 = 26;
const SHM_HUGE_MASK: i32 = 0x3F;
/// `shmat` flags.
pub const SHM_RDONLY: i32 = 0o10000;
pub const SHM_RND: i32 = 0o20000;
pub const SHM_REMAP: i32 = 0o40000;
pub const SHM_EXEC: i32 = 0o100000;
/// `shmctl` commands.
pub const SHM_LOCK: i32 = 11;
pub const SHM_UNLOCK: i32 = 12;
pub const SHM_STAT: i32 = 13;
pub const SHM_INFO: i32 = 14;
pub const SHM_STAT_ANY: i32 = 15;
/// `sizeof(struct shmid64_ds)` on the 64-bit ABIs.
pub const SHMID64_DS: usize = 112;
/// `sizeof(struct shminfo64)`, `sizeof(struct shm_info)`.
pub const SHMINFO64: usize = 72;
pub const SHM_INFO_SIZE: usize = 48;
/// The table's name in the namespace.
const TABLE: &str = "shm";

fn with_table<R>(
    ns: &Namespace,
    operation: impl FnOnce(&mut ShmTable) -> Result<R, Errno>,
) -> Result<R, Errno> {
    ns.with_system_v_table(TABLE, |tables| &tables.shared_memory, operation)
}

const PAGE_SIZE: u64 = 4096;

/// A segment's status as `shmctl_stat` fills `struct shmid64_ds`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShmDs {
    pub perm: Perm,
    pub segsz: u64,
    pub atime: i64,
    pub dtime: i64,
    pub ctime: i64,
    pub cpid: i32,
    pub lpid: i32,
    pub nattch: u64,
}

impl ShmDs {
    /// `struct shmid64_ds`.
    pub fn encode(&self) -> [u8; SHMID64_DS] {
        let mut b = [0u8; SHMID64_DS];
        b[..super::IPC64_PERM].copy_from_slice(&self.perm.encode());
        b[48..56].copy_from_slice(&self.segsz.to_le_bytes());
        b[56..64].copy_from_slice(&self.atime.to_le_bytes());
        b[64..72].copy_from_slice(&self.dtime.to_le_bytes());
        b[72..80].copy_from_slice(&self.ctime.to_le_bytes());
        b[80..84].copy_from_slice(&self.cpid.to_le_bytes());
        b[84..88].copy_from_slice(&self.lpid.to_le_bytes());
        b[88..96].copy_from_slice(&self.nattch.to_le_bytes());
        b
    }
}

/// `struct shminfo64` as `shmctl_ipc_info` fills it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmInfo64 {
    pub shmmax: u64,
    pub shmmin: u64,
    pub shmmni: u64,
    pub shmseg: u64,
    pub shmall: u64,
}

impl ShmInfo64 {
    pub fn encode(&self) -> [u8; SHMINFO64] {
        let mut b = [0u8; SHMINFO64];
        for (i, v) in [
            self.shmmax,
            self.shmmin,
            self.shmmni,
            self.shmseg,
            self.shmall,
        ]
        .iter()
        .enumerate()
        {
            b[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
}

/// `struct shm_info` as `shmctl_shm_info` fills it (nothing is swapped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmInfo {
    pub used_ids: i32,
    pub shm_tot: u64,
    pub shm_rss: u64,
    pub shm_swp: u64,
    pub swap_attempts: u64,
    pub swap_successes: u64,
}

impl ShmInfo {
    pub fn encode(&self) -> [u8; SHM_INFO_SIZE] {
        let mut b = [0u8; SHM_INFO_SIZE];
        b[0..4].copy_from_slice(&self.used_ids.to_le_bytes());
        let rest = [
            self.shm_tot,
            self.shm_rss,
            self.shm_swp,
            self.swap_attempts,
            self.swap_successes,
        ];
        for (i, v) in rest.iter().enumerate() {
            b[8 + i * 8..16 + i * 8].copy_from_slice(&v.to_le_bytes());
        }
        b
    }
}

/// A segment (`struct shmid_kernel`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub idx: u32,
    pub perm: Perm,
    pub segsz: u64,
    pub atime: i64,
    pub dtime: i64,
    pub ctime: i64,
    pub cpid: i32,
    pub lpid: i32,
    /// The host file of its pages, in the namespace directory.
    pub file: String,
    anonymous: Option<AnonymousBacking>,
    /// The address spaces with mappings of it, and how many each has.
    attachers: Vec<(ShmOwner, u32)>,
}

/// Cloning a table transaction shares its live backing handles.
#[derive(Clone, Debug)]
struct AnonymousBacking(Arc<File>);

impl PartialEq for AnonymousBacking {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for AnonymousBacking {}

impl ShmOwner {
    fn alive(self) -> bool {
        match self {
            Self::Hosted(pid) => alive(pid),
            Self::Closed(_) => true,
        }
    }
}

impl Segment {
    /// Its identifier.
    pub fn id(&self) -> i32 {
        build_id(self.idx, self.perm.seq)
    }

    /// `shm_nattch`: the mappings of the processes still alive.
    pub fn nattch(&self) -> u64 {
        self.attachers
            .iter()
            .filter(|(owner, _)| owner.alive())
            .map(|&(_, n)| u64::from(n))
            .sum()
    }

    fn pages(&self) -> u64 {
        self.segsz.div_ceil(PAGE_SIZE)
    }

    /// Resident bytes of the closed segment's guest backing.
    pub(super) fn closed_resident_bytes(&self) -> u64 {
        self.anonymous
            .as_ref()
            .and_then(|backing| allocated_bytes(&backing.0).ok())
            .map_or(0, |bytes| bytes.div_ceil(PAGE_SIZE) * PAGE_SIZE)
    }

    /// Its status (`shmctl_stat`).
    pub fn ds(&self) -> ShmDs {
        ShmDs {
            perm: self.perm.clone(),
            segsz: self.segsz,
            atime: self.atime,
            dtime: self.dtime,
            ctime: self.ctime,
            cpid: self.cpid,
            lpid: self.lpid,
            nattch: self.nattch(),
        }
    }
}

/// The segments of a namespace (`shm_ids`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShmTable {
    pub ids: Ids,
    pub segs: Vec<Segment>,
}

impl Table for ShmTable {
    fn parse(text: &str) -> Self {
        let mut t = ShmTable {
            ids: Ids {
                last_idx: -1,
                seq: 0,
            },
            segs: Vec::new(),
        };
        for line in text.lines() {
            let mut f = line.split_whitespace();
            match f.next() {
                Some("ids") => {
                    if let (Some(Ok(last)), Some(Ok(seq))) =
                        (f.next().map(str::parse), f.next().map(str::parse))
                    {
                        t.ids = Ids {
                            last_idx: last,
                            seq,
                        };
                    }
                }
                Some("seg") => {
                    if let Some(s) = parse_segment(&mut f) {
                        t.segs.push(s);
                    }
                }
                _ => {}
            }
        }
        t
    }

    fn render(&self) -> String {
        let mut out = format!("ids {} {}\n", self.ids.last_idx, self.ids.seq);
        for s in &self.segs {
            out.push_str(&format!(
                "seg {} {} {} {} {} {} {} {} {} {}",
                s.idx,
                s.perm.fields(),
                s.segsz,
                s.atime,
                s.dtime,
                s.ctime,
                s.cpid,
                s.lpid,
                s.file,
                s.attachers.len()
            ));
            for (owner, n) in &s.attachers {
                if let ShmOwner::Hosted(pid) = owner {
                    out.push_str(&format!(" {pid}:{n}"));
                }
            }
            out.push('\n');
        }
        out
    }
}

fn parse_segment(f: &mut std::str::SplitWhitespace<'_>) -> Option<Segment> {
    let idx = f.next()?.parse().ok()?;
    let perm = Perm::parse(f)?;
    let mut s = Segment {
        idx,
        perm,
        segsz: f.next()?.parse().ok()?,
        atime: f.next()?.parse().ok()?,
        dtime: f.next()?.parse().ok()?,
        ctime: f.next()?.parse().ok()?,
        cpid: f.next()?.parse().ok()?,
        lpid: f.next()?.parse().ok()?,
        file: f.next()?.to_string(),
        anonymous: None,
        attachers: Vec::new(),
    };
    let n: usize = f.next()?.parse().ok()?;
    for _ in 0..n {
        let (pid, count) = f.next()?.split_once(':')?;
        s.attachers
            .push((ShmOwner::Hosted(pid.parse().ok()?), count.parse().ok()?));
    }
    Some(s)
}

impl ShmTable {
    /// The segment of identifier `id`, checking its sequence number
    /// (`shm_obtain_object_check`): `EINVAL` for none.
    fn by_id(&mut self, id: i32) -> Result<&mut Segment, Errno> {
        let (idx, seq) = (idx_of(id), seq_of(id));
        self.segs
            .iter_mut()
            .find(|s| s.idx == idx && s.perm.seq == seq)
            .ok_or(Errno(EINVAL))
    }

    /// `shm_tot`: the pages of every segment.
    fn total_pages(&self) -> u64 {
        self.segs.iter().map(Segment::pages).sum()
    }

    /// `ipc_get_maxidx`: the highest index in use, 0 for none.
    fn max_idx(&self) -> i32 {
        self.segs.iter().map(|s| s.idx as i32).max().unwrap_or(0)
    }

    /// Removes the segments marked for removal that no living process
    /// maps any more, and forgets the attaches of processes gone.
    fn collect(&mut self, ns: &Namespace) {
        for s in &mut self.segs {
            s.attachers.retain(|&(owner, n)| n > 0 && owner.alive());
        }
        let dir = ns.host_dir().ok();
        self.segs.retain(|s| {
            let dead = s.perm.mode & SHM_DEST != 0 && s.attachers.is_empty();
            if dead && let Some(dir) = dir {
                let _ = std::fs::remove_file(dir.join(&s.file));
            }
            !dead
        });
    }
}

/// What a caller attaches: the segment's host file and size.
#[derive(Clone, Debug)]
pub struct Attach {
    pub id: i32,
    pub key: i32,
    pub path: PathBuf,
    pub segsz: u64,
    anonymous: Option<AnonymousBacking>,
}

impl Attach {
    pub(crate) fn open(&self, writable: bool) -> Result<File, Errno> {
        let file = match &self.anonymous {
            Some(backing) => backing.0.try_clone(),
            None => File::options().read(true).write(writable).open(&self.path),
        };
        file.map_err(|_| Errno(EIDRM))
    }
}

/// `shmget` (`ksys_shmget`, `ipcget`, `newseg`).
pub fn get(ns: &Namespace, key: i32, size: u64, flags: i32, who: &Caller) -> Result<i32, Errno> {
    with_table(ns, |t| {
        t.collect(ns);
        if key != IPC_PRIVATE
            && let Some(s) = t.segs.iter().find(|s| s.perm.key == key)
        {
            if flags & IPC_CREAT != 0 && flags & IPC_EXCL != 0 {
                return Err(Errno(EEXIST));
            }
            // shm_more_checks, then ipc_check_perms.
            if s.segsz < size {
                return Err(Errno(EINVAL));
            }
            if !s.perm.allows(who, flags as u16 as u32) {
                return Err(Errno(EACCES));
            }
            return Ok(s.id());
        }
        if key != IPC_PRIVATE && flags & IPC_CREAT == 0 {
            return Err(Errno(ENOENT));
        }
        newseg(ns, t, key, size, flags, who)
    })
}

fn limits(ns: &Namespace) -> (u64, u64) {
    ns.shared_memory_limit()
        .map_or((SHMMAX, SHMALL), |bytes| (bytes, bytes / PAGE_SIZE))
}

/// `newseg`.
fn newseg(
    ns: &Namespace,
    t: &mut ShmTable,
    key: i32,
    size: u64,
    flags: i32,
    who: &Caller,
) -> Result<i32, Errno> {
    let (shmmax, shmall) = limits(ns);
    if !(SHMMIN..=shmmax).contains(&size) {
        return Err(Errno(EINVAL));
    }
    let pages = size.div_ceil(PAGE_SIZE);
    if t.total_pages()
        .checked_add(pages)
        .is_none_or(|n| n > shmall)
    {
        return Err(Errno(ENOSPC));
    }
    if flags & SHM_HUGETLB != 0 {
        // hugetlb_file_setup: the default or a supported huge page size
        // has no pages reserved (vm.nr_hugepages = 0); others are unknown.
        let log = (flags >> SHM_HUGE_SHIFT) & SHM_HUGE_MASK;
        return Err(Errno(if matches!(log, 0 | 21 | 30) {
            ENOMEM
        } else {
            EINVAL
        }));
    }
    // ipc_addid.
    if t.segs.len() as u32 >= SHMMNI.min(IPCMNI) {
        return Err(Errno(ENOSPC));
    }
    let used: Vec<u32> = t.segs.iter().map(|s| s.idx).collect();
    let (idx, seq) = t.ids.alloc(&used).ok_or(Errno(ENOSPC))?;
    let (file, anonymous) = if ns.is_closed() {
        let host = crate::user::mm::anonymous_file().map_err(|_| Errno(ENOMEM))?;
        host.set_len(size).map_err(|_| Errno(ENOSPC))?;
        (String::new(), Some(AnonymousBacking(Arc::new(host))))
    } else {
        let file = format!("shm-{idx}-{seq}-{}-{}", who.pid, now_nanos());
        let path = ns.host_dir()?.join(&file);
        let host = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|_| Errno(ENOMEM))?;
        if host.set_len(size).is_err() {
            let _ = std::fs::remove_file(path);
            return Err(Errno(ENOSPC));
        }
        (file, None)
    };
    let mut perm = Perm::new(key, flags as u32 & super::S_IRWXUGO, who);
    perm.seq = seq;
    let s = Segment {
        idx,
        perm,
        segsz: size,
        atime: 0,
        dtime: 0,
        ctime: now(),
        cpid: who.pid,
        lpid: 0,
        file,
        anonymous,
        attachers: Vec::new(),
    };
    let id = s.id();
    t.segs.push(s);
    Ok(id)
}

fn now_nanos() -> u128 {
    crate::host::time::system_now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
}

/// `do_shmat`'s lookup and permission check for access `acc_mode`
/// (`S_I*UGO` bits): the segment to map.
pub fn lookup_for_attach(
    ns: &Namespace,
    id: i32,
    acc_mode: u32,
    who: &Caller,
) -> Result<Attach, Errno> {
    with_table(ns, |t| {
        let s = t.by_id(id)?;
        if !s.perm.allows(who, acc_mode) {
            return Err(Errno(EACCES));
        }
        Ok(Attach {
            id,
            key: s.perm.key,
            path: ns
                .host_dir()
                .map_or_else(|_| PathBuf::new(), |dir| dir.join(&s.file)),
            segsz: s.segsz,
            anonymous: s.anonymous.clone(),
        })
    })
}

/// Publishes that process `pid` now has `now` mappings of each segment
/// (and none of the others it had, `before`): an increase is an attach
/// (`shm_open`: the attach time and last process), a decrease a detach
/// (`shm_close`: the detach time and last process); a segment marked for
/// removal goes with its last attach.
pub fn publish(
    ns: &Namespace,
    pid: i32,
    before: &BTreeMap<i32, u32>,
    now_counts: &BTreeMap<i32, u32>,
) -> Result<(), Errno> {
    publish_for(ns, ShmOwner::Hosted(pid), pid, before, now_counts)
}

pub(in crate::user::linux) fn publish_for(
    ns: &Namespace,
    owner: ShmOwner,
    pid: i32,
    before: &BTreeMap<i32, u32>,
    now_counts: &BTreeMap<i32, u32>,
) -> Result<(), Errno> {
    with_table(ns, |t| {
        let ids: Vec<i32> = before.keys().chain(now_counts.keys()).copied().collect();
        let stamp = now();
        for id in ids {
            let Ok(s) = t.by_id(id) else { continue };
            let old = s
                .attachers
                .iter()
                .find(|(entry, _)| *entry == owner)
                .map_or(0, |&(_, n)| n);
            let new = now_counts.get(&id).copied().unwrap_or(0);
            if new == old {
                continue;
            }
            if new > old {
                s.atime = stamp;
            } else {
                s.dtime = stamp;
            }
            s.lpid = pid;
            s.attachers.retain(|(entry, _)| *entry != owner);
            if new > 0 {
                s.attachers.push((owner, new));
            }
        }
        t.collect(ns);
        Ok(())
    })
}

/// `shmctl`'s `IPC_STAT`, `SHM_STAT`, and `SHM_STAT_ANY` (`shmctl_stat`):
/// the status and the call's result (0, or for the `SHM_STAT` forms, which
/// take an index, the identifier).
pub fn stat(ns: &Namespace, id: i32, cmd: i32, who: &Caller) -> Result<(ShmDs, i32), Errno> {
    with_table(ns, |t| {
        t.collect(ns);
        let s = if cmd == SHM_STAT || cmd == SHM_STAT_ANY {
            // shm_obtain_object: by index, whatever the sequence number.
            let idx = idx_of(id);
            t.segs
                .iter_mut()
                .find(|s| s.idx == idx)
                .ok_or(Errno(EINVAL))?
        } else {
            t.by_id(id)?
        };
        if cmd != SHM_STAT_ANY && !s.perm.allows(who, 0o444) {
            return Err(Errno(EACCES));
        }
        let r = if cmd == super::IPC_STAT { 0 } else { s.id() };
        Ok((s.ds(), r))
    })
}

/// `IPC_INFO` (`shmctl_ipc_info`): `struct shminfo64` and the highest
/// index in use.
pub fn ipc_info(ns: &Namespace) -> Result<(ShmInfo64, i32), Errno> {
    with_table(ns, |t| {
        t.collect(ns);
        let (shmmax, shmall) = limits(ns);
        let info = ShmInfo64 {
            shmmax,
            shmmin: SHMMIN,
            shmmni: u64::from(SHMMNI),
            // SHMSEG is SHMMNI.
            shmseg: u64::from(SHMMNI),
            shmall,
        };
        Ok((info, t.max_idx()))
    })
}

fn allocated_bytes(file: &File) -> std::io::Result<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        file.metadata()?
            .blocks()
            .checked_mul(512)
            .ok_or_else(|| std::io::ErrorKind::InvalidData.into())
    }
    #[cfg(windows)]
    return super::super::host::allocated_bytes(file);
    #[cfg(not(any(unix, windows)))]
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "allocated file size is not available on this target",
    ))
}

/// `SHM_INFO` (`shmctl_shm_info`): `struct shm_info` and the highest
/// index in use. Resident pages are the host files' allocated blocks.
pub fn shm_info(ns: &Namespace) -> Result<(ShmInfo, i32), Errno> {
    with_table(ns, |t| {
        t.collect(ns);
        let rss: u64 = t
            .segs
            .iter()
            .filter_map(|s| {
                if s.anonymous.is_some() {
                    Some(s.closed_resident_bytes())
                } else {
                    let file = File::open(ns.host_dir().ok()?.join(&s.file)).ok()?;
                    allocated_bytes(&file).ok()
                }
            })
            .map(|bytes| bytes.div_ceil(PAGE_SIZE))
            .sum();
        let info = ShmInfo {
            used_ids: t.segs.len() as i32,
            shm_tot: t.total_pages(),
            shm_rss: rss,
            shm_swp: 0,
            swap_attempts: 0,
            swap_successes: 0,
        };
        Ok((info, t.max_idx()))
    })
}

/// `IPC_SET` (`shmctl_down`): the owner, group, and permissions.
pub fn set(ns: &Namespace, id: i32, perm: &PermSet, who: &Caller) -> Result<(), Errno> {
    with_table(ns, |t| {
        let s = t.by_id(id)?;
        if !s.perm.owned_by(who) {
            return Err(Errno(EPERM));
        }
        s.perm.update(perm)?;
        s.ctime = now();
        Ok(())
    })
}

/// `IPC_RMID` (`do_shm_rmid`): removed now if nothing maps it, else
/// marked (`SHM_DEST`) and its key made private.
pub fn rmid(ns: &Namespace, id: i32, who: &Caller) -> Result<(), Errno> {
    with_table(ns, |t| {
        let s = t.by_id(id)?;
        if !s.perm.owned_by(who) {
            return Err(Errno(EPERM));
        }
        s.perm.mode |= SHM_DEST;
        s.perm.key = IPC_PRIVATE;
        t.collect(ns);
        Ok(())
    })
}

/// `SHM_LOCK` and `SHM_UNLOCK` (`shmctl_do_lock`): the owner (or
/// `CAP_IPC_LOCK`), and for locking a memory-lock limit, set the
/// `SHM_LOCKED` bit; pages stay where the host keeps them.
pub fn lock(ns: &Namespace, id: i32, cmd: i32, who: &Caller, memlock: u64) -> Result<(), Errno> {
    with_table(ns, |t| {
        let s = t.by_id(id)?;
        if !who.capable() {
            if who.euid != s.perm.uid && who.euid != s.perm.cuid {
                return Err(Errno(EPERM));
            }
            if cmd == SHM_LOCK && memlock == 0 {
                return Err(Errno(EPERM));
            }
        }
        if cmd == SHM_LOCK {
            s.perm.mode |= SHM_LOCKED;
        } else {
            s.perm.mode &= !SHM_LOCKED;
        }
        Ok(())
    })
}

// These fixtures exercise the native, file-backed IPC namespace.
#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn ns(tag: &str) -> Namespace {
        let d = std::env::temp_dir().join(format!("rax-ipc-shm-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        Namespace::at(d)
    }

    fn me(euid: u32) -> Caller {
        Caller {
            pid: std::process::id() as i32,
            euid,
            egid: euid,
            groups: Vec::new(),
        }
    }

    #[test]
    fn segments_follow_shmget() {
        let n = ns("get");
        let who = me(1000);
        let a = get(&n, IPC_PRIVATE, 100, 0o600, &who).unwrap();
        let b = get(&n, IPC_PRIVATE, 100, 0o600, &who).unwrap();
        assert_eq!((a, b), (0, 1));
        assert_eq!(get(&n, IPC_PRIVATE, 0, 0o600, &who), Err(Errno(EINVAL)));
        assert_eq!(get(&n, 42, 10, 0o600, &who), Err(Errno(ENOENT)));
        let k = get(&n, 42, 10, IPC_CREAT | 0o640, &who).unwrap();
        assert_eq!(get(&n, 42, 5, 0, &who), Ok(k));
        assert_eq!(get(&n, 42, 11, 0, &who), Err(Errno(EINVAL)));
        assert_eq!(
            get(&n, 42, 10, IPC_CREAT | IPC_EXCL | 0o600, &who),
            Err(Errno(EEXIST))
        );
        // Another user: the other bits (none).
        assert_eq!(get(&n, 42, 10, 0o004, &me(7)), Err(Errno(EACCES)));
        assert_eq!(get(&n, 42, 10, 0, &me(7)), Ok(k));
        assert_eq!(
            get(&n, IPC_PRIVATE, 4096, SHM_HUGETLB | 0o600, &who),
            Err(Errno(ENOMEM))
        );
        let (ds, r) = stat(&n, k, super::super::IPC_STAT, &who).unwrap();
        let ds = ds.encode();
        assert_eq!(r, 0);
        assert_eq!(i32::from_le_bytes(ds[..4].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(ds[20..24].try_into().unwrap()), 0o640);
        assert_eq!(u64::from_le_bytes(ds[48..56].try_into().unwrap()), 10);
        assert_eq!(i32::from_le_bytes(ds[80..84].try_into().unwrap()), who.pid);
        // SHM_STAT takes an index and returns the identifier.
        assert_eq!(stat(&n, 2, SHM_STAT, &who).unwrap().1, k);
        assert_eq!(
            stat(&n, k + IPCMNI as i32, super::super::IPC_STAT, &who).err(),
            Some(Errno(EINVAL))
        );
        let _ = std::fs::remove_dir_all(n.dir());
    }

    #[test]
    fn attaches_and_removal_follow_shm_open_and_shm_close() {
        let n = ns("attach");
        let who = me(1000);
        let id = get(&n, 7, 8192, IPC_CREAT | 0o600, &who).unwrap();
        let nattch = |n: &Namespace| {
            let ds = stat(n, id, super::super::IPC_STAT, &who)
                .unwrap()
                .0
                .encode();
            u64::from_le_bytes(ds[88..96].try_into().unwrap())
        };
        let none = BTreeMap::new();
        let two = BTreeMap::from([(id, 2)]);
        publish(&n, who.pid, &none, &two).unwrap();
        assert_eq!(nattch(&n), 2);
        // A dead process's attaches do not count.
        let gone = BTreeMap::from([(id, 1)]);
        publish(&n, 999_999_999, &none, &gone).unwrap();
        assert_eq!(nattch(&n), 2);
        // Removal while attached: marked, its key private.
        rmid(&n, id, &who).unwrap();
        let ds = stat(&n, id, super::super::IPC_STAT, &who)
            .unwrap()
            .0
            .encode();
        assert_eq!(i32::from_le_bytes(ds[..4].try_into().unwrap()), IPC_PRIVATE);
        assert_eq!(
            u32::from_le_bytes(ds[20..24].try_into().unwrap()) & SHM_DEST,
            SHM_DEST
        );
        assert_eq!(get(&n, 7, 1, 0, &who), Err(Errno(ENOENT)));
        // The last detach removes it, and its file.
        let path = lookup_for_attach(&n, id, 0o444, &who).unwrap().path;
        publish(&n, who.pid, &two, &none).unwrap();
        assert_eq!(
            stat(&n, id, super::super::IPC_STAT, &who).err(),
            Some(Errno(EINVAL))
        );
        assert!(!path.exists());
        // Ownership for changes.
        let id = get(&n, IPC_PRIVATE, 1, 0o600, &who).unwrap();
        assert_eq!(rmid(&n, id, &me(7)), Err(Errno(EPERM)));
        assert_eq!(lock(&n, id, SHM_LOCK, &who, 0), Err(Errno(EPERM)));
        lock(&n, id, SHM_LOCK, &who, 65536).unwrap();
        let mut perm = [0u8; super::super::IPC64_PERM];
        perm[4..8].copy_from_slice(&5u32.to_le_bytes());
        perm[20..24].copy_from_slice(&0o644u32.to_le_bytes());
        set(&n, id, &PermSet::decode(&perm), &who).unwrap();
        let ds = stat(&n, id, super::super::IPC_STAT, &who)
            .unwrap()
            .0
            .encode();
        assert_eq!(
            u32::from_le_bytes(ds[20..24].try_into().unwrap()),
            0o644 | SHM_LOCKED
        );
        assert_eq!(u32::from_le_bytes(ds[4..8].try_into().unwrap()), 5);
        rmid(&n, id, &who).unwrap();
        assert_eq!(ipc_info(&n).unwrap().1, 0);
        let _ = std::fs::remove_dir_all(n.dir());
    }
}
