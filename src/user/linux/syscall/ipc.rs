//! System V IPC system calls: `shmget`, `shmat`, `shmdt`, and `shmctl`
//! (`ipc/shm.c`); `semget`, `semop`, `semtimedop`, and `semctl`
//! (`ipc/sem.c`); `msgget`, `msgsnd`, `msgrcv`, and `msgctl` (`ipc/msg.c`);
//! over the namespace's objects ([`ipc`](super::super::ipc)).
//!
//! `shmat` maps shared segment backing, named as Linux names it
//! (`/SYSV<key> (deleted)`); after every call that changes the process's
//! mappings, and at `fork`, `execve`, and exit, the process publishes how
//! many mappings of each segment it has ([`sync_shm`]). A semaphore
//! operation that must wait tries again every [`RETRY`](super::locks::RETRY)
//! until it can, its timeout passes (`EAGAIN`), or a signal ends it
//! (`EINTR`: `semop` is never restarted). A message send or receive that
//! must wait does the same, a signal ending it with `-ERESTARTNOHAND`.

use crate::host::time::{Duration, Instant};
use std::collections::BTreeMap;
use std::sync::Arc;

use super::super::abi::errno::Errno;
use super::super::abi::errno_table::*;
use super::super::abi::{MMAP_MIN_ADDR, PAGE_SIZE, READ_IMPLIES_EXEC, vma_flags};
use super::super::ipc::msg::{self, Message};
use super::super::ipc::sem::{self, SemBuf};
use super::super::ipc::shm::{self, SHM_EXEC, SHM_RDONLY, SHM_REMAP, SHM_RND};
use super::super::ipc::{
    Caller, IPC_INFO, IPC_RMID, IPC_SET, IPC_STAT, PermSet, ShmOwner, UndoList,
};
use super::super::process::{ProcState, Thread};
use super::super::signal::deliver::restart::ERESTARTNOHAND;
use super::super::wait::{Resume, Wait};
use super::mem::{PAGE_MASK, map_err, mman, page_align, perms, unmapped_area};
use super::{Ctx, SysResult};
use crate::user::mm::{Backing, Mapping, SharedObject};

/// `SHMLBA` (`COMPAT_SHMLBA` for a compatibility task): a page, except
/// that arm64 keeps ARM's 16 KiB for an ARM task
/// (`arch/arm64/include/asm/shmparam.h`).
fn shmlba(abi: super::super::abi::LinuxAbi) -> u64 {
    match abi {
        super::super::abi::LinuxAbi::Arm => 4 * PAGE_SIZE,
        _ => PAGE_SIZE,
    }
}
/// `RLIMIT_MEMLOCK`.
const RLIMIT_MEMLOCK: usize = 8;

/// The caller's credentials.
pub(super) fn caller(p: &ProcState) -> Caller {
    Caller {
        pid: p.pid,
        euid: p.creds.1,
        egid: p.creds.3,
        groups: p.groups.clone(),
    }
}

/// `shmget`.
pub fn shmget(c: &mut Ctx<'_>, key: i32, size: u64, flags: i32) -> SysResult {
    let who = caller(c.p);
    shm::get(&c.p.ipc.ns, key, size, flags, &who).map(|id| id as u64)
}

/// `shmat` (`do_shmat`): the address checks, the segment and access, then
/// the mapping, at the address given (`SHM_RND` rounding it down, and
/// without `SHM_REMAP` only where nothing is mapped) or where `mmap` would
/// place it.
pub fn shmat(c: &mut Ctx<'_>, id: i32, addr: u64, flags: i32) -> SysResult {
    if id < 0 {
        return Err(Errno(EINVAL));
    }
    let mut addr = addr;
    let fixed = addr != 0;
    let shmlba = shmlba(c.p.abi);
    if fixed {
        // Without __ARCH_FORCE_SHMLBA, an address the alignment rounds
        // needs SHM_RND only when it is not page-aligned either.
        if addr & (shmlba - 1) != 0 {
            if flags & SHM_RND != 0 {
                addr &= !(shmlba - 1);
                if addr == 0 && flags & SHM_REMAP != 0 {
                    return Err(Errno(EINVAL));
                }
            } else if addr & (PAGE_SIZE - 1) != 0 {
                return Err(Errno(EINVAL));
            }
        }
    } else if flags & SHM_REMAP != 0 {
        return Err(Errno(EINVAL));
    }
    let (mut prot, mut access, writable) = if flags & SHM_RDONLY != 0 {
        (mman::PROT_READ, 0o444, false)
    } else {
        (mman::PROT_READ | mman::PROT_WRITE, 0o666, true)
    };
    if flags & SHM_EXEC != 0 {
        prot |= mman::PROT_EXEC;
        access |= 0o111;
    }
    let who = caller(c.p);
    let seg = shm::lookup_for_attach(&c.p.ipc.ns, id, access, &who)?;
    let file = seg.open(writable)?;
    let len = page_align(seg.segsz).ok_or(Errno(EINVAL))?;
    if fixed
        && flags & SHM_REMAP == 0
        && (addr.checked_add(seg.segsz).is_none() || !c.p.space.is_free(addr, len))
    {
        return Err(Errno(EINVAL));
    }
    // do_mmap.
    if prot & mman::PROT_READ != 0 && c.p.persona & READ_IMPLIES_EXEC != 0 {
        prot |= mman::PROT_EXEC;
    }
    let start = if fixed {
        let task = c.p.abi.task_size();
        if len > task || addr > task - len {
            return Err(Errno(ENOMEM));
        }
        if addr < MMAP_MIN_ADDR {
            return Err(Errno(EPERM));
        }
        addr
    } else {
        unmapped_area(c, 0, len, 0)?
    };
    // do_mmap: under mlockall(MCL_FUTURE) the attach is locked and must
    // fit RLIMIT_MEMLOCK.
    let lock = c.p.mm().def_lock;
    if !super::mlock::future_ok(c.p, lock, len) {
        return Err(Errno(EAGAIN));
    }
    // SHM_REMAP over a sealed range fails as do_mmap's unmapping does.
    if super::mseal::sealed_in(c.p, start, len) {
        return Err(Errno(EPERM));
    }
    let object = SharedObject::sysv(file, writable, id).map_err(Errno::from)?;
    super::mlock::unmapped(c.p, start, len);
    c.p.space
        .map(
            start,
            len,
            Mapping {
                perms: perms(c.p.abi, prot),
                backing: Backing::Shared {
                    object: Arc::new(object),
                    offset: 0,
                },
                shared: true,
                name: Some(format!("/SYSV{:08x} (deleted)", seg.key as u32).into()),
                flags: (if writable { 0 } else { vma_flags::DENY_WRITE }) | lock,
            },
        )
        .map_err(map_err)?;
    super::mlock::mapped(c.p, lock, len);
    if lock & vma_flags::LOCKED != 0 {
        let _ = super::mlock::populate(c.p, start, start + len, true);
    }
    Ok(start)
}

/// `shmdt` (`ksys_shmdt`): the first segment mapping at or after `addr`
/// that maps its segment from where `addr` would (its offset), then the
/// following ones of the same attach within the segment's size. The
/// unmapping's failure is ignored, so a sealed mapping stays.
pub fn shmdt(c: &mut Ctx<'_>, addr: u64) -> SysResult {
    if addr & PAGE_MASK != 0 {
        return Err(Errno(EINVAL));
    }
    let vmas = c.p.space.vma_snapshot();
    let at_offset = |v: &crate::user::mm::Vma| match &v.backing {
        Backing::Shared { object, offset } if object.sysv_id().is_some() => {
            (v.start >= addr && v.start - addr == *offset).then(|| object.clone())
        }
        _ => None,
    };
    let mut rest = vmas.iter().filter(|v| v.end > addr);
    let mut found = None;
    for v in rest.by_ref() {
        if let Some(object) = at_offset(v) {
            detach(c, v)?;
            found = Some(object);
            break;
        }
    }
    let Some(attach) = found else {
        return Err(Errno(EINVAL));
    };
    let size = page_align(attach.len()).unwrap_or(u64::MAX);
    for v in rest {
        if v.end - addr > size {
            break;
        }
        if at_offset(v).is_some_and(|o| Arc::ptr_eq(&o, &attach)) {
            detach(c, v)?;
        }
    }
    Ok(0)
}

/// Unmaps one attach VMA unless it is sealed (`do_vmi_align_munmap`
/// failing, its error ignored by `shmdt`).
fn detach(c: &mut Ctx<'_>, v: &crate::user::mm::Vma) -> Result<(), Errno> {
    if v.flags & vma_flags::SEALED != 0 {
        return Ok(());
    }
    super::mlock::unmapped(c.p, v.start, v.len());
    c.p.space.unmap(v.start, v.len()).map_err(map_err)
}

/// `shmctl` (`ksys_shmctl`).
pub fn shmctl(c: &mut Ctx<'_>, id: i32, cmd: i32, buf: u64) -> SysResult {
    if cmd < 0 || id < 0 {
        return Err(Errno(EINVAL));
    }
    let who = caller(c.p);
    let ns = c.p.ipc.ns.clone();
    match cmd {
        IPC_INFO => {
            let (info, r) = shm::ipc_info(&ns)?;
            c.write_mem(buf, &info.encode())?;
            Ok(r as u64)
        }
        shm::SHM_INFO => {
            let (info, r) = shm::shm_info(&ns)?;
            c.write_mem(buf, &info.encode())?;
            Ok(r as u64)
        }
        IPC_STAT | shm::SHM_STAT | shm::SHM_STAT_ANY => {
            let (ds, r) = shm::stat(&ns, id, cmd, &who)?;
            c.write_mem(buf, &ds.encode())?;
            Ok(r as u64)
        }
        IPC_SET => {
            let b = c.read_mem(buf, shm::SHMID64_DS)?;
            shm::set(&ns, id, &PermSet::decode(&b), &who)?;
            Ok(0)
        }
        IPC_RMID => {
            shm::rmid(&ns, id, &who)?;
            Ok(0)
        }
        shm::SHM_LOCK | shm::SHM_UNLOCK => {
            let memlock = c.p.rlimits[RLIMIT_MEMLOCK].0;
            shm::lock(&ns, id, cmd, &who, memlock)?;
            Ok(0)
        }
        _ => Err(Errno(EINVAL)),
    }
}

/// Publishes how many mappings of each System V segment the process has,
/// if that changed (`shm_open` and `shm_close` for every mapping the last
/// call made or removed).
pub fn sync_shm(p: &mut ProcState) {
    let mut counts = BTreeMap::new();
    for v in p.space.vma_snapshot() {
        if let Backing::Shared { object, .. } = &v.backing
            && let Some(id) = object.sysv_id()
        {
            *counts.entry(id).or_insert(0u32) += 1;
        }
    }
    if let Some(record) = &p.ipc.closed_mappings {
        let owner = ShmOwner::Closed(Arc::as_ptr(record) as usize);
        let mut before = record.lock().unwrap_or_else(|err| err.into_inner());
        if counts != *before && shm::publish_for(&p.ipc.ns, owner, p.pid, &before, &counts).is_ok()
        {
            *before = counts;
        }
        return;
    }
    if counts != p.ipc.shm_published
        && shm::publish(&p.ipc.ns, p.pid, &p.ipc.shm_published, &counts).is_ok()
    {
        p.ipc.shm_published = counts;
    }
}

/// In a new process: the mappings it inherited are its own attaches, and
/// it has no semaphore undo adjustments (`copy_semundo` without
/// `CLONE_SYSVSEM`).
pub fn forked(p: &mut ProcState) {
    p.ipc.sem_undo = false;
    if p.ipc.shm_published.is_empty() {
        return;
    }
    p.ipc.shm_published.clear();
    sync_shm(p);
}

/// `semget`.
pub fn semget(c: &mut Ctx<'_>, key: i32, nsems: i32, flags: i32) -> SysResult {
    let who = caller(c.p);
    sem::get(&c.p.ipc.ns, key, nsems, flags, &who).map(|id| id as u64)
}

/// `semtimedop` (`ksys_semtimedop`, `do_semtimedop`, `__do_semtimedop`),
/// and `semop` without a timeout: the timeout's copy, the operation count,
/// the operations' copy, the identifier, the timeout's value, then the
/// operations. The timeout is a `struct __kernel_timespec` (a
/// compatibility caller's padding cleared), or through the `ipc`
/// multiplexer's `SEMTIMEDOP` a `struct old_timespec32` ([`Ctx::time32`]).
pub fn semtimedop(c: &mut Ctx<'_>, id: i32, sops: u64, nsops: u32, timeout: u64) -> SysResult {
    let resumed = c.resume.take();
    let waiting = resumed.is_some();
    let mut time = None;
    if !waiting && timeout != 0 {
        let t = c.get_timespec(timeout)?;
        time = Some((t.sec, t.nsec));
    }
    if nsops > sem::SEMOPM {
        return Err(Errno(E2BIG));
    }
    if nsops < 1 {
        return Err(Errno(EINVAL));
    }
    // OABI rounds the three 16-bit fields up to a multiple of four bytes.
    let stride = if c.arm_oabi { 8 } else { 6 };
    let raw = c.read_mem(sops, nsops as usize * stride)?;
    if id < 0 {
        return Err(Errno(EINVAL));
    }
    let deadline = match resumed {
        Some(Resume::Until(d)) => d,
        _ => match time {
            // timespec64_valid.
            Some((sec, nsec)) if sec < 0 || !(0..1_000_000_000).contains(&nsec) => {
                return Err(Errno(EINVAL));
            }
            Some((sec, nsec)) => Instant::now().checked_add(Duration::new(sec as u64, nsec as u32)),
            None => None,
        },
    };
    let ops: Vec<SemBuf> = raw
        .chunks_exact(stride)
        .map(|b| SemBuf {
            num: u16::from_le_bytes([b[0], b[1]]),
            op: i16::from_le_bytes([b[2], b[3]]),
            flg: i16::from_le_bytes([b[4], b[5]]),
        })
        .collect();
    // find_alloc_undo: the caller's undo list exists from here on, before
    // the set is even looked up.
    if ops.iter().any(|o| o.flg & sem::SEM_UNDO != 0) {
        c.t.sysvsem.get_or_insert_with(UndoList::new);
    }
    let who = caller(c.p);
    let tid = c.t.tid;
    match sem::semop_for(
        &c.p.ipc.ns,
        id,
        &ops,
        &who,
        tid,
        waiting,
        c.t.sysvsem.as_ref(),
    )? {
        sem::Outcome::Done => {
            if !c.p.ipc.ns.is_closed() && ops.iter().any(|o| o.flg & sem::SEM_UNDO != 0) {
                c.p.ipc.sem_undo = true;
            }
            Ok(0)
        }
        sem::Outcome::Wait => {
            let now = Instant::now();
            if deadline.is_some_and(|d| now >= d) {
                sem::stop_waiting(&c.p.ipc.ns, id, who.pid, tid);
                return Err(Errno(EAGAIN));
            }
            if c.signal_pending() {
                sem::stop_waiting(&c.p.ipc.ns, id, who.pid, tid);
                return Err(Errno(EINTR));
            }
            let soon = now + super::locks::RETRY;
            let until = deadline.map_or(soon, |d| d.min(soon));
            Err(c.block(Wait::until(Some(until)), Resume::Until(deadline)))
        }
    }
}

/// `semctl` (`ksys_semctl`).
pub fn semctl(c: &mut Ctx<'_>, id: i32, num: i32, cmd: i32, arg: u64) -> SysResult {
    if id < 0 {
        return Err(Errno(EINVAL));
    }
    let who = caller(c.p);
    let ns = c.p.ipc.ns.clone();
    let x86_64 = c.p.abi == super::super::abi::LinuxAbi::X86_64;
    match cmd {
        IPC_INFO | sem::SEM_INFO => {
            let (b, r) = sem::info(&ns, cmd)?;
            c.write_mem(arg, &b)?;
            Ok(r as u64)
        }
        IPC_STAT | sem::SEM_STAT | sem::SEM_STAT_ANY => {
            let (ds, r) = sem::stat(&ns, id, cmd, &who)?;
            c.write_mem(arg, &ds.encode(x86_64))?;
            Ok(r as u64)
        }
        sem::GETALL => {
            let (_, vals) = sem::read(&ns, id, num, cmd, &who)?;
            let b: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            c.write_mem(arg, &b)?;
            Ok(0)
        }
        sem::GETVAL | sem::GETPID | sem::GETNCNT | sem::GETZCNT => {
            sem::read(&ns, id, num, cmd, &who).map(|(v, _)| v as u64)
        }
        sem::SETALL => {
            let n = sem::nsems(&ns, id, &who)?;
            let b = c.read_mem(arg, n * 2)?;
            let vals: Vec<i32> = b
                .chunks_exact(2)
                .map(|w| i32::from(u16::from_le_bytes([w[0], w[1]])))
                .collect();
            sem::write(&ns, id, None, &vals, &who)?;
            Ok(0)
        }
        // A little-endian 64-bit ABI's int in the unsigned long.
        sem::SETVAL => {
            sem::write(&ns, id, Some(num), &[arg as u32 as i32], &who)?;
            Ok(0)
        }
        IPC_SET => {
            let len = if x86_64 { 104 } else { 88 };
            let b = c.read_mem(arg, len)?;
            sem::set(&ns, id, &PermSet::decode(&b), &who)?;
            Ok(0)
        }
        IPC_RMID => {
            sem::rmid(&ns, id, &who)?;
            Ok(0)
        }
        _ => Err(Errno(EINVAL)),
    }
}

/// `msgget`.
pub fn msgget(c: &mut Ctx<'_>, key: i32, flags: i32) -> SysResult {
    let who = caller(c.p);
    msg::get(&c.p.ipc.ns, key, flags, &who).map(|id| id as u64)
}

/// A send or receive that must wait: again shortly, unless a signal ends
/// it (`-ERESTARTNOHAND`).
fn wait_retry(c: &mut Ctx<'_>) -> Errno {
    if c.signal_pending() {
        return Errno(ERESTARTNOHAND);
    }
    c.block(
        Wait::until(Some(Instant::now() + super::locks::RETRY)),
        Resume::Retry,
    )
}

/// The `long` of a `struct msgbuf`'s type: a compatibility caller's
/// `struct compat_msgbuf` has a 32-bit one.
fn mtype_size(c: &Ctx<'_>) -> u64 {
    if c.compat { 4 } else { 8 }
}

/// `msgsnd` (`ksys_msgsnd`, `do_msgsnd`; `compat_ksys_msgsnd`): the type's
/// copy, the size, the identifier, and the type, the text's copy, then the
/// send. A compatibility caller's size and type are sign-extended.
pub fn msgsnd(c: &mut Ctx<'_>, id: i32, msgp: u64, msgsz: u64, flags: i32) -> SysResult {
    let long = mtype_size(c);
    let mtype = if c.compat {
        i64::from(c.read_u32(msgp)? as i32)
    } else {
        c.read_u64(msgp)? as i64
    };
    if msgsz > msg::MSGMAX as u64 || id < 0 || mtype < 1 {
        return Err(Errno(EINVAL));
    }
    let text = c.read_mem(msgp + long, msgsz as usize)?;
    let waiting = c.resume.take().is_some();
    let who = caller(c.p);
    let m = Message { mtype, text };
    match msg::send(&c.p.ipc.ns, id, &m, flags, &who, waiting)? {
        msg::Outcome::Done(()) => Ok(0),
        msg::Outcome::Wait => Err(wait_retry(c)),
    }
}

/// `msgrcv` (`do_msgrcv`): the identifier and size, `MSG_COPY`'s flags
/// and its copy of the buffer, then the receive, the message's type and
/// text copied out (a failed copy loses it, as the kernel's does); a
/// compatibility caller's `struct compat_msgbuf` (`compat_do_msg_fill`)
/// has a 32-bit type.
pub fn msgrcv(
    c: &mut Ctx<'_>,
    id: i32,
    msgp: u64,
    bufsz: u64,
    msgtyp: i64,
    flags: i32,
) -> SysResult {
    if id < 0 || (bufsz as i64) < 0 {
        return Err(Errno(EINVAL));
    }
    let mut copy = 0;
    if flags & msg::MSG_COPY != 0 {
        if flags & msg::MSG_EXCEPT != 0 || flags & super::super::ipc::IPC_NOWAIT == 0 {
            return Err(Errno(EINVAL));
        }
        // prepare_copy (CONFIG_CHECKPOINT_RESTORE): load_msg of the
        // buffer, at most msg_ctlmax bytes of it, before the queue is
        // looked up.
        copy = bufsz.min(msg::MSGMAX as u64);
        c.read_mem(msgp, copy as usize)?;
    }
    let waiting = c.resume.take().is_some();
    let who = caller(c.p);
    let want = msg::Want {
        bufsz,
        msgtyp,
        flags,
        copy,
    };
    match msg::receive(&c.p.ipc.ns, id, want, &who, waiting)? {
        msg::Outcome::Done(m) => {
            if c.compat {
                c.write_u32(msgp, m.mtype as u32)?;
            } else {
                c.write_u64(msgp, m.mtype as u64)?;
            }
            c.write_mem(msgp + mtype_size(c), &m.text)?;
            Ok(m.text.len() as u64)
        }
        msg::Outcome::Wait => Err(wait_retry(c)),
    }
}

/// `msgctl` (`ksys_msgctl`).
pub fn msgctl(c: &mut Ctx<'_>, id: i32, cmd: i32, buf: u64) -> SysResult {
    if id < 0 || cmd < 0 {
        return Err(Errno(EINVAL));
    }
    let who = caller(c.p);
    let ns = c.p.ipc.ns.clone();
    match cmd {
        IPC_INFO | msg::MSG_INFO => {
            let (b, r) = msg::info(&ns, cmd)?;
            c.write_mem(buf, &b)?;
            Ok(r as u64)
        }
        IPC_STAT | msg::MSG_STAT | msg::MSG_STAT_ANY => {
            let (ds, r) = msg::stat(&ns, id, cmd, &who)?;
            c.write_mem(buf, &ds.encode())?;
            Ok(r as u64)
        }
        IPC_SET => {
            let b = c.read_mem(buf, msg::MSQID64_DS)?;
            let qbytes = u64::from_le_bytes(b[88..96].try_into().unwrap());
            msg::set(&ns, id, &PermSet::decode(&b), qbytes, &who)?;
            Ok(0)
        }
        IPC_RMID => {
            msg::rmid(&ns, id, &who)?;
            Ok(0)
        }
        _ => Err(Errno(EINVAL)),
    }
}

/// Apply undo adjustments when the last holder of the list releases it.
pub fn leave_undo_list(p: &mut ProcState, undo: &UndoList, others: bool) {
    if p.ipc.ns.is_closed() {
        sem::retire_closed_task(&p.ipc.ns, p.pid, None, Some(undo));
    } else if !others && p.ipc.sem_undo {
        sem::exit(&p.ipc.ns, p.pid);
        p.ipc.sem_undo = false;
    }
}

/// The scheduler retires waits and undo references before disposing of
/// closed threads. Hosted tasks retain their process-level bookkeeping.
pub(in crate::user::linux) fn exit_closed_task(p: &ProcState, task: &mut Thread) {
    if p.ipc.ns.is_closed() {
        let undo = task.sysvsem.take();
        sem::retire_closed_task(&p.ipc.ns, p.pid, Some(task.tid), undo.as_ref());
    }
}

fn release_shm(p: &mut ProcState) {
    if let Some(record) = p.ipc.closed_mappings.take() {
        let owner = ShmOwner::Closed(Arc::as_ptr(&record) as usize);
        // CLONE_VM processes share the mappings. Only the last user to
        // release this address space detaches its VMA references.
        if let Ok(record) = Arc::try_unwrap(record) {
            let before = record.into_inner().unwrap_or_else(|err| err.into_inner());
            if !before.is_empty() {
                let _ = shm::publish_for(&p.ipc.ns, owner, p.pid, &before, &BTreeMap::new());
            }
        }
    } else if !p.ipc.shm_published.is_empty() {
        let _ = shm::publish(&p.ipc.ns, p.pid, &p.ipc.shm_published, &BTreeMap::new());
        p.ipc.shm_published.clear();
    }
}

/// `exit_mmap` during exec. The incoming address space starts detached.
pub(in crate::user::linux) fn exec_release(p: &mut ProcState) {
    release_shm(p);
    if p.ipc.ns.is_closed() {
        p.ipc.closed_mappings = Some(Default::default());
    }
}

/// At exit: release the mappings and hosted semaphore undo adjustments.
pub fn exit(p: &mut ProcState) {
    if p.ipc.sem_undo {
        sem::exit(&p.ipc.ns, p.pid);
        p.ipc.sem_undo = false;
    }
    release_shm(p);
}
