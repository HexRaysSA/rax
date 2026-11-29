//! Darwin POSIX named semaphores. Closed guests share objects only within
//! their process family. The host-services profile retains its native adapter.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::user::darwin::abi::{Errno, tables::nr};
use crate::user::darwin::arch::{Rv, SysResult};
use crate::user::darwin::fd::{FileKind, OpenFile};
use crate::user::darwin::io::{O_ACCMODE, O_CREAT, O_EXCL, O_STATUS_FLAGS};
use crate::user::darwin::syscall::{Ctx, sleep_no_restart};
use crate::user::darwin::wait::{Wait, next_seq};

#[cfg(target_os = "macos")]
mod host;

#[cfg(target_os = "macos")]
pub use host::{POLL, sem_close, sem_open, sem_post, sem_trywait, sem_unlink, sem_wait};

const NUL_INCLUSIVE_NAME_LIMIT: usize = 31;
const INITIAL_VALUE_MAX: u32 = 32767;
const LIVE_OBJECT_LIMIT: usize = 1024;

#[derive(Default)]
pub(crate) struct Namespace {
    names: BTreeMap<Vec<u8>, Arc<Semaphore>>,
    live: Arc<AtomicUsize>,
}

#[derive(Debug)]
pub struct Semaphore {
    uid: u32,
    gid: u32,
    mode: u16,
    live: Arc<AtomicUsize>,
    state: Mutex<State>,
}

#[derive(Debug)]
struct State {
    count: u64,
    waiters: BTreeMap<u64, Arc<AtomicBool>>,
}

impl State {
    fn post(&mut self) -> Result<(), Errno> {
        if let Some((_, ready)) = self.waiters.pop_first() {
            ready.store(true, Ordering::Release);
        } else {
            self.count = self.count.checked_add(1).ok_or(Errno::EOVERFLOW)?;
        }
        Ok(())
    }

    fn try_acquire(&mut self) -> bool {
        if self.count == 0 {
            return false;
        }
        self.count -= 1;
        true
    }
}

impl Drop for Semaphore {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Semaphore {
    fn check_access(&self, uid: u32, gid: u32, flags: u32) -> Result<(), Errno> {
        let requested =
            (if flags & 1 != 0 { 0o400 } else { 0 }) | (if flags & 2 != 0 { 0o200 } else { 0 });
        let mask = if uid == self.uid {
            requested
        } else if gid == self.gid {
            requested >> 3
        } else {
            requested >> 6
        };
        if uid == 0 || self.mode & mask == mask {
            Ok(())
        } else {
            Err(Errno::EACCES)
        }
    }

    fn acquire(self: &Arc<Self>) -> Option<PendingWait> {
        let mut state = self.state.lock().unwrap();
        if state.try_acquire() {
            return None;
        }
        let sequence = next_seq();
        let ready = Arc::new(AtomicBool::new(false));
        state.waiters.insert(sequence, Arc::clone(&ready));
        Some(PendingWait {
            semaphore: Arc::clone(self),
            sequence,
            ready,
            consumed: false,
        })
    }
}

/// The entered operation retains the original semaphore across a parked wait.
/// A post reserves a permit for the oldest waiter before making it runnable.
#[derive(Debug)]
pub(crate) struct PendingWait {
    semaphore: Arc<Semaphore>,
    sequence: u64,
    ready: Arc<AtomicBool>,
    consumed: bool,
}

impl PendingWait {
    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn finish(mut self) -> SysResult {
        self.consumed = self.ready();
        if self.consumed {
            Ok(Rv::one(0))
        } else {
            Err(Errno::EINTR)
        }
    }
}

impl Drop for PendingWait {
    fn drop(&mut self) {
        if self.consumed {
            return;
        }
        let mut state = self.semaphore.state.lock().unwrap();
        if state.waiters.remove(&self.sequence).is_none() {
            // A cancelled or terminated waiter returns a reserved permit.
            let _ = state.post();
        }
    }
}

impl Namespace {
    fn open(
        &mut self,
        name: Vec<u8>,
        flags: u32,
        mode: u32,
        value: u32,
        uid: u32,
        gid: u32,
    ) -> Result<Arc<Semaphore>, Errno> {
        let create = flags & O_CREAT != 0;
        if create && value > INITIAL_VALUE_MAX {
            return Err(Errno::EINVAL);
        }
        if let Some(semaphore) = self.names.get(&name) {
            if create && flags & O_EXCL != 0 {
                return Err(Errno::EEXIST);
            }
            // XNU converts user O_* access bits to FREAD/FWRITE with FFLAGS.
            semaphore.check_access(uid, gid, flags.wrapping_add(1))?;
            return Ok(Arc::clone(semaphore));
        }
        if !create {
            return Err(Errno::ENOENT);
        }
        if self.live.load(Ordering::Relaxed) >= LIVE_OBJECT_LIMIT {
            return Err(Errno::ENOSPC);
        }
        self.live.fetch_add(1, Ordering::Relaxed);
        let semaphore = Arc::new(Semaphore {
            uid,
            gid,
            mode: (mode & 0o7777) as u16,
            live: Arc::clone(&self.live),
            state: Mutex::new(State {
                count: u64::from(value),
                waiters: BTreeMap::new(),
            }),
        });
        self.names.insert(name, Arc::clone(&semaphore));
        Ok(semaphore)
    }

    fn unlink(&mut self, name: &[u8], uid: u32, gid: u32) -> Result<(), Errno> {
        let semaphore = self.names.get(name).ok_or(Errno::ENOENT)?;
        // The native unlink access check passes the object's stored mode.
        semaphore.check_access(uid, gid, u32::from(semaphore.mode))?;
        self.names.remove(name);
        Ok(())
    }
}

fn read_name(ctx: &Ctx<'_>, address: u64) -> Result<Vec<u8>, Errno> {
    let name = ctx.path(address)?;
    if name.len() >= NUL_INCLUSIVE_NAME_LIMIT {
        return Err(Errno::ENAMETOOLONG);
    }
    Ok(name)
}

fn open(ctx: &mut Ctx<'_>, address: u64, flags: u32, mode: u32, value: u32) -> SysResult {
    let name = read_name(ctx, address)?;
    let limit = ctx.proc.rlimits[8].0;
    ctx.proc.fds.lowest_free(0, limit)?;
    let (_, uid, _, gid) = ctx.proc.creds;
    let family = ctx.proc.family.as_ref().ok_or(Errno::EPERM)?;
    let semaphore = family.semaphores(|ns| ns.open(name, flags, mode, value, uid, gid))?;
    let file = Arc::new(OpenFile {
        kind: FileKind::ClosedSem(semaphore),
        path: None,
        flags: Mutex::new(flags & (O_ACCMODE | O_STATUS_FLAGS)),
    });
    let fd = ctx.proc.fds.install(file, false, 0, limit)?;
    Ok(Rv::one(fd as u64))
}

fn unlink(ctx: &Ctx<'_>, address: u64) -> SysResult {
    let name = read_name(ctx, address)?;
    let (_, uid, _, gid) = ctx.proc.creds;
    let family = ctx.proc.family.as_ref().ok_or(Errno::EPERM)?;
    family.semaphores(|ns| ns.unlink(&name, uid, gid))?;
    Ok(Rv::one(0))
}

fn operate(ctx: &mut Ctx<'_>, number: u32, fd: i32) -> SysResult {
    if let Some(waiter) = ctx.thread.posix_sem_wait.take() {
        return waiter.finish();
    }
    let file = ctx.proc.fds.file(fd)?;
    let FileKind::ClosedSem(semaphore) = &file.kind else {
        return Err(Errno::EBADF);
    };
    match number {
        nr::SEM_CLOSE => super::file::close(ctx, fd),
        nr::SEM_POST => semaphore.state.lock().unwrap().post().map(|()| Rv::one(0)),
        nr::SEM_TRYWAIT => {
            if semaphore.state.lock().unwrap().try_acquire() {
                Ok(Rv::one(0))
            } else {
                Err(Errno::EAGAIN)
            }
        }
        nr::SEM_WAIT | nr::SEM_WAIT_NOCANCEL => {
            if let Some(waiter) = semaphore.acquire() {
                let result = sleep_no_restart(ctx, Wait::until(None));
                if ctx.thread.wait.is_some() {
                    ctx.thread.posix_sem_wait = Some(waiter);
                }
                result
            } else {
                Ok(Rv::one(0))
            }
        }
        _ => unreachable!("POSIX semaphore operation"),
    }
}

pub(super) fn call(ctx: &mut Ctx<'_>, number: u32, args: &[u64; 8]) -> SysResult {
    if ctx.proc.config.host_services {
        #[cfg(target_os = "macos")]
        return host::call(ctx, number, args);
        #[cfg(not(target_os = "macos"))]
        return Err(Errno::ENOSYS);
    }
    match number {
        nr::SEM_OPEN => open(ctx, args[0], args[1] as u32, args[2] as u32, args[3] as u32),
        nr::SEM_UNLINK => unlink(ctx, args[0]),
        _ => operate(ctx, number, args[0] as i32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posts_preserve_wait_order_and_return_an_unused_reservation() {
        let mut family = Namespace::default();
        let semaphore = family
            .open(b"order".to_vec(), O_CREAT, 0o600, 0, 501, 20)
            .unwrap();
        let first = semaphore.acquire().unwrap();
        let second = semaphore.acquire().unwrap();
        let third = semaphore.acquire().unwrap();
        drop(second);
        semaphore.state.lock().unwrap().post().unwrap();
        assert!(first.ready());
        assert!(!third.ready());
        assert!(!semaphore.state.lock().unwrap().try_acquire());
        drop(first);
        assert!(third.ready());
        assert_eq!(third.finish(), Ok(Rv::one(0)));
        assert!(!semaphore.state.lock().unwrap().try_acquire());
    }

    #[test]
    fn unlinked_handles_keep_object_charge_and_names_are_family_private() {
        let mut family = Namespace::default();
        let mut other = Namespace::default();
        let name = b"one".to_vec();
        let semaphore = family
            .open(name.clone(), O_CREAT, 0o600, 0, 501, 20)
            .unwrap();
        assert!(matches!(
            other.open(name.clone(), 0, 0, 0, 501, 20),
            Err(Errno::ENOENT)
        ));
        assert!(matches!(
            family.open(name.clone(), 0, 0, 0, 502, 20),
            Err(Errno::EACCES)
        ));
        let waiter = semaphore.acquire().unwrap();
        family.unlink(&name, 501, 20).unwrap();
        drop(semaphore);
        assert_eq!(family.live.load(Ordering::Relaxed), 1);
        let replacement = family.open(name, O_CREAT, 0o600, 0, 501, 20).unwrap();
        replacement.state.lock().unwrap().post().unwrap();
        assert!(!waiter.ready());
        drop(waiter);
        assert_eq!(family.live.load(Ordering::Relaxed), 1);
    }
}
