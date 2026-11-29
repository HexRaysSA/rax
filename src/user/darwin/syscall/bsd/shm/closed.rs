//! A POSIX shared memory namespace owned by one closed Darwin process family.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::flags;
use crate::user::darwin::abi::{Errno, types::Stat};
use crate::user::darwin::arch::{Rv, SysResult};
use crate::user::darwin::fd::{FileKind, OpenFile};
use crate::user::darwin::io::{O_ACCMODE, O_CREAT, O_EXCL, O_RDWR, O_TRUNC};
use crate::user::darwin::syscall::Ctx;
use crate::user::mm::{SharedObject, anonymous_file};

const NAME_BYTES: usize = 32;
const MAX_NAMES: usize = 1024;
const MAX_BYTES: u64 = 256 << 20;

#[derive(Default)]
pub(crate) struct Namespace {
    names: BTreeMap<Vec<u8>, Arc<Object>>,
    bytes: Arc<AtomicU64>,
}

#[derive(Debug)]
pub struct Object {
    mode: u16,
    uid: u32,
    gid: u32,
    bytes: Arc<AtomicU64>,
    // An empty allocation is still a successful first ftruncate.
    backing: Mutex<Option<Arc<SharedObject>>>,
}

struct Charge {
    bytes: Arc<AtomicU64>,
    size: u64,
}

impl Drop for Charge {
    fn drop(&mut self) {
        self.bytes.fetch_sub(self.size, Ordering::Relaxed);
    }
}

impl Object {
    fn check_access(&self, uid: u32, gid: u32, owner_mask: u16) -> Result<(), Errno> {
        let mask = if uid == self.uid {
            owner_mask
        } else if gid == self.gid {
            owner_mask >> 3
        } else {
            owner_mask >> 6
        };
        if uid == 0 || self.mode & mask == mask {
            Ok(())
        } else {
            Err(Errno::EACCES)
        }
    }

    pub(crate) fn backing(&self) -> Option<Arc<SharedObject>> {
        self.backing.lock().unwrap().clone()
    }

    pub(crate) fn stat(&self) -> Stat {
        Stat {
            mode: self.mode,
            uid: self.uid,
            gid: self.gid,
            size: self.backing().map_or(0, |object| object.len() as i64),
            ..Stat::default()
        }
    }

    pub(crate) fn truncate(&self, length: i64, page: u64) -> SysResult {
        let length = u64::try_from(length).map_err(|_| Errno::EINVAL)?;
        let size = length.div_ceil(page) * page;
        let mut backing = self.backing.lock().unwrap();
        if backing.is_some() {
            return Err(Errno::EINVAL);
        }
        self.bytes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(size).filter(|total| *total <= MAX_BYTES)
            })
            .map_err(|_| Errno::ENOMEM)?;
        let charge = Arc::new(Charge {
            bytes: self.bytes.clone(),
            size,
        });
        let file = anonymous_file().map_err(Errno::from)?;
        file.set_len(size).map_err(Errno::from)?;
        *backing = Some(Arc::new(SharedObject::fixed_keeping(
            file,
            true,
            size,
            Some(charge),
        )));
        Ok(Rv::one(0))
    }
}

impl Namespace {
    fn open(
        &mut self,
        name: Vec<u8>,
        flags: u32,
        mode: u32,
        uid: u32,
        gid: u32,
    ) -> Result<Arc<Object>, Errno> {
        if let Some(object) = self.names.get(&name) {
            if flags & (O_CREAT | O_EXCL) == (O_CREAT | O_EXCL) {
                return Err(Errno::EEXIST);
            }
            if flags & O_TRUNC != 0 && object.backing.lock().unwrap().is_some() {
                return Err(Errno::EINVAL);
            }
            let requested = if flags & O_ACCMODE == O_RDWR {
                0o600
            } else {
                0o400
            };
            object.check_access(uid, gid, requested)?;
            return Ok(object.clone());
        }
        if flags & O_CREAT == 0 {
            return Err(Errno::ENOENT);
        }
        if self.names.len() >= MAX_NAMES {
            return Err(Errno::ENOSPC);
        }
        // XNU masks the requested mode to ALLPERMS and does not apply umask.
        let object = Arc::new(Object {
            mode: (mode & 0o7777) as u16,
            uid,
            gid,
            bytes: self.bytes.clone(),
            backing: Mutex::new(None),
        });
        self.names.insert(name, object.clone());
        Ok(object)
    }
}

fn name(ctx: &Ctx<'_>, address: u64) -> Result<Vec<u8>, Errno> {
    let name = ctx.cstr(address, NAME_BYTES)?;
    if name.is_empty() {
        return Err(Errno::EINVAL);
    }
    Ok(name)
}

pub(crate) fn open(ctx: &mut Ctx<'_>, address: u64, oflag: u32, mode: u32) -> SysResult {
    let name = name(ctx, address)?;
    let limit = ctx.proc.rlimits[8].0;
    ctx.proc.fds.lowest_free(0, limit)?;
    let flags = flags(ctx.proc, oflag)?;
    let (_, uid, _, gid) = ctx.proc.creds;
    let family = ctx.proc.family.as_ref().ok_or(Errno::EPERM)?;
    let object = family.shared_memory(|shm| shm.open(name, flags, mode, uid, gid))?;
    let file = Arc::new(OpenFile {
        kind: FileKind::ClosedShm(object),
        path: None,
        flags: Mutex::new(flags & O_ACCMODE),
    });
    let fd = ctx.proc.fds.install(file, true, 0, limit)?;
    Ok(Rv::one(fd as u64))
}

pub(crate) fn unlink(ctx: &Ctx<'_>, address: u64) -> SysResult {
    let name = name(ctx, address)?;
    let (_, uid, _, gid) = ctx.proc.creds;
    let family = ctx.proc.family.as_ref().ok_or(Errno::EPERM)?;
    family.shared_memory(|shm| {
        let object = shm.names.get(&name).ok_or(Errno::ENOENT)?;
        if uid != object.uid {
            object.check_access(uid, gid, 0o200)?;
        }
        shm.names.remove(&name);
        Ok(Rv::one(0))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespaces_and_unlinked_mapping_charges_are_independent() {
        let name = b"/same".to_vec();
        let mut family = Namespace::default();
        let mut other = Namespace::default();
        let first = family
            .open(name.clone(), O_CREAT | O_EXCL | O_RDWR, 0o600, 501, 20)
            .unwrap();
        assert!(matches!(
            other.open(name.clone(), 0, 0, 501, 20),
            Err(Errno::ENOENT)
        ));
        let independent = other
            .open(name.clone(), O_CREAT | O_EXCL | O_RDWR, 0o400, 501, 20)
            .unwrap();
        assert!(matches!(
            other.open(name.clone(), O_RDWR, 0, 501, 20),
            Err(Errno::EACCES)
        ));
        assert!(matches!(first.truncate(i64::MAX, 4096), Err(Errno::ENOMEM)));
        assert!(first.truncate(MAX_BYTES as i64, 4096).is_ok());
        assert!(independent.truncate(0, 4096).is_ok());
        assert!(matches!(independent.truncate(1, 4096), Err(Errno::EINVAL)));
        let mapping = first.backing().unwrap();
        family.names.remove(&name);
        drop(first);

        let replacement = family
            .open(name, O_CREAT | O_EXCL | O_RDWR, 0o600, 501, 20)
            .unwrap();
        assert!(matches!(replacement.truncate(1, 4096), Err(Errno::ENOMEM)));
        drop(mapping);
        assert!(replacement.truncate(1, 4096).is_ok());
        assert_eq!(replacement.stat().size, 4096);
    }
}
