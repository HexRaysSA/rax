//! System V shared memory owned by a closed Darwin process family.

use std::sync::{Arc, Mutex};

use super::sysv_ipc::{
    Caller, IPC_CREAT, IPC_EXCL, IPC_RMID, IPC_SET, IPC_STAT, Permissions, timestamp,
};
use crate::user::darwin::abi::{Errno, tables::nr};
use crate::user::darwin::arch::{Rv, SysResult};
use crate::user::darwin::syscall::{Ctx, mem};
use crate::user::darwin::vm::{self, VM_INHERIT_SHARE, VM_PROT_READ, VM_PROT_WRITE, VmFlags};
use crate::user::mm::{AddressSpace, Backing, Mapping, SharedObject, anonymous_file};

const SHM_RDONLY: i32 = 0o10000;
const SHM_RND: i32 = 0o20000;
const SHMSEG_REMOVED: u16 = 0x0400;
const SHMSEG_ALLOCATED: u16 = 0x0800;
const MAX_SEGMENTS: usize = 32;
const MAX_ATTACHMENTS: usize = 8;
const MAX_SEGMENT_BYTES: u64 = 4 << 20;
const MAX_PAGES: u64 = 1024;
// The XNU IPC pool uses BSD btoc() even on a 16 KiB VM map.
const ACCOUNTING_PAGE_BYTES: u64 = 4 << 10;
pub(super) const STAT_BYTES: usize = 76;

#[derive(Default)]
struct Slot {
    generation: u16,
    segment: Option<Segment>,
}

struct Segment {
    permissions: Permissions,
    backing: Arc<SharedObject>,
    bytes: u64,
    pages: u64,
    last_pid: i32,
    count: u16,
    attached_at: u64,
    detached_at: u64,
    changed_at: u64,
    removed: bool,
}

impl Segment {
    fn encode(&self, generation: u16) -> [u8; STAT_BYTES] {
        let mut data = [0; STAT_BYTES];
        let flags = SHMSEG_ALLOCATED | if self.removed { SHMSEG_REMOVED } else { 0 };
        data[..24].copy_from_slice(&self.permissions.encode(generation, flags));
        if self.removed {
            // IPC_RMID hides the key while the segment still has attachments.
            data[20..24].fill(0);
        }
        data[24..32].copy_from_slice(&self.bytes.to_le_bytes());
        data[32..36].copy_from_slice(&self.last_pid.to_le_bytes());
        data[36..40].copy_from_slice(&self.permissions.creator.pid.to_le_bytes());
        data[40..42].copy_from_slice(&self.count.to_le_bytes());
        data[44..52].copy_from_slice(&self.attached_at.to_le_bytes());
        data[52..60].copy_from_slice(&self.detached_at.to_le_bytes());
        data[60..68].copy_from_slice(&self.changed_at.to_le_bytes());
        data
    }
}

#[derive(Default)]
pub(crate) struct Namespace {
    slots: [Slot; MAX_SEGMENTS],
    last_free: Option<usize>,
    committed: u64,
}

impl Namespace {
    pub(super) const IPCS_LIMITS: [u64; 5] = [
        MAX_SEGMENT_BYTES,
        1,
        MAX_SEGMENTS as u64,
        MAX_ATTACHMENTS as u64,
        MAX_PAGES,
    ];

    pub(super) fn next_stat(&self, start: usize) -> Option<(usize, [u8; STAT_BYTES])> {
        self.slots
            .iter()
            .enumerate()
            .skip(start)
            .find_map(|(index, slot)| {
                let segment = slot.segment.as_ref()?;
                Some((index, segment.encode(slot.generation)))
            })
    }

    fn index(id: i32) -> usize {
        (id as u16).into()
    }

    fn generation(id: i32) -> u16 {
        ((id as u32) >> 16) as u16
    }

    fn id(index: usize, generation: u16) -> i32 {
        (i32::from(generation) << 16) | index as i32
    }

    fn get(
        &mut self,
        key: i32,
        bytes: u64,
        flags: i32,
        who: Caller,
        page: u64,
    ) -> Result<i32, Errno> {
        if key != 0 {
            let found = self.slots.iter().enumerate().find_map(|(index, slot)| {
                let segment = slot.segment.as_ref()?;
                (!segment.removed && segment.permissions.key == key).then_some((
                    index,
                    slot.generation,
                    segment,
                ))
            });
            if let Some((index, generation, segment)) = found {
                // shmget checks all requested mode bits directly against the segment.
                let mode = (flags & 0o777) as u16;
                if segment.permissions.mode & mode != mode {
                    return Err(Errno::EACCES);
                }
                if bytes > segment.bytes {
                    return Err(Errno::EINVAL);
                }
                if flags & (IPC_CREAT | IPC_EXCL) == IPC_CREAT | IPC_EXCL {
                    return Err(Errno::EEXIST);
                }
                return Ok(Self::id(index, generation));
            }
            if flags & IPC_CREAT == 0 {
                return Err(Errno::ENOENT);
            }
        }
        if !(1..=MAX_SEGMENT_BYTES).contains(&bytes) {
            return Err(Errno::EINVAL);
        }
        let index = self
            .last_free
            .or_else(|| self.slots.iter().position(|slot| slot.segment.is_none()))
            .ok_or(Errno::ENOSPC)?;
        let pages = bytes.div_ceil(page) * (page / ACCOUNTING_PAGE_BYTES);
        if self.committed + pages > MAX_PAGES {
            return Err(Errno::ENOMEM);
        }
        // A later exec can attach in a map using larger pages than the creator.
        let backing_page = page.max(16 << 10);
        let backing_bytes = bytes.div_ceil(backing_page) * backing_page;
        let file = anonymous_file().map_err(Errno::from)?;
        file.set_len(backing_bytes).map_err(Errno::from)?;
        let backing = Arc::new(SharedObject::fixed(file, true, backing_bytes));
        let slot = &mut self.slots[index];
        slot.generation = (slot.generation + 1) & 0x7fff;
        slot.segment = Some(Segment {
            permissions: Permissions::new(key, flags, who),
            backing,
            bytes,
            pages,
            last_pid: 0,
            count: 0,
            attached_at: 0,
            detached_at: 0,
            changed_at: timestamp(),
            removed: false,
        });
        self.last_free = None;
        self.committed += pages;
        Ok(Self::id(index, slot.generation))
    }

    fn segment_mut(&mut self, id: i32) -> Result<&mut Segment, Errno> {
        self.slots
            .get_mut(Self::index(id))
            .filter(|slot| slot.generation == Self::generation(id))
            .and_then(|slot| slot.segment.as_mut())
            .ok_or(Errno::EINVAL)
    }

    fn live_segment(&mut self, id: i32) -> Result<&mut Segment, Errno> {
        let segment = self.segment_mut(id)?;
        if segment.removed {
            return Err(Errno::EINVAL);
        }
        Ok(segment)
    }

    fn free(&mut self, id: i32) {
        let index = Self::index(id);
        let segment = self.slots[index].segment.take().expect("live segment");
        self.committed -= segment.pages;
        self.last_free = Some(index);
    }

    fn release(&mut self, id: i32) {
        let segment = self.segment_mut(id).expect("attached segment");
        segment.count -= 1;
        segment.detached_at = timestamp();
        if segment.count == 0 && segment.removed {
            self.free(id);
        }
    }
}

struct Attachment {
    namespace: Arc<Mutex<Namespace>>,
    id: i32,
    address: u64,
    bytes: u64,
}

impl Attachment {
    fn unmap(&self, space: &AddressSpace) -> Result<(), Errno> {
        space
            .unmap(self.address, self.bytes)
            .map_err(|_| Errno::EINVAL)
    }

    fn forked(&self) -> Self {
        self.namespace
            .lock()
            .unwrap()
            .segment_mut(self.id)
            .expect("attached segment")
            .count += 1;
        Self {
            namespace: self.namespace.clone(),
            id: self.id,
            address: self.address,
            bytes: self.bytes,
        }
    }
}

impl Drop for Attachment {
    fn drop(&mut self) {
        self.namespace.lock().unwrap().release(self.id);
    }
}

#[derive(Default)]
pub(crate) struct Attachments([Option<Attachment>; MAX_ATTACHMENTS]);

impl Attachments {
    pub(crate) fn forked(&self) -> Self {
        // XNU inherits the slot even if another VM call removed its mapping.
        Self(std::array::from_fn(|i| {
            self.0[i].as_ref().map(Attachment::forked)
        }))
    }

    pub(crate) fn exit(&mut self, space: &AddressSpace) {
        for slot in &mut self.0 {
            if let Some(view) = slot.take() {
                let _ = view.unmap(space);
            }
        }
    }

    fn detach(&mut self, space: &AddressSpace, address: u64) -> SysResult {
        let slot = self
            .0
            .iter_mut()
            .find(|slot| slot.as_ref().is_some_and(|view| view.address == address))
            .ok_or(Errno::EINVAL)?;
        slot.as_ref().expect("found attachment").unmap(space)?;
        drop(slot.take());
        Ok(Rv::one(0))
    }
}

fn attach(
    ctx: &mut Ctx<'_>,
    namespace: Arc<Mutex<Namespace>>,
    who: Caller,
    id: i32,
    address: u64,
    flags: i32,
) -> SysResult {
    let mut segments = namespace.lock().unwrap();
    let segment = segments.live_segment(id)?;
    let read_only = flags & SHM_RDONLY != 0;
    let (access, prot) = if read_only {
        (0o400, VM_PROT_READ)
    } else {
        (0o600, VM_PROT_READ | VM_PROT_WRITE)
    };
    segment.permissions.access(who, access)?;
    let slot = ctx
        .proc
        .sysv_attachments
        .0
        .iter()
        .position(Option::is_none)
        .ok_or(Errno::EMFILE)?;
    let page = ctx.proc.vm.page;
    let bytes = ctx.proc.vm.round(segment.bytes).ok_or(Errno::EINVAL)?;
    let fixed = if address == 0 {
        None
    } else {
        let rounded = address & !(page - 1);
        if rounded != address && flags & SHM_RND == 0 {
            return Err(Errno::EINVAL);
        }
        if !ctx.proc.space.is_free(rounded, bytes) {
            return Err(Errno::ENOMEM);
        }
        Some(rounded)
    };
    let mapping = Mapping {
        perms: vm::perms(prot),
        backing: Backing::Shared {
            object: segment.backing.clone(),
            offset: 0,
        },
        shared: true,
        name: None,
        flags: VmFlags::new(prot, VM_INHERIT_SHARE, 0).bits(),
    };
    let address = mem::map_at(ctx, fixed, 0, bytes, mapping)?;
    segment.last_pid = who.pid;
    segment.attached_at = timestamp();
    segment.count += 1;
    drop(segments);
    ctx.proc.sysv_attachments.0[slot] = Some(Attachment {
        namespace,
        id,
        address,
        bytes,
    });
    Ok(Rv::one(address))
}

fn control(
    ctx: &mut Ctx<'_>,
    namespace: &mut Namespace,
    who: Caller,
    id: i32,
    command: i32,
    buffer: u64,
) -> SysResult {
    let segment = namespace.live_segment(id)?;
    match command {
        IPC_STAT => {
            segment.permissions.access(who, 0o400)?;
            ctx.write(buffer, &segment.encode(Namespace::generation(id)))?;
        }
        IPC_SET => {
            segment.permissions.modify(who)?;
            let data = ctx.read(buffer, STAT_BYTES)?;
            segment.permissions.user = u32::from_le_bytes(data[0..4].try_into().unwrap());
            segment.permissions.group = u32::from_le_bytes(data[4..8].try_into().unwrap());
            segment.permissions.mode = u16::from_le_bytes(data[16..18].try_into().unwrap()) & 0o777;
            segment.changed_at = timestamp();
        }
        IPC_RMID => {
            segment.permissions.modify(who)?;
            segment.removed = true;
            if segment.count == 0 {
                namespace.free(id);
            }
        }
        _ => return Err(Errno::EINVAL),
    }
    Ok(Rv::one(0))
}

pub(super) fn call(ctx: &mut Ctx<'_>, number: u32, args: &[u64; 8]) -> SysResult {
    let namespace = ctx
        .proc
        .family
        .as_ref()
        .ok_or(Errno::EPERM)?
        .sysv_segments();
    let (uid, gid) = ctx
        .thread
        .assumed
        .unwrap_or((ctx.proc.creds.1, ctx.proc.creds.3));
    let who = Caller {
        uid,
        gid,
        pid: ctx.proc.pid,
    };
    let id = args[0] as i32;
    match number {
        nr::SHMGET => {
            let id = namespace.lock().unwrap().get(
                id,
                args[1],
                args[2] as i32,
                who,
                ctx.proc.vm.page,
            )?;
            Ok(Rv::one(id as u64))
        }
        nr::SHMAT => attach(ctx, namespace, who, id, args[1], args[2] as i32),
        nr::SHMDT => ctx.proc.sysv_attachments.detach(&ctx.proc.space, args[0]),
        nr::SHMCTL => control(
            ctx,
            &mut namespace.lock().unwrap(),
            who,
            id,
            args[1] as i32,
            args[2],
        ),
        _ => unreachable!("System V shared memory syscall"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_charges_vm_pages_in_bsd_units() {
        let who = Caller {
            uid: 1000,
            gid: 1000,
            pid: 1000,
        };
        for page in [4096, 16384] {
            let mut namespace = Namespace::default();
            let almost_full = namespace
                .get(0, MAX_SEGMENT_BYTES - page, 0o600, who, page)
                .unwrap();
            let last = namespace.get(0, 1, 0o600, who, page).unwrap();
            assert_eq!(namespace.get(0, 1, 0o600, who, page), Err(Errno::ENOMEM));
            namespace.free(last);
            assert_eq!(
                namespace.get(0, 1, 0o600, who, page).map(Namespace::index),
                Ok(Namespace::index(last))
            );
            namespace.free(almost_full);
        }
    }
}
