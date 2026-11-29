use std::collections::{BTreeMap, BTreeSet};

use super::{IPC_NOWAIT, Operation, SEM_UNDO};
use crate::user::darwin::abi::Errno;
use crate::user::darwin::syscall::bsd::sysv_ipc::{
    Caller, IPC_CREAT, IPC_EXCL, Permissions, timestamp,
};

const MAX_SEMAPHORES: usize = 87_381;
// Both the ID's slot and semid_ds.sem_nsems have 16 bits.
const MAX_SETS: usize = 1 << 16;
const MAX_UNDO_ENTRIES: usize = 10;
const SETS_INCREMENT: usize = 32;
const SEMAPHORES_INCREMENT: usize = 64;
const UNDO_INCREMENT: usize = 32;

#[derive(Default)]
pub(super) struct Semaphore {
    pub(super) value: u16,
    pub(super) pid: i32,
    pub(super) decrease_waiters: u32,
    pub(super) zero_waiters: u32,
}

pub(super) struct Set {
    pub(super) permissions: Permissions,
    pub(super) semaphores: Vec<Semaphore>,
    pub(super) changed_at: u64,
    pub(super) operated_at: u64,
    pub(super) revision: u64,
}

impl Set {
    pub(super) fn update(&mut self, index: usize, value: u16, pid: i32) {
        let semaphore = &mut self.semaphores[index];
        semaphore.value = value;
        semaphore.pid = pid;
        self.revision = self.revision.wrapping_add(1);
    }
}

#[derive(Default)]
struct Slot {
    epoch: u64,
    set: Option<Set>,
}

impl Slot {
    fn generation(&self) -> u16 {
        (self.epoch & 0x7fff) as u16
    }
}

#[derive(Clone, Copy)]
pub(super) struct SetRef {
    index: usize,
    epoch: u64,
}

impl SetRef {
    pub(super) fn generation(self) -> u16 {
        (self.epoch & 0x7fff) as u16
    }
}

type Adjustments = BTreeMap<(usize, u16), i16>;

#[derive(Default)]
pub(crate) struct Namespace {
    slots: Vec<Slot>,
    free: BTreeSet<usize>,
    named: BTreeMap<i32, usize>,
    allocated: usize,
    semaphore_capacity: usize,
    undo_capacity: usize,
    undo: BTreeMap<i32, Adjustments>,
}

#[derive(Clone, Copy)]
pub(super) struct Blocker {
    pub(super) index: u16,
    pub(super) zero: bool,
}

pub(super) enum Outcome {
    Applied,
    Blocked(Blocker),
}

impl Namespace {
    pub(in crate::user::darwin::syscall::bsd) fn ipcs_configuration(&self) -> [i32; 10] {
        [
            30, // Unused semaphore map entries.
            self.slots
                .len()
                .max(SETS_INCREMENT)
                .next_multiple_of(SETS_INCREMENT) as i32,
            self.semaphore_capacity.max(SEMAPHORES_INCREMENT) as i32,
            self.undo_capacity.max(UNDO_INCREMENT) as i32,
            MAX_SEMAPHORES as i32,
            super::MAX_OPERATIONS as i32,
            MAX_UNDO_ENTRIES as i32,
            32, // ABI size reported by XNU's seminfo.
            32_767,
            16_384,
        ]
    }

    pub(in crate::user::darwin::syscall::bsd) fn next_stat(
        &self,
        start: usize,
    ) -> Option<(usize, [u8; super::STAT_BYTES])> {
        self.slots
            .iter()
            .enumerate()
            .skip(start)
            .find_map(|(index, slot)| {
                let set = slot.set.as_ref()?;
                Some((index, super::encode_stat(set, slot.generation())))
            })
    }

    fn id(&self, index: usize) -> i32 {
        (i32::from(self.slots[index].generation()) << 16) | index as i32
    }

    pub(super) fn lookup(&self, id: i32) -> Result<SetRef, Errno> {
        let index = usize::from(id as u16);
        let slot = self.slots.get(index).ok_or(Errno::EINVAL)?;
        if slot.set.is_none() || slot.generation() != ((id as u32) >> 16) as u16 {
            return Err(Errno::EINVAL);
        }
        Ok(SetRef {
            index,
            epoch: slot.epoch,
        })
    }

    pub(super) fn set(&self, key: SetRef) -> Result<&Set, Errno> {
        let slot = &self.slots[key.index];
        if slot.epoch != key.epoch {
            return Err(Errno::EIDRM);
        }
        slot.set.as_ref().ok_or(Errno::EIDRM)
    }

    pub(super) fn set_mut(&mut self, key: SetRef) -> Result<&mut Set, Errno> {
        let slot = &mut self.slots[key.index];
        if slot.epoch != key.epoch {
            return Err(Errno::EIDRM);
        }
        slot.set.as_mut().ok_or(Errno::EIDRM)
    }

    pub(super) fn get(
        &mut self,
        key: i32,
        count: i32,
        flags: i32,
        who: Caller,
    ) -> Result<i32, Errno> {
        if key != 0 {
            if let Some(&index) = self.named.get(&key) {
                let set = self.slots[index].set.as_ref().unwrap();
                set.permissions.access(who, (flags & 0o700) as u16)?;
                if count < 0 || count as usize > set.semaphores.len() {
                    return Err(Errno::EINVAL);
                }
                if flags & (IPC_CREAT | IPC_EXCL) == IPC_CREAT | IPC_EXCL {
                    return Err(Errno::EEXIST);
                }
                return Ok(self.id(index));
            }
            if flags & IPC_CREAT == 0 {
                return Err(Errno::ENOENT);
            }
        }

        let count = u16::try_from(count).map_err(|_| Errno::EINVAL)? as usize;
        if count == 0 {
            return Err(Errno::EINVAL);
        }
        if count > MAX_SEMAPHORES - self.allocated {
            return Err(Errno::ENOSPC);
        }
        let index = if let Some(index) = self.free.pop_first() {
            index
        } else {
            if self.slots.len() == MAX_SETS {
                return Err(Errno::ENOSPC);
            }
            let index = self.slots.len();
            self.slots.push(Slot::default());
            index
        };
        let slot = &mut self.slots[index];
        slot.epoch += 1;
        slot.set = Some(Set {
            permissions: Permissions::new(key, flags, who),
            semaphores: (0..count).map(|_| Semaphore::default()).collect(),
            changed_at: timestamp(),
            operated_at: 0,
            revision: 0,
        });
        self.allocated += count;
        if self.allocated > self.semaphore_capacity.max(SEMAPHORES_INCREMENT) {
            self.semaphore_capacity = ((self.allocated / SEMAPHORES_INCREMENT + 1)
                * SEMAPHORES_INCREMENT)
                .min(MAX_SEMAPHORES);
        }
        if key != 0 {
            self.named.insert(key, index);
        }
        Ok(self.id(index))
    }

    pub(super) fn remove(&mut self, key: SetRef) {
        let set = self.slots[key.index].set.take().unwrap();
        self.named.remove(&set.permissions.key);
        self.allocated -= set.semaphores.len();
        self.free.insert(key.index);
        self.clear_undo(key, None);
    }

    pub(super) fn clear_undo(&mut self, key: SetRef, index: Option<u16>) {
        self.undo.retain(|_, entries| {
            entries.retain(|&(set, semaphore), _| {
                set != key.index || index.is_some_and(|index| index != semaphore)
            });
            !entries.is_empty()
        });
    }

    pub(super) fn register(&mut self, key: SetRef, blocker: Blocker) -> Result<u64, Errno> {
        let set = self.set_mut(key)?;
        let count = waiter_count(set, blocker);
        *count += 1;
        Ok(set.revision)
    }

    pub(super) fn unregister(&mut self, key: SetRef, blocker: Blocker) {
        if let Ok(set) = self.set_mut(key) {
            *waiter_count(set, blocker) -= 1;
        }
    }

    pub(super) fn operate(
        &mut self,
        key: SetRef,
        operations: &[Operation],
        pid: i32,
    ) -> Result<Outcome, Errno> {
        let set = self.set(key)?;
        // Stage only touched values. Operations on the same semaphore see
        // earlier entries in the batch, and no error can publish a draft.
        let mut values = BTreeMap::new();
        for op in operations {
            let semaphore = set.semaphores.get(op.index as usize).ok_or(Errno::EFBIG)?;
            let value = values.entry(op.index).or_insert(semaphore.value);
            let next = i32::from(*value) + i32::from(op.delta);
            if next < 0 || (op.delta == 0 && *value != 0) {
                return if op.flags & IPC_NOWAIT != 0 {
                    Err(Errno::EAGAIN)
                } else {
                    Ok(Outcome::Blocked(Blocker {
                        index: op.index,
                        zero: op.delta == 0,
                    }))
                };
            }
            *value = next as u16;
        }

        if operations
            .iter()
            .any(|op| op.delta != 0 && op.flags & SEM_UNDO != 0)
        {
            let mut undo = self.undo.get(&pid).cloned().unwrap_or_default();
            for op in operations
                .iter()
                .filter(|op| op.delta != 0 && op.flags & SEM_UNDO != 0)
            {
                let at = (key.index, op.index);
                let old = undo.get(&at).copied().unwrap_or(0);
                let new = old.wrapping_sub(op.delta);
                if new == 0 {
                    undo.remove(&at);
                } else {
                    if undo.len() == MAX_UNDO_ENTRIES && !undo.contains_key(&at) {
                        return Err(Errno::EINVAL);
                    }
                    undo.insert(at, new);
                }
            }
            if undo.is_empty() {
                self.undo.remove(&pid);
            } else {
                self.undo.insert(pid, undo);
                self.undo_capacity = self
                    .undo_capacity
                    .max(self.undo.len().next_multiple_of(UNDO_INCREMENT));
            }
        }

        let set = self.set_mut(key)?;
        for (index, value) in values {
            set.update(index as usize, value, pid);
        }
        set.operated_at = timestamp();
        Ok(Outcome::Applied)
    }

    pub(crate) fn apply_undo(&mut self, pid: i32) {
        let Some(undo) = self.undo.remove(&pid) else {
            return;
        };
        for ((index, semaphore), adjustment) in undo {
            // Removal clears records before the same slot can be reused.
            let set = self.slots[index].set.as_mut().expect("live undo set");
            let value = &mut set.semaphores[semaphore as usize].value;
            *value = (i32::from(*value) + i32::from(adjustment)).max(0) as u16;
            set.revision = set.revision.wrapping_add(1);
        }
    }
}

fn waiter_count(set: &mut Set, blocker: Blocker) -> &mut u32 {
    let semaphore = &mut set.semaphores[blocker.index as usize];
    if blocker.zero {
        &mut semaphore.zero_waiters
    } else {
        &mut semaphore.decrease_waiters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWNER: Caller = Caller {
        uid: 1000,
        gid: 1000,
        pid: 1000,
    };

    #[test]
    fn ipcs_capacity_grows_and_iteration_skips_removed_sets() {
        let mut namespace = Namespace::default();
        assert_eq!(&namespace.ipcs_configuration()[1..4], &[32, 64, 32]);

        let ids = (0..33)
            .map(|_| namespace.get(0, 2, 0o600, OWNER).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(&namespace.ipcs_configuration()[1..4], &[64, 128, 32]);
        for id in &ids[..32] {
            namespace.remove(namespace.lookup(*id).unwrap());
        }
        let (slot, data) = namespace.next_stat(0).unwrap();
        assert_eq!(slot, 32);
        assert_eq!(u16::from_le_bytes(data[28..30].try_into().unwrap()), 2);
        assert!(namespace.next_stat(slot + 1).is_none());
        assert_eq!(&namespace.ipcs_configuration()[1..4], &[64, 128, 32]);
    }

    #[test]
    fn undo_capacity_failure_preserves_the_batch_and_previous_adjustments() {
        let mut namespace = Namespace::default();
        let id = namespace.get(0, 12, 0o600, OWNER).unwrap();
        let key = namespace.lookup(id).unwrap();
        for index in 0..10 {
            let op = Operation {
                index,
                delta: 1,
                flags: SEM_UNDO,
            };
            assert!(matches!(
                namespace.operate(key, &[op], OWNER.pid),
                Ok(Outcome::Applied)
            ));
        }
        let batch = [
            Operation {
                index: 0,
                delta: 1,
                flags: SEM_UNDO,
            },
            Operation {
                index: 10,
                delta: 1,
                flags: SEM_UNDO,
            },
        ];
        assert!(matches!(
            namespace.operate(key, &batch, OWNER.pid),
            Err(Errno::EINVAL)
        ));
        let set = namespace.set(key).unwrap();
        assert_eq!(set.semaphores[0].value, 1);
        assert_eq!(set.semaphores[10].value, 0);

        namespace.apply_undo(OWNER.pid);
        let set = namespace.set(key).unwrap();
        assert!(set.semaphores.iter().all(|semaphore| semaphore.value == 0));
    }

    #[test]
    fn stale_wait_cannot_touch_a_recycled_slot_even_when_wire_ids_match() {
        let mut namespace = Namespace::default();
        let id = namespace.get(0, 1, 0o600, OWNER).unwrap();
        let key = namespace.lookup(id).unwrap();
        let blocker = Blocker {
            index: 0,
            zero: false,
        };
        namespace.register(key, blocker).unwrap();
        namespace.remove(key);

        // Fast-forward to the last occupant before the sequence wraps.
        namespace.slots[key.index].epoch += 0x7fff;
        let next_id = namespace.get(0, 1, 0o600, OWNER).unwrap();
        assert_eq!(id, next_id);
        let next = namespace.lookup(next_id).unwrap();
        namespace.register(next, blocker).unwrap();

        assert!(matches!(namespace.set(key), Err(Errno::EIDRM)));
        namespace.unregister(key, blocker);
        assert_eq!(
            namespace.set(next).unwrap().semaphores[0].decrease_waiters,
            1
        );
    }
}
