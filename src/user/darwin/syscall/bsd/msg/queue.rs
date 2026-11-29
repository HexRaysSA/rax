//! Guest-owned System V message storage and IPC permissions.

use std::collections::VecDeque;

use crate::user::darwin::abi::Errno;

pub(super) const IPC_NOWAIT: i32 = 0o4000;
const IPC_CREAT: i32 = 0o1000;
const IPC_EXCL: i32 = 0o2000;
const MSG_LOCKED: u16 = 0o1000;
const MAX_QUEUES: usize = 40;
const MAX_MESSAGES: usize = 40;
const SEGMENT_BYTES: usize = 8;
const MAX_SEGMENTS: usize = 2048;
const QUEUE_BYTES: usize = 2048;

#[derive(Clone, Copy)]
pub(super) struct Caller {
    pub(super) uid: u32,
    pub(super) gid: u32,
    pub(super) pid: i32,
}

struct Permissions {
    key: i32,
    user: u32,
    group: u32,
    creator: Caller,
    mode: u16,
}

impl Permissions {
    fn owner(&self, who: Caller) -> bool {
        who.uid == self.user || who.uid == self.creator.uid
    }

    fn access(&self, who: Caller, mode: u16) -> Result<(), Errno> {
        let group_allows = self.mode & (mode >> 3) == mode >> 3;
        let granted = if who.uid == 0 {
            true
        } else if self.owner(who) {
            self.mode & mode == mode
        } else if group_allows && (who.gid == self.group || who.gid == self.creator.gid) {
            true
        } else if !group_allows && who.gid == self.group && self.group == self.creator.gid {
            false
        } else {
            self.mode & (mode >> 6) == mode >> 6
        };
        if granted { Ok(()) } else { Err(Errno::EACCES) }
    }

    fn modify(&self, who: Caller) -> Result<(), Errno> {
        if who.uid == 0 || self.owner(who) {
            Ok(())
        } else {
            Err(Errno::EPERM)
        }
    }
}

pub(super) struct Message {
    pub(super) kind: i64,
    pub(super) data: Vec<u8>,
}

#[derive(Default)]
struct Slot {
    generation: u16,
    queue: Option<Queue>,
}

struct Queue {
    permissions: Permissions,
    messages: VecDeque<Message>,
    senders: VecDeque<u64>,
    capacity: usize,
    bytes: usize,
    sent: (i32, u64),
    received: (i32, u64),
    changed_at: u64,
}

impl Queue {
    fn new(key: i32, flags: i32, who: Caller, now: u64) -> Self {
        Self {
            permissions: Permissions {
                key,
                user: who.uid,
                group: who.gid,
                creator: who,
                mode: (flags & 0o777) as u16,
            },
            messages: VecDeque::new(),
            senders: VecDeque::new(),
            capacity: QUEUE_BYTES,
            bytes: 0,
            sent: (0, 0),
            received: (0, 0),
            changed_at: now,
        }
    }

    fn select(&self, selector: i64) -> Option<usize> {
        self.messages.iter().position(|message| match selector {
            0 => true,
            positive if positive > 0 => message.kind == positive,
            // XNU picks the first qualifying message in insertion order.
            negative => (message.kind as u64) <= negative.unsigned_abs(),
        })
    }
}

/// Stock XNU message pool limits, applied per closed family.
pub(crate) struct Namespace {
    slots: [Slot; MAX_QUEUES],
    messages: usize,
    segments: usize,
    next_sender: u64,
}

impl Default for Namespace {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| Slot::default()),
            messages: 0,
            segments: 0,
            next_sender: 0,
        }
    }
}

impl Namespace {
    fn slot_index(id: i32) -> usize {
        (id as u16).into()
    }

    fn generation(id: i32) -> u16 {
        ((id as u32) >> 16) as u16
    }

    fn encode_id(slot: usize, generation: u16) -> i32 {
        ((u32::from(generation) << 16) | slot as u32) as i32
    }

    fn queue(&self, id: i32) -> Result<&Queue, Errno> {
        self.slots
            .get(Self::slot_index(id))
            .filter(|slot| slot.generation == Self::generation(id))
            .and_then(|slot| slot.queue.as_ref())
            .ok_or(Errno::EINVAL)
    }

    fn queue_mut(&mut self, id: i32) -> Result<&mut Queue, Errno> {
        self.slots
            .get_mut(Self::slot_index(id))
            .filter(|slot| slot.generation == Self::generation(id))
            .and_then(|slot| slot.queue.as_mut())
            .ok_or(Errno::EINVAL)
    }

    pub(super) fn get(
        &mut self,
        key: i32,
        flags: i32,
        who: Caller,
        now: u64,
    ) -> Result<i32, Errno> {
        if key != 0 {
            if let Some((index, slot, queue)) =
                self.slots.iter().enumerate().find_map(|(i, slot)| {
                    let queue = slot
                        .queue
                        .as_ref()
                        .filter(|queue| queue.permissions.key == key)?;
                    Some((i, slot, queue))
                })
            {
                if flags & (IPC_CREAT | IPC_EXCL) == IPC_CREAT | IPC_EXCL {
                    return Err(Errno::EEXIST);
                }
                queue.permissions.access(who, (flags & 0o700) as u16)?;
                return Ok(Self::encode_id(index, slot.generation));
            }
            if flags & IPC_CREAT == 0 {
                return Err(Errno::ENOENT);
            }
        }
        let (index, slot) = self
            .slots
            .iter_mut()
            .enumerate()
            .find(|(_, slot)| slot.queue.is_none())
            .ok_or(Errno::ENOSPC)?;
        slot.generation = slot.generation.wrapping_add(1);
        slot.queue = Some(Queue::new(key, flags, who, now));
        Ok(Self::encode_id(index, slot.generation))
    }

    pub(super) fn exists(&self, id: i32) -> Result<(), Errno> {
        self.queue(id).map(|_| ())
    }

    pub(super) fn access(&self, id: i32, who: Caller, mode: u16) -> Result<(), Errno> {
        self.queue(id)?.permissions.access(who, mode)
    }

    pub(super) fn modify(&self, id: i32, who: Caller) -> Result<(), Errno> {
        self.queue(id)?.permissions.modify(who)
    }

    pub(super) fn remove(&mut self, id: i32, who: Caller) -> Result<(), Errno> {
        self.modify(id, who)?;
        let queue = self.slots[Self::slot_index(id)].queue.take().unwrap();
        self.messages -= queue.messages.len();
        self.segments -= queue
            .messages
            .iter()
            .map(|message| message.data.len().div_ceil(SEGMENT_BYTES))
            .sum::<usize>();
        Ok(())
    }

    pub(super) fn set(
        &mut self,
        id: i32,
        who: Caller,
        owner: (u32, u32),
        mode: u16,
        bytes: u64,
        now: u64,
    ) -> Result<(), Errno> {
        let queue = self.queue_mut(id)?;
        if bytes > queue.capacity as u64 && who.uid != 0 {
            return Err(Errno::EPERM);
        }
        if bytes == 0 {
            return Err(Errno::EINVAL);
        }
        queue.permissions.user = owner.0;
        queue.permissions.group = owner.1;
        queue.permissions.mode = mode & 0o777;
        queue.capacity = bytes.min(QUEUE_BYTES as u64) as usize;
        queue.changed_at = now;
        Ok(())
    }

    pub(super) fn stat(&self, id: i32, who: Caller) -> Result<[u8; super::STAT_BYTES], Errno> {
        let queue = self.queue(id)?;
        let perm = &queue.permissions;
        perm.access(who, 0o400)?;
        let mut data = [0; super::STAT_BYTES];
        let mode = perm.mode
            | if queue.senders.is_empty() {
                0
            } else {
                MSG_LOCKED
            };
        data[0..4].copy_from_slice(&perm.user.to_le_bytes());
        data[4..8].copy_from_slice(&perm.group.to_le_bytes());
        data[8..12].copy_from_slice(&perm.creator.uid.to_le_bytes());
        data[12..16].copy_from_slice(&perm.creator.gid.to_le_bytes());
        data[16..18].copy_from_slice(&mode.to_le_bytes());
        data[18..20].copy_from_slice(&Self::generation(id).to_le_bytes());
        data[20..24].copy_from_slice(&perm.key.to_le_bytes());
        data[32..40].copy_from_slice(&(queue.bytes as u64).to_le_bytes());
        data[40..48].copy_from_slice(&(queue.messages.len() as u64).to_le_bytes());
        data[48..56].copy_from_slice(&(queue.capacity as u64).to_le_bytes());
        data[56..60].copy_from_slice(&queue.sent.0.to_le_bytes());
        data[60..64].copy_from_slice(&queue.received.0.to_le_bytes());
        data[64..72].copy_from_slice(&queue.sent.1.to_le_bytes());
        data[76..84].copy_from_slice(&queue.received.1.to_le_bytes());
        data[88..96].copy_from_slice(&queue.changed_at.to_le_bytes());
        Ok(data)
    }

    pub(super) fn send_ready(
        &self,
        id: i32,
        bytes: u64,
        ticket: Option<u64>,
    ) -> Result<bool, Errno> {
        let queue = self.queue(id)?;
        if bytes > queue.capacity as u64 {
            return Err(Errno::EINVAL);
        }
        let bytes = bytes as usize;
        Ok(queue.senders.front().copied() == ticket
            && bytes + queue.bytes <= queue.capacity
            && self.messages < MAX_MESSAGES
            && self.segments + bytes.div_ceil(SEGMENT_BYTES) <= MAX_SEGMENTS)
    }

    pub(super) fn wait_sender(&mut self, id: i32) -> Result<u64, Errno> {
        let ticket = self.next_sender;
        self.next_sender = self.next_sender.wrapping_add(1);
        self.queue_mut(id)?.senders.push_back(ticket);
        Ok(ticket)
    }

    pub(super) fn drop_sender(&mut self, id: i32, ticket: u64) {
        if let Ok(queue) = self.queue_mut(id) {
            queue.senders.retain(|other| *other != ticket);
        }
    }

    pub(super) fn push(
        &mut self,
        id: i32,
        message: Message,
        who: Caller,
        now: u64,
    ) -> Result<(), Errno> {
        let bytes = message.data.len();
        let queue = self.queue_mut(id)?;
        queue.bytes += bytes;
        queue.messages.push_back(message);
        queue.sent = (who.pid, now);
        self.messages += 1;
        self.segments += bytes.div_ceil(SEGMENT_BYTES);
        Ok(())
    }

    pub(super) fn receive_ready(&self, id: i32, selector: i64) -> Result<bool, Errno> {
        self.queue(id).map(|queue| queue.select(selector).is_some())
    }

    pub(super) fn pop(
        &mut self,
        id: i32,
        selector: i64,
        max_bytes: u64,
        truncate: bool,
        who: Caller,
        now: u64,
    ) -> Result<Option<Message>, Errno> {
        let queue = self.queue_mut(id)?;
        let Some(index) = queue.select(selector) else {
            return Ok(None);
        };
        if !truncate && queue.messages[index].data.len() as u64 > max_bytes {
            return Err(Errno::E2BIG);
        }
        let mut message = queue.messages.remove(index).expect("selected message");
        let bytes = message.data.len();
        queue.bytes -= bytes;
        queue.received = (who.pid, now);
        self.messages -= 1;
        self.segments -= bytes.div_ceil(SEGMENT_BYTES);
        message.data.truncate(max_bytes.min(bytes as u64) as usize);
        Ok(Some(message))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWNER: Caller = Caller {
        uid: 501,
        gid: 20,
        pid: 1000,
    };

    #[test]
    fn message_pool_and_queue_ids_are_family_local() {
        let mut family = Namespace::default();
        let outside = Namespace::default();
        let key = 10;
        let id = family.get(key, IPC_CREAT | 0o600, OWNER, 0).unwrap();
        let other = family.get(0, 0o600, OWNER, 0).unwrap();
        assert_eq!(outside.exists(id), Err(Errno::EINVAL));
        for _ in 0..MAX_MESSAGES {
            assert_eq!(family.send_ready(id, 0, None), Ok(true));
            family
                .push(
                    id,
                    Message {
                        kind: 1,
                        data: Vec::new(),
                    },
                    OWNER,
                    0,
                )
                .unwrap();
        }
        assert_eq!(family.send_ready(other, 0, None), Ok(false));
        family.remove(id, OWNER).unwrap();
        assert_eq!(family.send_ready(other, 0, None), Ok(true));
        let replacement = family.get(key, IPC_CREAT | 0o600, OWNER, 0).unwrap();
        assert_eq!(
            Namespace::slot_index(id),
            Namespace::slot_index(replacement)
        );
        assert_ne!(id, replacement);
        assert_eq!(family.exists(id), Err(Errno::EINVAL));
    }

    #[test]
    fn resource_handoff_respects_the_entered_sender() {
        let mut family = Namespace::default();
        let id = family.get(0, 0o600, OWNER, 0).unwrap();
        family
            .push(
                id,
                Message {
                    kind: 1,
                    data: vec![0; QUEUE_BYTES],
                },
                OWNER,
                0,
            )
            .unwrap();
        let head = family.wait_sender(id).unwrap();
        let later = family.wait_sender(id).unwrap();
        assert_eq!(family.send_ready(id, 1, Some(head)), Ok(false));
        family
            .pop(id, 1, QUEUE_BYTES as u64, false, OWNER, 0)
            .unwrap();
        assert_eq!(family.send_ready(id, 1, None), Ok(false));
        assert_eq!(family.send_ready(id, 1, Some(later)), Ok(false));
        assert_eq!(family.send_ready(id, 1, Some(head)), Ok(true));
        family.drop_sender(id, head);
        assert_eq!(family.send_ready(id, 1, Some(later)), Ok(true));
    }
}
