//! V69 PRM pp.318–319,337. Reserve a released hardware lock for the
//! next waiting thread in cyclic HTID order. Only retiring its acquire
//! (or delivering the pending miss) consumes that reservation.
use super::{
    Event, Hardware, MODECTL, SYSCFG,
    cluster::MAX_THREADS,
    tlb::{K0_LOCK, TLB_LOCK},
};
use crate::decode::TlbCommand;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Queue {
    owner: Option<u8>,
    offered: bool,
    waiting: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Miss {
    cause: u8,
    address: u32,
    pc: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Locks {
    queues: [Queue; 2],
    misses: [Option<Miss>; MAX_THREADS],
}

pub enum LockPoll {
    Ready,
    Waiting,
    Vector(u32),
}

const MASKS: [u32; 2] = [TLB_LOCK, K0_LOCK];

impl Queue {
    fn reserved(&self, id: u8) -> bool {
        self.owner == Some(id) && self.offered
    }

    fn release(&mut self, id: u8) {
        if self.owner != Some(id) {
            return;
        }
        self.owner = None;
        self.offered = false;
        for offset in 1..=MAX_THREADS as u8 {
            let next = (id + offset) % MAX_THREADS as u8;
            let bit = 1 << next;
            if self.waiting & bit != 0 {
                self.owner = Some(next);
                self.offered = true;
                self.waiting &= !bit;
                break;
            }
        }
    }

    fn valid(&self, mask: u8, locked: bool) -> bool {
        if let Some(owner) = self.owner {
            locked
                && owner < MAX_THREADS as u8
                && mask & (1 << owner) != 0
                && self.waiting & !mask == 0
                && self.waiting & (1 << owner) == 0
        } else {
            !locked && !self.offered && self.waiting == 0
        }
    }
}

impl Locks {
    pub(super) fn acquiring(&self, id: u8) -> bool {
        self.queues
            .iter()
            .any(|q| q.waiting & (1 << id) != 0 || q.reserved(id))
    }

    pub(super) fn valid(&self, hw: &Hardware) -> bool {
        let mask = hw.thread_mask() as u8;
        let mode = hw.get(MODECTL);
        let running = (mode & !(mode >> 16)) as u8;
        // A thread can own both locks, but it can have only one
        // outstanding acquire because the request stalls its packet.
        let mut acquiring = 0u8;
        self.queues.iter().zip(MASKS).all(|(q, bit)| {
            if !q.valid(mask, hw.get(SYSCFG) & bit != 0) {
                return false;
            }
            let offered = q.owner.filter(|_| q.offered).map_or(0, |id| 1u8 << id);
            let pending = q.waiting | offered;
            let unique = pending & acquiring == 0;
            acquiring |= pending;
            unique && pending & !running == 0
        }) && self.misses.iter().enumerate().all(|(id, m)| {
            let q = &self.queues[0];
            m.is_none_or(|m| {
                matches!(m.cause, 0x60..=0x62 | 0x70 | 0x71)
                    && (q.waiting & (1 << id) != 0 || q.reserved(id as u8))
            })
        })
    }
}

impl Hardware {
    fn lock_slot(command: TlbCommand) -> Option<usize> {
        match command {
            TlbCommand::AcquireTlb => Some(0),
            TlbCommand::AcquireK0 => Some(1),
            _ => None,
        }
    }

    pub fn lock_busy(&self, command: TlbCommand) -> bool {
        let Some(slot) = Self::lock_slot(command) else {
            return false;
        };
        let id = self.read(8) as u8;
        self.get(SYSCFG) & MASKS[slot] != 0
            && !self
                .threads
                .as_deref()
                .is_some_and(|file| file.locks.queues[slot].reserved(id))
    }

    /// The request persists across a retry but does not retire the packet.
    pub fn queue_lock(&mut self, command: TlbCommand) -> bool {
        if !self.lock_busy(command) {
            return false;
        }
        let id = self.read(8) as u8;
        if let Some(file) = self.threads.as_deref_mut() {
            let q = &mut file.locks.queues[Self::lock_slot(command).expect("busy lock")];
            if q.owner != Some(id) {
                q.waiting |= 1 << id;
            }
        }
        true
    }

    pub(super) fn publish_lock(&mut self, mask: u32, acquire: bool) {
        let id = self.read(8) as u8;
        let mut locked = acquire;
        if let Some(file) = self.threads.as_deref_mut() {
            let q = &mut file.locks.queues[usize::from(mask == K0_LOCK)];
            if acquire {
                debug_assert!(q.owner.is_none() || q.owner == Some(id));
                q.owner = Some(id);
                q.offered = false;
                q.waiting &= !(1 << id);
            } else if !q.offered {
                // A peer RTE or UNLOCK cannot release this thread's lock.
                q.release(id);
            }
            locked = q.owner.is_some();
        }
        let config = self.get(SYSCFG);
        self.set(
            SYSCFG,
            if locked {
                config | mask
            } else {
                config & !mask
            },
        );
    }

    /// Locks, by their bits in SYSCFG, that this thread cannot release by a
    /// change of the bit alone: another thread owns the lock or waits for it.
    pub fn shared_locks(&self) -> u32 {
        let id = self.read(8) as u8;
        let Some(file) = self.threads.as_deref() else {
            return 0;
        };
        let is_shared = |queue: &Queue| {
            let owned = queue.owner.is_none_or(|owner| owner == id);
            !owned || queue.offered || queue.waiting != 0
        };
        file.locks
            .queues
            .iter()
            .zip(MASKS)
            .filter(|(queue, _)| is_shared(queue))
            .fold(0, |locks, (_, mask)| locks | mask)
    }

    /// A redirect cancels an unretired acquire. It cannot grant an
    /// already owned lock to another thread.
    pub(super) fn cancel_wait(&mut self) {
        let id = self.read(8) as u8;
        let Some(file) = self.threads.as_deref_mut() else {
            return;
        };
        let mut clear = 0;
        file.locks.misses[id as usize] = None;
        for (q, mask) in file.locks.queues.iter_mut().zip(MASKS) {
            q.waiting &= !(1 << id);
            if q.reserved(id) {
                q.release(id);
                if q.owner.is_none() {
                    clear |= mask;
                }
            }
        }
        self.set(SYSCFG, self.get(SYSCFG) & !clear);
    }

    /// Latch the fault before the handler of another thread can change
    /// the faulting translation. EX already set selects double exception.
    pub fn defer_miss(&mut self, event: Event, pc: u32) -> bool {
        let Event::Exception {
            cause: cause @ (0x60..=0x62 | 0x70 | 0x71),
            address: Some(address),
        } = event
        else {
            return false;
        };
        let id = self.read(8) as u8;
        if self.exception_active()
            || self
                .threads
                .as_deref()
                .is_none_or(|file| file.locks.queues[0].owner == Some(id))
            || !self.queue_lock(TlbCommand::AcquireTlb)
        {
            return false;
        }
        self.threads
            .as_deref_mut()
            .expect("shared TLB")
            .locks
            .misses[id as usize] = Some(Miss { cause, address, pc });
        true
    }

    pub(super) fn acquiring(&self) -> bool {
        let id = self.read(8) as u8;
        self.threads
            .as_deref()
            .is_some_and(|file| file.locks.acquiring(id))
    }

    pub fn poll_lock(&mut self) -> LockPoll {
        let id = self.read(8) as u8;
        let Some(file) = self.threads.as_deref_mut() else {
            return LockPoll::Ready;
        };
        if file.locks.queues.iter().any(|q| q.waiting & (1 << id) != 0) {
            return LockPoll::Waiting;
        }
        if let Some(miss) = file.locks.misses[id as usize].take() {
            debug_assert!(file.locks.queues[0].reserved(id));
            return LockPoll::Vector(
                self.enter_event(Event::address(miss.cause, miss.address), miss.pc),
            );
        }
        LockPoll::Ready
    }
}
