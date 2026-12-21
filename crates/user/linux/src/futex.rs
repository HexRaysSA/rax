//! Fast user-space mutexes (`kernel/futex/`): 64-shard wait queues,
//! Condvar-backed host wakeups, requeueing, priority-inheritance ownership,
//! and robust-list cleanup at thread exit.
//!
//! A waiting thread sleeps in its system call (see [`wait`](super::wait))
//! with a queue entry here. A waker removes the entry and signals the
//! wait's [`Wake`] notification (atomic index + [`Condvar`]), so the woken
//! call wakes immediately across host threads and returns 0 whatever else
//! happened meanwhile, as `futex_unqueue` reports in the kernel.
//!
//! Keys follow `get_futex_key`: a private futex (`FUTEX_PRIVATE_FLAG`) is
//! identified by its address in the process; a shared one by the mapped
//! object, which in one address space without aliased shared mappings is
//! also its address. Private and shared keys never match each other, as
//! in the kernel.

use rax_core::time::{Duration, Instant};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::abi::errno::Errno;
use super::abi::errno_table::*;
use super::process::{ProcState, Thread};
use rax_core::error::MemoryAccessKind;

/// Number of independent futex hash buckets (power of two).
const FUTEX_SHARDS: usize = 64;

/// `FUTEX_WAITERS`.
pub const FUTEX_WAITERS: u32 = 0x8000_0000;
/// `FUTEX_OWNER_DIED`.
pub const FUTEX_OWNER_DIED: u32 = 0x4000_0000;
/// `FUTEX_TID_MASK`.
pub const FUTEX_TID_MASK: u32 = 0x3fff_ffff;
/// `FUTEX_BITSET_MATCH_ANY`.
pub const BITSET_MATCH_ANY: u32 = 0xffff_ffff;
/// `ROBUST_LIST_LIMIT`: entries walked at exit before giving up.
const ROBUST_LIST_LIMIT: usize = 2048;

/// A futex key (`union futex_key`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FutexKey {
    /// The futex word's address.
    pub addr: u64,
    /// A shared (`FLAGS_SHARED`) rather than a process-private key.
    pub shared: bool,
}

impl FutexKey {
    #[inline]
    fn shard_index(self) -> usize {
        // SplitMix-inspired mix over aligned 4-byte word address + shared bit.
        let mut h = (self.addr >> 2).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= u64::from(self.shared);
        ((h ^ (h >> 32)) as usize) & (FUTEX_SHARDS - 1)
    }
}

/// `get_futex_key` for a 32-bit futex: the address must be naturally
/// aligned (`EINVAL`) and a user address (`EFAULT`); a shared key needs the
/// page mapped, writable for `write` access or at least readable
/// otherwise (`get_user_pages_fast`, `EFAULT`).
pub fn key(p: &ProcState, uaddr: u64, shared: bool, write: bool) -> Result<FutexKey, Errno> {
    if uaddr % 4 != 0 {
        return Err(Errno(EINVAL));
    }
    if uaddr
        .checked_add(4)
        .is_none_or(|end| end > p.abi.user_ptr_max())
    {
        return Err(Errno(EFAULT));
    }
    if shared {
        let readable = p.space.probe(uaddr, 4, MemoryAccessKind::Read).is_ok();
        let writable = p.space.probe(uaddr, 4, MemoryAccessKind::Write).is_ok();
        if !(writable || (!write && readable)) {
            return Err(Errno(EFAULT));
        }
    }
    Ok(FutexKey {
        addr: uaddr,
        shared,
    })
}

#[derive(Debug)]
struct WakeInner {
    /// Woken vector index + 1; 0 means not yet woken by a futex waker.
    index: AtomicU32,
    /// Monotonic interrupt/signal generation (wakes `Condvar` without setting `index`).
    interrupt_seq: AtomicU32,
    mu: Mutex<()>,
    cv: Condvar,
}

impl Default for WakeInner {
    fn default() -> Self {
        Self {
            index: AtomicU32::new(0),
            interrupt_seq: AtomicU32::new(0),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }
}

/// Notification from a futex queue to its sleeping system call.
/// The wait vector's index is stored one greater than its value so zero
/// denotes a wait that has yet to be woken.
#[derive(Clone, Debug, Default)]
pub struct Wake(Arc<WakeInner>);

impl Wake {
    /// The highest woken index, or zero for a woken single wait.
    #[inline]
    pub fn index(&self) -> Option<u32> {
        self.0.index.load(Ordering::Acquire).checked_sub(1)
    }

    /// Signal a targeted futex wake for `index` and wake any sleeping host thread.
    pub fn signal(&self, index: u32) {
        self.0.index.fetch_max(index + 1, Ordering::AcqRel);
        let _g = self.0.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.0.cv.notify_all();
    }

    /// Wake a sleeping host thread due to a signal, exit, or quiesce request
    /// without marking the futex wait itself as woken.
    pub fn interrupt(&self) {
        self.0.interrupt_seq.fetch_add(1, Ordering::AcqRel);
        let _g = self.0.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.0.cv.notify_all();
    }

    /// Current interrupt generation (used to avoid lost interrupts before waiting).
    #[inline]
    pub fn interrupt_seq(&self) -> u32 {
        self.0.interrupt_seq.load(Ordering::Acquire)
    }

    /// Block the calling host thread until this `Wake` is signaled, interrupted
    /// past `seen_interrupt`, or `deadline` expires.
    pub fn wait_until(&self, seen_interrupt: u32, deadline: Option<Instant>) {
        if self.index().is_some() || self.interrupt_seq() != seen_interrupt {
            return;
        }
        let guard = self.0.mu.lock().unwrap_or_else(|e| e.into_inner());
        if self.index().is_some() || self.interrupt_seq() != seen_interrupt {
            return;
        }
        match deadline {
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    return;
                }
                let wait_dur = (dl - now).min(Duration::from_millis(50));
                let _ = self.0.cv.wait_timeout(guard, wait_dur);
            }
            None => {
                let _ = self.0.cv.wait_timeout(guard, Duration::from_millis(50));
            }
        }
    }
}

impl PartialEq for Wake {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Wake {}

/// A queued waiter (`struct futex_q`).
#[derive(Debug)]
struct Waiter {
    tid: i32,
    /// `FUTEX_WAIT_BITSET` mask.
    bitset: u32,
    /// A `FUTEX_LOCK_PI` waiter (`pi_state`/`rt_waiter` set).
    pi: bool,
    /// Position in a `futex_waitv` vector (0 for a single futex).
    index: u32,
    wake: Wake,
}

/// The progress record of a thread sleeping in a futex call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FutexWait {
    /// What the thread waits for.
    pub kind: FutexWaitKind,
    /// The timeout, if any.
    pub deadline: Option<Instant>,
    /// Shared with the futex queue to wake this call across processes.
    pub wake: Wake,
}

/// The kinds of futex sleep.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FutexWaitKind {
    /// `FUTEX_WAIT`/`FUTEX_WAIT_BITSET`/`futex_wait`, with what
    /// `futex_wait_restart` needs.
    Wait {
        /// The futex word.
        uaddr: u64,
        /// The expected value.
        val: u32,
        /// The wait mask.
        bitset: u32,
        /// A shared key.
        shared: bool,
    },
    /// `FUTEX_LOCK_PI`/`FUTEX_LOCK_PI2`.
    LockPi,
    /// `futex_waitv`.
    Vector,
}

/// Priority-inheritance state of a contended PI futex (`futex_pi_state`),
/// kept while it has waiters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PiState {
    owner: i32,
}

#[derive(Debug, Default)]
struct FutexShard {
    queues: HashMap<FutexKey, VecDeque<Waiter>>,
    pi: HashMap<FutexKey, PiState>,
}

impl FutexShard {
    fn queue(&mut self, key: FutexKey) -> &mut VecDeque<Waiter> {
        self.queues.entry(key).or_default()
    }

    fn prune(&mut self, key: FutexKey) {
        if self.queues.get(&key).is_some_and(VecDeque::is_empty) {
            self.queues.remove(&key);
            self.pi.remove(&key);
        }
    }
}

/// 64-shard futex wait table shared by threads/processes using the same address space.
#[derive(Debug)]
pub struct FutexTable {
    shards: [Mutex<FutexShard>; FUTEX_SHARDS],
}

impl Default for FutexTable {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(FutexShard::default())),
        }
    }
}

/// Atomically reads a 32-bit futex word.
pub fn get_u32(p: &ProcState, addr: u64) -> Result<u32, Errno> {
    p.space.read_atomic_u32(addr).map_err(|_| Errno(EFAULT))
}

/// Atomically writes a 32-bit futex word.
pub fn put_u32(p: &ProcState, addr: u64, v: u32) -> Result<(), Errno> {
    p.space.write_atomic_u32(addr, v).map_err(|_| Errno(EFAULT))
}

/// Atomically compare-and-exchanges a 32-bit futex word.
pub fn compare_exchange_u32(
    p: &ProcState,
    addr: u64,
    expected: u32,
    desired: u32,
) -> Result<Result<u32, u32>, Errno> {
    p.space
        .compare_exchange_u32(addr, expected, desired)
        .map_err(|_| Errno(EFAULT))
}

impl FutexTable {
    fn shard(&self, key: FutexKey) -> std::sync::MutexGuard<'_, FutexShard> {
        self.shards[key.shard_index()]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Atomically checks `*uaddr == expected` while holding the bucket lock and
    /// enqueues `tid` on `key` if equal (`futex_wait_setup` semantics — zero
    /// lost-wakeup window against concurrent `FUTEX_WAKE`).
    pub fn enqueue_if_equal(
        &self,
        p: &ProcState,
        key: FutexKey,
        uaddr: u64,
        expected: u32,
        tid: i32,
        bitset: u32,
        wake: Wake,
    ) -> Result<(), Errno> {
        let mut s = self.shard(key);
        if get_u32(p, uaddr)? != expected {
            return Err(Errno(EAGAIN));
        }
        s.queue(key).push_back(Waiter {
            tid,
            bitset,
            pi: false,
            index: 0,
            wake,
        });
        Ok(())
    }

    /// Queues thread `tid` on `key` (`futex_queue`).
    pub fn enqueue(&self, key: FutexKey, tid: i32, bitset: u32, index: u32, wake: Wake) {
        let mut s = self.shard(key);
        s.queue(key).push_back(Waiter {
            tid,
            bitset,
            pi: false,
            index,
            wake,
        });
    }

    /// Removes every entry of thread `tid` (`futex_unqueue`), wherever a
    /// requeue moved it. Returns whether one was still queued.
    pub fn unqueue(&self, tid: i32) -> bool {
        let mut found = false;
        for shard_mu in &self.shards {
            let mut s = shard_mu.lock().unwrap_or_else(|e| e.into_inner());
            let mut emptied = Vec::new();
            for (key, q) in s.queues.iter_mut() {
                let before = q.len();
                q.retain(|w| w.tid != tid);
                found |= q.len() != before;
                if q.is_empty() {
                    emptied.push(*key);
                }
            }
            for key in emptied {
                s.prune(key);
            }
        }
        found
    }

    /// Interrupts all queued waiters of `tid` (e.g. on signal/exit/quiesce)
    /// without marking their futex waits as woken.
    pub fn interrupt_tid(&self, tid: i32) {
        for shard_mu in &self.shards {
            let s = shard_mu.lock().unwrap_or_else(|e| e.into_inner());
            for q in s.queues.values() {
                for w in q {
                    if w.tid == tid {
                        w.wake.interrupt();
                    }
                }
            }
        }
    }

    /// Interrupts every queued waiter across all buckets (e.g. on `exit_group`/`execve`).
    pub fn interrupt_all(&self) {
        for shard_mu in &self.shards {
            let s = shard_mu.lock().unwrap_or_else(|e| e.into_inner());
            for q in s.queues.values() {
                for w in q {
                    w.wake.interrupt();
                }
            }
        }
    }

    /// Whether thread `tid` has an entry on any queue.
    pub fn is_queued(&self, tid: i32) -> bool {
        self.shards.iter().any(|shard_mu| {
            let s = shard_mu.lock().unwrap_or_else(|e| e.into_inner());
            s.queues.values().any(|q| q.iter().any(|w| w.tid == tid))
        })
    }

    /// `futex_wake`: wakes up to `nr_wake` waiters whose bitset intersects
    /// `bitset`, in order. As in the kernel the count is tested after each
    /// wake, so any `nr_wake <= 1` wakes one waiter when there is one. A
    /// matching PI waiter is `EINVAL`.
    pub fn wake(&self, key: FutexKey, nr_wake: i32, bitset: u32) -> Result<u64, Errno> {
        let (woken, result) = {
            let mut s = self.shard(key);
            let Some(q) = s.queues.get_mut(&key) else {
                return Ok(0);
            };
            let mut woken = Vec::new();
            let mut i = 0;
            let mut result = Ok(());
            while i < q.len() {
                let w = &q[i];
                if w.pi {
                    result = Err(Errno(EINVAL));
                    break;
                }
                if w.bitset & bitset == 0 {
                    i += 1;
                    continue;
                }
                woken.push(q.remove(i).expect("queued futex waiter"));
                if woken.len() as i64 >= i64::from(nr_wake) {
                    break;
                }
            }
            s.prune(key);
            (woken, result)
        };
        for w in &woken {
            w.wake.signal(w.index);
        }
        result.map(|()| woken.len() as u64)
    }

    /// `futex_requeue` (not PI): wakes `nr_wake` waiters of `key1` and moves
    /// up to `nr_requeue` more to `key2`, returning how many were woken or
    /// moved. A PI waiter is `EINVAL`.
    pub fn requeue(
        &self,
        key1: FutexKey,
        key2: FutexKey,
        nr_wake: i32,
        nr_requeue: i32,
    ) -> Result<u64, Errno> {
        let idx1 = key1.shard_index();
        let idx2 = key2.shard_index();
        let mut count: i64 = 0;
        let mut woken = Vec::new();
        let mut moved = Vec::new();
        let mut result = Ok(());

        let extract = |s1: &mut FutexShard,
                       count: &mut i64,
                       woken: &mut Vec<Waiter>,
                       moved: &mut Vec<Waiter>,
                       result: &mut Result<(), Errno>| {
            if let Some(q) = s1.queues.get_mut(&key1) {
                let mut kept = VecDeque::new();
                while let Some(w) = q.pop_front() {
                    if *count - i64::from(nr_wake) >= i64::from(nr_requeue) || result.is_err() {
                        kept.push_back(w);
                        continue;
                    }
                    if w.pi {
                        *result = Err(Errno(EINVAL));
                        kept.push_back(w);
                        continue;
                    }
                    *count += 1;
                    if *count <= i64::from(nr_wake) {
                        woken.push(w);
                    } else {
                        moved.push(w);
                    }
                }
                *q = kept;
            }
            s1.prune(key1);
        };

        // Lock buckets in canonical ascending shard order to prevent AB-BA deadlocks.
        if idx1 == idx2 {
            let mut s = self.shards[idx1].lock().unwrap_or_else(|e| e.into_inner());
            extract(&mut s, &mut count, &mut woken, &mut moved, &mut result);
            if !moved.is_empty() {
                s.queue(key2).extend(moved);
            }
        } else if idx1 < idx2 {
            let mut s1 = self.shards[idx1].lock().unwrap_or_else(|e| e.into_inner());
            let mut s2 = self.shards[idx2].lock().unwrap_or_else(|e| e.into_inner());
            extract(&mut s1, &mut count, &mut woken, &mut moved, &mut result);
            if !moved.is_empty() {
                s2.queue(key2).extend(moved);
            }
        } else {
            let mut s2 = self.shards[idx2].lock().unwrap_or_else(|e| e.into_inner());
            let mut s1 = self.shards[idx1].lock().unwrap_or_else(|e| e.into_inner());
            extract(&mut s1, &mut count, &mut woken, &mut moved, &mut result);
            if !moved.is_empty() {
                s2.queue(key2).extend(moved);
            }
        }

        for w in &woken {
            w.wake.signal(w.index);
        }
        result.map(|()| count as u64)
    }

    // ------------------------------------------------------------- PI

    /// Queues `tid` as a waiter for PI futex `key` owned by `owner`
    /// (`__futex_queue` with `pi_state` attached).
    pub fn enqueue_pi(&self, key: FutexKey, tid: i32, owner: i32, wake: Wake) {
        let mut s = self.shard(key);
        s.pi.entry(key).or_insert(PiState { owner });
        s.queue(key).push_back(Waiter {
            tid,
            bitset: BITSET_MATCH_ANY,
            pi: true,
            index: 0,
            wake,
        });
    }

    /// The first waiter of `key` (`futex_top_waiter`): `Some(Some(owner))`
    /// for a PI waiter with the owner its `pi_state` records, `Some(None)`
    /// for a plain waiter, `None` without waiters.
    pub fn top_waiter(&self, key: FutexKey) -> Option<Option<i32>> {
        let s = self.shard(key);
        let w = s.queues.get(&key)?.front()?;
        Some(if w.pi {
            s.pi.get(&key).map(|st| st.owner)
        } else {
            None
        })
    }

    /// `wake_futex_pi`: pops the first PI waiter and records it as the new owner
    /// without waking it yet, so the caller can atomically update the user word
    /// before releasing the waiter.
    fn pop_hand_off(&self, key: FutexKey) -> Option<(i32, Wake)> {
        let mut s = self.shard(key);
        let q = s.queues.get_mut(&key)?;
        let w = q.pop_front()?;
        if let Some(st) = s.pi.get_mut(&key) {
            st.owner = w.tid;
        }
        s.prune(key);
        Some((w.tid, w.wake))
    }

    fn owned_pi_keys(&self, tid: i32) -> Vec<FutexKey> {
        let mut owned = Vec::new();
        for shard_mu in &self.shards {
            let s = shard_mu.lock().unwrap_or_else(|e| e.into_inner());
            for (k, st) in &s.pi {
                if st.owner == tid {
                    owned.push(*k);
                }
            }
        }
        owned
    }
}

/// `futex_unlock_pi` for the owner `me`: with waiters the first one is
/// the new owner (`wake_futex_pi` writes `FUTEX_WAITERS | tid`); without,
/// the word becomes 0.
pub fn unlock_pi(p: &ProcState, uaddr: u64, shared: bool, me: i32) -> Result<u64, Errno> {
    let key = key(p, uaddr, shared, true)?;
    let futex = p.futex();
    loop {
        let uval = get_u32(p, uaddr)?;
        if uval & FUTEX_TID_MASK != me as u32 {
            return Err(Errno(EPERM));
        }
        if let Some(top) = futex.top_waiter(key) {
            // A plain waiter at the head, or a PI state owned by someone else,
            // is inconsistent (EINVAL).
            if top != Some(me) {
                return Err(Errno(EINVAL));
            }
            let (new, wake) = futex.pop_hand_off(key).expect("a waiter is queued");
            put_u32(p, uaddr, FUTEX_WAITERS | new as u32)?;
            wake.signal(0);
            return Ok(0);
        }
        if compare_exchange_u32(p, uaddr, uval, 0)?.is_ok() {
            return Ok(0);
        }
    }
}

/// `exit_pi_state_list`: every contended PI futex the exiting thread owns
/// passes to its first waiter, which records itself as owner keeping
/// `FUTEX_OWNER_DIED` (`fixup_pi_state_owner`).
pub fn exit_pi(p: &ProcState, tid: i32) {
    let futex = p.futex();
    let owned = futex.owned_pi_keys(tid);
    for key in owned {
        if let Some((new, wake)) = futex.pop_hand_off(key) {
            if let Ok(uval) = get_u32(p, key.addr) {
                let _ = put_u32(
                    p,
                    key.addr,
                    (uval & FUTEX_OWNER_DIED) | FUTEX_WAITERS | new as u32,
                );
            }
            wake.signal(0);
        }
    }
}

/// The encoded operation of `FUTEX_WAKE_OP` (`futex_atomic_op_inuser`):
/// atomically applies it to the word at `uaddr` via CAS and returns whether
/// the comparison of the old value holds. An unknown operation is `ENOSYS`
/// before the word changes; an unknown comparison is `ENOSYS` after it changed.
pub fn atomic_op(p: &ProcState, encoded: u32, uaddr: u64) -> Result<bool, Errno> {
    const FUTEX_OP_OPARG_SHIFT: u32 = 8;
    let op = (encoded & 0x7000_0000) >> 28;
    let cmp = (encoded & 0x0f00_0000) >> 24;
    let sext12 = |v: u32| ((v << 20) as i32) >> 20;
    let mut oparg = sext12((encoded & 0x00ff_f000) >> 12);
    let cmparg = sext12(encoded & 0x0000_0fff);
    if encoded & (FUTEX_OP_OPARG_SHIFT << 28) != 0 {
        // Out-of-range shifts are masked (with a kernel warning).
        oparg = 1i32.wrapping_shl((oparg & 31) as u32);
    }
    let old = loop {
        let cur = get_u32(p, uaddr)? as i32;
        let new = match op {
            0 => oparg,
            1 => cur.wrapping_add(oparg),
            2 => cur | oparg,
            3 => cur & !oparg,
            4 => cur ^ oparg,
            _ => return Err(Errno(ENOSYS)),
        };
        if compare_exchange_u32(p, uaddr, cur as u32, new as u32)?.is_ok() {
            break cur;
        }
    };
    Ok(match cmp {
        0 => old == cmparg,
        1 => old != cmparg,
        2 => old < cmparg,
        3 => old <= cmparg,
        4 => old > cmparg,
        5 => old >= cmparg,
        _ => return Err(Errno(ENOSYS)),
    })
}

/// `handle_futex_death` for the futex at `uaddr` of exiting thread `tid`:
/// a lock it owns gets `FUTEX_OWNER_DIED` (keeping `FUTEX_WAITERS`) and,
/// unless it is a PI futex, one waiter is woken. A pending operation on a
/// futex without an owner wakes a waiter too. Returns false to stop the
/// walk (a fault).
fn futex_death(p: &ProcState, uaddr: u64, tid: i32, pi: bool, pending: bool) -> bool {
    if uaddr % 4 != 0 {
        return false;
    }
    let Ok(uval) = get_u32(p, uaddr) else {
        return false;
    };
    let owner = uval & FUTEX_TID_MASK;
    let shared = FutexKey {
        addr: uaddr,
        shared: true,
    };
    if pending && !pi && owner == 0 {
        let _ = p.futex().wake(shared, 1, BITSET_MATCH_ANY);
        return true;
    }
    if owner != tid as u32 {
        return true;
    }
    if put_u32(p, uaddr, (uval & FUTEX_WAITERS) | FUTEX_OWNER_DIED).is_err() {
        return false;
    }
    if !pi && uval & FUTEX_WAITERS != 0 {
        let _ = p.futex().wake(shared, 1, BITSET_MATCH_ANY);
    }
    true
}

/// Releases a thread's robust and PI futexes, then removes its waits.
pub fn exit_thread(p: &ProcState, t: &Thread) {
    if t.robust_list.0 != 0 {
        exit_robust_list(p, t.tid, t.robust_list.0, false);
    }
    if t.compat_robust_list != 0 {
        exit_robust_list(p, t.tid, t.compat_robust_list, true);
    }
    exit_pi(p, t.tid);
    p.futex().unqueue(t.tid);
}

/// Clears a live address space's child-TID word and wakes one shared waiter.
pub fn clear_child_tid(p: &ProcState, addr: u64) {
    if addr != 0
        && put_u32(p, addr, 0).is_ok()
        && let Ok(key) = key(p, addr, true, false)
    {
        let _ = p.futex().wake(key, 1, BITSET_MATCH_ANY);
    }
}

/// `exit_robust_list` for exiting thread `tid` with list head `head`
/// (`struct robust_list_head`: `list.next`, `futex_offset`,
/// `list_op_pending`; bit 0 of an entry pointer marks a PI futex), or with
/// `compat` `compat_exit_robust_list` for a `struct
/// compat_robust_list_head` of 32-bit words, whose futex addresses wrap at
/// 32 bits (`futex_uaddr`: `compat_ptr(base + futex_offset)`).
fn exit_robust_list(p: &ProcState, tid: i32, head: u64, compat: bool) {
    let width = if compat { 4 } else { 8 };
    let read = |p: &ProcState, addr: u64| -> Option<u64> {
        let mut b = [0u8; 8];
        p.space.read(addr, &mut b[..width]).ok()?;
        Some(u64::from_le_bytes(b))
    };
    let uaddr = |entry: u64, offset: u64| {
        if compat {
            u64::from((entry as u32).wrapping_add(offset as u32))
        } else {
            entry.wrapping_add(offset)
        }
    };
    let w = width as u64;
    let Some(first) = read(p, head) else {
        return;
    };
    let Some(offset) = read(p, head + w) else {
        return;
    };
    let Some(pending_raw) = read(p, head + 2 * w) else {
        return;
    };
    let (pending, pending_pi) = (pending_raw & !1, pending_raw & 1 != 0);
    let (mut entry, mut pi) = (first & !1, first & 1 != 0);
    let mut limit = ROBUST_LIST_LIMIT;
    while entry != head {
        let next = read(p, entry);
        if entry != pending && !futex_death(p, uaddr(entry, offset), tid, pi, false) {
            return;
        }
        let Some(next) = next else {
            return;
        };
        (entry, pi) = (next & !1, next & 1 != 0);
        limit -= 1;
        if limit == 0 {
            break;
        }
    }
    if pending != 0 {
        futex_death(p, uaddr(pending, offset), tid, pending_pi, true);
    }
}
