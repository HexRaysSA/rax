//! Hosted ancillary descriptor passing.
//!
//! `SCM_RIGHTS` descriptors travel as host descriptors, so they reach other
//! processes as they do on Linux. A description has more than its host
//! descriptor (its status flags, the personality's objects), so a send also
//! records each description here, keyed by its host object's identity: a
//! receiver in the same process gets the same description back, as Linux
//! gives it. A description without a host descriptor (an `eventfd`,
//! `timerfd`, `signalfd`, `epoll` instance, or synthesized `/proc` file)
//! travels as a stand-in socket that only this record resolves, so it
//! reaches only its own process; another receives the stand-in.

use std::collections::VecDeque;
use std::os::fd::AsRawFd;
use std::sync::{Arc, Mutex, Weak};

use super::super::fs::fd::OpenFile;
pub use super::super::socket_control::{Cmsg, Out, from_compat, split};

/// `SCM_MAX_FD`.
pub const MAX_FDS: usize = 253;

/// A host object's identity (`st_dev`, `st_ino`).
pub type Key = (u64, u64);

/// The identity of host descriptor `fd`; none for an object the host
/// gives no inode (Darwin reports inode 0 for every IP socket), which is
/// therefore never recorded and arrives as a new description.
pub fn key_of(fd: &impl AsRawFd) -> Option<Key> {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: the descriptor is borrowed for the duration of the call and
    // the ManuallyDrop keeps the File from closing it.
    let f = std::mem::ManuallyDrop::new(unsafe {
        <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(fd.as_raw_fd())
    });
    f.metadata()
        .ok()
        .filter(|m| m.ino() != 0)
        .map(|m| (m.dev(), m.ino()))
}

/// A description in flight.
enum Held {
    /// One with a host descriptor, which keeps its host object alive.
    Weak(Weak<OpenFile>),
    /// One sent by its stand-in, kept alive here until received.
    Strong(Arc<OpenFile>),
}

/// Descriptions sent from this process, oldest first. Past [`MAX_INFLIGHT`]
/// the oldest are forgotten (a receiver then gets a new description).
static INFLIGHT: Mutex<VecDeque<(Key, Held)>> = Mutex::new(VecDeque::new());

/// Records kept at most.
const MAX_INFLIGHT: usize = 1024;

/// Records `file`, sent as the host object `key`; `strong` for a stand-in.
pub fn register(key: Key, file: &Arc<OpenFile>, strong: bool) {
    let mut q = INFLIGHT.lock().unwrap();
    q.retain(|(_, h)| !matches!(h, Held::Weak(w) if w.strong_count() == 0));
    if q.len() >= MAX_INFLIGHT {
        q.pop_front();
    }
    let held = if strong {
        Held::Strong(file.clone())
    } else {
        Held::Weak(Arc::downgrade(file))
    };
    q.push_back((key, held));
}

/// Forgets the most recent record of `key` (a send that failed).
pub fn unregister(key: Key) {
    let mut q = INFLIGHT.lock().unwrap();
    if let Some(i) = q.iter().rposition(|(k, _)| *k == key) {
        q.remove(i);
    }
}

/// Takes the oldest live description recorded as `key`.
pub fn claim(key: Key) -> Option<Arc<OpenFile>> {
    let mut q = INFLIGHT.lock().unwrap();
    while let Some(i) = q.iter().position(|(k, _)| *k == key) {
        let (_, held) = q.remove(i).unwrap();
        match held {
            Held::Strong(f) => return Some(f),
            Held::Weak(w) => {
                if let Some(f) = w.upgrade() {
                    return Some(f);
                }
            }
        }
    }
    None
}
