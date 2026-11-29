//! The endpoints of a closed guest's unnamed Unix stream socket pair.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};

use super::super::super::syscall::ready::{Polled, ev};
use super::{
    EAGAIN, ECONNRESET, ENFILE, EPIPE, Errno, FileObject, FileType, O_RDWR, OpenFile, pipe,
};

const PAGE: usize = 4096;
/// Account for the power-of-two allocation for a full VecDeque.
const RESERVED_SLOTS: usize = 64;
pub(crate) const BUFFER_SIZE: usize = 52 * PAGE;
const READ: u8 = 1;
const WRITE: u8 = 2;
const BOTH: u8 = READ | WRITE;

#[derive(Debug, Default)]
struct End {
    incoming: VecDeque<u8>,
    shut: u8,
    reset: bool,
    file: Weak<OpenFile>,
}

#[derive(Debug, Default)]
struct State {
    ends: [End; 2],
    generation: u64,
}

impl State {
    /// Return a weak watcher reference without running callbacks under the lock.
    fn changed(&mut self, side: usize) -> Weak<OpenFile> {
        self.generation = self.generation.wrapping_add(1);
        self.ends[side].file.clone()
    }
}

#[derive(Debug)]
struct Pair {
    state: Mutex<State>,
    pool: Arc<pipe::PipePool>,
}

impl Drop for Pair {
    fn drop(&mut self) {
        self.pool.release(2 * RESERVED_SLOTS);
    }
}

fn wake(file: Weak<OpenFile>, events: u32) {
    if let Some(file) = file.upgrade() {
        file.woke(events);
    }
}

/// An anonymous stream endpoint with immutable socket inode and peer identity.
pub struct GuestSocket {
    pair: Arc<Pair>,
    side: usize,
    pub(crate) inode: u64,
    pub(crate) credentials: (i32, u32, u32),
}

#[derive(Clone, Debug)]
pub(crate) struct SocketWait {
    pair: Arc<Pair>,
    generation: u64,
}

impl PartialEq for SocketWait {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.pair, &other.pair) && self.generation == other.generation
    }
}

impl Eq for SocketWait {}

impl SocketWait {
    pub(crate) fn changed(&self) -> bool {
        self.pair.state.lock().unwrap().generation != self.generation
    }
}

pub(super) fn pair(
    pool: &Arc<pipe::PipePool>,
    flags: u32,
    credentials: (i32, u32, u32),
) -> Result<[Arc<OpenFile>; 2], Errno> {
    if !pool.reserve(2 * RESERVED_SLOTS) {
        return Err(Errno(ENFILE));
    }
    let pair = Arc::new(Pair {
        state: Mutex::new(State::default()),
        pool: pool.clone(),
    });
    let files = [0, 1].map(|side| {
        let inode = pool.allocate_inode();
        OpenFile::new(
            FileObject::GuestSocket(GuestSocket {
                pair: pair.clone(),
                side,
                inode,
                credentials,
            }),
            FileType::Socket,
            format!("socket:[{inode}]"),
            None,
            O_RDWR | flags,
        )
    });
    pair.state.lock().unwrap().ends = files.each_ref().map(|file| End {
        file: Arc::downgrade(file),
        ..End::default()
    });
    Ok(files)
}

impl GuestSocket {
    pub(crate) fn read(&self, buf: &mut [u8], peek: bool) -> Result<usize, Errno> {
        let mut state = self.pair.state.lock().unwrap();
        let end = &mut state.ends[self.side];
        let len = buf.len().min(end.incoming.len());
        if len == 0 {
            if buf.is_empty() {
                return Ok(0);
            }
            if end.reset {
                if !peek {
                    end.reset = false;
                }
                return Err(Errno(ECONNRESET));
            }
            return if end.shut & READ != 0 {
                Ok(0)
            } else {
                Err(Errno(EAGAIN))
            };
        }
        for (dst, src) in buf[..len].iter_mut().zip(end.incoming.iter()) {
            *dst = *src;
        }
        if !peek {
            end.incoming.drain(..len);
            let sender = state.changed(1 - self.side);
            drop(state);
            wake(sender, ev::OUT | ev::WRNORM | ev::WRBAND);
        }
        Ok(len)
    }

    pub(crate) fn write(&self, data: &[u8]) -> Result<usize, Errno> {
        let mut state = self.pair.state.lock().unwrap();
        if state.ends[self.side].shut & WRITE != 0 {
            return Err(Errno(EPIPE));
        }
        let peer = &mut state.ends[1 - self.side];
        let len = data.len().min(BUFFER_SIZE - peer.incoming.len());
        if len == 0 {
            return if data.is_empty() {
                Ok(0)
            } else {
                Err(Errno(EAGAIN))
            };
        }
        peer.incoming.extend(&data[..len]);
        let receiver = state.changed(1 - self.side);
        drop(state);
        wake(receiver, ev::IN | ev::RDNORM);
        Ok(len)
    }

    pub(crate) fn error(&self) -> i32 {
        let mut state = self.pair.state.lock().unwrap();
        if std::mem::take(&mut state.ends[self.side].reset) {
            ECONNRESET
        } else {
            0
        }
    }

    pub(crate) fn queued(&self) -> usize {
        self.pair.state.lock().unwrap().ends[self.side]
            .incoming
            .len()
    }

    pub(crate) fn shutdown(&self, how: i32) {
        let flags = (how + 1) as u8;
        let peer_flags = (flags & READ) << 1 | (flags & WRITE) >> 1;
        let mut state = self.pair.state.lock().unwrap();
        state.ends[self.side].shut |= flags;
        state.ends[1 - self.side].shut |= peer_flags;
        let local = state.changed(self.side);
        let remote = state.ends[1 - self.side].file.clone();
        drop(state);
        let mask = ev::IN | ev::RDNORM | ev::OUT | ev::WRNORM | ev::WRBAND | ev::HUP | ev::RDHUP;
        wake(local, mask);
        wake(remote, mask);
    }

    pub(crate) fn poll(&self) -> (Polled, SocketWait) {
        let state = self.pair.state.lock().unwrap();
        let end = &state.ends[self.side];
        let level = end.incoming.len() as u64;
        let mut mask = 0;
        if level > 0 || end.shut & READ != 0 {
            mask |= ev::IN | ev::RDNORM;
        }
        if end.shut & READ != 0 {
            mask |= ev::RDHUP;
        }
        if end.shut == BOTH {
            mask |= ev::HUP;
        }
        if end.reset {
            mask |= ev::ERR;
        }
        if end.shut & WRITE != 0 || state.ends[1 - self.side].incoming.len() < BUFFER_SIZE {
            mask |= ev::OUT | ev::WRNORM | ev::WRBAND;
        }
        let wait = SocketWait {
            pair: self.pair.clone(),
            generation: state.generation,
        };
        (Polled { mask, level }, wait)
    }
}

impl Drop for GuestSocket {
    fn drop(&mut self) {
        let mut state = self.pair.state.lock().unwrap();
        let dropped = !state.ends[self.side].incoming.is_empty();
        state.ends[self.side].incoming = VecDeque::new();
        state.ends[self.side].shut = BOTH;
        let peer = &mut state.ends[1 - self.side];
        peer.shut = BOTH;
        peer.reset |= dropped;
        let peer = state.changed(1 - self.side);
        drop(state);
        wake(
            peer,
            ev::IN | ev::RDNORM | ev::OUT | ev::WRNORM | ev::WRBAND | ev::HUP | ev::RDHUP | ev::ERR,
        );
    }
}
