//! Queues for guest-owned Darwin pipes and unnamed local stream sockets.
//! Scheduler waiters hold the queue without extending an endpoint's lifetime.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::user::darwin::abi::Errno;
use crate::user::darwin::abi::types::Stat;

pub(crate) const PIPE_BUF: usize = 512;
const NORMAL_SIZE: usize = 16 * 1024;
const MAX_SIZE: usize = 64 * 1024;
const UNIX_STREAM_BUFFER: usize = 8192;
const UNIX_STREAM_LOW_WATER: usize = 2048;
const PIPE_SIZES: [usize; 7] = [PIPE_BUF, 1024, 2048, 4096, 8192, NORMAL_SIZE, MAX_SIZE];

pub(crate) const POLLIN: i16 = 0x01;
pub(crate) const POLLOUT: i16 = 0x04;
pub(crate) const POLLHUP: i16 = 0x10;
pub(crate) const POLLNVAL: i16 = 0x20;
pub(crate) const POLLRDNORM: i16 = 0x40;
const POLLPRI: i16 = 0x02;
const POLLRDBAND: i16 = 0x80;
const POLLWRBAND: i16 = 0x100;
pub(crate) const POLL_READ: i16 = POLLIN | POLLPRI | POLLRDNORM | POLLRDBAND;
pub(crate) const POLL_WRITE: i16 = POLLOUT | POLLWRBAND;
pub(crate) const POLL_VNODE: i16 = 0x1e00;
pub(crate) const POLL_WATCH: i16 = POLL_READ | POLL_WRITE | POLLHUP | POLL_VNODE;

#[derive(Debug)]
struct State {
    bytes: VecDeque<u8>,
    capacity: usize,
    reader: bool,
    writer: bool,
    discarding: bool,
}

impl State {
    fn poll(&self, read: bool, events: i16) -> i16 {
        if events & POLL_VNODE != 0 {
            return POLLNVAL;
        }
        if events & POLL_WATCH == 0 {
            return 0;
        }
        let peer_open = if read { self.writer } else { self.reader };
        if !peer_open {
            return POLLHUP | (events & POLL_READ);
        }
        if read && !self.bytes.is_empty() {
            return events & POLL_READ;
        }
        if !read && self.capacity.max(NORMAL_SIZE) - self.bytes.len() >= PIPE_BUF {
            return events & POLL_WRITE;
        }
        0
    }
}

/// One direction of a byte queue, shared by duplicated descriptors.
#[derive(Debug)]
pub struct PipeEnd {
    state: Arc<Mutex<State>>,
    inode: u64,
    uid: u32,
    gid: u32,
    read: bool,
    no_sigpipe: AtomicBool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PipeCondition {
    Read,
    Write(usize),
    Poll(i16),
}

#[derive(Clone, Debug)]
pub(crate) struct PipeWait {
    state: Arc<Mutex<State>>,
    read: bool,
    condition: PipeCondition,
    send: Option<Arc<Mutex<State>>>,
}

impl PartialEq for PipeWait {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
            && self.read == other.read
            && self.condition == other.condition
            && match (&self.send, &other.send) {
                (Some(first), Some(second)) => Arc::ptr_eq(first, second),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Eq for PipeWait {}

impl PipeWait {
    pub(crate) fn ready(&self) -> bool {
        if let (Some(send), PipeCondition::Poll(events)) = (&self.send, self.condition) {
            return stream_poll(&self.state, send, events) != 0;
        }
        let state = self.state.lock().unwrap();
        match self.condition {
            PipeCondition::Read => state.discarding || !state.writer || !state.bytes.is_empty(),
            PipeCondition::Write(space) => {
                !state.reader
                    || !state.writer
                    || state.discarding
                    || space <= state.capacity - state.bytes.len()
            }
            PipeCondition::Poll(events) => state.poll(self.read, events) != 0,
        }
    }
}

impl PipeEnd {
    pub(crate) fn pair(uid: u32, gid: u32) -> (Self, Self) {
        Self::with_capacity(uid, gid, 0)
    }

    fn with_capacity(uid: u32, gid: u32, capacity: usize) -> (Self, Self) {
        static NEXT_INODE: AtomicU64 = AtomicU64::new(1);
        let state = Arc::new(Mutex::new(State {
            bytes: VecDeque::new(),
            capacity,
            reader: true,
            writer: true,
            discarding: false,
        }));
        let end = |read| Self {
            state: Arc::clone(&state),
            inode: NEXT_INODE.fetch_add(1, Ordering::Relaxed),
            uid,
            gid,
            read,
            no_sigpipe: AtomicBool::new(false),
        };
        (end(true), end(false))
    }

    pub(crate) fn check(&self, read: bool, offset: Option<i64>) -> Result<(), Errno> {
        if self.read != read {
            return Err(Errno::EBADF);
        }
        if offset.is_some() {
            return Err(Errno::ESPIPE);
        }
        Ok(())
    }

    pub(crate) fn wait(&self, condition: PipeCondition) -> PipeWait {
        PipeWait {
            state: Arc::clone(&self.state),
            read: self.read,
            condition,
            send: None,
        }
    }

    pub(crate) fn poll(&self, events: i16) -> i16 {
        self.state.lock().unwrap().poll(self.read, events)
    }

    pub(crate) fn read_with(
        &self,
        count: usize,
        copy: impl FnOnce(&[u8]) -> Result<(), Errno>,
    ) -> Result<usize, Errno> {
        let mut state = self.state.lock().unwrap();
        if state.discarding {
            return Ok(0);
        }
        if count != 0 && state.bytes.is_empty() && state.writer {
            return Err(Errno::EAGAIN);
        }
        let n = count.min(state.bytes.len());
        if n != 0 {
            let bytes = state.bytes.make_contiguous();
            copy(&bytes[..n])?;
            state.bytes.drain(..n);
        }
        Ok(n)
    }

    pub(crate) fn write_with(
        &self,
        count: usize,
        atomic: bool,
        start: bool,
        copy: impl FnOnce(usize, bool) -> Result<Vec<u8>, Errno>,
    ) -> Result<usize, Errno> {
        let mut state = self.state.lock().unwrap();
        if !state.reader || !state.writer {
            return Err(Errno::EPIPE);
        }
        if count == 0 {
            return Ok(0);
        }
        if state.discarding {
            copy(count, true)?;
            return Ok(count);
        }
        if start && count > state.capacity - state.bytes.len() {
            let target = state.bytes.len() + count;
            state.capacity = PIPE_SIZES
                .into_iter()
                .find(|&size| size > target)
                .unwrap_or(MAX_SIZE);
        }
        let free = state.capacity - state.bytes.len();
        if free == 0 || (atomic && count > free) {
            return Err(Errno::EAGAIN);
        }
        let n = count.min(free);
        let bytes = copy(n, false)?;
        debug_assert_eq!(bytes.len(), n);
        state.bytes.extend(bytes);
        Ok(n)
    }

    pub(crate) fn available(&self) -> u64 {
        if self.read {
            self.state.lock().unwrap().bytes.len() as u64
        } else {
            0
        }
    }

    pub(crate) fn stat(&self) -> Stat {
        let state = self.state.lock().unwrap();
        let size = state.bytes.len();
        let block = state.capacity.max(NORMAL_SIZE);
        Stat {
            ino: self.inode,
            mode: 0o010660,
            uid: self.uid,
            gid: self.gid,
            size: size as i64,
            blksize: block as i32,
            blocks: size.div_ceil(block) as i64,
            ..Default::default()
        }
    }

    pub(crate) fn no_sigpipe(&self) -> bool {
        self.no_sigpipe.load(Ordering::Relaxed)
    }

    pub(crate) fn set_no_sigpipe(&self, enabled: bool) {
        self.no_sigpipe.store(enabled, Ordering::Relaxed);
    }
}

impl Drop for PipeEnd {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap();
        if self.read {
            state.reader = false;
            state.capacity = 0;
            state.bytes = VecDeque::new();
        } else {
            state.writer = false;
        }
    }
}

/// One endpoint of a private, unnamed AF_UNIX byte stream. Each direction
/// owns a queue, and a dup or fork shares this endpoint via the fileglob.
#[derive(Debug)]
pub struct LocalStream {
    receive: PipeEnd,
    send: PipeEnd,
}

impl LocalStream {
    pub(crate) fn pair(uid: u32, gid: u32) -> (Self, Self) {
        let (receive_a, send_b) = PipeEnd::with_capacity(uid, gid, UNIX_STREAM_BUFFER);
        let (receive_b, send_a) = PipeEnd::with_capacity(uid, gid, UNIX_STREAM_BUFFER);
        (
            Self {
                receive: receive_a,
                send: send_a,
            },
            Self {
                receive: receive_b,
                send: send_b,
            },
        )
    }

    pub(crate) fn end(&self, read: bool) -> &PipeEnd {
        if read { &self.receive } else { &self.send }
    }

    pub(crate) fn stat(&self) -> Stat {
        Stat {
            mode: 0o140666,
            blksize: UNIX_STREAM_BUFFER as i32,
            blocks: 0,
            ..self.receive.stat()
        }
    }

    pub(crate) fn shutdown(&self, how: i32) -> Result<(), Errno> {
        if !(0..=2).contains(&how) {
            return Err(Errno::EINVAL);
        }
        if how != 1 {
            let mut receive = self.receive.state.lock().unwrap();
            receive.discarding = true;
            receive.bytes.clear();
        }
        if how != 0 {
            self.send.state.lock().unwrap().writer = false;
        }
        Ok(())
    }

    pub(crate) fn poll(&self, events: i16) -> i16 {
        stream_poll(&self.receive.state, &self.send.state, events)
    }

    pub(crate) fn poll_wait(&self, events: i16) -> PipeWait {
        PipeWait {
            send: Some(self.send.state.clone()),
            ..self.receive.wait(PipeCondition::Poll(events))
        }
    }
}

fn stream_poll(receive: &Mutex<State>, send: &Mutex<State>, events: i16) -> i16 {
    // XNU dispatches requests containing POLLPRI to out-of-band readiness.
    if events & POLLPRI != 0 {
        return 0;
    }
    let mut ready = 0;
    let reads = events & (POLLIN | POLLRDNORM);
    if reads != 0 {
        let receive = receive.lock().unwrap();
        if receive.discarding || !receive.writer {
            ready |= reads | POLLHUP;
        } else if !receive.bytes.is_empty() {
            ready |= reads;
        }
    }
    if events & POLLOUT != 0 {
        let send = send.lock().unwrap();
        if !send.reader || !send.writer {
            ready |= POLLHUP;
        } else if !send.discarding && send.capacity - send.bytes.len() >= UNIX_STREAM_LOW_WATER {
            ready |= POLLOUT;
        }
    }
    ready
}
