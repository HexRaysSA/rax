//! The endpoints of a closed guest's unnamed Unix socket pair.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};

use super::super::super::syscall::ready::{Polled, ev};
use super::{
    EAGAIN, ECONNREFUSED, ECONNRESET, EMSGSIZE, ENFILE, ENOTCONN, EPIPE, Errno, FileObject,
    FileType, O_RDWR, OpenFile, pipe,
};

const PAGE: usize = 4096;
/// Account for the power-of-two allocation for a full VecDeque.
const RESERVED_SLOTS: usize = 64;
pub(crate) const BUFFER_SIZE: usize = 52 * PAGE;
/// Linux's Unix datagram send limit is SO_SNDBUF minus 32 bytes.
pub(crate) const MAX_PACKET_SIZE: usize = BUFFER_SIZE - 32;
/// Budget an allocation and a queue slot even for an empty packet.
const PACKET_OVERHEAD: usize = 128;
const PACKET_CAPACITY: usize = BUFFER_SIZE + PACKET_OVERHEAD;
const READ: u8 = 1;
const WRITE: u8 = 2;
const BOTH: u8 = READ | WRITE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum SocketKind {
    Stream = 1,
    Datagram = 2,
    Seqpacket = 5,
}

#[derive(Debug, Default)]
struct Packets {
    messages: VecDeque<Vec<u8>>,
    bytes: usize,
}

impl Packets {
    fn used(&self) -> usize {
        self.bytes + self.messages.len() * PACKET_OVERHEAD
    }
}

#[derive(Debug, Default)]
struct End {
    incoming: VecDeque<u8>,
    packets: Packets,
    closed: bool,
    disconnected: bool,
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
    kind: SocketKind,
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

/// An anonymous Unix socket endpoint with immutable socket inode and peer identity.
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
    kind: SocketKind,
    credentials: (i32, u32, u32),
) -> Result<[Arc<OpenFile>; 2], Errno> {
    if !pool.reserve(2 * RESERVED_SLOTS) {
        return Err(Errno(ENFILE));
    }
    let pair = Arc::new(Pair {
        state: Mutex::new(State::default()),
        pool: pool.clone(),
        kind,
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
    pub(crate) fn kind(&self) -> SocketKind {
        self.pair.kind
    }

    pub(crate) fn connected(&self) -> bool {
        !self.pair.state.lock().unwrap().ends[self.side].disconnected
    }

    pub(crate) fn read(&self, buf: &mut [u8], peek: bool) -> Result<usize, Errno> {
        if self.kind() != SocketKind::Stream {
            let (packet, _) = self.receive_packet(buf.len(), peek, false)?;
            buf[..packet.len()].copy_from_slice(&packet);
            return Ok(packet.len());
        }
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
        if self.kind() != SocketKind::Stream {
            if data.len() > MAX_PACKET_SIZE {
                return Err(Errno(EMSGSIZE));
            }
            return self.send_packet(data.to_vec());
        }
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

    /// Deliver a single record and its original length. The queue is released
    /// before guest memory is touched, so an unsuccessful copy still consumes it.
    pub(crate) fn receive_packet(
        &self,
        size: usize,
        peek: bool,
        blocking: bool,
    ) -> Result<(Vec<u8>, usize), Errno> {
        let mut state = self.pair.state.lock().unwrap();
        let end = &mut state.ends[self.side];
        if std::mem::take(&mut end.reset) {
            return Err(Errno(ECONNRESET));
        }
        let Some(front) = end.packets.messages.front() else {
            return if end.shut & READ != 0 && (blocking || self.kind() == SocketKind::Seqpacket) {
                Ok((Vec::new(), 0))
            } else {
                Err(Errno(EAGAIN))
            };
        };
        let len = front.len();
        if peek {
            return Ok((front[..len.min(size)].to_vec(), len));
        }
        let mut packet = end.packets.messages.pop_front().unwrap();
        end.packets.bytes -= len;
        let sender = state.changed(1 - self.side);
        drop(state);
        wake(sender, ev::OUT | ev::WRNORM | ev::WRBAND);
        packet.truncate(size);
        Ok((packet, len))
    }

    pub(crate) fn send_packet(&self, packet: Vec<u8>) -> Result<usize, Errno> {
        debug_assert!(packet.len() <= MAX_PACKET_SIZE);
        let mut state = self.pair.state.lock().unwrap();
        let peer_side = 1 - self.side;
        let peer_closed = state.ends[peer_side].closed;
        let end = &mut state.ends[self.side];
        if std::mem::take(&mut end.reset) {
            return Err(Errno(ECONNRESET));
        }
        if end.shut & WRITE != 0 {
            return Err(Errno(EPIPE));
        }
        if peer_closed && self.kind() == SocketKind::Datagram {
            if end.disconnected {
                return Err(Errno(ENOTCONN));
            }
            end.disconnected = true;
            end.packets = Packets::default();
            let local = state.changed(self.side);
            drop(state);
            wake(local, ev::IN | ev::RDNORM);
            return Err(Errno(ECONNREFUSED));
        }
        let peer = &mut state.ends[peer_side];
        if peer.shut & READ != 0 {
            return Err(Errno(EPIPE));
        }
        let len = packet.len();
        if peer.packets.used() + len + PACKET_OVERHEAD > PACKET_CAPACITY {
            return Err(Errno(EAGAIN));
        }
        peer.packets.messages.push_back(packet);
        peer.packets.bytes += len;
        let receiver = state.changed(peer_side);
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
        let state = self.pair.state.lock().unwrap();
        let end = &state.ends[self.side];
        match self.kind() {
            SocketKind::Stream => end.incoming.len(),
            SocketKind::Datagram => end.packets.messages.front().map_or(0, Vec::len),
            SocketKind::Seqpacket => end.packets.bytes,
        }
    }

    pub(crate) fn shutdown(&self, how: i32) {
        let flags = (how + 1) as u8;
        let peer_flags = (flags & READ) << 1 | (flags & WRITE) >> 1;
        let mut state = self.pair.state.lock().unwrap();
        state.ends[self.side].shut |= flags;
        if self.kind() != SocketKind::Datagram {
            state.ends[1 - self.side].shut |= peer_flags;
        }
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
        let peer = &state.ends[1 - self.side];
        let (level, writable) = if self.kind() == SocketKind::Stream {
            (end.incoming.len(), peer.incoming.len() < BUFFER_SIZE)
        } else {
            (
                end.packets.used(),
                peer.packets.used() + PACKET_OVERHEAD <= PACKET_CAPACITY,
            )
        };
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
        if end.shut & WRITE != 0 || writable {
            mask |= ev::OUT | ev::WRNORM | ev::WRBAND;
        }
        let wait = SocketWait {
            pair: self.pair.clone(),
            generation: state.generation,
        };
        (
            Polled {
                mask,
                level: level as u64,
            },
            wait,
        )
    }
}

impl Drop for GuestSocket {
    fn drop(&mut self) {
        let mut state = self.pair.state.lock().unwrap();
        let end = &mut state.ends[self.side];
        let dropped = !end.incoming.is_empty() || !end.packets.messages.is_empty();
        end.incoming = VecDeque::new();
        end.packets = Packets::default();
        end.shut = BOTH;
        end.closed = true;
        if self.kind() != SocketKind::Datagram {
            let peer = &mut state.ends[1 - self.side];
            peer.shut = BOTH;
            peer.reset |= dropped;
        }
        let peer = state.changed(1 - self.side);
        drop(state);
        wake(
            peer,
            ev::IN | ev::RDNORM | ev::OUT | ev::WRNORM | ev::WRBAND | ev::HUP | ev::RDHUP | ev::ERR,
        );
    }
}
