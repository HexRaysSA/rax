//! The endpoints of a closed guest's unnamed Unix socket pair.

use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex, Weak};

use super::super::super::socket_control::Credentials;
use super::super::super::syscall::ready::{Polled, ev};
use super::{
    EADDRINUSE, EAGAIN, ECONNREFUSED, ECONNRESET, EMSGSIZE, ENFILE, ENOTCONN, EPIPE, Errno,
    FileObject, FileType, O_RDWR, OpenFile, Rights, pipe,
    rights::{Registry, Ticket},
};

const PAGE: usize = 4096;
// Space for the power-of-two allocations of a stream's bytes and identity
// spans. Coalescing adjacent spans avoids metadata for every scalar write.
const MAX_SPANS: usize = 1024;
const STREAM_SLOTS: usize = 64 + (MAX_SPANS * size_of::<Span>()).div_ceil(PAGE);
const PACKET_SLOTS: usize = 64;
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

pub(crate) const UNIX_FAMILY: [u8; 2] = 1u16.to_le_bytes();

/// The five hexadecimal digits of an automatically bound abstract name.
pub(crate) type LocalName = [u8; 8];

#[derive(Debug, Default)]
pub(super) struct Names {
    next: u32,
    used: HashSet<LocalName>,
}

impl Names {
    fn reserve(&mut self) -> Result<LocalName, Errno> {
        const COUNT: u32 = 1 << 20;
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for _ in 0..COUNT {
            let number = self.next;
            self.next = (self.next + 1) % COUNT;
            let mut name = [0; 8];
            name[..2].copy_from_slice(&UNIX_FAMILY);
            for (digit, byte) in name[3..].iter_mut().rev().enumerate() {
                *byte = HEX[((number >> (4 * digit)) & 0xf) as usize];
            }
            if self.used.insert(name) {
                return Ok(name);
            }
        }
        Err(Errno(EADDRINUSE))
    }

    fn release(&mut self, name: LocalName) {
        self.used.remove(&name);
    }
}

#[derive(Debug)]
struct Span {
    len: usize,
    credentials: Option<Credentials>,
    rights: Option<Ticket>,
}

#[derive(Debug, Default)]
struct Stream {
    bytes: VecDeque<u8>,
    spans: VecDeque<Span>,
}

impl Stream {
    fn discard(&mut self, len: usize) {
        self.bytes.drain(..len);
        let mut remaining = len;
        while remaining > 0 {
            let front = self.spans.front_mut().unwrap();
            if remaining < front.len {
                front.len -= remaining;
                break;
            }
            remaining -= front.len;
            self.spans.pop_front();
        }
    }

    fn can_coalesce(&self, credentials: Option<Credentials>, has_rights: bool) -> bool {
        !has_rights
            && self
                .spans
                .back()
                .is_some_and(|span| span.rights.is_none() && span.credentials == credentials)
    }

    fn room(&self, credentials: Option<Credentials>, has_rights: bool) -> usize {
        if self.spans.len() == MAX_SPANS && !self.can_coalesce(credentials, has_rights) {
            return 0;
        }
        BUFFER_SIZE - self.bytes.len()
    }

    fn append(&mut self, data: &[u8], credentials: Option<Credentials>, rights: Option<Ticket>) {
        if self.can_coalesce(credentials, rights.is_some()) {
            self.spans.back_mut().unwrap().len += data.len();
        } else {
            self.spans.push_back(Span {
                len: data.len(),
                credentials,
                rights,
            });
        }
        self.bytes.extend(data);
    }
}

pub(crate) struct StreamRead {
    pub(crate) len: usize,
    pub(crate) credentials: Option<Credentials>,
    pub(crate) rights: Rights,
}

#[derive(Debug)]
struct Packet {
    bytes: Vec<u8>,
    credentials: Option<Credentials>,
    rights: Option<Ticket>,
}

pub(crate) struct ReceivedPacket {
    pub(crate) bytes: Vec<u8>,
    pub(crate) full: usize,
    pub(crate) credentials: Option<Credentials>,
    pub(crate) name: Option<LocalName>,
    pub(crate) rights: Rights,
}

/// Credentials offered with a send. The implicit identity is captured only
/// when one of the endpoints has SO_PASSCRED enabled at enqueue time.
#[derive(Default)]
pub(crate) struct Sender {
    pub(crate) implicit: Option<Credentials>,
    pub(crate) explicit: Option<Credentials>,
    pub(crate) rights: Rights,
    pub(crate) uid: u32,
    pub(crate) inflight_limit: u64,
}

impl Sender {
    fn capture(&self, passcred: bool) -> Option<Credentials> {
        self.explicit
            .or(if passcred { self.implicit } else { None })
    }

    fn queue_rights(&self, registry: &Weak<Registry>, peer: &End) -> Result<Option<Ticket>, Errno> {
        if self.rights.0.is_empty() {
            return Ok(None);
        }
        let registry = registry.upgrade().ok_or(Errno(EPIPE))?;
        registry.queue(
            &peer.file,
            self.rights.clone(),
            self.uid,
            self.inflight_limit,
        )
    }
}

#[derive(Debug, Default)]
struct Packets {
    messages: VecDeque<Packet>,
    bytes: usize,
}

impl Packets {
    fn used(&self) -> usize {
        self.bytes + self.messages.len() * PACKET_OVERHEAD
    }
}

#[derive(Debug, Default)]
struct End {
    incoming: Stream,
    passcred: bool,
    name: Option<LocalName>,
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
    rights: Weak<Registry>,
    kind: SocketKind,
    slots: usize,
}

impl Drop for Pair {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap();
        let mut names = self.pool.socket_names.lock().unwrap();
        for name in state.ends.iter().filter_map(|end| end.name) {
            names.release(name);
        }
        self.pool.release(2 * self.slots);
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
    rights: &Arc<Registry>,
    flags: u32,
    kind: SocketKind,
    credentials: (i32, u32, u32),
) -> Result<[Arc<OpenFile>; 2], Errno> {
    let slots = if kind == SocketKind::Stream {
        STREAM_SLOTS
    } else {
        PACKET_SLOTS
    };
    if !pool.reserve(2 * slots) {
        return Err(Errno(ENFILE));
    }
    let pair = Arc::new(Pair {
        state: Mutex::new(State::default()),
        pool: pool.clone(),
        rights: Arc::downgrade(rights),
        kind,
        slots,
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

    pub(crate) fn name(&self, peer: bool) -> Result<Option<LocalName>, Errno> {
        let state = self.pair.state.lock().unwrap();
        if peer && state.ends[self.side].disconnected {
            return Err(Errno(ENOTCONN));
        }
        Ok(state.ends[self.side ^ usize::from(peer)].name)
    }

    pub(crate) fn passcred(&self) -> bool {
        self.pair.state.lock().unwrap().ends[self.side].passcred
    }

    pub(crate) fn set_passcred(&self, enabled: bool) {
        self.pair.state.lock().unwrap().ends[self.side].passcred = enabled;
    }

    pub(crate) fn read(&self, buf: &mut [u8], peek: bool) -> Result<usize, Errno> {
        if self.kind() != SocketKind::Stream {
            let packet = self.receive_packet(buf.len(), peek, false)?;
            buf[..packet.bytes.len()].copy_from_slice(&packet.bytes);
            return Ok(packet.bytes.len());
        }
        self.read_stream(buf, peek, None).map(|result| result.len)
    }

    /// Stop at a sender change or the first message carrying descriptors.
    /// A partial read of that message consumes its descriptors once.
    pub(crate) fn read_stream(
        &self,
        buf: &mut [u8],
        peek: bool,
        previous: Option<Credentials>,
    ) -> Result<StreamRead, Errno> {
        let mut state = self.pair.state.lock().unwrap();
        let end = &mut state.ends[self.side];
        if end.incoming.bytes.is_empty() {
            if end.reset {
                if !peek {
                    end.reset = false;
                }
                return Err(Errno(ECONNRESET));
            }
            return if end.shut & READ != 0 {
                Ok(StreamRead {
                    len: 0,
                    credentials: end.passcred.then_some(Credentials::EOF),
                    rights: Rights::default(),
                })
            } else {
                Err(Errno(EAGAIN))
            };
        }
        let mut len = 0;
        let mut credentials = previous;
        let mut transfer = None;
        for (index, span) in end.incoming.spans.iter().enumerate() {
            if end.passcred || previous.is_some() {
                let sender = span.credentials.unwrap_or(Credentials::UNKNOWN);
                if credentials.is_some_and(|saved| saved != sender) {
                    break;
                }
                credentials = Some(sender);
            }
            len += span.len.min(buf.len() - len);
            if span.rights.is_some() {
                transfer = Some(index);
                break;
            }
            if len == buf.len() {
                break;
            }
        }
        for (dst, src) in buf[..len].iter_mut().zip(&end.incoming.bytes) {
            *dst = *src;
        }
        let mut taken = None;
        let mut rights = Rights::default();
        if let Some(index) = transfer {
            let span = &mut end.incoming.spans[index];
            if peek {
                rights = span.rights.as_ref().unwrap().peek();
            } else {
                taken = span.rights.take();
            }
        }
        let sender = if !peek && len > 0 {
            end.incoming.discard(len);
            state.changed(1 - self.side)
        } else {
            Weak::new()
        };
        drop(state);
        wake(sender, ev::OUT | ev::WRNORM | ev::WRBAND);
        if let Some(ticket) = taken {
            rights = ticket.take();
        }
        Ok(StreamRead {
            len,
            credentials,
            rights,
        })
    }

    pub(crate) fn write(&self, data: &[u8]) -> Result<usize, Errno> {
        self.write_from(data, &Sender::default())
    }

    pub(crate) fn write_from(&self, data: &[u8], source: &Sender) -> Result<usize, Errno> {
        if self.kind() != SocketKind::Stream {
            if data.len() > MAX_PACKET_SIZE {
                return Err(Errno(EMSGSIZE));
            }
            return self.send_packet(data.to_vec(), source);
        }
        let mut state = self.pair.state.lock().unwrap();
        if state.ends[self.side].shut & WRITE != 0 {
            return Err(Errno(EPIPE));
        }
        let local_passcred = state.ends[self.side].passcred;
        let peer = &mut state.ends[1 - self.side];
        let credentials = source.capture(local_passcred || peer.passcred);
        let room = peer.incoming.room(credentials, !source.rights.0.is_empty());
        let len = data.len().min(room);
        if len == 0 {
            return if data.is_empty() {
                Ok(0)
            } else {
                Err(Errno(EAGAIN))
            };
        }
        let rights = source.queue_rights(&self.pair.rights, peer)?;
        peer.incoming.append(&data[..len], credentials, rights);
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
    ) -> Result<ReceivedPacket, Errno> {
        let mut state = self.pair.state.lock().unwrap();
        let name = state.ends[1 - self.side].name;
        let end = &mut state.ends[self.side];
        if std::mem::take(&mut end.reset) {
            return Err(Errno(ECONNRESET));
        }
        let Some(front) = end.packets.messages.front() else {
            return if end.shut & READ != 0 && (blocking || self.kind() == SocketKind::Seqpacket) {
                Ok(ReceivedPacket {
                    bytes: Vec::new(),
                    full: 0,
                    credentials: None,
                    name: None,
                    rights: Rights::default(),
                })
            } else {
                Err(Errno(EAGAIN))
            };
        };
        let len = front.bytes.len();
        let credentials = end
            .passcred
            .then(|| front.credentials.unwrap_or(Credentials::UNKNOWN));
        if peek {
            return Ok(ReceivedPacket {
                bytes: front.bytes[..len.min(size)].to_vec(),
                full: len,
                credentials,
                name,
                rights: front
                    .rights
                    .as_ref()
                    .map_or_else(Rights::default, Ticket::peek),
            });
        }
        let mut packet = end.packets.messages.pop_front().unwrap();
        end.packets.bytes -= len;
        let sender = state.changed(1 - self.side);
        drop(state);
        wake(sender, ev::OUT | ev::WRNORM | ev::WRBAND);
        packet.bytes.truncate(size);
        Ok(ReceivedPacket {
            bytes: packet.bytes,
            full: len,
            credentials,
            name,
            rights: packet.rights.map_or_else(Rights::default, Ticket::take),
        })
    }

    pub(crate) fn send_packet(&self, packet: Vec<u8>, source: &Sender) -> Result<usize, Errno> {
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
            let discarded = std::mem::take(&mut end.packets);
            let local = state.changed(self.side);
            drop(state);
            drop(discarded);
            wake(local, ev::IN | ev::RDNORM);
            return Err(Errno(ECONNREFUSED));
        }
        let local_passcred = end.passcred;
        if local_passcred && end.name.is_none() {
            end.name = Some(self.pair.pool.socket_names.lock().unwrap().reserve()?);
        }
        let peer = &mut state.ends[peer_side];
        if peer.shut & READ != 0 {
            return Err(Errno(EPIPE));
        }
        let len = packet.len();
        if peer.packets.used() + len + PACKET_OVERHEAD > PACKET_CAPACITY {
            return Err(Errno(EAGAIN));
        }
        let credentials = source.capture(local_passcred || peer.passcred);
        let rights = source.queue_rights(&self.pair.rights, peer)?;
        peer.packets.messages.push_back(Packet {
            bytes: packet,
            credentials,
            rights,
        });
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
            SocketKind::Stream => end.incoming.bytes.len(),
            SocketKind::Datagram => end
                .packets
                .messages
                .front()
                .map_or(0, |packet| packet.bytes.len()),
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
            (
                end.incoming.bytes.len(),
                peer.incoming.bytes.len() < BUFFER_SIZE && peer.incoming.spans.len() < MAX_SPANS,
            )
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
        let dropped = !end.incoming.bytes.is_empty() || !end.packets.messages.is_empty();
        let incoming = std::mem::take(&mut end.incoming);
        let packets = std::mem::take(&mut end.packets);
        end.shut = BOTH;
        end.closed = true;
        if self.kind() != SocketKind::Datagram {
            let peer = &mut state.ends[1 - self.side];
            peer.shut = BOTH;
            peer.reset |= dropped;
        }
        let peer = state.changed(1 - self.side);
        drop(state);
        drop((incoming, packets));
        wake(
            peer,
            ev::IN | ev::RDNORM | ev::OUT | ev::WRNORM | ev::WRBAND | ev::HUP | ev::RDHUP | ev::ERR,
        );
    }
}
