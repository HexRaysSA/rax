//! Unix sockets in a closed guest family.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use rax_user_core::supplied_fs::WorkspaceSocket;

use super::super::super::socket_control::Credentials;
use super::super::super::syscall::ready::{Polled, ev};
use super::{
    EADDRINUSE, EAGAIN, ECONNREFUSED, ECONNRESET, EINVAL, EMSGSIZE, ENFILE, ENOTCONN, EPERM, EPIPE,
    Errno, FileObject, FileType, O_RDWR, OpenFile, Rights, pipe,
    rights::{Registry, Ticket},
};

mod datagram;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub(crate) enum SocketKind {
    Stream = 1,
    Datagram = 2,
    Seqpacket = 5,
}

pub(crate) const UNIX_FAMILY: [u8; 2] = 1u16.to_le_bytes();

/// The wire address, including `sa_family`. Abstract names may contain NULs.
pub(crate) type LocalName = Arc<[u8]>;

#[derive(Debug, Default)]
pub(super) struct Names {
    next: u32,
    sockets: HashMap<(SocketKind, LocalName), Weak<OpenFile>>,
    pathnames: HashMap<u64, Weak<OpenFile>>,
}

impl Names {
    fn bind(
        &mut self,
        kind: SocketKind,
        name: LocalName,
        file: Weak<OpenFile>,
    ) -> Result<(), Errno> {
        match self.sockets.entry((kind, name)) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(file);
                Ok(())
            }
            std::collections::hash_map::Entry::Occupied(_) => Err(Errno(EADDRINUSE)),
        }
    }

    fn reserve(&mut self, kind: SocketKind, file: &Weak<OpenFile>) -> Result<LocalName, Errno> {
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
            let name: LocalName = Arc::from(name);
            if self.bind(kind, name.clone(), file.clone()).is_ok() {
                return Ok(name);
            }
        }
        Err(Errno(EADDRINUSE))
    }

    fn release(&mut self, kind: SocketKind, name: LocalName) {
        self.sockets.remove(&(kind, name));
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
    sender_name: Arc<OnceLock<LocalName>>,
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
    name: Arc<OnceLock<LocalName>>,
    pathname: Option<Arc<WorkspaceSocket>>,
    packets: Packets,
    datagram_peer: Option<datagram::Peer>,
    datagram_writers: HashMap<u64, Weak<OpenFile>>,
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
    paired: bool,
}

impl Drop for Pair {
    fn drop(&mut self) {
        self.pool.release(self.slots);
    }
}

fn wake(file: Weak<OpenFile>, events: u32) {
    if let Some(file) = file.upgrade() {
        file.woke(events);
    }
}

/// A Unix socket endpoint with immutable socket inode and owner identity.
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
    let pair = Pair::allocate(pool, rights, kind, true)?;
    let files = [0, 1].map(|side| pair.open_file(side, flags, credentials));
    let mut state = pair.state.lock().unwrap();
    let names = state.ends.each_ref().map(|end| end.name.clone());
    for (side, end) in state.ends.iter_mut().enumerate() {
        end.file = Arc::downgrade(&files[side]);
        if kind == SocketKind::Datagram {
            let remote = Arc::downgrade(&files[1 - side]);
            end.datagram_peer = Some(datagram::Peer {
                file: remote.clone(),
                name: names[1 - side].clone(),
            });
            let other_inode = as_socket(&files[1 - side]).inode;
            end.datagram_writers.insert(other_inode, remote);
        }
    }
    Ok(files)
}

pub(super) fn datagram(
    pool: &Arc<pipe::PipePool>,
    rights: &Arc<Registry>,
    flags: u32,
) -> Result<Arc<OpenFile>, Errno> {
    let pair = Pair::allocate(pool, rights, SocketKind::Datagram, false)?;
    let file = pair.open_file(0, flags, (0, u32::MAX, u32::MAX));
    pair.state.lock().unwrap().ends[0].file = Arc::downgrade(&file);
    Ok(file)
}

impl Pair {
    fn allocate(
        pool: &Arc<pipe::PipePool>,
        rights: &Arc<Registry>,
        kind: SocketKind,
        paired: bool,
    ) -> Result<Arc<Self>, Errno> {
        let slots = match kind {
            SocketKind::Stream => STREAM_SLOTS,
            SocketKind::Datagram | SocketKind::Seqpacket => PACKET_SLOTS,
        } * if paired { 2 } else { 1 };
        if !pool.reserve(slots) {
            return Err(Errno(ENFILE));
        }
        Ok(Arc::new(Self {
            state: Mutex::new(State::default()),
            pool: pool.clone(),
            rights: Arc::downgrade(rights),
            kind,
            slots,
            paired,
        }))
    }

    fn open_file(
        self: &Arc<Self>,
        side: usize,
        flags: u32,
        credentials: (i32, u32, u32),
    ) -> Arc<OpenFile> {
        let inode = self.pool.allocate_inode();
        OpenFile::new(
            FileObject::GuestSocket(GuestSocket {
                pair: self.clone(),
                side,
                inode,
                credentials,
            }),
            FileType::Socket,
            format!("socket:[{inode}]"),
            None,
            O_RDWR | flags,
        )
    }
}

impl GuestSocket {
    pub(crate) fn kind(&self) -> SocketKind {
        self.pair.kind
    }

    pub(crate) fn name(&self, peer: bool) -> Result<Option<LocalName>, Errno> {
        let state = self.pair.state.lock().unwrap();
        let end = &state.ends[self.side];
        if !peer {
            return Ok(end.name.get().cloned());
        }
        if self.kind() == SocketKind::Datagram {
            let peer = end.datagram_peer.as_ref().ok_or(Errno(ENOTCONN))?;
            return Ok(peer.name.get().cloned());
        }
        Ok(state.ends[1 - self.side].name.get().cloned())
    }

    pub(crate) fn peer_credentials(&self) -> (i32, u32, u32) {
        if self.pair.paired {
            self.credentials
        } else {
            (0, u32::MAX, u32::MAX)
        }
    }

    pub(crate) fn bind_abstract(&self, name: Option<LocalName>) -> Result<(), Errno> {
        let mut state = self.pair.state.lock().unwrap();
        self.bind_locked(&mut state.ends[self.side], name)
    }

    pub(crate) fn bind_pathname(
        &self,
        name: LocalName,
        create: impl FnOnce() -> Result<Arc<WorkspaceSocket>, Errno>,
    ) -> Result<(), Errno> {
        let mut state = self.pair.state.lock().unwrap();
        let end = &mut state.ends[self.side];
        if end.name.get().is_some() {
            return Err(Errno(EINVAL));
        }
        let inode = create()?;
        self.pair
            .pool
            .socket_names
            .lock()
            .unwrap()
            .pathnames
            .insert(inode.ino(), end.file.clone());
        end.pathname = Some(inode);
        end.name.set(name).unwrap();
        Ok(())
    }

    pub(crate) fn pathname_socket(&self, inode: &WorkspaceSocket) -> Result<Arc<OpenFile>, Errno> {
        self.pair
            .pool
            .socket_names
            .lock()
            .unwrap()
            .pathnames
            .get(&inode.ino())
            .and_then(Weak::upgrade)
            .ok_or(Errno(ECONNREFUSED))
    }

    fn bind_locked(&self, end: &mut End, name: Option<LocalName>) -> Result<(), Errno> {
        if end.name.get().is_some() {
            return if name.is_none() {
                Ok(())
            } else {
                Err(Errno(EINVAL))
            };
        }
        let mut names = self.pair.pool.socket_names.lock().unwrap();
        let name = match name {
            Some(name) => {
                names.bind(self.kind(), name.clone(), end.file.clone())?;
                name
            }
            None => names.reserve(self.kind(), &end.file)?,
        };
        end.name.set(name).unwrap();
        Ok(())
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
                name: front.sender_name.get().cloned(),
                rights: front
                    .rights
                    .as_ref()
                    .map_or_else(Rights::default, Ticket::peek),
            });
        }
        let mut packet = end.packets.messages.pop_front().unwrap();
        end.packets.bytes -= len;
        let writers = end.datagram_writers.values().cloned().collect();
        let changed = state.changed(1 - self.side);
        drop(state);
        if self.kind() == SocketKind::Seqpacket {
            wake(changed, ev::OUT | ev::WRNORM | ev::WRBAND);
        }
        datagram::wake_writers(writers);
        packet.bytes.truncate(size);
        Ok(ReceivedPacket {
            bytes: packet.bytes,
            full: len,
            credentials,
            name: packet.sender_name.get().cloned(),
            rights: packet.rights.map_or_else(Rights::default, Ticket::take),
        })
    }

    pub(crate) fn send_packet(&self, packet: Vec<u8>, source: &Sender) -> Result<usize, Errno> {
        if self.kind() == SocketKind::Datagram {
            let destination =
                self.datagram_destination(None::<fn() -> Result<Arc<OpenFile>, Errno>>)?;
            return self.send_datagram(packet, source, &destination);
        }
        debug_assert!(packet.len() <= MAX_PACKET_SIZE);
        let mut state = self.pair.state.lock().unwrap();
        let end = &mut state.ends[self.side];
        if std::mem::take(&mut end.reset) {
            return Err(Errno(ECONNRESET));
        }
        if end.shut & WRITE != 0 {
            return Err(Errno(EPIPE));
        }
        let local_passcred = end.passcred;
        if local_passcred && end.name.get().is_none() {
            self.bind_locked(end, None)?;
        }
        let name = end.name.clone();
        let peer_side = 1 - self.side;
        let receiver = &mut state.ends[peer_side];
        let len = self.enqueue_packet(receiver, packet, source, local_passcred, name)?;
        let receiver = state.changed(peer_side);
        drop(state);
        wake(receiver, ev::IN | ev::RDNORM);
        Ok(len)
    }

    fn enqueue_packet(
        &self,
        receiver: &mut End,
        bytes: Vec<u8>,
        source: &Sender,
        local_passcred: bool,
        sender_name: Arc<OnceLock<LocalName>>,
    ) -> Result<usize, Errno> {
        if receiver.shut & READ != 0 {
            return Err(Errno(EPIPE));
        }
        let len = bytes.len();
        if receiver.packets.used() + len + PACKET_OVERHEAD > PACKET_CAPACITY {
            return Err(Errno(EAGAIN));
        }
        let credentials = source.capture(local_passcred || receiver.passcred);
        let rights = source.queue_rights(&self.pair.rights, receiver)?;
        receiver.packets.messages.push_back(Packet {
            bytes,
            credentials,
            rights,
            sender_name,
        });
        receiver.packets.bytes += len;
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

    pub(crate) fn shutdown(&self, how: i32) -> Result<(), Errno> {
        let flags = (how + 1) as u8;
        let peer_flags = (flags & READ) << 1 | (flags & WRITE) >> 1;
        let mut state = self.pair.state.lock().unwrap();
        state.ends[self.side].shut |= flags;
        if self.kind() != SocketKind::Datagram {
            state.ends[1 - self.side].shut |= peer_flags;
        }
        let local = state.changed(self.side);
        let remote = state.ends[1 - self.side].file.clone();
        let writers = state.ends[self.side]
            .datagram_writers
            .values()
            .cloned()
            .collect();
        let connected =
            self.kind() != SocketKind::Datagram || state.ends[self.side].datagram_peer.is_some();
        drop(state);
        let mask = ev::IN | ev::RDNORM | ev::OUT | ev::WRNORM | ev::WRBAND | ev::HUP | ev::RDHUP;
        wake(local, mask);
        wake(remote, mask);
        datagram::wake_writers(writers);
        if connected {
            Ok(())
        } else {
            Err(Errno(ENOTCONN))
        }
    }

    pub(crate) fn poll(&self) -> (Polled, SocketWait) {
        let state = self.pair.state.lock().unwrap();
        let end = &state.ends[self.side];
        let peer = &state.ends[1 - self.side];
        let datagram_peer = end.datagram_peer.clone();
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
        let shut_write = end.shut & WRITE != 0;
        let wait = SocketWait {
            pair: self.pair.clone(),
            generation: state.generation,
        };
        drop(state);
        let writable = if self.kind() == SocketKind::Datagram {
            self.datagram_writable(datagram_peer.as_ref())
        } else {
            writable
        };
        if shut_write || writable {
            mask |= ev::OUT | ev::WRNORM | ev::WRBAND;
        }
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
        let writers = std::mem::take(&mut end.datagram_writers);
        let destination = end.datagram_peer.take();
        let pathname = end.pathname.take();
        if let Some(inode) = &pathname {
            self.pair
                .pool
                .socket_names
                .lock()
                .unwrap()
                .pathnames
                .remove(&inode.ino());
        } else if let Some(name) = end.name.get().cloned() {
            self.pair
                .pool
                .socket_names
                .lock()
                .unwrap()
                .release(self.kind(), name);
        }
        end.shut = BOTH;
        if self.kind() != SocketKind::Datagram {
            let peer = &mut state.ends[1 - self.side];
            peer.shut = BOTH;
            peer.reset |= dropped;
        }
        let peer = state.changed(1 - self.side);
        drop(state);
        drop((incoming, packets, pathname));
        self.remove_writer(destination.as_ref());
        datagram::wake_writers(writers.into_values().collect());
        wake(
            peer,
            ev::IN | ev::RDNORM | ev::OUT | ev::WRNORM | ev::WRBAND | ev::HUP | ev::RDHUP | ev::ERR,
        );
    }
}

fn as_socket(file: &OpenFile) -> &GuestSocket {
    match &file.object {
        FileObject::GuestSocket(socket) => socket,
        _ => unreachable!("private Unix registry holds only guest sockets"),
    }
}
