//! Address lookup and connections for guest-owned Unix datagrams.

use super::*;

// The default max_dgram_qlen is 10. Linux checks whether the queue
// already exceeds that value before adding an asymmetric packet.
const UNCONNECTED_QUEUE_LIMIT: usize = 11;
const OUTPUT: u32 = ev::OUT | ev::WRNORM | ev::WRBAND;

#[derive(Clone, Debug)]
pub(super) struct Peer {
    pub(super) file: Weak<OpenFile>,
    pub(super) name: Arc<OnceLock<LocalName>>,
}

impl GuestSocket {
    pub(crate) fn abstract_datagram(&self, name: LocalName) -> Result<Arc<OpenFile>, Errno> {
        self.pair
            .pool
            .socket_names
            .lock()
            .unwrap()
            .sockets
            .get(&(SocketKind::Datagram, name))
            .and_then(Weak::upgrade)
            .ok_or(Errno(ECONNREFUSED))
    }

    pub(crate) fn disconnect_datagram(&self) {
        self.update_datagram_peer(None);
    }

    pub(crate) fn connect_datagram(
        &self,
        resolve: impl FnOnce() -> Result<Arc<OpenFile>, Errno>,
    ) -> Result<(), Errno> {
        let identity = {
            let mut state = self.pair.state.lock().unwrap();
            let end = &mut state.ends[self.side];
            if end.passcred {
                self.bind_locked(end, None)?;
            }
            end.file.clone()
        };
        let destination = resolve()?;
        let receiver = as_socket(&destination);
        let next = {
            let mut state = receiver.pair.state.lock().unwrap();
            let end = &mut state.ends[receiver.side];
            if !can_send(&identity, end) {
                return Err(Errno(EPERM));
            }
            end.datagram_writers.insert(self.inode, identity);
            Peer {
                file: end.file.clone(),
                name: end.name.clone(),
            }
        };
        self.update_datagram_peer(Some(next));
        Ok(())
    }

    fn update_datagram_peer(&self, next: Option<Peer>) {
        let mut state = self.pair.state.lock().unwrap();
        let end = &mut state.ends[self.side];
        let previous = std::mem::replace(&mut end.datagram_peer, next);
        let changed = match (&previous, &end.datagram_peer) {
            (Some(previous), Some(next)) => !previous.file.ptr_eq(&next.file),
            (None, None) => false,
            _ => true,
        };
        let discarded = (changed && previous.is_some()).then(|| std::mem::take(&mut end.packets));
        let writers = if changed {
            end.datagram_writers.values().cloned().collect()
        } else {
            Vec::new()
        };
        let local = state.changed(self.side);
        drop(state);
        drop(discarded);
        if changed {
            self.remove_writer(previous.as_ref());
        }
        wake_writers(writers);
        wake(local, OUTPUT);
    }

    pub(super) fn remove_writer(&self, previous: Option<&Peer>) {
        if let Some(destination) = previous.and_then(|peer| peer.file.upgrade()) {
            let receiver = as_socket(&destination);
            receiver.pair.state.lock().unwrap().ends[receiver.side]
                .datagram_writers
                .remove(&self.inode);
        }
    }

    /// Capture the destination description. Waiting on it does not keep the
    /// file open, so close and abstract-name reuse are visible to the send.
    pub(crate) fn datagram_destination(
        &self,
        resolve: Option<impl FnOnce() -> Result<Arc<OpenFile>, Errno>>,
    ) -> Result<Arc<OpenFile>, Errno> {
        let mut state = self.pair.state.lock().unwrap();
        let end = &mut state.ends[self.side];
        if std::mem::take(&mut end.reset) {
            return Err(Errno(ECONNRESET));
        }
        if end.shut & WRITE != 0 {
            return Err(Errno(EPIPE));
        }
        if end.passcred && end.name.get().is_none() {
            self.bind_locked(end, None)?;
        }
        if let Some(resolve) = resolve {
            drop(state);
            return resolve();
        }
        let peer = end.datagram_peer.as_ref().ok_or(Errno(ENOTCONN))?;
        match peer.file.upgrade() {
            Some(destination) => Ok(destination),
            None => {
                drop(state);
                self.update_datagram_peer(None);
                Err(Errno(ECONNREFUSED))
            }
        }
    }

    pub(crate) fn send_datagram(
        &self,
        bytes: Vec<u8>,
        source: &Sender,
        destination: &OpenFile,
    ) -> Result<usize, Errno> {
        debug_assert!(bytes.len() <= MAX_PACKET_SIZE);
        let (identity, name, local_passcred) = {
            let state = self.pair.state.lock().unwrap();
            let end = &state.ends[self.side];
            (end.file.clone(), end.name.clone(), end.passcred)
        };
        let receiver = as_socket(destination);
        let mut state = receiver.pair.state.lock().unwrap();
        let end = &mut state.ends[receiver.side];
        if !can_send(&identity, end) {
            return Err(Errno(EPERM));
        }
        if end.shut & READ == 0 && datagram_queue_full(end, &identity) {
            return Err(Errno(EAGAIN));
        }
        let len = self.enqueue_packet(end, bytes, source, local_passcred, name)?;
        let receiver = state.changed(receiver.side);
        drop(state);
        wake(receiver, ev::IN | ev::RDNORM);
        Ok(len)
    }

    pub(crate) fn datagram_wait(destination: &OpenFile) -> SocketWait {
        let receiver = as_socket(destination);
        SocketWait {
            pair: receiver.pair.clone(),
            generation: receiver.pair.state.lock().unwrap().generation,
        }
    }

    pub(super) fn datagram_writable(&self, peer: Option<&Peer>) -> bool {
        let Some(destination) = peer.and_then(|peer| peer.file.upgrade()) else {
            // An unconnected or closed destination doesn't block a write.
            return true;
        };
        let identity = self.pair.state.lock().unwrap().ends[self.side].file.clone();
        let receiver = as_socket(&destination);
        let state = receiver.pair.state.lock().unwrap();
        let end = &state.ends[receiver.side];
        end.shut & READ != 0
            || !can_send(&identity, end)
            || (!datagram_queue_full(end, &identity)
                && end.packets.used() + PACKET_OVERHEAD <= PACKET_CAPACITY)
    }
}

fn can_send(sender: &Weak<OpenFile>, recipient: &End) -> bool {
    recipient
        .datagram_peer
        .as_ref()
        .is_none_or(|peer| peer.file.ptr_eq(sender))
}

fn datagram_queue_full(end: &End, sender: &Weak<OpenFile>) -> bool {
    !end.file.ptr_eq(sender)
        && end.datagram_peer.is_none()
        && end.packets.messages.len() >= UNCONNECTED_QUEUE_LIMIT
}

pub(super) fn wake_writers(writers: Vec<Weak<OpenFile>>) {
    for writer in writers.into_iter().filter_map(|writer| writer.upgrade()) {
        let socket = as_socket(&writer);
        let local = socket.pair.state.lock().unwrap().changed(socket.side);
        wake(local, OUTPUT);
    }
}
