//! Open file descriptions carried in the receive queues of closed Unix sockets.
//!
//! A socket may be queued on itself or in a cycle of other queued sockets.
//! Keep the strong references in the guest family, outside of socket queues.
//! The queues own tickets, and a sweep can then retire unreachable transfers.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use super::{ENFILE, ETOOMANYREFS, Errno, FileObject, NOFILE_HARD, OpenFile};

/// The open descriptions imported at sendmsg entry, including across a wait.
#[derive(Clone, Debug, Default)]
pub struct Rights(pub(crate) Vec<Arc<OpenFile>>);

impl PartialEq for Rights {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.iter().zip(&other.0).all(|(a, b)| Arc::ptr_eq(a, b))
    }
}

impl Eq for Rights {}

#[derive(Debug)]
struct Transfer {
    receiver: Weak<OpenFile>,
    uid: u32,
    rights: Rights,
    sockets: usize,
}

#[derive(Debug, Default)]
struct InFlight {
    transfers: HashMap<u64, Transfer>,
    by_uid: HashMap<u32, usize>,
    files: usize,
    sockets: usize,
    next: u64,
}

impl InFlight {
    fn remove(&mut self, id: u64) -> Option<Transfer> {
        let transfer = self.transfers.remove(&id)?;
        let len = transfer.rights.0.len();
        self.files -= len;
        self.sockets -= transfer.sockets;
        let count = self.by_uid.get_mut(&transfer.uid).unwrap();
        *count -= len;
        if *count == 0 {
            self.by_uid.remove(&transfer.uid);
        }
        Some(transfer)
    }
}

/// All unnamed sockets in a closed guest family share these in-flight files.
#[derive(Debug, Default)]
pub(super) struct Registry(Mutex<InFlight>);

impl Registry {
    pub(super) fn queue(
        self: &Arc<Self>,
        receiver: &Weak<OpenFile>,
        rights: Rights,
        uid: u32,
        limit: u64,
    ) -> Result<Option<Ticket>, Errno> {
        let len = rights.0.len();
        if len == 0 {
            return Ok(None);
        }
        let mut state = self.0.lock().unwrap();
        let count = state.by_uid.get(&uid).copied().unwrap_or(0);
        if count as u64 > limit {
            return Err(Errno(ETOOMANYREFS));
        }
        if state.files + len > NOFILE_HARD as usize {
            return Err(Errno(ENFILE));
        }
        let sockets = rights.0.iter().filter(|file| is_socket(file)).count();
        let id = state.next;
        state.next += 1;
        state.files += len;
        state.sockets += sockets;
        state.by_uid.insert(uid, count + len);
        state.transfers.insert(
            id,
            Transfer {
                receiver: receiver.clone(),
                uid,
                rights,
                sockets,
            },
        );
        Ok(Some(Ticket {
            registry: Arc::downgrade(self),
            id,
        }))
    }

    /// Trace queue edges from socket descriptions held outside the registry.
    /// Counts and graph both come from one snapshot. Drop removed files only
    /// after unlocking, as closing a socket relinquishes its queue tickets.
    pub(super) fn collect(&self) {
        let mut state = self.0.lock().unwrap();
        if state.sockets == 0 {
            return;
        }
        let mut internal = HashMap::new();
        let mut queued = HashMap::<_, Vec<u64>>::new();
        for (&id, transfer) in &state.transfers {
            queued
                .entry(transfer.receiver.as_ptr())
                .or_default()
                .push(id);
            for file in transfer.rights.0.iter().filter(|file| is_socket(file)) {
                *internal.entry(Arc::as_ptr(file)).or_insert(0) += 1;
            }
        }
        let mut reachable = Vec::new();
        for transfer in state.transfers.values() {
            let endpoint = transfer.receiver.as_ptr();
            let internal = internal.get(&endpoint).copied().unwrap_or(0);
            if transfer.receiver.strong_count() > internal
                && let Some(ids) = queued.remove(&endpoint)
            {
                reachable.extend(ids);
            }
        }
        while let Some(id) = reachable.pop() {
            let transfer = &state.transfers[&id];
            for file in transfer.rights.0.iter().filter(|file| is_socket(file)) {
                if let Some(ids) = queued.remove(&Arc::as_ptr(file)) {
                    reachable.extend(ids);
                }
            }
        }
        let discarded: Vec<_> = queued
            .into_values()
            .flatten()
            .filter_map(|id| state.remove(id))
            .collect();
        drop(state);
        drop(discarded);
    }
}

fn is_socket(file: &OpenFile) -> bool {
    matches!(file.object, FileObject::GuestSocket(_))
}

#[derive(Debug)]
pub(super) struct Ticket {
    registry: Weak<Registry>,
    id: u64,
}

impl Ticket {
    pub(super) fn peek(&self) -> Rights {
        self.registry
            .upgrade()
            .and_then(|registry| {
                registry
                    .0
                    .lock()
                    .unwrap()
                    .transfers
                    .get(&self.id)
                    .map(|value| value.rights.clone())
            })
            .unwrap_or_default()
    }

    pub(super) fn take(self) -> Rights {
        self.remove()
            .map_or_else(Rights::default, |value| value.rights)
    }

    fn remove(&self) -> Option<Transfer> {
        let registry = self.registry.upgrade()?;
        registry.0.lock().unwrap().remove(self.id)
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        drop(self.remove());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user::linux::fs::fd::{FdTable, SocketKind, SocketSender};

    fn socket(file: &OpenFile) -> &crate::user::linux::fs::fd::GuestSocket {
        match &file.object {
            FileObject::GuestSocket(socket) => socket,
            _ => panic!("expected a Unix socket"),
        }
    }

    #[test]
    fn unreachable_cycle_closes_its_pipe_but_live_endpoint_keeps_it_open() {
        let mut fds = FdTable::new();
        let [a_send, a_recv] = fds
            .guest_socket_pair(0, SocketKind::Datagram, (1, 0, 0))
            .unwrap();
        let [b_send, b_recv] = fds
            .guest_socket_pair(0, SocketKind::Datagram, (1, 0, 0))
            .unwrap();
        let (reader, writer) = fds.open_pipe(0, 0, (0, 0)).unwrap();
        let writer_is_alive = Arc::downgrade(&writer);
        let b_is_alive = Arc::downgrade(&b_recv);
        let a_is_alive = Arc::downgrade(&a_recv);
        let a_fd = fds.install(a_recv.clone(), false, NOFILE_HARD).unwrap();
        // B is reachable only by reading A. A in turn is queued on B.
        socket(&b_send)
            .send_packet(
                vec![2],
                &SocketSender {
                    rights: Rights(vec![a_recv]),
                    inflight_limit: NOFILE_HARD,
                    ..SocketSender::default()
                },
            )
            .unwrap();
        socket(&a_send)
            .send_packet(
                vec![1],
                &SocketSender {
                    rights: Rights(vec![b_recv, writer]),
                    inflight_limit: NOFILE_HARD,
                    ..SocketSender::default()
                },
            )
            .unwrap();
        fds.collect_rights();
        assert!(writer_is_alive.upgrade().is_some());
        assert!(b_is_alive.upgrade().is_some());
        drop(fds.close(a_fd).unwrap());
        fds.collect_rights();
        assert!(a_is_alive.upgrade().is_none());
        assert!(b_is_alive.upgrade().is_none());
        assert!(writer_is_alive.upgrade().is_none());
        assert_eq!(reader.read(&mut [0]).unwrap(), 0);
    }
}
