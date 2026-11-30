//! Workspace notifications for installed FSEvents streams in a closed guest.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use crate::user::darwin::mach::ipc::{KObject, MACH_PORT_NULL, Port, Right, disp};
use crate::user::darwin::mach::kr::{self, KernReturn};
use crate::user::darwin::mach::msg::{Item, Message, NDR_RECORD, Sender, bits, desc};
use crate::user::darwin::process::Proc;
use crate::user::darwin::syscall::Ctx;
use crate::user::supplied_fs::{Entry, WorkspaceEntryKind};

use super::kmsg;

pub(super) const NAME: &str = "com.apple.FSEvents";
const REGISTER: i32 = 66000;
const FLUSH: i32 = 66001;
const UNREGISTER: i32 = 66006;
const EVENT: i32 = 67000;

const USE_CF_TYPES: u32 = 0x01;
const NO_DEFER: u32 = 0x02;
const WATCH_ROOT: u32 = 0x04;
const IGNORE_SELF: u32 = 0x08;
const FILE_EVENTS: u32 = 0x10;
// With WatchRoot, the installed framework registers its own vnode knotes.
const CREATE_FLAGS: u32 = USE_CF_TYPES | NO_DEFER | WATCH_ROOT | IGNORE_SELF | FILE_EVENTS;
// Daemon message 67000 encodes these flags separately from the public callback flags.
const CREATE: u32 = 0x0000_0001;
const CREATE_DIRECTORY: u32 = 0x0000_0080;
const REMOVE: u32 = 0x0000_0002;
const INODE_CHANGED: u32 = 0x0000_0004;
const RENAME: u32 = 0x0000_0008;
const MODIFY: u32 = 0x0000_0010;
const IS_HARDLINK: u32 = 0x0010_0000;
const IS_SYMLINK: u32 = 0x0040_0000;
const IS_FILE: u32 = 0x0080_0000;
const IS_DIRECTORY: u32 = 0x0100_0000;
const HISTORY_DONE: u32 = 0x0800_0000;
const SINCE_NOW: u64 = u64::MAX;
const MAX_PATHS: usize = 256;
const MAX_PATH_BYTES: usize = 256 << 10;
const MAX_STREAMS: usize = 256;
const MAX_QUEUED_EVENTS: usize = 64;
const MAX_HISTORY_EVENTS: usize = 1024;
const MAX_HISTORY_PATH_BYTES: usize = 256 << 10;

#[derive(Default)]
pub(super) struct Service {
    endpoint: Option<Arc<Port>>,
    streams: BTreeMap<u64, Stream>,
    last_event: u64,
    history: VecDeque<HistoricalEvent>,
    history_path_bytes: usize,
    discarded_through: u64,
}

struct HistoricalEvent {
    id: u64,
    path: String,
    flags: u32,
}

struct Stream {
    owner: i32,
    notify: Arc<Port>,
    paths: Vec<String>,
    flags: u32,
    last_queued: u64,
}

impl Stream {
    fn select<'a>(&self, event: Event<'a>) -> Option<Event<'a>> {
        let selected = if self.flags & FILE_EVENTS != 0 {
            event
        } else {
            let (parent, _) = event.path.rsplit_once('/').expect("absolute event path");
            Event {
                path: if parent.is_empty() { "/" } else { parent },
                flags: 0,
            }
        };
        self.paths
            .iter()
            .any(|directory| watches(directory, selected.path))
            .then_some(selected)
    }
}

#[derive(Clone, Copy)]
pub(in crate::user::darwin) struct Event<'a> {
    path: &'a str,
    flags: u32,
}

impl<'a> Event<'a> {
    fn new(path: &'a str, kind: WorkspaceEntryKind, change: u32) -> Self {
        let item = match kind {
            WorkspaceEntryKind::File | WorkspaceEntryKind::Socket => IS_FILE,
            WorkspaceEntryKind::Symlink => IS_SYMLINK,
            WorkspaceEntryKind::Directory(_) => IS_DIRECTORY,
        };
        Self {
            path,
            flags: item | change,
        }
    }

    pub(in crate::user::darwin) fn created(path: &'a str, kind: WorkspaceEntryKind) -> Self {
        let change = match kind {
            WorkspaceEntryKind::Directory(_) => CREATE_DIRECTORY,
            _ => CREATE,
        };
        Self::new(path, kind, change)
    }

    pub(in crate::user::darwin) fn removed(path: &'a str, kind: WorkspaceEntryKind) -> Self {
        Self::new(path, kind, REMOVE)
    }

    pub(in crate::user::darwin) fn renamed(path: &'a str, kind: WorkspaceEntryKind) -> Self {
        Self::new(path, kind, RENAME)
    }
}

impl Service {
    pub(super) fn endpoint(&mut self) -> Right {
        let endpoint = self
            .endpoint
            .get_or_insert_with(|| Port::new(KObject::FsEvents));
        endpoint.state.lock().unwrap().srights += 1;
        Right::Send(endpoint.clone())
    }

    pub(super) fn remove_owner(&mut self, pid: i32) -> Vec<Right> {
        self.streams
            .extract_if(.., |_, stream| stream.owner == pid)
            .map(|(_, stream)| Right::Send(stream.notify))
            .collect()
    }

    fn register(
        &mut self,
        proc: &Proc,
        message: &Message,
    ) -> Result<(Right, Vec<Message>), KernReturn> {
        let (mut stream, since) = registration(message).ok_or(kr::MIG_BAD_ARGUMENTS)?;
        if self.streams.len() == MAX_STREAMS {
            return Err(kr::KERN_RESOURCE_SHORTAGE);
        }
        if !proc.ipc.names().iter().any(|&(name, kind)| {
            kind & crate::user::darwin::mach::ipc::ptype::RECEIVE != 0
                && proc
                    .ipc
                    .lookup(name)
                    .ok()
                    .and_then(|entry| entry.port())
                    .is_some_and(|port| Arc::ptr_eq(port, &stream.notify))
        }) {
            return Err(kr::KERN_INVALID_RIGHT);
        }
        for path in &mut stream.paths {
            let (resolved, entry) = proc
                .vfs
                .lookup(path.as_bytes(), b"/")
                .map_err(|_| kr::KERN_INVALID_ARGUMENT)?;
            if !entry.is_dir() {
                return Err(kr::KERN_INVALID_ARGUMENT);
            }
            *path = resolved;
        }
        stream.owner = proc.pid;
        let replay = self.replay(&mut stream, since)?;
        {
            let mut state = stream.notify.state.lock().unwrap();
            if state.dead || state.host.is_some() {
                return Err(kr::KERN_INVALID_RIGHT);
            }
            if !replay.is_empty() && state.queue.len() + replay.len() > MAX_QUEUED_EVENTS {
                return Err(kr::KERN_RESOURCE_SHORTAGE);
            }
            state.srights += 1 + replay.len() as u32;
        }
        let port = Port::new(KObject::FsEventsStream);
        port.state.lock().unwrap().srights = 1;
        self.streams.insert(port.id, stream);
        Ok((Right::Send(port), replay))
    }

    fn replay(&self, stream: &mut Stream, since: u64) -> Result<Vec<Message>, KernReturn> {
        if since == SINCE_NOW {
            return Ok(Vec::new());
        }
        if since < self.discarded_through {
            return Err(kr::KERN_INVALID_ARGUMENT);
        }
        // The installed daemon does not apply IgnoreSelf to historical events.
        let watched: Vec<_> = self
            .history
            .iter()
            .skip_while(|event| event.id <= since)
            .filter_map(|event| {
                stream
                    .select(Event {
                        path: &event.path,
                        flags: event.flags,
                    })
                    .map(|selected| (event.id, selected))
            })
            .collect();
        let mut messages = Vec::with_capacity(2);
        if let Some(&(last, _)) = watched.last() {
            stream.last_queued = last;
            messages.push(notification(stream, &watched));
        }
        let last = watched.last().map_or(since, |(id, _)| *id);
        let done = Event {
            path: &stream.paths[0],
            flags: HISTORY_DONE,
        };
        messages.push(notification(stream, &[(last, done)]));
        Ok(messages)
    }

    fn flush(&self, port: u64, pid: i32) -> Result<u64, KernReturn> {
        self.streams
            .get(&port)
            .filter(|stream| stream.owner == pid)
            .map(|stream| stream.last_queued)
            .ok_or(kr::KERN_INVALID_RIGHT)
    }

    fn record(&mut self, id: u64, event: Event<'_>) {
        self.history_path_bytes += event.path.len();
        self.history.push_back(HistoricalEvent {
            id,
            path: event.path.to_owned(),
            flags: event.flags,
        });
        while self.history.len() > MAX_HISTORY_EVENTS
            || self.history_path_bytes > MAX_HISTORY_PATH_BYTES
        {
            let discarded = self
                .history
                .pop_front()
                .expect("history exceeds its bounds");
            self.history_path_bytes -= discarded.path.len();
            self.discarded_through = discarded.id;
        }
    }

    fn notifications(&mut self, pid: i32, events: &[Event<'_>]) -> Vec<Message> {
        let first = self.last_event.saturating_add(1);
        self.last_event = self.last_event.saturating_add(events.len() as u64);
        for (index, &event) in events.iter().enumerate() {
            self.record(first.saturating_add(index as u64), event);
        }
        self.streams
            .values_mut()
            .filter_map(|stream| {
                if stream.owner == pid && stream.flags & IGNORE_SELF != 0 {
                    return None;
                }
                let mut watched: Vec<(u64, Event<'_>)> = Vec::new();
                for (index, &event) in events.iter().enumerate() {
                    let Some(selected) = stream.select(event) else {
                        continue;
                    };
                    if stream.flags & FILE_EVENTS == 0
                        && watched
                            .iter()
                            .any(|(_, queued)| queued.path == selected.path)
                    {
                        continue;
                    }
                    watched.push((first.saturating_add(index as u64), selected));
                }
                let &(last, _) = watched.last()?;
                {
                    let mut state = stream.notify.state.lock().unwrap();
                    if state.dead || state.host.is_some() || state.queue.len() >= MAX_QUEUED_EVENTS
                    {
                        return None;
                    }
                    state.srights += 1;
                }
                stream.last_queued = last;
                Some(notification(stream, &watched))
            })
            .collect()
    }
}

fn watches(directory: &str, path: &str) -> bool {
    directory == "/"
        || directory == path
        || path
            .strip_prefix(directory)
            .is_some_and(|suffix| suffix.starts_with('/'))
}

fn registration(message: &Message) -> Option<(Stream, u64)> {
    if message.bits & bits::COMPLEX == 0
        || message.body.len() != 136
        || message.body[..4] != 5u32.to_le_bytes()
        || message.body[80..88] != NDR_RECORD
    {
        return None;
    }
    let [
        (
            4,
            Item::Port {
                right: Some(Right::Send(notify)),
                disp: disp::MOVE_SEND,
            },
        ),
        (16, Item::Ool { data: offsets, .. }),
        (32, Item::Ool { data: paths, .. }),
        (
            48,
            Item::Ool {
                data: excluded_offsets,
                ..
            },
        ),
        (
            64,
            Item::Ool {
                data: excluded_paths,
                ..
            },
        ),
    ] = message.items.as_slice()
    else {
        return None;
    };
    let word = |offset| u32::from_le_bytes(message.body[offset..offset + 4].try_into().unwrap());
    let count = word(92) as usize;
    let flags = word(124);
    let since = u64::from_le_bytes(message.body[128..136].try_into().unwrap());
    if notify.kobject != KObject::None
        || !(1..=MAX_PATHS).contains(&count)
        || offsets.len() != count * 4
        || paths.is_empty()
        || paths.len() > MAX_PATH_BYTES
        || word(100) as usize != paths.len()
        || word(96) as usize != count
        || !excluded_offsets.is_empty()
        || !excluded_paths.is_empty()
        || [88, 104, 108, 112]
            .into_iter()
            .any(|offset| word(offset) != 0)
        || flags & !CREATE_FLAGS != 0
    {
        return None;
    }
    let mut names = Vec::with_capacity(count);
    let mut consumed = 0;
    for offset in offsets.chunks_exact(4) {
        if u32::from_le_bytes(offset.try_into().unwrap()) as usize != consumed {
            return None;
        }
        let remaining = paths.get(consumed..)?;
        let end = remaining.iter().position(|&byte| byte == 0)?;
        let name = std::str::from_utf8(&remaining[..end]).ok()?;
        if !name.starts_with('/') || name.len() >= 1024 {
            return None;
        }
        names.push(name.to_owned());
        consumed += end + 1;
    }
    if consumed != paths.len() {
        return None;
    }
    Some((
        Stream {
            owner: 0,
            notify: notify.clone(),
            paths: names,
            flags,
            last_queued: 0,
        },
        since,
    ))
}

fn notification(stream: &Stream, events: &[(u64, Event<'_>)]) -> Message {
    let [mut offsets, mut flags, mut ids, mut paths] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let directory_only = stream.flags & FILE_EVENTS == 0;
    for &(id, event) in events {
        offsets.extend_from_slice(&(paths.len() as u32).to_le_bytes());
        flags.extend_from_slice(&event.flags.to_le_bytes());
        ids.extend_from_slice(&id.to_le_bytes());
        paths.extend_from_slice(event.path.as_bytes());
        if directory_only && event.path != "/" {
            paths.push(b'/');
        }
        paths.push(0);
    }
    let length = paths.len() as u32;
    let payload = [offsets, flags, ids, paths];
    let mut body = (payload.len() as u32).to_le_bytes().to_vec();
    let mut items = Vec::with_capacity(payload.len());
    for data in payload {
        let offset = body.len();
        body.resize(offset + desc::size(desc::OOL), 0);
        body[offset + 11] = desc::OOL;
        items.push((
            offset,
            Item::Ool {
                data,
                copy: desc::VIRTUAL_COPY,
                page_offset: 0,
            },
        ));
    }
    body.extend_from_slice(&NDR_RECORD);
    let count = events.len() as u32;
    for value in [count, count, count, count, length] {
        body.extend_from_slice(&value.to_le_bytes());
    }
    response(Right::Send(stream.notify.clone()), EVENT, body, items)
}

fn response(dest: Right, id: i32, body: Vec<u8>, items: Vec<(usize, Item)>) -> Message {
    let destination = if matches!(dest, Right::SendOnce(_)) {
        disp::MOVE_SEND_ONCE
    } else {
        disp::MOVE_SEND
    };
    Message {
        bits: bits::set(
            destination,
            0,
            0,
            if items.is_empty() { 0 } else { bits::COMPLEX },
        ),
        dest,
        reply: None,
        voucher: None,
        voucher_name: MACH_PORT_NULL,
        id,
        body,
        items,
        sender: Sender::KERNEL,
        aux: Vec::new(),
    }
}

enum Reply {
    Registered(Right),
    Flushed(u64),
    Unregistered,
}

pub(super) fn deliver(ctx: &mut Ctx<'_>, port: &Port, mut message: Message) {
    let proc = &mut *ctx.proc;
    if !matches!(&message.reply, Some(Right::SendOnce(reply)) if reply.kobject == KObject::None && !reply.is_dead())
    {
        kmsg::destroy(proc, message);
        return;
    }
    let dest = message.reply.take().unwrap();
    let id = message.id.wrapping_add(100);
    let mut replay = Vec::new();
    let result = match (&proc.family, &port.kobject, message.id) {
        (Some(family), KObject::FsEvents, REGISTER) => family
            .bootstrap(|namespace| namespace.fsevents.register(proc, &message))
            .map(|(right, messages)| {
                replay = messages;
                Reply::Registered(right)
            }),
        (Some(family), KObject::FsEventsStream, FLUSH) => {
            if message.bits & bits::COMPLEX != 0
                || !message.body.is_empty()
                || !message.items.is_empty()
            {
                Err(kr::MIG_BAD_ARGUMENTS)
            } else {
                family
                    .bootstrap(|namespace| namespace.fsevents.flush(port.id, proc.pid))
                    .map(Reply::Flushed)
            }
        }
        (Some(family), KObject::FsEventsStream, UNREGISTER)
            if message.body.is_empty() && message.items.is_empty() =>
        {
            let removed = family.bootstrap(|namespace| {
                let streams = &mut namespace.fsevents.streams;
                if streams
                    .get(&port.id)
                    .is_some_and(|stream| stream.owner == proc.pid)
                {
                    streams.remove(&port.id)
                } else {
                    None
                }
            });
            if let Some(stream) = removed {
                kmsg::release(proc, [Right::Send(stream.notify)]);
                Ok(Reply::Unregistered)
            } else {
                Err(kr::KERN_INVALID_RIGHT)
            }
        }
        _ => Err(kr::MIG_BAD_ID),
    };
    kmsg::destroy(proc, message);
    let (body, items) = match result {
        Ok(Reply::Registered(right)) => {
            let mut body = vec![0; 4 + desc::size(desc::PORT)];
            body[..4].copy_from_slice(&1u32.to_le_bytes());
            (
                body,
                vec![(
                    4,
                    Item::Port {
                        right: Some(right),
                        disp: disp::MOVE_SEND,
                    },
                )],
            )
        }
        Ok(Reply::Flushed(through)) => {
            // CoreServices uses this cursor to wait for the corresponding callback.
            let mut body = NDR_RECORD.to_vec();
            body.extend_from_slice(&kr::KERN_SUCCESS.to_le_bytes());
            body.extend_from_slice(&through.to_le_bytes());
            (body, Vec::new())
        }
        status => {
            let error = status.err().unwrap_or(kr::KERN_SUCCESS);
            let mut body = NDR_RECORD.to_vec();
            body.extend_from_slice(&error.to_le_bytes());
            (body, Vec::new())
        }
    };
    kmsg::enqueue(proc, response(dest, id, body, items));
    for notice in replay {
        kmsg::enqueue(proc, notice);
    }
}

pub(in crate::user::darwin) fn publish(proc: &mut Proc, events: &[Event<'_>]) {
    publish_from(proc, proc.pid, events);
}

fn publish_from(proc: &mut Proc, pid: i32, events: &[Event<'_>]) {
    if let Some(family) = &proc.family {
        let messages = family.bootstrap(|namespace| namespace.fsevents.notifications(pid, events));
        for message in messages {
            kmsg::enqueue(proc, message);
        }
    }
}

fn publish_content(proc: &mut Proc, pid: i32, entry: &Entry, change: u32) {
    if proc.family.is_none() {
        return;
    }
    let Some(file) = entry.workspace_file() else {
        return;
    };
    let (paths, removed) = file.notification_paths();
    let kind = if paths.len() > 1 {
        IS_FILE | IS_HARDLINK
    } else {
        IS_FILE
    };
    let change = if removed { change | REMOVE } else { change };
    let events: Vec<_> = paths
        .iter()
        .map(|path| Event {
            path,
            flags: kind | change,
        })
        .collect();
    if !events.is_empty() {
        publish_from(proc, pid, &events);
    }
}

pub(in crate::user::darwin) fn written(proc: &mut Proc, pid: i32, entry: &Entry) {
    publish_content(proc, pid, entry, MODIFY);
}

pub(in crate::user::darwin) fn unmapped(proc: &mut Proc, pid: i32, entry: &Entry) {
    if proc.family.is_none() {
        return;
    }
    if let Some((path, links)) = entry
        .workspace_file()
        .and_then(|file| file.mapping_notification_path())
    {
        let flags = IS_FILE
            | MODIFY
            | match links {
                0 => REMOVE,
                1 => 0,
                _ => IS_HARDLINK,
            };
        publish_from(proc, pid, &[Event { path: &path, flags }]);
    }
}

pub(in crate::user::darwin) fn truncated(proc: &mut Proc, entry: &Entry) {
    publish_content(proc, proc.pid, entry, INODE_CHANGED);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ool(data: &[u8]) -> Item {
        Item::Ool {
            data: data.to_vec(),
            copy: desc::VIRTUAL_COPY,
            page_offset: 0,
        }
    }

    #[test]
    fn registration_decodes_replay_cursor_and_rejects_misaligned_paths() {
        let notify = Port::new(KObject::None);
        let endpoint = Port::new(KObject::FsEvents);
        let mut body = vec![0; 136];
        body[..4].copy_from_slice(&5u32.to_le_bytes());
        body[80..88].copy_from_slice(&NDR_RECORD);
        for (offset, value) in [(92, 2u32), (96, 2), (100, 10), (124, FILE_EVENTS)] {
            body[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        body[128..136].copy_from_slice(&SINCE_NOW.to_le_bytes());
        let items = vec![
            (
                4,
                Item::Port {
                    right: Some(Right::Send(notify)),
                    disp: disp::MOVE_SEND,
                },
            ),
            (16, ool(&[0, 0, 0, 0, 5, 0, 0, 0])),
            (32, ool(b"/one\0/two\0")),
            (48, ool(&[])),
            (64, ool(&[])),
        ];
        let mut message = response(Right::Send(endpoint), REGISTER, body, items);
        let (stream, since) = registration(&message).unwrap();
        assert_eq!(stream.paths, ["/one", "/two"]);
        assert_eq!(since, SINCE_NOW);
        assert!(watches("/one", "/one/file"));
        assert!(!watches("/one", "/one-more/file"));
        message.items[1].1 = ool(&[0, 0, 0, 0, 4, 0, 0, 0]);
        assert!(registration(&message).is_none());
        message.items[1].1 = ool(&[0, 0, 0, 0, 5, 0, 0, 0]);
        message.body[128..136].copy_from_slice(&42u64.to_le_bytes());
        assert_eq!(registration(&message).unwrap().1, 42);
    }

    #[test]
    fn notifications_encode_multiple_paths_and_coalesce_coarse_events() {
        let mut service = Service::default();
        let stream = Stream {
            owner: 1000,
            notify: Port::new(KObject::None),
            paths: vec!["/one".into()],
            flags: FILE_EVENTS,
            last_queued: 0,
        };
        service.streams.insert(1, stream);
        let events = [
            Event::renamed("/one/old", WorkspaceEntryKind::File),
            Event::renamed("/one/new", WorkspaceEntryKind::File),
        ];
        let file = service.notifications(1000, &events).pop().unwrap();
        assert_eq!(file.id, EVENT);
        assert_eq!(file.body.len(), 96);
        let event_count = 4 + 4 * desc::size(desc::OOL) + NDR_RECORD.len();
        assert_eq!(file.body[event_count..event_count + 4], 2u32.to_le_bytes());
        for (offset, item) in &file.items {
            assert_eq!(file.body[offset + 11], desc::OOL);
            assert!(matches!(item, Item::Ool { .. }));
        }
        assert!(
            matches!(&file.items[0].1, Item::Ool { data, .. } if *data == [0, 0, 0, 0, 9, 0, 0, 0])
        );
        assert!(
            matches!(&file.items[1].1, Item::Ool { data, .. } if *data == [8, 0, 128, 0, 8, 0, 128, 0])
        );
        assert!(
            matches!(&file.items[3].1, Item::Ool { data, .. } if *data == b"/one/old\0/one/new\0")
        );
        service.streams.get_mut(&1).unwrap().flags = 0;
        let directory = service.notifications(1000, &events).pop().unwrap();
        assert!(matches!(&directory.items[1].1, Item::Ool { data, .. } if *data == [0; 4]));
        assert!(matches!(&directory.items[3].1, Item::Ool { data, .. } if *data == b"/one/\0"));
    }

    #[test]
    fn replay_filters_paths_after_the_cursor_and_finishes_before_live_events() {
        let mut service = Service::default();
        let mut stream = Stream {
            owner: 1000,
            notify: Port::new(KObject::None),
            paths: vec!["/one".into()],
            flags: FILE_EVENTS | IGNORE_SELF,
            last_queued: 0,
        };
        let events = [
            Event::created("/one/anchor", WorkspaceEntryKind::File),
            Event::created("/one-more/outside", WorkspaceEntryKind::File),
            Event::created("/one/restored", WorkspaceEntryKind::File),
            Event::created("/two/outside", WorkspaceEntryKind::File),
        ];
        assert!(service.notifications(stream.owner, &events).is_empty());
        assert!(service.replay(&mut stream, SINCE_NOW).unwrap().is_empty());
        let history = service.replay(&mut stream, 1).unwrap();
        let [restored, done] = history.as_slice() else {
            panic!("expected the retained event and HistoryDone");
        };
        assert!(
            matches!(&restored.items[2].1, Item::Ool { data, .. } if *data == 3u64.to_le_bytes())
        );
        assert!(
            matches!(&restored.items[3].1, Item::Ool { data, .. } if *data == b"/one/restored\0")
        );
        assert!(
            matches!(&done.items[1].1, Item::Ool { data, .. } if *data == HISTORY_DONE.to_le_bytes())
        );
        assert!(matches!(&done.items[2].1, Item::Ool { data, .. } if *data == 3u64.to_le_bytes()));
        assert!(matches!(&done.items[3].1, Item::Ool { data, .. } if *data == b"/one\0"));
        assert_eq!(stream.last_queued, 3);
        let empty = service.replay(&mut stream, 4).unwrap();
        assert_eq!(empty.len(), 1);
        assert!(
            matches!(&empty[0].items[2].1, Item::Ool { data, .. } if *data == 4u64.to_le_bytes())
        );
        service.streams.insert(1, stream);
        assert_eq!(service.flush(1, 1000), Ok(3));
        let live = Event::created("/one/live", WorkspaceEntryKind::File);
        assert!(service.notifications(1000, &[live]).is_empty());
        assert_eq!(service.flush(1, 1000), Ok(3));
        let delivered = service.notifications(2000, &[live]).pop().unwrap();
        assert!(
            matches!(&delivered.items[2].1, Item::Ool { data, .. } if *data == 6u64.to_le_bytes())
        );
        assert_eq!(service.flush(1, 1000), Ok(6));
        assert_eq!(service.flush(1, 2000), Err(kr::KERN_INVALID_RIGHT));
    }

    #[test]
    fn replay_rejects_cursors_before_evicted_history() {
        let mut service = Service::default();
        let mut stream = Stream {
            owner: 1000,
            notify: Port::new(KObject::None),
            paths: vec!["/one".into()],
            flags: FILE_EVENTS,
            last_queued: 0,
        };
        let long_path = "/one/".to_owned() + &"x".repeat(1019);
        let event = Event::created(&long_path, WorkspaceEntryKind::File);
        let entries_that_fit = MAX_HISTORY_PATH_BYTES / long_path.len();
        for _ in 0..=entries_that_fit {
            service.notifications(1000, &[event]);
        }
        assert_eq!(service.history.len(), entries_that_fit);
        assert_eq!(service.discarded_through, 1);
        assert!(matches!(
            service.replay(&mut stream, 0),
            Err(kr::KERN_INVALID_ARGUMENT)
        ));
        assert!(service.replay(&mut stream, 1).is_ok());

        let event = Event::created("/one/short", WorkspaceEntryKind::File);
        for _ in 0..=MAX_HISTORY_EVENTS {
            service.notifications(1000, &[event]);
        }
        assert_eq!(service.history.len(), MAX_HISTORY_EVENTS);
        assert_eq!(service.discarded_through, (entries_that_fit + 2) as u64);
        assert!(
            service
                .replay(&mut stream, service.discarded_through)
                .is_ok()
        );
    }
}
