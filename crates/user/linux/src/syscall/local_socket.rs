//! Socket system calls for private Unix endpoints.

use std::sync::Arc;

use super::super::abi::Sysno;
use super::super::abi::errno::Errno;
use super::super::abi::errno_table::*;
use super::super::abi::open::O_NONBLOCK;
use super::super::filesystem::Vfs;
use super::super::filesystem::fd::{
    FileObject, GuestSocket, LocalName, OpenFile, Rights, SOCKET_BUFFER_SIZE,
    SOCKET_MAX_PACKET_SIZE, SocketKind, SocketSender, SocketWait, UNIX_FAMILY,
};
use super::super::signal::deliver::restart::ERESTARTSYS;
use super::super::socket_control::{
    self, Credentials, MAX_FDS, Out, SCM_CREDENTIALS, SCM_RIGHTS, SOL_SOCKET,
};
use super::iov::import_iovec;
use super::{Ctx, Resume, SysResult, Wait, io, msghdr, path};

const AF_UNIX: i32 = 1;
const SOCKADDR_UN_SIZE: usize = 110;
const SOCK_NONBLOCK: i32 = 0x800;
const SOCK_CLOEXEC: i32 = 0x80000;
const MSG_PEEK: u32 = 2;
const MSG_CTRUNC: u32 = 8;
const MSG_TRUNC: u32 = 0x20;
const MSG_DONTWAIT: u32 = 0x40;
const MSG_EOR: u32 = 0x80;
const MSG_WAITALL: u32 = 0x100;
const MSG_NOSIGNAL: u32 = 0x4000;
const MSG_CMSG_CLOEXEC: u32 = 0x4000_0000;
const SO_PASSCRED: i32 = 16;
/// Bound the per-call allocation for the imported control buffer.
const OPTMEM_MAX: u64 = 128 * 1024;

/// Dispatch only the operations admitted for closed guests. The host
/// networking handlers cannot be reached through these entry points.
pub(super) fn call(c: &mut Ctx<'_>, number: Sysno, a: [u64; 6]) -> Option<SysResult> {
    use Sysno as S;
    let fd = a[0] as i32;
    Some(match number {
        S::Socket => create(c, fd, a[1] as i32, a[2] as i32),
        S::Bind | S::Connect => address_endpoint(c, fd, a[1], a[2] as i32, number),
        S::Socketpair => pair(c, fd, a[1] as i32, a[2] as i32, a[3]),
        S::Shutdown => shutdown(c, fd, a[1] as i32),
        S::Getsockname | S::Getpeername => name(c, fd, a[1], a[2], number == S::Getpeername),
        S::Getsockopt => get_option(c, fd, a[1] as i32, a[2] as i32, a[3], a[4]),
        S::Setsockopt => set_option(c, fd, a[1] as i32, a[2] as i32, a[3], a[4] as i32),
        S::Sendto => send(c, fd, a),
        S::Recvfrom => recv(c, fd, a),
        S::Sendmsg => sendmsg(c, fd, a[1], a[2] as u32),
        S::Recvmsg => recvmsg(c, fd, a[1], a[2] as u32),
        _ => return None,
    })
}

fn socket_parameters(
    domain: i32,
    kind: i32,
    protocol: i32,
) -> Result<(SocketKind, u32, bool), Errno> {
    if kind & !(0xf | SOCK_NONBLOCK | SOCK_CLOEXEC) != 0 {
        return Err(Errno(EINVAL));
    }
    if domain != AF_UNIX {
        return Err(Errno(EPERM));
    }
    let socket_kind = match kind & 0xf {
        1 => SocketKind::Stream,
        2 | 3 => SocketKind::Datagram,
        5 => SocketKind::Seqpacket,
        _ => return Err(Errno(ESOCKTNOSUPPORT)),
    };
    if protocol != 0 && protocol != AF_UNIX {
        return Err(Errno(EPROTONOSUPPORT));
    }
    let nonblock = if kind & SOCK_NONBLOCK != 0 {
        O_NONBLOCK
    } else {
        0
    };
    Ok((socket_kind, nonblock, kind & SOCK_CLOEXEC != 0))
}

fn create(c: &mut Ctx<'_>, domain: i32, kind: i32, protocol: i32) -> SysResult {
    let (socket_kind, flags, cloexec) = socket_parameters(domain, kind, protocol)?;
    if socket_kind != SocketKind::Datagram {
        return Err(Errno(EPERM));
    }
    let limit = io::nofile(c);
    let fd = c.p.fds.free_fds(1, limit)?[0];
    let file = c.p.fds.guest_datagram(flags)?;
    c.p.fds.install_at(fd, file, cloexec, limit)?;
    Ok(fd as u64)
}

fn address_endpoint(c: &Ctx<'_>, fd: i32, address: u64, len: i32, number: Sysno) -> SysResult {
    let file = socket(c, fd)?;
    let FileObject::GuestSocket(end) = &file.object else {
        unreachable!()
    };
    if end.kind() != SocketKind::Datagram {
        return Err(Errno(EPERM));
    }
    if !(2..=128).contains(&len) {
        return Err(Errno(EINVAL));
    }
    let address = c.read_mem(address, len as usize)?;
    if number == Sysno::Bind {
        if address == UNIX_FAMILY {
            end.bind_abstract(None)?;
        } else {
            match unix_address(address)? {
                UnixAddress::Abstract(name) => end.bind_abstract(Some(name))?,
                UnixAddress::Pathname(name) => {
                    let path = socket_path(&name)?;
                    end.bind_pathname(name, || create_socket_inode(c, &path))?;
                }
            }
        }
    } else if address[..2] == [0, 0] {
        end.disconnect_datagram();
    } else {
        let address = unix_address(address)?;
        end.connect_datagram(|| resolve_address(c, end, address))?;
    }
    Ok(0)
}

enum UnixAddress {
    Abstract(LocalName),
    Pathname(LocalName),
}

fn unix_address(mut address: Vec<u8>) -> Result<UnixAddress, Errno> {
    if !(3..=SOCKADDR_UN_SIZE).contains(&address.len()) || address[..2] != UNIX_FAMILY {
        return Err(Errno(EINVAL));
    }
    if address[2] == 0 {
        return Ok(UnixAddress::Abstract(address.into()));
    }
    let path = &address[2..];
    let len = path
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(path.len());
    address.truncate(len + 2);
    // Linux appends a NUL even when a 108-byte pathname fills sun_path.
    address.push(0);
    Ok(UnixAddress::Pathname(address.into()))
}

fn socket_path(name: &LocalName) -> Result<String, Errno> {
    Vfs::path_str(&name[2..name.len() - 1])
}

fn create_socket_inode(
    c: &Ctx<'_>,
    path: &str,
) -> Result<Arc<rax_user_core::supplied_fs::WorkspaceSocket>, Errno> {
    let files = c.p.vfs.supplied().ok_or(Errno(EROFS))?;
    let absolute = path::supplied_path_str(c, path::AT_FDCWD, path)?;
    let mode = 0o777 & !c.p.file_creation_mask();
    let ids = (c.p.creds.1, c.p.creds.3);
    files
        .create_workspace_socket(&absolute, mode, ids, &c.p.groups)
        .map_err(|error| {
            let errno = Errno::from(error);
            if errno == Errno(EEXIST) {
                Errno(EADDRINUSE)
            } else {
                errno
            }
        })
}

fn resolve_address(
    c: &Ctx<'_>,
    end: &GuestSocket,
    address: UnixAddress,
) -> Result<Arc<OpenFile>, Errno> {
    match address {
        UnixAddress::Abstract(name) => end.abstract_datagram(name),
        UnixAddress::Pathname(name) => {
            if c.p.vfs.supplied().is_none() {
                return Err(Errno(ENOENT));
            }
            let path = socket_path(&name)?;
            let path::Target::Supplied(entry, _) =
                path::resolve_str(c, path::AT_FDCWD, &path, true)?
            else {
                return Err(Errno(ECONNREFUSED));
            };
            path::supplied_entry_access(c, &entry, 2, (c.p.creds.1, c.p.creds.3))?;
            let inode = entry.workspace_socket().ok_or(Errno(ECONNREFUSED))?;
            end.pathname_socket(inode)
        }
    }
}

fn pair(c: &mut Ctx<'_>, domain: i32, kind: i32, protocol: i32, sv: u64) -> SysResult {
    let (socket_kind, nonblock, cloexec) = socket_parameters(domain, kind, protocol)?;
    let creds = (c.p.pid, c.p.creds.1, c.p.creds.3);
    let limit = io::nofile(c);
    let descriptors = c.p.fds.free_fds(2, limit)?;
    let sockets = c.p.fds.guest_socket_pair(nonblock, socket_kind, creds)?;
    c.write_u32(sv, descriptors[0] as u32)?;
    c.write_u32(sv + 4, descriptors[1] as u32)?;
    for (fd, socket) in descriptors.into_iter().zip(sockets) {
        c.p.fds.install_at(fd, socket, cloexec, limit)?;
    }
    Ok(0)
}

fn socket(c: &Ctx<'_>, fd: i32) -> Result<Arc<OpenFile>, Errno> {
    let file = c.p.fds.file(fd)?;
    if matches!(file.object, FileObject::GuestSocket(_)) {
        Ok(file)
    } else {
        Err(Errno(ENOTSOCK))
    }
}

fn shutdown(c: &Ctx<'_>, fd: i32, how: i32) -> SysResult {
    let file = socket(c, fd)?;
    if !(0..=2).contains(&how) {
        return Err(Errno(EINVAL));
    }
    let FileObject::GuestSocket(end) = &file.object else {
        unreachable!()
    };
    end.shutdown(how)?;
    Ok(0)
}

fn name(c: &Ctx<'_>, fd: i32, address: u64, size: u64, peer: bool) -> SysResult {
    let file = socket(c, fd)?;
    let FileObject::GuestSocket(end) = &file.object else {
        unreachable!()
    };
    let name = end.name(peer)?;
    let address_bytes = name.as_deref().unwrap_or(&UNIX_FAMILY);
    super::write_socket_addr(c, address_bytes, address, size)?;
    Ok(0)
}

fn get_option(c: &Ctx<'_>, fd: i32, level: i32, option: i32, val: u64, size: u64) -> SysResult {
    let file = socket(c, fd)?;
    let FileObject::GuestSocket(end) = &file.object else {
        unreachable!()
    };
    if level != SOL_SOCKET {
        return Err(Errno(ENOPROTOOPT));
    }
    let len = c.read_u32(size)? as i32;
    if len < 0 {
        return Err(Errno(EINVAL));
    }
    let mut data = [0; 12];
    let len = match option {
        // SO_PEERCRED: the credentials captured when the pair was created.
        17 => {
            let (pid, uid, gid) = end.peer_credentials();
            data[..4].copy_from_slice(&pid.to_le_bytes());
            data[4..8].copy_from_slice(&uid.to_le_bytes());
            data[8..].copy_from_slice(&gid.to_le_bytes());
            len.min(12)
        }
        _ => {
            let value = match option {
                3 => end.kind() as i32,             // SO_TYPE
                4 => end.error(),                   // SO_ERROR
                7 | 8 => SOCKET_BUFFER_SIZE as i32, // SO_SNDBUF, SO_RCVBUF
                SO_PASSCRED => i32::from(end.passcred()),
                38 => 0,       // SO_PROTOCOL
                39 => AF_UNIX, // SO_DOMAIN
                _ => return Err(Errno(ENOPROTOOPT)),
            };
            data[..4].copy_from_slice(&value.to_le_bytes());
            len.min(4)
        }
    } as usize;
    c.write_mem(val, &data[..len])?;
    c.write_u32(size, len as u32)?;
    Ok(0)
}

fn set_option(c: &Ctx<'_>, fd: i32, level: i32, option: i32, val: u64, len: i32) -> SysResult {
    let file = socket(c, fd)?;
    let FileObject::GuestSocket(end) = &file.object else {
        unreachable!()
    };
    if level != SOL_SOCKET || option != SO_PASSCRED {
        return Err(Errno(ENOPROTOOPT));
    }
    if len < 4 {
        return Err(Errno(EINVAL));
    }
    end.set_passcred(c.read_u32(val)? != 0);
    Ok(0)
}

pub(super) fn sender(c: &Ctx<'_>, explicit: Option<Credentials>) -> SocketSender {
    SocketSender {
        implicit: Some(Credentials {
            pid: c.p.pid,
            uid: c.p.creds.0,
            gid: c.p.creds.2,
        }),
        explicit,
        uid: c.p.creds.0,
        inflight_limit: if c.p.creds.1 == 0 {
            u64::MAX
        } else {
            io::nofile(c)
        },
        rights: Rights::default(),
    }
}

fn send(c: &mut Ctx<'_>, fd: i32, a: [u64; 6]) -> SysResult {
    let file = socket(c, fd)?;
    let FileObject::GuestSocket(end) = &file.object else {
        unreachable!()
    };
    let flags = a[3] as u32;
    let allowed = MSG_DONTWAIT
        | MSG_NOSIGNAL
        | if end.kind() == SocketKind::Stream {
            0
        } else {
            MSG_EOR
        };
    let destination = if a[4] != 0 && a[5] as i32 != 0 {
        let len = a[5] as i32;
        if !(0..=128).contains(&len) {
            return Err(Errno(EINVAL));
        }
        match end.kind() {
            SocketKind::Stream => return Err(Errno(EISCONN)),
            SocketKind::Datagram => Some(unix_address(c.read_mem(a[4], len as usize)?)?),
            SocketKind::Seqpacket => {
                c.read_mem(a[4], len as usize)?;
                None
            }
        }
    } else {
        None
    };
    if flags & !allowed != 0 {
        return Err(Errno(EOPNOTSUPP));
    }
    c.nowait |= flags & MSG_DONTWAIT != 0;
    c.nosignal |= flags & MSG_NOSIGNAL != 0;
    if end.kind() != SocketKind::Stream {
        return send_packet_from(
            c,
            &file,
            end,
            &[(a[1], a[2].min(io::MAX_RW_COUNT))],
            sender(c, None),
            destination,
        );
    }
    let n = if a[2] == 0 {
        file.write(&[]).map(|n| n as u64)
    } else {
        io::write_from(c, &file, a[1], a[2], None)
    };
    if n == Err(Errno(EPIPE)) {
        c.send_sigpipe();
    }
    n
}

fn recv(c: &mut Ctx<'_>, fd: i32, a: [u64; 6]) -> SysResult {
    let file = socket(c, fd)?;
    let FileObject::GuestSocket(end) = &file.object else {
        unreachable!()
    };
    let flags = a[3] as u32;
    let allowed = MSG_DONTWAIT
        | MSG_PEEK
        | if end.kind() == SocketKind::Stream {
            0
        } else {
            MSG_TRUNC
        };
    if flags & !allowed != 0 {
        return Err(Errno(EOPNOTSUPP));
    }
    if end.kind() != SocketKind::Stream {
        c.nowait |= flags & MSG_DONTWAIT != 0;
        let packet = receive_packet(c, &file, end, &[(a[1], a[2].min(io::MAX_RW_COUNT))], flags)?;
        if a[4] != 0 {
            let address = packet.name.as_deref().unwrap_or(&[]);
            super::write_socket_addr(c, address, a[4], a[5])?;
        }
        return Ok(packet.len);
    }
    let count = a[2].min(SOCKET_BUFFER_SIZE as u64);
    let size = io::writable_prefix(c, a[1], count);
    if count > 0 && size == 0 {
        return Err(Errno(EFAULT));
    }
    let mut data = vec![0; size as usize];
    let len = match end.read(&mut data, flags & MSG_PEEK != 0) {
        Err(Errno(EAGAIN)) if io::may_block(&file) && flags & MSG_DONTWAIT == 0 => {
            return Err(io::wait_ready(c, &file, false, Resume::Retry));
        }
        result => result?,
    };
    c.write_mem(a[1], &data[..len])?;
    if a[4] != 0 {
        super::write_socket_addr(c, &[], a[4], a[5])?;
    }
    Ok(len as u64)
}

/// Vectored and scalar I/O share the same single-message transfer.
pub(super) fn packet_endpoint(file: &OpenFile) -> Option<&GuestSocket> {
    match &file.object {
        FileObject::GuestSocket(end) if end.kind() != SocketKind::Stream => Some(end),
        _ => None,
    }
}

pub(super) fn send_packet(
    c: &mut Ctx<'_>,
    file: &OpenFile,
    end: &GuestSocket,
    vecs: &[(u64, u64)],
) -> SysResult {
    send_packet_from(c, file, end, vecs, sender(c, None), None)
}

fn send_packet_from(
    c: &mut Ctx<'_>,
    file: &OpenFile,
    end: &GuestSocket,
    vecs: &[(u64, u64)],
    source: SocketSender,
    destination: Option<UnixAddress>,
) -> SysResult {
    // Linux's Unix packet send path returns EPIPE without raising SIGPIPE.
    c.sigpipe_decided = true;
    let len: u64 = vecs.iter().map(|&(_, len)| len).sum();
    if len > SOCKET_MAX_PACKET_SIZE as u64 {
        return Err(Errno(EMSGSIZE));
    }
    let mut packet = Vec::with_capacity(len as usize);
    for &(base, len) in vecs {
        if len != 0 {
            packet.extend_from_slice(&c.read_mem(base, len as usize)?);
        }
    }
    let (result, wait) = if end.kind() == SocketKind::Datagram {
        let context = &*c;
        let destination = end.datagram_destination(
            destination.map(|address| move || resolve_address(context, end, address)),
        )?;
        let wait = GuestSocket::datagram_wait(&destination);
        (end.send_datagram(packet, &source, &destination), wait)
    } else {
        let (_, wait) = end.poll();
        (end.send_packet(packet, &source), wait)
    };
    match result {
        Err(Errno(EAGAIN)) if io::may_block(file) && !c.nowait => {
            let resume = Resume::LocalSocketWrite {
                done: 0,
                credentials: source.explicit,
                rights: source.rights,
            };
            Err(wait_socket(c, wait, resume))
        }
        result => result.map(|n| n as u64),
    }
}

pub(super) struct PacketResult {
    pub(super) len: u64,
    flags: u32,
    credentials: Option<Credentials>,
    name: Option<LocalName>,
    rights: Rights,
}

pub(super) fn receive_packet(
    c: &mut Ctx<'_>,
    file: &OpenFile,
    end: &GuestSocket,
    vecs: &[(u64, u64)],
    flags: u32,
) -> Result<PacketResult, Errno> {
    let limit = vecs
        .iter()
        .map(|&(_, len)| len)
        .sum::<u64>()
        .min(io::MAX_RW_COUNT);
    let blocking = io::may_block(file) && !c.nowait;
    let (_, wait) = end.poll();
    let packet = match end.receive_packet(limit as usize, flags & MSG_PEEK != 0, blocking) {
        Err(Errno(EAGAIN)) if blocking => return Err(wait_socket(c, wait, Resume::Retry)),
        result => result?,
    };
    let copied = io::scatter(c, vecs, &packet.bytes)?;
    if copied != packet.bytes.len() as u64 {
        return Err(Errno(EFAULT));
    }
    let len = if flags & MSG_TRUNC != 0 {
        packet.full as u64
    } else {
        copied
    };
    let flags = if packet.full > packet.bytes.len() {
        MSG_TRUNC
    } else {
        0
    };
    Ok(PacketResult {
        len,
        flags,
        credentials: packet.credentials,
        name: packet.name,
        rights: packet.rights,
    })
}

fn wait_socket(c: &mut Ctx<'_>, socket: SocketWait, resume: Resume) -> Errno {
    if c.signal_pending() {
        return Errno(ERESTARTSYS);
    }
    // Capture the generation before attempting I/O. A peer action between
    // the attempt and scheduler registration must also wake this syscall.
    let mut wait = Wait::event();
    wait.sockets.push(socket);
    c.block(wait, resume)
}

fn send_control(c: &Ctx<'_>, msg: &msghdr::MsgHdr) -> Result<SocketSender, Errno> {
    let mut source = sender(c, None);
    if msg.controllen == 0 {
        return Ok(source);
    }
    if msg.controllen > OPTMEM_MAX {
        return Err(Errno(ENOBUFS));
    }
    let mut data = c.read_mem(msg.control, msg.controllen as usize)?;
    if c.compat {
        data = socket_control::from_compat(&data)?;
    }
    for message in socket_control::split(&data)? {
        if message.level != SOL_SOCKET {
            continue;
        }
        match message.kind {
            SCM_RIGHTS => {
                let fds = message.data.chunks_exact(4);
                if source.rights.0.len() + fds.len() > MAX_FDS {
                    return Err(Errno(EINVAL));
                }
                for fd in fds {
                    let fd = i32::from_le_bytes(fd.try_into().unwrap());
                    source.rights.0.push(c.p.fds.file(fd)?);
                }
            }
            SCM_CREDENTIALS => {
                let creds = Credentials::from_wire(&message.data)?;
                let (uid, euid, gid, egid) = c.p.creds;
                // The personality models privilege with effective UID zero,
                // and has no distinct saved IDs.
                if euid != 0
                    && (creds.pid != c.p.pid
                        || (creds.uid != uid && creds.uid != euid)
                        || (creds.gid != gid && creds.gid != egid))
                {
                    return Err(Errno(EPERM));
                }
                if creds.pid != c.p.pid && c.p.children.guest_task(creds.pid).is_none() {
                    return Err(Errno(ESRCH));
                }
                source.explicit = Some(creds);
            }
            _ => return Err(Errno(EINVAL)),
        }
    }
    Ok(source)
}

fn receive_control(
    c: &mut Ctx<'_>,
    msg: &msghdr::MsgHdr,
    credentials: Option<Credentials>,
    rights: Rights,
    close_on_exec: bool,
) -> (u64, u32) {
    let room = if msg.control == 0 {
        0
    } else {
        // One credential message and one rights message, including padding.
        msg.controllen.min((32 + 16 + 4 * MAX_FDS + 8) as u64) as usize
    };
    let make_out = if c.compat { Out::compat } else { Out::new };
    let header = if c.compat {
        socket_control::COMPAT_HDR
    } else {
        socket_control::HDR
    };
    let mut used = 0;
    let mut truncated = false;
    if let Some(credentials) = credentials {
        let mut out = make_out(room);
        let payload = credentials.to_wire();
        out.put(SOL_SOCKET, SCM_CREDENTIALS, &payload);
        truncated = out.truncated;
        // Linux leaves alignment padding intact. A control write fault
        // leaves the current offset unchanged, including on the payload path.
        let written = out.bytes.len().min(header + payload.len());
        if written != 0 && c.write_mem(msg.control, &out.bytes[..written]).is_ok() {
            used = out.bytes.len();
        }
    }
    if !rights.0.is_empty() {
        let mut out = make_out(room - used);
        let limit = io::nofile(c);
        let offered = rights.0.len();
        let mut delivered = 0;
        for file in rights.0.into_iter().take(out.max_fds()) {
            let Ok(indices) = c.p.fds.free_fds(1, limit) else {
                break;
            };
            let fd = indices[0];
            let Some(at) = msg
                .control
                .checked_add((used + header + 4 * delivered) as u64)
            else {
                break;
            };
            if c.write_u32(at, fd as u32).is_err() {
                break;
            }
            // Publish the slot only after its number was copied. The guest
            // scheduler does not interleave syscalls within this iteration.
            c.p.fds.install_at(fd, file, close_on_exec, limit).unwrap();
            delivered += 1;
        }
        truncated |= delivered < offered;
        if delivered != 0 {
            out.put(SOL_SOCKET, SCM_RIGHTS, &vec![0; 4 * delivered]);
            // The numbers are already in guest memory. Write only the
            // header, so the guest's alignment padding is left untouched.
            if let Some(at) = msg.control.checked_add(used as u64)
                && c.write_mem(at, &out.bytes[..header]).is_ok()
            {
                used += out.bytes.len();
            }
        }
    }
    (used as u64, if truncated { MSG_CTRUNC } else { 0 })
}

fn sendmsg(c: &mut Ctx<'_>, fd: i32, at: u64, flags: u32) -> SysResult {
    let file = socket(c, fd)?;
    let FileObject::GuestSocket(end) = &file.object else {
        unreachable!()
    };
    let msg = msghdr::read_msghdr(c, at)?;
    let name = msghdr::msg_name(c, &msg)?;
    let mut vecs = import_iovec(c, msg.iov, msg.iovlen)?;
    let (done, source) = match c.resume.take() {
        Some(Resume::LocalSocketWrite {
            done,
            credentials,
            rights,
        }) => (
            done,
            SocketSender {
                rights,
                ..sender(c, credentials)
            },
        ),
        _ => (0, send_control(c, &msg)?),
    };
    let destination = match (end.kind(), name) {
        (SocketKind::Stream, Some(_)) => return Err(Errno(EISCONN)),
        (SocketKind::Datagram, Some(address)) => Some(unix_address(address)?),
        _ => None,
    };
    if flags & !(MSG_DONTWAIT | MSG_NOSIGNAL | MSG_EOR) != 0 {
        return Err(Errno(EOPNOTSUPP));
    }
    c.nowait |= flags & MSG_DONTWAIT != 0;
    c.nosignal |= flags & MSG_NOSIGNAL != 0;
    if end.kind() != SocketKind::Stream {
        return send_packet_from(c, &file, end, &vecs, source, destination);
    }
    let result = send_stream(c, &file, end, &mut vecs, done, source);
    if result == Err(Errno(EPIPE)) {
        c.send_sigpipe();
    }
    result
}

fn recvmsg(c: &mut Ctx<'_>, fd: i32, at: u64, flags: u32) -> SysResult {
    let file = socket(c, fd)?;
    let FileObject::GuestSocket(end) = &file.object else {
        unreachable!()
    };
    let msg = msghdr::read_msghdr(c, at)?;
    let mut vecs = import_iovec(c, msg.iov, msg.iovlen)?;
    if flags & !(MSG_DONTWAIT | MSG_PEEK | MSG_TRUNC | MSG_WAITALL | MSG_CMSG_CLOEXEC) != 0 {
        return Err(Errno(EOPNOTSUPP));
    }
    c.nowait |= flags & MSG_DONTWAIT != 0;
    let packet = if end.kind() == SocketKind::Stream {
        let (len, credentials, rights) = receive_stream(c, &file, end, &mut vecs, flags)?;
        PacketResult {
            len,
            flags: 0,
            credentials,
            name: None,
            rights,
        }
    } else {
        receive_packet(c, &file, end, &vecs, flags)?
    };
    let (controllen, control_flags) = receive_control(
        c,
        &msg,
        packet.credentials,
        packet.rights,
        flags & MSG_CMSG_CLOEXEC != 0,
    );
    if msg.name != 0 {
        let address = packet.name.as_deref().unwrap_or(&[]);
        super::write_socket_addr(c, address, msg.name, at + msghdr::Layout::of(c).namelen)?;
    }
    msghdr::write_result(
        c,
        at,
        packet.flags | control_flags | flags & MSG_CMSG_CLOEXEC,
        controllen,
    )?;
    Ok(packet.len)
}

/// Advance the live vectors by the bytes already transferred. Lengths
/// were validated and capped by `import_iovec` before entering the loop.
fn advance_iov(vecs: &mut [(u64, u64)], mut count: u64) -> &mut [(u64, u64)] {
    let mut complete = 0;
    for &(_, len) in vecs.iter() {
        if count < len {
            break;
        }
        count -= len;
        complete += 1;
    }
    let remaining = &mut vecs[complete..];
    if let Some((base, len)) = remaining.first_mut() {
        *base += count;
        *len -= count;
    }
    remaining
}

fn send_stream(
    c: &mut Ctx<'_>,
    file: &OpenFile,
    end: &GuestSocket,
    vecs: &mut [(u64, u64)],
    done: u64,
    mut source: SocketSender,
) -> SysResult {
    let total: u64 = vecs.iter().map(|&(_, len)| len).sum();
    if total == 0 {
        return end.write(&[]).map(|n| n as u64);
    }
    let mut done = done.min(total);
    let mut vecs = advance_iov(vecs, done);
    let blocking = io::may_block(file) && !c.nowait;
    let mut data = Vec::with_capacity(total.min(SOCKET_BUFFER_SIZE as u64) as usize);
    while done < total {
        data.clear();
        let mut room = (total - done).min(SOCKET_BUFFER_SIZE as u64);
        for &(base, len) in vecs.iter() {
            let len = len.min(room);
            let copy = io::readable_prefix(c, base, len);
            if copy > 0 {
                data.extend_from_slice(&c.read_mem(base, copy as usize)?);
            }
            room -= copy;
            if copy < len || room == 0 {
                break;
            }
        }
        if data.is_empty() {
            return if done == 0 {
                Err(Errno(EFAULT))
            } else {
                Ok(done)
            };
        }
        let (_, wait) = end.poll();
        match end.write_from(&data, &source) {
            Ok(n) => {
                source.rights.0.clear();
                done += n as u64;
                vecs = advance_iov(vecs, n as u64);
            }
            Err(Errno(EAGAIN)) if blocking => {
                if done > 0 && c.signal_pending() {
                    return Ok(done);
                }
                let resume = Resume::LocalSocketWrite {
                    done,
                    credentials: source.explicit,
                    rights: source.rights,
                };
                return Err(wait_socket(c, wait, resume));
            }
            Err(_) if done != 0 => return Ok(done),
            Err(error) => return Err(error),
        }
    }
    Ok(done)
}

fn receive_stream(
    c: &mut Ctx<'_>,
    file: &OpenFile,
    end: &GuestSocket,
    vecs: &mut [(u64, u64)],
    flags: u32,
) -> Result<(u64, Option<Credentials>, Rights), Errno> {
    let total: u64 = vecs.iter().map(|&(_, len)| len).sum();
    let (mut done, mut credentials) = match c.resume.take() {
        Some(Resume::LocalSocketRead { done, credentials }) => (done.min(total), credentials),
        _ => (0, None),
    };
    let blocking = io::may_block(file) && !c.nowait;
    let peek = flags & MSG_PEEK != 0;
    if total == 0 {
        let (_, wait) = end.poll();
        return match end.read_stream(&mut [], peek, None) {
            Err(Errno(EAGAIN)) if blocking => Err(wait_socket(c, wait, Resume::Retry)),
            result => result.map(|read| (0, read.credentials, read.rights)),
        };
    }
    let mut vecs = advance_iov(vecs, done);
    let mut rights = Rights::default();
    let wait_all = blocking && !peek && flags & MSG_WAITALL != 0;
    let mut data = vec![0; (total - done).min(SOCKET_BUFFER_SIZE as u64) as usize];
    while done < total {
        let room = io::iovec_room(c, vecs).min(data.len() as u64) as usize;
        if room == 0 {
            if done == 0 {
                return Err(Errno(EFAULT));
            }
            break;
        }
        let (_, wait) = end.poll();
        let read = match end.read_stream(&mut data[..room], peek, credentials) {
            Err(Errno(EAGAIN)) if blocking && (wait_all || done == 0) => {
                if done > 0 && c.signal_pending() {
                    break;
                }
                return Err(wait_socket(
                    c,
                    wait,
                    Resume::LocalSocketRead { done, credentials },
                ));
            }
            Err(_) if done > 0 => break,
            result => result?,
        };
        credentials = credentials.or(read.credentials);
        let copied = io::scatter(c, vecs, &data[..read.len])?;
        done += copied;
        rights = read.rights;
        if read.len == 0 || !wait_all || copied < read.len as u64 || !rights.0.is_empty() {
            break;
        }
        vecs = advance_iov(vecs, copied);
    }
    Ok((done, credentials.filter(|_| end.passcred()), rights))
}
