//! Socket system calls for private unnamed Unix endpoints.

use std::sync::Arc;

use super::super::abi::Sysno;
use super::super::abi::errno::Errno;
use super::super::abi::errno_table::*;
use super::super::abi::open::O_NONBLOCK;
use super::super::fs::fd::{
    FileObject, GuestSocket, OpenFile, SOCKET_BUFFER_SIZE, SOCKET_MAX_PACKET_SIZE, SocketKind,
    SocketWait,
};
use super::super::signal::deliver::restart::ERESTARTSYS;
use super::{Ctx, Resume, SysResult, Wait, io};

const AF_UNIX: i32 = 1;
const SOCK_NONBLOCK: i32 = 0x800;
const SOCK_CLOEXEC: i32 = 0x80000;
const MSG_PEEK: u32 = 2;
const MSG_TRUNC: u32 = 0x20;
const MSG_DONTWAIT: u32 = 0x40;
const MSG_EOR: u32 = 0x80;
const MSG_NOSIGNAL: u32 = 0x4000;
const SOL_SOCKET: i32 = 1;

/// Dispatch only the operations admitted for closed guests. The host
/// networking handlers cannot be reached through these entry points.
pub(super) fn call(c: &mut Ctx<'_>, number: Sysno, a: [u64; 6]) -> Option<SysResult> {
    use Sysno as S;
    let fd = a[0] as i32;
    Some(match number {
        S::Socketpair => pair(c, fd, a[1] as i32, a[2] as i32, a[3]),
        S::Shutdown => shutdown(c, fd, a[1] as i32),
        S::Getsockname | S::Getpeername => name(c, fd, a[1], a[2], number == S::Getpeername),
        S::Getsockopt => get_option(c, fd, a[1] as i32, a[2] as i32, a[3], a[4]),
        S::Sendto => send(c, fd, a),
        S::Recvfrom => recv(c, fd, a),
        _ => return None,
    })
}

fn pair(c: &mut Ctx<'_>, domain: i32, kind: i32, protocol: i32, sv: u64) -> SysResult {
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
    let cloexec = kind & SOCK_CLOEXEC != 0;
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
    end.shutdown(how);
    Ok(0)
}

fn name(c: &Ctx<'_>, fd: i32, address: u64, size: u64, peer: bool) -> SysResult {
    let file = socket(c, fd)?;
    if let FileObject::GuestSocket(end) = &file.object
        && peer
        && !end.connected()
    {
        return Err(Errno(ENOTCONN));
    }
    super::write_socket_addr(c, &(AF_UNIX as u16).to_le_bytes(), address, size)?;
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
            let (pid, uid, gid) = end.credentials;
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
                38 => 0,                            // SO_PROTOCOL
                39 => AF_UNIX,                      // SO_DOMAIN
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
    if a[4] != 0 && a[5] as i32 != 0 {
        match end.kind() {
            SocketKind::Stream => return Err(Errno(EISCONN)),
            SocketKind::Datagram => return Err(Errno(EPERM)),
            SocketKind::Seqpacket => {
                let len = a[5] as i32;
                if !(0..=128).contains(&len) {
                    return Err(Errno(EINVAL));
                }
                c.read_mem(a[4], len as usize)?;
            }
        }
    }
    if flags & !allowed != 0 {
        return Err(Errno(EOPNOTSUPP));
    }
    c.nowait |= flags & MSG_DONTWAIT != 0;
    c.nosignal |= flags & MSG_NOSIGNAL != 0;
    if end.kind() != SocketKind::Stream {
        return send_packet(c, &file, end, &[(a[1], a[2].min(io::MAX_RW_COUNT))]);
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
        let n = receive_packet(c, &file, end, &[(a[1], a[2].min(io::MAX_RW_COUNT))], flags)?;
        if a[4] != 0 {
            super::write_socket_addr(c, &[], a[4], a[5])?;
        }
        return Ok(n);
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
    let (_, wait) = end.poll();
    match end.send_packet(packet) {
        Err(Errno(EAGAIN)) if io::may_block(file) && !c.nowait => Err(wait_packet(c, wait)),
        result => result.map(|n| n as u64),
    }
}

pub(super) fn receive_packet(
    c: &mut Ctx<'_>,
    file: &OpenFile,
    end: &GuestSocket,
    vecs: &[(u64, u64)],
    flags: u32,
) -> SysResult {
    let limit = vecs
        .iter()
        .map(|&(_, len)| len)
        .sum::<u64>()
        .min(io::MAX_RW_COUNT);
    let blocking = io::may_block(file) && !c.nowait;
    let (_, wait) = end.poll();
    let (data, full) = match end.receive_packet(limit as usize, flags & MSG_PEEK != 0, blocking) {
        Err(Errno(EAGAIN)) if blocking => return Err(wait_packet(c, wait)),
        result => result?,
    };
    let copied = io::scatter(c, vecs, &data)?;
    if copied != data.len() as u64 {
        return Err(Errno(EFAULT));
    }
    Ok(if flags & MSG_TRUNC != 0 {
        full as u64
    } else {
        copied
    })
}

fn wait_packet(c: &mut Ctx<'_>, socket: SocketWait) -> Errno {
    if c.signal_pending() {
        return Errno(ERESTARTSYS);
    }
    // Capture the generation before attempting I/O. A peer action between
    // the attempt and scheduler registration must also wake this syscall.
    let mut wait = Wait::event();
    wait.sockets.push(socket);
    c.block(wait, Resume::Retry)
}
