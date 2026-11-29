//! Socket system calls for private unnamed stream endpoints.

use std::sync::Arc;

use super::super::abi::Sysno;
use super::super::abi::errno::Errno;
use super::super::abi::errno_table::*;
use super::super::abi::open::O_NONBLOCK;
use super::super::fs::fd::{FileObject, OpenFile, SOCKET_BUFFER_SIZE};
use super::{Ctx, Resume, SysResult, io};

const AF_UNIX: i32 = 1;
const SOCK_STREAM: i32 = 1;
const SOCK_NONBLOCK: i32 = 0x800;
const SOCK_CLOEXEC: i32 = 0x80000;
const MSG_PEEK: u32 = 2;
const MSG_DONTWAIT: u32 = 0x40;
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
        S::Getsockname | S::Getpeername => name(c, fd, a[1], a[2]),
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
    let limit = io::nofile(c);
    let descriptors = c.p.fds.free_fds(2, limit)?;
    c.write_u32(sv, descriptors[0] as u32)?;
    c.write_u32(sv + 4, descriptors[1] as u32)?;
    if kind & 0xf != SOCK_STREAM {
        return Err(Errno(ESOCKTNOSUPPORT));
    }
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
    let sockets = c.p.fds.guest_socket_pair(nonblock, creds)?;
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

fn name(c: &Ctx<'_>, fd: i32, address: u64, size: u64) -> SysResult {
    socket(c, fd)?;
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
                3 => SOCK_STREAM,                   // SO_TYPE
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
    let flags = a[3] as u32;
    if a[4] != 0 && a[5] as i32 != 0 {
        return Err(Errno(EISCONN));
    }
    if flags & !(MSG_DONTWAIT | MSG_NOSIGNAL) != 0 {
        return Err(Errno(EOPNOTSUPP));
    }
    c.nowait |= flags & MSG_DONTWAIT != 0;
    c.nosignal |= flags & MSG_NOSIGNAL != 0;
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
    if flags & !(MSG_DONTWAIT | MSG_PEEK) != 0 {
        return Err(Errno(EOPNOTSUPP));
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
