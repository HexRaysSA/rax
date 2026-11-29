//! BSD socket operations over private unnamed stream endpoints.

use std::sync::{Arc, Mutex};

use crate::user::darwin::abi::Errno;
use crate::user::darwin::arch::{Rv, SysResult};
use crate::user::darwin::fd::{EmbeddedFile, FileKind, OpenFile, pipe::LocalStream};
use crate::user::darwin::io::O_RDWR;
use crate::user::darwin::syscall::Ctx;

const AF_UNIX: i32 = 1;
const SOCK_STREAM: i32 = 1;
const SOCK_DGRAM: i32 = 2;

/// `socketpair(AF_UNIX, SOCK_STREAM, 0, sv)` with no host descriptor.
pub(super) fn pair(ctx: &mut Ctx<'_>, family: i32, kind: i32, protocol: i32, sv: u64) -> SysResult {
    if family != AF_UNIX || kind == SOCK_DGRAM {
        return Err(Errno::EPERM);
    }
    if kind != SOCK_STREAM || protocol != 0 {
        return Err(Errno::EPROTONOSUPPORT);
    }

    let (left, right) = LocalStream::pair(ctx.proc.creds.0, ctx.proc.creds.2);
    let install = |ctx: &mut Ctx<'_>, stream| {
        let file = OpenFile {
            kind: FileKind::Embedded(EmbeddedFile::LocalStream(stream)),
            path: None,
            flags: Mutex::new(O_RDWR),
        };
        ctx.proc
            .fds
            .install(Arc::new(file), false, 0, ctx.proc.rlimits[8].0)
    };
    let left = install(ctx, left)?;
    let right = match install(ctx, right) {
        Ok(fd) => fd,
        Err(error) => {
            let _ = ctx.proc.fds.remove(left);
            return Err(error);
        }
    };
    let mut result = [0; 8];
    result[..4].copy_from_slice(&left.to_le_bytes());
    result[4..].copy_from_slice(&right.to_le_bytes());
    if let Err(error) = ctx.write(sv, &result) {
        let _ = ctx.proc.fds.remove(left);
        let _ = ctx.proc.fds.remove(right);
        return Err(error);
    }
    Ok(Rv::one(0))
}

pub(super) fn shutdown(ctx: &mut Ctx<'_>, fd: i32, how: i32) -> SysResult {
    let file = ctx.proc.fds.file(fd)?;
    let FileKind::Embedded(EmbeddedFile::LocalStream(stream)) = &file.kind else {
        return Err(Errno::ENOTSOCK);
    };
    stream.shutdown(how)?;
    Ok(Rv::one(0))
}
