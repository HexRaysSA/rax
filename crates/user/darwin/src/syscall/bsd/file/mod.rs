//! Descriptor calls: I/O, duplication, control, status, and readiness.
//!
//! A call that would block the host (a read with no data, a write to a
//! full pipe, `select`/`poll` with nothing ready) parks the calling thread
//! on the descriptor's readiness instead, so other guest threads keep
//! running; when every thread sleeps the scheduler waits in the host's
//! `poll`. A descriptor in non-blocking mode fails with `EAGAIN` as the
//! host reports.

use crate::fd::EmbeddedFile;
use rax_core::time::{Duration, Instant};
#[cfg(unix)]
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::Arc;

use crate::abi::Errno;
use crate::arch::{Rv, SysResult};
use crate::fd::{FileKind, FileRef, OpenFile};
use crate::host;
#[cfg(unix)]
use crate::host::{check, check_size};
use crate::io::{self, O_NONBLOCK, O_STATUS_FLAGS};
use crate::signal;
use crate::syscall::{self, Ctx};
use crate::wait::{self, Wait};
use rax_user_core::supplied_fs::Kind;

mod closed_pipe;
mod embedded;
pub(super) use embedded::getattrlistbulk;
#[cfg(target_os = "linux")]
pub(super) use embedded::getattrlistbulk_host;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod fifo_io;
#[cfg(target_os = "linux")]
mod fifo_linux;
#[cfg(target_os = "macos")]
mod fifo_read;
pub(crate) mod lifetime;
mod pipe_drain;
#[cfg(unix)]
mod record_lock;

/// The largest single transfer (`read`/`write` fail larger `nbyte` with
/// `EINVAL`, as `rd_uio`/`wr_uio` do).
const IO_MAX: u64 = i32::MAX as u64;

/// Bytes moved per host call.
const CHUNK: usize = 1 << 20;

/// `UIO_MAXIOV`.
const UIO_MAXIOV: u64 = 1024;

fn host_fd(ctx: &Ctx<'_>, fd: i32) -> Result<(FileRef, i32), Errno> {
    let file = ctx.proc.fds.file(fd)?;
    let h = file.host_fd().ok_or(Errno::EBADF)?;
    Ok((file, h))
}

/// Whether the open file is a socket, whose reads and writes are
/// receives and sends (`soo_read`, `soo_write`).
fn socket(file: &FileRef) -> bool {
    #[cfg(unix)]
    {
        cfg!(target_os = "macos") && matches!(file.kind, crate::fd::FileKind::Socket(_))
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        false
    }
}

#[cfg(unix)]
fn nonblocking(h: i32) -> bool {
    // SAFETY: F_GETFL on a live descriptor takes no pointers.
    let fl = unsafe { libc::fcntl(h, libc::F_GETFL) };
    fl >= 0 && fl & libc::O_NONBLOCK != 0
}

/// Parks the thread until `h` is ready (for reading or writing) when a
/// blocking-mode call would block; `None` when the call can proceed.
#[cfg(unix)]
fn block_until_ready(ctx: &mut Ctx<'_>, h: i32, read: bool) -> Option<SysResult> {
    if wait::ready_now(&[(h, read, !read)])[0] || nonblocking(h) {
        return None;
    }
    let first = ctx.thread.resume.is_none();
    let result = syscall::sleep(ctx, Wait::fds(vec![(h, read, !read)], None));
    if first && read && ctx.thread.wait.is_some() {
        pipe_drain::parked(ctx, h);
    }
    Some(result)
}

fn named_ipc_io_error(file: &OpenFile, offset: Option<i64>, write: bool) -> Errno {
    let access = *file.flags.lock().unwrap() & io::O_ACCMODE;
    if (write && access == io::O_RDONLY) || (!write && access == io::O_WRONLY) {
        Errno::EBADF
    } else if offset.is_some() {
        Errno::ESPIPE
    } else {
        Errno::ENXIO
    }
}

/// `read(fd, cbuf, nbyte)` and `pread` (`offset` given).
pub fn read(ctx: &mut Ctx<'_>, fd: i32, buf: u64, nbyte: u64, offset: Option<i64>) -> SysResult {
    let file = lifetime::read_file(ctx, fd)?;
    if nbyte > IO_MAX {
        return Err(Errno::EINVAL);
    }
    if file.queued_end(true).is_some() {
        return closed_pipe::transfer(ctx, fd, &file, vec![(buf, nbyte)], offset, true);
    }
    if matches!(file.kind, FileKind::ClosedShm(_) | FileKind::ClosedSem(_)) {
        return Err(named_ipc_io_error(&file, offset, false));
    }
    if let FileKind::Embedded(file) = &file.kind {
        return embedded::read(ctx, file, buf, nbyte, offset);
    }

    #[cfg(unix)]
    {
        let h = file.host_fd().ok_or(Errno::EBADF)?;
        if offset.is_none() && socket(&file) {
            #[cfg(target_os = "macos")]
            return super::socket::read(ctx, fd, buf, nbyte);
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if offset.is_none() && fifo_io::eligible(ctx, fd, h) {
            return fifo_io::read(ctx, fd, &file, vec![(buf, nbyte)], false);
        }
        if offset.is_none()
            && let Some(r) = block_until_ready(ctx, h, true)
        {
            lifetime::parked_read(ctx, fd, &file, None);
            return r;
        }
        let mut done = 0u64;
        let mut chunk = vec![0u8; (nbyte as usize).min(CHUNK)];
        while done < nbyte {
            let want = ((nbyte - done) as usize).min(CHUNK);
            // SAFETY: `chunk` holds at least `want` writable bytes.
            let n = unsafe {
                match offset {
                    None => libc::read(h, chunk.as_mut_ptr().cast(), want),
                    Some(o) => libc::pread(
                        h,
                        chunk.as_mut_ptr().cast(),
                        want,
                        (o + done as i64) as libc::off_t,
                    ),
                }
            };
            if n < 0 {
                if done > 0 {
                    break;
                }
                return Err(Errno::last());
            }
            let n = n as usize;
            ctx.write(buf + done, &chunk[..n])?;
            done += n as u64;
            if n < want {
                break;
            }
        }
        Ok(Rv::one(done))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `write(fd, cbuf, nbyte)` and `pwrite` (`offset` given).
pub fn write(ctx: &mut Ctx<'_>, fd: i32, buf: u64, nbyte: u64, offset: Option<i64>) -> SysResult {
    write_with_guard(ctx, fd, buf, nbyte, offset, None)
}

pub(super) fn write_with_guard(
    ctx: &mut Ctx<'_>,
    fd: i32,
    buf: u64,
    nbyte: u64,
    offset: Option<i64>,
    guard: Option<u64>,
) -> SysResult {
    if guard.is_none() && offset == Some(-1) {
        return Err(Errno::EINVAL);
    }
    if nbyte > IO_MAX {
        return Err(Errno::EINVAL);
    }
    super::guarded::check_write(ctx, fd, guard)?;
    if offset.is_none() && nbyte <= IO_MAX && ctx.proc.fds.file(fd).is_ok_and(|f| socket(&f)) {
        #[cfg(target_os = "macos")]
        return super::socket::write(ctx, fd, buf, nbyte);
    }
    let r = write_file(ctx, fd, buf, nbyte, offset);
    sigpipe(ctx, fd, r)
}

/// `dofilewrite`'s `EPIPE` rule: a write to a broken pipe (not a socket,
/// whose layer has its own rule) sends `SIGPIPE` to the process unless the
/// descriptor has `F_SETNOSIGPIPE`.
fn sigpipe(ctx: &mut Ctx<'_>, fd: i32, r: SysResult) -> SysResult {
    #[cfg(unix)]
    if r == Err(Errno::EPIPE)
        && let Ok((_, h)) = host_fd(ctx, fd)
        && !is_socket(h)
        && !nosigpipe(h)
    {
        post_sigpipe(ctx.proc, ctx.thread);
    }
    r
}

fn post_sigpipe(proc: &mut crate::process::Proc, thread: &mut crate::process::Thread) {
    let own = signal::Origin::own(proc);
    signal::psignal(proc, Some(thread), signal::SIGPIPE, own);
}

#[cfg(unix)]
fn is_socket(h: i32) -> bool {
    // SAFETY: `st` is written by fstat on success only.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: fstat on a live descriptor with a valid stat buffer.
    unsafe { libc::fstat(h, &mut st) == 0 && st.st_mode & libc::S_IFMT == libc::S_IFSOCK }
}

/// Whether the descriptor's open file has `FG_NOSIGPIPE` (kept by the host
/// kernel on a Mac; other hosts have no such flag).
#[cfg(unix)]
fn nosigpipe(h: i32) -> bool {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: F_GETNOSIGPIPE takes no argument.
        unsafe { libc::fcntl(h, cmd::F_GETNOSIGPIPE) > 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = h;
        false
    }
}

fn write_file(ctx: &mut Ctx<'_>, fd: i32, buf: u64, nbyte: u64, offset: Option<i64>) -> SysResult {
    let file = lifetime::write_file(ctx, fd)?;
    if nbyte > IO_MAX {
        return Err(Errno::EINVAL);
    }
    if file.queued_end(false).is_some() {
        return closed_pipe::transfer(ctx, fd, &file, vec![(buf, nbyte)], offset, false);
    }
    if matches!(file.kind, FileKind::ClosedShm(_) | FileKind::ClosedSem(_)) {
        return Err(named_ipc_io_error(&file, offset, true));
    }
    if let FileKind::Embedded(file) = &file.kind {
        let result = embedded::write(ctx, file, buf, nbyte, offset)?;
        if result.0 != 0 {
            file.mark_written(ctx.proc.family.as_ref());
        }
        return Ok(result);
    }

    #[cfg(unix)]
    {
        let h = file.host_fd().ok_or(Errno::EBADF)?;
        if offset.is_none()
            && nbyte > 0
            && let Some(r) = block_until_ready(ctx, h, false)
        {
            lifetime::parked_write(ctx, fd, &file, None);
            return r;
        }
        let mut done = 0u64;
        while done < nbyte {
            let want = ((nbyte - done) as usize).min(CHUNK);
            let data = match ctx.read(buf + done, want) {
                Ok(d) => d,
                Err(e) if done == 0 => return Err(e),
                Err(_) => break,
            };
            // SAFETY: `data` holds `want` readable bytes.
            let n = unsafe {
                match offset {
                    None => libc::write(h, data.as_ptr().cast(), want),
                    Some(o) => libc::pwrite(
                        h,
                        data.as_ptr().cast(),
                        want,
                        (o + done as i64) as libc::off_t,
                    ),
                }
            };
            if n < 0 {
                if done > 0 {
                    break;
                }
                return Err(Errno::last());
            }
            done += n as u64;
            if (n as usize) < want {
                break;
            }
        }
        Ok(Rv::one(done))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// Reads a guest iovec array: `(base, len)` pairs.
fn iovecs(ctx: &Ctx<'_>, iov: u64, cnt: i32) -> Result<Vec<(u64, u64)>, Errno> {
    let out = raw_iovecs(ctx, iov, cnt)?;
    vector_length(&out)?;
    Ok(out)
}

fn raw_iovecs(ctx: &Ctx<'_>, iov: u64, cnt: i32) -> Result<Vec<(u64, u64)>, Errno> {
    if cnt < 0 || cnt as u64 > UIO_MAXIOV {
        return Err(Errno::EINVAL);
    }
    let raw = ctx.read(iov, 16 * cnt as usize)?;
    let mut out = Vec::with_capacity(cnt as usize);
    for c in raw.chunks(16) {
        let base = u64::from_le_bytes(c[..8].try_into().expect("8 bytes"));
        let len = u64::from_le_bytes(c[8..].try_into().expect("8 bytes"));
        out.push((base, len));
    }
    Ok(out)
}

fn vector_length(vectors: &[(u64, u64)]) -> Result<u64, Errno> {
    let mut total = 0u64;
    for &(_, length) in vectors {
        total = total.checked_add(length).ok_or(Errno::EINVAL)?;
        if total > IO_MAX {
            return Err(Errno::EINVAL);
        }
    }
    Ok(total)
}

/// `readv(fd, iov, cnt)` and `preadv`.
pub fn readv(ctx: &mut Ctx<'_>, fd: i32, iov: u64, cnt: i32, offset: Option<i64>) -> SysResult {
    let file = lifetime::read_file(ctx, fd)?;
    if file.queued_end(true).is_some() {
        let vectors = match ctx
            .thread
            .file_io
            .as_ref()
            .and_then(|entered| entered.vectors.as_ref())
        {
            Some(vectors) => vectors.clone(),
            None => iovecs(ctx, iov, cnt)?,
        };
        return closed_pipe::transfer(ctx, fd, &file, vectors, offset, true);
    }
    if matches!(file.kind, FileKind::ClosedShm(_) | FileKind::ClosedSem(_)) {
        iovecs(ctx, iov, cnt)?;
        return Err(named_ipc_io_error(&file, offset, false));
    }
    if let FileKind::Embedded(file) = &file.kind {
        return embedded::vector(ctx, file, &iovecs(ctx, iov, cnt)?, offset, true);
    }

    #[cfg(unix)]
    {
        let h = file.host_fd().ok_or(Errno::EBADF)?;
        let v = match ctx
            .thread
            .file_io
            .as_ref()
            .and_then(|entered| entered.vectors.as_ref())
        {
            Some(vectors) => vectors.clone(),
            None => iovecs(ctx, iov, cnt)?,
        };
        if offset.is_none() && socket(&file) {
            #[cfg(target_os = "macos")]
            return super::socket::readv(ctx, fd, v);
        }
        let total: u64 = v.iter().map(|x| x.1).sum();
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        if offset.is_none() && fifo_io::eligible(ctx, fd, h) {
            return fifo_io::read(ctx, fd, &file, v, true);
        }
        if offset.is_none()
            && let Some(r) = block_until_ready(ctx, h, true)
        {
            lifetime::parked_read(ctx, fd, &file, Some(v));
            return r;
        }
        let mut buf = vec![0u8; total as usize];
        // SAFETY: `buf` holds `total` writable bytes.
        let n = check_size(unsafe {
            match offset {
                None => libc::read(h, buf.as_mut_ptr().cast(), buf.len()),
                Some(o) => libc::pread(h, buf.as_mut_ptr().cast(), buf.len(), o as libc::off_t),
            }
        })?;
        let mut off = 0usize;
        for (base, len) in v {
            if off >= n {
                break;
            }
            let k = (len as usize).min(n - off);
            ctx.write(base, &buf[off..off + k])?;
            off += k;
        }
        Ok(Rv::one(n as u64))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `writev(fd, iov, cnt)` and `pwritev`.
pub fn writev(ctx: &mut Ctx<'_>, fd: i32, iov: u64, cnt: i32, offset: Option<i64>) -> SysResult {
    writev_with_guard(ctx, fd, iov, cnt, offset, None)
}

pub(super) fn writev_with_guard(
    ctx: &mut Ctx<'_>,
    fd: i32,
    iov: u64,
    cnt: i32,
    offset: Option<i64>,
    guard: Option<u64>,
) -> SysResult {
    if cnt <= 0 || cnt as u64 > UIO_MAXIOV || offset.is_some_and(|offset| offset < 0) {
        return Err(Errno::EINVAL);
    }
    let vectors = match ctx
        .thread
        .file_io
        .as_ref()
        .filter(|entered| entered.write && entered.fd == fd)
        .and_then(|entered| entered.vectors.as_ref())
    {
        Some(vectors) => vectors.clone(),
        None => raw_iovecs(ctx, iov, cnt)?,
    };
    super::guarded::check_write(ctx, fd, guard)?;
    vector_length(&vectors)?;
    let r = writev_file(ctx, fd, vectors, offset);
    sigpipe(ctx, fd, r)
}

fn writev_file(
    ctx: &mut Ctx<'_>,
    fd: i32,
    vectors: Vec<(u64, u64)>,
    offset: Option<i64>,
) -> SysResult {
    let file = lifetime::write_file(ctx, fd)?;
    if file.queued_end(false).is_some() {
        return closed_pipe::transfer(ctx, fd, &file, vectors, offset, false);
    }
    if matches!(file.kind, FileKind::ClosedShm(_) | FileKind::ClosedSem(_)) {
        return Err(named_ipc_io_error(&file, offset, true));
    }
    if let FileKind::Embedded(file) = &file.kind {
        let result = embedded::vector(ctx, file, &vectors, offset, false)?;
        if result.0 != 0 {
            file.mark_written(ctx.proc.family.as_ref());
        }
        return Ok(result);
    }

    #[cfg(unix)]
    {
        let h = file.host_fd().ok_or(Errno::EBADF)?;
        if offset.is_none() && socket(&file) {
            #[cfg(target_os = "macos")]
            return super::socket::writev(ctx, fd, vectors);
        }
        if offset.is_none()
            && vectors.iter().any(|&(_, length)| length != 0)
            && let Some(r) = block_until_ready(ctx, h, false)
        {
            lifetime::parked_write(ctx, fd, &file, Some(vectors));
            return r;
        }
        let mut buf = Vec::new();
        for (base, len) in vectors {
            buf.extend_from_slice(&ctx.read(base, len as usize)?);
        }
        // SAFETY: `buf` holds `buf.len()` readable bytes.
        let n = check_size(unsafe {
            match offset {
                None => libc::write(h, buf.as_ptr().cast(), buf.len()),
                Some(o) => libc::pwrite(h, buf.as_ptr().cast(), buf.len(), o as libc::off_t),
            }
        })?;
        Ok(Rv::one(n as u64))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `lseek(fd, offset, whence)`.
pub fn lseek(ctx: &mut Ctx<'_>, fd: i32, offset: i64, whence: i32) -> SysResult {
    let file = ctx.proc.fds.file(fd)?;
    if matches!(file.kind, FileKind::ClosedShm(_) | FileKind::ClosedSem(_)) {
        return Err(Errno::ESPIPE);
    }
    if let FileKind::Embedded(file) = &file.kind {
        return file.seek(offset, whence).map(Rv::one);
    }

    #[cfg(unix)]
    {
        let (_, h) = host_fd(ctx, fd)?;
        // Darwin SEEK_HOLE and SEEK_DATA are 3 and 4.
        let hw = match whence {
            0..=2 => whence,
            3 => host_seek_hole(),
            4 => host_seek_data(),
            _ => return Err(Errno::EINVAL),
        };
        // SAFETY: lseek on a live descriptor takes no pointers.
        let r = unsafe { libc::lseek(h, offset as libc::off_t, hw) };
        if r < 0 {
            return Err(Errno::last());
        }
        Ok(Rv::one(r as u64))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

#[cfg(target_os = "macos")]
fn host_seek_hole() -> i32 {
    3
}
#[cfg(target_os = "macos")]
fn host_seek_data() -> i32 {
    4
}
#[cfg(all(unix, not(target_os = "macos")))]
fn host_seek_hole() -> i32 {
    libc::SEEK_HOLE
}
#[cfg(all(unix, not(target_os = "macos")))]
fn host_seek_data() -> i32 {
    libc::SEEK_DATA
}

/// `close(fd)`.
pub fn close(ctx: &mut Ctx<'_>, fd: i32) -> SysResult {
    close_with_guard(ctx, fd, None)
}

pub(super) fn close_with_guard(ctx: &mut Ctx<'_>, fd: i32, guard: Option<u64>) -> SysResult {
    if let Some(cookie) = guard {
        super::guarded::lookup(ctx, fd, cookie)?;
    } else {
        super::guarded::check(
            ctx,
            fd,
            super::guarded::CLOSE,
            super::guarded::reason::CLOSE,
        )?;
    }
    lifetime::close(ctx, fd)
}

/// `dup(fd)`.
pub fn dup(ctx: &mut Ctx<'_>, fd: i32) -> SysResult {
    super::guarded::check(ctx, fd, super::guarded::DUP, super::guarded::reason::DUP)?;
    let file = ctx.proc.fds.file(fd)?;
    let limit = ctx.proc.rlimits[8].0;
    let n = ctx.proc.fds.install(file, false, 0, limit)?;
    Ok(Rv::one(n as u64))
}

/// `dup2(from, to)`.
pub fn dup2(ctx: &mut Ctx<'_>, from: i32, to: i32) -> SysResult {
    super::guarded::check(ctx, from, super::guarded::DUP, super::guarded::reason::DUP)?;
    let file = ctx.proc.fds.file(from)?;
    let limit = ctx.proc.rlimits[8].0;
    if to < 0 || to as u64 >= limit {
        return Err(Errno::EBADF);
    }
    if from == to {
        return Ok(Rv::one(to as u64));
    }
    if ctx.proc.fds.get(to).is_ok() {
        super::guarded::check(
            ctx,
            to,
            super::guarded::CLOSE,
            super::guarded::reason::CLOSE,
        )?;
    }
    lifetime::replace(ctx, from, to, file, false, false)
}

/// `dup3(from, to, flags)` (macOS 27; `dup(2)`): `dup2` with the new
/// descriptor's close-on-exec and close-on-fork flags from `O_CLOEXEC` and
/// `O_CLOFORK`. The flags are checked first (`EINVAL` for any other), then
/// that the descriptors differ (`EINVAL`, whether or not `from` is open),
/// then the descriptors (`EBADF`).
pub fn dup3(ctx: &mut Ctx<'_>, from: i32, to: i32, flags: u32) -> SysResult {
    if flags & !(io::O_CLOEXEC | io::O_CLOFORK) != 0 || from == to {
        return Err(Errno::EINVAL);
    }
    super::guarded::check(ctx, from, super::guarded::DUP, super::guarded::reason::DUP)?;
    let file = ctx.proc.fds.file(from)?;
    let limit = ctx.proc.rlimits[8].0;
    if to < 0 || to as u64 >= limit {
        return Err(Errno::EBADF);
    }
    let (cloexec, clofork) = (flags & io::O_CLOEXEC != 0, flags & io::O_CLOFORK != 0);
    if ctx.proc.fds.get(to).is_ok() {
        super::guarded::check(
            ctx,
            to,
            super::guarded::CLOSE,
            super::guarded::reason::CLOSE,
        )?;
    }
    lifetime::replace(ctx, from, to, file, cloexec, clofork)
}

/// `pipe()`: the read and write ends in the two result words.
pub fn pipe(ctx: &mut Ctx<'_>) -> SysResult {
    pipe2(ctx, 0)
}

/// `pipe2(fildes, flags)` (macOS 27; `pipe(2)`): `pipe` with both
/// descriptors close-on-exec, close-on-fork, and non-blocking as
/// `O_CLOEXEC`, `O_CLOFORK`, and `O_NONBLOCK` say (`EINVAL` for any other
/// flag). The descriptors are returned as `pipe` returns them; the
/// library stores them in `fildes`.
pub fn pipe2(ctx: &mut Ctx<'_>, flags: u32) -> SysResult {
    if flags & !(io::O_CLOEXEC | io::O_CLOFORK | O_NONBLOCK) != 0 {
        return Err(Errno::EINVAL);
    }
    let status = flags & O_NONBLOCK;
    let (reader, writer) = if ctx.proc.config.host_services {
        host_pipe(status)?
    } else {
        let (r, w) = crate::fd::pipe::PipeEnd::pair(ctx.proc.creds.0, ctx.proc.creds.2);
        let file = |end, access| OpenFile {
            kind: FileKind::Embedded(EmbeddedFile::Pipe(end)),
            path: None,
            flags: std::sync::Mutex::new(access | status),
        };
        (file(r, io::O_RDONLY), file(w, io::O_WRONLY))
    };
    let limit = ctx.proc.rlimits[8].0;
    let (cloexec, clofork) = (flags & io::O_CLOEXEC != 0, flags & io::O_CLOFORK != 0);
    let rfd = ctx
        .proc
        .fds
        .install_with(Arc::new(reader), cloexec, clofork, 0, limit)?;
    let wfd = match ctx
        .proc
        .fds
        .install_with(Arc::new(writer), cloexec, clofork, 0, limit)
    {
        Ok(fd) => fd,
        Err(error) => {
            let _ = ctx.proc.fds.remove(rfd);
            return Err(error);
        }
    };
    Ok(Rv(rfd as u64, wfd as u64))
}

#[cfg(unix)]
fn host_pipe(status: u32) -> Result<(OpenFile, OpenFile), Errno> {
    let mut fds = [0i32; 2];
    // SAFETY: `fds` has room for the two descriptors.
    check(unsafe { libc::pipe(fds.as_mut_ptr()) })?;
    for f in fds {
        // SAFETY: setting close-on-exec (and the status flags) on the new
        // descriptors.
        unsafe { libc::fcntl(f, libc::F_SETFD, libc::FD_CLOEXEC) };
        if status != 0 {
            unsafe { libc::fcntl(f, libc::F_SETFL, libc::O_NONBLOCK) };
        }
    }
    // SAFETY: both descriptors were just created and are owned here.
    let (r, w) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
    Ok((
        OpenFile::host(r, io::O_RDONLY | status, None),
        OpenFile::host(w, io::O_WRONLY | status, None),
    ))
}

#[cfg(not(unix))]
fn host_pipe(_status: u32) -> Result<(OpenFile, OpenFile), Errno> {
    Err(Errno::ENOTSUP)
}

/// `fstat64(fd, buf)`.
pub fn fstat64(ctx: &mut Ctx<'_>, fd: i32, buf: u64) -> SysResult {
    let file = ctx.proc.fds.file(fd)?;
    if let FileKind::ClosedShm(object) = &file.kind {
        ctx.write(buf, &object.stat().bytes())?;
        return Ok(Rv::one(0));
    }
    if let FileKind::Embedded(data) = &file.kind {
        ctx.write(buf, &data.stat_at_path(file.path.as_deref())?.bytes())?;
        return Ok(Rv::one(0));
    }

    #[cfg(unix)]
    {
        let (_, h) = host_fd(ctx, fd)?;
        let st = host::fstat(h)?;
        super::path::put_stat(ctx, buf, &st)
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `fsync(fd)`, `fdatasync(fd)`.
pub fn fsync(ctx: &mut Ctx<'_>, fd: i32) -> SysResult {
    let file = ctx.proc.fds.file(fd)?;
    if matches!(file.kind, FileKind::ClosedShm(_) | FileKind::ClosedSem(_)) {
        return Err(Errno::EINVAL);
    }
    if matches!(&file.kind, FileKind::Embedded(object) if object.device_access().is_some() || object.workspace().is_some() || object.resource().is_some())
    {
        return Ok(Rv::one(0));
    }
    #[cfg(unix)]
    {
        let h = file.host_fd().ok_or(Errno::EBADF)?;
        // SAFETY: fsync on a live descriptor.
        check(unsafe { libc::fsync(h) })?;
        Ok(Rv::one(0))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `ftruncate(fd, length)`.
pub fn ftruncate(ctx: &mut Ctx<'_>, fd: i32, length: i64) -> SysResult {
    let file = ctx.proc.fds.file(fd)?;
    if let FileKind::ClosedShm(object) = &file.kind {
        return object.truncate(length, ctx.proc.vm.page);
    }
    if matches!(file.kind, FileKind::ClosedSem(_)) {
        return Err(Errno::EINVAL);
    }
    if let FileKind::Embedded(object) = &file.kind {
        if let Some((workspace, access)) = object.workspace() {
            if access == io::O_RDONLY || length < 0 {
                return Err(Errno::EINVAL);
            }
            workspace.resize(length as u64)?;
            ctx.space().truncated(
                rax_user_core::mm::PageSource::identity(workspace),
                length as u64,
            );
            crate::syscall::mach::fsevents::truncated(
                ctx.proc,
                object.entry().expect("workspace descriptor has an entry"),
            );
            object.mark_written(ctx.proc.family.as_ref());
            return Ok(Rv::one(0));
        }
        if let Some((fork, access)) = object.resource() {
            if access == io::O_RDONLY || length < 0 {
                return Err(Errno::EINVAL);
            }
            fork.resize(length as u64)?;
            ctx.space().truncated(
                rax_user_core::mm::PageSource::identity(fork.as_ref()),
                length as u64,
            );
            return Ok(Rv::one(0));
        }
        if let Some(access) = object.device_access() {
            return if access == io::O_RDONLY || length < 0 {
                Err(Errno::EINVAL)
            } else {
                Ok(Rv::one(0))
            };
        }
    }
    #[cfg(unix)]
    {
        let h = file.host_fd().ok_or(Errno::EBADF)?;
        // SAFETY: ftruncate on a live descriptor.
        check(unsafe { libc::ftruncate(h, length as libc::off_t) })?;
        Ok(Rv::one(0))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `flock(fd, how)`.
pub fn flock(ctx: &mut Ctx<'_>, fd: i32, how: i32) -> SysResult {
    if ctx.proc.vfs.is_closed() {
        if let Some(result) = resume_workspace_lock(ctx, fd) {
            return result;
        }
        return crate::workspace_locks::flock(ctx, fd, how);
    }
    #[cfg(unix)]
    {
        let (_, h) = host_fd(ctx, fd)?;
        // SAFETY: flock on a live descriptor.
        check(unsafe { libc::flock(h, how) })?;
        Ok(Rv::one(0))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

fn resume_workspace_lock(ctx: &mut Ctx<'_>, fd: i32) -> Option<SysResult> {
    let entered = ctx.thread.file_io.as_ref()?;
    let request = entered.workspace_lock?;
    let file = entered.file.clone();
    Some(crate::workspace_locks::resume(ctx, fd, &file, request))
}

/// `fchmod(fd, mode)`.
pub fn fchmod(ctx: &mut Ctx<'_>, fd: i32, mode: u32) -> SysResult {
    #[cfg(unix)]
    {
        let (_, h) = host_fd(ctx, fd)?;
        // SAFETY: fchmod on a live descriptor.
        check(unsafe { libc::fchmod(h, mode as libc::mode_t) })?;
        Ok(Rv::one(0))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `fchown(fd, uid, gid)`.
pub fn fchown(ctx: &mut Ctx<'_>, fd: i32, uid: u32, gid: u32) -> SysResult {
    #[cfg(unix)]
    {
        let (_, h) = host_fd(ctx, fd)?;
        // SAFETY: fchown on a live descriptor.
        check(unsafe { libc::fchown(h, uid, gid) })?;
        Ok(Rv::one(0))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `futimes(fd, times)`.
pub fn futimes(ctx: &mut Ctx<'_>, fd: i32, times: u64) -> SysResult {
    #[cfg(unix)]
    {
        let (_, h) = host_fd(ctx, fd)?;
        let tv = super::path::read_timevals(ctx, times)?;
        let ptr = tv.as_ref().map_or(std::ptr::null(), |t| t.as_ptr());
        // SAFETY: `ptr` is null or two timevals; `h` is live.
        check(unsafe { libc::futimes(h, ptr) })?;
        Ok(Rv::one(0))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `fpathconf(fd, name)`.
pub fn fpathconf(ctx: &mut Ctx<'_>, fd: i32, name: i32) -> SysResult {
    if !ctx.proc.config.host_services {
        let file = ctx.proc.fds.file(fd)?;
        if let FileKind::Embedded(data) = &file.kind
            && let Some(entry) = data.entry()
        {
            return super::path::closed_pathconf(entry, name);
        }
        if file.pipe_end().is_none() {
            return Err(Errno::ENOTSUP);
        }
        return match name {
            6 => Ok(Rv::one(crate::fd::pipe::PIPE_BUF as u64)),
            _ => Err(Errno::EINVAL),
        };
    }
    #[cfg(unix)]
    {
        let (_, h) = host_fd(ctx, fd)?;
        super::path::host_fpathconf(h, name)
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `fcntl` commands.
pub mod cmd {
    pub const F_DUPFD: i32 = 0;
    pub const F_GETFD: i32 = 1;
    pub const F_SETFD: i32 = 2;
    pub const F_GETFL: i32 = 3;
    pub const F_SETFL: i32 = 4;
    pub const F_GETOWN: i32 = 5;
    pub const F_SETOWN: i32 = 6;
    pub const F_GETLK: i32 = 7;
    pub const F_SETLK: i32 = 8;
    pub const F_SETLKW: i32 = 9;
    pub const F_SETLKWTIMEOUT: i32 = 10;
    pub const F_FLUSH_DATA: i32 = 40;
    pub const F_PREALLOCATE: i32 = 42;
    pub const F_SETSIZE: i32 = 43;
    pub const F_RDADVISE: i32 = 44;
    pub const F_RDAHEAD: i32 = 45;
    pub const F_NOCACHE: i32 = 48;
    pub const F_GETPATH: i32 = 50;
    pub const F_FULLFSYNC: i32 = 51;
    pub const F_ADDSIGS: i32 = 59;
    pub const F_ADDFILESIGS: i32 = 61;
    pub const F_GETPROTECTIONCLASS: i32 = 63;
    pub const F_DUPFD_CLOEXEC: i32 = 67;
    pub const F_SETNOSIGPIPE: i32 = 73;
    pub const F_GETNOSIGPIPE: i32 = 74;
    pub const F_ADDFILESIGS_FOR_DYLD_SIM: i32 = 83;
    pub const F_BARRIERFSYNC: i32 = 85;
    pub const F_OFD_SETLK: i32 = 90;
    pub const F_OFD_SETLKW: i32 = 91;
    pub const F_OFD_GETLK: i32 = 92;
    pub const F_OFD_SETLKWTIMEOUT: i32 = 93;
    pub const F_ADDFILESIGS_RETURN: i32 = 97;
    pub const F_CHECK_LV: i32 = 98;
    pub const F_SPECULATIVE_READ: i32 = 101;
    pub const F_GETPATH_NOFIRMLINK: i32 = 102;
    pub const F_DUPFD_CLOFORK: i32 = 115;
}

/// `FD_CLOEXEC`.
const FD_CLOEXEC: u64 = 1;
/// `FD_CLOFORK` (macOS 27).
const FD_CLOFORK: u64 = 2;

/// `fcntl(fd, cmd, arg)`.
pub fn fcntl(ctx: &mut Ctx<'_>, fd: i32, c: i32, arg: u64) -> SysResult {
    use cmd::*;
    #[cfg(unix)]
    if matches!(c, F_SETLKWTIMEOUT | F_OFD_SETLKWTIMEOUT) {
        return record_lock::wait(ctx, fd, c, arg);
    }
    if c == F_SETLKW
        && let Some(result) = resume_workspace_lock(ctx, fd)
    {
        return result;
    }
    let file = ctx.proc.fds.file(fd)?;
    if matches!(c, F_GETLK | F_SETLK | F_SETLKW) && matches!(&file.kind, FileKind::Embedded(_)) {
        return crate::workspace_locks::fcntl(ctx, fd, c, &file, arg);
    }
    let limit = ctx.proc.rlimits[8].0;
    match c {
        F_DUPFD | F_DUPFD_CLOEXEC | F_DUPFD_CLOFORK => {
            super::guarded::check(ctx, fd, super::guarded::DUP, super::guarded::reason::DUP)?;
            let min = arg as i32;
            if min < 0 || min as u64 >= limit {
                return Err(Errno::EINVAL);
            }
            let n = ctx.proc.fds.install_with(
                file,
                c == F_DUPFD_CLOEXEC,
                c == F_DUPFD_CLOFORK,
                min as usize,
                limit,
            )?;
            return Ok(Rv::one(n as u64));
        }
        F_GETFD => {
            let slot = ctx.proc.fds.get(fd)?;
            let flags = if slot.cloexec { FD_CLOEXEC } else { 0 }
                | if slot.clofork { FD_CLOFORK } else { 0 };
            return Ok(Rv::one(flags));
        }
        F_SETFD => {
            if arg & FD_CLOEXEC == 0 && ctx.proc.fds.get(fd)?.guard.is_some() {
                // All guards force close-on-exec; unlike a wrong cookie,
                // clearing it posts a fatal guard exception.
                super::guarded::check(
                    ctx,
                    fd,
                    super::guarded::DUP,
                    super::guarded::reason::NOCLOEXEC,
                )?;
            }
            let slot = ctx.proc.fds.get_mut(fd)?;
            slot.cloexec = arg & FD_CLOEXEC != 0;
            slot.clofork = arg & FD_CLOFORK != 0
                || slot
                    .guard
                    .is_some_and(|g| g.attributes & super::guarded::CLOSE != 0);
            return Ok(Rv::one(0));
        }
        F_GETFL | F_SETFL if matches!(file.kind, FileKind::Embedded(_)) => {
            let mut flags = file.flags.lock().map_err(|_| Errno::EIO)?;
            if c == F_SETFL {
                *flags = (*flags & !O_STATUS_FLAGS) | (arg as u32 & O_STATUS_FLAGS);
                if let FileKind::Embedded(object) = &file.kind {
                    object.set_append(*flags);
                }
                return Ok(Rv::one(0));
            }
            return Ok(Rv::one(u64::from(*flags)));
        }
        F_GETNOSIGPIPE | F_SETNOSIGPIPE if file.pipe_end().is_some() => {
            let end = file.pipe_end().expect("guest pipe");
            if c == F_SETNOSIGPIPE {
                end.set_no_sigpipe(arg as i32 != 0);
                return Ok(Rv::one(0));
            }
            return Ok(Rv::one(u64::from(end.no_sigpipe())));
        }
        F_PREALLOCATE if let FileKind::Embedded(object) = &file.kind => {
            return embedded::preallocate(ctx, object, arg);
        }
        F_FULLFSYNC | F_BARRIERFSYNC
            if matches!(&file.kind, FileKind::Embedded(object) if object.entry().is_some_and(|entry|
                matches!(&entry.kind, Kind::Workspace(_) | Kind::WorkspaceDirectory(_) | Kind::WorkspaceSymlink(_)))) =>
        {
            // Workspace changes publish directly to the in-memory backing.
            // There is no queued writeback or separate storage device to flush.
            return Ok(Rv::one(0));
        }
        F_GETPATH | F_GETPATH_NOFIRMLINK if matches!(file.kind, FileKind::Embedded(_)) => {
            let current = match &file.kind {
                FileKind::Embedded(object) => object
                    .entry()
                    .map(|entry| entry.workspace_path())
                    .transpose()?
                    .flatten()
                    .map(|mut path| {
                        if object.resource().is_some() {
                            path.push_str(crate::fd::RESOURCE_FORK_SUFFIX);
                        }
                        path
                    }),
                _ => None,
            };
            let path = current
                .as_deref()
                .map(str::as_bytes)
                .or(file.path.as_deref())
                .ok_or(Errno::ENOENT)?;
            let mut bytes = vec![0; super::super::util::MAXPATHLEN];
            if path.len() >= bytes.len() {
                return Err(Errno::ENAMETOOLONG);
            }
            bytes[..path.len()].copy_from_slice(path);
            ctx.write(arg, &bytes)?;
            return Ok(Rv::one(0));
        }
        F_ADDFILESIGS | F_ADDFILESIGS_RETURN | F_ADDFILESIGS_FOR_DYLD_SIM
            if matches!(file.kind, FileKind::Embedded(_)) =>
        {
            if let FileKind::Embedded(EmbeddedFile::Supplied { entry, .. }) = &file.kind {
                #[cfg(unix)]
                if let Some(selected) = entry.host_file() {
                    use std::os::fd::AsRawFd;
                    return addfilesigs(ctx, selected.as_raw_fd(), c, arg);
                }
            }
            return Err(Errno::ENOTSUP);
        }
        F_CHECK_LV if matches!(file.kind, FileKind::Embedded(_)) => {
            if let FileKind::Embedded(EmbeddedFile::Supplied { entry, .. }) = &file.kind
                && entry.host_file().is_some()
            {
                // Same emulated library-validation policy as the host profile:
                // admit the selected image, validate the guest argument buffer.
                ctx.read(arg, 24)?;
                return Ok(Rv::one(0));
            }
            return Err(Errno::ENOTSUP);
        }
        // These files keep the flags but reject the FIONBIO ioctl that F_SETFL issues.
        F_GETFL | F_SETFL
            if matches!(
                file.kind,
                FileKind::Kqueue(_) | FileKind::ClosedShm(_) | FileKind::ClosedSem(_)
            ) =>
        {
            let mut fl = file.flags.lock().unwrap();
            if c == F_SETFL {
                *fl = (*fl & !O_STATUS_FLAGS) | (arg as u32 & O_STATUS_FLAGS);
                return Err(Errno::ENOTTY);
            }
            return Ok(Rv::one(u64::from(*fl)));
        }
        _ => {}
    }

    #[cfg(unix)]
    {
        let h = file.host_fd().ok_or(Errno::EBADF)?;
        match c {
            F_GETFL => {
                // SAFETY: F_GETFL takes no pointer.
                let fl = check(unsafe { libc::fcntl(h, libc::F_GETFL) })?;
                let access = *file.flags.lock().unwrap() & io::O_ACCMODE;
                Ok(Rv::one(u64::from(
                    (io::host_to_guest_oflags(fl) & !io::O_ACCMODE) | access,
                )))
            }
            F_SETFL => {
                let want = arg as u32 & O_STATUS_FLAGS;
                // SAFETY: F_GETFL/F_SETFL take no pointers.
                let cur = check(unsafe { libc::fcntl(h, libc::F_GETFL) })?;
                let keep = cur & !io::guest_to_host_oflags(O_STATUS_FLAGS & !io::O_ACCMODE);
                check(unsafe {
                    libc::fcntl(h, libc::F_SETFL, keep | io::guest_to_host_oflags(want))
                })?;
                let mut fl = file.flags.lock().unwrap();
                *fl = (*fl & !O_STATUS_FLAGS) | want;
                Ok(Rv::one(0))
            }
            F_GETLK | F_SETLK | F_SETLKW | F_OFD_GETLK | F_OFD_SETLK | F_OFD_SETLKW => {
                flock_cmd(ctx, h, c, arg)
            }
            #[cfg(target_os = "macos")]
            F_GETPATH | F_GETPATH_NOFIRMLINK => {
                let mut buf = vec![0u8; super::super::util::MAXPATHLEN];
                // SAFETY: `buf` holds MAXPATHLEN bytes as F_GETPATH requires.
                check(unsafe { libc::fcntl(h, c, buf.as_mut_ptr()) })?;
                ctx.write(arg, &buf)?;
                Ok(Rv::one(0))
            }
            #[cfg(not(target_os = "macos"))]
            F_GETPATH | F_GETPATH_NOFIRMLINK => {
                let path = crate::host::fd_path(h).ok_or(Errno::ENOENT)?;
                let mut buf = ctx.proc.vfs.guest_path(&path);
                if buf.len() >= super::super::util::MAXPATHLEN {
                    return Err(Errno::ENOSPC);
                }
                buf.resize(super::super::util::MAXPATHLEN, 0);
                ctx.write(arg, &buf)?;
                Ok(Rv::one(0))
            }
            F_NOCACHE | F_RDAHEAD | F_FULLFSYNC | F_BARRIERFSYNC | F_SETNOSIGPIPE
            | F_GETNOSIGPIPE | F_GETPROTECTIONCLASS | F_FLUSH_DATA => {
                #[cfg(target_os = "macos")]
                {
                    // SAFETY: these commands take an int argument or none.
                    let r = check(unsafe { libc::fcntl(h, c, arg as libc::c_int) })?;
                    Ok(Rv::one(r as u64))
                }
                #[cfg(not(target_os = "macos"))]
                {
                    match c {
                        F_FULLFSYNC | F_BARRIERFSYNC => {
                            // SAFETY: fsync on a live descriptor.
                            check(unsafe { libc::fsync(h) })?;
                            Ok(Rv::one(0))
                        }
                        _ => Ok(Rv::one(0)),
                    }
                }
            }
            F_RDADVISE | F_SPECULATIVE_READ | F_PREALLOCATE => {
                // Advisory: validate the argument's readability.
                let len = match c {
                    F_RDADVISE => 16,
                    F_SPECULATIVE_READ => 24,
                    _ => 32,
                };
                let raw = ctx.read(arg, len)?;
                if c == F_PREALLOCATE {
                    #[cfg(target_os = "macos")]
                    {
                        let mut st = raw.clone();
                        // SAFETY: `st` is a 32-byte fstore_t the call updates.
                        check(unsafe { libc::fcntl(h, c, st.as_mut_ptr()) })?;
                        ctx.write(arg, &st)?;
                    }
                    #[cfg(not(target_os = "macos"))]
                    let _ = raw;
                }
                Ok(Rv::one(0))
            }
            F_ADDFILESIGS | F_ADDFILESIGS_RETURN | F_ADDFILESIGS_FOR_DYLD_SIM => {
                addfilesigs(ctx, h, c, arg)
            }
            // Library validation admits every image.
            F_CHECK_LV => {
                ctx.read(arg, 24)?;
                Ok(Rv::one(0))
            }
            F_GETOWN | F_SETOWN => {
                // SAFETY: int argument or none.
                let r = check(unsafe { libc::fcntl(h, c, arg as libc::c_int) })?;
                Ok(Rv::one(r as u64))
            }
            _ => Err(Errno::EINVAL),
        }
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `F_GETLK`/`F_SETLK`/`F_SETLKW` (and the OFD forms): `struct flock`
/// is `l_start`, `l_len`, `l_pid`, `l_type`, `l_whence` (24 bytes).
#[cfg(unix)]
fn flock_cmd(ctx: &mut Ctx<'_>, h: i32, c: i32, arg: u64) -> SysResult {
    let raw = ctx.read(arg, 24)?;
    // SAFETY: an all-zero flock is valid; every field is set below.
    let mut fl: libc::flock = unsafe { std::mem::zeroed() };
    fl.l_start = i64::from_le_bytes(raw[0..8].try_into().expect("8 bytes")) as libc::off_t;
    fl.l_len = i64::from_le_bytes(raw[8..16].try_into().expect("8 bytes")) as libc::off_t;
    fl.l_pid = i32::from_le_bytes(raw[16..20].try_into().expect("4 bytes"));
    let ltype = i16::from_le_bytes([raw[20], raw[21]]);
    fl.l_type = match ltype {
        1 => libc::F_RDLCK as _,
        2 => libc::F_UNLCK as _,
        3 => libc::F_WRLCK as _,
        _ => return Err(Errno::EINVAL),
    };
    fl.l_whence = i16::from_le_bytes([raw[22], raw[23]]) as _;
    #[cfg(target_os = "macos")]
    let hc = c;
    #[cfg(not(target_os = "macos"))]
    let hc = match c {
        cmd::F_GETLK => libc::F_GETLK,
        cmd::F_SETLK => libc::F_SETLK,
        cmd::F_SETLKW => libc::F_SETLKW,
        cmd::F_OFD_GETLK => libc::F_OFD_GETLK,
        cmd::F_OFD_SETLK => libc::F_OFD_SETLK,
        _ => libc::F_OFD_SETLKW,
    };
    // SAFETY: `fl` is a live flock for the call.
    check(unsafe { libc::fcntl(h, hc, &mut fl) })?;
    if c == cmd::F_GETLK || c == cmd::F_OFD_GETLK {
        let mut out = [0u8; 24];
        out[0..8].copy_from_slice(&(fl.l_start as i64).to_le_bytes());
        out[8..16].copy_from_slice(&(fl.l_len as i64).to_le_bytes());
        out[16..20].copy_from_slice(&(fl.l_pid as i32).to_le_bytes());
        let t: i16 = match fl.l_type as i32 {
            x if x == libc::F_RDLCK as i32 => 1,
            x if x == libc::F_WRLCK as i32 => 3,
            _ => 2,
        };
        out[20..22].copy_from_slice(&t.to_le_bytes());
        out[22..24].copy_from_slice(&(fl.l_whence as i16).to_le_bytes());
        ctx.write(arg, &out)?;
    }
    Ok(Rv::one(0))
}

/// `F_ADDFILESIGS*`: registers the code signature at `fs_blob_start`
/// (an offset into the file, relative to `fs_file_start`). On a macOS host
/// the host kernel registers it for the file and reports the signed
/// range's end, which `F_ADDFILESIGS_RETURN` copies out. On another host the
/// emulator reads that end from the signature.
#[cfg(unix)]
fn addfilesigs(ctx: &mut Ctx<'_>, h: i32, c: i32, arg: u64) -> SysResult {
    let raw = ctx.read(arg, 32)?;
    #[cfg(target_os = "macos")]
    {
        let mut fs = raw.clone();
        // SAFETY: `fs` is a 32-byte fsignatures_t whose fs_blob_start is a
        // file offset for these commands, not a pointer; the kernel copies
        // back at most the first 8 bytes.
        check(unsafe { libc::fcntl(h, c, fs.as_mut_ptr()) })?;
        if c == cmd::F_ADDFILESIGS_RETURN {
            ctx.write(arg, &fs[..8])?;
        }
        Ok(Rv::one(0))
    }
    #[cfg(not(target_os = "macos"))]
    {
        // CS_MAX_BLOB_SIZE.
        const MAX_BLOB: u64 = 40 << 20;
        let field = |at: usize| u64::from_le_bytes(raw[at..at + 8].try_into().expect("8 bytes"));
        let (file_start, blob_start, blob_size) = (field(0), field(8), field(16));
        if blob_size > MAX_BLOB {
            return Err(Errno::E2BIG);
        }
        let offset = file_start
            .checked_add(blob_start)
            .and_then(|offset| libc::off_t::try_from(offset).ok())
            .ok_or(Errno::EINVAL)?;
        let mut blob = vec![0u8; blob_size as usize];
        // SAFETY: pread writes at most `blob.len()` bytes into `blob`.
        let n = unsafe { libc::pread(h, blob.as_mut_ptr().cast(), blob.len(), offset) };
        // What the file does not have reads as zeros.
        crate::host::check_size(n)?;
        // The host does not enforce signatures: only their form is checked.
        let end = crate::codesign::signed_end(&blob).ok_or(Errno::EBADEXEC)?;
        if c == cmd::F_ADDFILESIGS_RETURN {
            ctx.write(arg, &end.to_le_bytes())?;
        }
        Ok(Rv::one(0))
    }
}

/// `ioctl` direction bits.
const IOC_VOID: u32 = 0x2000_0000;
const IOC_OUT: u32 = 0x4000_0000;
const IOC_IN: u32 = 0x8000_0000;
/// `FIOCLEX`, `FIONCLEX`.
const FIOCLEX: u32 = 0x2000_6601;
const FIONCLEX: u32 = 0x2000_6602;
// sys/filio.h: _IOR('f', 127, int), _IOW('f', 126, int), _IOW('f', 125, int).
const FIONREAD: u32 = 0x4004_667f;
const FIONBIO: u32 = 0x8004_667e;
const FIOASYNC: u32 = 0x8004_667d;

#[test]
#[cfg(target_os = "macos")]
fn embedded_ioctl_requests_match_native_darwin_headers() {
    assert_eq!(FIONREAD as libc::c_ulong, libc::FIONREAD);
    assert_eq!(FIONBIO as libc::c_ulong, libc::FIONBIO);
    assert_eq!(FIOASYNC as libc::c_ulong, libc::FIOASYNC);
}

/// `ioctl(fd, request, arg)`: the request encodes the argument's size and
/// direction, so the argument is copied in and out around the host's call.
pub fn ioctl(ctx: &mut Ctx<'_>, fd: i32, request: u64, arg: u64) -> SysResult {
    let req = request as u32;
    match req {
        FIOCLEX | FIONCLEX => {
            ctx.proc.fds.get_mut(fd)?.cloexec = req == FIOCLEX;
            return Ok(Rv::one(0));
        }
        _ => {}
    }
    let file = ctx.proc.fds.file(fd)?;
    if matches!(file.kind, FileKind::ClosedShm(_) | FileKind::ClosedSem(_)) {
        return Err(Errno::ENOTTY);
    }
    if let FileKind::Embedded(object) = &file.kind {
        match req {
            FIONREAD if object.device_access().is_none() => {
                ctx.write_u32(arg, object.available()?.min(i32::MAX as u64) as u32)?;
            }
            FIONBIO | FIOASYNC if req == FIONBIO || object.device_access().is_some() => {
                let flag = if req == FIONBIO {
                    O_NONBLOCK
                } else {
                    io::O_ASYNC
                };
                let enabled = ctx.read_u32(arg)? != 0;
                let mut flags = file.flags.lock().map_err(|_| Errno::EIO)?;
                *flags = if enabled {
                    *flags | flag
                } else {
                    *flags & !flag
                };
            }
            _ if object.device_access().is_some() => return Err(Errno::ENODEV),
            _ => return Err(Errno::ENOTTY),
        }
        return Ok(Rv::one(0));
    }

    #[cfg(unix)]
    {
        let h = file.host_fd().ok_or(Errno::EBADF)?;
        if socket(&file) {
            #[cfg(target_os = "macos")]
            if let Some(r) = super::socket::ioctl(ctx, h, req, arg) {
                return r;
            }
        }
        let size = ((req >> 16) & 0x1fff) as usize;
        let dir = req & (IOC_VOID | IOC_OUT | IOC_IN);
        #[cfg(target_os = "macos")]
        {
            if dir == IOC_VOID || size == 0 {
                // SAFETY: a void request takes an int argument or none.
                let r = check(unsafe { libc::ioctl(h, req as libc::c_ulong, arg as libc::c_int) })?;
                return Ok(Rv::one(r as u64));
            }
            let mut buf = if dir & IOC_IN != 0 {
                ctx.read(arg, size)?
            } else {
                vec![0u8; size]
            };
            // SAFETY: `buf` holds the `size` bytes the request encodes.
            let r = check(unsafe { libc::ioctl(h, req as libc::c_ulong, buf.as_mut_ptr()) })?;
            if dir & IOC_OUT != 0 {
                ctx.write(arg, &buf)?;
            }
            Ok(Rv::one(r as u64))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (h, size, dir, arg);
            Err(Errno::ENOTTY)
        }
    }
    #[cfg(not(unix))]
    {
        Err(Errno::EBADF)
    }
}

/// `getdirentries64(fd, buf, bufsize, position)`: Darwin `struct
/// direntry` records, copied from the host's.
pub fn getdirentries64(ctx: &mut Ctx<'_>, fd: i32, buf: u64, size: u64, pos: u64) -> SysResult {
    if ctx.proc.vfs.is_closed() {
        return embedded::getdirentries64(ctx, fd, buf, size, pos);
    }
    let (_, h) = host_fd(ctx, fd)?;
    #[cfg(target_os = "macos")]
    {
        let mut out = vec![0u8; (size as usize).min(1 << 20)];
        let mut base: i64 = 0;
        // SAFETY: syscall 344 (getdirentries64) writes at most `out.len()`
        // bytes and one off_t.
        #[allow(deprecated)]
        let n =
            unsafe { libc::syscall(344, h, out.as_mut_ptr(), out.len(), &mut base as *mut i64) };
        let n = check_size(n as isize)?;
        ctx.write(buf, &out[..n])?;
        if pos != 0 {
            ctx.write(pos, &base.to_le_bytes())?;
        }
        Ok(Rv::one(n as u64))
    }
    #[cfg(target_os = "linux")]
    {
        // A large buffer ends with flags (getdirentries64_ex). Without
        // GETDIRENTRIES64_EOF the caller asks again and gets no records.
        const EXTENDED_BUFFER: u64 = 1024;
        let extended = size >= EXTENDED_BUFFER;
        let room = size - if extended { 4 } else { 0 };
        let (records, position) = crate::host::linux::dirents(h, room.min(1 << 20) as usize)?;
        ctx.write(buf, &records)?;
        if pos != 0 {
            ctx.write(pos, &position.to_le_bytes())?;
        }
        if extended {
            ctx.write(buf + room, &0u32.to_le_bytes())?;
        }
        Ok(Rv::one(records.len() as u64))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (h, buf, size, pos);
        Err(Errno::ENOSYS)
    }
}

/// `poll(fds, nfds, timeout)`.
pub fn poll(ctx: &mut Ctx<'_>, fds: u64, nfds: u32, timeout: i32) -> SysResult {
    if !ctx.proc.config.host_services {
        return closed_pipe::poll(ctx, fds, nfds, timeout);
    }
    #[cfg(unix)]
    {
        if u64::from(nfds) > ctx.proc.rlimits[8].0.max(256) {
            return Err(Errno::EINVAL);
        }
        let raw = ctx.read(fds, 8 * nfds as usize)?;
        let mut entries = Vec::with_capacity(nfds as usize);
        for c in raw.chunks(8) {
            let fd = i32::from_le_bytes(c[..4].try_into().expect("4 bytes"));
            let events = i16::from_le_bytes([c[4], c[5]]);
            entries.push((fd, events));
        }
        let mut pfds: Vec<libc::pollfd> = entries
            .iter()
            .map(|&(fd, ev)| {
                let h = ctx
                    .proc
                    .fds
                    .file(fd)
                    .ok()
                    .and_then(|f| f.host_fd())
                    .unwrap_or(if fd < 0 { -1 } else { i32::MAX });
                libc::pollfd {
                    fd: h,
                    events: ev,
                    revents: 0,
                }
            })
            .collect();
        // SAFETY: `pfds` is a live array of `pfds.len()` pollfd.
        let n = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, 0) };
        if n < 0 {
            return Err(Errno::last());
        }
        if n > 0 || timeout == 0 || expired(ctx) {
            let mut out = raw;
            for (i, p) in pfds.iter().enumerate() {
                // A guest descriptor that is not open reports POLLNVAL.
                let rev = if p.fd == i32::MAX {
                    libc::POLLNVAL
                } else {
                    p.revents
                };
                out[8 * i + 6..8 * i + 8].copy_from_slice(&rev.to_le_bytes());
            }
            ctx.write(fds, &out)?;
            return Ok(Rv::one(n.max(0) as u64));
        }
        let deadline = deadline(
            ctx,
            (timeout >= 0).then(|| Duration::from_millis(timeout as u64)),
        );
        let wait: Vec<(i32, bool, bool)> = pfds
            .iter()
            .filter(|p| p.fd >= 0 && p.fd != i32::MAX)
            .map(|p| {
                (
                    p.fd,
                    p.events & (libc::POLLIN | libc::POLLPRI | libc::POLLRDNORM) != 0,
                    p.events & (libc::POLLOUT | libc::POLLWRNORM) != 0,
                )
            })
            .collect();
        // Neither poll nor select restarts after a handler.
        syscall::sleep_no_restart(ctx, Wait::fds(wait, deadline))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::ENOTSUP)
    }
}

/// The absolute deadline of a timed call: the one computed when the call
/// first ran, kept across its restarts.
pub fn deadline(ctx: &Ctx<'_>, timeout: Option<Duration>) -> Option<Instant> {
    if let Some(r) = ctx.thread.resume {
        return r.deadline;
    }
    timeout.map(|t| Instant::now() + t)
}

/// Whether a restarted timed call's deadline has passed.
pub fn expired(ctx: &Ctx<'_>) -> bool {
    ctx.thread
        .resume
        .and_then(|r| r.deadline)
        .is_some_and(|d| d <= Instant::now())
}

/// `select(nfds, readfds, writefds, exceptfds, timeout)`: evaluated with
/// the host's `poll`, as the guest's descriptors need not be the host's.
pub fn select(ctx: &mut Ctx<'_>, nfds: i32, rd: u64, wr: u64, ex: u64, timeout: u64) -> SysResult {
    #[cfg(unix)]
    {
        if nfds < 0 {
            return Err(Errno::EINVAL);
        }
        let nfds = nfds.min(ctx.proc.fds.len().max(1) as i32 + 1024) as usize;
        let words = nfds.div_ceil(32);
        let read_set = |addr: u64| -> Result<Vec<u32>, Errno> {
            if addr == 0 {
                return Ok(vec![0; words]);
            }
            let b = ctx.read(addr, 4 * words)?;
            Ok(b.chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
                .collect())
        };
        let (r, w, e) = (read_set(rd)?, read_set(wr)?, read_set(ex)?);
        let tv = if timeout == 0 {
            None
        } else {
            let b: [u8; 16] = ctx.read(timeout, 16)?.try_into().expect("16 bytes");
            let t = crate::abi::types::Timeval::from_bytes(&b);
            if t.sec < 0 || !(0..1_000_000).contains(&t.usec) {
                return Err(Errno::EINVAL);
            }
            Some(Duration::from_secs(t.sec as u64) + Duration::from_micros(t.usec as u64))
        };
        let bit = |s: &[u32], i: usize| s[i / 32] & (1 << (i % 32)) != 0;
        let mut polls = Vec::new();
        for i in 0..nfds {
            let (a, b, c) = (bit(&r, i), bit(&w, i), bit(&e, i));
            if !(a || b || c) {
                continue;
            }
            let h = ctx.proc.fds.file(i as i32)?.host_fd().ok_or(Errno::EBADF)?;
            let mut ev = 0;
            if a {
                ev |= libc::POLLIN;
            }
            if b {
                ev |= libc::POLLOUT;
            }
            if c {
                ev |= libc::POLLPRI;
            }
            polls.push((
                i,
                libc::pollfd {
                    fd: h,
                    events: ev,
                    revents: 0,
                },
            ));
        }
        let mut pfds: Vec<libc::pollfd> = polls.iter().map(|p| p.1).collect();
        // SAFETY: `pfds` is a live array of pollfd.
        let n = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, 0) };
        if n < 0 {
            return Err(Errno::last());
        }
        let ready = pfds.iter().any(|p| p.revents != 0);
        if ready || tv == Some(Duration::ZERO) || expired(ctx) {
            let (mut ro, mut wo, mut eo) =
                (vec![0u32; words], vec![0u32; words], vec![0u32; words]);
            let mut count = 0u64;
            for ((i, _), p) in polls.iter().zip(&pfds) {
                let set = |s: &mut Vec<u32>| s[i / 32] |= 1 << (i % 32);
                let rev = p.revents;
                if p.events & libc::POLLIN != 0
                    && rev & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0
                {
                    set(&mut ro);
                    count += 1;
                }
                if p.events & libc::POLLOUT != 0 && rev & (libc::POLLOUT | libc::POLLERR) != 0 {
                    set(&mut wo);
                    count += 1;
                }
                if p.events & libc::POLLPRI != 0 && rev & libc::POLLPRI != 0 {
                    set(&mut eo);
                    count += 1;
                }
            }
            let put = |addr: u64, s: &[u32]| -> Result<(), Errno> {
                if addr == 0 {
                    return Ok(());
                }
                let b: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
                ctx.write(addr, &b)
            };
            put(rd, &ro)?;
            put(wr, &wo)?;
            put(ex, &eo)?;
            return Ok(Rv::one(count));
        }
        let deadline = deadline(ctx, tv);
        let wait: Vec<(i32, bool, bool)> = pfds
            .iter()
            .map(|p| {
                (
                    p.fd,
                    p.events & libc::POLLIN != 0,
                    p.events & libc::POLLOUT != 0,
                )
            })
            .collect();
        // Neither poll nor select restarts after a handler.
        syscall::sleep_no_restart(ctx, Wait::fds(wait, deadline))
    }
    #[cfg(not(unix))]
    {
        Err(Errno::ENOTSUP)
    }
}

/// `fstatfs64(fd, buf)`.
pub fn fstatfs64(ctx: &mut Ctx<'_>, fd: i32, buf: u64) -> SysResult {
    if ctx.proc.vfs.is_closed() {
        let file = ctx.proc.fds.file(fd)?;
        if matches!(file.kind, FileKind::ClosedShm(_)) {
            return Err(Errno::EINVAL);
        }
        let FileKind::Embedded(data) = &file.kind else {
            return Err(Errno::EPERM);
        };
        let entry = data.entry();
        if entry.is_none() && data.device_access().is_none() {
            return Err(Errno::EPERM);
        }
        let volume = crate::filesystem::ClosedVolume::for_entry(file.path.as_deref(), entry);
        return super::path::write_closed_statfs(ctx, buf, volume);
    }
    let (_, h) = host_fd(ctx, fd)?;
    #[cfg(target_os = "macos")]
    {
        // SAFETY: fstatfs writes a complete struct on success.
        let s = unsafe {
            let mut s: libc::statfs = std::mem::zeroed();
            check(libc::fstatfs(h, &mut s))?;
            s
        };
        ctx.write(buf, &crate::abi::types::Statfs::from_host(&s).bytes())?;
        Ok(Rv::one(0))
    }
    #[cfg(target_os = "linux")]
    {
        let volume = crate::host::linux::statfs(&ctx.proc.vfs, h)?;
        ctx.write(buf, &volume.bytes())?;
        Ok(Rv::one(0))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (h, buf);
        Err(Errno::ENOSYS)
    }
}

/// `getfsstat64(buf, bufsize, flags)`: the statistics of every mounted
/// volume that fits in `buf` (none with a NULL buffer), and how many there
/// are (as many as were copied when they did not all fit).
pub fn getfsstat64(ctx: &mut Ctx<'_>, buf: u64, bufsize: i32, flags: i32) -> SysResult {
    use crate::abi::types::STATFS64_SIZE;

    if let Some(files) = ctx.proc.vfs.files() {
        use crate::filesystem::ClosedVolume;
        let preboot = files
            .lookup(ClosedVolume::PREBOOT_PATH)
            .is_ok_and(|(path, entry)| path == ClosedVolume::PREBOOT_PATH && entry.is_dir());
        let volumes = [
            Some(ClosedVolume::Root),
            files.workspace_mount().map(|_| ClosedVolume::Workspace),
            preboot.then_some(ClosedVolume::Preboot),
        ];
        let mounted = volumes.iter().flatten().count();
        if buf == 0 {
            return Ok(Rv::one(mounted as u64));
        }
        // XNU divides the signed size by sizeof(statfs64) after converting it
        // to size_t. Bound the resulting capacity to the actual guest mounts.
        let count = mounted.min(bufsize as usize / STATFS64_SIZE);
        // The guest has no cached host statistics to refresh.
        for (index, volume) in volumes.into_iter().flatten().take(count).enumerate() {
            let address = buf
                .checked_add((index * STATFS64_SIZE) as u64)
                .ok_or(Errno::EFAULT)?;
            super::path::write_closed_statfs(ctx, address, volume)?;
        }
        return Ok(Rv::one(count as u64));
    }
    #[cfg(target_os = "macos")]
    {
        use crate::abi::types::Statfs;

        let max = if buf == 0 {
            0
        } else {
            usize::try_from(bufsize).unwrap_or(0) / STATFS64_SIZE
        };
        // A non-NULL buffer, even one too small for a structure, gets the
        // count copied rather than the count mounted.
        // SAFETY: an all-zero statfs is valid to overwrite.
        let mut host: Vec<libc::statfs> = vec![unsafe { std::mem::zeroed() }; max.max(1)];
        let size = (max * std::mem::size_of::<libc::statfs>()) as i32;
        let ptr = if buf == 0 {
            std::ptr::null_mut()
        } else {
            host.as_mut_ptr()
        };
        // SAFETY: `ptr` is NULL or has room for `max` structures (`size`
        // bytes).
        let n = check(unsafe { libc::getfsstat(ptr, size, flags) })?;
        for (i, s) in host.iter().take((n as usize).min(max)).enumerate() {
            ctx.write(
                buf + (i * STATFS64_SIZE) as u64,
                &Statfs::from_host(s).bytes(),
            )?;
        }
        Ok(Rv::one(n as u64))
    }
    #[cfg(target_os = "linux")]
    {
        // The guest has one volume, its root; the host has no cached
        // statistics to refresh.
        let _ = flags;
        if buf == 0 {
            return Ok(Rv::one(1));
        }
        if usize::try_from(bufsize).unwrap_or(0) < STATFS64_SIZE {
            return Ok(Rv::one(0));
        }
        let root = crate::host::path(&ctx.proc.vfs, b"/")?;
        let volume = crate::host::linux::statfs_path(&ctx.proc.vfs, &root)?;
        ctx.write(buf, &volume.bytes())?;
        Ok(Rv::one(1))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = flags;
        Err(Errno::ENOSYS)
    }
}

/// Whether a descriptor is in non-blocking mode (for callers outside).
pub fn is_nonblocking(file: &FileRef) -> bool {
    *file.flags.lock().unwrap() & O_NONBLOCK != 0
}
