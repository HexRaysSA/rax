//! `kern.procargs` and `kern.procargs2` of a Darwin process
//! (`sysctl_procargsx` in `bsd/kern/kern_sysctl.c`).
//!
//! The answer is the string area `exec` wrote below `user_stack`: its top
//! `p_argslen` bytes less the `executable_path=` key, so the executable's
//! path, its padding, and the argument, environment, and `apple[]` strings,
//! read from the process's memory as it is now. `procargs2` puts `argc`
//! first; `procargs` may append a copy of the path after a marker. The
//! closed runtime reads the target's live guest stack. Its process family
//! supplies credentials and signing restrictions, and excludes zombies.

use super::Req;
use crate::user::darwin::abi::Errno;
use crate::user::darwin::process::family::ProcessArguments;
use crate::user::darwin::stack::NCARGS;
use crate::user::darwin::syscall::Ctx;

/// `KERN_PROCARGS`.
pub const KERN_PROCARGS: i32 = 38;
/// `KERN_PROCARGS2`.
pub const KERN_PROCARGS2: i32 = 49;
/// `PATH_MAX`.
const PATH_MAX: u64 = 1024;
/// The marker `procargs` writes before the appended path.
const PATH_MARKER: u32 = 0xBFFF_0000;

pub(super) fn lookup(ctx: &Ctx<'_>, oid: &[i32], req: &mut Req) -> Option<Result<(), Errno>> {
    let [1, flavor @ (KERN_PROCARGS | KERN_PROCARGS2), tail @ ..] = oid else {
        return None;
    };
    let pid = tail.first().copied();
    if ctx.proc.config.host_services && pid != Some(ctx.proc.pid) {
        return None;
    }
    Some(if req.newptr != 0 {
        Err(Errno::EPERM)
    } else {
        pid.ok_or(Errno::EINVAL)
            .and_then(|pid| procargs(ctx, pid, *flavor == KERN_PROCARGS2, req))
    })
}

/// Padding that brings `n` to a multiple of 4 bytes.
fn pad4(n: u64) -> u64 {
    (4 - (n & 3)) & 3
}

/// `sysctl_procargsx`: `argc` first when
/// `argc_yes` (`procargs2`). The length the handler reports is both the
/// request's length and its cursor, as `sysctl_doprocargs` sets them.
fn procargs(ctx: &Ctx<'_>, pid: i32, argc_yes: bool, req: &mut Req) -> Result<(), Errno> {
    let place = req.oldptr;
    let mut buflen = if place != 0 { req.oldlen } else { 0 };
    if argc_yes {
        // A size_t: a buffer under the argc word wraps and is refused.
        buflen = buflen.wrapping_sub(4);
    }
    if place != 0 && (buflen == 0 || buflen > NCARGS as u64) {
        return Err(Errno::EINVAL);
    }
    let args = if pid == ctx.proc.pid {
        ProcessArguments::from_proc(ctx.proc)
    } else {
        ctx.proc
            .family
            .as_ref()
            .and_then(|family| family.process_arguments(pid))
            .ok_or(Errno::EINVAL)?
    };
    let mut length = args.length;
    if place == 0 && !args.restricted {
        report_size(req, length, argc_yes);
        return Ok(());
    }
    let caller_uid = ctx.proc.creds.1;
    if caller_uid != 0 && caller_uid != args.effective_uid {
        return Err(Errno::EINVAL);
    }
    let round = |n: u64| n.next_multiple_of(args.page_size);
    let arg_size = round(length);
    let mut area = vec![0; arg_size as usize];
    args.space
        .upgrade()
        .ok_or(Errno::EINVAL)?
        .read(args.stack_top - arg_size, &mut area)
        .map_err(|_| Errno::EIO)?;
    let start = arg_size - length;
    if args.restricted {
        length = argv_length(&area[start as usize..], args.count) as u64;
    }
    if place == 0 {
        report_size(req, length, argc_yes);
        return Ok(());
    }

    let end = start + length;
    let len = buflen.min(length);
    if buflen < length {
        // Reproduce the old page-rounded short copy, with zeroes in the
        // part of the returned slice beyond the bytes originally copied in.
        let zero_from = end.saturating_sub(round(buflen)) + buflen;
        area[zero_from as usize..end as usize].fill(0);
    }
    let data = &area[(end - len) as usize..end as usize];
    let size = if argc_yes {
        let _ = ctx.write(place, &args.count.to_le_bytes());
        ctx.write(place + 4, data)?;
        len + 4
    } else {
        ctx.write(place, data)?;
        len + append_path(ctx, place, buflen, len, data)?
    };
    req.oldlen = size;
    req.oldidx += size;
    Ok(())
}

fn report_size(req: &mut Req, length: u64, argc_yes: bool) {
    let size = (length + if argc_yes { 4 } else { PATH_MAX + 24 }).next_multiple_of(4);
    req.oldlen = size;
    req.oldidx += size;
}

/// Count the saved path, its alignment padding, and exactly argc strings.
/// Copy the rest of the string area only for unrestricted queries.
fn argv_length(area: &[u8], argc: u32) -> usize {
    let mut consumed = 0;
    for index in 0..=argc {
        let Some(end) = area[consumed..].iter().position(|&byte| byte == 0) else {
            return area.len();
        };
        consumed += end + 1;
        if index == 0 {
            consumed += area[consumed..]
                .iter()
                .take_while(|&&byte| byte == 0)
                .count();
        }
    }
    consumed
}

/// `procargs` appends the executable's path (the data's first string, at
/// most `PATH_MAX` bytes with its NUL) after a zero word, the marker, and
/// a zero word, and a zero word after it, when the buffer has room for all
/// of it word-aligned; returns the bytes added. Only the path's copy-out
/// can fail the call (the words are stored as `suword` stores them).
fn append_path(
    ctx: &Ctx<'_>,
    place: u64,
    buflen: u64,
    size: u64,
    data: &[u8],
) -> Result<u64, Errno> {
    if buflen <= size {
        return Ok(0);
    }
    let max_len = size.min(PATH_MAX);
    let mut path = 0;
    let limit = max_len.saturating_sub(1);
    while path < limit && data[path as usize] != 0 {
        path += 1;
    }
    if path < limit {
        path += 1;
    }
    let mut at = place + size;
    let align = pad4(at);
    let extra = pad4(path) + align + path + 16;
    if buflen & !3 < size + extra {
        return Ok(0);
    }
    at += align;
    for word in [0, PATH_MARKER, 0] {
        let _ = ctx.write(at, &word.to_le_bytes());
        at += 4;
    }
    ctx.write(at, &data[..path as usize])?;
    let _ = ctx.write(at + path, &0u32.to_le_bytes());
    Ok(extra)
}
