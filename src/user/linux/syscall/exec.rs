//! `execve` and `execveat` (`fs/exec.c`: `do_execveat_common`,
//! `alloc_bprm`, `do_open_execat`, `bprm_stack_limits`, `copy_strings`,
//! `exec_binprm`; `fs/binfmt_script.c`).
//!
//! Checks run in the kernel's order: the file name, then opening the file
//! for execution, then counting and copying the argument and environment
//! strings, then the binary handlers (a `#!` script names its interpreter,
//! up to five in a chain). Only a complete new image replaces the process
//! ([`commit_exec`](crate::user::linux::process::LinuxProcess::commit_exec)).
//!
//! A file readable only by its execute permission cannot be read on the
//! host, so it fails with `EACCES` where Linux runs it.

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Arc;

use crate::user::supplied_fs::Entry;

use super::super::abi::errno::Errno;
use super::super::abi::errno_table::*;
use super::super::exec::{self, BINPRM_BUF_SIZE, ImageRequest, ScriptError};
use super::super::fs::PATH_MAX;
use super::super::fsnotify::bits::IN_ACCESS;
use super::super::process::SpawnError;
use super::super::procfs::ProcEntry;
use super::path::{AT_EMPTY_PATH, AT_FDCWD, AT_SYMLINK_NOFOLLOW, Target, resolve_str};
use super::{Ctx, Outcome};

/// `MAX_ARG_STRLEN`: 32 pages, a string's length with its NUL.
const MAX_ARG_STRLEN: usize = 32 * 4096;
/// `MAX_ARG_STRINGS`.
const MAX_ARG_STRINGS: usize = 0x7fff_ffff;
/// `_STK_LIM`.
const STK_LIM: u64 = 8 << 20;
/// `ARG_MAX`: 32 pages of strings are always allowed.
const ARG_MAX: u64 = 32 * 4096;

/// A file opened for execution (`do_open_execat`).
struct ExecFile {
    /// Host path.
    host: Option<PathBuf>,
    /// Caller-supplied immutable bytes, if the file has no host backing.
    bytes: Option<std::sync::Arc<[u8]>>,
    /// Absolute guest path (`d_path`, for `/proc/self/exe`).
    guest: String,
    workspace: Option<Entry>,
}

/// Whether the caller may execute a file with `mode` owned by `uid`/`gid`
/// (`generic_permission` with `MAY_EXEC`; root needs one execute bit).
#[cfg(unix)]
fn may_exec(c: &Ctx<'_>, meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    let mode = meta.permissions().mode();
    let (euid, egid) = (c.p.creds.1, c.p.creds.3);
    if euid == 0 {
        return mode & 0o111 != 0;
    }
    let bits = if meta.uid() == euid {
        mode >> 6
    } else if meta.gid() == egid {
        mode >> 3
    } else {
        mode
    };
    bits & 1 != 0
}

/// `do_open_execat` for `path` relative to `dirfd`: the file must be a
/// regular file the caller may execute (`EACCES`).
fn open_exec(c: &Ctx<'_>, dirfd: i32, path: &str, flags: u32) -> Result<ExecFile, Errno> {
    let follow = flags & AT_SYMLINK_NOFOLLOW == 0;
    let target = if path.is_empty() {
        Target::Fd(c.p.fds.file(dirfd)?)
    } else {
        resolve_str(c, dirfd, path, follow)?
    };
    open_target(c, target, follow, 0)
}

fn open_target(c: &Ctx<'_>, target: Target, follow: bool, depth: u32) -> Result<ExecFile, Errno> {
    match target {
        Target::Proc(ProcEntry::Link(link), _) if follow && depth < 40 => {
            let next = resolve_str(c, AT_FDCWD, &link, true)?;
            open_target(c, next, true, depth + 1)
        }
        Target::Proc(ProcEntry::Link(_), _) => Err(Errno(ELOOP)),
        Target::Proc(ProcEntry::WorkspaceExecutable { file, target }, _) if follow => {
            open_target(c, Target::Supplied(file, target), true, depth)
        }
        Target::Proc(ProcEntry::WorkspaceExecutable { .. }, _) => Err(Errno(ELOOP)),
        Target::Proc(ProcEntry::Descriptor { file, .. }, _) if follow => {
            if file.ftype != super::super::fs::fd::FileType::Regular {
                return Err(Errno(EACCES));
            }
            open_target(c, Target::Fd(file), true, depth)
        }
        Target::Proc(ProcEntry::Descriptor { .. }, _) => Err(Errno(ELOOP)),
        Target::Supplied(entry, guest) => {
            if entry.is_dir() {
                return Err(Errno(EACCES));
            }
            Ok(ExecFile {
                host: None,
                bytes: Some(supplied_executable(c, &entry)?),
                guest,
                workspace: entry.workspace_file().is_some().then_some(entry),
            })
        }
        // Synthesized proc files are not executable.
        Target::Proc(..) => Err(Errno(EACCES)),
        Target::Fd(file) => {
            if let super::super::fs::fd::FileObject::Supplied(entry) = &file.object {
                if file.ftype != super::super::fs::fd::FileType::Regular {
                    return Err(Errno(EACCES));
                }
                return Ok(ExecFile {
                    host: None,
                    bytes: Some(supplied_executable(c, entry)?),
                    guest: super::super::procfs::file_path(c.p, &file),
                    workspace: entry.workspace_file().is_some().then(|| entry.clone()),
                });
            }
            if file.supplied_stat.is_some() {
                if file.ftype != super::super::fs::fd::FileType::Regular {
                    return Err(Errno(EACCES));
                }
                if let super::super::fs::fd::FileObject::Synthetic(bytes) = &file.object {
                    return Ok(ExecFile {
                        host: None,
                        bytes: Some(bytes.clone()),
                        guest: file.path.clone(),
                        workspace: None,
                    });
                }
                return Err(Errno(EACCES));
            }
            #[cfg(unix)]
            {
                let host = file.host_path.clone().ok_or(Errno(EACCES))?;
                check_exec(c, &host, true)?;
                Ok(ExecFile {
                    guest: c.p.vfs.guest_path_of(&host),
                    host: Some(host),
                    bytes: None,
                    workspace: None,
                })
            }
            #[cfg(not(unix))]
            Err(Errno(EPERM))
        }
        #[cfg(not(unix))]
        Target::Host { .. } => Err(Errno(EPERM)),
        #[cfg(unix)]
        Target::Host { guest: _, host } => {
            check_exec(c, &host, follow)?;
            let real = std::fs::canonicalize(&host).unwrap_or_else(|_| host.clone());
            Ok(ExecFile {
                guest: c.p.vfs.guest_path_of(&real),
                host: Some(host),
                bytes: None,
                workspace: None,
            })
        }
    }
}

fn supplied_executable(
    c: &Ctx<'_>,
    entry: &crate::user::supplied_fs::Entry,
) -> Result<Arc<[u8]>, Errno> {
    if let Some(file) = entry.workspace_file()
        && !file.permits(1, (c.p.creds.1, c.p.creds.3), &c.p.groups)
    {
        return Err(Errno(EACCES));
    }
    Ok(entry.bytes()?)
}

/// `may_open` with `MAY_EXEC`: a directory or other non-regular file is
/// `EACCES`, as is a file without execute permission; a symbolic link that
/// may not be followed is `ELOOP`.
#[cfg(unix)]
fn check_exec(c: &Ctx<'_>, host: &std::path::Path, follow: bool) -> Result<(), Errno> {
    let meta = if follow {
        std::fs::metadata(host)?
    } else {
        let m = std::fs::symlink_metadata(host)?;
        if m.file_type().is_symlink() {
            return Err(Errno(ELOOP));
        }
        m
    };
    if !meta.is_file() || !may_exec(c, &meta) {
        return Err(Errno(EACCES));
    }
    Ok(())
}

/// `get_user_arg_ptr`: entry `i` of a pointer array, a `compat_uptr_t`
/// for a 32-bit call.
fn arg_ptr(c: &Ctx<'_>, array: u64, i: usize) -> Result<u64, Errno> {
    if c.compat {
        c.read_u32(array + i as u64 * 4).map(u64::from)
    } else {
        c.read_u64(array + i as u64 * 8)
    }
}

/// `count`: the entries of a NULL-terminated pointer array (`EFAULT`,
/// `E2BIG`).
fn count(c: &Ctx<'_>, array: u64) -> Result<usize, Errno> {
    if array == 0 {
        return Ok(0);
    }
    let mut n = 0usize;
    loop {
        let p = arg_ptr(c, array, n)?;
        if p == 0 {
            return Ok(n);
        }
        if n >= MAX_ARG_STRINGS {
            return Err(Errno(E2BIG));
        }
        n += 1;
    }
}

/// `copy_strings`: `n` strings of a pointer array, each at most
/// `MAX_ARG_STRLEN` bytes with its NUL (`E2BIG`), charged against `room`.
fn copy_strings(c: &Ctx<'_>, array: u64, n: usize, room: &mut u64) -> Result<Vec<Vec<u8>>, Errno> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let p = arg_ptr(c, array, i)?;
        let s = match c.p.space.read_cstr(p, MAX_ARG_STRLEN - 1) {
            Ok(Some(s)) => s,
            Ok(None) => return Err(Errno(E2BIG)),
            Err(_) => return Err(Errno(EFAULT)),
        };
        charge(room, s.len())?;
        out.push(s);
    }
    Ok(out)
}

/// Charges a string and its NUL against the argument space.
fn charge(room: &mut u64, len: usize) -> Result<(), Errno> {
    *room = room.checked_sub(len as u64 + 1).ok_or(Errno(E2BIG))?;
    Ok(())
}

/// The `errno` of a failed image load.
fn load_errno(e: &SpawnError) -> Errno {
    Errno(match e {
        SpawnError::Unsupported(_) => ENOEXEC,
        SpawnError::Load(e) => e.errno(),
        SpawnError::Stack(super::super::stack::StackError::TooBig) => E2BIG,
        SpawnError::Stack(_) | SpawnError::Memory(_) => ENOMEM,
    })
}

/// `execve`.
pub fn execve(c: &mut Ctx<'_>, path: u64, argv: u64, envp: u64) -> Result<Outcome, Errno> {
    execveat(c, AT_FDCWD, path, argv, envp, 0)
}

/// `execveat` (`do_execveat_common`).
pub fn execveat(
    c: &mut Ctx<'_>,
    dirfd: i32,
    path: u64,
    argv: u64,
    envp: u64,
    flags: u32,
) -> Result<Outcome, Errno> {
    // getname / getname_flags: LOOKUP_EMPTY only with AT_EMPTY_PATH.
    let raw = c.read_cstr_raw(path, PATH_MAX - 1)?;
    if raw.is_empty() && flags & AT_EMPTY_PATH == 0 {
        return Err(Errno(ENOENT));
    }
    let name = c.p.vfs.executable_name(&raw)?;
    // alloc_bprm: the name the program sees (AT_EXECFN) and takes its
    // comm from.
    let by_fd = !(dirfd == AT_FDCWD || name.starts_with('/'));
    let (filename, comm_from_file) = if !by_fd {
        (name.clone(), false)
    } else if name.is_empty() {
        (format!("/dev/fd/{dirfd}"), true)
    } else {
        (format!("/dev/fd/{dirfd}/{name}"), false)
    };
    if flags & !(AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH) != 0 {
        return Err(Errno(EINVAL));
    }
    let mut file = open_exec(c, dirfd, &name, flags)?;
    // BINPRM_FLAGS_PATH_INACCESSIBLE: a name made from a close-on-exec
    // descriptor is gone once the program runs.
    let inaccessible = by_fd && c.p.fds.get(dirfd).is_ok_and(|f| f.cloexec);
    let argc = count(c, argv)?;
    let envc = count(c, envp)?;
    // bprm_stack_limits: a quarter of the stack (at most 3/4 of _STK_LIM,
    // at least ARG_MAX) holds the strings and their pointers, counted at
    // the kernel's sizeof(void *) whatever the caller's.
    let stack = c.p.rlimits[3].0;
    let limit = (STK_LIM / 4 * 3).min(stack / 4).max(ARG_MAX);
    let pointers = (argc.max(1) as u64 + envc as u64) * 8;
    if limit <= pointers {
        return Err(Errno(E2BIG));
    }
    let mut room = limit - pointers;
    charge(&mut room, filename.len())?;
    let env = copy_strings(c, envp, envc, &mut room)?;
    let mut args = copy_strings(c, argv, argc, &mut room)?;
    if args.is_empty() {
        // An empty argv gets "" as argv[0].
        charge(&mut room, 0)?;
        args.push(Vec::new());
    }
    // exec_binprm: up to five interpreter rewrites.
    let mut interp = filename.clone().into_bytes();
    let mut depth = 0;
    // open_exec: each file the handlers read is opened for execution.
    #[cfg(unix)]
    let mut opened = file
        .host
        .as_ref()
        .and_then(|host| super::notify::exec_open(c, host));
    let bytes: std::sync::Arc<[u8]> = loop {
        if depth > 5 {
            return Err(Errno(ELOOP));
        }
        depth += 1;
        let data: std::sync::Arc<[u8]> = match &file.bytes {
            Some(bytes) => bytes.clone(),
            None => std::fs::read(file.host.as_ref().expect("host executable has a path"))?.into(),
        };
        // prepare_binprm's read (and the handlers' after it).
        #[cfg(unix)]
        if let Some(t) = &opened {
            t.event(IN_ACCESS);
        }
        match exec::parse_script(&data[..data.len().min(BINPRM_BUF_SIZE)]) {
            Err(ScriptError::NotScript) => break data,
            Err(ScriptError::Bad) => return Err(Errno(ENOEXEC)),
            Ok((i_name, i_arg)) => {
                // The interpreter would not find the script.
                if inaccessible {
                    return Err(Errno(ENOENT));
                }
                // remove_arg_zero frees argv[0]'s space; the script's name,
                // the interpreter's argument, and its name are charged
                // (copy_string_kernel) and go in front.
                room += args.remove(0).len() as u64 + 1;
                charge(&mut room, interp.len())?;
                if let Some(a) = &i_arg {
                    charge(&mut room, a.len())?;
                }
                charge(&mut room, i_name.len())?;
                let mut front = vec![i_name.clone()];
                front.extend(i_arg);
                front.push(interp.clone());
                args.splice(0..0, front);
                interp = i_name.clone();
                let path = c.p.vfs.executable_name(&i_name)?;
                file = open_exec(c, AT_FDCWD, &path, 0)?;
                // load_script opens the interpreter, then exec_binprm
                // releases the script.
                #[cfg(unix)]
                {
                    let next = file
                        .host
                        .as_ref()
                        .and_then(|host| super::notify::exec_open(c, host));
                    drop(std::mem::replace(&mut opened, next));
                }
            }
        }
    };
    let comm = if comm_from_file {
        exec::comm_of(file.guest.as_bytes())
    } else {
        exec::comm_of(filename.as_bytes())
    };
    let request = ImageRequest {
        bytes,
        exe_path: file.guest.clone(),
        exe_host: file.host.clone(),
        execfn: filename.as_bytes(),
        comm,
        argv: &args,
        envp: &env,
        stack_limit: stack,
        arena_bytes: c.p.config.arena_bytes,
        cpu: &c.p.config.cpu,
        persona: c.p.persona,
    };
    let creds = c.p.creds;
    let mut image =
        exec::load_image(request, &c.p.vfs, creds, &mut c.p.entropy).map_err(|e| load_errno(&e))?;
    if let Some(entry) = file.workspace {
        image
            .keep
            .push(std::sync::Arc::new(exec::WorkspaceExecutable(entry)));
    }
    // load_elf_binary opens and reads the interpreter.
    let interp_path = image.mm.program.interp_path.clone();
    #[cfg(unix)]
    if let Some(p) = interp_path
        && c.p.vfs.supplied().is_none()
    {
        let host = c.p.vfs.host_path(&String::from_utf8_lossy(&p), true)?;
        if let Some(t) = super::notify::exec_open(c, &host) {
            t.event(IN_ACCESS);
            image.keep.push(t);
        }
    }
    #[cfg(unix)]
    if let Some(t) = opened {
        image.keep.insert(0, t);
    }
    Ok(Outcome::Exec(super::NewImage(Box::new(image))))
}
