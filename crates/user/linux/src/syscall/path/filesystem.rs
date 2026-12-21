//! Guest mount tables and filesystem statistics.

use super::*;
use crate::abi::types::Kstatfs;

/// `EXT4_SUPER_MAGIC`, reported for host file systems.
const EXT4_SUPER_MAGIC: u64 = 0xEF53;
/// `PROC_SUPER_MAGIC`.
const PROC_SUPER_MAGIC: u64 = 0x9fa0;
/// `RAMFS_MAGIC` (`include/uapi/linux/magic.h`), mounted read-only here.
const RAMFS_MAGIC: u64 = 0x8584_58f6;
const TMPFS_MAGIC: u64 = 0x0102_1994;
pub(super) const SHM_DEVICE_MINOR: u32 = 0x70;
/// `PIPEFS_MAGIC` for guest-owned anonymous pipes.
const PIPEFS_MAGIC: u64 = 0x5049_5045;
const SOCKFS_MAGIC: u64 = 0x534f_434b;
/// `ST_VALID` (`f_flags` is meaningful).
const ST_VALID: u64 = 0x20;

/// Render the guest's visible mounts without consulting a host mount table.
pub(super) fn mount_table(files: &rax_user_core::supplied_fs::Files, table: MountTable) -> Vec<u8> {
    use crate::fdinfo::mnt;
    use std::fmt::Write as _;

    let mut out = String::new();
    let mut append = |id, parent, device: (u32, u32), path, kind, options| {
        let (major, minor) = device;
        match table {
            MountTable::Mountinfo => writeln!(
                out,
                "{id} {parent} {major}:{minor} / {path} {options} - {kind} {kind} {options}"
            ),
            MountTable::Mounts => writeln!(out, "{kind} {path} {kind} {options} 0 0"),
        }
        .expect("writing to a String");
    };
    append(mnt::ROOT, 0, (0, 0), "/", "ramfs", "ro");
    if files.lookup("/proc").is_err() {
        append(
            mnt::PROC,
            mnt::ROOT,
            (0, procfs::PROC_DEV_MINOR),
            "/proc",
            "proc",
            "rw",
        );
    }
    for (path, id, kind) in [
        ("/tmp", mnt::WORKSPACE, "ramfs"),
        ("/dev/shm", mnt::DEV_SHM, "tmpfs"),
    ] {
        let Ok((resolved, entry)) = files.lookup(path) else {
            continue;
        };
        if resolved == path && entry.workspace_directory().is_some() {
            let stat = supplied_stat(&entry);
            append(
                id,
                mnt::ROOT,
                (stat.dev_major, stat.dev_minor),
                path,
                kind,
                "rw",
            );
        }
    }
    out.into_bytes()
}

/// `struct kstatfs` of a file system of magic `kind`.
#[cfg(unix)]
fn kstatfs(kind: u64, st: &crate::host::FsStats) -> Kstatfs {
    Kstatfs {
        kind,
        bsize: st.bsize,
        blocks: st.blocks,
        bfree: st.bfree,
        bavail: st.bavail,
        files: st.files,
        ffree: st.ffree,
        fsid: [0, 0],
        namelen: st.namemax,
        frsize: st.frsize,
        flags: ST_VALID | (st.flags & 0x3),
    }
}

/// The statistics of a synthesized file system.
fn synthetic_fs(kind: u64) -> Kstatfs {
    Kstatfs {
        kind,
        bsize: 4096,
        frsize: 4096,
        namelen: 255,
        flags: ST_VALID,
        ..Default::default()
    }
}

fn supplied_statfs(
    c: &Ctx<'_>,
    entry: Option<&rax_user_core::supplied_fs::Entry>,
) -> Result<Kstatfs, Errno> {
    let (kind, volume_id) = if entry.is_some_and(Entry::is_linux_shared_memory) {
        (TMPFS_MAGIC, SHM_DEVICE_MINOR)
    } else {
        (RAMFS_MAGIC, 0x524158)
    };
    let mut stat = synthetic_fs(kind);
    if !entry.is_some_and(|entry| entry.workspace_mode().is_some()) {
        stat.flags |= 1; // ST_RDONLY
        return Ok(stat);
    }
    let capacity = c.p.vfs.supplied().ok_or(Errno(EIO))?.workspace_capacity()?;
    stat.blocks = capacity.bytes_total / stat.bsize;
    stat.bfree = capacity.bytes_available / stat.bsize;
    stat.bavail = stat.bfree;
    stat.files = capacity.nodes_total;
    stat.ffree = capacity.nodes_available;
    stat.fsid = [volume_id, 0];
    Ok(stat)
}

/// `user_statfs`: the statistics of the file system holding `path`.
pub(in crate::syscall) fn statfs_path(c: &mut Ctx<'_>, path: u64) -> Result<Kstatfs, Errno> {
    match resolve(c, AT_FDCWD, path, 0, true)? {
        Target::Supplied(entry, _) => supplied_statfs(c, Some(&entry)),
        Target::Proc(ProcEntry::WorkspaceExecutable { file, .. }, _) => {
            supplied_statfs(c, Some(&file))
        }
        Target::Proc(ProcEntry::Descriptor { file, .. }, _) => match &file.object {
            FileObject::Supplied(entry) if file.supplied_stat.is_some() => {
                supplied_statfs(c, Some(entry))
            }
            FileObject::GuestPipe(_) => Ok(synthetic_fs(PIPEFS_MAGIC)),
            FileObject::GuestSocket(_) => Ok(synthetic_fs(SOCKFS_MAGIC)),
            _ => Ok(synthetic_fs(PROC_SUPER_MAGIC)),
        },
        Target::Proc(..) => Ok(synthetic_fs(PROC_SUPER_MAGIC)),
        #[cfg(not(unix))]
        Target::Host { .. } => Err(Errno(EPERM)),
        #[cfg(unix)]
        Target::Host { host, .. } => Ok(kstatfs(EXT4_SUPER_MAGIC, &crate::host::statvfs(&host)?)),
        Target::Fd(_) => Err(Errno(ENOENT)),
    }
}

/// `fd_statfs`: the statistics of the file system holding `fd`'s file.
pub(in crate::syscall) fn statfs_fd(c: &Ctx<'_>, fd: i32) -> Result<Kstatfs, Errno> {
    let file = c.p.fds.file(fd)?;
    if file.supplied_stat.is_some() {
        let entry = match &file.object {
            FileObject::Supplied(entry) => Some(entry),
            _ => None,
        };
        return supplied_statfs(c, entry);
    }
    Ok(match &file.host_path {
        #[cfg(unix)]
        Some(h) => kstatfs(EXT4_SUPER_MAGIC, &crate::host::statvfs(h)?),
        #[cfg(not(unix))]
        Some(_) => return Err(Errno(EPERM)),
        None if crate::syscall::pidfd::target_of(&file).is_some() => {
            synthetic_fs(crate::syscall::pidfd::PID_FS_MAGIC)
        }
        None if matches!(file.object, FileObject::GuestPipe(_)) => synthetic_fs(PIPEFS_MAGIC),
        None if matches!(file.object, FileObject::GuestSocket(_)) => synthetic_fs(SOCKFS_MAGIC),
        None => synthetic_fs(PROC_SUPER_MAGIC),
    })
}

/// `statfs` (`struct statfs`, 120 bytes on every 64-bit ABI).
pub fn statfs(c: &mut Ctx<'_>, path: u64, buf: u64) -> SysResult {
    let k = statfs_path(c, path)?;
    c.write_mem(buf, &k.encode())?;
    Ok(0)
}

/// `fstatfs`.
pub fn fstatfs(c: &mut Ctx<'_>, fd: i32, buf: u64) -> SysResult {
    let k = statfs_fd(c, fd)?;
    c.write_mem(buf, &k.encode())?;
    Ok(0)
}
