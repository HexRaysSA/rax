//! Darwin file system calls answered from a Linux host.
//!
//! A Darwin guest on Linux runs on a guest root (`rax-user --sysroot`), which
//! it sees as one APFS volume mounted at `/`; paths outside the root keep
//! their host mount points.

use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use crate::abi::Errno;
use crate::abi::types::Statfs;
use crate::filesystem::Vfs;

/// `MNT_RDONLY`, `MNT_LOCAL`, `MNT_ROOTFS`.
const MNT_RDONLY: u32 = 0x0001;
const MNT_LOCAL: u32 = 0x1000;
const MNT_ROOTFS: u32 = 0x4000;

/// `offsetof(struct direntry, d_name)`.
const DIRENT_NAME: usize = 21;

/// The path of the file open at host descriptor `fd`. `None` for a
/// descriptor without one (a pipe, a socket) and for an unlinked file.
pub(super) fn fd_path(fd: i32) -> Option<Vec<u8>> {
    use std::os::unix::fs::MetadataExt;
    let link = format!("/proc/self/fd/{fd}");
    let path = std::fs::read_link(&link).ok()?;
    if !path.is_absolute() {
        return None;
    }
    // Linux appends " (deleted)" to the name of an unlinked file, which can
    // also be the end of a real name: only the file itself tells.
    let named = std::fs::symlink_metadata(&path).ok()?;
    let open = std::fs::metadata(&link).ok()?;
    ((named.dev(), named.ino()) == (open.dev(), open.ino()))
        .then(|| path.as_os_str().as_bytes().to_vec())
}

/// Converts Linux `struct linux_dirent64` records to Darwin `struct
/// direntry` ones. Both begin with the inode and the seek offset. `None`
/// for a malformed record.
fn darwin_dirents(host: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(host.len() * 4 / 3);
    let mut rest = host;
    while !rest.is_empty() {
        let len = usize::from(u16::from_le_bytes(rest.get(16..18)?.try_into().ok()?));
        let record = rest.get(..len).filter(|record| record.len() > 19)?;
        let name = record[19..].split(|&byte| byte == 0).next()?;
        // XNU aligns records to 8 bytes, the terminating NUL included.
        let size = (DIRENT_NAME + name.len() + 1).next_multiple_of(8);
        let start = out.len();
        out.extend_from_slice(&record[..16]);
        out.extend_from_slice(&(size as u16).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        // The DT_* values are the same.
        out.push(record[18]);
        out.extend_from_slice(name);
        out.resize(start + size, 0);
        rest = &rest[len..];
    }
    Some(out)
}

/// Directory records for `getdirentries64` with room for `size` bytes, and
/// the directory's position before them.
pub fn dirents(fd: i32, size: usize) -> Result<(Vec<u8>, i64), Errno> {
    // SAFETY: lseek takes no pointers.
    let position = unsafe { libc::lseek(fd, 0, libc::SEEK_CUR) };
    if position < 0 {
        return Err(Errno::last());
    }
    // A Darwin record is at most 8 bytes longer than the Linux one, which has
    // at least 24: three quarters of the room always fit after conversion.
    let mut buf = vec![0u8; size.min(1 << 20) / 4 * 3];
    // SAFETY: getdents64 writes at most `buf.len()` bytes into `buf`.
    let n = unsafe { libc::syscall(libc::SYS_getdents64, fd, buf.as_mut_ptr(), buf.len()) };
    let n = super::check_size(n as isize)?;
    let records = darwin_dirents(&buf[..n]).ok_or(Errno::EIO)?;
    Ok((records, position))
}

/// Undoes the octal escapes of `/proc/self/mountinfo`.
fn unescape(field: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(field.len());
    let mut i = 0;
    while i < field.len() {
        let code = (field[i] == b'\\')
            .then(|| field.get(i + 1..i + 4))
            .flatten()
            .and_then(|digits| std::str::from_utf8(digits).ok())
            .and_then(|digits| u8::from_str_radix(digits, 8).ok());
        out.push(code.unwrap_or(field[i]));
        i += if code.is_some() { 4 } else { 1 };
    }
    out
}

/// The mount point, type, and source of the innermost mount in `table` (the
/// contents of `mountinfo`) that holds `path`.
fn mount_of(table: &[u8], path: &Path) -> Option<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    table
        .split(|&byte| byte == b'\n')
        .filter_map(|line| {
            let fields: Vec<&[u8]> = line.split(|&byte| byte == b' ').collect();
            let point = unescape(fields.get(4)?);
            let dash = fields.iter().position(|field| *field == b"-")?;
            Some((
                point,
                unescape(fields.get(dash + 1)?),
                unescape(fields.get(dash + 2)?),
            ))
        })
        .filter(|(point, ..)| path.starts_with(Path::new(std::ffi::OsStr::from_bytes(point))))
        // A later mount on the same point hides the earlier one.
        .max_by_key(|(point, ..)| point.len())
}

/// `fstatfs` on a host descriptor, as the guest's volume.
pub fn statfs(vfs: &Vfs, fd: i32) -> Result<Statfs, Errno> {
    let mut host = std::mem::MaybeUninit::<libc::statfs>::uninit();
    // SAFETY: fstatfs writes a complete struct on success.
    super::check(unsafe { libc::fstatfs(fd, host.as_mut_ptr()) })?;
    // SAFETY: fstatfs has succeeded.
    let host = unsafe { host.assume_init() };
    let mut mount_flags = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: fstatvfs writes a complete struct on success.
    super::check(unsafe { libc::fstatvfs(fd, mount_flags.as_mut_ptr()) })?;
    // SAFETY: fstatvfs has succeeded.
    let read_only = unsafe { mount_flags.assume_init() }.f_flag & libc::ST_RDONLY != 0;
    let device = super::fstat(fd)?.st_dev as i32;
    let path = fd_path(fd);
    let in_root = match (&vfs.root, &path) {
        (Some(_), Some(path)) => vfs.guest_path(path) != *path,
        _ => false,
    } || path.as_deref().is_some_and(|path| {
        // The root itself has no path below the root.
        vfs.root
            .as_ref()
            .and_then(|root| std::fs::canonicalize(root).ok())
            .is_some_and(|root| root.as_os_str().as_bytes() == path)
    });
    let mount = path.filter(|_| !in_root).and_then(|path| {
        let table = std::fs::read("/proc/self/mountinfo").ok()?;
        mount_of(&table, Path::new(std::ffi::OsStr::from_bytes(&path)))
    });
    let (mntonname, fstypename, mntfromname) =
        mount.unwrap_or_else(|| (b"/".to_vec(), b"apfs".to_vec(), b"/dev/disk1s1s1".to_vec()));
    Ok(Statfs {
        bsize: host.f_bsize as u32,
        iosize: host.f_bsize as i32,
        blocks: host.f_blocks as u64,
        bfree: host.f_bfree as u64,
        bavail: host.f_bavail as u64,
        files: host.f_files as u64,
        ffree: host.f_ffree as u64,
        fsid: [device, 0],
        flags: MNT_LOCAL
            | if read_only { MNT_RDONLY } else { 0 }
            | if mntonname == b"/" { MNT_ROOTFS } else { 0 },
        fstypename,
        mntonname,
        mntfromname,
        ..Default::default()
    })
}

/// `statfs` on a host path, as the guest's volume.
pub fn statfs_path(vfs: &Vfs, path: &std::ffi::CString) -> Result<Statfs, Errno> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    // SAFETY: `path` is NUL-terminated; O_PATH opens without access rights.
    let fd = super::check(unsafe { libc::open(path.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) })?;
    // SAFETY: `fd` is new and has no other owner.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    statfs(vfs, fd.as_raw_fd())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    fn directory(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rax-darwin-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::canonicalize(dir).unwrap()
    }

    #[test]
    fn descriptors_have_the_path_of_a_linked_file_only() {
        let dir = directory("fd-path");
        let path = dir.join("name (deleted)");
        let file = std::fs::File::create(&path).unwrap();
        assert_eq!(
            fd_path(file.as_raw_fd()).as_deref(),
            Some(path.as_os_str().as_bytes())
        );
        std::fs::remove_file(&path).unwrap();
        assert_eq!(fd_path(file.as_raw_fd()), None);
        let (reader, _writer) = std::io::pipe().unwrap();
        assert_eq!(fd_path(reader.as_raw_fd()), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn directory_records_convert_within_the_callers_room() {
        let dir = directory("dirents");
        let long = "n".repeat(255);
        let mut expected = vec![".".to_string(), "..".into(), "a".into(), long.clone()];
        for name in ["a", &long] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let file = std::fs::File::open(&dir).unwrap();
        let mut names = Vec::new();
        loop {
            let (records, _) = dirents(file.as_raw_fd(), 400).unwrap();
            assert!(records.len() <= 400);
            if records.is_empty() {
                break;
            }
            let mut rest = &records[..];
            while !rest.is_empty() {
                let size = usize::from(u16::from_le_bytes([rest[16], rest[17]]));
                let len = usize::from(u16::from_le_bytes([rest[18], rest[19]]));
                assert_eq!(size % 8, 0);
                assert_eq!(rest[DIRENT_NAME + len], 0);
                let name = &rest[DIRENT_NAME..DIRENT_NAME + len];
                names.push(String::from_utf8(name.to_vec()).unwrap());
                rest = &rest[size..];
            }
        }
        names.sort();
        expected.sort();
        assert_eq!(names, expected);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(darwin_dirents(&[0; 18]), None);
    }

    #[test]
    fn the_innermost_mount_holds_a_path() {
        let table = b"1 0 8:1 / / rw - ext4 /dev/sda1 rw\n\
            2 1 8:2 / /mnt/a\\040b rw shared:1 - btrfs /dev/sdb1 rw\n";
        let mount = |path: &str| mount_of(table, Path::new(path)).unwrap().0;
        assert_eq!(mount("/mnt/a b/file"), b"/mnt/a b");
        assert_eq!(mount("/mnt/a bc"), b"/");
    }

    #[test]
    fn the_guest_root_is_the_root_volume() {
        let dir = directory("statfs");
        std::fs::create_dir_all(dir.join("usr")).unwrap();
        let vfs = Vfs::new(Some(dir.clone()));
        for path in [dir.clone(), dir.join("usr")] {
            let path = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
            let volume = statfs_path(&vfs, &path).unwrap();
            assert_eq!(volume.mntonname, b"/");
            assert_eq!(volume.fstypename, b"apfs");
            assert_ne!(volume.blocks, 0);
        }
        let outside = statfs_path(&vfs, &c"/proc/self".to_owned()).unwrap();
        assert_eq!(outside.mntonname, b"/proc");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
