//! Path lookup, metadata and symbolic links in the supplied namespace.

use super::harness::{ENTRY, process};
use crate::abi::{DarwinAbi, Errno};
use crate::arch::Rv;
use crate::fd::FdTable;
use crate::filesystem::Vfs;
use crate::host::{AT_FDCWD, AT_SYMLINK_NOFOLLOW, AT_SYMLINK_NOFOLLOW_ANY};
use crate::io::*;
use crate::syscall::{
    Ctx,
    bsd::{file, path},
};
use rax_user_core::supplied_fs::Files;
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn supplied_openat_metadata_and_flags_use_only_the_guest_namespace() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        p.proc.vfs = Vfs::supplied(
            Files::new(BTreeMap::from([(
                "/dir/data".into(),
                Arc::<[u8]>::from(&b"abcdef"[..]),
            )]))
            .unwrap(),
        );
        p.proc.cwd = b"/dir".to_vec();
        p.proc.fds = FdTable::new();
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let buffer = thread.cpu.sp() - 4096;
        let name = buffer + 2048;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 5,
            pc: ENTRY,
        };
        ctx.write(name, b"data\0").unwrap();
        let fd = path::openat(&mut ctx, AT_FDCWD, name, O_CLOEXEC, 0)
            .unwrap()
            .0 as i32;
        assert!(ctx.proc.fds.file(fd).unwrap().host_fd().is_none());
        assert_eq!(
            file::fcntl(&mut ctx, fd, file::cmd::F_GETFD, 0),
            Ok(Rv::one(1))
        );
        assert_eq!(
            file::fcntl(&mut ctx, fd, file::cmd::F_GETFL, 0),
            Ok(Rv::one(0))
        );
        assert_eq!(
            file::fcntl(
                &mut ctx,
                fd,
                file::cmd::F_SETFL,
                (O_NONBLOCK | O_WRONLY) as u64
            ),
            Ok(Rv::one(0))
        );
        assert_eq!(
            file::fcntl(&mut ctx, fd, file::cmd::F_GETFL, 0),
            Ok(Rv::one(O_NONBLOCK as u64))
        );
        assert_eq!(file::fstat64(&mut ctx, fd, buffer), Ok(Rv::one(0)));
        let stat = ctx.read(buffer, 144).unwrap();
        assert_eq!(u16::from_le_bytes(stat[4..6].try_into().unwrap()), 0o100555);
        assert_eq!(u64::from_le_bytes(stat[96..104].try_into().unwrap()), 6);
        assert_eq!(path::stat64(&mut ctx, name, buffer), Ok(Rv::one(0)));
        assert_eq!(ctx.read(buffer, 144).unwrap(), stat);
        assert_eq!(
            file::fcntl(&mut ctx, fd, file::cmd::F_GETPATH, buffer),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.read(buffer, 10).unwrap(), b"/dir/data\0");
        for (flags, error) in [
            (O_WRONLY, Errno::EROFS),
            (O_TRUNC, Errno::EROFS),
            (O_CREAT | O_EXCL, Errno::EEXIST),
            (O_DIRECTORY, Errno::ENOTDIR),
        ] {
            assert_eq!(path::openat(&mut ctx, AT_FDCWD, name, flags, 0), Err(error));
        }
        assert_eq!(ctx.proc.fds.len(), 1);
        assert_eq!(path::openat(&mut ctx, fd, name, 0, 0), Err(Errno::ENOTDIR));
        ctx.write(name, b".\0").unwrap();
        let dirfd = path::openat(&mut ctx, AT_FDCWD, name, O_DIRECTORY, 0)
            .unwrap()
            .0 as i32;
        assert_eq!(
            file::read(&mut ctx, dirfd, buffer, 1, None),
            Err(Errno::EISDIR)
        );
        ctx.write(name, b"data\0").unwrap();
        let relative = path::openat(&mut ctx, dirfd, name, 0, 0).unwrap().0 as i32;
        assert_eq!(
            file::read(&mut ctx, relative, buffer, 6, None),
            Ok(Rv::one(6))
        );
        assert_eq!(ctx.read(buffer, 6).unwrap(), b"abcdef");
        ctx.write(name, b"/dir/data\0").unwrap();
        assert!(path::openat(&mut ctx, -99, name, 0, 0).is_ok());
        ctx.write(name, b"data/..\0").unwrap();
        assert_eq!(
            path::openat(&mut ctx, AT_FDCWD, name, 0, 0),
            Err(Errno::ENOTDIR)
        );
        ctx.write(name, b"/not-supplied\0").unwrap();
        assert_eq!(
            path::openat(&mut ctx, AT_FDCWD, name, 0, 0),
            Err(Errno::ENOENT)
        );
        assert_eq!(
            path::openat(&mut ctx, AT_FDCWD, name, O_CREAT, 0),
            Err(Errno::EROFS)
        );
        let host_cwd = std::env::current_dir().unwrap();
        ctx.write(name, b"/dir/data\0").unwrap();
        assert_eq!(
            path::faccessat(&mut ctx, AT_FDCWD, name, 5, 0),
            Ok(Rv::one(0))
        );
        assert_eq!(
            path::faccessat(&mut ctx, AT_FDCWD, name, 2, 0),
            Err(Errno::EROFS)
        );
        assert_eq!(
            path::faccessat(&mut ctx, AT_FDCWD, name, 8, 0),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            path::readlinkat(&mut ctx, AT_FDCWD, name, buffer, 32),
            Err(Errno::EINVAL)
        );
        assert_eq!(path::chdir(&mut ctx, name), Err(Errno::ENOTDIR));
        assert_eq!(path::fchdir(&mut ctx, fd), Err(Errno::ENOTDIR));
        assert_eq!(ctx.proc.cwd, b"/dir");
        ctx.write(name, b"/dir/..\0").unwrap();
        assert_eq!(path::chdir(&mut ctx, name), Ok(Rv::one(0)));
        assert_eq!(ctx.proc.cwd, b"/");
        ctx.write(name, b"dir/data\0").unwrap();
        assert!(path::openat(&mut ctx, AT_FDCWD, name, 0, 0).is_ok());
        assert_eq!(path::fchdir(&mut ctx, dirfd), Ok(Rv::one(0)));
        assert_eq!(ctx.proc.cwd, b"/dir");
        ctx.write(name, b"/not-supplied\0").unwrap();
        assert_eq!(
            path::readlinkat(&mut ctx, AT_FDCWD, name, buffer, 32),
            Err(Errno::ENOENT)
        );
        assert_eq!(path::chdir(&mut ctx, name), Err(Errno::ENOENT));
        assert_eq!(ctx.proc.cwd, b"/dir");
        assert_eq!(std::env::current_dir().unwrap(), host_cwd);
    }
}

#[test]
fn supplied_symlink_syscalls_follow_only_the_guest_namespace() {
    let files = Files::default()
        .with_file("/bin/dash".into(), Arc::from(b"guest".as_slice()))
        .unwrap()
        .with_native_symlink("/private/var/select/sh", "/bin/dash")
        .unwrap()
        .with_native_symlink("/alias", "/private/var/select")
        .unwrap()
        .with_native_symlink("/unsupplied", "/bin/cat")
        .unwrap()
        .with_native_symlink("/loop", "/loop")
        .unwrap();
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        p.proc.vfs = Vfs::supplied(files.clone());
        p.proc.fds = FdTable::new();
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let buffer = thread.cpu.sp() - 4096;
        let name = buffer + 2048;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 58,
            pc: ENTRY,
        };
        ctx.write(name, b"/alias\0").unwrap();
        let dirfd = path::openat(&mut ctx, AT_FDCWD, name, O_DIRECTORY, 0)
            .unwrap()
            .0 as i32;
        ctx.write(name, b"sh\0").unwrap();
        ctx.write(buffer, &[0xa5; 16]).unwrap();
        assert_eq!(
            path::readlinkat(&mut ctx, dirfd, name, buffer, 4),
            Ok(Rv::one(4))
        );
        assert_eq!(ctx.read(buffer, 5).unwrap(), b"/bin\xa5");
        assert_eq!(
            path::readlinkat(&mut ctx, dirfd, name, 0, 0),
            Ok(Rv::one(0))
        );
        assert_eq!(
            path::readlinkat(&mut ctx, dirfd, name, 0, 1),
            Err(Errno::EFAULT)
        );
        assert_eq!(
            path::readlinkat(&mut ctx, dirfd, name, buffer, i32::MAX as u64),
            Ok(Rv::one(9))
        );
        assert_eq!(
            path::readlinkat(&mut ctx, dirfd, name, buffer, i32::MAX as u64 + 1),
            Err(Errno::EINVAL)
        );
        assert_eq!(ctx.read(buffer, 10).unwrap(), b"/bin/dash\xa5");
        assert_eq!(
            path::readlinkat(&mut ctx, -99, name, buffer, 10),
            Err(Errno::EBADF)
        );

        for (flags, mode, size) in [
            (0, 0o100000, 5),
            (AT_SYMLINK_NOFOLLOW, 0o120000, 9),
            (AT_SYMLINK_NOFOLLOW_ANY, 0o120000, 9),
        ] {
            assert_eq!(
                path::fstatat64(&mut ctx, dirfd, name, buffer, flags),
                Ok(Rv::one(0))
            );
            let stat = ctx.read(buffer, 144).unwrap();
            assert_eq!(
                u16::from_le_bytes(stat[4..6].try_into().unwrap()) & 0o170000,
                mode
            );
            assert_eq!(u64::from_le_bytes(stat[96..104].try_into().unwrap()), size);
        }

        assert_eq!(
            path::openat(&mut ctx, dirfd, name, O_NOFOLLOW, 0),
            Err(Errno::ELOOP)
        );
        assert_eq!(
            path::openat(&mut ctx, dirfd, name, O_CREAT | O_EXCL, 0),
            Err(Errno::EEXIST)
        );
        let fd = path::openat(&mut ctx, dirfd, name, O_RDONLY, 0).unwrap().0 as i32;
        assert_eq!(file::read(&mut ctx, fd, buffer, 5, None), Ok(Rv::one(5)));
        assert_eq!(ctx.read(buffer, 5).unwrap(), b"guest");
        assert_eq!(
            path::faccessat(&mut ctx, dirfd, name, 0, AT_SYMLINK_NOFOLLOW_ANY),
            Ok(Rv::one(0))
        );
        ctx.write(name, b"/alias/sh\0").unwrap();
        assert_eq!(
            path::faccessat(&mut ctx, AT_FDCWD, name, 0, AT_SYMLINK_NOFOLLOW_ANY),
            Err(Errno::ELOOP)
        );
        assert_eq!(
            path::fstatat64(&mut ctx, AT_FDCWD, name, buffer, AT_SYMLINK_NOFOLLOW_ANY),
            Err(Errno::ELOOP)
        );
        assert_eq!(
            path::openat(&mut ctx, AT_FDCWD, name, O_NOFOLLOW_ANY, 0),
            Err(Errno::ELOOP)
        );
        ctx.write(name, b"/alias/sh/\0").unwrap();
        assert_eq!(
            path::readlinkat(&mut ctx, AT_FDCWD, name, buffer, 9),
            Err(Errno::ENOTDIR)
        );

        ctx.write(name, b"/unsupplied\0").unwrap();
        assert_eq!(
            path::readlinkat(&mut ctx, AT_FDCWD, name, buffer, 9),
            Ok(Rv::one(8))
        );
        assert_eq!(ctx.read(buffer, 8).unwrap(), b"/bin/cat");
        assert_eq!(path::stat64(&mut ctx, name, buffer), Err(Errno::ENOENT));
        ctx.write(name, b"/loop\0").unwrap();
        assert_eq!(path::stat64(&mut ctx, name, buffer), Err(Errno::ELOOP));
        assert_eq!(path::lstat64(&mut ctx, name, buffer), Ok(Rv::one(0)));
    }
}
