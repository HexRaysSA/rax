//! The null and zero devices of the guest namespace.

use super::harness::{ENTRY, process_with_profile};
use crate::abi::{DarwinAbi, Errno, tables::nr};
use crate::arch::Rv;
use crate::filesystem::Vfs;
use crate::host::AT_FDCWD;
use crate::io::*;
use crate::syscall::{
    Ctx,
    bsd::{self, file, path},
};
use rax_user_core::supplied_fs::{Device, Files};
use std::sync::Arc;

#[test]
fn native_null_device_has_guest_only_path_and_descriptor_semantics() {
    let files = Files::default();
    let supplied = files
        .with_file("/dev/null".into(), Arc::<[u8]>::from(&b"caller"[..]))
        .unwrap();
    assert_eq!(
        supplied
            .with_device(Device::Null)
            .unwrap()
            .read("/dev/null")
            .unwrap()
            .as_ref(),
        b"caller"
    );
    assert!(files.lookup("/dev/null").is_err());
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process_with_profile(abi, true);
        p.proc.vfs = Vfs::supplied(files.with_device(Device::Null).unwrap());
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let buffer = thread.cpu.sp() - 4096;
        let name = buffer + 512;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 5,
            pc: ENTRY,
        };
        ctx.write(name, b"/dev/null\0").unwrap();
        assert_eq!(
            path::faccessat(&mut ctx, AT_FDCWD, name, 6, 0),
            Ok(Rv::one(0))
        );
        assert_eq!(
            path::faccessat(&mut ctx, AT_FDCWD, name, 1, 0),
            Err(Errno::EACCES)
        );
        assert_eq!(
            path::openat(&mut ctx, AT_FDCWD, name, O_DIRECTORY, 0),
            Err(Errno::ENOTDIR)
        );
        assert_eq!(
            path::openat(&mut ctx, AT_FDCWD, name, O_CREAT | O_EXCL, 0),
            Err(Errno::EEXIST)
        );
        let fd = path::openat(&mut ctx, AT_FDCWD, name, O_RDWR, 0).unwrap().0 as i32;
        assert!(ctx.proc.fds.file(fd).unwrap().host_fd().is_none());
        assert_eq!(
            file::fcntl(&mut ctx, fd, file::cmd::F_GETFL, 0),
            Ok(Rv::one(O_RDWR.into()))
        );
        assert_eq!(path::stat64(&mut ctx, name, buffer), Ok(Rv::one(0)));
        let stat = ctx.read(buffer, 144).unwrap();
        assert_eq!(u16::from_le_bytes(stat[4..6].try_into().unwrap()), 0o020666);
        assert_eq!(
            u32::from_le_bytes(stat[24..28].try_into().unwrap()),
            0x0300_0002
        );
        assert_eq!(file::fstat64(&mut ctx, fd, buffer), Ok(Rv::one(0)));
        assert_eq!(ctx.read(buffer, 144).unwrap(), stat);
        assert_eq!(file::read(&mut ctx, fd, 1, 5, Some(-1)), Ok(Rv::one(0)));
        assert_eq!(file::write(&mut ctx, fd, 1, 5, None), Ok(Rv::one(5)));
        assert_eq!(file::write(&mut ctx, fd, 1, 7, Some(10)), Ok(Rv::one(7)));
        let duplicate = file::dup(&mut ctx, fd).unwrap().0 as i32;
        assert_eq!(file::lseek(&mut ctx, duplicate, 0, 1), Ok(Rv::one(5)));
        assert_eq!(file::lseek(&mut ctx, duplicate, 2, 2), Ok(Rv::one(2)));
        assert_eq!(file::lseek(&mut ctx, fd, 0, 1), Ok(Rv::one(2)));
        assert_eq!(file::lseek(&mut ctx, fd, 0, 3), Err(Errno::ENODEV));
        assert_eq!(file::lseek(&mut ctx, fd, 0, 4), Err(Errno::ENODEV));
        assert_eq!(
            file::ioctl(&mut ctx, fd, 0x4004_667f, buffer),
            Err(Errno::ENODEV)
        );
        ctx.write_u32(buffer, 1).unwrap();
        assert_eq!(
            file::ioctl(&mut ctx, fd, 0x8004_667d, buffer),
            Ok(Rv::one(0))
        );
        assert_eq!(
            file::ioctl(&mut ctx, fd, 0x8004_667e, buffer),
            Ok(Rv::one(0))
        );
        assert_eq!(
            file::fcntl(&mut ctx, duplicate, file::cmd::F_GETFL, 0),
            Ok(Rv::one((O_RDWR | O_ASYNC | O_NONBLOCK).into()))
        );
        ctx.write_u32(buffer, 0).unwrap();
        assert_eq!(
            file::ioctl(&mut ctx, duplicate, 0x8004_667d, buffer),
            Ok(Rv::one(0))
        );
        assert_eq!(
            file::fcntl(&mut ctx, fd, file::cmd::F_GETFL, 0),
            Ok(Rv::one((O_RDWR | O_NONBLOCK).into()))
        );
        let input = path::openat(&mut ctx, AT_FDCWD, name, O_RDONLY, 0)
            .unwrap()
            .0 as i32;
        assert_eq!(file::write(&mut ctx, input, 1, 5, None), Err(Errno::EBADF));
        let output = path::openat(&mut ctx, AT_FDCWD, name, O_WRONLY, 0)
            .unwrap()
            .0 as i32;
        assert_eq!(file::read(&mut ctx, output, 1, 5, None), Err(Errno::EBADF));
        ctx.write(name, b"/dev/null/..\0").unwrap();
        assert_eq!(
            path::openat(&mut ctx, AT_FDCWD, name, O_RDONLY, 0),
            Err(Errno::ENOTDIR)
        );
    }
}

#[test]
fn native_zero_device_reads_into_guest_memory_on_both_abis() {
    let files = Files::default()
        .with_device(Device::Zero)
        .unwrap()
        .with_device(Device::Null)
        .unwrap()
        .with_file("/regular".into(), Arc::from(&b"supplied"[..]))
        .unwrap();
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process_with_profile(abi, true);
        p.proc.vfs = Vfs::supplied(files.clone());
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let buffer = thread.cpu.sp() - 4096;
        let name = buffer + 512;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 5,
            pc: ENTRY,
        };
        ctx.write(name, b"/dev/zero\0").unwrap();
        let fd = path::openat(&mut ctx, AT_FDCWD, name, O_RDWR, 0).unwrap().0 as i32;
        assert!(ctx.proc.fds.file(fd).unwrap().host_fd().is_none());
        assert_eq!(file::fstat64(&mut ctx, fd, buffer), Ok(Rv::one(0)));
        let stat = ctx.read(buffer, 144).unwrap();
        assert_eq!(u16::from_le_bytes(stat[4..6].try_into().unwrap()), 0o020666);
        assert_eq!(
            u32::from_le_bytes(stat[24..28].try_into().unwrap()),
            0x0300_0003
        );

        ctx.write(buffer, &[0xa5; 12]).unwrap();
        assert_eq!(file::read(&mut ctx, fd, 1, 4, None), Err(Errno::EFAULT));
        assert_eq!(file::read(&mut ctx, fd, buffer, 4, None), Ok(Rv::one(4)));
        assert_eq!(
            file::read(&mut ctx, fd, buffer + 4, 4, Some(-1)),
            Ok(Rv::one(4))
        );
        assert_eq!(
            ctx.read(buffer, 12).unwrap(),
            [&[0; 8][..], &[0xa5; 4]].concat()
        );
        let duplicate = file::dup(&mut ctx, fd).unwrap().0 as i32;
        assert_eq!(file::lseek(&mut ctx, duplicate, 0, 1), Ok(Rv::one(4)));
        assert_eq!(file::write(&mut ctx, fd, 1, 5, None), Ok(Rv::one(5)));
        assert_eq!(file::lseek(&mut ctx, duplicate, 0, 1), Ok(Rv::one(9)));
        let args = |fd: i32, len: i64| [fd as u64, len as u64, 0, 0, 0, 0, 0, 0];
        for number in [nr::FSYNC, nr::FSYNC_NOCANCEL, nr::FDATASYNC] {
            assert_eq!(bsd::call(&mut ctx, number, &args(fd, 0)), Ok(Rv::one(0)));
        }
        assert_eq!(
            bsd::call(&mut ctx, nr::FTRUNCATE, &args(fd, 3)),
            Ok(Rv::one(0))
        );
        assert_eq!(
            bsd::call(&mut ctx, nr::FTRUNCATE, &args(fd, -1)),
            Err(Errno::EINVAL)
        );
        let readonly = path::openat(&mut ctx, AT_FDCWD, name, O_RDONLY, 0)
            .unwrap()
            .0 as i32;
        assert_eq!(
            bsd::call(&mut ctx, nr::FTRUNCATE, &args(readonly, 3)),
            Err(Errno::EINVAL)
        );
        ctx.write(name, b"/dev/null\0").unwrap();
        let null = path::openat(&mut ctx, AT_FDCWD, name, O_RDWR, 0).unwrap().0 as i32;
        assert_eq!(
            bsd::call(&mut ctx, nr::FSYNC, &args(null, 0)),
            Ok(Rv::one(0))
        );
        ctx.write(name, b"/regular\0").unwrap();
        let regular = path::openat(&mut ctx, AT_FDCWD, name, O_RDONLY, 0)
            .unwrap()
            .0 as i32;
        for number in [nr::FSYNC, nr::FSYNC_NOCANCEL, nr::FDATASYNC, nr::FTRUNCATE] {
            assert_eq!(
                bsd::call(&mut ctx, number, &args(regular, 3)),
                Err(Errno::EPERM)
            );
            assert_eq!(bsd::call(&mut ctx, number, &args(-1, 3)), Err(Errno::EPERM));
        }
    }
}
