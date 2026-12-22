//! Descriptor calls on captured streams and supplied files.

use super::harness::{ENTRY, process};
use crate::abi::{DarwinAbi, Errno};
use crate::arch::Rv;
use crate::fd::{FdTable, OpenFile};
use crate::syscall::{Ctx, bsd::file};
use rax_user_core::console::{CapturedConsole, OutputStream};
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn embedded_descriptor_syscalls_use_guest_memory_and_preserve_failed_read_input() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        let console = CapturedConsole::new(b"input".to_vec(), 16).unwrap();
        p.proc.fds = FdTable::with_captured(console.clone());
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let buffer = thread.cpu.sp() - 64;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 3,
            pc: ENTRY,
        };
        assert_eq!(
            file::ioctl(&mut ctx, 0, 0x4004_667f, buffer),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.read_u32(buffer).unwrap(), 5);
        assert_eq!(file::ioctl(&mut ctx, 0, 0x4004_667f, 0), Err(Errno::EFAULT));
        ctx.write_u32(buffer, 1).unwrap();
        assert_eq!(
            file::ioctl(&mut ctx, 0, 0x8004_667e, buffer),
            Ok(Rv::one(0))
        );
        let input_alias = file::dup(&mut ctx, 0).unwrap().0 as i32;
        assert_eq!(
            file::fcntl(&mut ctx, input_alias, file::cmd::F_GETFL, 0),
            Ok(Rv::one(4))
        );
        assert_eq!(file::ioctl(&mut ctx, 0, 0x8004_667e, 0), Err(Errno::EFAULT));
        ctx.write_u32(buffer, 0).unwrap();
        assert_eq!(
            file::ioctl(&mut ctx, input_alias, 0x8004_667e, buffer),
            Ok(Rv::one(0))
        );
        assert_eq!(
            file::fcntl(&mut ctx, 0, file::cmd::F_GETFL, 0),
            Ok(Rv::one(0))
        );
        assert_eq!(file::ioctl(&mut ctx, 0, 0, buffer), Err(Errno::ENOTTY));
        assert_eq!(file::close(&mut ctx, input_alias), Ok(Rv::one(0)));
        assert_eq!(file::read(&mut ctx, 0, 0, 5, None), Err(Errno::EFAULT));
        assert_eq!(console.pending().unwrap().0, 5);
        assert_eq!(file::read(&mut ctx, 0, buffer, 5, None), Ok(Rv::one(5)));
        assert_eq!(ctx.read(buffer, 5).unwrap(), b"input");
        assert_eq!(file::write(&mut ctx, 1, buffer, 5, None), Ok(Rv::one(5)));
        let mut output = [0; 8];
        assert_eq!(console.drain(OutputStream::Stdout, &mut output).unwrap(), 5);
        assert_eq!(&output[..5], b"input");
        assert_eq!(file::read(&mut ctx, 1, buffer, 0, None), Err(Errno::EBADF));
        assert_eq!(file::write(&mut ctx, 0, buffer, 0, None), Err(Errno::EBADF));
        assert_eq!(file::lseek(&mut ctx, 0, 0, 0), Err(Errno::ESPIPE));
        assert_eq!(
            file::read(&mut ctx, 0, buffer, 1, Some(0)),
            Err(Errno::ESPIPE)
        );
        assert_eq!(file::read(&mut ctx, 0, buffer, 1, None), Ok(Rv::one(0)));
        assert_eq!(
            file::read(&mut ctx, 0, buffer, (i32::MAX as u64) + 1, None),
            Err(Errno::EINVAL)
        );
        let supplied = rax_user_core::supplied_fs::Files::new(BTreeMap::from([(
            "/data".into(),
            Arc::<[u8]>::from(&b"abcdef"[..]),
        )]))
        .unwrap();
        let (path, entry) = supplied.lookup("/data").unwrap();
        let fd = ctx
            .proc
            .fds
            .install(Arc::new(OpenFile::supplied(path, entry)), false, 0, 256)
            .unwrap();
        let duplicate = file::dup(&mut ctx, fd).unwrap().0 as i32;
        assert_eq!(file::read(&mut ctx, fd, buffer, 2, None), Ok(Rv::one(2)));
        assert_eq!(ctx.read(buffer, 2).unwrap(), b"ab");
        assert_eq!(
            file::read(&mut ctx, duplicate, buffer, 2, Some(4)),
            Ok(Rv::one(2))
        );
        assert_eq!(ctx.read(buffer, 2).unwrap(), b"ef");
        assert_eq!(file::lseek(&mut ctx, fd, 0, 1), Ok(Rv::one(2)));
        assert_eq!(
            file::read(&mut ctx, duplicate, buffer, 2, None),
            Ok(Rv::one(2))
        );
        assert_eq!(ctx.read(buffer, 2).unwrap(), b"cd");
        assert_eq!(
            file::ioctl(&mut ctx, fd, 0x4004_667f, buffer),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.read_u32(buffer).unwrap(), 2);
        assert_eq!(
            file::write(&mut ctx, fd, buffer, 1, None),
            Err(Errno::EBADF)
        );
    }
}

#[test]
fn embedded_vectored_io_preserves_offsets_limits_and_partial_prefixes() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        let console = CapturedConsole::new(b"xyz".to_vec(), 3).unwrap();
        p.proc.fds = FdTable::with_captured(console.clone());
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let buffer = thread.cpu.sp() - 256;
        let iov = buffer + 128;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 120,
            pc: ENTRY,
        };
        let supplied = rax_user_core::supplied_fs::Files::new(BTreeMap::from([(
            "/data".into(),
            Arc::<[u8]>::from(&b"abcdef"[..]),
        )]))
        .unwrap();
        let (path, entry) = supplied.lookup("/data").unwrap();
        let fd = ctx
            .proc
            .fds
            .install(Arc::new(OpenFile::supplied(path, entry)), false, 0, 256)
            .unwrap();
        let vectors = [buffer, 2, buffer + 16, 2]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect::<Vec<_>>();
        ctx.write(iov, &vectors).unwrap();
        assert_eq!(file::readv(&mut ctx, fd, iov, 2, Some(1)), Ok(Rv::one(4)));
        assert_eq!(ctx.read(buffer, 2).unwrap(), b"bc");
        assert_eq!(ctx.read(buffer + 16, 2).unwrap(), b"de");
        assert_eq!(file::lseek(&mut ctx, fd, 0, 1), Ok(Rv::one(0)));
        assert_eq!(file::readv(&mut ctx, fd, iov, 2, None), Ok(Rv::one(4)));
        assert_eq!(file::lseek(&mut ctx, fd, 0, 1), Ok(Rv::one(4)));
        assert_eq!(file::writev(&mut ctx, 1, iov, 2, None), Ok(Rv::one(2)));
        let mut output = [0; 4];
        assert_eq!(console.drain(OutputStream::Stdout, &mut output).unwrap(), 2);
        assert_eq!(&output[..2], b"ab");
        assert_eq!(file::readv(&mut ctx, fd, iov, -1, None), Err(Errno::EINVAL));
        assert_eq!(
            file::readv(&mut ctx, fd, iov, 1025, None),
            Err(Errno::EINVAL)
        );
        assert_eq!(file::readv(&mut ctx, 1, 0, 0, None), Err(Errno::EBADF));
        // Native writev rejects an empty array before descriptor lookup.
        assert_eq!(file::writev(&mut ctx, 0, 0, 0, None), Err(Errno::EINVAL));
        assert_eq!(
            file::readv(&mut ctx, 0, iov, 2, Some(0)),
            Err(Errno::ESPIPE)
        );
        ctx.write_u64(iov + 16, 0).unwrap();
        assert_eq!(file::readv(&mut ctx, 0, iov, 2, None), Ok(Rv::one(2)));
        assert_eq!(ctx.read(buffer, 2).unwrap(), b"xy");
        assert_eq!(console.pending().unwrap().0, 1);
        ctx.write_u64(iov + 8, i32::MAX as u64).unwrap();
        assert_eq!(file::readv(&mut ctx, 0, iov, 2, None), Err(Errno::EINVAL));
        assert_eq!(console.pending().unwrap().0, 1);
    }
}
