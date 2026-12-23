//! Supplied-file mappings, page queries and advice.

use super::harness::{ENTRY, process, process_with_profile};
use crate::abi::{DarwinAbi, Errno, tables::nr};
use crate::arch::Rv;
use crate::fd::OpenFile;
use crate::memory;
use crate::syscall::{
    Ctx,
    bsd::{self, file},
    mem,
};
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn supplied_mmap_preserves_copy_on_write_eof_and_guest_page_granularity() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 197,
            pc: ENTRY,
        };
        let files = rax_user_core::supplied_fs::Files::new(BTreeMap::from([(
            "/data".into(),
            Arc::<[u8]>::from(&b"abcdef"[..]),
        )]))
        .unwrap();
        let (path, entry) = files.lookup("/data").unwrap();
        let fd = ctx
            .proc
            .fds
            .install(Arc::new(OpenFile::supplied(path, entry)), false, 0, 256)
            .unwrap();
        let page = ctx.proc.vm.page;
        let private = mem::mmap(
            &mut ctx,
            0,
            2 * page,
            memory::VM_PROT_WRITE,
            mem::MAP_PRIVATE | mem::MAP_UNIX03,
            fd,
            0,
        )
        .unwrap()
        .0;
        assert_eq!(ctx.read(private, 6).unwrap(), b"abcdef");
        assert_eq!(ctx.read(private + page - 1, 1).unwrap(), [0]);
        assert_eq!(ctx.read(private + page, 1), Err(Errno::EFAULT));
        ctx.write(private, b"z").unwrap();
        let shared = mem::mmap(
            &mut ctx,
            0,
            page,
            memory::VM_PROT_READ,
            mem::MAP_SHARED | mem::MAP_UNIX03,
            fd,
            0,
        )
        .unwrap()
        .0;
        assert_eq!(ctx.read(shared, 6).unwrap(), b"abcdef");
        assert_eq!(ctx.write(shared, b"x"), Err(Errno::EFAULT));
        assert_eq!(
            mem::mprotect(&mut ctx, shared, page, memory::VM_PROT_WRITE),
            Err(Errno::EACCES)
        );
        assert_eq!(
            mem::mmap(
                &mut ctx,
                0,
                page,
                memory::VM_PROT_WRITE,
                mem::MAP_SHARED | mem::MAP_UNIX03,
                fd,
                0
            ),
            Err(Errno::EACCES)
        );
        assert_eq!(
            mem::mmap(
                &mut ctx,
                0,
                page,
                memory::VM_PROT_READ,
                mem::MAP_PRIVATE | mem::MAP_UNIX03,
                fd,
                1
            ),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            mem::mmap(
                &mut ctx,
                0,
                u64::MAX,
                memory::VM_PROT_READ,
                mem::MAP_PRIVATE,
                fd,
                0
            ),
            Err(Errno::EINVAL)
        );
        assert_eq!(file::close(&mut ctx, fd), Ok(Rv::one(0)));
        assert_eq!(ctx.read(private, 6).unwrap(), b"zbcdef");
        assert_eq!(ctx.read(shared, 6).unwrap(), b"abcdef");
        assert_eq!(mem::munmap(&mut ctx, private, 2 * page), Ok(Rv::one(0)));
        assert_eq!(ctx.read(private, 1), Err(Errno::EFAULT));
    }
}

#[test]
fn embedded_vm_queries_and_advice_reject_rounding_overflow() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process_with_profile(abi, true);
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let buf = thread.cpu.sp() - 128;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 0,
            pc: ENTRY,
        };
        let page = ctx.proc.vm.page;
        let addr = bsd::call(
            &mut ctx,
            nr::MMAP,
            &[
                0,
                page,
                u64::from(memory::VM_PROT_READ | memory::VM_PROT_WRITE),
                u64::from(mem::MAP_PRIVATE | mem::MAP_ANON),
                u64::MAX,
                0,
                0,
                0,
            ],
        )
        .unwrap()
        .0;
        ctx.write(addr, b"data").unwrap();
        assert_eq!(
            bsd::call(&mut ctx, nr::MINCORE, &[addr, page, buf, 0, 0, 0, 0, 0]),
            Ok(Rv::one(0))
        );
        assert_ne!(ctx.read(buf, 1).unwrap()[0] & 1, 0);
        for call in [nr::MLOCK, nr::MUNLOCK, nr::MSYNC, nr::MSYNC_NOCANCEL] {
            assert_eq!(
                bsd::call(&mut ctx, call, &[addr, page, 0, 0, 0, 0, 0, 0]),
                Ok(Rv::one(0))
            );
        }
        assert_eq!(
            bsd::call(&mut ctx, nr::MINHERIT, &[addr, page, 2, 0, 0, 0, 0, 0]),
            Ok(Rv::one(0))
        );
        assert_eq!(
            bsd::call(&mut ctx, nr::MADVISE, &[addr, page, 11, 0, 0, 0, 0, 0]),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.read(addr, 4).unwrap(), [0; 4]);
        assert_eq!(
            bsd::call(&mut ctx, nr::MSYNC, &[addr, u64::MAX, 0, 0, 0, 0, 0, 0]),
            Err(Errno::EINVAL)
        );
        assert_eq!(
            bsd::call(&mut ctx, nr::MINCORE, &[u64::MAX, 0, buf, 0, 0, 0, 0, 0]),
            Err(Errno::ENOMEM)
        );
        for call in [nr::MLOCK, nr::MUNLOCK] {
            assert_eq!(
                bsd::call(&mut ctx, call, &[u64::MAX, 0, 0, 0, 0, 0, 0, 0]),
                Err(Errno::EINVAL)
            );
        }
    }
}
