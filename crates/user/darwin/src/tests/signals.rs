//! Signal masks, directed signals and the creation mask of one process.

use super::harness::{ENTRY, finish, process_with_profile};
use crate::abi::{DarwinAbi, Errno, tables::nr};
use crate::arch::Rv;
use crate::signal::{SIGABRT, SIGKILL, SIGUSR1, bit};
use crate::syscall::{Ctx, bsd};

#[cfg(unix)]
#[test]
fn a_process_that_ends_itself_with_a_payload_gets_the_signal() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process_with_profile(abi, false);
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let pid = p.proc.pid as u64;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 0,
            pc: ENTRY,
        };
        // The reason string is only for the report: a bad one changes nothing.
        assert_eq!(
            bsd::call(&mut ctx, nr::ABORT_WITH_PAYLOAD, &[6, 1, 0, 0, 1, 0, 0, 0]),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.thread.sig.pending, bit(SIGABRT));
        ctx.thread.sig.pending = 0;
        for none in [0, -1i32 as u64] {
            assert_eq!(
                bsd::call(
                    &mut ctx,
                    nr::TERMINATE_WITH_PAYLOAD,
                    &[none, 6, 1, 0, 0, 0, 0, 0]
                ),
                Err(Errno::EINVAL)
            );
        }
        assert_eq!(ctx.thread.sig.pending, 0);
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::TERMINATE_WITH_PAYLOAD,
                &[pid, 6, 1, 0, 0, 1, 0, 0]
            ),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.thread.sig.pending, bit(SIGKILL));
    }
}

#[test]
fn embedded_signals_and_creation_mask_are_process_local() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process_with_profile(abi, true);
        let other = process_with_profile(abi, true);
        let (tid, mut thread) = p.proc.threads.pop_first().unwrap();
        let buf = thread.cpu.sp() - 128;
        let port = thread.port;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 0,
            pc: ENTRY,
        };
        ctx.write_u32(buf, bit(SIGUSR1) | bit(SIGKILL)).unwrap();
        assert_eq!(
            bsd::call(&mut ctx, nr::PTHREAD_SIGMASK, &[1, buf, 0, 0, 0, 0, 0, 0]),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.thread.sig.mask, bit(SIGUSR1));
        assert_eq!(
            bsd::call(&mut ctx, nr::KILL, &[1001, 0, 0, 0, 0, 0, 0, 0]),
            Err(Errno::EPERM)
        );
        for pid in [1000i64, 0, -1, -1000] {
            assert_eq!(
                bsd::call(&mut ctx, nr::KILL, &[pid as u64, 0, 0, 0, 0, 0, 0, 0]),
                Ok(Rv::one(0))
            );
        }
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::PTHREAD_KILL,
                &[port as u64, SIGUSR1 as u64, 0, 0, 0, 0, 0, 0]
            ),
            Ok(Rv::one(0))
        );
        assert_eq!(
            bsd::call(&mut ctx, nr::SIGPENDING, &[buf + 4, 0, 0, 0, 0, 0, 0, 0]),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.read_u32(buf + 4).unwrap(), bit(SIGUSR1));
        assert_eq!(
            bsd::call(&mut ctx, nr::SIGWAIT, &[buf, buf + 8, 0, 0, 0, 0, 0, 0]),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.read_u32(buf + 8).unwrap(), SIGUSR1 as u32);
        assert_eq!(ctx.thread.sig.pending, 0);
        assert_eq!(
            bsd::call(&mut ctx, nr::UMASK, &[0o1077, 0, 0, 0, 0, 0, 0, 0]),
            Ok(Rv::one(0o022))
        );
        assert_eq!(ctx.proc.umask, 0o077);
        assert_eq!(other.proc.umask, 0o022);
        assert!(
            other
                .proc
                .threads
                .values()
                .all(|t| t.sig.pending == 0 && t.sig.mask == 0)
        );
        p.proc.threads.insert(tid, thread);
        finish(&mut p);
    }
}
