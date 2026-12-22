//! `pthread` registration, creation and termination with user-lock waits.

use super::harness::{ENTRY, finish, process_with_profile};
use crate::abi::{DarwinAbi, Errno, tables::nr};
use crate::arch::Rv;
use crate::syscall::{Ctx, bsd};

#[test]
fn embedded_thread_registration_creation_and_ulock_wake_use_guest_state() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process_with_profile(abi, true);
        let (tid, mut thread) = p.proc.threads.pop_first().unwrap();
        let buf = thread.cpu.sp() - 1024;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: i64::from(nr::ULOCK_WAIT),
            pc: ENTRY,
        };
        ctx.write(buf, &[0; 56]).unwrap();
        ctx.write_u64(buf, 56).unwrap();
        assert!(
            bsd::call(
                &mut ctx,
                nr::BSDTHREAD_REGISTER,
                &[ENTRY, 0, 256, buf, 56, 0, 0, 0]
            )
            .is_ok()
        );
        assert_eq!(ctx.read_u64(buf + 16).unwrap(), 0x8ff);
        assert_eq!(
            bsd::call(&mut ctx, nr::THREAD_SELFID, &[0; 8]),
            Ok(Rv::one(tid))
        );
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::BSDTHREAD_CREATE,
                &[ENTRY, 0, buf - 256, buf + 128, 0x2100_0000, 0, 0, 0]
            ),
            Ok(Rv::one(buf + 128))
        );
        let (child_tid, mut child) = ctx.proc.threads.pop_first().unwrap();
        assert_ne!(child_tid, tid);
        assert_eq!(child.mach.suspend_count, 1);
        ctx.write_u32(buf, 7).unwrap();
        assert_eq!(
            bsd::call(&mut ctx, nr::ULOCK_WAIT, &[1, buf, 7, 0, 0, 0, 0, 0]),
            Err(Errno::ERESTART)
        );
        assert!(ctx.thread.wait.as_ref().unwrap().fds.is_empty());
        p.proc.threads.insert(tid, thread);
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut child,
            nr: i64::from(nr::ULOCK_WAKE),
            pc: ENTRY,
        };
        assert_eq!(
            bsd::call(&mut ctx, nr::ULOCK_WAKE, &[1, buf, 0, 0, 0, 0, 0, 0]),
            Ok(Rv::one(0))
        );
        assert!(ctx.proc.threads[&tid].woken);
        assert_eq!(
            bsd::call(&mut ctx, nr::BSDTHREAD_TERMINATE, &[0; 8]),
            Err(Errno::EJUSTRETURN)
        );
        assert!(ctx.thread.exited);
        let mut thread = p.proc.threads.remove(&tid).unwrap();
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: i64::from(nr::ULOCK_WAIT),
            pc: ENTRY,
        };
        assert_eq!(
            bsd::call(&mut ctx, nr::ULOCK_WAIT, &[1, buf, 7, 0, 0, 0, 0, 0]),
            Ok(Rv::one(0))
        );
        thread.wait = None;
        thread.resume = None;
        p.proc.threads.insert(tid, thread);
        finish(&mut p);
    }
}
