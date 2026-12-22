//! `proc_info` answers for the guest process.

use super::harness::{ENTRY, process_with_profile};
use crate::abi::{DarwinAbi, Errno, tables::nr};
use crate::arch::Rv;
use crate::syscall::{Ctx, bsd};

#[test]
fn embedded_proc_info_reports_only_the_guest_process_identity() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut process = process_with_profile(abi, true);
        let uuid = *b"guest-image-uuid";
        process.proc.program.main.uuid = Some(uuid);
        let pid = process.proc.pid as u64;
        let version = u64::from(process.proc.audit[7]);
        let unique_id = (version << 32) | pid;
        let (_, mut thread) = process.proc.threads.pop_first().unwrap();
        let buf = thread.cpu.sp() - 1024;
        let mut ctx = Ctx {
            proc: &mut process.proc,
            thread: &mut thread,
            nr: 0,
            pc: ENTRY,
        };
        let sentinel = [0xa5; 64];
        let mut expected = sentinel;
        expected[..16].copy_from_slice(&uuid);
        expected[16..24].copy_from_slice(&unique_id.to_le_bytes());
        expected[24..32].fill(0);
        expected[32..36].copy_from_slice(&(version as u32).to_le_bytes());
        expected[36..56].fill(0);
        for (number, args) in [
            (nr::PROC_INFO, [2, pid, 17, 1, buf, 64, 0, 0]),
            (
                nr::PROC_INFO_EXTENDED_ID,
                [2, pid, 17, 1, version, 1, buf, 56],
            ),
            (
                nr::PROC_INFO_EXTENDED_ID,
                [2, pid, 17, 2, unique_id, 0, buf, 64],
            ),
        ] {
            ctx.write(buf, &sentinel).unwrap();
            assert_eq!(
                bsd::call(&mut ctx, number, &args),
                Ok(Rv::one(56)),
                "{abi:?}"
            );
            assert_eq!(ctx.read(buf, 64).unwrap(), expected, "{abi:?}");
        }

        // PROC_INFO_CALL_LISTPIDS / PROC_ALL_PIDS enumerates the closed family.
        ctx.write(buf, &sentinel).unwrap();
        assert_eq!(
            bsd::call(&mut ctx, nr::PROC_INFO, &[1, 1, 0, 0, buf, 64, 0, 0]),
            Ok(Rv::one(4)),
            "{abi:?}"
        );
        let mut pids = sentinel;
        pids[..4].copy_from_slice(&(pid as i32).to_le_bytes());
        assert_eq!(ctx.read(buf, 64).unwrap(), pids, "{abi:?}");

        for (number, args, error) in [
            (nr::PROC_INFO, [0, pid, 17, 1, buf, 64, 0, 0], Errno::EPERM),
            (
                nr::PROC_INFO,
                [2, pid + 1, 17, 1, buf, 64, 0, 0],
                Errno::EPERM,
            ),
            (nr::PROC_INFO, [2, pid, 18, 1, buf, 64, 0, 0], Errno::EPERM),
            (nr::PROC_INFO, [2, pid, 17, 1, buf, 55, 0, 0], Errno::ENOMEM),
            (nr::PROC_INFO, [2, pid, 17, 1, 0, 56, 0, 0], Errno::EFAULT),
            (
                nr::PROC_INFO_EXTENDED_ID,
                [2, pid, 17, 1, version + 1, 0, buf, 64],
                Errno::ESRCH,
            ),
            (
                nr::PROC_INFO_EXTENDED_ID,
                [2, pid, 17, 2, unique_id + 1, 0, buf, 64],
                Errno::ESRCH,
            ),
            (
                nr::PROC_INFO_EXTENDED_ID,
                [2, pid, 17, 3, unique_id, 0, buf, 64],
                Errno::EINVAL,
            ),
        ] {
            ctx.write(buf, &sentinel).unwrap();
            assert_eq!(bsd::call(&mut ctx, number, &args), Err(error), "{abi:?}");
            assert_eq!(ctx.read(buf, 64).unwrap(), sentinel, "{abi:?}");
        }
    }
}
