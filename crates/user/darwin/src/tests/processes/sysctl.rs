//! `sysctl` nodes answered from guest state.

use super::harness::{ENTRY, process_with_profile};
use crate::abi::{DarwinAbi, Errno, tables::nr};
use crate::arch::Rv;
use crate::process::MEMSIZE;
use crate::syscall::{Ctx, bsd};

#[test]
fn embedded_sysctl_answers_guest_nodes_without_host_discovery() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process_with_profile(abi, true);
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let buf = thread.cpu.sp() - 1024;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 0,
            pc: ENTRY,
        };
        for (name, expected) in [
            ("kern.ostype", b"Darwin\0".to_vec()),
            ("kern.hostname", b"rax-embedded\0".to_vec()),
            ("hw.memsize", MEMSIZE.to_le_bytes().to_vec()),
        ] {
            ctx.write(buf, name.as_bytes()).unwrap();
            ctx.write_u64(buf + 128, 64).unwrap();
            assert_eq!(
                bsd::call(
                    &mut ctx,
                    nr::SYSCTLBYNAME,
                    &[buf, name.len() as u64, buf + 256, buf + 128, 0, 0, 0, 0]
                ),
                Ok(Rv::one(0))
            );
            assert_eq!(ctx.read_u64(buf + 128).unwrap(), expected.len() as u64);
            assert_eq!(ctx.read(buf + 256, expected.len()).unwrap(), expected);
        }
        // A host-only sysctl is unavailable by name and numeric OID.
        let name = b"kern.maxproc";
        ctx.write(buf, name).unwrap();
        ctx.write_u64(buf + 128, 64).unwrap();
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SYSCTLBYNAME,
                &[buf, name.len() as u64, buf + 256, buf + 128, 0, 0, 0, 0]
            ),
            Err(Errno::ENOENT)
        );
        ctx.write_u32(buf, 1).unwrap();
        ctx.write_u32(buf + 4, 6).unwrap(); // KERN_MAXPROC
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SYSCTL,
                &[buf, 2, buf + 256, buf + 128, 0, 0, 0, 0]
            ),
            Err(Errno::ENOENT)
        );
        // Enumeration after kern.ostype selects the next emulated override,
        // skipping the host's kern.osrelease OID [1, 2].
        for (i, n) in [0, 2, 1, 1].into_iter().enumerate() {
            ctx.write_u32(buf + i as u64 * 4, n).unwrap();
        }
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SYSCTL,
                &[buf, 4, buf + 256, buf + 128, 0, 0, 0, 0]
            ),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.read_u64(buf + 128).unwrap(), 8);
        assert_eq!(ctx.read_u32(buf + 256).unwrap(), 1);
        assert_eq!(ctx.read_u32(buf + 260).unwrap(), 3);
        // Override writes remain denied; undersized value buffers report zero copied.
        ctx.write(buf, b"kern.ostype").unwrap();
        ctx.write_u64(buf + 128, 1).unwrap();
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SYSCTLBYNAME,
                &[buf, 11, buf + 256, buf + 128, buf + 512, 1, 0, 0]
            ),
            Err(Errno::EPERM)
        );
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SYSCTLBYNAME,
                &[buf, 11, buf + 256, buf + 128, 0, 0, 0, 0]
            ),
            Err(Errno::ENOMEM)
        );
        assert_eq!(ctx.read_u64(buf + 128).unwrap(), 0);
    }
}

#[test]
fn embedded_kernel_version_is_guest_owned_and_has_exact_copyout_boundaries() {
    // Match the existing closed Mach host_kernel_version identity, including one NUL.
    let expected = b"Darwin Kernel Version 25.0.0: root:xnu-12377.121.6/RELEASE\0";
    let expected_len = expected.len() as u64;
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut process = process_with_profile(abi, true);
        let (_, mut thread) = process.proc.threads.pop_first().unwrap();
        let buf = thread.cpu.sp() - 1024;
        let mut ctx = Ctx {
            proc: &mut process.proc,
            thread: &mut thread,
            nr: 0,
            pc: ENTRY,
        };
        ctx.write_u32(buf, 1).unwrap(); // CTL_KERN
        ctx.write_u32(buf + 4, 4).unwrap(); // KERN_VERSION
        ctx.write(buf + 32, b"kern.version").unwrap();
        for named in [false, true] {
            for capacity in [0, expected_len - 1, expected_len, 128] {
                ctx.write(buf + 256, &[0xa5; 128]).unwrap();
                ctx.write_u64(buf + 128, capacity).unwrap();
                let output = if capacity == 0 { 0 } else { buf + 256 };
                let (number, address, length) = if named {
                    (nr::SYSCTLBYNAME, buf + 32, 12)
                } else {
                    (nr::SYSCTL, buf, 2)
                };
                let result = bsd::call(
                    &mut ctx,
                    number,
                    &[address, length, output, buf + 128, 0, 0, 0, 0],
                );
                assert_eq!(
                    result,
                    if capacity == expected_len - 1 {
                        Err(Errno::ENOMEM)
                    } else {
                        Ok(Rv::one(0))
                    },
                    "{abi:?} named={named} capacity={capacity}"
                );
                assert_eq!(
                    ctx.read_u64(buf + 128).unwrap(),
                    if capacity == expected_len - 1 {
                        0
                    } else {
                        expected_len
                    }
                );
                let mut bytes = [0xa5; 128];
                if capacity >= expected_len {
                    bytes[..expected.len()].copy_from_slice(expected);
                }
                assert_eq!(ctx.read(buf + 256, 128).unwrap(), bytes);
            }
            ctx.write_u64(buf + 128, 128).unwrap();
            let (number, address, length) = if named {
                (nr::SYSCTLBYNAME, buf + 32, 12)
            } else {
                (nr::SYSCTL, buf, 2)
            };
            assert_eq!(
                bsd::call(
                    &mut ctx,
                    number,
                    &[address, length, buf + 256, buf + 128, buf + 512, 1, 0, 0]
                ),
                Err(Errno::EPERM)
            );
        }
    }
}
