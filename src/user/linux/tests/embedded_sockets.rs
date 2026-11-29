//! Private socket dispatch, including the legacy i386 multiplexer.

use super::harness::{Harness, each_abi};
use crate::user::linux::abi::Sysno;
use crate::user::linux::abi::errno_table::*;

#[test]
fn private_stream_pair_validates_family_flags_and_pointer() {
    each_abi(|abi| {
        const AF_UNIX: u64 = 1;
        const AF_INET: u64 = 2;
        const STREAM: u64 = 1;
        const NONBLOCK: u64 = 0x800;
        const CLOEXEC: u64 = 0x8_0000;
        let mut h = Harness::embedded(abi);
        let sv = h.scratch;
        assert_eq!(h.err(Sysno::Socket, &[AF_UNIX, STREAM, 0]), EPERM);
        assert_eq!(h.err(Sysno::Socketpair, &[AF_INET, STREAM, 0, sv]), EPERM);
        assert_eq!(
            h.err(Sysno::Socketpair, &[AF_UNIX, STREAM | 0x1000, 0, sv]),
            EINVAL
        );
        assert_eq!(
            h.err(Sysno::Socketpair, &[AF_UNIX, STREAM, 0, 0x10]),
            EFAULT
        );
        h.ok(
            Sysno::Socketpair,
            &[AF_UNIX, STREAM | CLOEXEC | NONBLOCK, 0, sv],
        );
        let mut fds = [0; 8];
        h.proc.state.space.read(sv, &mut fds).unwrap();
        assert_eq!(fds, [3, 0, 0, 0, 4, 0, 0, 0]);
        assert_eq!(h.ok(Sysno::Fcntl, &[3, 1]), 1);
        assert_eq!(h.ok(Sysno::Fcntl, &[4, 3]) & NONBLOCK, NONBLOCK);
        assert_eq!(h.err(Sysno::Bind, &[3, sv, 2]), EPERM);
        assert_eq!(h.err(Sysno::Read, &[3, sv, 1]), EAGAIN);
        assert_eq!(h.err(Sysno::Connect, &[3, sv, 2]), EPERM);
        h.ok(Sysno::Shutdown, &[4, 1]);
        assert_eq!(h.ok(Sysno::Read, &[3, sv, 1]), 0);
    });
}

#[test]
fn private_legacy_socketcall_cannot_dispatch_a_host_socket() {
    use crate::user::linux::abi::LinuxAbi;
    let mut h = Harness::embedded(LinuxAbi::I386);
    let args = h.scratch;
    let sv = args + 0x100;
    let words = [1u32, 1, 0, sv as u32];
    let data = words.map(u32::to_le_bytes).concat();
    h.proc.state.space.write_raw(args, &data).unwrap();
    assert_eq!(h.err(Sysno::Socketcall, &[1, args]), EPERM);
    h.ok(Sysno::Socketcall, &[8, args]);
    let mut fds = [0; 8];
    h.proc.state.space.read(sv, &mut fds).unwrap();
    assert_eq!(fds, [3, 0, 0, 0, 4, 0, 0, 0]);

    let words = [1u32, 2 | 0x800, 0, sv as u32];
    h.proc
        .state
        .space
        .write_raw(args, &words.map(u32::to_le_bytes).concat())
        .unwrap();
    h.ok(Sysno::Socketcall, &[8, args]);
    let input = sv + 16;
    h.proc.state.space.write_raw(input, b"ab").unwrap();
    let send = [5u32, input as u32, 2, 0];
    h.proc
        .state
        .space
        .write_raw(args, &send.map(u32::to_le_bytes).concat())
        .unwrap();
    assert_eq!(h.ok(Sysno::Socketcall, &[9, args]), 2);
    let receive = [6u32, (input + 4) as u32, 1, 0x20];
    h.proc
        .state
        .space
        .write_raw(args, &receive.map(u32::to_le_bytes).concat())
        .unwrap();
    assert_eq!(h.ok(Sysno::Socketcall, &[10, args]), 2);
    assert_eq!(h.err(Sysno::Socketcall, &[10, args]), EAGAIN);
}

#[test]
fn private_packet_pairs_preserve_records_on_each_guest_abi() {
    each_abi(|abi| {
        for kind in [2, 5] {
            let mut h = Harness::embedded(abi);
            let sv = h.scratch;
            let input = sv + 0x10;
            let output = sv + 0x20;
            h.proc.state.space.write_raw(input, b"firstnext").unwrap();
            h.ok(Sysno::Socketpair, &[1, kind | 0x800, 0, sv]);
            assert_eq!(h.ok(Sysno::Write, &[3, input, 5]), 5);
            assert_eq!(h.ok(Sysno::Sendto, &[3, input + 5, 4, 0, 0, 0]), 4);
            assert_eq!(h.ok(Sysno::Recvfrom, &[4, output, 2, 0x22, 0, 0]), 5);
            assert_eq!(h.ok(Sysno::Read, &[4, output, 3]), 3);
            let mut bytes = [0; 3];
            h.proc.state.space.read(output, &mut bytes).unwrap();
            assert_eq!(&bytes, b"fir");
            assert_eq!(h.ok(Sysno::Recvfrom, &[4, 0, 0, 0x20, 0, 0]), 4);
            assert_eq!(h.err(Sysno::Read, &[4, output, 1]), EAGAIN);
            assert_eq!(h.err(Sysno::Bind, &[3, sv, 2]), EPERM);
            if kind == 2 {
                assert_eq!(h.err(Sysno::Sendto, &[3, input, 5, 0, sv, 2]), EPERM);
            }
        }
    });
}
