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
}
