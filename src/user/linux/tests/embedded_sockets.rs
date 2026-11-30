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
            if kind == 2 {
                assert_eq!(h.err(Sysno::Bind, &[3, sv, 2]), EINVAL);
                assert_eq!(h.err(Sysno::Sendto, &[3, input, 5, 0, sv, 2]), EINVAL);
            } else {
                assert_eq!(h.err(Sysno::Bind, &[3, sv, 2]), EPERM);
            }
        }
    });
}

#[test]
fn abstract_datagrams_preserve_binary_names_and_queue_pressure() {
    each_abi(|abi| {
        let mut h = Harness::embedded(abi);
        let address = h.scratch;
        let output = address + 0x80;
        let size = output + 0x80;
        let name = b"\x01\0\0name\0tail";
        h.proc.state.space.write_raw(address, name).unwrap();
        let receiver = h.ok(Sysno::Socket, &[1, 2 | 0x8_0000, 0]);
        let sender = h.ok(Sysno::Socket, &[1, 2 | 0x800, 0]);
        assert_eq!(h.ok(Sysno::Fcntl, &[receiver, 1]), 1);
        let bind = [receiver, address, name.len() as u64];
        h.ok(Sysno::Bind, &bind);
        assert_eq!(h.err(Sysno::Bind, &bind), EINVAL);
        assert_eq!(
            h.err(Sysno::Bind, &[sender, address, name.len() as u64]),
            EADDRINUSE
        );
        h.ok(Sysno::Bind, &[sender, address, 7]);
        assert_eq!(h.err(Sysno::Write, &[sender, address, 1]), ENOTCONN);
        h.ok(Sysno::Connect, &[sender, address, name.len() as u64]);
        for _ in 0..11 {
            assert_eq!(h.ok(Sysno::Write, &[sender, address, 1]), 1);
        }
        assert_eq!(h.err(Sysno::Write, &[sender, address, 1]), EAGAIN);
        h.proc
            .state
            .space
            .write_raw(size, &2u32.to_le_bytes())
            .unwrap();
        assert_eq!(
            h.ok(
                Sysno::Recvfrom,
                &[receiver, output + 32, 1, 0, output, size]
            ),
            1
        );
        let mut short_name = [0; 2];
        h.proc.state.space.read(output, &mut short_name).unwrap();
        assert_eq!(&short_name, &name[..2]);
        let mut length = [0; 4];
        h.proc.state.space.read(size, &mut length).unwrap();
        assert_eq!(u32::from_le_bytes(length), 7);
        assert_eq!(h.ok(Sysno::Write, &[sender, address, 1]), 1);

        h.ok(Sysno::Close, &[receiver]);
        let replacement = h.ok(Sysno::Socket, &[1, 2 | 0x800, 0]);
        h.ok(Sysno::Bind, &[replacement, address, name.len() as u64]);
        assert_eq!(h.err(Sysno::Write, &[sender, address, 1]), ECONNREFUSED);
        assert_eq!(h.err(Sysno::Write, &[sender, address, 1]), ENOTCONN);
        assert_eq!(h.err(Sysno::Read, &[replacement, output, 1]), EAGAIN);
        assert_eq!(
            h.ok(
                Sysno::Sendto,
                &[sender, address, 1, 0, address, name.len() as u64]
            ),
            1
        );
        assert_eq!(h.ok(Sysno::Read, &[replacement, output, 1]), 1);
    });
}

#[test]
fn pathname_datagrams_require_write_permission_on_the_socket_inode() {
    use crate::user::supplied_fs::{Files, WorkspaceFlavor};

    each_abi(|abi| {
        let files = Files::default().with_temp_workspace(WorkspaceFlavor::Linux);
        let mut h = Harness::embedded_with_supplied(abi, files);
        let address = h.scratch;
        let stat = address + 0x100;
        let name = b"\x01\0/tmp/owned.sock\0";
        h.proc.state.space.write_raw(address, name).unwrap();
        h.ok(Sysno::Umask, &[0o077]);
        let receiver = h.ok(Sysno::Socket, &[1, 2 | 0x800, 0]);
        let sender = h.ok(Sysno::Socket, &[1, 2 | 0x800, 0]);
        h.ok(Sysno::Bind, &[receiver, address, name.len() as u64]);

        let dirfd = (-100i64) as u64;
        h.ok(Sysno::Statx, &[dirfd, address + 2, 0, 0x7ff, stat]);
        let mut mode = [0; 2];
        h.proc.state.space.read(stat + 28, &mut mode).unwrap();
        assert_eq!(u16::from_le_bytes(mode), 0o140700);

        h.proc.state.creds = (1001, 1001, 1001, 1001);
        assert_eq!(
            h.err(Sysno::Connect, &[sender, address, name.len() as u64]),
            EACCES
        );
        assert_eq!(
            h.err(
                Sysno::Sendto,
                &[sender, address, 1, 0, address, name.len() as u64]
            ),
            EACCES
        );
        h.proc.state.creds = (0, 0, 0, 0);
        h.ok(Sysno::Fchmodat, &[dirfd, address + 2, 0o702]);
        h.proc.state.creds = (1001, 1001, 1001, 1001);
        h.ok(Sysno::Connect, &[sender, address, name.len() as u64]);
        assert_eq!(h.ok(Sysno::Write, &[sender, address, 1]), 1);
        assert_eq!(h.ok(Sysno::Read, &[receiver, stat, 1]), 1);
    });
}

#[test]
fn private_message_headers_use_the_guest_abi() {
    use crate::user::linux::abi::LinuxAbi;

    for abi in LinuxAbi::ALL
        .into_iter()
        .chain([LinuxAbi::I386, LinuxAbi::Arm])
    {
        let mut h = Harness::embedded(abi);
        let sv = h.scratch;
        let msg = sv + 0x40;
        let iov = sv + 0x80;
        let payload = sv + 0xa0;
        let output = sv + 0xc0;
        let control = sv + 0x100;
        let compat = abi.is_compat();
        let (iov_at, iovlen_at, control_at, controllen_at, flags_at) = if compat {
            (8, 12, 16, 20, 24)
        } else {
            (16, 24, 32, 40, 48)
        };
        let word = abi.word_size() as usize;
        let mut header = [0; 56];
        header[iov_at..iov_at + word].copy_from_slice(&iov.to_le_bytes()[..word]);
        header[iovlen_at..iovlen_at + word].copy_from_slice(&1u64.to_le_bytes()[..word]);
        header[control_at..control_at + word].copy_from_slice(&control.to_le_bytes()[..word]);
        header[controllen_at..controllen_at + word].copy_from_slice(&32u64.to_le_bytes()[..word]);

        h.ok(Sysno::Socketpair, &[1, 2 | 0x800, 0, sv]);
        h.proc.state.space.write_raw(payload, b"abc").unwrap();
        let v = [
            payload.to_le_bytes()[..word].to_vec(),
            3u64.to_le_bytes()[..word].to_vec(),
        ]
        .concat();
        h.proc.state.space.write_raw(iov, &v).unwrap();
        h.proc.state.space.write_raw(msg, &header).unwrap();
        // A malformed record is rejected before any data is enqueued.
        assert_eq!(h.err(Sysno::Sendmsg, &[3, msg, 0]), EINVAL);
        let make_control = |kind: u32, data: &[u8]| {
            let mut bytes = [0x71; 32];
            let hdr = word + 8;
            let len = hdr + data.len();
            bytes[..word].copy_from_slice(&(len as u64).to_le_bytes()[..word]);
            bytes[word..word + 4].copy_from_slice(&1u32.to_le_bytes());
            bytes[word + 4..hdr].copy_from_slice(&kind.to_le_bytes());
            bytes[hdr..len].copy_from_slice(data);
            (bytes, len.div_ceil(word) * word)
        };
        let (rights, rights_len) = make_control(1, &u32::MAX.to_le_bytes());
        header[controllen_at..controllen_at + word]
            .copy_from_slice(&(rights_len as u64).to_le_bytes()[..word]);
        h.proc.state.space.write_raw(msg, &header).unwrap();
        h.proc.state.space.write_raw(control, &rights).unwrap();
        assert_eq!(h.err(Sysno::Sendmsg, &[3, msg, 0]), EBADF);

        let (uid, _, gid, _) = h.proc.state.creds;
        let credentials = [h.proc.state.pid as u32, uid, gid]
            .map(u32::to_le_bytes)
            .concat();
        let (outgoing, outgoing_len) = make_control(2, &credentials);
        header[controllen_at..controllen_at + word]
            .copy_from_slice(&(outgoing_len as u64).to_le_bytes()[..word]);
        h.proc.state.space.write_raw(msg, &header).unwrap();
        h.proc.state.space.write_raw(control, &outgoing).unwrap();
        assert_eq!(h.ok(Sysno::Sendmsg, &[3, msg, 0]), 3);
        let enabled = sv + 0x120;
        h.proc
            .state
            .space
            .write_raw(enabled, &1u32.to_le_bytes())
            .unwrap();
        assert_eq!(h.ok(Sysno::Setsockopt, &[4, 1, 16, enabled, 4]), 0);
        h.proc.state.space.write_raw(control, &[0x71; 32]).unwrap();

        let v = [
            output.to_le_bytes()[..word].to_vec(),
            2u64.to_le_bytes()[..word].to_vec(),
        ]
        .concat();
        h.proc.state.space.write_raw(iov, &v).unwrap();
        header[controllen_at..controllen_at + word].copy_from_slice(&32u64.to_le_bytes()[..word]);
        h.proc.state.space.write_raw(msg, &header).unwrap();
        if abi == LinuxAbi::I386 {
            let args_at = sv + 0x130;
            let args = [4u32, msg as u32, 0x4000_0020]
                .map(u32::to_le_bytes)
                .concat();
            h.proc.state.space.write_raw(args_at, &args).unwrap();
            assert_eq!(h.ok(Sysno::Socketcall, &[17, args_at]), 3);
        } else {
            assert_eq!(h.ok(Sysno::Recvmsg, &[4, msg, 0x4000_0020]), 3);
        }
        let mut data = [0; 2];
        h.proc.state.space.read(output, &mut data).unwrap();
        assert_eq!(&data, b"ab");
        h.proc.state.space.read(msg, &mut header).unwrap();
        assert_eq!(
            &header[controllen_at..controllen_at + word],
            &(outgoing_len as u64).to_le_bytes()[..word]
        );
        let mut returned = [0; 32];
        h.proc.state.space.read(control, &mut returned).unwrap();
        assert_eq!(returned, outgoing);
        assert_eq!(
            &header[flags_at..flags_at + 4],
            &0x4000_0020u32.to_le_bytes()
        );
        assert_eq!(h.err(Sysno::Recvmsg, &[4, msg, 0]), EAGAIN);

        // Deliver a guest socket description through the same layout. It
        // shares status flags, while the new slot gets its own FD_CLOEXEC.
        h.proc
            .state
            .space
            .write_raw(enabled, &0u32.to_le_bytes())
            .unwrap();
        h.ok(Sysno::Setsockopt, &[4, 1, 16, enabled, 4]);
        let (rights, rights_len) = make_control(1, &3u32.to_le_bytes());
        h.proc.state.space.write_raw(control, &rights).unwrap();
        header[controllen_at..controllen_at + word]
            .copy_from_slice(&(rights_len as u64).to_le_bytes()[..word]);
        h.proc.state.space.write_raw(msg, &header).unwrap();
        if abi == LinuxAbi::I386 {
            let args_at = sv + 0x130;
            let args = [3u32, msg as u32, 0].map(u32::to_le_bytes).concat();
            h.proc.state.space.write_raw(args_at, &args).unwrap();
            assert_eq!(h.ok(Sysno::Socketcall, &[16, args_at]), 2);
        } else {
            assert_eq!(h.ok(Sysno::Sendmsg, &[3, msg, 0]), 2);
        }
        assert_eq!(h.ok(Sysno::Recvmsg, &[4, msg, 0x4000_0000]), 2);
        let mut fd = [0; 4];
        h.proc
            .state
            .space
            .read(control + word as u64 + 8, &mut fd)
            .unwrap();
        let fd = u32::from_le_bytes(fd) as u64;
        assert_ne!(fd, 3);
        assert_eq!(h.ok(Sysno::Fcntl, &[fd, 1]), 1);
        assert_eq!(h.ok(Sysno::Fcntl, &[3, 1]), 0);
        h.ok(Sysno::Fcntl, &[fd, 4, 0]);
        assert_eq!(h.ok(Sysno::Fcntl, &[3, 3]) & 0x800, 0);
    }
}

#[test]
fn private_blocked_sendmsg_keeps_the_imported_open_description() {
    use crate::user::linux::abi::LinuxAbi;
    use crate::user::linux::fs::fd::{FileObject, SOCKET_MAX_PACKET_SIZE};

    let mut h = Harness::embedded(LinuxAbi::Aarch64);
    let sv = h.scratch;
    let msg = sv + 0x40;
    let iov = sv + 0x80;
    let byte = sv + 0xa0;
    let control = sv + 0xc0;
    h.ok(Sysno::Socketpair, &[1, 2, 0, sv]);
    h.ok(Sysno::Pipe2, &[sv + 8, 0x800]);
    let sending = h.proc.state.fds.file(3).unwrap();
    let receiving = h.proc.state.fds.file(4).unwrap();
    let FileObject::GuestSocket(outbound) = &sending.object else {
        panic!("expected sending socket");
    };
    let FileObject::GuestSocket(inbound) = &receiving.object else {
        panic!("expected receiving socket");
    };
    outbound
        .send_packet(vec![0; SOCKET_MAX_PACKET_SIZE], &Default::default())
        .unwrap();
    let data = &h.proc.state.space;
    data.write_raw(
        msg,
        &[0u64, 0, iov, 1, control, 24, 0]
            .map(u64::to_le_bytes)
            .concat(),
    )
    .unwrap();
    data.write_raw(iov, &[byte, 1].map(u64::to_le_bytes).concat())
        .unwrap();
    data.write_raw(byte, b"x").unwrap();
    data.write_raw(
        control,
        &[20u32, 0, 1, 1, 6, 0].map(u32::to_le_bytes).concat(),
    )
    .unwrap();
    assert_eq!(h.start(0, Sysno::Sendmsg, &[3, msg, 0]), None);

    // Another operation closes descriptor 6 and installs a different file
    // at that number before the sending thread wakes.
    let fds = &mut h.proc.state.fds;
    drop(fds.close(6).unwrap());
    fds.install_at(6, fds.file(5).unwrap(), false, 1024)
        .unwrap();
    inbound.receive_packet(1, false, false).unwrap();
    assert_eq!(h.proc.wake_sleepers(), 1);
    assert_eq!(h.result(0), 1);
    assert_eq!(h.ok(Sysno::Recvmsg, &[4, msg, 0]), 1);
    let mut number = [0; 4];
    h.proc.state.space.read(control + 16, &mut number).unwrap();
    let received = u32::from_le_bytes(number) as u64;
    assert_eq!(h.ok(Sysno::Write, &[received, byte, 1]), 1);
    assert_eq!(h.ok(Sysno::Read, &[5, byte, 1]), 1);
}
