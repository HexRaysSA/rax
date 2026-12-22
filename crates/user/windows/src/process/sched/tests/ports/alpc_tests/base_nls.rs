use super::*;
use crate::object_namespace::csr::{BASE_NLS_BYTES, BaseNlsReply, CsrMetadata};

const NATIVE: &[u8; BASE_NLS_BYTES] = include_bytes!(concat!(
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."),
    "/docs/specifications/windows/native-base-csr-nls/native-user-information-v1.bin"
));

const SYSTEM: &[u8; BASE_NLS_BYTES] = include_bytes!(concat!(
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."),
    "/docs/specifications/windows/native-base-csr-nls/native-system-information-v1.bin"
));

const AMD64_20348: &[u8; BASE_NLS_BYTES] = include_bytes!(concat!(
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."),
    "/docs/specifications/windows/native-base-csr-nls/native-amd64-20348-information-v1.bin"
));
const AMD64_26100: &[u8; BASE_NLS_BYTES] = include_bytes!(concat!(
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../.."),
    "/docs/specifications/windows/native-base-csr-nls/native-amd64-26100-information-v1.bin"
));

fn setup(p: &mut Proc, information: Arc<[u8; BASE_NLS_BYTES]>) -> (u32, u64, u64) {
    setup_for_profile(p, information, 29698, 0)
}

fn setup_for_profile(
    p: &mut Proc,
    information: Arc<[u8; BASE_NLS_BYTES]>,
    build: u32,
    session: u32,
) -> (u32, u64, u64) {
    let (section, metadata) = if p.arch == WinArch::X64 || build == 26200 {
        let server_base = 0x0000_7FFF_1234_0000;
        p.object_namespace.native_machine = Some(if p.arch == WinArch::X64 {
            0x8664
        } else {
            0xAA64
        });
        (
            super::super::connect_csr_tests::data(Some(session), server_base),
            CsrMetadata {
                arch: p.arch,
                kernel: (10, 0, build),
                session,
                server_base,
                statics_offset: 0x750,
                server_pid: 0x1500,
            },
        )
    } else {
        let (section, server) = super::super::secure_connect_tests::csr::server_for_kernel(build);
        let metadata = CsrMetadata {
            session,
            ..server.metadata.clone()
        };
        (section, metadata)
    };
    let server = CsrServer::selected_with_data(
        section,
        metadata,
        None,
        Some(BaseNlsReply::Information(information)),
    )
    .unwrap();
    let backing = Arc::new(SharedObject::anonymous(65536).unwrap());
    let peer = server.peer(backing.clone(), 65536).unwrap();
    let remote = peer.base;
    let view = p.vm.map_shared_view(backing, None, 0, 65536).unwrap();
    let local = view.base;
    let id = p.objects.create(Object::LpcPort(LpcPort::csr(view, peer)));
    let port = p.objects.open_access(id, false, 0x1F0001).unwrap();
    let version = &mut Arc::make_mut(&mut p.cfg).version;
    version.major = 10;
    version.minor = 0;
    version.build = build;
    (port, local, remote)
}

fn request(p: &Proc, base: u64, local: u64, remote: u64, port: u32) -> [u64; 8] {
    p.space.wr(base, &[0; 1032]).unwrap();
    p.space.w16(base, 40).unwrap();
    p.space.w16(base + 2, 80).unwrap();
    p.space.w64(base + 40, remote + 0x750).unwrap();
    p.space.w32(base + 48, 0x1001B).unwrap();
    p.space.w64(base + 64, remote + 0x778).unwrap();
    p.space.w64(base + 72, BASE_NLS_BYTES as u64).unwrap();
    p.space.w64(base + 1024, 952).unwrap();
    // Native allocation padding and input data are BAADF00D poison. This is
    // an output-only payload, so zero input is not a precondition.
    let mut capture = [0u8; BASE_NLS_BYTES + 44];
    for bytes in capture.chunks_exact_mut(4) {
        bytes.copy_from_slice(&0xBAAD_F00Du32.to_le_bytes());
    }
    capture[..4].copy_from_slice(&1704u32.to_le_bytes());
    capture[16..20].copy_from_slice(&1u32.to_le_bytes());
    capture[24..32].fill(0);
    capture[32..40].copy_from_slice(&64u64.to_le_bytes());
    p.space.wr(local + 0x750, &capture).unwrap();
    [port.into(), 0x20000, base, 0, base, base + 1024, 0, 0]
}

#[test]
fn native_base_nls_reply_matches_opaque_snapshot_and_owns_capture_lifetime() {
    for (arch, build, session, data) in [
        (WinArch::Arm64, 29698, 0, NATIVE),
        // The distinct live 26200 payload is private to its current user.
        // This retained payload exercises the same copy and lifetime contract.
        (WinArch::Arm64, 26200, 2, NATIVE),
        (WinArch::X64, 20348, 2, AMD64_20348),
        (WinArch::X64, 26100, 2, AMD64_26100),
    ] {
        replay_reply(arch, build, session, data);
    }
}

fn replay_reply(arch: WinArch, build: u32, session: u32, data: &[u8; BASE_NLS_BYTES]) {
    let (mut process, mut t) = fixture(arch, "NtAlpcSendWaitReceivePort", SERVICE);
    let p = process.state_mut();
    let base =
        p.vm.allocate(None, 4096, mem::RESERVE | mem::COMMIT, prot::READWRITE)
            .unwrap()
            .0;
    let information = Arc::new(*data);
    let (port, local, remote) = setup_for_profile(p, information.clone(), build, session);
    let before = (p.vm.committed_bytes(), p.objects.handle_count(), p.rng);
    for id in 1..=3u32 {
        let args = request(p, base, local, remote, port);
        // The Server 2022 startup request has nonzero reserved bytes and
        // trailing size padding. Distinct patterns expose accidental use.
        let (reserved, size_padding) = if build == 20348 {
            (0xA5A5_5A5A_F00D_F00Du64 ^ u64::from(id), 0x1234_ABCDu32)
        } else {
            (0, 0)
        };
        p.space.w64(base + 56, reserved).unwrap();
        p.space.w32(base + 76, size_padding).unwrap();
        assert_eq!(invoke(p, &mut t, &args), Outcome::Continue);
        assert_eq!(t.cpu.gpr(0), 0);
        assert_eq!(p.space.u16(base).unwrap(), 40);
        assert_eq!(p.space.u16(base + 2).unwrap(), 80);
        assert_eq!(p.space.u16(base + 4).unwrap(), 2);
        assert_eq!(p.space.u32(base + 24).unwrap(), id);
        assert_eq!(p.space.u32(base + 48).unwrap(), 0x1001B);
        assert_eq!(p.space.u64(base + 64).unwrap(), remote + 0x778);
        assert_eq!(p.space.u64(base + 56).unwrap(), reserved);
        assert_eq!(p.space.u32(base + 72).unwrap(), BASE_NLS_BYTES as u32);
        assert_eq!(p.space.u32(base + 76).unwrap(), size_padding);
        assert_eq!(p.space.u64(base + 1024).unwrap(), 80);
        assert_eq!(p.space.u64(local + 0x758).unwrap(), 0);
        assert_eq!(
            p.space.bytes(local + 0x778, BASE_NLS_BYTES).unwrap(),
            information.as_slice()
        );
        assert_eq!(
            (p.vm.committed_bytes(), p.objects.handle_count(), p.rng),
            before
        );
        let Some(Object::LpcPort(endpoint)) = p.objects.get(port.into()) else {
            panic!("typed peer")
        };
        let peer = endpoint.peer().unwrap();
        let capture = p.space.u64(base + 40).unwrap();
        assert_eq!(peer.vm.space().u32(capture).unwrap(), 1704);
        assert_eq!(peer.vm.space().u64(capture + 8).unwrap(), 0);
        assert_eq!(
            peer.vm.space().bytes(capture + 40, BASE_NLS_BYTES).unwrap(),
            information.as_slice()
        );
        assert!(p.space.u8(capture).is_err());
        assert_eq!(p.space.u64(base + 8).unwrap(), u64::from(peer.server_pid));
    }
    p.objects.close(port.into()).unwrap();
    p.reclaim_scheduler_views().unwrap();
    assert!(p.vm.allocation(local).is_none());
}

#[test]
fn native_amd64_base_nls_requires_the_native_machine_and_matching_reply_profile() {
    let (mut process, mut t) = fixture(WinArch::X64, "NtAlpcSendWaitReceivePort", SERVICE);
    let p = process.state_mut();
    let base =
        p.vm.allocate(None, 4096, mem::RESERVE | mem::COMMIT, prot::READWRITE)
            .unwrap()
            .0;
    let (port, local, remote) = setup_for_profile(p, Arc::new(*AMD64_20348), 20348, 2);
    let args = request(p, base, local, remote, port);
    let original = p.space.bytes(base, 1032).unwrap();
    let original_capture = p.space.bytes(local + 0x750, BASE_NLS_BYTES + 44).unwrap();
    for (machine, build) in [
        (None, 20348),
        (Some(0xAA64), 20348),
        (Some(0x8664), 20349),
        (Some(0x8664), 26100),
    ] {
        p.object_namespace.native_machine = machine;
        Arc::make_mut(&mut p.cfg).version.build = build;
        assert!(matches!(invoke(p, &mut t, &args), Outcome::Fail(_)));
        assert_eq!(p.space.bytes(base, 1032).unwrap(), original);
        assert_eq!(
            p.space.bytes(local + 0x750, BASE_NLS_BYTES + 44).unwrap(),
            original_capture
        );
    }
    p.object_namespace.native_machine = Some(0x8664);
    Arc::make_mut(&mut p.cfg).version.build = 20348;
    for (offset, invalid) in [(52, 1), (72, 1659)] {
        p.space.wr(base, &original).unwrap();
        p.space.w32(base + offset, invalid).unwrap();
        let before = p.space.bytes(base, 1032).unwrap();
        assert!(matches!(invoke(p, &mut t, &args), Outcome::Fail(_)));
        assert_eq!(p.space.bytes(base, 1032).unwrap(), before);
        assert_eq!(
            p.space.bytes(local + 0x750, BASE_NLS_BYTES + 44).unwrap(),
            original_capture
        );
    }
}

#[test]
fn native_arm64_26200_base_nls_refuses_an_unmatched_machine_or_packet() {
    let (mut process, mut thread) = fixture(WinArch::Arm64, "NtAlpcSendWaitReceivePort", SERVICE);
    let p = process.state_mut();
    let base =
        p.vm.allocate(None, 4096, mem::RESERVE | mem::COMMIT, prot::READWRITE)
            .unwrap()
            .0;
    let (port, local, remote) = setup_for_profile(p, Arc::new(*NATIVE), 26200, 2);
    for (machine, api, capacity) in [
        (None, 0x1001B, 952),
        (Some(0x8664), 0x1001B, 952),
        (Some(0xAA64), 0x1001B, 951),
        (Some(0xAA64), 0x10010, 952),
    ] {
        let args = request(p, base, local, remote, port);
        p.object_namespace.native_machine = machine;
        p.space.w32(base + 48, api).unwrap();
        if api == 0x10010 {
            p.space.w64(base + 40, 0).unwrap();
            p.space.w64(base + 72, 0).unwrap();
        }
        p.space.w64(base + 1024, capacity).unwrap();
        let input = p.space.bytes(base, 1032).unwrap();
        let capture = p.space.bytes(local + 0x750, BASE_NLS_BYTES + 44).unwrap();
        assert!(matches!(invoke(p, &mut thread, &args), Outcome::Fail(_)));
        assert_eq!(p.space.bytes(base, 1032).unwrap(), input);
        assert_eq!(
            p.space.bytes(local + 0x750, BASE_NLS_BYTES + 44).unwrap(),
            capture
        );
    }
}

#[test]
fn native_base_nls_rejects_foreign_profile_capture_and_view_without_publication() {
    for variant in 0..12 {
        let (mut process, mut t) = fixture(WinArch::Arm64, "NtAlpcSendWaitReceivePort", SERVICE);
        let p = process.state_mut();
        let base =
            p.vm.allocate(None, 4096, mem::RESERVE | mem::COMMIT, prot::READWRITE)
                .unwrap()
                .0;
        let (port, local, remote) = setup(p, Arc::new(*NATIVE));
        let args = request(p, base, local, remote, port);
        match variant {
            0 => p.space.w32(base + 48, 0x1001C).unwrap(),
            1 => p.space.w64(base + 72, 1659).unwrap(),
            2 => p.space.w64(base + 64, remote + 0x780).unwrap(),
            3 => p.space.w64(base + 40, remote + 65536).unwrap(),
            4 => p.space.w32(local + 0x750, 1700).unwrap(),
            5 => p.space.w32(local + 0x760, 2).unwrap(),
            6 => p.space.w64(local + 0x768, 1).unwrap(),
            7 => p.space.w64(local + 0x770, 72).unwrap(),
            8 => Arc::make_mut(&mut p.cfg).version.build = 29695,
            9 => {
                p.vm.release(local).unwrap();
            }
            10 => Arc::make_mut(&mut p.cfg).version.major = 11,
            11 => Arc::make_mut(&mut p.cfg).version.minor = 1,
            _ => unreachable!(),
        }
        let before = (p.vm.committed_bytes(), p.objects.handle_count(), p.rng);
        let output = p.space.bytes(base, 1032).unwrap();
        assert!(matches!(invoke(p, &mut t, &args), Outcome::Fail(_)));
        assert_eq!(p.space.bytes(base, 1032).unwrap(), output);
        assert_eq!(
            (p.vm.committed_bytes(), p.objects.handle_count(), p.rng),
            before
        );
    }
}

#[test]
fn native_base_nls_absent_snapshot_is_explicit_and_never_uses_user_reply() {
    let (mut process, mut t) = fixture(WinArch::Arm64, "NtAlpcSendWaitReceivePort", SERVICE);
    let p = process.state_mut();
    let base =
        p.vm.allocate(None, 4096, mem::RESERVE | mem::COMMIT, prot::READWRITE)
            .unwrap()
            .0;
    let (port, local, remote, _) = csr_setup_for_kernel(p, 0, 29698);
    let args = request(p, base, local, remote, port);
    let output = p.space.bytes(base, 1032).unwrap();
    let before = (p.vm.committed_bytes(), p.objects.handle_count(), p.rng);
    assert!(matches!(invoke(p, &mut t, &args), Outcome::Fail(_)));
    assert_eq!(p.space.bytes(base, 1032).unwrap(), output);
    assert_eq!(
        (p.vm.committed_bytes(), p.objects.handle_count(), p.rng),
        before
    );
}

#[test]
fn native_base_nls_system_snapshot_remains_distinct_from_user_information() {
    let (mut process, mut t) = fixture(WinArch::Arm64, "NtAlpcSendWaitReceivePort", SERVICE);
    let p = process.state_mut();
    let base =
        p.vm.allocate(None, 4096, mem::RESERVE | mem::COMMIT, prot::READWRITE)
            .unwrap()
            .0;
    assert_ne!(SYSTEM, NATIVE);
    let (port, local, remote) = setup(p, Arc::new(*SYSTEM));
    let args = request(p, base, local, remote, port);
    assert_eq!(invoke(p, &mut t, &args), Outcome::Continue);
    assert_eq!(t.cpu.gpr(0), 0);
    assert_eq!(p.space.u32(base + 52).unwrap(), 0);
    assert_eq!(
        p.space.bytes(local + 0x778, BASE_NLS_BYTES).unwrap(),
        SYSTEM.as_slice()
    );
}

#[test]
fn native_base_nls_service_failure_preserves_input_and_successful_transport() {
    let (mut process, mut t) = fixture(WinArch::Arm64, "NtAlpcSendWaitReceivePort", SERVICE);
    let p = process.state_mut();
    let base =
        p.vm.allocate(None, 4096, mem::RESERVE | mem::COMMIT, prot::READWRITE)
            .unwrap()
            .0;
    let (port, local, remote) = setup(p, Arc::new(*SYSTEM));
    let Some(Object::LpcPort(endpoint)) = p.objects.get_mut(port.into()) else {
        panic!("typed peer")
    };
    endpoint.peer_mut().unwrap().base_nls = Some(BaseNlsReply::Unsuccessful);
    let args = request(p, base, local, remote, port);
    let before = p.space.bytes(local + 0x778, BASE_NLS_BYTES).unwrap();
    let resources = (p.vm.committed_bytes(), p.objects.handle_count(), p.rng);
    assert_eq!(invoke(p, &mut t, &args), Outcome::Continue);
    assert_eq!(t.cpu.gpr(0), 0, "ALPC transport succeeded");
    assert_eq!(p.space.u32(base + 52).unwrap(), STATUS_UNSUCCESSFUL);
    assert_eq!(p.space.u64(base + 1024).unwrap(), 80);
    assert_eq!(
        p.space.bytes(local + 0x778, BASE_NLS_BYTES).unwrap(),
        before
    );
    let Some(Object::LpcPort(endpoint)) = p.objects.get(port.into()) else {
        panic!("typed peer")
    };
    let capture = p.space.u64(base + 40).unwrap();
    assert_eq!(
        endpoint
            .peer()
            .unwrap()
            .vm
            .space()
            .bytes(capture + 40, BASE_NLS_BYTES)
            .unwrap(),
        before
    );
    assert_eq!(
        (p.vm.committed_bytes(), p.objects.handle_count(), p.rng),
        resources
    );
}

#[test]
fn native_base_nls_snapshot_requires_measured_server_profile() {
    for build in [29683, 29695] {
        let (section, server) = super::super::secure_connect_tests::csr::server_for_kernel(build);
        assert!(
            CsrServer::selected_with_data(
                section,
                server.metadata.clone(),
                None,
                Some(BaseNlsReply::Information(Arc::new(*NATIVE)))
            )
            .is_err()
        );
    }
}

#[test]
fn native_base_nls_29708_requires_current_session_and_matching_peer_kernel() {
    let (mut process, mut t) = fixture(WinArch::Arm64, "NtAlpcSendWaitReceivePort", SERVICE);
    let p = process.state_mut();
    let base =
        p.vm.allocate(None, 4096, mem::RESERVE | mem::COMMIT, prot::READWRITE)
            .unwrap()
            .0;
    let snapshot = Arc::new([0x96; BASE_NLS_BYTES]);
    let (port, local, remote) = setup_for_profile(p, snapshot.clone(), 29708, 1);
    let args = request(p, base, local, remote, port);
    assert_eq!(invoke(p, &mut t, &args), Outcome::Continue);
    assert_eq!(t.cpu.gpr(0), u64::from(STATUS_SUCCESS));
    assert_eq!(p.space.u64(base + 1024).unwrap(), 80);
    assert_eq!(
        p.space.bytes(local + 0x778, BASE_NLS_BYTES).unwrap(),
        snapshot.as_slice()
    );

    for (peer_build, session, guest_build) in [(29698, 0, 29708), (29708, 1, 29698)] {
        let (port, local, remote) = setup_for_profile(p, snapshot.clone(), peer_build, session);
        Arc::make_mut(&mut p.cfg).version.build = guest_build;
        let args = request(p, base, local, remote, port);
        let before = p.space.bytes(base, 1032).unwrap();
        let input = p.space.bytes(local + 0x778, BASE_NLS_BYTES).unwrap();
        assert!(matches!(invoke(p, &mut t, &args), Outcome::Fail(_)));
        assert_eq!(p.space.bytes(base, 1032).unwrap(), before);
        assert_eq!(p.space.bytes(local + 0x778, BASE_NLS_BYTES).unwrap(), input);
    }

    let (section, server) = super::super::secure_connect_tests::csr::server_for_kernel(29708);
    for session in [0, 2] {
        let mut metadata = server.metadata.clone();
        metadata.session = session;
        assert!(
            CsrServer::selected_with_data(
                section.clone(),
                metadata,
                None,
                Some(BaseNlsReply::Information(snapshot.clone())),
            )
            .is_err()
        );
    }
}
