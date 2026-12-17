//! Parallel GDB RSP concurrency suite:
//! - Multi-arch `target.xml` validation (VMM & `rax-user`)
//! - `QNonStop` async `%Stop:` notification + `vStopped` drain queue
//! - Memory watchpoints (`Z2` write, `Z3` read, `Z4` access)
//! - End-to-end live loopback TCP `UserGdbServer` driving a real `LinuxProcess`

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

use rax::config::ArchKind;
use rax::user::debug::{UserGdbServer, user_target_xml};

#[test]
fn user_target_xml_is_well_formed_for_all_architectures() {
    for arch in [
        ArchKind::X86_64,
        ArchKind::Aarch64,
        ArchKind::Riscv64,
        ArchKind::Armv7a,
        ArchKind::Armv8a32,
        ArchKind::CortexM,
        ArchKind::Hexagon,
    ] {
        let xml = user_target_xml(arch);
        let doc = roxmltree::Document::parse(&xml)
            .unwrap_or_else(|e| panic!("invalid user target.xml for {arch:?}: {e}"));
        assert_eq!(doc.root_element().tag_name().name(), "target");
    }
}

#[cfg(feature = "debug")]
#[test]
fn vmm_gdb_non_stop_and_watchpoints_contract() {
    use rax::debug::gdb::{
        NonStopState, StopEvent, Watchpoint, WatchpointKind, WatchpointTable, target_xml,
    };
    use rax::vm::vcpu::{MemAccess, MemRecord};

    // Multi-arch VMM target.xml validation
    for arch in [
        ArchKind::X86_64,
        ArchKind::Aarch64,
        ArchKind::Riscv64,
        ArchKind::Armv7a,
        ArchKind::CortexM,
        ArchKind::Hexagon,
    ] {
        let xml = target_xml(arch);
        let doc = roxmltree::Document::parse_with_options(
            &xml,
            roxmltree::ParsingOptions {
                allow_dtd: true,
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("invalid VMM target.xml for {arch:?}: {e}"));
        assert_eq!(doc.root_element().tag_name().name(), "target");
    }

    // QNonStop async notification framing & vStopped drain order
    let mut ns = NonStopState::new();
    ns.set_enabled(true);
    let n1 = ns.push_stop(StopEvent::thread_stop(5, 0));
    assert!(n1.is_some());
    assert!(n1.unwrap().contains("T05thread:1;"));
    // Second stop queues silently until vStopped drains it.
    let n2 = ns.push_stop(StopEvent::watchpoint_stop(
        5,
        1,
        WatchpointKind::Write,
        0x4000,
    ));
    assert!(n2.is_none());
    let drained = ns.handle_vstopped();
    assert!(drained.contains("watch:4000;"));
    assert!(drained.contains("thread:2;"));
    assert_eq!(ns.handle_vstopped(), "OK");

    // Watchpoint table Z2/Z3/Z4 discrimination
    let mut wp = WatchpointTable::new();
    wp.insert(Watchpoint {
        kind: WatchpointKind::Write,
        addr: 0x2000,
        len: 4,
    });
    wp.insert(Watchpoint {
        kind: WatchpointKind::Read,
        addr: 0x3000,
        len: 8,
    });
    wp.insert(Watchpoint {
        kind: WatchpointKind::Access,
        addr: 0x4000,
        len: 4,
    });

    let read_at_write_wp = [MemRecord {
        rip: 0x1000,
        addr: 0x2000,
        size: 4,
        value: 0,
        access: MemAccess::Read,
    }];
    assert_eq!(wp.match_records(&read_at_write_wp), None);

    let write_at_write_wp = [MemRecord {
        rip: 0x1004,
        addr: 0x2002,
        size: 4,
        value: 42,
        access: MemAccess::Write,
    }];
    assert_eq!(
        wp.match_records(&write_at_write_wp),
        Some((WatchpointKind::Write, 0x2000))
    );

    let read_at_read_wp = [MemRecord {
        rip: 0x1008,
        addr: 0x3004,
        size: 4,
        value: 0,
        access: MemAccess::Read,
    }];
    assert_eq!(
        wp.match_records(&read_at_read_wp),
        Some((WatchpointKind::Read, 0x3000))
    );

    let write_at_access_wp = [MemRecord {
        rip: 0x100c,
        addr: 0x4000,
        size: 4,
        value: 99,
        access: MemAccess::Write,
    }];
    assert_eq!(
        wp.match_records(&write_at_access_wp),
        Some((WatchpointKind::Access, 0x4000))
    );
}

#[cfg(unix)]
fn build_minimal_exit_elf(exit_code: u8) -> (Vec<u8>, u64) {
    const BASE: u64 = 0x0040_0000;
    const CODE_OFF: usize = 0x100;
    const ENTRY: u64 = BASE + CODE_OFF as u64;
    // nop; nop; mov rdi, exit_code; mov rax, 231 (exit_group); syscall
    let code: [u8; 18] = [
        0x90,                                      // nop (ENTRY)
        0x90,                                      // nop (ENTRY + 1)
        0x48, 0xc7, 0xc7, exit_code, 0, 0, 0,      // mov rdi, exit_code (ENTRY + 2)
        0x48, 0xc7, 0xc0, 231, 0, 0, 0,            // mov rax, 231
        0x0f, 0x05,                                // syscall
    ];
    let mut elf = vec![0u8; 0x1000];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&62u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&ENTRY.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let ph = 64;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // RX
    elf[ph + 16..ph + 24].copy_from_slice(&BASE.to_le_bytes());
    elf[ph + 24..ph + 32].copy_from_slice(&BASE.to_le_bytes());
    elf[ph + 32..ph + 40].copy_from_slice(&0x1000u64.to_le_bytes());
    elf[ph + 40..ph + 48].copy_from_slice(&0x1000u64.to_le_bytes());
    elf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());
    elf[CODE_OFF..CODE_OFF + code.len()].copy_from_slice(&code);
    (elf, ENTRY)
}

#[cfg(unix)]
fn rsp_send_recv(stream: &mut TcpStream, payload: &str) -> String {
    let cs: u8 = payload.bytes().fold(0u8, |a, b| a.wrapping_add(b));
    write!(stream, "${payload}#{cs:02x}").unwrap();
    stream.flush().unwrap();
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        stream.read_exact(&mut byte).unwrap();
        buf.push(byte[0]);
        if let Some(start) = buf.iter().position(|&b| b == b'$' || b == b'%')
            && let Some(rel_hash) = buf[start..].iter().position(|&b| b == b'#')
        {
            let hash = start + rel_hash;
            if buf.len() >= hash + 3 {
                let _ = stream.write_all(b"+");
                return String::from_utf8_lossy(&buf[start + 1..hash]).into_owned();
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn user_gdb_server_live_session_breakpoints_step_target_xml_and_exit() {
    use rax::user::linux::loader::ImageFile;
    use rax::user::linux::{LinuxConfig, LinuxProcess};

    let (elf, entry) = build_minimal_exit_elf(42);
    let cfg = LinuxConfig::embedded(
        "/gdb_probe",
        vec![b"/gdb_probe".to_vec()],
        Vec::new(),
        Vec::new(),
        4096,
    )
    .unwrap();
    let mut proc = LinuxProcess::spawn(cfg, ImageFile::new(elf, "/gdb_probe")).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server_handle = std::thread::spawn(move || UserGdbServer::serve_listener(&listener, &mut proc));

    let mut client = TcpStream::connect(addr).unwrap();
    let supported = rsp_send_recv(&mut client, "qSupported");
    assert!(supported.contains("qXfer:features:read+"));
    assert!(supported.contains("QNonStop+"));

    let xml = rsp_send_recv(&mut client, "qXfer:features:read:target.xml:0,1000");
    assert!(xml.starts_with('l') || xml.starts_with('m'));
    assert!(xml.contains("i386:x86-64"));

    let threads = rsp_send_recv(&mut client, "qfThreadInfo");
    assert!(threads.starts_with('m'));

    // Read entry instruction bytes via `m`
    let mem = rsp_send_recv(&mut client, &format!("m{entry:x},2"));
    assert_eq!(mem, "9090");

    // Set breakpoint at ENTRY + 2 (`mov rdi, 42`), continue, verify stop
    assert_eq!(
        rsp_send_recv(&mut client, &format!("Z0,{:x},1", entry + 2)),
        "OK"
    );
    let stop = rsp_send_recv(&mut client, "c");
    assert!(stop.starts_with("T05"), "expected SIGTRAP stop, got {stop}");

    // Remove breakpoint and continue to exit(42 = 0x2a)
    assert_eq!(
        rsp_send_recv(&mut client, &format!("z0,{:x},1", entry + 2)),
        "OK"
    );
    let exit_reply = rsp_send_recv(&mut client, "c");
    assert_eq!(exit_reply, "W2a");

    let exit_code = server_handle.join().unwrap().unwrap();
    assert_eq!(exit_code, 42);
}
