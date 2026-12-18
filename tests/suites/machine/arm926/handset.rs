use rax::devices::{
    block::{BlockBackend, Qcow2, Raw},
    bus::MmioDevice,
    onenand::{Medium, OneNand},
};
use rax::host::board::{Command, Host};
use rax::machine::gt_b2710::{FLASH, Machine, RAM};
use rax::vm::vcpu::CpuState;
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex};

/// Private fixtures stay in the caller's build directory. This is a startup
/// probe, not proof that the phone reached its interactive UI.
#[test]
#[ignore = "requires a private B2710 package, Python 3 and libunicorn"]
fn stock_handoff() {
    let root = std::env::var_os("RAX_B2710_PACKAGE").expect("RAX_B2710_PACKAGE");
    let dir =
        std::path::PathBuf::from(std::env::var_os("RAX_B2710_OUTPUT").expect("RAX_B2710_OUTPUT"));
    let result = std::process::Command::new("python3")
        .args(["-B", "tools/machine/gt_b2710/firmware.py"])
        .arg(root)
        .arg("--prepare")
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let disk: Medium = Arc::new(Mutex::new(Box::new(
        Qcow2::create(&dir.join("test.qcow2"), &dir.join("factory.raw")).unwrap(),
    )));
    {
        let mut disk = disk.lock().unwrap();
        let main = 256 << 20;
        assert_eq!(disk.capacity(), main + (8 << 20));
        for (page, signature) in [(0x1f500, b"ULOCKPCH"), (0x1ffc0, b"LOCKPCHD")] {
            let mut header = [0; 8];
            disk.read_at(page * 2048, &mut header).unwrap();
            assert_eq!(&header, signature);
            disk.read_at(main + page * 64, &mut header).unwrap();
            assert_eq!(header[5], 0xfe);
        }
    }
    let host = Host::default();
    let machine = Machine::open(&dir.join("handoff.json"), disk, host.clone()).unwrap();
    let mut vm = machine.boot().unwrap();
    let CpuState::Aarch32(s) = vm.capture_cpu_states().unwrap().remove(0).state else {
        panic!()
    };
    assert_eq!(
        (s.regs.pc, s.regs.r[0], s.sregs.sctlr & 1),
        (0x100000, 0x100000, 0)
    );
    let mut serial = Vec::new();
    for turn in 0..500 {
        if vm.run_arm926_turn().unwrap() {
            break;
        }
        let bytes = host.console();
        if !bytes.is_empty() {
            eprint!("{}", String::from_utf8_lossy(&bytes));
        }
        serial.extend(bytes);
        if serial.windows(20).any(|s| s == b"creating root server") {
            break;
        }
        if turn < 4 || turn % 500 == 499 {
            let CpuState::Aarch32(s) = vm.capture_cpu_states().unwrap().remove(0).state else {
                panic!()
            };
            eprintln!(
                "retired={} pc={:#x} sctlr={:#x} dfsr={:#x} dfar={:#x} ifsr={:#x}",
                vm.retired_units(),
                s.regs.pc,
                s.sregs.sctlr,
                s.sregs.dfsr,
                s.sregs.dfar,
                s.sregs.ifsr
            );
        }
    }
    let log = String::from_utf8_lossy(&serial);
    for marker in [
        "OKL4 - (provider: Open Kernel Labs)",
        "Initializing timer...",
        "creating root server",
    ] {
        assert!(log.contains(marker), "missing {marker} in {log}");
    }
}

#[test]
fn handset_dcc_checkpoint_and_flash() {
    let dir = std::env::temp_dir().join(format!("rax-b2710-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let raw = dir.join("factory.raw");
    let overlay = dir.join("flash.qcow2");
    let manifest = dir.join("handoff.json");
    let image = dir.join("test.img");
    std::fs::File::create_new(&raw)
        .unwrap()
        .set_len(RAM + (4 << 20))
        .unwrap();
    let media: Medium = Arc::new(Mutex::new(Box::new(Qcow2::create(&overlay, &raw).unwrap())));
    let mut device = OneNand::new(FLASH, media.clone(), Default::default()).unwrap();
    let command = FLASH + 0x1e440;
    let mut id = [0; 2];
    device.try_read(FLASH + 0x1e002, &mut id).unwrap();
    assert_eq!(id, [0x34, 0]);
    // XEKC1 0x00a61b3e selects a block, clears interrupt, then unlocks.
    device.try_write(FLASH + 0x1e498, &[1, 0]).unwrap();
    device.try_write(FLASH + 0x1e482, &[0, 0]).unwrap();
    device.try_write(command, &[0x23, 0]).unwrap();
    device.try_read(FLASH + 0x1e482, &mut id).unwrap();
    assert_eq!(id, [0, 0x80]);
    device.try_read(FLASH + 0x1e49c, &mut id).unwrap();
    assert_eq!(id, [4, 0]);
    device.try_write(FLASH + 0x1e202, &[0, 0x80]).unwrap();
    device.try_write(FLASH + 0x1e200, &[0, 0x80]).unwrap();
    device.try_read(FLASH + 0x1e200, &mut id).unwrap();
    assert_eq!(id, [0, 0]);
    device.try_write(command, &[0x94, 0]).unwrap();
    device.try_write(FLASH + 0x400, &[0x55, 0xaa]).unwrap();
    device.try_write(command, &[0x80, 0]).unwrap();
    device.try_write(FLASH + 0x400, &[0xff, 0xff]).unwrap();
    device.try_write(command, &[0x80, 0]).unwrap();
    device.try_write(command, &[0, 0]).unwrap();
    device.try_read(FLASH + 0x400, &mut id).unwrap();
    assert_eq!(id, [0x55, 0xaa]);
    // Load sector 0 into sector 3 of DataRAM1, then reject a page crossing.
    device.try_write(FLASH + 0x1e400, &[1, 0x0f]).unwrap();
    device.try_write(command, &[0, 0]).unwrap();
    device.try_read(FLASH + 0x1200, &mut id).unwrap();
    assert_eq!(id, [0x55, 0xaa]);
    device.try_write(FLASH + 0x1e400, &[2, 0x0f]).unwrap();
    device.try_write(command, &[0, 0]).unwrap();
    device.try_read(FLASH + 0x1e480, &mut id).unwrap();
    assert_eq!(id, [0, 4]);
    device.try_write(command, &[0xf0, 0]).unwrap();
    device.try_write(command, &[0x13, 0]).unwrap();
    device.try_read(FLASH + 0x10020, &mut id).unwrap();
    assert_eq!(id, [0xff; 2]);
    device.try_write(FLASH + 0x10020, &[0xfe, 0xff]).unwrap();
    device.try_write(command, &[0x1a, 0]).unwrap();
    device.try_write(command, &[0xf0, 0]).unwrap();
    device.try_write(command, &[0x13, 0]).unwrap();
    device.try_read(FLASH + 0x10020, &mut id).unwrap();
    assert_eq!(id, [0xfe, 0xff]);
    media.lock().unwrap().read_at(RAM, &mut id).unwrap();
    assert_eq!(id, [0xfe, 0xff]);
    assert!(device.try_write(command, &[0xff; 2]).is_err());
    let mut words: Vec<u32> = vec![
        0xe59f_100c, // LDR r1, literal
        0xe3a0_2002, // MOV r2,#2
        0xe581_200c, // STR r2,[r1,#12] GPIO OE
        0xe591_700c, // LDR r7,[r1,#12]
        0xea00_0000, // branch over base
        0x8000_a000,
        0xe3a0_1203, // MOV r1,#0x30000000 (command)
        0xe281_3601, // ADD r3,r1,#0x100000 (data)
        0xe3a0_20db, // MOV r2,#0xdb
        0xe1c1_20b0, // STRH r2,[r1]
        0xe1d3_50b0, // LDRH r5,[r3] dummy
        0xe1d3_60b0, // LDRH r6,[r3] panel ID
    ];
    // Display on, set a 1 by 1 window at the origin and write red.
    for (cmd, parameters) in [(0x11, 0), (0x29, 0), (0x2a, 4), (0x2b, 4), (0x2c, 0)] {
        words.extend([0xe3a0_2000 | cmd, 0xe1c1_20b0]);
        for _ in 0..parameters {
            words.extend([0xe3a0_2000, 0xe1c3_20b0]);
        }
    }
    words.extend([
        0xe3a0_2cf8, // MOV r2,#0xf800
        0xe1c3_20b0, // STRH r2,[r3]
        0xee11_2e10, // MRC p14,0,r2,c1,c0,0
        0xee01_2e10, // MCR p14,0,r2,c1,c0,0
        0xe59f_3004, // LDR r3, literal
        0xe1d3_40b0, // LDRH r4,[r3]
        0xeaff_fffe, // B .
        0x3801_e000,
    ]);
    let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let hash = format!("{:x}", Sha256::digest(&bytes));
    std::fs::write(&image, bytes).unwrap();
    std::fs::write(
        &manifest,
        serde_json::json!({"image":"test.img","sha256":hash,"load":256,"entry":256}).to_string(),
    )
    .unwrap();
    let host = Host::default();
    let machine = Machine::open(&manifest, media.clone(), host.clone()).unwrap();
    let mut vm = machine.boot().unwrap();
    assert_eq!(vm.guest_mem().size(), RAM);
    let CpuState::Aarch32(s) = vm.capture_cpu_states().unwrap().remove(0).state else {
        panic!()
    };
    assert_eq!((s.regs.pc, s.regs.r[0], s.sregs.sctlr & 1), (256, 256, 0));
    host.submit(Command::Pause).unwrap();
    host.submit(Command::Serial { bytes: vec![0x41] }).unwrap();
    host.turn(&mut vm, |_, _| panic!()).unwrap();
    assert_eq!(vm.retired_units(), 0);
    let checkpoint = vm.take_snapshot_bundle(0).unwrap();
    host.submit(Command::Resume).unwrap();
    for _ in 0..2 {
        host.turn(&mut vm, |_, _| panic!()).unwrap();
        assert_eq!(host.console(), [0x41]);
        let CpuState::Aarch32(s) = vm.capture_cpu_states().unwrap().remove(0).state else {
            panic!()
        };
        assert_eq!(s.regs.r[4], 0xec);
        assert_eq!(s.regs.r[7], 2);
        assert_eq!((s.regs.r[5], s.regs.r[6]), (0, 0xac));
        let frame = host.frame().unwrap();
        assert_eq!((frame.width, frame.height, frame.stride), (240, 320, 960));
        assert_eq!(&frame.pixels[..8], &[0, 0, 255, 0, 0, 0, 0, 0]);
        let displayed = vm.take_snapshot_bundle(vm.retired_units()).unwrap();
        vm.restore_snapshot_bundle(&displayed).unwrap();
        vm.run_arm926_turn().unwrap();
        let republished = host.frame().unwrap();
        assert!(republished.sequence > frame.sequence);
        assert_eq!(republished.pixels, frame.pixels);
        vm.restore_snapshot_bundle(&checkpoint).unwrap();
    }
    device.try_write(command, &[0x94, 0]).unwrap();
    assert!(vm.restore_snapshot_bundle(&checkpoint).is_err());
    drop((vm, machine, device, media));
    let mut base = Raw::open(&raw, true).unwrap();
    base.read_at(0, &mut id).unwrap();
    assert_eq!(id, [0, 0]);
    drop(base);
    for f in [image, manifest, raw, overlay] {
        std::fs::remove_file(f).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn local_frames_and_commands() {
    use std::io::{Read, Write};
    use std::os::unix::{fs::DirBuilderExt, net::UnixStream};
    let dir = std::env::temp_dir().join(format!("rax-board-ipc-{}", std::process::id()));
    std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
    let socket = dir.join("control");
    let host = Host::default();
    let server = rax::host::board::Server::bind(&socket, host.clone()).unwrap();
    assert!(
        host.publish(240, 320, 959, 1, vec![0; 307200].into())
            .is_err()
    );
    host.publish(240, 320, 960, 2, vec![7; 307200].into())
        .unwrap();
    let receive = |s: &mut UnixStream| {
        let mut size = [0; 4];
        s.read_exact(&mut size).unwrap();
        let mut data = vec![0; u32::from_be_bytes(size) as usize];
        s.read_exact(&mut data).unwrap();
        data
    };
    for (request, field) in [
        (r#"{"op":"frame","v":1}"#, "bytes"),
        (r#"{"op":"pause","v":1}"#, "queued"),
        (r#"{"op":"pause","v":0}"#, "error"),
    ] {
        let mut s = UnixStream::connect(&socket).unwrap();
        s.write_all(&(request.len() as u32).to_be_bytes()).unwrap();
        s.write_all(request.as_bytes()).unwrap();
        let reply: serde_json::Value = serde_json::from_slice(&receive(&mut s)).unwrap();
        assert!(!reply[field].is_null(), "{reply}");
        if field == "bytes" {
            assert_eq!(receive(&mut s), vec![7; 307200]);
        }
    }
    drop(server);
    assert!(!socket.exists());
    std::fs::remove_dir(dir).unwrap();
}
