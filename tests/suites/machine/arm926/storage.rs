use rax::devices::block::{BlockBackend, Qcow2, Raw};
use std::io::ErrorKind;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

/// Reopens an overlay that this test has just closed.
///
/// Other tests in this binary start child processes. A child holds copies of
/// every open descriptor, and so of the image lock, until it calls `exec`.
fn reopen(overlay: &Path, raw: &Path) -> Qcow2 {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match Qcow2::open(overlay, raw) {
            Err(error) if error.kind() == ErrorKind::WouldBlock && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(1));
            }
            result => return result.unwrap(),
        }
    }
}

#[test]
fn raw_and_persistent_overlay() {
    let dir = std::env::temp_dir().join(format!("rax-board-media-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let raw = dir.join("factory.raw");
    let overlay = dir.join("flash.qcow2");
    let expected = dir.join("expected.raw");
    let original = vec![0x55; 3 * 65536];
    std::fs::write(&raw, &original).unwrap();
    let mut image = Qcow2::create(&overlay, &raw).unwrap();
    assert!(Qcow2::open(&overlay, &raw).is_err());
    assert!(Raw::open(&raw, false).is_err());
    assert!(image.write_at(u64::MAX, &[1, 2]).is_err());
    assert!(image.write_at(image.capacity() - 1, &[1, 2]).is_err());
    image.write_at(65535, &[1, 2, 3]).unwrap();
    let digest = image.snapshot(&expected).unwrap();
    drop(image);
    let mut image = reopen(&overlay, &raw);
    assert_eq!(image.identity().unwrap(), digest);
    let mut data = [0; 5];
    image.read_at(65534, &mut data).unwrap();
    assert_eq!(data, [0x55, 1, 2, 3, 0x55]);
    drop(image);
    assert_eq!(std::fs::read(&raw).unwrap(), original);
    if Command::new("qemu-img").arg("--version").output().is_ok() {
        let qemu = dir.join("qemu.qcow2");
        for args in [
            vec!["check", "flash.qcow2"],
            vec!["compare", "flash.qcow2", "expected.raw"],
            vec![
                "create",
                "-f",
                "qcow2",
                "-F",
                "raw",
                "-b",
                "factory.raw",
                "qemu.qcow2",
            ],
        ] {
            assert!(
                Command::new("qemu-img")
                    .current_dir(&dir)
                    .args(args)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        let mut disk = Qcow2::open(&qemu, &raw).unwrap();
        disk.write_at(65535, &[1, 2, 3]).unwrap();
        disk.flush().unwrap();
        drop(disk);
        assert!(
            Command::new("qemu-img")
                .current_dir(&dir)
                .args(["compare", "qemu.qcow2", "expected.raw"])
                .status()
                .unwrap()
                .success()
        );
        std::fs::remove_file(qemu).unwrap();
    } else {
        eprintln!("SKIP qemu-img interoperability (executable unavailable)");
    }
    let mut bytes = std::fs::read(&overlay).unwrap();
    // A header extension list needs an end marker before the backing path.
    let mut malformed = bytes.clone();
    malformed[8..16].copy_from_slice(&120u64.to_be_bytes());
    malformed.copy_within(128..65536, 120);
    std::fs::write(&overlay, &malformed).unwrap();
    assert!(Qcow2::open(&overlay, &raw).is_err());
    bytes[79] = 1;
    std::fs::write(&overlay, &bytes).unwrap();
    assert!(Qcow2::open(&overlay, &raw).is_err());
    assert_eq!(std::fs::read(&overlay).unwrap(), bytes);
    for f in [overlay, expected, raw] {
        std::fs::remove_file(f).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}
