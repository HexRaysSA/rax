//! `rax-user` refuses programs whose process personality was left out.
//!
//! Run with a single personality to exercise the refusals:
//!
//! ```sh
//! cargo test -p rax --no-default-features --features user-darwin --test user_selection
//! ```

use std::path::PathBuf;
use std::process::{Command, Output};

/// Writes `image` to a file private to this test process.
fn program(name: &str, image: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("rax-selection-{}-{name}", std::process::id()));
    std::fs::write(&path, image).unwrap();
    path
}

fn run(name: &str, image: &[u8]) -> Output {
    let path = program(name, image);
    let output = Command::new(env!("CARGO_BIN_EXE_rax-user"))
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    output
}

/// Every image is truncated, so an included personality rejects it as well.
/// Only an excluded one names the feature to enable.
fn check(name: &str, image: &[u8], feature: &str, included: bool) {
    let output = run(name, image);
    let message = String::from_utf8_lossy(&output.stderr);

    assert_eq!(output.status.code(), Some(126), "{name}: {message}");
    assert_eq!(
        message.contains(&format!("enable the {feature} feature")),
        !included,
        "{name}: {message}"
    );
}

#[test]
fn truncated_pe_names_the_windows_feature_only_when_excluded() {
    check(
        "pe",
        b"MZ\0\0",
        "user-windows",
        cfg!(feature = "user-windows"),
    );
}

#[cfg(unix)]
#[test]
fn truncated_macho_names_the_darwin_feature_only_when_excluded() {
    check(
        "macho",
        &[0xcf, 0xfa, 0xed, 0xfe, 0x07, 0, 0, 0x01],
        "user-darwin",
        cfg!(feature = "user-darwin"),
    );
}

#[cfg(unix)]
#[test]
fn truncated_elf_names_the_linux_feature_only_when_excluded() {
    check(
        "elf",
        b"\x7fELF\x02\x01\x01",
        "user-linux",
        cfg!(feature = "user-linux"),
    );
}

#[test]
fn missing_program_reports_not_found_in_every_selection() {
    let output = Command::new(env!("CARGO_BIN_EXE_rax-user"))
        .arg("/rax-selection/missing")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(127));
}
