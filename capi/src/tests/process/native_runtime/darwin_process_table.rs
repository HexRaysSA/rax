//! Stock and SDK-linked process-table callers.

use super::*;

#[test]
fn installed_darwin_ps_lists_only_the_closed_process_family() {
    use std::process::{Command, Stdio};

    let path = "/bin/ps";
    let args = ["-ax", "-o", "pid=,ppid=,pgid=,ucomm="];
    let native = Command::new(path)
        .args(args)
        .env_clear()
        .env("LC_ALL", "C")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let native_pid = native.id().to_string();
    let parent_pid = std::process::id().to_string();
    let native = native.wait_with_output().unwrap();
    assert!(native.status.success());
    assert!(native.stderr.is_empty());
    assert!(
        std::str::from_utf8(&native.stdout)
            .unwrap()
            .lines()
            .any(|line| {
                let fields: Vec<_> = line.split_whitespace().collect();
                matches!(fields.as_slice(), [pid, parent, _, "ps"]
                    if *pid == native_pid && *parent == parent_pid)
            })
    );

    let image = std::fs::read(path).unwrap();
    let architectures: &[_] = if cfg!(target_arch = "aarch64") {
        &["aarch64", "x86_64"]
    } else {
        &["x86_64"]
    };
    for &architecture in architectures {
        let options = serde_json::json!({
            "personality": "darwin",
            "architecture": architecture,
            "guest_path": path,
            "arguments": args,
            "environment": {"LC_ALL": "C"},
            "native_runtime": true,
            "memory_bytes": 268435456,
        });
        let process = open(&image, &options.to_string());
        let state = info(&process);
        assert_eq!(state["capabilities"]["native_runtime"], true);
        assert_eq!(state["capabilities"]["host_filesystem"], false);
        assert_eq!(state["capabilities"]["host_services"], false);
        let result = run_installed_posix(&process, path);
        let stdout = capture_installed_posix_stream(&process, RAX_PROCESS_STDOUT);
        let stderr = capture_installed_posix_stream(&process, RAX_PROCESS_STDERR);
        assert_eq!(
            result.exit_code,
            0,
            "{architecture}: {}",
            String::from_utf8_lossy(&stderr)
        );
        assert!(
            stderr.is_empty(),
            "{architecture}: {}",
            String::from_utf8_lossy(&stderr)
        );
        let fields: Vec<_> = std::str::from_utf8(&stdout)
            .unwrap()
            .split_whitespace()
            .collect();
        assert_eq!(fields, ["1000", "0", "1000", "ps"], "{architecture}");
    }
}

#[test]
fn installed_darwin_ps_reads_its_parent_arguments() {
    let path = "/bin/sh";
    let args = ["-c", r#"/bin/ps -ww -p "$$" -o command=; exit "$?""#];
    let native = std::process::Command::new(path)
        .args(args)
        .env_clear()
        .env("LC_ALL", "C")
        .output()
        .unwrap();
    assert!(native.status.success());
    assert!(native.stderr.is_empty());
    assert!(native.stdout.starts_with(b"/bin/sh -c /bin/ps -ww -p"));

    let image = std::fs::read(path).unwrap();
    let architectures: &[_] = if cfg!(target_arch = "aarch64") {
        &["aarch64", "x86_64"]
    } else {
        &["x86_64"]
    };
    for &architecture in architectures {
        let options = serde_json::json!({
            "personality": "darwin",
            "architecture": architecture,
            "guest_path": path,
            "arguments": args,
            "environment": {"LC_ALL": "C"},
            "native_runtime": true,
            "memory_bytes": 268435456,
        });
        let process = open(&image, &options.to_string());
        let state = info(&process);
        assert_eq!(state["capabilities"]["native_runtime"], true);
        assert_eq!(state["capabilities"]["host_filesystem"], false);
        assert_eq!(state["capabilities"]["host_services"], false);
        // This drives a shell and its child. The waiting parent can consume
        // scheduler turns while the child starts and queries its arguments.
        let result = run_installed_posix_with_turn_limit(&process, path, 65_536);
        let stdout = capture_installed_posix_stream(&process, RAX_PROCESS_STDOUT);
        let stderr = capture_installed_posix_stream(&process, RAX_PROCESS_STDERR);
        assert_eq!(result.exit_code, 0, "{architecture}: {stderr:?}");
        assert_eq!(stderr, native.stderr, "{architecture}");
        assert_eq!(stdout, native.stdout, "{architecture}");
    }
}

#[test]
#[ignore = "requires the SDK-linked closed_process_table fixture"]
fn installed_darwin_process_table_matches_native_lifecycle() {
    let fixture = std::env::var("RAX_DARWIN_PROCESS_TABLE")
        .expect("absolute path to the SDK-linked closed_process_table fixture");
    let architecture = std::env::var("RAX_DARWIN_PROCESS_TABLE_ARCH")
        .expect("fixture architecture: aarch64 or x86_64");
    let native_workspace = std::path::Path::new(&fixture)
        .parent()
        .expect("fixture's build directory");
    let native = std::process::Command::new(&fixture)
        .arg("rax-original")
        .env_clear()
        .env("RAX_PROCARGS_ENV", "visible-in-fork")
        .env("RAX_PROCARGS_WORKSPACE", native_workspace)
        .output()
        .unwrap();
    assert!(
        native.status.success(),
        "{}",
        String::from_utf8_lossy(&native.stderr)
    );
    let lifecycle = b"process table and live arguments cover fork, stop, exec, exit, and reap\n";
    let redacted = b"installed sleep environment visible: 0\n";
    let visible = b"installed sleep environment visible: 1\n";
    let native_visibility = native
        .stdout
        .strip_prefix(lifecycle)
        .expect("native process lifecycle");
    // XNU applies the host kernel's signing and SIP policy to this child.
    // The closed family applies its own signing restrictions on every host.
    assert!(native_visibility == redacted || native_visibility == visible);
    eprint!("native: {}", String::from_utf8_lossy(native_visibility));
    assert!(native.stderr.is_empty());

    let path = "/process-table";
    let options = serde_json::json!({
        "personality": "darwin",
        "architecture": architecture,
        "guest_path": path,
        "arguments": ["rax-original"],
        "environment": {
            "RAX_PROCARGS_ENV": "visible-in-fork",
            "RAX_PROCARGS_WORKSPACE": "/tmp",
        },
        "native_runtime": true,
        "memory_bytes": 268435456,
    });
    let process = open(&std::fs::read(fixture).unwrap(), &options.to_string());
    let state = info(&process);
    assert_eq!(state["capabilities"]["native_runtime"], true);
    assert_eq!(state["capabilities"]["host_filesystem"], false);
    assert_eq!(state["capabilities"]["host_services"], false);
    let status = run_installed_posix_with_turn_limit(&process, path, 65_536);
    let stdout = capture_installed_posix_stream(&process, RAX_PROCESS_STDOUT);
    let stderr = capture_installed_posix_stream(&process, RAX_PROCESS_STDERR);
    assert_eq!(status.exit_code, 0, "{}", String::from_utf8_lossy(&stderr));
    assert_eq!(
        stdout.strip_prefix(lifecycle),
        Some(redacted.as_slice()),
        "closed: {}",
        String::from_utf8_lossy(&stdout)
    );
    assert_eq!(stderr, native.stderr);
}
