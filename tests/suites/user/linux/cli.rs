//! The `rax-user` command-line contract.

use std::time::Duration;

use super::support::{fixtures, run, temp_file};

fn hello(arch: &str) -> String {
    fixtures()
        .join("bin")
        .join(arch)
        .join("hello")
        .to_str()
        .unwrap()
        .to_string()
}

const T: Duration = Duration::from_secs(60);

#[test]
fn arm_cpu_accepts_auto_and_explicit_profiles_without_panicking() {
    // All choices must reach the loader, including a non-Thumb ARMv4 profile.
    for cpu in ["auto", "v4", "arm926ej-s", "iwmmxt2"] {
        let result = run(
            &["--arm-cpu", cpu, "/nonexistent/arm-program"],
            &[],
            None,
            T,
        );
        assert_eq!(result.status, Some(127), "{cpu}: {}", result.stderr);
    }
    let h = hello("arm");
    for cpu in ["auto", "v7-a"] {
        let result = run(&["--arm-cpu", cpu, &h], &[], None, T);
        assert_eq!(result.status, Some(41), "{cpu}: {}", result.stderr);
    }
    let result = run(&["--arm-cpu", "invalid", &h], &[], None, T);
    assert_eq!(result.status, Some(2));
    assert!(result.stderr.contains("unknown 32-bit ARM CPU"));
}

#[test]
fn missing_program_is_status_127() {
    let r = run(&["/nonexistent/rax-user-program"], &[], None, T);
    assert_eq!(r.status, Some(127));
    assert!(
        r.stderr.contains("/nonexistent/rax-user-program"),
        "{}",
        r.stderr
    );
}

#[test]
fn non_elf_file_is_status_126() {
    // Neither an executable nor a script: a `#!` script whose interpreter
    // is a Mach-O program (`/bin/sh` on a Mac) runs under the Darwin
    // personality.
    let p = temp_file("not-elf", b"plain text, not a program\n");
    let r = run(&[p.to_str().unwrap()], &[], None, T);
    assert_eq!(r.status, Some(126));
    assert!(r.stderr.contains("bad magic"), "{}", r.stderr);
}

#[test]
fn unsupported_machine_is_status_126() {
    // A minimal ELF64 header for EM_HEXAGON (164).
    let mut elf = vec![0u8; 64];
    elf[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1]);
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&164u16.to_le_bytes());
    let p = temp_file("hexagon.elf", &elf);
    let r = run(&[p.to_str().unwrap()], &[], None, T);
    assert_eq!(r.status, Some(126));
    assert!(
        r.stderr.contains("not a supported Linux ABI"),
        "{}",
        r.stderr
    );
}

#[test]
fn exit_status_and_arguments_pass_through() {
    let h = hello("x86_64");
    let r = run(&[&h, "a", "b c", "-d"], &[], None, T);
    assert_eq!(r.status, Some(44), "{}", r.stderr);
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(
        out.contains("argc=4\nargv[1]=a\nargv[2]=b c\nargv[3]=-d\n"),
        "{out}"
    );
}

#[test]
fn options_after_the_program_are_its_arguments() {
    // rax-user's own options (`--version`, `-s`, `--help`) after PROGRAM
    // are the program's arguments.
    let h = hello("x86_64");
    let r = run(&[&h, "--version", "-s", "1", "--help", "--"], &[], None, T);
    assert_eq!(r.status, Some(46), "{}", r.stderr);
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(
        out.contains(
            "argc=6\nargv[1]=--version\nargv[2]=-s\nargv[3]=1\nargv[4]=--help\nargv[5]=--\n"
        ),
        "{out}"
    );
}

#[test]
fn environment_options_edit_the_guest_environment() {
    let h = hello("aarch64");
    let r = run(
        &["--clear-env", "-E", "RAX_FIXTURE_VAR=from-cli", &h],
        &[("RAX_FIXTURE_VAR", "from-host")],
        None,
        T,
    );
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(out.contains("RAX_FIXTURE_VAR=from-cli\n"), "{out}");
    let r = run(
        &["-U", "RAX_FIXTURE_VAR", &h],
        &[("RAX_FIXTURE_VAR", "x")],
        None,
        T,
    );
    let out = String::from_utf8(r.stdout).unwrap();
    assert!(out.contains("RAX_FIXTURE_VAR=(unset)\n"), "{out}");
}

#[test]
fn strace_logs_system_calls() {
    let h = hello("riscv64");
    let r = run(&["--strace", &h], &[], None, T);
    assert_eq!(r.status, Some(41));
    assert!(r.stderr.contains("] exit_group(0x29"), "{}", r.stderr);
    assert!(r.stderr.contains("] writev(0x1"), "{}", r.stderr);
    assert!(r.stderr.contains(") = -1 ENOTTY"), "{}", r.stderr);
}

#[test]
fn trace_records_each_supported_cpu() {
    // The trace sink is part of the user-mode CPU adapters, so the same
    // option works for native, compatibility, 32-bit, AArch64, and RV64
    // guests.
    for (fixture, isa) in [
        ("x86_64", "x86_64"),
        ("i386", "i386"),
        ("aarch64", "aarch64"),
        ("riscv64", "riscv64"),
        ("arm", "arm"),
        ("thumb", "arm"),
    ] {
        let h = hello(fixture);
        let trace = temp_file(&format!("trace-{fixture}"), b"");
        let r = run(&["--trace", trace.to_str().unwrap(), &h], &[], None, T);
        assert_eq!(r.status, Some(41), "{fixture}: {}", r.stderr);
        let trace = std::fs::read_to_string(&trace).unwrap();
        let lines: Vec<&str> = trace.lines().collect();
        assert!(
            lines.len() > 16,
            "{fixture}: expected a per-instruction trace, got {} lines",
            lines.len()
        );
        for line in &lines {
            assert!(
                line.starts_with("INS 0x") && line.contains(isa),
                "{fixture}: malformed trace line {line:?}"
            );
        }
        assert!(
            lines
                .iter()
                .any(|line| line.split_whitespace().count() >= 4),
            "{fixture}: trace has no instruction bytes"
        );
    }
}

#[test]
fn fatal_signals_are_reported() {
    let segv = fixtures().join("bin/x86_64/segv");
    let r = run(&[segv.to_str().unwrap()], &[], None, T);
    // A core-dumping signal is reported as the shell would (128 + N) with
    // an exit, not re-raised, so no host crash report is produced.
    assert_eq!((r.status, r.signal), (Some(139), None));
    assert!(
        r.stderr
            .contains("killed by SIGSEGV (si_code 1, address 0x8)"),
        "{}",
        r.stderr
    );
    // abort() sends SIGABRT with tkill: the report names the sender.
    let abort = fixtures().join("bin/aarch64/abort");
    let r = run(&[abort.to_str().unwrap()], &[], None, T);
    assert_eq!((r.status, r.signal), (Some(134), None));
    assert!(
        r.stderr
            .contains("killed by SIGABRT (si_code -6, sent by pid "),
        "{}",
        r.stderr
    );
}

#[test]
fn size_options_are_validated() {
    let h = hello("x86_64");
    let r = run(&["--stack-size", "12Q", &h], &[], None, T);
    assert_eq!(r.status, Some(2), "{}", r.stderr);
    let r = run(&["--stack-size", "16M", "--memory", "1G", &h], &[], None, T);
    assert_eq!(r.status, Some(41), "{}", r.stderr);
}
