//! Static Linux programs produce the output a real kernel produced.
//!
//! Fixtures, sources, and the case table live in `tests/fixtures/user/linux`
//! (see its README). `expected/<arch>/<case>.{stdout,status}` were recorded
//! on Linux by `record-expected.sh` (x86-64, AArch64, RV64, through Docker)
//! and `oracle/record-kernel.sh` (i386 on an x86-64 kernel under
//! `qemu-system-x86_64`, ARM EABI, as A32 and as Thumb-2 code, on an arm64
//! kernel under `qemu-system-aarch64`, and the native cases
//! `oracle-overrides.txt` gives the `kernel` source); every case must match
//! them byte for byte under `rax-user`.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use super::sha256;
use super::support::{fixtures, run};

pub const ARCHES: [&str; 3] = ["x86_64", "aarch64", "riscv64"];
/// The compatibility architectures, built for the cases `build.sh` lists
/// (`thumb`: the ARM programs built as Thumb-2 code).
pub const I386: &str = "i386";
pub const ARM: &str = "arm";
pub const THUMB: &str = "thumb";
pub const COMPAT: [&str; 3] = [I386, ARM, THUMB];

pub struct Case {
    pub name: String,
    program: String,
    stdin: Option<String>,
    args: Vec<String>,
}

pub fn cases() -> Vec<Case> {
    cases_in("cases.txt")
}

/// The cases of the i386-only programs (`cases-i386.txt`), which have no
/// 64-bit builds.
fn i386_only_cases() -> Vec<Case> {
    cases_in("cases-i386.txt")
}

/// The cases of the ARM-only programs (`cases-arm.txt`).
fn arm_only_cases() -> Vec<Case> {
    cases_in("cases-arm.txt")
}

/// The cases of the programs built for compatibility architecture `arch`
/// alone (none for Thumb-2 code).
fn only_cases(arch: &str) -> Vec<Case> {
    match arch {
        I386 => i386_only_cases(),
        ARM => arm_only_cases(),
        _ => Vec::new(),
    }
}

fn cases_in(file: &str) -> Vec<Case> {
    let text = std::fs::read_to_string(fixtures().join(file)).unwrap();
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut it = l.split_whitespace().map(str::to_string);
            let name = it.next().unwrap();
            let program = it.next().unwrap();
            let stdin = it.next().filter(|s| s != "-");
            Case {
                name,
                program,
                stdin,
                args: it.collect(),
            }
        })
        .collect()
}

/// Parses `manifest.toml` into `path -> sha256`.
fn manifest() -> BTreeMap<String, String> {
    let text = std::fs::read_to_string(fixtures().join("manifest.toml")).unwrap();
    let mut out = BTreeMap::new();
    let mut path = None;
    for line in text.lines() {
        let Some((k, v)) = line.split_once(" = ") else {
            continue;
        };
        let v = v.trim_matches('"').to_string();
        match k {
            "path" => path = Some(v),
            "sha256" => {
                out.insert(path.take().expect("path before sha256"), v);
            }
            _ => {}
        }
    }
    out
}

/// The cases with a build for compatibility architecture `arch`: those
/// whose program `manifest.toml` lists under `bin/<arch>`, and the ones of
/// the programs built for it alone.
pub fn compat_cases(arch: &str) -> Vec<Case> {
    let m = manifest();
    cases()
        .into_iter()
        .chain(only_cases(arch))
        .filter(|c| m.contains_key(&format!("bin/{arch}/{}", c.program)))
        .collect()
}

/// Parses `oracle-overrides.txt` into `(arch, case) -> source`: another
/// architecture, or `qemu-<arch>` for a run under QEMU user mode.
fn overrides() -> BTreeMap<(String, String), String> {
    let text = std::fs::read_to_string(fixtures().join("oracle-overrides.txt")).unwrap();
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let mut it = l.split_whitespace().map(str::to_string);
            let arch = it.next().unwrap();
            let case = it.next().unwrap();
            let source = it.next().unwrap();
            assert!(it.next().is_some(), "override {arch}/{case} needs a reason");
            ((arch, case), source)
        })
        .collect()
}

#[test]
fn fixture_binaries_match_manifest() {
    // Every binary is listed with its hash, and every case's program exists
    // for every architecture (hostsig, driven by the CLI tests, has no
    // recorded case).
    let m = manifest();
    for (path, want) in &m {
        let bytes = std::fs::read(fixtures().join(path)).unwrap();
        assert_eq!(
            &sha256::hex(&bytes),
            want,
            "{path} does not match manifest.toml"
        );
    }
    for case in cases() {
        for arch in ARCHES {
            let path = format!("bin/{arch}/{}", case.program);
            assert!(m.contains_key(&path), "{path} is not in manifest.toml");
        }
    }
    let full = m
        .keys()
        .filter(|p| ARCHES.iter().any(|a| p.starts_with(&format!("bin/{a}/"))))
        .count();
    assert_eq!(
        full % ARCHES.len(),
        0,
        "every program is built for every 64-bit architecture"
    );
    // The compatibility subsets: each build is a program with a case.
    for arch in COMPAT {
        for path in m.keys().filter(|p| p.starts_with(&format!("bin/{arch}/"))) {
            let program = path.rsplit('/').next().unwrap();
            assert!(
                compat_cases(arch).iter().any(|c| c.program == program),
                "{path} has no case"
            );
        }
    }
    // A program built for one compatibility architecture alone has that
    // build and no other, and no case in the shared table.
    for only in COMPAT {
        for case in only_cases(only) {
            assert!(m.contains_key(&format!("bin/{only}/{}", case.program)));
            assert!(
                !cases()
                    .iter()
                    .any(|c| c.name == case.name || c.program == case.program)
            );
            for arch in ARCHES.iter().chain(&COMPAT).filter(|a| **a != only) {
                let path = format!("bin/{arch}/{}", case.program);
                assert!(!m.contains_key(&path), "{path}: the program is {only}-only");
            }
        }
    }
    let compat = m
        .keys()
        .filter(|p| COMPAT.iter().any(|a| p.starts_with(&format!("bin/{a}/"))))
        .count();
    assert_eq!(
        m.len(),
        full + compat,
        "every binary is in a known directory"
    );
}

/// A compatibility architecture's results come from a real kernel booted
/// under `qemu` (see [`i386_expectations_come_from_an_x86_64_kernel`],
/// [`arm_expectations_come_from_an_arm64_kernel`], and
/// [`thumb_expectations_come_from_an_arm64_kernel`]): `expected/<arch>` holds
/// exactly its cases, no case is overridden, and `ORACLE-<arch>` names the
/// kernel and the emulator.
fn check_kernel_oracle(arch: &str, qemu: &str) {
    let root = fixtures().join("expected");
    let oracle = std::fs::read_to_string(root.join(format!("ORACLE-{arch}"))).unwrap();
    assert!(oracle.contains("kernel: 6.19.0 "), "{oracle}");
    assert!(oracle.contains(qemu), "{oracle}");
    let cases = compat_cases(arch);
    assert!(!cases.is_empty());
    let mut want: Vec<String> = cases
        .iter()
        .flat_map(|c| [format!("{}.status", c.name), format!("{}.stdout", c.name)])
        .collect();
    want.sort();
    let mut got: Vec<String> = std::fs::read_dir(root.join(arch))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    got.sort();
    assert_eq!(got, want, "expected/{arch} holds exactly the {arch} cases");
    assert!(
        !overrides().keys().any(|(a, _)| a == arch),
        "{arch} results are the kernel's own"
    );
}

#[test]
fn i386_expectations_come_from_an_x86_64_kernel() {
    // Docker here has no x86-64 kernel to run i386 programs on (Rosetta
    // has no 32-bit mode; QEMU user mode emulates a 32-bit kernel), so
    // every i386 case was recorded on Linux 6.19 for x86-64 with
    // CONFIG_IA32_EMULATION.
    check_kernel_oracle(I386, "qemu-system-x86_64");
}

#[test]
fn arm_expectations_come_from_an_arm64_kernel() {
    // Apple silicon has no AArch32 state and QEMU user mode emulates a
    // 32-bit kernel, so every ARM EABI case was recorded on Linux 6.19 for
    // arm64 with CONFIG_COMPAT, configured as the compatibility task
    // rax-user models (oracle/build-kernel.sh).
    check_kernel_oracle(ARM, "qemu-system-aarch64");
}

#[test]
fn thumb_expectations_come_from_an_arm64_kernel() {
    // The same programs as Thumb-2 code, recorded in the same boot.
    check_kernel_oracle(THUMB, "qemu-system-aarch64");
}

#[test]
fn oracle_overrides_are_consistent() {
    // A copied expectation is the source architecture's recording; a QEMU
    // run uses the emulator for the case's own architecture and its version
    // is recorded.
    let root = fixtures().join("expected");
    let oracle = std::fs::read_to_string(root.join("ORACLE")).unwrap();
    for ((arch, case), source) in overrides() {
        assert!(
            ARCHES.contains(&arch.as_str()),
            "unknown architecture {arch}"
        );
        assert!(
            cases().iter().any(|c| c.name == case),
            "unknown case {case}"
        );
        // The Linux 6.19 kernel oracle's own recording, which names it.
        if source == "kernel" {
            let o = std::fs::read_to_string(root.join(format!("ORACLE-kernel-{arch}"))).unwrap();
            assert!(o.contains("kernel: 6.19.0 "), "{o}");
            assert!(
                o.lines().any(|l| l == format!("case: {case}")),
                "expected/ORACLE-kernel-{arch} records {case}"
            );
            continue;
        }
        if let Some(qemu_arch) = source.strip_prefix("qemu-") {
            assert_eq!(qemu_arch, arch, "{arch}/{case} must run under its own QEMU");
            assert!(
                oracle.contains(&format!(
                    "override: {arch}/{case} run under {source} version"
                )),
                "expected/ORACLE records the QEMU version for {arch}/{case}"
            );
            continue;
        }
        assert!(ARCHES.contains(&source.as_str()), "unknown source {source}");
        for ext in ["stdout", "status"] {
            let file = format!("{case}.{ext}");
            assert_eq!(
                std::fs::read(root.join(&arch).join(&file)).unwrap(),
                std::fs::read(root.join(&source).join(&file)).unwrap(),
                "{arch}/{file} must equal {source}/{file}"
            );
        }
    }
}

/// A temporary directory of its own for one run. `rax-user` keeps the
/// objects the host user's emulated processes share (System V and POSIX
/// IPC, abstract socket names, the emulated inotify hub) under `TMPDIR`,
/// and each expected result was recorded in a fresh container, so runs in
/// parallel must not see each other's objects: a fixture may rely on a
/// fresh namespace, as `sysvmsg` does in naming the identifier after its
/// queue's. The name is short to leave room for socket paths.
fn private_tmpdir() -> PathBuf {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rxf{:x}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Keeps other tests, also those of another test process, from running `program`
/// at the same time if it creates files with fixed names in `/tmp`.
fn exclusive_names(program: &str) -> Option<File> {
    const FIXED_NAMES: [&str; 1] = ["uringio"];
    if !FIXED_NAMES.contains(&program) {
        return None;
    }
    let path = std::env::temp_dir().join(format!("rax-user-fixture-{program}.lock"));
    let file = File::create(&path).unwrap();
    // The lock ends when the file is closed.
    file.lock().unwrap();
    Some(file)
}

/// Runs a case with the additional options `extra` and compares its output and
/// status with those that Linux gave.
pub fn check_case(arch: &str, case: &Case, extra: &[&str], env: &[(&str, &str)]) {
    let _names = exclusive_names(&case.program);
    let root = fixtures();
    let exe = root.join("bin").join(arch).join(&case.program);
    let exe = exe.to_str().unwrap().to_string();
    let mut args: Vec<&str> = extra.to_vec();
    args.push(&exe);
    args.extend(case.args.iter().map(String::as_str));
    let tmp = private_tmpdir();
    let mut env_all = vec![
        ("RAX_FIXTURE_VAR", "set"),
        ("TMPDIR", tmp.to_str().unwrap()),
    ];
    env_all.extend_from_slice(env);
    let stdin = case.stdin.as_ref().map(|p| root.join(p));
    let r = run(&args, &env_all, stdin.as_deref(), Duration::from_secs(120));
    let _ = std::fs::remove_dir_all(&tmp);
    let dir = root.join("expected").join(arch);
    let want_out = std::fs::read(dir.join(format!("{}.stdout", case.name))).unwrap();
    let want_status: i32 = std::fs::read_to_string(dir.join(format!("{}.status", case.name)))
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let label = format!("{arch}/{} {extra:?}", case.name);
    assert_eq!(
        String::from_utf8_lossy(&r.stdout),
        String::from_utf8_lossy(&want_out),
        "{label}: stdout differs\nstderr:\n{}",
        r.stderr
    );
    assert_eq!(
        r.status,
        Some(want_status),
        "{label}: status\nstderr:\n{}",
        r.stderr
    );
}

#[test]
fn x86_64_fixtures_match_linux() {
    for case in cases() {
        check_case("x86_64", &case, &[], &[]);
    }
}

#[test]
fn x86_64_fixtures_match_linux_without_jit() {
    for case in cases() {
        check_case("x86_64", &case, &[], &[("RAX_NO_JIT", "1")]);
    }
}

#[test]
fn aarch64_fixtures_match_linux() {
    for case in cases() {
        check_case("aarch64", &case, &[], &[]);
    }
}

#[test]
fn aarch64_verification_does_not_change_results() {
    // Every jump target starts a region, also between a load-exclusive and its
    // store. The threads of a program see all stores of each other.
    let verified = [("RAX_JIT_VERIFY", "1"), ("RAX_A64_JIT_HOT_THRESHOLD", "1")];
    for case in cases()
        .iter()
        .filter(|c| c.name == "fileio" || c.name == "memory" || c.name == "threads")
    {
        check_case("aarch64", case, &[], &verified);
    }
}

#[test]
fn riscv64_fixtures_match_linux() {
    for case in cases() {
        check_case("riscv64", &case, &[], &[]);
    }
}

#[test]
fn riscv64_fixtures_match_linux_with_jit() {
    for case in cases() {
        check_case("riscv64", &case, &["--riscv-jit"], &[]);
    }
}

#[test]
fn i386_fixtures_match_linux() {
    // 32-bit x86 compatibility-mode execution (native JIT + interpreter).
    for case in compat_cases(I386) {
        check_case(I386, &case, &[], &[]);
    }
}

#[test]
fn arm_fixtures_match_linux() {
    // 32-bit ARM EABI (A32) execution (native JIT + interpreter).
    for case in compat_cases(ARM) {
        check_case(ARM, &case, &[], &[]);
    }
}

#[test]
fn thumb_fixtures_match_linux() {
    // 32-bit Thumb-2 execution, entered in Thumb state (native JIT + interpreter).
    for case in compat_cases(THUMB) {
        check_case(THUMB, &case, &[], &[]);
    }
}

#[test]
fn small_slices_do_not_change_results() {
    // Preemption boundaries (every 64 instructions) must be invisible.
    for arch in ["aarch64", "riscv64"] {
        for case in cases()
            .iter()
            .filter(|c| c.name == "memory" || c.name == "fileio")
        {
            check_case(arch, case, &["--slice", "64"], &[]);
        }
    }
    for arch in [ARM, THUMB] {
        for case in compat_cases(arch)
            .iter()
            .filter(|c| c.name == "memory" || c.name == "fileio")
        {
            check_case(arch, case, &["--slice", "64"], &[]);
        }
    }
}

#[test]
fn without_jit_matches_linux_across_all_isas() {
    for arch in ["aarch64", "riscv64"] {
        for case in cases()
            .iter()
            .filter(|c| c.name == "memory" || c.name == "fileio")
        {
            check_case(arch, case, &[], &[("RAX_NO_JIT", "1")]);
        }
    }
    for arch in [I386, ARM, THUMB] {
        for case in compat_cases(arch)
            .iter()
            .filter(|c| c.name == "memory" || c.name == "fileio")
        {
            check_case(arch, case, &[], &[("RAX_NO_JIT", "1")]);
        }
    }
}

#[test]
fn instruction_trace_bypasses_jit_and_records_all_isas() {
    let pid = std::process::id();
    for (arch, expected_isa) in [
        ("x86_64", "x86_64"),
        ("aarch64", "aarch64"),
        ("riscv64", "riscv64"),
        (I386, "i386"),
        (ARM, "arm"),
        (THUMB, "arm"),
    ] {
        let trace_file = std::env::temp_dir().join(format!("rax-user-trace-{pid}-{arch}.log"));
        let _ = std::fs::remove_file(&trace_file);
        let trace_str = trace_file.to_str().unwrap();
        if ARCHES.contains(&arch) {
            let case = cases().into_iter().find(|c| c.name == "hello").unwrap();
            check_case(arch, &case, &["--trace", trace_str], &[]);
        } else {
            let case = compat_cases(arch)
                .into_iter()
                .find(|c| c.name == "hello")
                .unwrap();
            check_case(arch, &case, &["--trace", trace_str], &[]);
        }
        let text = std::fs::read_to_string(&trace_file).expect("trace output file");
        let _ = std::fs::remove_file(&trace_file);
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines.len() >= 10,
            "{arch}: expected non-trivial instruction trace, got {} lines",
            lines.len()
        );
        assert!(
            lines
                .iter()
                .all(|l| l.starts_with("INS 0x") && l.contains(expected_isa)),
            "{arch}: malformed trace line in {:?}",
            &lines[..lines.len().min(5)]
        );
    }
}

/// Live differential against Docker. Requires a Docker daemon able to run
/// all three architectures and `RAX_USER_DOCKER_ORACLE=1`; without the
/// variable the test reports that it did not run (CI runs ignored tests, and
/// its runners cannot execute foreign-architecture containers).
#[test]
#[ignore = "requires Docker with binfmt support for x86_64, aarch64, and riscv64"]
fn live_docker_oracle() {
    use std::process::Command;
    if std::env::var_os("RAX_USER_DOCKER_ORACLE").is_none() {
        eprintln!("live_docker_oracle: NOT RUN (set RAX_USER_DOCKER_ORACLE=1)");
        return;
    }
    let root = fixtures();
    let ok = Command::new("docker")
        .args(["info"])
        .output()
        .is_ok_and(|o| o.status.success());
    assert!(ok, "docker is not available");
    let overrides = overrides();
    for arch in ARCHES {
        for case in cases() {
            // Same container setup and oracle substitutions as
            // record-expected.sh.
            let source = overrides.get(&(arch.to_string(), case.name.clone()));
            // The kernel oracle's cases, and copies of them, are not
            // Docker's to reproduce.
            let kernel = |a: &str| {
                overrides
                    .get(&(a.to_string(), case.name.clone()))
                    .is_some_and(|s| s == "kernel")
            };
            if kernel(arch) || source.is_some_and(|s| kernel(s)) {
                continue;
            }
            let oracle_arch = match source {
                Some(s) if !s.starts_with("qemu-") => s.as_str(),
                _ => arch,
            };
            let program = format!("/w/{oracle_arch}/{}", case.program);
            let mut cmd = Command::new("docker");
            cmd.args([
                "run",
                "--rm",
                "--init",
                "--security-opt",
                "seccomp=unconfined",
                "-i",
                "-e",
                "RAX_FIXTURE_VAR=set",
                "-v",
            ])
            .arg(format!("{}:/w:ro", root.join("bin").display()))
            .arg("alpine:latest");
            match source {
                Some(qemu) if qemu.starts_with("qemu-") => {
                    cmd.args([
                        "sh",
                        "-c",
                        "apk add -q \"$0\" >/dev/null 2>&1 && exec \"$@\"",
                    ])
                    .args([qemu.as_str(), qemu.as_str(), &program]);
                }
                _ => {
                    cmd.arg(&program);
                }
            }
            cmd.args(&case.args);
            cmd.stdin(match &case.stdin {
                Some(p) => std::process::Stdio::from(std::fs::File::open(root.join(p)).unwrap()),
                None => std::process::Stdio::null(),
            });
            let o = cmd.output().unwrap();
            let exe = root.join("bin").join(arch).join(&case.program);
            let mut args = vec![exe.to_str().unwrap()];
            args.extend(case.args.iter().map(String::as_str));
            let stdin = case.stdin.as_ref().map(|p| root.join(p));
            let r = run(
                &args,
                &[("RAX_FIXTURE_VAR", "set")],
                stdin.as_deref(),
                Duration::from_secs(120),
            );
            assert_eq!(r.stdout, o.stdout, "{arch}/{}: stdout", case.name);
            assert_eq!(r.status, o.status.code(), "{arch}/{}: status", case.name);
        }
    }
}
