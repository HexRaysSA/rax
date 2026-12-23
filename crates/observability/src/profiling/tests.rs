//! The end of a profiled run, each case in a child process, because the
//! profiler and stderr belong to a whole process.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{self, Command, Stdio};
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use super::*;

/// The path of the JSON profile, set in a child process.
const PROFILE: &str = "RAX_PROFILING_TEST_PROFILE";
/// Selects a variant of a case.
const VARIANT: &str = "RAX_PROFILING_TEST_VARIANT";

/// Exit code of a child that reached its end, distinct from those of the test
/// harness.
const FINISHED: i32 = 42;

/// The longest wait in a child process. Only a failed test reaches it.
const LIMIT: Duration = Duration::from_secs(60);

fn child_profile() -> Option<PathBuf> {
    std::env::var_os(PROFILE).map(PathBuf::from)
}

fn start_profiler(profile: &Path, live_interval: u64) {
    init(ProfilingConfig {
        track_memory: true,
        live_interval,
        json_path: Some(profile.to_path_buf()),
    });
}

fn execute_nop() {
    end_instruction(build_simple_opcode_key(0x90), begin_instruction());
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    let started = Instant::now();
    while !condition() {
        assert!(started.elapsed() < LIMIT);
        thread::yield_now();
    }
}

/// The number of instructions in a complete profile, which also lists each of
/// them in its breakdown.
fn profiled_instructions(profile: &Path) -> u64 {
    let text = std::fs::read(profile).unwrap();
    let report: serde_json::Value = serde_json::from_slice(&text).unwrap();
    let listed = report["instructions"].as_array().unwrap().iter();
    let listed: u64 = listed.map(|entry| entry["count"].as_u64().unwrap()).sum();
    assert!(listed > 0, "the breakdown is empty");
    report["metadata"]["total_instructions"].as_u64().unwrap()
}

/// The profile of a child process, removed at the end of the test.
struct Profile(PathBuf);

impl Profile {
    fn new(name: &str) -> Self {
        let name = format!("rax-profiling-{}-{name}.json", process::id());
        Self(std::env::temp_dir().join(name))
    }

    /// A command that runs the test `name` again in a child process.
    fn child(&self, name: &str, variant: &str) -> Command {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .arg("--exact")
            .arg(format!("profiling::tests::{name}"))
            .arg("--nocapture")
            .env(PROFILE, &self.0)
            .env(VARIANT, variant)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        command
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn shutdown_exports_the_profile_without_a_reader_of_stderr() {
    if let Some(profile) = child_profile() {
        let variant = std::env::var(VARIANT).unwrap();
        start_profiler(&profile, u64::from(variant == "live reports"));

        eprintln!("ready");
        std::io::stdin().read_to_end(&mut Vec::new()).unwrap();
        // A process that another test is starting has a copy of the read end
        // until it calls exec.
        wait_until(|| writeln!(std::io::stderr(), "still read").is_err());

        execute_nop();
        if variant == "failed thread" {
            thread::spawn(|| collector::with_profiler(|_| panic!("the profiler is in use")))
                .join()
                .unwrap_err();
        }
        shutdown();
        process::exit(FINISHED);
    }

    for variant in ["no live reports", "live reports", "failed thread"] {
        let name = "shutdown_exports_the_profile_without_a_reader_of_stderr";
        let profile = Profile::new("no-reader");
        let mut child = profile
            .child(name, variant)
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        let mut stderr = BufReader::new(child.stderr.take().unwrap()).lines();
        assert!(stderr.any(|line| line.unwrap() == "ready"), "{variant}");
        drop(stderr);
        drop(child.stdin.take());

        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(FINISHED), "{variant}");
        assert_eq!(profiled_instructions(&profile.0), 1, "{variant}");
    }
}

#[test]
fn shutdown_exports_the_profile_while_the_reader_of_stderr_stalls() {
    if let Some(profile) = child_profile() {
        start_profiler(&profile, 1);
        // Live reports fill the pipe, and then the thread that prints them
        // blocks.
        thread::spawn(|| {
            loop {
                execute_nop();
            }
        });
        let mut seen = (0, Instant::now());
        while seen.0 == 0 || seen.1.elapsed() < Duration::from_millis(300) {
            let total = total_instructions();
            if total != seen.0 {
                seen = (total, Instant::now());
            }
            thread::sleep(Duration::from_millis(1));
        }

        // The live exports wrote this file. Only the shutdown can replace it.
        let _ = std::fs::remove_file(&profile);
        thread::spawn(shutdown);
        let started = Instant::now();
        while !profile.exists() {
            // A failed assertion could not print its message either.
            if started.elapsed() > Duration::from_secs(10) {
                process::exit(1);
            }
            thread::sleep(Duration::from_millis(1));
        }
        process::exit(FINISHED);
    }

    let name = "shutdown_exports_the_profile_while_the_reader_of_stderr_stalls";
    let profile = Profile::new("stalled-reader");
    let mut child = profile
        .child(name, "")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stalled = child.stderr.take().unwrap();
    let status = child.wait().unwrap();
    drop(stalled);
    assert_eq!(status.code(), Some(FINISHED));
}

#[test]
fn no_live_export_follows_the_shutdown() {
    if let Some(profile) = child_profile() {
        start_profiler(&profile, 1);
        for _ in 0..4 {
            thread::spawn(|| {
                loop {
                    execute_nop();
                }
            });
        }
        wait_until(|| profile.exists());

        shutdown();
        assert!(profiled_instructions(&profile) > 0);
        std::fs::remove_file(&profile).unwrap();
        thread::sleep(Duration::from_millis(100));
        assert!(!profile.exists());
        process::exit(FINISHED);
    }

    for _ in 0..8 {
        let profile = Profile::new("live");
        let status = profile
            .child("no_live_export_follows_the_shutdown", "")
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(FINISHED));
    }
}

#[test]
fn every_shutdown_returns_after_the_export() {
    if let Some(profile) = child_profile() {
        start_profiler(&profile, 0);
        execute_nop();
        // Either thread may export, and each merges only its own samples.
        flush_current_thread();

        let together = Barrier::new(2);
        let finish = || {
            together.wait();
            shutdown();
            assert_eq!(profiled_instructions(&profile), 1);
        };
        thread::scope(|scope| {
            scope.spawn(finish);
            finish();
        });
        process::exit(FINISHED);
    }

    for _ in 0..8 {
        let profile = Profile::new("shutdown");
        let status = profile
            .child("every_shutdown_returns_after_the_export", "")
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(FINISHED));
    }
}
