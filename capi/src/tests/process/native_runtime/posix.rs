//! Compare installed POSIX utilities with native controls through the C process API.

use super::*;

/// Stock POSIX utilities may live in either directory on Linux hosts.
pub(super) fn installed_posix_utility(
    preferred: &'static str,
    alternate: &'static str,
) -> &'static str {
    [preferred, alternate]
        .into_iter()
        .find(|path| std::path::Path::new(path).is_file())
        .unwrap_or_else(|| panic!("installed utility missing at {preferred} and {alternate}"))
}

/// Whether the installed Mach-O program at `path` has code for the architecture
/// of this test. Newer versions of macOS install some programs without x86-64
/// code. Prints a message when the caller has to skip its comparison.
#[cfg(target_os = "macos")]
fn has_code_for_this_host(path: &str) -> bool {
    /// Bytes of a `fat_arch` record, which starts with the CPU type.
    const RECORD_BYTES: usize = 20;
    const UNIVERSAL_MAGIC: u32 = 0xcafe_babe;
    const CPU_TYPE_X86_64: u32 = 0x0100_0007;
    const CPU_TYPE_ARM64: u32 = 0x0100_000c;
    let cpu_type = if cfg!(target_arch = "x86_64") {
        CPU_TYPE_X86_64
    } else {
        CPU_TYPE_ARM64
    };
    let program = std::fs::read(path).unwrap();
    let word = |offset: usize| {
        let bytes: [u8; 4] = program[offset..offset + 4].try_into().unwrap();
        u32::from_be_bytes(bytes)
    };
    let has_code = if word(0) == UNIVERSAL_MAGIC {
        (0..word(4) as usize).any(|index| word(8 + RECORD_BYTES * index) == cpu_type)
    } else {
        word(4).swap_bytes() == cpu_type
    };
    if !has_code {
        eprintln!("skipped: {path} has no {} code", std::env::consts::ARCH);
    }
    has_code
}

pub(super) fn compare_installed_posix_output(
    personality: &str,
    path: &str,
    arguments: &[&str],
    environment: &[(&str, &str)],
    expected_stdout: &[u8],
) {
    compare_installed_posix_with_input(
        personality,
        path,
        arguments,
        environment,
        b"",
        expected_stdout,
    );
}

pub(super) fn compare_installed_posix_with_input(
    personality: &str,
    path: &str,
    arguments: &[&str],
    environment: &[(&str, &str)],
    input: &[u8],
    expected_stdout: &[u8],
) {
    #[cfg(target_os = "macos")]
    if personality == "darwin" && !has_code_for_this_host(path) {
        return;
    }
    compare_installed_posix_with_control(
        std::process::Command::new(path),
        personality,
        path,
        arguments,
        environment,
        input,
        expected_stdout,
        INSTALLED_POSIX_DEFAULT_TURNS,
    );
}

pub(super) fn compare_installed_posix_with_control(
    mut command: std::process::Command,
    personality: &str,
    path: &str,
    arguments: &[&str],
    environment: &[(&str, &str)],
    input: &[u8],
    expected_stdout: &[u8],
    max_turns: u64,
) {
    use std::io::Write;
    use std::process::Stdio;

    command
        .args(arguments)
        .env_clear()
        .envs(environment.iter().copied());
    let native = if input.is_empty() {
        command.output().unwrap()
    } else {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(input).unwrap();
        child.wait_with_output().unwrap()
    };
    assert!(native.status.success());
    assert_eq!(native.stdout, expected_stdout);
    assert!(native.stderr.is_empty());

    let options = serde_json::json!({
        "personality": personality,
        "guest_path": path,
        "arguments": arguments,
        "environment": environment.iter().copied().collect::<std::collections::BTreeMap<_, _>>(),
        "native_runtime": true,
        "memory_bytes": 268435456,
    });
    let process = open(&std::fs::read(path).unwrap(), &options.to_string());
    if !input.is_empty() {
        assert_eq!(
            rax_process_stdin_feed(process.0, input.as_ptr(), input.len()),
            RaxStatus::Ok
        );
    }
    let state = info(&process);
    assert_eq!(state["capabilities"]["native_runtime"], true);
    assert_eq!(state["capabilities"]["host_filesystem"], false);
    assert_eq!(state["capabilities"]["host_services"], false);
    let result = run_installed_posix_with_turn_limit(&process, path, max_turns);
    let stdout = capture_installed_posix_stream(&process, RAX_PROCESS_STDOUT);
    let stderr = capture_installed_posix_stream(&process, RAX_PROCESS_STDERR);
    assert_eq!(result.exit_code, 0, "{}", String::from_utf8_lossy(&stderr));
    assert_eq!(stdout, native.stdout);
    assert_eq!(stderr, native.stderr);
}

pub(super) fn isolate_posix_control_descriptors(command: &mut std::process::Command) {
    use std::io;
    use std::os::unix::process::CommandExt;

    #[cfg(target_os = "linux")]
    let descriptor_directory = "/proc/self/fd";
    #[cfg(target_os = "macos")]
    let descriptor_directory = "/dev/fd";

    // Include already open descriptors above a lowered RLIMIT_NOFILE.
    let highest_open = std::fs::read_dir(descriptor_directory)
        .unwrap()
        .map(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_str()
                .unwrap()
                .parse::<u32>()
                .unwrap()
        })
        .max()
        .unwrap();
    // SAFETY: sysconf takes no pointer arguments.
    let open_limit = unsafe { libc::sysconf(libc::_SC_OPEN_MAX) };
    let last_fd = u32::try_from(open_limit)
        .unwrap()
        .saturating_sub(1)
        .max(highest_open);
    // SAFETY: the child callback only makes direct fd syscalls and reports OS errors.
    // Marking descriptors instead of closing them preserves Rust's exec-error pipe.
    unsafe {
        command.pre_exec(move || {
            #[cfg(target_os = "linux")]
            if libc::syscall(
                libc::SYS_close_range,
                3u32,
                u32::MAX,
                libc::CLOSE_RANGE_CLOEXEC,
            ) == 0
            {
                return Ok(());
            }
            // Older kernels and restricted runners may not support close_range.
            for fd in 3..=last_fd {
                if libc::fcntl(fd as libc::c_int, libc::F_SETFD, libc::FD_CLOEXEC) == -1 {
                    let error = io::Error::last_os_error();
                    if error.raw_os_error() != Some(libc::EBADF) {
                        return Err(error);
                    }
                }
            }
            Ok(())
        });
    }
}
