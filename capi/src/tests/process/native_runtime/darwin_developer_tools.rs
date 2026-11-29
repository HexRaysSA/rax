//! Installed developer shims run with the calling guest's environment.

use super::*;

#[test]
#[ignore = "requires Xcode, Command Line Tools, and Rosetta on Apple silicon"]
fn installed_darwin_developer_directory_follows_guest_environment() {
    use std::process::Command;

    let path = "/bin/sh";
    let image = std::fs::read(path).expect("installed shell");
    let architectures: &[(&str, &str)] = if cfg!(target_arch = "aarch64") {
        &[("aarch64", "-arm64"), ("x86_64", "-x86_64")]
    } else {
        &[("x86_64", "-x86_64")]
    };
    let cases = [
        (
            "/Applications/Xcode.app/Contents/Developer",
            concat!(
                "export DEVELOPER_DIR=/Library/Developer/CommandLineTools; ",
                "test -x \"$DEVELOPER_DIR/usr/bin/git\" && exec /usr/bin/xcode-select --print-path"
            ),
            "/Library/Developer/CommandLineTools",
        ),
        (
            "/Library/Developer/CommandLineTools",
            "unset DEVELOPER_DIR; test -x /Applications/Xcode.app/Contents/Developer/usr/bin/git && exec /usr/bin/xcode-select --print-path",
            "/",
        ),
        (
            "/Applications/Xcode.app/Contents/Developer",
            "DEVELOPER_DIR=/Library/Developer/CommandLineTools exec /usr/bin/git --version",
            "git version ",
        ),
    ];
    let unavailable_clt_slice = |stderr: &[u8]| {
        let message = String::from_utf8_lossy(stderr);
        message.starts_with("xcrun: error: unable to load libxcrun")
            && message.contains("/Library/Developer/CommandLineTools/usr/lib/libxcrun.dylib")
            && message.contains("missing compatible architecture")
            && message.contains("need 'x86_64'")
    };
    for &(architecture, host_arch) in architectures {
        for (initial, script, prefix) in cases {
            let native = Command::new("/usr/bin/arch")
                .args([host_arch, path, "-c", script])
                .env_clear()
                .env("LC_ALL", "C")
                .env("PATH", "/usr/bin:/bin")
                .env("DEVELOPER_DIR", initial)
                .output()
                .unwrap();
            let exit = native
                .status
                .code()
                .expect("installed developer tool exited");
            if exit == 0 {
                assert!(native.stderr.is_empty());
                assert!(native.stdout.starts_with(prefix.as_bytes()));
            } else {
                // An ARM-only CLT libxcrun can be present on a Rosetta host.
                assert_eq!(architecture, "x86_64");
                assert_eq!(prefix, "git version ");
                assert!(unavailable_clt_slice(&native.stderr), "{:?}", native.stderr);
            }

            let options = serde_json::json!({
                "personality": "darwin",
                "architecture": architecture,
                "guest_path": path,
                "arguments": ["-c", script],
                "environment": {"LC_ALL": "C", "PATH": "/usr/bin:/bin", "DEVELOPER_DIR": initial},
                "native_runtime": true,
                "memory_bytes": 268435456,
            });
            let process = open(&image, &options.to_string());
            let capabilities = &info(&process)["capabilities"];
            assert_eq!(capabilities["native_runtime"], true);
            assert_eq!(capabilities["host_filesystem"], false);
            assert_eq!(capabilities["host_services"], false);
            let result = run_installed_posix_with_turn_limit(&process, path, 131_072);
            let stdout = capture_installed_posix_stream(&process, RAX_PROCESS_STDOUT);
            let stderr = capture_installed_posix_stream(&process, RAX_PROCESS_STDERR);
            assert_eq!(
                result.reason,
                RAX_PROCESS_EXITED,
                "{architecture}: {}",
                info(&process)
            );
            assert_eq!(result.exit_code, exit as u32, "{architecture}: {stderr:?}");
            assert_eq!(stdout, native.stdout, "{architecture}");
            if exit == 0 {
                assert_eq!(stderr, native.stderr, "{architecture}");
            } else {
                // dyld's search trace uses the guest's Cryptex path spelling.
                assert!(
                    unavailable_clt_slice(&stderr),
                    "{architecture}: {}",
                    String::from_utf8_lossy(&stderr)
                );
            }
        }
    }
}
