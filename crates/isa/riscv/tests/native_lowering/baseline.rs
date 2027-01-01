//! The other tests with code that uses no optional extension of the host.
//!
//! Such a host needs other sequences for bit operations and floating-point
//! numbers. An x86-64 host without SSE4.2 also calls helpers for vector and AES
//! instructions. `RAX_JIT_HOST_BASELINE` selects this code. A process reads the
//! variable once, so another one runs the tests with it.

use std::process::Command;

const VARIABLE: &str = "RAX_JIT_HOST_BASELINE";

#[test]
fn code_without_host_extensions_matches_direct_execution() {
    if std::env::var_os(VARIABLE).is_some() {
        return;
    }
    for level in ["1", "sse4.2", "nehalem"] {
        // All values have the same meaning on an AArch64 host.
        if level == "1" || cfg!(target_arch = "x86_64") {
            run_with(level);
        }
    }
}

fn run_with(level: &str) {
    let output = Command::new(std::env::current_exe().unwrap())
        .env(VARIABLE, level)
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{level}: {report}");
    // A filter that matched no test would succeed as well.
    let summary = report.lines().find(|line| line.starts_with("test result:"));
    let passed = summary
        .and_then(|line| line.split_whitespace().nth(3))
        .and_then(|count| count.parse::<usize>().ok());
    assert!(passed.is_some_and(|count| count > 20), "{level}: {report}");
}
