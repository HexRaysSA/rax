//! The other tests with code that uses no optional extension of the host.
//!
//! An x86-64 host without AVX2 and the extensions of its generation calls
//! helpers for floating-point, vector and AES instructions and needs other
//! sequences for bit operations. `RAX_JIT_HOST_BASELINE` selects this code. A
//! process reads the variable once, so another one runs the tests with it.

use std::process::Command;

const VARIABLE: &str = "RAX_JIT_HOST_BASELINE";

#[test]
fn code_without_host_extensions_matches_direct_execution() {
    if std::env::var_os(VARIABLE).is_some() {
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .env(VARIABLE, "1")
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{report}");
    // A filter that matched no test would succeed as well.
    let summary = report.lines().find(|line| line.starts_with("test result:"));
    let passed = summary
        .and_then(|line| line.split_whitespace().nth(3))
        .and_then(|count| count.parse::<usize>().ok());
    assert!(passed.is_some_and(|count| count > 20), "{report}");
}
