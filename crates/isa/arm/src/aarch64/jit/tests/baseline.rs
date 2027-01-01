//! Tests of vector code that uses no optional extension of the host.
//!
//! An x86-64 host without SSE4.2 or AVX2 needs other sequences for many vector
//! operations, and an AArch64 host of Armv8.0 for atomic operations and for every
//! newer vector instruction. `RAX_JIT_HOST_BASELINE` selects this code. A process
//! reads the variable once, so another one runs the tests with it.

use std::process::Command;

const VARIABLE: &str = "RAX_JIT_HOST_BASELINE";

/// The tests that run every encoding, those with ordinary operands and those with
/// special FP values.
const TESTS: [&str; 6] = [
    "aarch64::jit::tests::regions::encodings::native_code_matches",
    "aarch64::jit::tests::regions::elements::",
    "aarch64::jit::tests::regions::float_controls::",
    "aarch64::jit::tests::regions::functions::",
    "aarch64::jit::tests::regions::scalars::",
    "aarch64::jit::tests::regions::vectors::",
];

#[test]
fn code_without_host_extensions_matches_the_interpreter() {
    if std::env::var_os(VARIABLE).is_some() {
        return;
    }
    let baselines: &[&str] = if cfg!(target_arch = "x86_64") {
        // With SSE4.2, but without AVX2, then also without AES-NI and PCLMULQDQ, and with
        // nothing but SSE2.
        &["sse4.2", "nehalem", "1"]
    } else {
        // Armv8.0.
        &["1"]
    };
    for baseline in baselines {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(TESTS)
            .env(VARIABLE, baseline)
            .output()
            .unwrap();
        let report = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{baseline}: {report}");
        // Filters that match no test would succeed as well.
        let summary = report.lines().find(|line| line.starts_with("test result:"));
        let passed = summary
            .and_then(|line| line.split_whitespace().nth(3))
            .and_then(|count| count.parse::<usize>().ok());
        assert!(
            passed.is_some_and(|count| count >= TESTS.len()),
            "{baseline}: {report}"
        );
    }
}
