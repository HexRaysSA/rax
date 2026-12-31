//! Tests of scalar floating-point code that uses no optional extension of the
//! host.
//!
//! An x86-64 host without AVX2, FMA and F16C computes fused operations and
//! binary16 results with integers, as an AArch64 host without FEAT_FP16 does for
//! the latter. `RAX_JIT_HOST_BASELINE` selects this code. A process reads the
//! variable once, so another one runs the tests with it.

use std::process::Command;

const VARIABLE: &str = "RAX_JIT_HOST_BASELINE";

/// The tests with every scalar operation, with ordinary operands and with special
/// ones. All of them require that generated code calls nothing.
const TESTS: [&str; 9] = [
    "fused_results_next_to_the_smallest_normal_number_underflow",
    "integers_round_in_another_mode_inline",
    "numbers_out_of_range_convert_to_integers_inline",
    "ordinary_numbers_round_in_another_mode_inline",
    "results_replace_operands_in_another_mode",
    "special_numbers_convert_between_formats_inline",
    "special_numbers_round_in_another_mode_inline",
    "special_numbers_round_to_integral_values_inline",
    "special_scalars_are_inline",
];

#[test]
fn scalar_operations_without_host_extensions_are_inline() {
    if std::env::var_os(VARIABLE).is_some() {
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args(TESTS)
        .env(VARIABLE, "1")
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{report}");
    // Filters that match no test would succeed as well.
    let summary = report.lines().find(|line| line.starts_with("test result:"));
    let passed = summary
        .and_then(|line| line.split_whitespace().nth(3))
        .and_then(|count| count.parse::<usize>().ok());
    assert!(passed.is_some_and(|count| count >= TESTS.len()), "{report}");
}
