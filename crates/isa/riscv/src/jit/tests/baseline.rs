//! Tests of code that uses no optional extension of the host.
//!
//! An x86-64 host without AVX2, FMA and F16C computes fused operations of scalars
//! with integers, and with SSE4.2 it has other sequences for all vector
//! instructions. An AArch64 host of Armv8.0 also has loops for atomic operations and
//! other sequences for vectors of halves, AES and carry-less products.
//! `RAX_JIT_HOST_BASELINE` selects this code. A process reads the variable once, so
//! another one runs the tests with it.

use std::process::Command;

const VARIABLE: &str = "RAX_JIT_HOST_BASELINE";

/// The tests with every scalar operation, with ordinary operands and with special
/// ones. All of them require that generated code calls nothing.
const SCALAR_TESTS: [&str; 9] = [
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

/// Tests of everything else that has other code there: atomic operations, special
/// vector elements, and every instruction with ordinary operands.
const REPLACEMENT_TESTS: [&str; 5] = [
    "jit::tests::reservations::",
    "special_vector_elements_are_inline",
    "special_widening_vector_elements_are_inline",
    "special_vector_elements_convert_to_integers_inline",
    "ordinary_states_need_no_helper",
];

#[test]
fn operations_without_host_extensions_are_inline() {
    if std::env::var_os(VARIABLE).is_some() {
        return;
    }
    let all: Vec<_> = SCALAR_TESTS.into_iter().chain(REPLACEMENT_TESTS).collect();
    if cfg!(target_arch = "aarch64") {
        run_with("1", &all);
    } else {
        run_with("1", &SCALAR_TESTS);
        // The variable adds nothing to an older host.
        if super::census::host_has_all_extensions() {
            run_with("sse4.2", &all);
            run_with("nehalem", &all);
        }
    }
}

fn run_with(level: &str, tests: &[&str]) {
    let output = Command::new(std::env::current_exe().unwrap())
        .args(tests)
        .env(VARIABLE, level)
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{level}: {report}");
    // Filters that match no test would succeed as well.
    let summary = report.lines().find(|line| line.starts_with("test result:"));
    let passed = summary
        .and_then(|line| line.split_whitespace().nth(3))
        .and_then(|count| count.parse::<usize>().ok());
    assert!(
        passed.is_some_and(|count| count >= tests.len()),
        "{level}: {report}"
    );
}
