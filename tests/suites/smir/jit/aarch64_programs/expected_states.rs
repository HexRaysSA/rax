//! Comparison of every execution path with final states that the test computes
//! itself: direct execution, SMIR interpretation, lowered code on either host,
//! and on AArch64 hosts the instructions themselves.

use super::{
    AArch64Config, OptLevel, ProgramState, execute_direct_with, execute_smir, lift_program,
    optimize_function,
};

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
use super::{SmirFunction, native_host::NativeCode};

/// Initial states with the final state that each one leads to.
pub(super) type Runs = [(ProgramState, ProgramState)];

/// A guest with FEAT_FP16.
pub(super) fn half_precision_config() -> AArch64Config {
    AArch64Config::v8_2()
}

/// Whether the entry code keeps the host register of this name for itself.
pub(super) fn is_reserved(register: usize) -> bool {
    matches!(register, 18 | 28 | 30)
}

/// Runs the instructions themselves, unless the host lacks half precision.
#[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
fn check_hardware(program: &[u32], runs: &Runs, case: &str) {
    let half_precision = program.iter().any(|word| word & 0x1fe0_0000 == 0x1ee0_0000);
    if half_precision && !std::arch::is_aarch64_feature_detected!("fp16") {
        eprintln!("{case}: not executed, the host has no FEAT_FP16");
        return;
    }
    let code = NativeCode::assembled(program);
    for (initial, expected) in runs {
        assert_eq!(code.execute(initial), *expected, "{case}: host instruction");
    }
}

/// Lowers a function for this host and compares its results.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn check_native(function: &SmirFunction, runs: &Runs, case: &str) {
    let native = NativeCode::compile(function, true, case);
    for (initial, expected) in runs {
        assert_eq!(
            native.execute(initial),
            *expected,
            "{case}: native code from {initial:x?}"
        );
    }
}

/// Compares every execution path with the expected final states. A program that
/// names a `reserved` general-purpose register does not run on the host itself.
pub(super) fn check(program: &[u32], runs: &Runs, reserved: bool, case: &str) {
    for (initial, expected) in runs {
        assert_eq!(
            execute_direct_with(half_precision_config(), program, initial),
            *expected,
            "{case}: direct execution of {initial:x?}"
        );
    }
    #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
    if !reserved {
        check_hardware(program, runs, case);
    }
    #[cfg(not(all(feature = "smir-jit", target_arch = "aarch64")))]
    let _ = reserved;

    let function = lift_program(program);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let mut optimized = function.clone();
        optimize_function(&mut optimized, level);
        for (initial, expected) in runs {
            assert_eq!(
                execute_smir(&optimized, initial),
                *expected,
                "{case}: SMIR {level:?} from {initial:x?}"
            );
        }
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        check_native(&optimized, runs, &format!("{case}, {level:?}"));
    }
}
