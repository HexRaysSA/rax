//! SMIR execution state, memory interfaces and shared IR exports.

pub use rax_smir::ir::*;
pub use rax_smir_interpreter::context;

#[cfg(all(test, feature = "guest-arm"))]
mod aarch64_state_tests;
#[cfg(all(test, feature = "guest-x86_64"))]
mod x86_native_replay_tests;
#[cfg(all(test, feature = "guest-x86_64"))]
mod x86_retirement_tests;
