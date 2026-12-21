//! SMIR execution state, memory interfaces and shared IR exports.

pub use rax_smir::ir::*;
pub use rax_smir_interpreter::context;

#[cfg(test)]
mod aarch64_state_tests;
#[cfg(test)]
mod x86_native_replay_tests;
#[cfg(test)]
mod x86_retirement_tests;
