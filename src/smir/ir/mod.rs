//! SMIR execution state, memory interfaces and shared IR exports.

mod aarch64_state;
pub mod context;
pub mod memory;

pub use rax_smir::ir::*;

#[cfg(test)]
mod aarch64_state_tests;
#[cfg(test)]
mod x86_native_replay_tests;
#[cfg(test)]
mod x86_retirement_tests;
