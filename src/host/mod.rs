//! Host-facing terminal, console, and clock integration.

pub mod board;
pub mod console;
pub mod terminal;

pub use rax_core::time;

pub(crate) mod x86_estimate;
