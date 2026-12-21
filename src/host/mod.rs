//! Host-facing terminal, console, and clock integration.

#[cfg(feature = "all-guests")]
pub mod board;

pub use rax_core::time;
pub use rax_host::{console, terminal};
