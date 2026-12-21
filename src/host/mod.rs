//! Host-facing terminal, console, and clock integration.

pub use rax_core::time;
pub use rax_host::{console, terminal};
#[cfg(feature = "all-guests")]
pub use rax_vm::host::board;
