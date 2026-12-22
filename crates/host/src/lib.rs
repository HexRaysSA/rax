//! Host console input, terminal lifecycle and interrupt handling shared by the
//! VM and CPU backends.

pub mod console;
#[cfg(all(any(unix, windows), not(target_family = "wasm")))]
pub mod interrupt;
pub mod terminal;
