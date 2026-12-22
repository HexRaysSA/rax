//! Compatibility exports and tests spanning optimization and execution.

pub use rax_smir::optimize::*;

#[cfg(all(test, feature = "guest-x86_64"))]
mod tests;
