//! AArch64 execution and memory adapters.

pub use rax_isa_arm::aarch64::*;

#[cfg(all(test, feature = "user-linux"))]
mod el0_id;
