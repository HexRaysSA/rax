//! Shared lowering interfaces and register allocation.

mod common;
#[cfg(all(feature = "jit", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub mod cross;
pub mod regalloc;
pub mod x86_64;

pub use common::*;
