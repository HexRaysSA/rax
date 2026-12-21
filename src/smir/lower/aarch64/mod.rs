//! AArch64 host lowering, thread policy and CPU-backed execution tests.

pub mod tso;
pub use rax_smir::lower::aarch64::*;
pub use tso::TsoPolicy;

#[cfg(test)]
mod fixtures;
#[cfg(test)]
use fixtures::*;
#[cfg(test)]
mod tests;
