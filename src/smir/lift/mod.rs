//! Guest lifters implementing the shared SMIR lifting interface.

#[cfg(feature = "guest-x86_64")]
pub mod x86_64;

pub use rax_smir::lift::*;

#[cfg(all(test, feature = "guest-arm"))]
mod armv5_tests;
#[cfg(all(test, feature = "guest-hexagon"))]
mod hexagon_tests;
#[cfg(all(test, feature = "guest-riscv"))]
mod riscv_tests;
