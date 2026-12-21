//! Native runtime infrastructure shared by host backends.

mod aarch64;
pub mod admission;
pub mod cache;
pub mod executable_memory;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod riscv;

#[cfg(target_arch = "x86_64")]
mod x86_64;
