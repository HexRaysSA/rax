//! Native runtime infrastructure shared by host backends.

pub mod executable_memory;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod riscv;
