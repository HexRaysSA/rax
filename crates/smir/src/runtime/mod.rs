//! Native runtime infrastructure shared by host backends.

mod aarch64;
pub mod admission;
pub mod cache;
mod entry;
pub mod executable_memory;

pub use entry::ExecMem;

#[cfg(all(
    feature = "guest-hexagon",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod hexagon;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod riscv;

#[cfg(target_arch = "x86_64")]
mod x86_64;
