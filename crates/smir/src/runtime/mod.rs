//! Native runtime infrastructure shared by host backends.

mod aarch64;
pub mod admission;
pub mod arrivals;
pub mod cache;
pub mod distances;
mod entry;
pub mod executable_memory;
pub mod page_changes;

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
#[cfg(target_arch = "x86_64")]
pub use x86_64::x86_level_change_entry;
