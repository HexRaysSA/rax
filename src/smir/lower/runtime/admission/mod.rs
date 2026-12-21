//! Native admission for Arm guests and x86-64 guests on AArch64 hosts.

mod x86_64_to_aarch64;

pub use rax_smir::runtime::admission::*;
pub use x86_64_to_aarch64::*;
