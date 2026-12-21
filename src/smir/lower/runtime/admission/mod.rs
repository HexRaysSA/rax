//! Native admission by guest ISA and host target.

mod aarch32;
mod aarch32_to_aarch64;
mod aarch32_to_x86_64;
mod aarch64;
mod aarch64_to_x86_64;
mod x86_64_to_aarch64;

pub use aarch32_to_aarch64::*;
pub use aarch32_to_x86_64::*;
pub use aarch64::*;
pub use aarch64_to_x86_64::*;
pub use x86_64_to_aarch64::*;
