//! Guest state layouts shared by native emitters and runtime adapters.

pub mod aarch32;
pub mod aarch64;
#[cfg(feature = "guest-ebpf")]
pub mod ebpf;
pub mod hexagon;
pub mod recent_pages;
pub mod riscv;
pub mod x86_64;
