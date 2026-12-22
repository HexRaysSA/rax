//! Compatibility exports for software execution.
//!
//! `rax-backend` selects a CPU and board. `rax-backend-emulator` and the guest
//! ISA crates implement them.

#[cfg(feature = "guest-arm")]
pub mod aarch32;
#[cfg(feature = "guest-arm")]
pub mod aarch64;
#[cfg(feature = "guest-arm")]
pub mod armv6;
#[cfg(feature = "guest-ebpf")]
pub mod ebpf;
#[cfg(feature = "guest-riscv")]
pub mod gsc;
#[cfg(feature = "guest-hexagon")]
pub mod hexagon;
#[cfg(feature = "guest-riscv")]
pub mod riscv;
#[cfg(feature = "guest-arm")]
pub mod s5l8900;
#[cfg(feature = "guest-x86_64")]
pub mod x86_64;

pub use rax_backend::emulator::{EmulatorBackend, EmulatorVm};
#[cfg(feature = "guest-arm")]
pub use rax_isa_arm::cortex_m::adapter as cortex_m;
