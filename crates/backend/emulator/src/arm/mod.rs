//! Arm software execution backends.
//!
//! The AArch32 and Cortex-M adapters live in `rax-isa-arm` because they use no
//! platform devices.

pub mod aarch64;
pub mod boards;

pub use rax_isa_arm::aarch32::adapter as aarch32;
pub use rax_isa_arm::cortex_m::adapter as cortex_m;
