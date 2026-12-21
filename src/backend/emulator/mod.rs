//! Compatibility exports for software execution.
//!
//! `rax-backend` selects a CPU and board. `rax-backend-emulator` and the guest
//! ISA crates implement them.

pub mod aarch32;
pub mod aarch64;
pub mod armv6;
pub mod ebpf;
pub mod gsc;
pub mod hexagon;
pub mod riscv;
pub mod s5l8900;
pub mod x86_64;

pub use rax_backend::emulator::{EmulatorBackend, EmulatorVm};
pub use rax_backend_emulator::arm::cortex_m;
