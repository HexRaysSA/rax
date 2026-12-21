//! Google Security Chip firmware loading and runtime re-exports.

pub mod image;

pub use rax_backend_emulator::riscv::boards::gsc as runtime;
pub use runtime::GscVcpu;
