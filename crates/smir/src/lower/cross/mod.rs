//! Cross-ISA lowering.

pub mod arm;
#[cfg(all(feature = "jit", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub mod hexagon;
pub mod riscv;
