pub use rax_smir::lower::cross::arm::aarch64::x86_64::*;

#[cfg(all(test, feature = "smir-jit", target_arch = "x86_64"))]
mod tests;
