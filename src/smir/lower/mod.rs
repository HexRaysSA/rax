//! Host emitters, cross-architecture lowering and execution of native blocks.

pub mod aarch64;
pub mod cross;
#[cfg(feature = "smir-jit")]
pub mod runtime;
pub mod x86_64;

#[cfg(all(test, feature = "guest-x86_64"))]
mod validation;

pub use rax_smir::abi::aarch64::*;
pub use rax_smir::abi::riscv::{
    RV_FAST_TLB_BITS, RV_FAST_TLB_MASK, RV_FAST_TLB_SIZE, RvFastTlbEntry,
};
pub use rax_smir::abi::x86_64::*;
pub use rax_smir::lower::*;

#[cfg(feature = "guest-arm")]
pub use cross::aarch64_guest_to_x86_64_host as aarch64_x86;
pub use x86_64::avx10;
