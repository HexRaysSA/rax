//! Cross-ISA lowering paths.

#[cfg(feature = "guest-arm")]
pub mod aarch32_guest_to_x86_64_host;
#[cfg(feature = "guest-arm")]
pub mod aarch64_guest_to_x86_64_host;
pub use rax_smir::abi::aarch64::x86_64 as aarch64_x86_abi;
pub use rax_smir::abi::riscv::helpers as riscv_x86_64_abi;
#[cfg(all(
    feature = "guest-hexagon",
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) use rax_smir::lower::cross::hexagon;
#[cfg(feature = "guest-riscv")]
pub use rax_smir::lower::cross::riscv::{
    aarch64 as riscv_guest_to_aarch64_host, x86_64 as riscv_guest_to_x86_64_host,
};
