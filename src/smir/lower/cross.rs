//! Cross-ISA lowering paths.

pub use rax_smir::abi::aarch64::x86_64 as aarch64_x86_abi;
pub use rax_smir::abi::riscv::helpers as riscv_x86_64_abi;
#[cfg(feature = "guest-arm")]
pub use rax_smir::lower::cross::arm::{
    aarch32::x86_64 as aarch32_guest_to_x86_64_host,
    aarch64::x86_64 as aarch64_guest_to_x86_64_host,
};
#[cfg(feature = "guest-riscv")]
pub use rax_smir::lower::cross::riscv::{
    aarch64 as riscv_guest_to_aarch64_host, x86_64 as riscv_guest_to_x86_64_host,
};
