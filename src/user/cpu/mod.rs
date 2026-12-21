//! Compatibility paths for process CPU adapters.

pub use rax_user_cpu::{AccessFault, AccessFaultKind, CpuAddressSpace, Isa};

#[cfg(feature = "guest-riscv")]
pub use rax_user_cpu::riscv64;
#[cfg(feature = "guest-x86_64")]
pub use rax_user_cpu::x86_64;
#[cfg(feature = "guest-arm")]
pub use rax_user_cpu::{aarch32 as arm, aarch64};

pub mod memory {
    pub use rax_user_cpu::memory::*;

    #[cfg(all(test, feature = "user-linux"))]
    mod tests;
}

#[cfg(all(test, feature = "user-linux"))]
mod tests;
