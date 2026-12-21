//! Compatibility paths for process CPU adapters.

pub use rax_user_cpu::{AccessFault, AccessFaultKind, CpuAddressSpace, Isa};
pub use rax_user_cpu::{aarch32 as arm, aarch64, riscv64, x86_64};

pub mod memory {
    pub use rax_user_cpu::memory::*;

    #[cfg(test)]
    mod tests;
}

#[cfg(test)]
mod tests;
