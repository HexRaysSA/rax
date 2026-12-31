//! Guest memory interface, Sv39 translation and architectural accesses.

pub use rax_model_riscv::memory::{
    AtomicOp, DeviceEffect, DeviceMoment, FlatMemory, MemError, MemResult, Memory, shared,
};

mod access;
mod log;
#[cfg(test)]
mod log_tests;
mod sv39;
#[cfg(test)]
mod tests;

pub(crate) use access::DataMemory;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) use sv39::{ACCESS_RULES, Mapped, Sv39};
pub(crate) use sv39::{Access, SATP_MODE_SHIFT, SATP_MODE_SV39};
