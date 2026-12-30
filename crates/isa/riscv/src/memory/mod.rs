//! Guest memory interface, Sv39 translation and architectural accesses.

pub use rax_model_riscv::memory::{AtomicOp, FlatMemory, MemError, MemResult, Memory, shared};

mod access;
mod log;
#[cfg(test)]
mod log_tests;
mod sv39;
#[cfg(test)]
mod tests;

pub(crate) use access::DataMemory;
pub(crate) use sv39::{Access, SATP_MODE_SHIFT, SATP_MODE_SV39};
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) use sv39::{Mapped, Sv39};
