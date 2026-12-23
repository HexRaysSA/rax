//! Guest memory interface, Sv39 translation and architectural accesses.

pub use rax_model_riscv::memory::{AtomicOp, FlatMemory, MemError, MemResult, Memory, shared};

mod access;
mod sv39;
#[cfg(test)]
mod tests;

pub(crate) use access::DataMemory;
pub(crate) use sv39::{Access, SATP_MODE_SHIFT, SATP_MODE_SV39};
