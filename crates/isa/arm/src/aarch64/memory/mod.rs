//! Stage-1 translation, data and instruction accesses, alignment checks and
//! the SMIR memory bridge.

pub mod mmu;

mod access;
mod alignment;
mod fault;
mod range;
mod smir;
#[cfg(test)]
mod tests;

pub(super) use fault::{fsc_for_fault, translation_fault_type_of};
pub use smir::Aarch64MemoryBridge;
