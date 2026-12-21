//! AArch32 architectural state and instruction semantics.

pub mod cp15;
pub mod cpu;
pub mod dcc;
pub mod instructions;
pub mod jazelle;
pub mod mmu_v5;
pub mod mmu_v6;
pub mod tcm;
pub mod xscale;

pub use rax_isa_arm::aarch32::vfp;
pub use rax_model_arm::aarch32::profile;

pub(crate) mod checkpoint;
pub(crate) mod events;
pub(crate) mod fp_controls;

pub(crate) mod fp_admission;
pub(crate) mod fp_traps;

pub(crate) mod short_vectors;

#[cfg(test)]
mod armv5_sys_tests;
