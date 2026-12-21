//! AArch32 and Thumb CPU, instruction execution and architectural state.

pub mod checkpoint;
pub mod cp15;
pub mod cpu;
pub mod dcc;
pub mod events;
pub mod fp_controls;
pub mod fp_traps;
pub mod instructions;
pub mod jazelle;
pub mod mmu_v5;
pub mod mmu_v6;
pub mod tcm;
pub mod vfp;
pub mod xscale;

mod fp_admission;
mod short_vectors;

pub use rax_model_arm::aarch32::profile;
