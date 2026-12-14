//! AArch32 architectural state and instruction semantics.

pub mod cp15;
pub mod cpu;
pub mod instructions;
pub mod mmu_v6;
pub mod profile;
pub mod vfp;

pub(crate) mod checkpoint;
pub(crate) mod events;
pub(crate) mod fp_controls;

pub(crate) mod fp_admission;
pub(crate) mod fp_traps;

pub(crate) mod short_vectors;
