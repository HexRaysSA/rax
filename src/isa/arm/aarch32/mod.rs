//! AArch32 compatibility exports and cross-component CPU tests.

pub(crate) use rax_isa_arm::aarch32::{checkpoint, events, fp_controls, fp_traps};
pub use rax_isa_arm::aarch32::{cp15, cpu, dcc, instructions, mmu_v5, mmu_v6, profile, tcm, vfp};

pub mod jazelle;
pub mod xscale;

#[cfg(all(test, feature = "all-guests"))]
mod armv5_sys_tests;
