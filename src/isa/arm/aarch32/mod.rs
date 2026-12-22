//! AArch32 compatibility exports.

pub(crate) use rax_isa_arm::aarch32::{checkpoint, events, fp_controls, fp_traps};
pub use rax_isa_arm::aarch32::{
    cp15, cpu, dcc, instructions, jazelle, mmu_v5, mmu_v6, profile, tcm, vfp, xscale,
};
