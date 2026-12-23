//! A32 and T32 instruction execution, floating-point admission and traps, and
//! the Jazelle and XScale instruction set extensions.

mod fp_admission;
pub mod fp_controls;
pub mod fp_traps;
pub mod instructions;
pub mod jazelle;
mod short_vectors;
pub mod vfp;
pub mod xscale;
