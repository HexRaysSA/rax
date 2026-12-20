//! smir::lift::x86_64::simd submodules

mod amx_disabled;
mod evex;
mod opmask;
mod sse;
mod vector;
pub(crate) use vector::x86_fp_binary_operation;
mod vex;
mod vex_blend;
mod vex_bmi;
mod vex_bmi_dispatch;
mod vex_chunk;
mod vex_mulx;
mod xop;
