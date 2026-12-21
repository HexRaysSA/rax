//! Advanced SIMD, FP, and crypto instruction execution

use crate::aarch64::cpu::*;

// ---- module tree (auto-split) ----
mod arith;
mod crypto;
mod fp;
mod permute;
mod shift;
