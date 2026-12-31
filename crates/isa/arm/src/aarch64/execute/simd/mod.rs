//! Advanced SIMD, FP, and crypto instruction execution

mod arith;
mod crypto;
mod fmlal;
mod fp;
mod permute;
mod shift;
pub(in crate::aarch64) mod streaming;
