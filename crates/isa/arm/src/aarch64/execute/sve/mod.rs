//! SVE (Scalable Vector Extension) instruction execution

pub(in crate::aarch64) mod admission;
#[cfg(test)]
mod admission_tests;
mod arithmetic;
mod core;
mod fp;
mod memory;
mod permute;
mod pred;
#[cfg(test)]
mod profile_tests;
mod reduce;
mod shift;
mod sme_scalar;
pub(in crate::aarch64) mod streaming;
mod sve2;
mod wide;
