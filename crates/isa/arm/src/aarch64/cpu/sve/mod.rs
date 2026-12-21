//! SVE (Scalable Vector Extension) instruction execution

// ---- module tree (auto-split) ----
pub(super) mod admission;
mod arithmetic;
mod core;
mod fp;
mod memory;
mod permute;
mod pred;
mod reduce;
mod shift;
mod sme_scalar;
mod sve2;
