//! Native translation, execution and verification of AArch64 guest code.
//!
//! Builds without `smir-jit` keep the checkpointed policy in [`execution`] and
//! the interpreted path of the EL0 embedder adapter in `pauth_user`.

use super::*;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod admission;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod bounded;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) mod compile;
pub(super) mod execution;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod fallback;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod pauth;
mod pauth_user;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod run;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
pub(super) mod slice;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) mod tlb;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod verify;
