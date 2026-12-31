//! Board runtimes whose devices are part of CPU execution.

use std::sync::atomic::Ordering;

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

pub mod arm926;
mod frames;
mod native;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod native_pair;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod random_kernel;
pub mod s3c64xx;
pub mod s5l8900;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod transfers;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod v6_kernel;

/// Reads the descriptor at `address`, a multiple of four, as a table walk
/// does.
fn read_descriptor(memory: &GuestMemoryMmap, address: u64) -> Option<u32> {
    let word: u32 = memory.load(GuestAddress(address), Ordering::Relaxed).ok()?;
    Some(u32::from_le(word))
}
