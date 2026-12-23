//! Instruction and state checks for native x86-64 execution.

#[cfg(all(test, target_arch = "aarch64"))]
use rax_smir::abi::aarch64::Aarch64GuestRegs;
pub(crate) use rax_smir::abi::x86_64::*;
#[cfg(test)]
pub(crate) use rax_smir::runtime::ExecMem;
pub(crate) use rax_smir::runtime::admission::x86_64::*;
#[cfg(test)]
pub(crate) use rax_smir::runtime::admission::*;
#[cfg(all(target_arch = "x86_64", target_os = "macos"))]
use rax_smir::runtime::executable_memory::running_under_rosetta;

mod clobber;
mod diagnostics;
mod evex;
mod host_features;
mod jit;
mod legacy;
mod mxcsr;
mod replay;
mod scalar;
mod vector;
mod vex;

pub use clobber::*;
pub use diagnostics::classify_rejection;
pub(crate) use evex::*;
#[cfg(target_arch = "x86_64")]
pub(crate) use host_features::*;
pub use jit::*;
pub use legacy::*;
pub use mxcsr::*;
pub use replay::x86_native_vector_mask_independent_excluding;
pub(crate) use replay::*;
pub use scalar::*;
pub use vector::*;
pub(crate) use vex::*;

/// Rosetta does not preserve unmasked MXCSR mask bits across native execution;
/// keep the unmasked-vector fast path on physical x86-64 hosts only.
#[cfg(target_arch = "x86_64")]
pub fn x86_native_unmasked_mxcsr_supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        !running_under_rosetta()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

#[cfg(test)]
mod tests;
