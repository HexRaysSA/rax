//! AArch64 guests on Apple Silicon and their portable checkpoint records.

pub mod context;
#[cfg(all(feature = "hvf", target_os = "macos", target_arch = "aarch64"))]
mod native;
pub mod power;

#[cfg(all(feature = "hvf", target_os = "macos", target_arch = "aarch64"))]
pub use native::{HvfArm64Backend, HvfArm64Vcpu, HvfArm64Vm};

// The checkpoint container bounds this record before the codec sees it.
const _: () =
    assert!(rax_contracts::backend_context::HVF_ARM64_MAX_BYTES == context::MAX_CPU_CONTEXT);
