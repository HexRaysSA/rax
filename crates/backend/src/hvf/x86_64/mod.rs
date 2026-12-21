//! x86-64 guests on Intel Macs and their portable checkpoint records.

pub mod context;
pub mod io;
#[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
mod native;
pub mod projection;
pub mod registers;

#[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
pub use native::{HvfBackend, HvfVcpu, HvfVm};

// The checkpoint container bounds this record before the codec sees it.
const _: () =
    assert!(rax_contracts::backend_context::HVF_INTEL_MAX_BYTES == context::MAX_CPU_CONTEXT);
