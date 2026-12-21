//! Execution backends for virtual machines.
//!
//! A backend creates one [`Vm`], which creates its vCPUs and routes their
//! interrupts. Machine selection and configuration belong to the caller.

#[cfg(feature = "guest-x86_64")]
pub mod checkpoint;
pub mod emulator;
pub mod hvf;
#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
pub mod kvm;
#[cfg(feature = "guest-x86_64")]
pub mod software_irq;

pub use rax_contracts::{CheckpointBoundary, Vm};

use rax_core::Result;

/// Abstract backend interface.
///
/// Represents a virtualization backend (KVM, emulator, etc.).
pub trait Backend: Send + Sync {
    /// Backend name for logging.
    fn name(&self) -> &'static str;

    /// Create a new VM.
    fn create_vm(&self) -> Result<Box<dyn Vm>>;
}
