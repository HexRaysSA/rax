//! Apple Hypervisor.framework backend implementation.
//!
//! This backend uses Apple's Hypervisor.framework to provide hardware-accelerated
//! virtualization on macOS:
//! - On Intel Macs: Native x86_64 virtualization
//! - On Apple Silicon: Native ARM64 virtualization for AArch64 guests
//!
//! Note: x86_64 guests on Apple Silicon are NOT supported by HVF.
//! Apple's Hypervisor.framework only supports guests matching the host architecture.
//! For x86_64 emulation on Apple Silicon, use the emulator backend.

mod bindings;
pub mod rosetta;

use super::{Backend, Vm};

#[cfg(target_arch = "aarch64")]
pub mod aarch64;
#[cfg(target_arch = "aarch64")]
pub use aarch64 as arm64;
#[cfg(target_arch = "aarch64")]
pub use aarch64::{HvfArm64Backend, HvfArm64Vcpu, HvfArm64Vm};

#[cfg(target_arch = "x86_64")]
pub mod x86_64;
#[cfg(target_arch = "x86_64")]
use x86_64::run_loop;
#[cfg(target_arch = "x86_64")]
pub use x86_64::{HvfBackend, HvfVcpu, HvfVm};
