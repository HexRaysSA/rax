//! Backend abstraction layer.
//!
//! This module provides traits and factory functions for VM backends.

pub mod emulator;

// The native producer's binary format remains readable without a native SDK.
// Actual hardware capture and publication stay in the macOS backend.
#[path = "hvf/aarch64/context/mod.rs"]
pub(crate) mod arm64_hvf_context;
#[path = "hvf/aarch64/power/mod.rs"]
pub(crate) mod arm64_hvf_power;

#[path = "hvf/x86_64/context/mod.rs"]
pub(crate) mod intel_hvf_context;
#[path = "hvf/x86_64/native_deadline.rs"]
pub(crate) mod intel_hvf_deadline;
#[path = "hvf/x86_64/io/mod.rs"]
pub(crate) mod intel_hvf_io;
#[path = "hvf/x86_64/projection.rs"]
pub(crate) mod intel_hvf_projection;
#[path = "hvf/x86_64/registers.rs"]
pub(crate) mod intel_hvf_registers;
#[path = "hvf/x86_64/xsave/mod.rs"]
pub(crate) mod intel_hvf_xsave;

#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
pub mod kvm;

// HVF backend for macOS
// - Intel Macs: x86_64 hardware virtualization
// - Apple Silicon: ARM64 hardware virtualization (for aarch64 guests)
#[cfg(all(feature = "hvf", target_os = "macos"))]
pub mod hvf;

use crate::config::{ArchKind, BackendKind, VmConfig};
use crate::error::{Error, Result};

mod software_irq;
pub use rax_contracts::{CheckpointBoundary, Vm};

/// Abstract backend interface.
///
/// Represents a virtualization backend (KVM, emulator, etc.).
pub trait Backend: Send + Sync {
    /// Backend name for logging.
    fn name(&self) -> &'static str;

    /// Create a new VM.
    fn create_vm(&self) -> Result<Box<dyn Vm>>;
}

/// Create a backend based on configuration.
pub(crate) fn create_for_checkpoint(
    config: &VmConfig,
    contexts: Option<&crate::vm::snapshot::BackendContexts>,
) -> Result<Box<dyn Backend>> {
    if config.backend == BackendKind::Emulator {
        return Ok(Box::new(
            emulator::EmulatorBackend::new(config.arch, config.hexagon_isa, config.hexagon_endian)
                .with_aarch32_isa(config.aarch32_isa)
                .with_arm_board(config.arm_board)
                .with_hexagon_board(config.hexagon_board)
                .for_checkpoint(contexts)?,
        ));
    }
    create(config)
}

/// Create a backend based on configuration.
pub fn create(config: &VmConfig) -> Result<Box<dyn Backend>> {
    match config.backend {
        #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
        BackendKind::Kvm => {
            if config.arch != ArchKind::X86_64 {
                return Err(Error::InvalidConfig(
                    "KVM backend only supports x86_64".to_string(),
                ));
            }
            Ok(Box::new(kvm::KvmBackend::new()?))
        }
        #[cfg(not(all(feature = "kvm", target_os = "linux", target_arch = "x86_64")))]
        BackendKind::Kvm => Err(Error::InvalidConfig(
            "KVM backend not available (requires x86_64 Linux with --features kvm)".to_string(),
        )),
        BackendKind::Emulator => Ok(Box::new(
            emulator::EmulatorBackend::new(config.arch, config.hexagon_isa, config.hexagon_endian)
                .with_aarch32_isa(config.aarch32_isa)
                .with_arm_board(config.arm_board)
                .with_hexagon_board(config.hexagon_board),
        )),
        // Intel Mac - HVF for x86_64 guests
        #[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
        BackendKind::Hvf => {
            if config.arch != ArchKind::X86_64 {
                return Err(Error::InvalidConfig(
                    "HVF backend on Intel Mac only supports x86_64 guests".to_string(),
                ));
            }
            Ok(Box::new(hvf::HvfBackend::new()?))
        }
        // Apple Silicon - HVF for ARM64 guests only
        #[cfg(all(feature = "hvf", target_os = "macos", target_arch = "aarch64"))]
        BackendKind::Hvf => match config.arch {
            ArchKind::Aarch64 => Ok(Box::new(hvf::arm64::HvfArm64Backend::new()?)),
            ArchKind::X86_64 => Err(Error::InvalidConfig(
                "HVF backend cannot run x86_64 guests on Apple Silicon. \
                         Apple's Hypervisor.framework only supports ARM64 guests on ARM64 hosts. \
                         Use --backend emulator for x86_64 emulation on Apple Silicon."
                    .to_string(),
            )),
            _ => Err(Error::InvalidConfig(format!(
                "HVF backend on Apple Silicon only supports aarch64 guests, not {:?}",
                config.arch
            ))),
        },
        #[cfg(not(all(feature = "hvf", target_os = "macos")))]
        BackendKind::Hvf => Err(Error::InvalidConfig(
            "HVF backend not available (requires macOS with --features hvf)".to_string(),
        )),
    }
}
