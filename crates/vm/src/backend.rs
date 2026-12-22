//! Backend creation from a resolved VM configuration.

use crate::config::{ArchKind, BackendKind, VmConfig};
use crate::error::{Error, Result};

#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use rax_backend::kvm;
pub(crate) use rax_backend::{Backend, CheckpointBoundary, Vm, emulator};

/// Native macOS types for the host architecture.
#[cfg(all(feature = "hvf", target_os = "macos"))]
pub(crate) mod hvf {
    #[cfg(all(feature = "guest-arm", target_arch = "aarch64"))]
    pub(crate) use rax_backend::hvf::aarch64::{HvfArm64Backend, HvfArm64Vm};
    #[cfg(all(feature = "guest-x86_64", target_arch = "x86_64"))]
    pub(crate) use rax_backend::hvf::x86_64::{HvfBackend, HvfVm};
}

/// Create a software backend that can read the saved CPU records, or the
/// configured native backend.
pub(crate) fn create_for_checkpoint(
    config: &VmConfig,
    contexts: Option<&crate::snapshot::BackendContexts>,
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
    emulator::require_guest(config.arch)?;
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
            #[cfg(not(feature = "guest-x86_64"))]
            return Err(emulator::excluded_guest(config.arch));
            #[cfg(feature = "guest-x86_64")]
            Ok(Box::new(hvf::HvfBackend::new()?))
        }
        // Apple Silicon - HVF for ARM64 guests only
        #[cfg(all(feature = "hvf", target_os = "macos", target_arch = "aarch64"))]
        BackendKind::Hvf => match config.arch {
            #[cfg(feature = "guest-arm")]
            ArchKind::Aarch64 => Ok(Box::new(hvf::HvfArm64Backend::new()?)),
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
