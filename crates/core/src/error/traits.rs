//! `Display`, `source` and `From` for the engine error.
//!
//! Variants that wrap another error include its text in their own message and
//! also return it from `source`.

use std::fmt;

use super::{Error, GuestMemoryFault};

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(error) => write!(f, "I/O error: {error}"),
            #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
            Error::Kvm(error) => write!(f, "KVM error: {error}"),
            Error::GuestMemory(error) => write!(f, "Guest memory error: {error}"),
            Error::GuestMemoryCreate(error) => write!(f, "Guest memory creation error: {error}"),
            Error::InvalidConfig(reason) => write!(f, "Invalid configuration: {reason}"),
            Error::DeviceOverlap { base, len } => write!(
                f,
                "Device port range overlaps existing device: base=0x{base:x}, len=0x{len:x}"
            ),
            Error::MmioOverlap { base, len } => write!(
                f,
                "Device MMIO range overlaps existing device: base=0x{base:x}, len=0x{len:x}"
            ),
            Error::DeviceNotFound { port, size } => {
                write!(f, "No device mapped for port=0x{port:x}, size={size}")
            }
            Error::KernelLoad(reason) => write!(f, "Kernel load error: {reason}"),
            Error::GuestAccess(fault) => write!(f, "Emulator error: {fault}"),
            Error::InvalidInstruction { pc, diagnosis } => {
                write!(f, "invalid instruction at {pc:#x}: {diagnosis}")
            }
            Error::FaultDelivery { diagnosis, .. } => write!(f, "Emulator error: {diagnosis}"),
            Error::Emulator(reason) => write!(f, "Emulator error: {reason}"),
            Error::HexagonMachineCheck { cause, address } => write!(
                f,
                "Hexagon virtual machine check {cause:#x} at logical address {address:#x}"
            ),
            Error::PageFault { vaddr, error_code } => write!(
                f,
                "Page fault at vaddr {vaddr:#x} (error_code={error_code:#x})"
            ),
            Error::AlignmentFault {
                pc,
                address,
                alignment,
                access,
            } => write!(
                f,
                "unaligned {access} at {address:#x} (requires {alignment}-byte alignment; pc={pc:#x})"
            ),
            Error::GeneralProtection { error_code } => {
                write!(f, "General protection fault (error_code={error_code:#x})")
            }
            Error::GuestEvent { vector } => write!(
                f,
                "guest event vector {vector} reported to the user-mode embedder"
            ),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(error) => Some(error),
            #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
            Error::Kvm(error) => Some(error),
            Error::GuestMemory(error) => Some(error),
            Error::GuestMemoryCreate(error) => Some(error),
            Error::GuestAccess(fault) => Some(fault),
            // `FaultDelivery` holds the original fault for callers that match
            // on it. Its diagnosis already describes the whole failure.
            Error::InvalidConfig(_)
            | Error::DeviceOverlap { .. }
            | Error::MmioOverlap { .. }
            | Error::DeviceNotFound { .. }
            | Error::KernelLoad(_)
            | Error::InvalidInstruction { .. }
            | Error::FaultDelivery { .. }
            | Error::Emulator(_)
            | Error::HexagonMachineCheck { .. }
            | Error::PageFault { .. }
            | Error::AlignmentFault { .. }
            | Error::GeneralProtection { .. }
            | Error::GuestEvent { .. } => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Error::Io(error)
    }
}

#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
impl From<kvm_ioctls::Error> for Error {
    fn from(error: kvm_ioctls::Error) -> Self {
        Error::Kvm(error)
    }
}

impl From<vm_memory::GuestMemoryError> for Error {
    fn from(error: vm_memory::GuestMemoryError) -> Self {
        Error::GuestMemory(error)
    }
}

impl From<vm_memory::mmap::FromRangesError> for Error {
    fn from(error: vm_memory::mmap::FromRangesError) -> Self {
        Error::GuestMemoryCreate(error)
    }
}

impl From<GuestMemoryFault> for Error {
    fn from(fault: GuestMemoryFault) -> Self {
        Error::GuestAccess(fault)
    }
}
