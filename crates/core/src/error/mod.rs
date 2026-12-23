mod memory;
#[cfg(test)]
mod tests;
mod traits;

pub use memory::{GuestMemoryFault, MemoryAccessKind, MemoryFaultKind};

/// Failures reported by engine crates. `traits.rs` defines the message, source
/// and conversions of each variant.
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    Kvm(kvm_ioctls::Error),
    GuestMemory(vm_memory::GuestMemoryError),
    GuestMemoryCreate(vm_memory::mmap::FromRangesError),
    InvalidConfig(String),
    DeviceOverlap {
        base: u16,
        len: u16,
    },
    MmioOverlap {
        base: u64,
        len: u64,
    },
    DeviceNotFound {
        port: u16,
        size: u8,
    },
    KernelLoad(String),
    GuestAccess(GuestMemoryFault),
    InvalidInstruction {
        pc: u64,
        diagnosis: String,
    },
    FaultDelivery {
        fault: Box<Error>,
        diagnosis: String,
    },
    Emulator(String),
    /// HVM virtual machine check (80-NB419-3 Table 7-2).
    HexagonMachineCheck {
        cause: u16,
        address: u32,
    },
    PageFault {
        vaddr: u64,
        error_code: u64,
    },
    /// Architectural alignment failure before a guest access occurs.
    AlignmentFault {
        pc: u64,
        address: u64,
        alignment: u32,
        access: MemoryAccessKind,
    },
    GeneralProtection {
        error_code: u64,
    },
    /// An exception or software interrupt was reported to a user-mode
    /// embedder instead of being delivered through guest descriptor tables.
    /// The instruction did not retire; the vCPU records the full event.
    GuestEvent {
        vector: u8,
    },
}

pub type Result<T> = std::result::Result<T, Error>;
