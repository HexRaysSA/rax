//! RISC-V memory access results and atomic transformations.

mod atomic;

pub use atomic::AtomicOp;

/// Result of a memory access.
pub type MemResult<T> = Result<T, MemError>;

/// Reasons a memory access can fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemError {
    /// Access fell outside any mapped region.
    OutOfBounds {
        /// Faulting address.
        addr: u64,
        /// Access size in bytes.
        size: usize,
    },
    /// Access violated alignment requirements of the backing device.
    Misaligned {
        /// Faulting address.
        addr: u64,
        /// Access size in bytes.
        size: usize,
    },
}
