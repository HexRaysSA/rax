use crate::EbpfDecodeError;

/// Memory access fault reported by the eBPF / Solana SBPF execution engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EbpfMemFault {
    /// Guest virtual address of the faulting access.
    pub addr: u64,
    /// Size of the attempted access in bytes.
    pub size: usize,
    /// `true` if the access was a store or atomic write.
    pub write: bool,
}

/// Runtime trap or fault raised during eBPF / Solana SBPF execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EbpfTrap {
    /// Instruction decode failure at `pc`.
    DecodeError { pc: u64, error: EbpfDecodeError },
    /// Division or remainder by zero (Solana SBPF `V0..V4`).
    DivideByZero { pc: u64 },
    /// Signed division or remainder overflow `MIN / -1` (Solana SBPF `V2` PQR).
    DivideOverflow { pc: u64 },
    /// Memory access violation or unmapped address.
    MemoryFault { pc: u64, fault: EbpfMemFault },
    /// Call stack exceeded `max_call_depth`.
    CallDepthExceeded { pc: u64 },
    /// Branch or call target outside executable text bounds or unaligned.
    CallOutsideTextSegment { pc: u64, target_pc: u64 },
    /// Unregistered syscall or internal function key.
    UnsupportedSyscall { pc: u64, key: u32 },
    /// An LDDW subtype names a map or platform variable that
    /// [`crate::EbpfConfig::platform`] does not bind.
    UnsupportedPseudoLoad { pc: u64, src_type: u8 },
    /// Instruction count limit / compute budget exceeded.
    ExceededMaxInstructions { pc: u64 },
}
