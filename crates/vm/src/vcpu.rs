//! CPU abstraction layer.
//!
//! This module provides backend-agnostic types and traits for CPU emulation.

pub(crate) use rax_contracts::budget;

pub use rax_checkpoint::capture::PreparedCheckpointCapture;
pub use rax_contracts::{
    CheckpointIoReply, CheckpointIoState, ClockIdle, CpuPowerRequest, DEFAULT_HOST_SLICE,
    DEFAULT_RETIREMENT_QUANTUM, MemAccess, MemRecord, RetirementRun, RetirementStop, VCpu,
    VcpuExit, exit,
};
#[cfg(feature = "debug")]
pub use rax_contracts::{DebugAddressSpace, DebuggerControls, X86DebugPaging};
pub use rax_state::snapshot as state;
pub use state::{
    Aarch32CpuState, Aarch32Registers, Aarch32SystemRegisters, Aarch64CpuState,
    Aarch64ExecutionState, Aarch64Registers, Aarch64SystemRegisters, CortexMCpuState,
    CortexMRegisters, CortexMSystemRegisters, CpuState, DescriptorTable, HexagonCpuState,
    HexagonRegisters, Registers, RiscVCpuState, RiscVRegisters, RiscVVectorState, Segment,
    SystemRegisters, X86_64CpuState,
};
