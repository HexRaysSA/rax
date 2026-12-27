//! Execution contracts shared by guest CPUs, backends and the VM.

pub mod backend_context;
pub mod board;
mod boundary;
pub mod budget;
mod checkpoint_io;
#[cfg(feature = "debug")]
mod debug_memory;
mod debugger;
pub mod exit;
mod power;
pub mod retirement;
mod vcpu;
mod vm;

pub use boundary::CheckpointBoundary;
pub use checkpoint_io::{CheckpointIoReply, CheckpointIoState};
#[cfg(feature = "debug")]
pub use debug_memory::{DebugAddressSpace, X86DebugPaging};
pub use debugger::DebuggerControls;
pub use exit::VcpuExit;
pub use power::CpuPowerRequest;
pub use rax_core::scheduling::{ClockIdle, DEFAULT_HOST_SLICE};
pub use rax_core::stops::StopRanges;
pub use rax_memory::access::{MemAccess, MemRecord, MemWatch};
pub use retirement::{DEFAULT_RETIREMENT_QUANTUM, RetirementRun, RetirementStop};
pub use vcpu::{OwnerChanges, VCpu};
pub use vm::Vm;
