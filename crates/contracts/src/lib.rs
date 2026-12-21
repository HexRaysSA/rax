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
mod memory;
mod power;
pub mod retirement;
mod scheduling;
mod vcpu;
mod vm;

pub use boundary::CheckpointBoundary;
pub use checkpoint_io::{CheckpointIoReply, CheckpointIoState};
#[cfg(feature = "debug")]
pub use debug_memory::{DebugAddressSpace, X86DebugPaging};
pub use debugger::DebuggerControls;
pub use exit::VcpuExit;
pub use memory::{MemAccess, MemRecord};
pub use power::CpuPowerRequest;
pub use retirement::{DEFAULT_RETIREMENT_QUANTUM, RetirementRun, RetirementStop};
pub use scheduling::{ClockIdle, DEFAULT_HOST_SLICE};
pub use vcpu::VCpu;
pub use vm::Vm;
