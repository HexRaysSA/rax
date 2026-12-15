pub(crate) mod clocks;
pub use clocks::ClockControls as HexagonClockControls;
pub(crate) mod counters;
mod cpu;
pub mod decode;
pub(crate) mod fp;
pub(crate) mod hvm;
pub(crate) mod indexed;
pub(crate) mod memory_access;
pub(crate) mod opcode;
mod semantics;
pub(crate) mod status;
mod trace;
pub use trace::{
    TraceEvent as HexagonTraceEvent, TraceInstruction as HexagonTraceInstruction,
    TracePorts as HexagonTracePorts,
};

pub use cpu::HexagonVcpu;
pub use hvm::{Hvm as HexagonHvm, mmu::Fault as HexagonHvmFault};
