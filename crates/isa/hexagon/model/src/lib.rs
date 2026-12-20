//! Hexagon instruction and packet semantics shared by execution and lifting.

pub mod cabac;
pub mod clocks;
pub use clocks::ClockControls as HexagonClockControls;
pub mod counters;
pub mod decode;
pub mod dma;
pub use dma::Engine as HexagonDma;
pub mod fp;
pub mod hardware;
pub use hardware::{
    Hardware as HexagonHardware, HexagonCore, Privilege as HexagonPrivilege,
    ThreadState as HexagonThreadState,
};
pub mod hvm;
pub mod indexed;
pub mod memory_access;
pub mod opcode;
pub mod status;
mod trace;
pub use trace::{
    TraceEvent as HexagonTraceEvent, TraceInstruction as HexagonTraceInstruction,
    TracePorts as HexagonTracePorts,
};

pub use hvm::{
    Hvm as HexagonHvm, cluster::HvmCluster as HexagonHvmCluster, mmu::Fault as HexagonHvmFault,
};
