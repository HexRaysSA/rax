pub(crate) mod clocks;
pub use clocks::ClockControls as HexagonClockControls;
pub(crate) mod counters;
mod cpu;
pub mod decode;
pub(crate) mod dma;
pub use dma::Engine as HexagonDma;
pub(crate) mod fp;
pub(crate) mod hardware;
pub use hardware::{
    Hardware as HexagonHardware, HexagonCore, Privilege as HexagonPrivilege,
    ThreadState as HexagonThreadState,
};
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

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use cpu::HexagonJitStats;
pub use cpu::HexagonVcpu;
pub use hvm::{
    Hvm as HexagonHvm, cluster::HvmCluster as HexagonHvmCluster, mmu::Fault as HexagonHvmFault,
};
