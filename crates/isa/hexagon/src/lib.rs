//! Hexagon packet execution, shared hardware threads and vCPU integration.

mod cpu;
mod exception;
mod execute;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod jit;
mod memory;

pub use execute::semantics;

pub use rax_model_hexagon::{
    HexagonClockControls, HexagonDma, HexagonHardware, HexagonHvm, HexagonHvmCluster,
    HexagonHvmFault, HexagonPrivilege, HexagonThreadState, HexagonTraceEvent,
    HexagonTraceInstruction, HexagonTracePorts, decode,
};
pub(crate) use rax_model_hexagon::{
    clocks, counters, dma, fp, hardware, hvm, indexed, memory_access, opcode, status,
};

pub use cpu::{HexagonCore, HexagonVcpu};
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use jit::HexagonJitStats;
