//! Hexagon packet execution, shared hardware threads and vCPU integration.

mod cpu;

pub mod semantics;

pub use rax_model_hexagon::{
    HexagonClockControls, HexagonDma, HexagonHardware, HexagonHvm, HexagonHvmCluster,
    HexagonHvmFault, HexagonPrivilege, HexagonThreadState, HexagonTraceEvent,
    HexagonTraceInstruction, HexagonTracePorts, decode,
};
pub(crate) use rax_model_hexagon::{
    clocks, counters, dma, fp, hardware, hvm, indexed, memory_access, opcode, status,
};

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use cpu::HexagonJitStats;
pub use cpu::{HexagonCore, HexagonVcpu};
