pub use rax_model_hexagon::{
    HexagonClockControls, HexagonDma, HexagonHardware, HexagonHvm, HexagonHvmCluster,
    HexagonHvmFault, HexagonPrivilege, HexagonThreadState, HexagonTraceEvent,
    HexagonTraceInstruction, HexagonTracePorts, decode,
};

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use rax_isa_hexagon::HexagonJitStats;
pub use rax_isa_hexagon::{HexagonCore, HexagonVcpu};
