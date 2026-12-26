//! Direct and native execution for eBPF and Solana SBPF.

mod arith;
pub mod cpu;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub mod jit;
pub mod memory;
mod registry;

pub use cpu::{EbpfCpu, EbpfExit};
pub use memory::EbpfMemory;
pub use rax_model_ebpf::{EbpfCallFrame, EbpfConfig, EbpfMemFault, EbpfTrap};
pub use rax_state::ebpf::EbpfRegisters;
pub use registry::Registry;
