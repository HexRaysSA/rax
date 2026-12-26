//! RISC-V hart state, direct execution and optional native execution.

pub mod cpu;
mod exception;
mod execute;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod jit;
pub mod memory;

pub use rax_model_riscv::{
    ABI_F_NAMES, ABI_X_NAMES, Csr, DecodeError, FlatMemory, Insn, Isa, MemError, MemResult, Memory,
    Op, RoundingMode, Xlen, compressed, crypto, csr, csr_name, decode, decode_at, disasm, f_name,
    float, x_name,
};

pub use compressed as rvc;

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use cpu::{NativeOutcome, NativeRun, RiscVJitStats, SliceOptions, SliceTime};
pub use cpu::{RiscVConfig, RiscVCpu, RiscVExit, Trap};
