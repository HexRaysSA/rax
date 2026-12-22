//! AArch64 execution, stage-1 translation and exception handling.

pub mod cpu;
mod execute;
mod jit;
pub mod memory;
pub mod system;

pub use memory::mmu;
pub use rax_devices_arm::gic;
pub use rax_model_arm::aarch64::control::{hcr, scr, sctlr, spsr, vector_offsets};
pub use rax_model_arm::aarch64::{
    aarch32_state, exception_return, pauth_execution, pauth_instruction,
};
pub use rax_state::arm::aarch64::{pauth, sysregs};
pub use system::exceptions;

pub use cpu::{AArch64Config, AArch64Cpu};
pub use exceptions::{ExceptionClass, ExceptionType, SyndromeRegister};
pub use gic::{Gic, GicConfig, GicVersion};
pub use memory::Aarch64MemoryBridge;
pub use mmu::{
    AddressDescriptor, Mmu, MmuConfig, PageTableEntry, TranslationFault, TranslationGranule,
    TranslationRegime,
};
pub use sysregs::{SystemRegisterBank, SystemRegisters};

/// Number of general-purpose registers (X0-X30).
pub const NUM_GPRS: usize = 31;

/// Number of SIMD/FP registers (V0-V31).
pub const NUM_SIMD_REGS: usize = 32;

/// Number of exception levels.
pub const NUM_ELS: usize = 4;
