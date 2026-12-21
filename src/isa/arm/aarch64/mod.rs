//! AArch64 CPU and memory adapters.
//!
//! The Arm ISA crate owns exception routing and stage-1 translation.
//! The CPU connects those operations to the guest register file and GIC.

pub mod cpu;
mod smir_memory;

pub use rax_devices::interrupt::gic;
pub use rax_isa_arm::aarch64::{
    NUM_ELS, NUM_GPRS, NUM_SIMD_REGS, exceptions, hcr, mmu, scr, sctlr, spsr, vector_offsets,
};
pub use rax_model_arm::aarch64::{
    aarch32_state, exception_return, pauth_execution, pauth_instruction,
};
pub use rax_state::arm::aarch64::{pauth, sysregs};

pub use cpu::{AArch64Config, AArch64Cpu};
pub use exceptions::{ExceptionClass, ExceptionType, SyndromeRegister};
pub use gic::{Gic, GicConfig, GicVersion};
pub use mmu::{
    AddressDescriptor, Mmu, MmuConfig, PageTableEntry, TranslationFault, TranslationGranule,
    TranslationRegime,
};
pub use smir_memory::Aarch64MemoryBridge;
pub use sysregs::{SystemRegisterBank, SystemRegisters};
