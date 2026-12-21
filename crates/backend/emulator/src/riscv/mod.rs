//! RISC-V emulator backend: bridges the self-contained [`rax_isa_riscv`]
//! interpreter to the VMM's [`VCpu`](rax_contracts::VCpu) interface.

pub mod boards;
mod cpu;
pub mod platform;
mod sbi;

pub use cpu::{RiscVVcpu, RvUserTrap, checkpoint_profiles, project_checkpoint_signals};
