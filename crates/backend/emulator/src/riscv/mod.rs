//! RISC-V emulator backend: bridges the self-contained [`rax_isa_riscv`]
//! interpreter to the VMM's [`VCpu`](rax_contracts::VCpu) interface.

pub mod boards;
mod cpu;
pub mod platform;
mod sbi;
#[cfg(all(
    test,
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod test_asm;

pub use cpu::{RiscVVcpu, RvUserTrap, checkpoint_profiles, project_checkpoint_signals};
