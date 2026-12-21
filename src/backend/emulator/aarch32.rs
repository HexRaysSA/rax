//! AArch32 vCPU and shared board checkpoint helpers.

pub use rax_backend_emulator::arm::aarch32::Aarch32Vcpu;
pub(crate) use rax_backend_emulator::arm::aarch32::{
    apply_public_registers, apply_public_state, context, exclusive, public_state,
    validate_platform_checkpoint_state,
};
