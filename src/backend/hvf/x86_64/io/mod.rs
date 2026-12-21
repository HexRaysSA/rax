//! Portable Intel native transaction plans, shared by execution and checkpoint admission.
pub(crate) use rax_model_x86_64::crypto::aes;
pub(crate) mod guest_translation;
pub(crate) mod mmio;
pub(crate) mod port_io;
