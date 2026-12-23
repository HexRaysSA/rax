//! Register banks, VMX controls and the instructions that access them.

mod apic_identity;
mod apic_identity_native;
mod controls;
pub(super) mod convert;
pub(super) mod fp;
mod intercepts;
pub(super) mod native_msr;
pub(super) mod xsetbv;

use super::bindings;
pub use crate::hvf::x86_64::registers::{
    hv_vmx_vmcs_field_t, hv_x86_reg_t, register_from_raw, vmcs_from_raw,
};
use rax_model_x86_64::identity as apic_profile;
