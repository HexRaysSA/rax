//! Native callbacks for control transfers that leave or suspend a region.

mod call;
mod far_call;
mod far_jump;
mod far_return;
mod fast_system_transfer;

pub(in crate::cpu) use call::{jit_call_enabled, rax_jit_call};
pub(super) use call::{jit_call_target_supported, jit_call_target_uses_mem_helper};
pub(super) use far_call::rax_jit_far_call;
pub(super) use far_jump::rax_jit_far_jump;
pub(super) use far_return::rax_jit_far_return;
pub(super) use fast_system_transfer::rax_jit_fast_system_transfer;
