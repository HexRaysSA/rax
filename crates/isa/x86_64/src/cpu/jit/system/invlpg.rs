//! Native helpers for INVLPG and INVPCID.

use crate::cpu::X86_64Vcpu;
use crate::execute::system::is_canonical_48;
use rax_smir::abi::x86_64::GuestRegs;

/// Validate and apply one native INVLPG operation.
///
/// The helper returns zero without changing any cache when an instruction with
/// REX2 runs outside 64-bit mode or without APX, or when the effective CPL is
/// nonzero. A non-canonical address in 64-bit mode succeeds without
/// invalidating anything, as required by the architectural NOP rule.
///
/// # Safety
///
/// `state` must reference the live [`GuestRegs`] image for the owning
/// [`X86_64Vcpu`], and `state.ctx` must contain that vCPU's valid address.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_invlpg(
    state: *mut GuestRegs,
    addr: u64,
    requires_apx: u64,
) -> u64 {
    if requires_apx > 1 {
        return 0;
    }
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let long_mode = state.cs_l != 0;
    if requires_apx != 0 && !(long_mode && state.apx_enabled != 0) || state.cpl != 0 {
        return 0;
    }
    if long_mode && !is_canonical_48(addr) {
        return 1;
    }
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.invalidate_linear_translation(addr);
    1
}

/// Validate, read, and apply one native INVPCID operation.
///
/// Returning zero requests exact direct replay before any translation cache is
/// changed. The helper therefore treats malformed ABI inputs, mode/privilege
/// mismatches, noncanonical source ranges, descriptor faults, and descriptor
/// validation failures uniformly as non-committing failures.
///
/// # Safety
///
/// `state` must reference the live [`GuestRegs`] image for the owning
/// [`X86_64Vcpu`], and `state.ctx` must contain that vCPU's valid address.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_invpcid(
    state: *mut GuestRegs,
    addr: u64,
    invpcid_type: u64,
    requires_apx: u64,
) -> u64 {
    if requires_apx > 1 {
        return 0;
    }
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    if (requires_apx != 0 && state.apx_enabled == 0) || state.cs_l == 0 || state.cpl != 0 {
        return 0;
    }
    if !addr
        .checked_add(15)
        .is_some_and(|last| is_canonical_48(addr) && is_canonical_48(last))
    {
        return 0;
    }
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    // A zero return replays the instruction at its original guest PC. Any
    // speculative descriptor trace must therefore roll back with the helper;
    // the eventual direct execution owns the architecturally observed read.
    let saved_trace = vcpu.jit_mem_trace.clone();
    let Ok((descriptor_low, descriptor_linear)) = vcpu.read_invpcid_descriptor(addr) else {
        vcpu.jit_mem_trace = saved_trace;
        return 0;
    };
    let Ok(descriptor) = crate::execute::system::validate_x86_invpcid(
        invpcid_type,
        descriptor_low,
        descriptor_linear,
        state.cr4,
    ) else {
        vcpu.jit_mem_trace = saved_trace;
        return 0;
    };
    vcpu.invalidate_process_context(invpcid_type, descriptor.pcid, descriptor.linear);
    1
}
