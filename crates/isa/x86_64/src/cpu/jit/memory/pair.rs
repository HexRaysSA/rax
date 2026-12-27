//! Native helpers for the APX register-pair stack operations. Native code calls
//! them for a stack that is not in the inline TLB, and they enter its page.

use super::inline_tables::InlineTables;
use crate::cpu::X86_64Vcpu;
use crate::memory::AccessType;

/// JIT APX POP2 helper. A complete aligned 16-byte read is staged before any
/// architectural state changes. `dst_low` is the EVEX V register and receives
/// `[RSP]`; `dst_high` is the ModRM B register and receives `[RSP+8]`.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_pair_load(
    state: *mut rax_smir::abi::x86_64::GuestRegs,
    dst_low: u32,
    dst_high: u32,
) -> u64 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    if state.apx_enabled == 0
        || dst_low >= 32
        || dst_high >= 32
        || dst_low == 4
        || dst_high == 4
        || dst_low == dst_high
    {
        return 0;
    }
    let rsp = state.gpr[4];
    if rsp & 0xF != 0 {
        return 0;
    }
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    if vcpu.mmu.is_watched(rsp, 16) {
        return 0;
    }
    let Ok((low, high)) = vcpu.read_mem_pair(rsp) else {
        return 0;
    };

    state.gpr[4] = rsp.wrapping_add(16);
    state.gpr[dst_low as usize] = low;
    state.gpr[dst_high as usize] = high;
    InlineTables::of(state).fill(vcpu, rsp, 16, AccessType::Read);
    1
}

/// JIT APX PUSH2 helper. The two values are submitted to the MMU as one
/// aligned 16-byte transfer, providing the architectural both-or-neither fault
/// behavior without promising a single atomic 16-byte physical store.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_pair_store(
    state: *mut rax_smir::abi::x86_64::GuestRegs,
    src_low: u32,
    src_high: u32,
) -> u64 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    if state.apx_enabled == 0 || src_low >= 32 || src_high >= 32 || src_low == 4 || src_high == 4 {
        return 0;
    }
    let old_rsp = state.gpr[4];
    if old_rsp & 0xF != 0 {
        return 0;
    }
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let new_rsp = old_rsp.wrapping_sub(16);
    let last = new_rsp.wrapping_add(15);
    if vcpu.mmu.store_hits_own_code(new_rsp, last, &vcpu.sregs) || vcpu.mmu.is_watched(new_rsp, 16)
    {
        return 0;
    }

    if vcpu.jit_mem_log.is_some() {
        let saved_trace = vcpu.jit_mem_trace.take();
        let old = vcpu.read_mem_pair(new_rsp);
        vcpu.jit_mem_trace = saved_trace;
        match old {
            Ok((low, high)) => {
                vcpu.push_jit_mem_log((new_rsp, 8, low));
                if vcpu.jit_mem_log.is_some() {
                    vcpu.push_jit_mem_log((new_rsp.wrapping_add(8), 8, high));
                }
            }
            Err(_) => vcpu.jit_mem_log = None,
        }
    }

    let low = state.gpr[src_low as usize];
    let high = state.gpr[src_high as usize];
    if vcpu.write_mem_pair(new_rsp, low, high).is_err() {
        return 0;
    }
    state.gpr[4] = new_rsp;
    InlineTables::of(state).fill(vcpu, new_rsp, 16, AccessType::Write);
    1
}
