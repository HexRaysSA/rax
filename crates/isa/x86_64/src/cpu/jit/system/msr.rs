//! Helper-backed RDMSR/WRMSR execution for native x86-64 JIT regions.

use crate::cpu::X86_64Vcpu;
use crate::execute::system::{X86MsrState, X86MtrrState, read_msr, write_msr};
use rax_smir::abi::x86_64::GuestRegs;

fn msr_state(state: &GuestRegs, apic_base: u64, mtrr: X86MtrrState) -> X86MsrState {
    X86MsrState {
        apic_base,
        cr0: state.cr0,
        tsc_adjust: state.tsc_adjust,
        tsc_aux: state.tsc_aux,
        efer: state.efer,
        star: state.star,
        lstar: state.lstar,
        cstar: state.cstar,
        fmask: state.fmask,
        sysenter_cs: state.sysenter_cs,
        sysenter_esp: state.sysenter_esp,
        sysenter_eip: state.sysenter_eip,
        misc_enable: state.misc_enable,
        pat: state.pat,
        umwait_control: state.umwait_control,
        fs_base: state.fs_base,
        gs_base: state.gs_base,
        kernel_gs_base: state.kernel_gs_base,
        mtrr,
    }
}

fn commit_msr_state(state: &mut GuestRegs, msr: X86MsrState) {
    state.tsc_adjust = msr.tsc_adjust;
    state.tsc_aux = msr.tsc_aux;
    state.efer = msr.efer;
    state.star = msr.star;
    state.lstar = msr.lstar;
    state.cstar = msr.cstar;
    state.fmask = msr.fmask;
    state.sysenter_cs = msr.sysenter_cs;
    state.sysenter_esp = msr.sysenter_esp;
    state.sysenter_eip = msr.sysenter_eip;
    state.misc_enable = msr.misc_enable;
    state.pat = msr.pat;
    state.umwait_control = msr.umwait_control;
    state.fs_base = msr.fs_base;
    state.gs_base = msr.gs_base;
    state.kernel_gs_base = msr.kernel_gs_base;
}

/// Execute one native MSR access against marshalled guest state. A zero return
/// requests precise direct replay at the faulting guest PC; nonzero means the
/// access completed and every output/state transition has committed.
///
/// # Safety
///
/// `state` must reference the live [`GuestRegs`] image for the owning
/// [`X86_64Vcpu`], and `state.ctx` must contain that vCPU's valid address.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_msr(state: *mut GuestRegs, write: u64) -> u64 {
    // SAFETY: the synchronous caller exclusively owns this live, aligned frame.
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    // SAFETY: ctx names the owning live CPU, separate from the native stack
    // frame. This callback exclusively accesses it and retains no reference.
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    let index = state.gpr[1] as u32;
    let current = msr_state(state, vcpu.apic_base, vcpu.mtrr);

    if write != 0 {
        let value =
            ((state.gpr[2] & u64::from(u32::MAX)) << 32) | (state.gpr[0] & u64::from(u32::MAX));
        let Ok(next) = write_msr(vcpu, index, value, current) else {
            return 0;
        };
        vcpu.apic_base = next.apic_base;
        vcpu.mtrr = next.mtrr;
        commit_msr_state(state, next);
        // The region ends behind WRMSR. System calls of a chain read their
        // targets in the CPU.
        vcpu.jit_chain.note_changed_state();
    } else {
        let Ok(value) = read_msr(vcpu, index, current) else {
            return 0;
        };
        state.gpr[0] = u64::from(value as u32);
        state.gpr[2] = u64::from((value >> 32) as u32);
    }
    1
}
