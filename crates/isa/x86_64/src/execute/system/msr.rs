//! MSR instructions: RDMSR, WRMSR.

use crate::cpu::{InsnContext, X86_64Vcpu};
use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::control_regs::{is_cpl0, raise_gp0};

pub(crate) use rax_model_x86_64::system::msr::{
    IA32_APIC_BASE, IA32_BIOS_SIGN_ID, IA32_CSTAR, IA32_EFER, IA32_FEATURE_CONTROL, IA32_FMASK,
    IA32_FS_BASE, IA32_GS_BASE, IA32_KERNEL_GS_BASE, IA32_LSTAR, IA32_MISC_ENABLE,
    IA32_MISC_ENABLE_RESET, IA32_MTRR_DEF_TYPE, IA32_MTRR_FIX4K_C0000, IA32_MTRR_FIX4K_F8000,
    IA32_MTRR_FIX16K_80000, IA32_MTRR_FIX16K_A0000, IA32_MTRR_FIX64K_00000, IA32_MTRR_PHYSBASE0,
    IA32_MTRR_PHYSMASK0, IA32_MTRRCAP, IA32_PAT, IA32_PAT_RESET, IA32_PLATFORM_ID, IA32_STAR,
    IA32_SYSENTER_CS, IA32_SYSENTER_EIP, IA32_SYSENTER_ESP, IA32_TSC, IA32_TSC_ADJUST,
    IA32_TSC_AUX, IA32_TSC_DEADLINE, IA32_UMWAIT_CONTROL, IA32_XSS, X86MsrFault, X86MsrState,
    X86MsrWriteEffect, X86MtrrState, is_canonical_48, is_valid_pat, read_x86_msr,
    validate_x86_msr_write,
};

const CR0_PE: u64 = 1 << 0;

fn vcpu_msr_state(vcpu: &X86_64Vcpu) -> X86MsrState {
    X86MsrState {
        apic_base: vcpu.apic_base,
        cr0: vcpu.sregs.cr0,
        tsc_adjust: vcpu.tsc_adjust,
        tsc_aux: vcpu.tsc_aux,
        efer: vcpu.sregs.efer,
        star: vcpu.sregs.star,
        lstar: vcpu.sregs.lstar,
        cstar: vcpu.sregs.cstar,
        fmask: vcpu.sregs.fmask,
        sysenter_cs: vcpu.sregs.sysenter_cs,
        sysenter_esp: vcpu.sregs.sysenter_esp,
        sysenter_eip: vcpu.sregs.sysenter_eip,
        misc_enable: vcpu.misc_enable,
        pat: vcpu.pat,
        umwait_control: vcpu.umwait_control,
        fs_base: vcpu.sregs.fs.base,
        gs_base: vcpu.sregs.gs.base,
        kernel_gs_base: vcpu.kernel_gs_base,
        mtrr: vcpu.mtrr,
    }
}

fn commit_vcpu_msr_state(vcpu: &mut X86_64Vcpu, state: X86MsrState) {
    vcpu.apic_base = state.apic_base;
    vcpu.tsc_adjust = state.tsc_adjust;
    vcpu.tsc_aux = state.tsc_aux;
    vcpu.sregs.efer = state.efer;
    vcpu.sregs.star = state.star;
    vcpu.sregs.lstar = state.lstar;
    vcpu.sregs.cstar = state.cstar;
    vcpu.sregs.fmask = state.fmask;
    vcpu.sregs.sysenter_cs = state.sysenter_cs;
    vcpu.sregs.sysenter_esp = state.sysenter_esp;
    vcpu.sregs.sysenter_eip = state.sysenter_eip;
    vcpu.misc_enable = state.misc_enable;
    vcpu.pat = state.pat;
    vcpu.umwait_control = state.umwait_control;
    vcpu.sregs.fs.base = state.fs_base;
    vcpu.sregs.gs.base = state.gs_base;
    vcpu.kernel_gs_base = state.kernel_gs_base;
    vcpu.mtrr = state.mtrr;
}

#[inline]
fn msr_access_allowed(vcpu: &X86_64Vcpu) -> bool {
    vcpu.sregs.cr0 & CR0_PE == 0 || is_cpl0(vcpu)
}

/// WRMSR (`0F 30`).
pub fn wrmsr(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    execute_wrmsr(vcpu, ctx.cursor as u64)
}

/// WRMSR with `length` bytes: write EDX:EAX to the MSR that ECX selects.
pub(crate) fn execute_wrmsr(vcpu: &mut X86_64Vcpu, length: u64) -> Result<Option<VcpuExit>> {
    if !msr_access_allowed(vcpu) {
        return raise_gp0(vcpu);
    }
    let index = vcpu.regs.rcx as u32;
    let value =
        ((vcpu.regs.rdx & u64::from(u32::MAX)) << 32) | (vcpu.regs.rax & u64::from(u32::MAX));
    match write_msr(vcpu, index, value, vcpu_msr_state(vcpu)) {
        Ok(state) => commit_vcpu_msr_state(vcpu, state),
        Err(X86MsrFault::GeneralProtection) => return raise_gp0(vcpu),
    }
    vcpu.regs.rip += length;
    Ok(None)
}

/// Validate a WRMSR and return the MSR image after it.
///
/// `current` is the image of the calling execution path: the interpreter keeps
/// it in the CPU, a native region in its marshalled register file. Accesses to
/// the local APIC and TLB invalidations take effect immediately.
pub(crate) fn write_msr(
    vcpu: &mut X86_64Vcpu,
    index: u32,
    value: u64,
    current: X86MsrState,
) -> std::result::Result<X86MsrState, X86MsrFault> {
    if super::x2apic::is_x2apic_msr(index) {
        super::x2apic::write_x2apic_msr(vcpu, index, value)?;
        return Ok(current);
    }
    if index == IA32_APIC_BASE && vcpu.mmu.shared_lapic().is_some() {
        if !crate::identity::valid_apic_base_transition(current.apic_base, value, true) {
            return Err(X86MsrFault::GeneralProtection);
        }
        return Ok(X86MsrState {
            apic_base: value,
            ..current
        });
    }
    let effect = validate_x86_msr_write(index, value, current, vcpu.tsc())?;
    if effect.flush_tlb {
        vcpu.mmu.flush_tlb();
    }
    vcpu.serialize_instructions();
    Ok(effect.state)
}

/// Value that RDMSR returns for the MSR image `current` (see [`write_msr`]).
pub(crate) fn read_msr(
    vcpu: &X86_64Vcpu,
    index: u32,
    current: X86MsrState,
) -> std::result::Result<u64, X86MsrFault> {
    if super::x2apic::is_x2apic_msr(index) {
        return super::x2apic::read_x2apic_msr(vcpu, index);
    }
    read_x86_msr(index, current, vcpu.tsc())
}

/// RDMSR (`0F 32`).
pub fn rdmsr(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    execute_rdmsr(vcpu, ctx.cursor as u64)
}

/// RDMSR with `length` bytes: read the MSR that ECX selects into EDX:EAX.
pub(crate) fn execute_rdmsr(vcpu: &mut X86_64Vcpu, length: u64) -> Result<Option<VcpuExit>> {
    if !msr_access_allowed(vcpu) {
        return raise_gp0(vcpu);
    }
    let index = vcpu.regs.rcx as u32;
    let value = match read_msr(vcpu, index, vcpu_msr_state(vcpu)) {
        Ok(value) => value,
        Err(X86MsrFault::GeneralProtection) => return raise_gp0(vcpu),
    };

    vcpu.regs.rax = u64::from(value as u32);
    vcpu.regs.rdx = u64::from((value >> 32) as u32);
    vcpu.regs.rip += length;
    Ok(None)
}
