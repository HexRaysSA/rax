//! MSR instructions: RDMSR, WRMSR.

use crate::error::Result;
use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};
use crate::vm::vcpu::VcpuExit;

use super::control_regs::{is_cpl0, raise_gp0};

pub(crate) use rax_model_x86_64::system::msr::{
    IA32_APIC_BASE, IA32_BIOS_SIGN_ID, IA32_CSTAR, IA32_EFER, IA32_FMASK, IA32_FS_BASE,
    IA32_GS_BASE, IA32_KERNEL_GS_BASE, IA32_LSTAR, IA32_MISC_ENABLE, IA32_MISC_ENABLE_RESET,
    IA32_PAT, IA32_PAT_RESET, IA32_PLATFORM_ID, IA32_STAR, IA32_SYSENTER_CS, IA32_SYSENTER_EIP,
    IA32_SYSENTER_ESP, IA32_TSC, IA32_TSC_ADJUST, IA32_TSC_AUX, IA32_TSC_DEADLINE,
    IA32_UMWAIT_CONTROL, IA32_XSS, X86MsrFault, X86MsrState, X86MsrWriteEffect, is_canonical_48,
    is_valid_pat, read_x86_msr, validate_x86_msr_write,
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
}

#[inline]
fn msr_access_allowed(vcpu: &X86_64Vcpu) -> bool {
    vcpu.sregs.cr0 & CR0_PE == 0 || is_cpl0(vcpu)
}

/// WRMSR (`0F 30`).
pub fn wrmsr(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    if !msr_access_allowed(vcpu) {
        return raise_gp0(vcpu);
    }
    let index = vcpu.regs.rcx as u32;
    let value =
        ((vcpu.regs.rdx & u64::from(u32::MAX)) << 32) | (vcpu.regs.rax & u64::from(u32::MAX));
    if super::x2apic::is_x2apic_msr(index) {
        match super::x2apic::write_x2apic_msr(vcpu, index, value) {
            Ok(()) => {
                vcpu.regs.rip += ctx.cursor as u64;
                return Ok(None);
            }
            Err(X86MsrFault::GeneralProtection) => return raise_gp0(vcpu),
        }
    }
    if index == IA32_APIC_BASE && vcpu.mmu.shared_lapic().is_some() {
        if crate::isa::x86_64::identity::valid_apic_base_transition(vcpu.apic_base, value, true) {
            vcpu.apic_base = value;
            vcpu.regs.rip += ctx.cursor as u64;
            return Ok(None);
        }
        return raise_gp0(vcpu);
    }
    let tsc = vcpu.tsc();
    let effect = match validate_x86_msr_write(index, value, vcpu_msr_state(vcpu), tsc) {
        Ok(effect) => effect,
        Err(X86MsrFault::GeneralProtection) => return raise_gp0(vcpu),
    };

    commit_vcpu_msr_state(vcpu, effect.state);
    if effect.flush_tlb {
        vcpu.mmu.flush_tlb();
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// RDMSR (`0F 32`).
pub fn rdmsr(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    if !msr_access_allowed(vcpu) {
        return raise_gp0(vcpu);
    }
    let index = vcpu.regs.rcx as u32;
    if super::x2apic::is_x2apic_msr(index) {
        let value = match super::x2apic::read_x2apic_msr(vcpu, index) {
            Ok(v) => v,
            Err(X86MsrFault::GeneralProtection) => return raise_gp0(vcpu),
        };
        vcpu.regs.rax = u64::from(value as u32);
        vcpu.regs.rdx = u64::from((value >> 32) as u32);
        vcpu.regs.rip += ctx.cursor as u64;
        return Ok(None);
    }
    let value = match read_x86_msr(index, vcpu_msr_state(vcpu), vcpu.tsc()) {
        Ok(value) => value,
        Err(X86MsrFault::GeneralProtection) => return raise_gp0(vcpu),
    };

    vcpu.regs.rax = u64::from(value as u32);
    vcpu.regs.rdx = u64::from((value >> 32) as u32);
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
