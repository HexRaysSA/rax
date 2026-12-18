//! Timing instructions: RDTSC, RDTSCP, RDPMC.

use crate::error::Result;
use crate::vm::vcpu::VcpuExit;

use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};
use rax_model_x86_64::system::timing::CR0_PE;

pub(crate) use rax_model_x86_64::system::timing::{
    X86_LEGACY_PMC_COUNT, X86_LEGACY_PMC_WIDTH, X86PmcFault, X86PmcState, read_x86_pmc,
};

const CR4_TSD: u64 = 1 << 2;
const RFLAGS_VM: u64 = 1 << 17;

/// RDTSC/RDTSCP are available when protected mode is disabled, CR4.TSD is
/// clear, or execution is at CPL0. Virtual-8086 mode has effective CPL3.
fn timestamp_read_allowed(vcpu: &X86_64Vcpu) -> bool {
    vcpu.sregs.cr0 & CR0_PE == 0
        || vcpu.sregs.cr4 & CR4_TSD == 0
        || (vcpu.regs.rflags & RFLAGS_VM == 0 && vcpu.sregs.cs.selector & 3 == 0)
}

fn check_timestamp_read(vcpu: &mut X86_64Vcpu) -> Result<bool> {
    if timestamp_read_allowed(vcpu) {
        Ok(true)
    } else {
        vcpu.inject_exception(13, Some(0))?;
        Ok(false)
    }
}

/// RDTSC - Read Time-Stamp Counter (0x0F 0x31)
/// Reads 64-bit TSC into EDX:EAX. Upper 32 bits of RAX and RDX are cleared.
pub fn rdtsc(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    if !check_timestamp_read(vcpu)? {
        return Ok(None);
    }
    let tsc = vcpu.tsc();

    // EDX:EAX = TSC, upper 32 bits of RAX and RDX are cleared
    vcpu.regs.rax = tsc & 0xFFFF_FFFF;
    vcpu.regs.rdx = (tsc >> 32) & 0xFFFF_FFFF;
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// RDTSCP - Read Time-Stamp Counter and Processor ID (0x0F 0x01 0xF9)
/// Reads 64-bit TSC into EDX:EAX, and IA32_TSC_AUX[31:0] into ECX.
/// Upper 32 bits of RAX, RDX, and RCX are cleared.
pub fn rdtscp(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    if !check_timestamp_read(vcpu)? {
        return Ok(None);
    }
    let tsc = vcpu.tsc();
    // EDX:EAX = TSC, upper 32 bits cleared
    vcpu.regs.rax = tsc & 0xFFFF_FFFF;
    vcpu.regs.rdx = (tsc >> 32) & 0xFFFF_FFFF;
    // ECX = IA32_TSC_AUX[31:0], upper 32 bits cleared
    vcpu.regs.rcx = vcpu.tsc_aux as u64;
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// RDPMC - Read Performance Monitoring Counter (0x0F 0x33)
/// Reads the performance counter specified by ECX into EDX:EAX.
/// CPUID.0AH reports architectural-performance-monitoring version zero, so
/// ECX[30:0] selects one of eight model-specific 40-bit PMCs and ECX[31]
/// selects fast-read mode (low 32 bits in EAX, EDX cleared).
/// Upper 32 bits of RAX and RDX are cleared.
pub fn rdpmc(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // APX REX2 defines no RDPMC encoding. Decode-time #UD takes precedence
    // over dynamic privilege and selector faults.
    if ctx.rex2.is_some() {
        return vcpu.inject_undefined_instruction();
    }

    let effective_cpl = if vcpu.regs.rflags & RFLAGS_VM != 0 {
        3
    } else {
        (vcpu.sregs.cs.selector & 3) as u8
    };
    // IA32_TSC_ADJUST changes only the timestamp-counter domain, not PMCs.
    let counter_base = vcpu.tsc().wrapping_sub(vcpu.tsc_adjust);
    let pmc_value = match read_x86_pmc(
        vcpu.regs.rcx as u32,
        X86PmcState {
            cr0: vcpu.sregs.cr0,
            cr4: vcpu.sregs.cr4,
            cpl: effective_cpl,
        },
        counter_base,
    ) {
        Ok(value) => value,
        Err(X86PmcFault::GeneralProtection) => {
            vcpu.inject_exception(13, Some(0))?;
            return Ok(None);
        }
    };

    vcpu.regs.rax = u64::from(pmc_value as u32);
    vcpu.regs.rdx = u64::from((pmc_value >> 32) as u32);

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
