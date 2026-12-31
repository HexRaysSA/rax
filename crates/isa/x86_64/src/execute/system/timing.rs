//! Counters and the processor number: RDTSC, RDTSCP, RDPMC and RDPID.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::decode::Operand;
use crate::flags::bits;

pub(crate) use rax_model_x86_64::system::timing::{X86PmcFault, X86PmcState, read_x86_pmc};

pub(crate) const CR4_TSD: u64 = 1 << 2;

/// RDTSC/RDTSCP are available when protected mode is disabled, CR4.TSD is
/// clear, or execution is at CPL0. Virtual-8086 mode has effective CPL3.
pub(crate) fn may_read_time_stamp(vcpu: &X86_64Vcpu) -> bool {
    vcpu.sregs.cr4 & CR4_TSD == 0 || vcpu.cpl() == 0
}

/// RDTSC, and RDTSCP if it reads IA32_TSC_AUX too.
///
/// Reads the time-stamp counter into EDX:EAX and IA32_TSC_AUX[31:0] into ECX.
/// The upper 32 bits of the registers are clear in 64-bit mode. `length` is that
/// of the instruction.
pub(crate) fn read_time_stamp(
    vcpu: &mut X86_64Vcpu,
    reads_processor: bool,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if !may_read_time_stamp(vcpu) {
        vcpu.inject_exception(13, Some(0))?;
        return Ok(None);
    }
    let counter = vcpu.tsc();
    vcpu.regs.rax = counter & 0xFFFF_FFFF;
    vcpu.regs.rdx = counter >> 32;
    if reads_processor {
        vcpu.regs.rcx = u64::from(vcpu.tsc_aux);
    }
    vcpu.regs.rip += length;
    Ok(None)
}

/// UMWAIT and TPAUSE with the control bits in register `control`.
///
/// They return at once, because an event that depends on the implementation can
/// end the wait. `length` is that of the instruction.
pub(crate) fn wait_for_deadline(
    vcpu: &mut X86_64Vcpu,
    control: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    const STATUS_FLAGS: u64 = bits::CF | bits::PF | bits::AF | bits::ZF | bits::SF | bits::OF;
    let reserved = vcpu.get_reg(control, 4) & !1;
    if reserved != 0 || !may_read_time_stamp(vcpu) {
        vcpu.inject_exception(13, Some(0))?;
        return Ok(None);
    }
    vcpu.clear_lazy_flags();
    vcpu.regs.rflags &= !STATUS_FLAGS;
    vcpu.regs.rip += length;
    Ok(None)
}

/// RDTSC - Read Time-Stamp Counter (0x0F 0x31)
pub fn rdtsc(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    read_time_stamp(vcpu, false, ctx.cursor as u64)
}

/// RDTSCP - Read Time-Stamp Counter and Processor ID (0x0F 0x01 0xF9)
pub fn rdtscp(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    read_time_stamp(vcpu, true, ctx.cursor as u64)
}

/// RDPID - Read Processor ID (F3 0F C7 /7)
///
/// Reads IA32_TSC_AUX into a register of 32 bits, or 64 bits with REX.W. RDTSCP
/// and WRMSR use the same register. Flags stay.
pub(crate) fn rdpid(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (_, Operand::Register(register)) = ctx.parse_modrm(vcpu)? else {
        return vcpu.inject_undefined_instruction();
    };
    let size = if ctx.any_rex_w() { 8 } else { 4 };
    vcpu.set_reg(register, u64::from(vcpu.tsc_aux), size);
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// Read the performance counter that ECX selects into EDX:EAX.
///
/// CPUID.0AH reports architectural-performance-monitoring version zero, so
/// ECX[30:0] selects one of eight model-specific 40-bit PMCs and ECX[31]
/// selects fast-read mode (low 32 bits in EAX, EDX cleared).
/// The upper 32 bits of RAX and RDX are clear. `length` is that of the
/// instruction.
pub(crate) fn read_performance_counter(
    vcpu: &mut X86_64Vcpu,
    length: u64,
) -> Result<Option<VcpuExit>> {
    // IA32_TSC_ADJUST changes only the timestamp-counter domain, not PMCs.
    let counter_base = vcpu.tsc().wrapping_sub(vcpu.tsc_adjust);
    let state = X86PmcState {
        cr0: vcpu.sregs.cr0,
        cr4: vcpu.sregs.cr4,
        cpl: vcpu.cpl(),
    };
    match read_x86_pmc(vcpu.regs.rcx as u32, state, counter_base) {
        Ok(value) => {
            vcpu.regs.rax = u64::from(value as u32);
            vcpu.regs.rdx = u64::from((value >> 32) as u32);
            vcpu.regs.rip += length;
        }
        Err(X86PmcFault::GeneralProtection) => vcpu.inject_exception(13, Some(0))?,
    }
    Ok(None)
}

/// RDPMC - Read Performance Monitoring Counter (0x0F 0x33)
pub fn rdpmc(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // APX REX2 defines no RDPMC encoding. Decode-time #UD takes precedence
    // over dynamic privilege and selector faults.
    if ctx.rex2.is_some() {
        return vcpu.inject_undefined_instruction();
    }
    read_performance_counter(vcpu, ctx.cursor as u64)
}
