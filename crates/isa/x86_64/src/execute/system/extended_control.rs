//! Extended control registers.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::control_regs::{is_cpl0, raise_gp0};
use crate::cpu::X86_64Vcpu;
use crate::user_mode::xcr0_value_is_valid;

pub(crate) const CR4_OSXSAVE: u64 = 1 << 18;

/// XGETBV (0F 01 D0) with `length` bytes: read XCR[ECX] into EDX:EAX.
///
/// ECX = 1 selects the components of XCR0 that are in use.
pub(crate) fn read_extended_control(
    vcpu: &mut X86_64Vcpu,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if vcpu.sregs.cr4 & CR4_OSXSAVE == 0 {
        return vcpu.inject_undefined_instruction();
    }
    let value = match vcpu.regs.rcx as u32 {
        0 => vcpu.xcr0,
        1 => vcpu.enabled_components_in_use(),
        _ => return raise_gp0(vcpu),
    };
    vcpu.regs.rax = value & 0xFFFF_FFFF;
    vcpu.regs.rdx = value >> 32;
    vcpu.regs.rip += length;
    Ok(None)
}

/// XSETBV (0F 01 D1) with `length` bytes: write EDX:EAX to XCR[ECX].
///
/// Only XCR0 exists.
pub(crate) fn write_extended_control(
    vcpu: &mut X86_64Vcpu,
    length: u64,
) -> Result<Option<VcpuExit>> {
    if vcpu.sregs.cr4 & CR4_OSXSAVE == 0 {
        return vcpu.inject_undefined_instruction();
    }
    let register = vcpu.regs.rcx as u32;
    let value = u64::from(vcpu.regs.rax as u32) | (vcpu.regs.rdx << 32);
    if !is_cpl0(vcpu) || register != 0 || !xcr0_value_is_valid(value, vcpu.apx_enabled()) {
        return raise_gp0(vcpu);
    }
    vcpu.xcr0 = value;
    vcpu.regs.rip += length;
    Ok(None)
}
