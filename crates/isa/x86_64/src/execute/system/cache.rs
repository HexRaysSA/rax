//! Cache hints, cache maintenance and serialization.

use std::sync::atomic::{Ordering, fence};

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::control_regs::{is_cpl0, raise_gp0};
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::decode::MemoryOperand;
use crate::memory::AccessType;

/// CLDEMOTE m8 (0F 1C /0) - cache line demote hint (treated as NOP).
pub fn cldemote(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let _ = vcpu.decode_modrm(ctx)?;
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// CLWB, CLFLUSH and CLFLUSHOPT have nothing to write back, but the checks and
/// faults of a byte load.
pub(crate) fn flush_cache_line(
    vcpu: &mut X86_64Vcpu,
    operand: &MemoryOperand,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let address = operand.linear_address(vcpu);
    vcpu.mmu.translate(address, AccessType::Read, &vcpu.sregs)?;
    vcpu.regs.rip += length;
    Ok(None)
}

/// The access of MONITOR and UMONITOR: the ordered load of a byte. The emulator
/// keeps no monitor state, because MWAIT and UMWAIT return at once.
pub(crate) fn monitor_address(
    vcpu: &mut X86_64Vcpu,
    operand: &MemoryOperand,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let Some(address) = vcpu.canonical_address(operand, 1)? else {
        return Ok(None);
    };
    vcpu.read_mem(address, 1)?;
    vcpu.regs.rip += length;
    Ok(None)
}

/// SERIALIZE (NP 0F 01 E8) with `length` bytes.
pub(crate) fn serialize(vcpu: &mut X86_64Vcpu, length: u64) -> Result<Option<VcpuExit>> {
    fence(Ordering::SeqCst);
    vcpu.serialize_instructions();
    vcpu.regs.rip = vcpu.regs.rip.wrapping_add(length);
    Ok(None)
}

/// INVD, WBINVD and WBNOINVD with `length` bytes: the data-cache model has no
/// deferred dirty lines. Privilege checks, order and serialization remain.
pub(crate) fn maintain_caches(vcpu: &mut X86_64Vcpu, length: u64) -> Result<Option<VcpuExit>> {
    if !is_cpl0(vcpu) {
        return raise_gp0(vcpu);
    }
    serialize(vcpu, length)
}

/// INVD (0F 08), WBINVD (0F 09) and WBNOINVD (F3 0F 09).
pub fn cache_maintenance(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    maintain_caches(vcpu, ctx.cursor as u64)
}
