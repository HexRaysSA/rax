//! INVPCID decode-independent validation and direct execution.

use crate::cpu::{InsnContext, X86_64Vcpu};
use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::control_regs::{is_cpl0, raise_gp0};

pub(crate) use rax_model_x86_64::system::invpcid::validate_x86_invpcid;

impl X86_64Vcpu {
    /// Read one complete 128-bit INVPCID descriptor. The logical verifier
    /// trace uses two adjacent 64-bit reads, while the MMU observes one
    /// all-or-fault byte-buffer operation.
    pub(crate) fn read_invpcid_descriptor(&mut self, addr: u64) -> Result<(u64, u64)> {
        let mut payload = [0_u8; 16];
        self.mmu.read(addr, &mut payload, &self.sregs)?;
        let low = u64::from_le_bytes(payload[..8].try_into().unwrap());
        let linear = u64::from_le_bytes(payload[8..].try_into().unwrap());
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            self.push_jit_mem_trace((0, addr, 8, low));
            self.push_jit_mem_trace((0, addr.wrapping_add(8), 8, linear));
        }
        Ok((low, linear))
    }
}

/// Execute legacy `66 0F 38 82 /r` INVPCID.
pub fn invpcid(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    if !ctx.operand_size_override || ctx.rex2.is_some() {
        return vcpu.inject_undefined_instruction();
    }
    invpcid_decoded(vcpu, ctx, 0)
}

/// Execute a validated APX-promoted INVPCID encoding.
pub(crate) fn invpcid_apx(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
) -> Result<Option<VcpuExit>> {
    invpcid_decoded(vcpu, ctx, ctx.evex_dest_reg())
}

fn invpcid_decoded(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    reg_extension: u8,
) -> Result<Option<VcpuExit>> {
    let modrm_start = ctx.cursor;
    let modrm = ctx.peek_u8()?;
    if modrm >> 6 == 3 {
        return vcpu.inject_undefined_instruction();
    }

    // Privilege faults precede effective-address and descriptor accesses.
    if !is_cpl0(vcpu) {
        return raise_gp0(vcpu);
    }

    let reg = ((modrm >> 3) & 7) | ctx.any_rex_r() | reg_extension;
    let (addr, extra, stack_segment) =
        vcpu.decode_modrm_addr_with_stack_segment(ctx, modrm_start)?;
    ctx.cursor = modrm_start + 1 + extra;

    // In 64-bit mode every byte of the 16-byte source must be canonical.
    // Select #SS(0) only when the effective segment is SS.
    if vcpu.sregs.cs.l
        && !addr
            .checked_add(15)
            .is_some_and(|last| super::is_canonical_48(addr) && super::is_canonical_48(last))
    {
        vcpu.inject_exception(if stack_segment { 12 } else { 13 }, Some(0))?;
        return Ok(None);
    }

    let invpcid_type = vcpu.get_reg(reg, if vcpu.sregs.cs.l { 8 } else { 4 });
    let (descriptor_low, descriptor_linear) = vcpu.read_invpcid_descriptor(addr)?;
    let descriptor = match validate_x86_invpcid(
        invpcid_type,
        descriptor_low,
        descriptor_linear,
        vcpu.sregs.cr4,
    ) {
        Ok(descriptor) => descriptor,
        Err(()) => return raise_gp0(vcpu),
    };

    // RAX's direct-mapped TLB cannot retain PCID/global distinctions. Intel
    // permits every INVPCID type to invalidate additional mappings, so a full
    // translation-dependent cache flush is a conservative implementation.
    vcpu.invalidate_process_context(invpcid_type, descriptor.pcid, descriptor.linear);
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
