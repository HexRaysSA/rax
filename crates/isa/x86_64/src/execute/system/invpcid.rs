//! INVPCID decode-independent validation and direct execution.

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::decode::{MemoryOperand, Operand};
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
    invpcid_modrm(vcpu, ctx)
}

/// Execute INVPCID behind its opcode. The caller has checked the prefixes, which
/// may be those of an APX instruction.
pub(crate) fn invpcid_modrm(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
) -> Result<Option<VcpuExit>> {
    let (register, Operand::Memory(operand)) = ctx.parse_modrm(vcpu)? else {
        return vcpu.inject_undefined_instruction();
    };
    invalidate_process_context(vcpu, register, &operand, ctx.cursor as u64)
}

/// INVPCID with the type in `register`. `length` is that of the instruction.
pub(crate) fn invalidate_process_context(
    vcpu: &mut X86_64Vcpu,
    register: u8,
    operand: &MemoryOperand,
    length: u64,
) -> Result<Option<VcpuExit>> {
    // Privilege faults precede effective-address and descriptor accesses.
    if !is_cpl0(vcpu) {
        return raise_gp0(vcpu);
    }

    // In 64-bit mode every byte of the 16-byte source must be canonical.
    let Some(address) = vcpu.canonical_address(operand, 16)? else {
        return Ok(None);
    };

    let invpcid_type = vcpu.get_reg(register, if vcpu.sregs.cs.l { 8 } else { 4 });
    let (descriptor_low, descriptor_linear) = vcpu.read_invpcid_descriptor(address)?;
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
    vcpu.regs.rip += length;
    Ok(None)
}
