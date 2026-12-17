//! XCHG instructions.

use crate::error::Result;
use crate::vm::vcpu::VcpuExit;

use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};

/// XCHG r8, r/m8 (0x86)
pub fn xchg_r8_rm8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let has_rex = ctx.has_any_rex();

    if is_memory {
        let reg_val = vcpu.get_reg8(reg, has_rex);
        // XCHG with a memory operand always asserts the LOCK# signal (Intel SDM Vol. 2C).
        let (mem_val, _) = vcpu.mmu.atomic_rmw_mem(
            addr,
            1,
            crate::vm::memory::atomic_ram::RamAtomicOp::Swap,
            reg_val,
            &vcpu.sregs,
        )?;
        vcpu.set_reg8(reg, mem_val, has_rex);
    } else {
        let reg_val = vcpu.get_reg8(reg, has_rex);
        let rm_val = vcpu.get_reg8(rm, has_rex);
        vcpu.set_reg8(reg, rm_val, has_rex);
        vcpu.set_reg8(rm, reg_val, has_rex);
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// XCHG r, r/m (0x87)
pub fn xchg_r_rm(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = ctx.op_size;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let reg_val = vcpu.get_reg(reg, op_size);

    if is_memory {
        // XCHG with a memory operand always asserts the LOCK# signal (Intel SDM Vol. 2C).
        let (mem_val, _) = vcpu.mmu.atomic_rmw_mem(
            addr,
            op_size,
            crate::vm::memory::atomic_ram::RamAtomicOp::Swap,
            reg_val,
            &vcpu.sregs,
        )?;
        vcpu.set_reg(reg, mem_val, op_size);
    } else {
        let rm_val = vcpu.get_reg(rm, op_size);
        vcpu.set_reg(reg, rm_val, op_size);
        vcpu.set_reg(rm, reg_val, op_size);
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// XCHG rAX, r (0x91-0x97)
pub fn xchg_rax_r(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    opcode: u8,
) -> Result<Option<VcpuExit>> {
    let op_size = ctx.op_size;
    let reg = (opcode - 0x90) | ctx.rex_b();
    let rax_val = vcpu.get_reg(0, op_size);
    let reg_val = vcpu.get_reg(reg, op_size);
    vcpu.set_reg(0, reg_val, op_size);
    vcpu.set_reg(reg, rax_val, op_size);
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
