//! Group 2 shift/rotate instructions: SHL, SHR, SAL, SAR, ROL, ROR, RCL, RCR.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::core::{execute_shift, execute_shift8, shift_memory};
use crate::cpu::{InsnContext, X86_64Vcpu};

/// Where the shift count comes from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Count {
    One,
    Cl,
    Immediate,
}

/// Group 2 with an operand of `size` bytes.
#[inline(always)]
fn group2(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    size: u8,
    count: Count,
) -> Result<Option<VcpuExit>> {
    if count == Count::Immediate {
        ctx.rip_relative_offset = 1;
    }
    let modrm_start = ctx.cursor;
    let modrm = ctx.consume_u8()?;
    let op = (modrm >> 3) & 0x07;
    let has_rex = ctx.has_any_rex();
    let rm = (modrm & 0x07) | ctx.any_rex_b();
    let addr_opt = if modrm >> 6 == 3 {
        None
    } else {
        let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
        ctx.cursor = modrm_start + 1 + extra;
        Some(addr)
    };

    // Mask count: 6 bits for 64-bit ops, 5 bits for the other ones
    let count_mask = if size == 8 { 0x3F } else { 0x1F };
    let count = match count {
        Count::One => 1,
        Count::Cl => vcpu.regs.rcx as u8,
        Count::Immediate => ctx.consume_u8()?,
    } & count_mask;
    let shift = |vcpu: &mut X86_64Vcpu, value: u64| match size {
        1 => execute_shift8(vcpu, op, value as u8, count).map(u64::from),
        _ => execute_shift(vcpu, op, value, count, size),
    };

    match addr_opt {
        Some(addr) => shift_memory(vcpu, addr, size, shift)?,
        None if size == 1 => {
            let value = vcpu.get_reg8(rm, has_rex);
            let result = shift(vcpu, value)?;
            vcpu.set_reg8(rm, result, has_rex);
        }
        None => {
            let value = vcpu.get_reg(rm, size);
            let result = shift(vcpu, value)?;
            vcpu.set_reg(rm, result, size);
        }
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// Group 2: r/m8, imm8 (0xC0)
pub fn group2_rm8_imm8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    group2(vcpu, ctx, 1, Count::Immediate)
}

/// Group 2: r/m, imm8 (0xC1)
pub fn group2_rm_imm8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    group2(vcpu, ctx, ctx.op_size, Count::Immediate)
}

/// Group 2: r/m8, 1 (0xD0)
pub fn group2_rm8_1(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    group2(vcpu, ctx, 1, Count::One)
}

/// Group 2: r/m, 1 (0xD1)
pub fn group2_rm_1(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    group2(vcpu, ctx, ctx.op_size, Count::One)
}

/// Group 2: r/m8, CL (0xD2)
pub fn group2_rm8_cl(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    group2(vcpu, ctx, 1, Count::Cl)
}

/// Group 2: r/m, CL (0xD3)
pub fn group2_rm_cl(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    group2(vcpu, ctx, ctx.op_size, Count::Cl)
}
