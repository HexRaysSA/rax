//! Double precision shift instructions: SHLD, SHRD.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::core::shift_memory;
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::flags;

/// Shift `dst` and fill in from `src`: (vcpu, dst, src, count, size).
type Shift = fn(&mut X86_64Vcpu, u64, u64, u8, u8) -> u64;

/// SHLD r/m, r, imm8 (0x0F 0xA4) - Double precision shift left
pub fn shld_imm8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    double_shift(vcpu, ctx, execute_shld, true)
}

/// SHLD r/m, r, CL (0x0F 0xA5) - Double precision shift left
pub fn shld_cl(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    double_shift(vcpu, ctx, execute_shld, false)
}

/// SHRD r/m, r, imm8 (0x0F 0xAC) - Double precision shift right
pub fn shrd_imm8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    double_shift(vcpu, ctx, execute_shrd, true)
}

/// SHRD r/m, r, CL (0x0F 0xAD) - Double precision shift right
pub fn shrd_cl(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    double_shift(vcpu, ctx, execute_shrd, false)
}

/// Decode the operands of `shift`. The count is an immediate or CL.
fn double_shift(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    shift: Shift,
    immediate: bool,
) -> Result<Option<VcpuExit>> {
    let op_size = ctx.op_size;
    if immediate {
        ctx.rip_relative_offset = 1;
    }
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    // Mask count: 6 bits for 64-bit ops, 5 bits for 16/32-bit ops
    let count_mask = if op_size == 8 { 0x3F } else { 0x1F };
    let count = if immediate {
        ctx.consume_u8()?
    } else {
        vcpu.regs.rcx as u8
    } & count_mask;
    let src = vcpu.get_reg(reg, op_size);

    if is_memory {
        shift_memory(vcpu, addr, op_size, |vcpu, dst| {
            Ok(shift(vcpu, dst, src, count, op_size))
        })?;
    } else {
        let dst = vcpu.get_reg(rm, op_size);
        let result = shift(vcpu, dst, src, count, op_size);
        vcpu.set_reg(rm, result, op_size);
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// Execute SHLD: shift dst left, filling in from src
fn execute_shld(vcpu: &mut X86_64Vcpu, dst: u64, src: u64, count: u8, size: u8) -> u64 {
    let bits = (size * 8) as u32;
    let mask = if bits == 64 {
        !0u64
    } else {
        (1u64 << bits) - 1
    };
    let count = u32::from(count);
    if count == 0 || count > bits {
        return dst & mask;
    }

    // SHLD: shift dst left by count, bring in high bits from src
    // Result = (dst << count) | (src >> (bits - count))
    let result = ((dst << count) | (src >> (bits - count))) & mask;
    // CF = last bit shifted out of dst
    let cf = (dst >> (bits - count)) & 1 != 0;
    write_flags(vcpu, dst, result, cf, count, size);
    result
}

/// Execute SHRD: shift dst right, filling in from src
fn execute_shrd(vcpu: &mut X86_64Vcpu, dst: u64, src: u64, count: u8, size: u8) -> u64 {
    let bits = (size * 8) as u32;
    let mask = if bits == 64 {
        !0u64
    } else {
        (1u64 << bits) - 1
    };
    let count = u32::from(count);
    if count == 0 || count > bits {
        return dst & mask;
    }

    // SHRD: shift dst right by count, bring in low bits from src
    // Result = (dst >> count) | (src << (bits - count))
    let result = ((dst >> count) | ((src & mask) << (bits - count))) & mask;
    // CF = last bit shifted out of dst
    let cf = (dst >> (count - 1)) & 1 != 0;
    write_flags(vcpu, dst, result, cf, count, size);
    result
}

/// Flags of a shift by a nonzero count. AF is undefined and stays as it was.
fn write_flags(vcpu: &mut X86_64Vcpu, dst: u64, result: u64, cf: bool, count: u32, size: u8) {
    // OF = sign bit changed (only defined for count == 1)
    let sign = u32::from(size) * 8 - 1;
    let of = count == 1 && ((result ^ dst) >> sign) & 1 != 0;
    vcpu.materialize_flags();
    let rflags = &mut vcpu.regs.rflags;
    flags::update_flags_logic(rflags, result, size);
    flags::set_cf_of(rflags, cf, of);
}
