//! Opcode group instructions: Group 4 (0xFE), Group 5 (0xFF).

use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};

use super::call::call_near;
use super::far_pointer::{FarTransfer, transfer_indirect};
use super::near::{near_branch_op_size, near_branch_target};
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::execute::data::stack_op_size;

/// Group 4: INC/DEC r/m8 (0xFE)
pub fn group4(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let has_rex = ctx.has_any_rex();
    let modrm_start = ctx.cursor;
    let modrm = ctx.consume_u8()?;
    let op = (modrm >> 3) & 0x07;
    let rm = (modrm & 0x07) | ctx.any_rex_b();

    match op {
        0 => {
            // INC r/m8 - preserves CF (lazy OF/SF/ZF/AF/PF).
            vcpu.resolve_lazy_cf();
            if modrm >> 6 == 3 {
                let val = vcpu.get_reg8(rm, has_rex);
                let result = (val as u8).wrapping_add(1) as u64;
                vcpu.set_reg8(rm, result, has_rex);
                vcpu.set_lazy_inc(val, result, 1);
            } else {
                let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
                ctx.cursor = modrm_start + 1 + extra;
                let (val, result) = if ctx.has_lock {
                    vcpu.mmu.atomic_rmw_mem(
                        addr,
                        1,
                        rax_memory::atomic_ram::RamAtomicOp::Add,
                        1,
                        &vcpu.sregs,
                    )?
                } else {
                    let val = vcpu.mmu.read_u8(addr, &vcpu.sregs)? as u64;
                    let result = (val as u8).wrapping_add(1) as u64;
                    vcpu.mmu.write_u8(addr, result as u8, &vcpu.sregs)?;
                    (val, result)
                };
                vcpu.set_lazy_inc(val, result, 1);
            }
            vcpu.regs.rip += ctx.cursor as u64;
        }
        1 => {
            // DEC r/m8 - preserves CF (lazy OF/SF/ZF/AF/PF).
            vcpu.resolve_lazy_cf();
            if modrm >> 6 == 3 {
                let val = vcpu.get_reg8(rm, has_rex);
                let result = (val as u8).wrapping_sub(1) as u64;
                vcpu.set_reg8(rm, result, has_rex);
                vcpu.set_lazy_dec(val, result, 1);
            } else {
                let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
                ctx.cursor = modrm_start + 1 + extra;
                let (val, result) = if ctx.has_lock {
                    vcpu.mmu.atomic_rmw_mem(
                        addr,
                        1,
                        rax_memory::atomic_ram::RamAtomicOp::Sub,
                        1,
                        &vcpu.sregs,
                    )?
                } else {
                    let val = vcpu.mmu.read_u8(addr, &vcpu.sregs)? as u64;
                    let result = (val as u8).wrapping_sub(1) as u64;
                    vcpu.mmu.write_u8(addr, result as u8, &vcpu.sregs)?;
                    (val, result)
                };
                vcpu.set_lazy_dec(val, result, 1);
            }
            vcpu.regs.rip += ctx.cursor as u64;
        }
        _ => {
            // 0xFE /2-7 are undefined - inject #UD exception
            vcpu.inject_exception(6, None)?; // #UD = vector 6
            return Ok(None);
        }
    }
    Ok(None)
}

/// INC r/m (0xFF /0) memory-operand path (cold). CF is already locked in by the
/// caller's `resolve_lazy_cf`. Kept out-of-line so the register-direct INC/DEC
/// hot path keeps a minimal stack frame.
#[cold]
#[inline(never)]
fn group5_inc_mem(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    modrm_start: usize,
    op_size: u8,
) -> Result<()> {
    let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
    ctx.cursor = modrm_start + 1 + extra;
    let (val, result) = if ctx.has_lock {
        vcpu.mmu.atomic_rmw_mem(
            addr,
            op_size,
            rax_memory::atomic_ram::RamAtomicOp::Add,
            1,
            &vcpu.sregs,
        )?
    } else {
        let val = vcpu.read_mem(addr, op_size)?;
        let result = val.wrapping_add(1);
        vcpu.write_mem(addr, result, op_size)?;
        (val, result)
    };
    vcpu.set_lazy_inc(val, result, op_size);
    Ok(())
}

/// DEC r/m (0xFF /1) memory-operand path (cold). See `group5_inc_mem`.
#[cold]
#[inline(never)]
fn group5_dec_mem(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    modrm_start: usize,
    op_size: u8,
) -> Result<()> {
    let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
    ctx.cursor = modrm_start + 1 + extra;
    let (val, result) = if ctx.has_lock {
        vcpu.mmu.atomic_rmw_mem(
            addr,
            op_size,
            rax_memory::atomic_ram::RamAtomicOp::Sub,
            1,
            &vcpu.sregs,
        )?
    } else {
        let val = vcpu.read_mem(addr, op_size)?;
        let result = val.wrapping_sub(1);
        vcpu.write_mem(addr, result, op_size)?;
        (val, result)
    };
    vcpu.set_lazy_dec(val, result, op_size);
    Ok(())
}

/// PUSH r/m16/32/64 (0xFF /6), cold path.
#[cold]
#[inline(never)]
fn group5_push(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    modrm_start: usize,
    modrm: u8,
    rm: u8,
) -> Result<Option<VcpuExit>> {
    let op_size = stack_op_size(vcpu, ctx);

    let val = if modrm >> 6 == 3 {
        vcpu.get_reg(rm, op_size)
    } else {
        let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
        ctx.cursor = modrm_start + 1 + extra;
        vcpu.read_mem(addr, op_size)?
    };
    match op_size {
        2 => vcpu.push16(val as u16)?,
        4 => vcpu.push32(val as u32)?,
        8 => vcpu.push64(val)?,
        _ => {
            return Err(Error::Emulator(format!(
                "invalid PUSH r/m op size: {}",
                op_size
            )));
        }
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// Group 5: INC/DEC/CALL/JMP/PUSH (0xFF)
pub fn group5(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let modrm_start = ctx.cursor;
    let modrm = ctx.consume_u8()?;
    let op = (modrm >> 3) & 0x07;
    let rm = (modrm & 0x07) | ctx.any_rex_b();
    let op_size = ctx.op_size;

    match op {
        0 => {
            // INC r/m - preserves CF. Lazy: lock in the pending op's CF, then defer
            // the OF/SF/ZF/AF/PF computation to the next flag reader.
            vcpu.resolve_lazy_cf();
            if modrm >> 6 == 3 {
                let val = vcpu.get_reg(rm, op_size);
                let result = val.wrapping_add(1);
                vcpu.set_reg(rm, result, op_size);
                vcpu.set_lazy_inc(val, result, op_size);
            } else {
                group5_inc_mem(vcpu, ctx, modrm_start, op_size)?;
            }
            vcpu.regs.rip += ctx.cursor as u64;
        }
        1 => {
            // DEC r/m - preserves CF. Lazy: lock in the pending op's CF, then defer
            // the OF/SF/ZF/AF/PF computation to the next flag reader.
            vcpu.resolve_lazy_cf();
            if modrm >> 6 == 3 {
                let val = vcpu.get_reg(rm, op_size);
                let result = val.wrapping_sub(1);
                vcpu.set_reg(rm, result, op_size);
                vcpu.set_lazy_dec(val, result, op_size);
            } else {
                group5_dec_mem(vcpu, ctx, modrm_start, op_size)?;
            }
            vcpu.regs.rip += ctx.cursor as u64;
        }
        2 => {
            // CALL r/m16/r/m32/r/m64. Operand size controls target width and
            // pushed return-address width outside long mode.
            let op_size = near_branch_op_size(vcpu, ctx);
            let target = if modrm >> 6 == 3 {
                vcpu.get_reg(rm, op_size)
            } else {
                let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
                ctx.cursor = modrm_start + 1 + extra;
                vcpu.read_mem(addr, op_size)?
            };
            let return_address = vcpu.regs.rip.wrapping_add(ctx.cursor as u64);
            call_near(vcpu, op_size, target, return_address)?;
        }
        3 => {
            // CALL FAR m16:16/m16:32/m16:64
            ctx.cursor = modrm_start;
            return transfer_indirect(vcpu, ctx, FarTransfer::Call);
        }
        4 => {
            // JMP r/m16/r/m32/r/m64. Operand size controls target width outside
            // long mode.
            let op_size = near_branch_op_size(vcpu, ctx);
            let target = if modrm >> 6 == 3 {
                vcpu.get_reg(rm, op_size)
            } else {
                let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
                ctx.cursor = modrm_start + 1 + extra;
                vcpu.read_mem(addr, op_size)?
            };
            vcpu.regs.rip = near_branch_target(vcpu, target, op_size)?;
        }
        5 => {
            // JMP FAR m16:16/m16:32/m16:64
            ctx.cursor = modrm_start;
            return transfer_indirect(vcpu, ctx, FarTransfer::Jump);
        }
        6 => {
            // PUSH r/m16/32/64 (cold; stack push pulls in mode/op-size logic).
            return group5_push(vcpu, ctx, modrm_start, modrm, rm);
        }
        _ => {
            // 0xFF /7 is undefined - inject #UD exception
            // Don't advance RIP - exception should point to faulting instruction
            vcpu.inject_exception(6, None)?; // #UD = vector 6
        }
    }
    Ok(None)
}
