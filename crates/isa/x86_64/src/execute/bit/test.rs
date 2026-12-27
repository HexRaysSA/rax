//! Bit test instructions: BT, BTS, BTR, BTC.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::flags;

#[inline]
fn signed_bit_offset(vcpu: &X86_64Vcpu, reg: u8, op_size: u8) -> i64 {
    match op_size {
        2 => (vcpu.get_reg(reg, 2) as u16 as i16) as i64,
        4 => (vcpu.get_reg(reg, 4) as u32 as i32) as i64,
        8 => vcpu.get_reg(reg, 8) as i64,
        _ => vcpu.get_reg(reg, op_size) as i64,
    }
}

/// Address of the word that contains a bit of a bit string in memory, and the
/// position of the bit in that word. The word index is the bit offset divided
/// by the word size, rounded towards negative infinity.
#[inline]
fn bit_string_operand(base: u64, bit_offset: i64, op_size: u8) -> (u64, u64) {
    let op_bits = i64::from(op_size) * 8;
    let byte_offset = bit_offset.div_euclid(op_bits) * i64::from(op_size);
    let bit_position = bit_offset.rem_euclid(op_bits) as u64;
    (base.wrapping_add(byte_offset as u64), bit_position)
}

/// [`bit_string_operand`] of the bit string at the linear address `linear`, whose
/// ModR/M byte is at `modrm_start`.
///
/// The word is at "Effective Address + (4 * (BitOffset DIV 32))" (Intel SDM 086
/// Vol. 2A, BT). Segment offsets have the size of the address-size attribute
/// (Vol. 1, 3.6), so that the sum wraps at 16 or 32 bits before the segment base
/// is added.
#[inline]
fn addressed_word(
    vcpu: &X86_64Vcpu,
    ctx: &InsnContext,
    modrm_start: usize,
    linear: u64,
    bit_offset: i64,
) -> Result<(u64, u64)> {
    if let Some(narrow) = vcpu.modrm_narrow_address(ctx, modrm_start)? {
        let (displacement, bit_position) = bit_string_operand(0, bit_offset, ctx.op_size);
        let address = narrow.displace(linear, displacement as i64);
        return Ok((address, bit_position));
    }
    Ok(bit_string_operand(linear, bit_offset, ctx.op_size))
}

#[cfg(test)]
mod tests {
    use super::bit_string_operand;

    #[test]
    fn bit_string_words_round_towards_negative_infinity_up_to_the_extreme_offsets() {
        let base = 0x1000u64;
        for (op_size, bit_offset, address, position) in [
            (2, 15, base, 15),
            (2, 16, base + 2, 0),
            (2, -1, base - 2, 15),
            (2, -16, base - 2, 0),
            (2, -17, base - 4, 15),
            (4, i64::from(i32::MIN), base.wrapping_sub(1 << 28), 0),
            (8, -1, base - 8, 63),
            (8, i64::MIN, base.wrapping_sub(1 << 60), 0),
            (8, i64::MIN + 1, base.wrapping_sub(1 << 60), 1),
            (8, i64::MAX, base.wrapping_add((1 << 60) - 8), 63),
        ] {
            assert_eq!(
                bit_string_operand(base, bit_offset, op_size),
                (address, position),
                "operand size {op_size}, bit offset {bit_offset:#x}"
            );
        }
    }
}

/// BT r/m, r (0x0F 0xA3)
/// For memory operands, the bit offset can extend beyond the operand size,
/// causing the effective address to be adjusted.
pub fn bt_rm_r(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // BT/BTS/BTR/BTC write only CF and preserve the other status flags.
    // After a lazy Jcc/SETcc/CMOVcc the authoritative flags live in
    // lazy_flags, not regs.rflags; commit them before the partial CF
    // write so the preserved ZF/SF/OF/PF/AF are not lost.
    vcpu.materialize_flags();
    let op_size = ctx.op_size;
    let modrm_start = ctx.cursor;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let bit_offset = signed_bit_offset(vcpu, reg, op_size);

    let (value, bit_pos) = if is_memory {
        let (effective_addr, bit_pos) = addressed_word(vcpu, ctx, modrm_start, addr, bit_offset)?;
        (vcpu.read_mem(effective_addr, op_size)?, bit_pos)
    } else {
        let bit_pos = (bit_offset as u64) & ((op_size * 8 - 1) as u64);
        (vcpu.get_reg(rm, op_size), bit_pos)
    };

    let cf_bit = (value >> bit_pos) & 1;
    if cf_bit != 0 {
        vcpu.regs.rflags |= flags::bits::CF;
    } else {
        vcpu.regs.rflags &= !flags::bits::CF;
    }
    // Clear lazy flags since we explicitly set CF
    vcpu.clear_lazy_flags();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// BTS r/m, r (0x0F 0xAB) - Bit Test and Set
/// For memory operands, the bit offset can extend beyond the operand size.
pub fn bts_rm_r(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // BT/BTS/BTR/BTC write only CF and preserve the other status flags.
    // After a lazy Jcc/SETcc/CMOVcc the authoritative flags live in
    // lazy_flags, not regs.rflags; commit them before the partial CF
    // write so the preserved ZF/SF/OF/PF/AF are not lost.
    vcpu.materialize_flags();
    let op_size = ctx.op_size;
    let modrm_start = ctx.cursor;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let bit_offset = signed_bit_offset(vcpu, reg, op_size);

    if is_memory {
        let (effective_addr, bit_pos) = addressed_word(vcpu, ctx, modrm_start, addr, bit_offset)?;
        let v = if ctx.has_lock {
            let (old, _) = vcpu.mmu.atomic_rmw_mem(
                effective_addr,
                op_size,
                rax_memory::atomic_ram::RamAtomicOp::Bts,
                bit_pos,
                &vcpu.sregs,
            )?;
            old
        } else {
            let v = vcpu.read_mem(effective_addr, op_size)?;
            let new_val = v | (1 << bit_pos);
            vcpu.write_mem(effective_addr, new_val, op_size)?;
            v
        };
        let cf_bit = (v >> bit_pos) & 1;
        if cf_bit != 0 {
            vcpu.regs.rflags |= flags::bits::CF;
        } else {
            vcpu.regs.rflags &= !flags::bits::CF;
        }
    } else {
        let bit_pos = (bit_offset as u64) & ((op_size * 8 - 1) as u64);
        let v = vcpu.get_reg(rm, op_size);
        let cf_bit = (v >> bit_pos) & 1;
        if cf_bit != 0 {
            vcpu.regs.rflags |= flags::bits::CF;
        } else {
            vcpu.regs.rflags &= !flags::bits::CF;
        }
        let new_val = v | (1 << bit_pos);
        vcpu.set_reg(rm, new_val, op_size);
    }
    // Clear lazy flags since we explicitly set CF
    vcpu.clear_lazy_flags();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// BTR r/m, r (0x0F 0xB3) - Bit Test and Reset
/// For memory operands, the bit offset can extend beyond the operand size.
pub fn btr_rm_r(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // BT/BTS/BTR/BTC write only CF and preserve the other status flags.
    // After a lazy Jcc/SETcc/CMOVcc the authoritative flags live in
    // lazy_flags, not regs.rflags; commit them before the partial CF
    // write so the preserved ZF/SF/OF/PF/AF are not lost.
    vcpu.materialize_flags();
    let op_size = ctx.op_size;
    let modrm_start = ctx.cursor;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let bit_offset = signed_bit_offset(vcpu, reg, op_size);

    if is_memory {
        let (effective_addr, bit_pos) = addressed_word(vcpu, ctx, modrm_start, addr, bit_offset)?;
        let v = if ctx.has_lock {
            let (old, _) = vcpu.mmu.atomic_rmw_mem(
                effective_addr,
                op_size,
                rax_memory::atomic_ram::RamAtomicOp::Btr,
                bit_pos,
                &vcpu.sregs,
            )?;
            old
        } else {
            let v = vcpu.read_mem(effective_addr, op_size)?;
            let new_val = v & !(1 << bit_pos);
            vcpu.write_mem(effective_addr, new_val, op_size)?;
            v
        };
        let cf_bit = (v >> bit_pos) & 1;
        if cf_bit != 0 {
            vcpu.regs.rflags |= flags::bits::CF;
        } else {
            vcpu.regs.rflags &= !flags::bits::CF;
        }
    } else {
        let bit_pos = (bit_offset as u64) & ((op_size * 8 - 1) as u64);
        let v = vcpu.get_reg(rm, op_size);
        let cf_bit = (v >> bit_pos) & 1;
        if cf_bit != 0 {
            vcpu.regs.rflags |= flags::bits::CF;
        } else {
            vcpu.regs.rflags &= !flags::bits::CF;
        }
        let new_val = v & !(1 << bit_pos);
        vcpu.set_reg(rm, new_val, op_size);
    }
    // Clear lazy flags since we explicitly set CF
    vcpu.clear_lazy_flags();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// BTC r/m, r (0x0F 0xBB) - Bit Test and Complement
/// For memory operands, the bit offset can extend beyond the operand size.
pub fn btc_rm_r(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // BT/BTS/BTR/BTC write only CF and preserve the other status flags.
    // After a lazy Jcc/SETcc/CMOVcc the authoritative flags live in
    // lazy_flags, not regs.rflags; commit them before the partial CF
    // write so the preserved ZF/SF/OF/PF/AF are not lost.
    vcpu.materialize_flags();
    let op_size = ctx.op_size;
    let modrm_start = ctx.cursor;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let bit_offset = signed_bit_offset(vcpu, reg, op_size);

    if is_memory {
        let (effective_addr, bit_pos) = addressed_word(vcpu, ctx, modrm_start, addr, bit_offset)?;
        let v = if ctx.has_lock {
            let (old, _) = vcpu.mmu.atomic_rmw_mem(
                effective_addr,
                op_size,
                rax_memory::atomic_ram::RamAtomicOp::Btc,
                bit_pos,
                &vcpu.sregs,
            )?;
            old
        } else {
            let v = vcpu.read_mem(effective_addr, op_size)?;
            let new_val = v ^ (1 << bit_pos);
            vcpu.write_mem(effective_addr, new_val, op_size)?;
            v
        };
        let cf_bit = (v >> bit_pos) & 1;
        if cf_bit != 0 {
            vcpu.regs.rflags |= flags::bits::CF;
        } else {
            vcpu.regs.rflags &= !flags::bits::CF;
        }
    } else {
        let bit_pos = (bit_offset as u64) & ((op_size * 8 - 1) as u64);
        let v = vcpu.get_reg(rm, op_size);
        let cf_bit = (v >> bit_pos) & 1;
        if cf_bit != 0 {
            vcpu.regs.rflags |= flags::bits::CF;
        } else {
            vcpu.regs.rflags &= !flags::bits::CF;
        }
        let new_val = v ^ (1 << bit_pos);
        vcpu.set_reg(rm, new_val, op_size);
    }
    // Clear lazy flags since we explicitly set CF
    vcpu.clear_lazy_flags();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// Group 8: BT/BTS/BTR/BTC with immediate (0x0F 0xBA)
pub fn group8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // BT/BTS/BTR/BTC write only CF and preserve the other status flags.
    // After a lazy Jcc/SETcc/CMOVcc the authoritative flags live in
    // lazy_flags, not regs.rflags; commit them before the partial CF
    // write so the preserved ZF/SF/OF/PF/AF are not lost.
    vcpu.materialize_flags();
    let op_size = ctx.op_size;
    ctx.rip_relative_offset = 1;
    let modrm_start = ctx.cursor;
    let modrm = ctx.consume_u8()?;
    let reg_op = (modrm >> 3) & 0x07;
    let rm = (modrm & 0x07) | ctx.any_rex_b();

    if reg_op < 4 {
        return vcpu.inject_undefined_instruction();
    }

    let addr_opt = if modrm >> 6 == 3 {
        None
    } else {
        let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
        ctx.cursor = modrm_start + 1 + extra;
        Some(addr)
    };

    let bit_pos = (ctx.consume_u8()? & ((op_size * 8 - 1) as u8)) as u64;

    let value = if let (Some(addr), true) = (addr_opt, ctx.has_lock && matches!(reg_op, 5 | 6 | 7))
    {
        let atomic_op = match reg_op {
            5 => rax_memory::atomic_ram::RamAtomicOp::Bts,
            6 => rax_memory::atomic_ram::RamAtomicOp::Btr,
            _ => rax_memory::atomic_ram::RamAtomicOp::Btc,
        };
        let (old, _) = vcpu
            .mmu
            .atomic_rmw_mem(addr, op_size, atomic_op, bit_pos, &vcpu.sregs)?;
        old
    } else {
        let value = match addr_opt {
            Some(addr) => vcpu.read_mem(addr, op_size)?,
            None => vcpu.get_reg(rm, op_size),
        };
        match reg_op {
            4 => {} // BT - just test
            5 => {
                let new_val = value | (1 << bit_pos);
                if let Some(addr) = addr_opt {
                    vcpu.write_mem(addr, new_val, op_size)?;
                } else {
                    vcpu.set_reg(rm, new_val, op_size);
                }
            }
            6 => {
                let new_val = value & !(1 << bit_pos);
                if let Some(addr) = addr_opt {
                    vcpu.write_mem(addr, new_val, op_size)?;
                } else {
                    vcpu.set_reg(rm, new_val, op_size);
                }
            }
            7 => {
                let new_val = value ^ (1 << bit_pos);
                if let Some(addr) = addr_opt {
                    vcpu.write_mem(addr, new_val, op_size)?;
                } else {
                    vcpu.set_reg(rm, new_val, op_size);
                }
            }
            _ => unreachable!("0F BA reg_op is masked to three bits"),
        }
        value
    };

    let cf_bit = (value >> bit_pos) & 1;
    if cf_bit != 0 {
        vcpu.regs.rflags |= flags::bits::CF;
    } else {
        vcpu.regs.rflags &= !flags::bits::CF;
    }
    // Clear lazy flags since we explicitly set CF
    vcpu.clear_lazy_flags();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
