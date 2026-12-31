//! Jump instructions: JMP, Jcc.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::near::{near_branch_op_size, near_branch_target};
use crate::cpu::{InsnContext, X86_64Vcpu};

/// Displacement of a near branch with rel16 for a 16-bit operand size and
/// otherwise rel32, which is sign-extended in 64-bit mode as well.
#[inline]
fn consume_displacement(ctx: &mut InsnContext, op_size: u8) -> Result<i64> {
    Ok(if op_size == 2 {
        i64::from(ctx.consume_u16()? as i16)
    } else {
        i64::from(ctx.consume_u32()? as i32)
    })
}

/// Branch `disp` bytes behind the instruction. A 16-bit operand size truncates
/// the target to 16 bits. The fall-through address of a conditional jump does not
/// depend on the operand size.
#[inline]
fn jump_relative(vcpu: &mut X86_64Vcpu, ctx: &InsnContext, disp: i64, op_size: u8) -> Result<()> {
    let next_rip = vcpu.regs.rip.wrapping_add(ctx.cursor as u64);
    vcpu.regs.rip = near_branch_target(vcpu, next_rip.wrapping_add_signed(disp), op_size)?;
    Ok(())
}

/// JMP rel8 (0xEB)
pub fn jmp_rel8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = near_branch_op_size(vcpu, ctx);
    let disp = i64::from(ctx.consume_u8()? as i8);
    jump_relative(vcpu, ctx, disp, op_size)?;
    Ok(None)
}

/// JMP rel16/rel32 (0xE9)
pub fn jmp_rel32(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = near_branch_op_size(vcpu, ctx);
    let disp = consume_displacement(ctx, op_size)?;
    jump_relative(vcpu, ctx, disp, op_size)?;
    Ok(None)
}

/// JMPABS imm64 (APX REX2 + 0xA1)
pub fn jmp_abs(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let target = ctx.consume_u64()?;
    vcpu.regs.rip = near_branch_target(vcpu, target, 8)?;
    Ok(None)
}

/// Jcc rel8 (0x70-0x7F)
pub fn jcc_rel8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext, cc: u8) -> Result<Option<VcpuExit>> {
    let op_size = near_branch_op_size(vcpu, ctx);
    let disp = i64::from(ctx.consume_u8()? as i8);
    jump_conditional(vcpu, ctx, cc, disp, op_size)
}

/// Jcc rel16/rel32 (0x0F 0x80-0x8F)
pub fn jcc_rel32(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext, cc: u8) -> Result<Option<VcpuExit>> {
    let op_size = near_branch_op_size(vcpu, ctx);
    let disp = consume_displacement(ctx, op_size)?;
    jump_conditional(vcpu, ctx, cc, disp, op_size)
}

#[inline]
fn jump_conditional(
    vcpu: &mut X86_64Vcpu,
    ctx: &InsnContext,
    cc: u8,
    disp: i64,
    op_size: u8,
) -> Result<Option<VcpuExit>> {
    if vcpu.check_condition(cc) {
        jump_relative(vcpu, ctx, disp, op_size)?;
    } else {
        vcpu.regs.rip = vcpu.regs.rip.wrapping_add(ctx.cursor as u64);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    use crate::cpu::MAX_INSN_LEN;
    use crate::flags;

    const HIGH_RIP: u64 = 0xFFFF_FFFF_8124_9EE0;

    fn long_mode_vcpu(rflags: u64) -> X86_64Vcpu {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        let mut vcpu = X86_64Vcpu::new(0, mem);
        vcpu.regs.rip = HIGH_RIP;
        vcpu.regs.rflags = rflags;
        vcpu.sregs.cs.l = true;
        vcpu.sregs.cs.db = false;
        vcpu
    }

    fn context(instruction: &[u8], opcode: u8) -> InsnContext {
        let mut bytes = [0; MAX_INSN_LEN];
        bytes[..instruction.len()].copy_from_slice(instruction);
        InsnContext {
            bytes,
            bytes_len: instruction.len(),
            cursor: 1,
            rex: None,
            rex2: None,
            operand_size_override: false,
            address_size_override: false,
            rep_prefix: None,
            op_size: 4,
            rip_relative_offset: 0,
            segment_override: None,
            evex: None,
            opcode,
            has_lock: false,
            aligned_operand: false,
            narrow_address: None,
            boundary_gp: false,
            boundary_fault: None,
        }
    }

    #[test]
    fn long_mode_jmp_rel8_preserves_high_rip_bits() {
        let mut vcpu = long_mode_vcpu(0x2);
        let mut ctx = context(&[0xEB, 0x05], 0xEB);

        jmp_rel8(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(vcpu.regs.rip, HIGH_RIP + 2 + 5);
    }

    #[test]
    fn long_mode_jmp_rel32_preserves_high_rip_bits() {
        let mut vcpu = long_mode_vcpu(0x2);
        let mut ctx = context(&[0xE9, 0x05, 0x00, 0x00, 0x00], 0xE9);

        jmp_rel32(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(vcpu.regs.rip, HIGH_RIP + 5 + 5);
    }

    #[test]
    fn long_mode_jcc_not_taken_preserves_high_rip_bits() {
        let mut vcpu = long_mode_vcpu(0x2 | flags::bits::ZF);
        let mut ctx = context(&[0x75, 0x05], 0x75);

        jcc_rel8(&mut vcpu, &mut ctx, 0x5).unwrap();

        assert_eq!(vcpu.regs.rip, HIGH_RIP + 2);
    }
}
