//! Loop instructions: LOOP, LOOPZ, LOOPNZ, JRCXZ.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::near::{near_branch_op_size, near_branch_target};
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::flags;

fn loop_counter_width(vcpu: &X86_64Vcpu, ctx: &InsnContext) -> u8 {
    let in_long_mode = (vcpu.sregs.efer & 0x400) != 0;
    if in_long_mode && vcpu.sregs.cs.l {
        if ctx.address_size_override { 4 } else { 8 }
    } else {
        let default_16bit = !vcpu.sregs.cs.db;
        let is_16bit = default_16bit ^ ctx.address_size_override;
        if is_16bit { 2 } else { 4 }
    }
}

fn loop_counter_value(vcpu: &X86_64Vcpu, width: u8) -> u64 {
    match width {
        2 => u64::from(vcpu.regs.rcx as u16),
        4 => u64::from(vcpu.regs.rcx as u32),
        _ => vcpu.regs.rcx,
    }
}

/// Continue behind the instruction, or `disp` bytes further if `is_taken`. The
/// operand size truncates the target as for the other near branches. The address
/// size selects the counter only.
fn branch(vcpu: &mut X86_64Vcpu, ctx: &InsnContext, disp: i64, is_taken: bool) -> Result<()> {
    let next_rip = vcpu.regs.rip.wrapping_add(ctx.cursor as u64);
    vcpu.regs.rip = if is_taken {
        let op_size = near_branch_op_size(vcpu, ctx);
        near_branch_target(vcpu, next_rip.wrapping_add_signed(disp), op_size)?
    } else {
        next_rip
    };
    Ok(())
}

/// Decrement the counter and branch if it is not zero and `condition` holds. A
/// fault of the branch leaves the counter unchanged.
fn count_and_branch(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    condition: bool,
) -> Result<Option<VcpuExit>> {
    let disp = i64::from(ctx.consume_u8()? as i8);
    let width = loop_counter_width(vcpu, ctx);
    let old = vcpu.regs.rcx;
    vcpu.regs.rcx = match width {
        2 => (old & !0xFFFF) | u64::from((old as u16).wrapping_sub(1)),
        4 => u64::from((old as u32).wrapping_sub(1)),
        _ => old.wrapping_sub(1),
    };
    let is_taken = condition && loop_counter_value(vcpu, width) != 0;
    if let Err(fault) = branch(vcpu, ctx, disp, is_taken) {
        vcpu.regs.rcx = old;
        return Err(fault);
    }
    Ok(None)
}

/// LOOPNZ/LOOPNE rel8 (0xE0) - Decrement ECX/RCX; jump if not zero and ZF=0
pub fn loopnz(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    vcpu.materialize_flags();
    let is_zero = vcpu.regs.rflags & flags::bits::ZF != 0;
    count_and_branch(vcpu, ctx, !is_zero)
}

/// LOOPZ/LOOPE rel8 (0xE1) - Decrement ECX/RCX; jump if not zero and ZF=1
pub fn loopz(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    vcpu.materialize_flags();
    let is_zero = vcpu.regs.rflags & flags::bits::ZF != 0;
    count_and_branch(vcpu, ctx, is_zero)
}

/// LOOP rel8 (0xE2) - Decrement ECX/RCX; jump if not zero
pub fn loop_rel8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    count_and_branch(vcpu, ctx, true)
}

/// JRCXZ/JECXZ rel8 (0xE3) - Jump if RCX/ECX is zero
pub fn jrcxz(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let disp = i64::from(ctx.consume_u8()? as i8);
    let width = loop_counter_width(vcpu, ctx);
    let is_taken = loop_counter_value(vcpu, width) == 0;
    branch(vcpu, ctx, disp, is_taken)?;
    Ok(None)
}
