//! Call and return instructions: CALL, RET, RETF.

use crate::execute::system::X86SystemDescriptorFault;
use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};
use rax_core::width::OpWidth;

use crate::cpu::{InsnContext, X86_64Vcpu};

use super::X86FarReturnLoadFault;
use super::near::{near_branch_op_size, near_branch_target, pop_by_size, push_by_size};
use super::segmented::{complete, operand_width};

/// CALL rel32 (0xE8)
pub fn call_rel32(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // Displacement is rel16 for a 16-bit operand size, else rel32 (sign-extended
    // — also in 64-bit mode). The pushed return address and the IP truncation
    // follow the operand size: 16-bit pushes 2 bytes and wraps IP to 16 bits,
    // 32-bit pushes 4, 64-bit pushes 8. A near CALL defaults to 64-bit operand
    // size in long mode (NOT ctx.op_size, which is 32-bit without REX.W).
    let op_size = near_branch_op_size(vcpu, ctx);
    let disp = if op_size == 2 {
        ctx.consume_u16()? as i16 as i64
    } else {
        ctx.consume_u32()? as i32 as i64
    };
    let return_address = vcpu.regs.rip.wrapping_add(ctx.cursor as u64);
    call_near(
        vcpu,
        op_size,
        return_address.wrapping_add_signed(disp),
        return_address,
    )?;
    Ok(None)
}

/// Push the return address of a near CALL and continue at `address`. The target
/// is checked before the push (Intel SDM 086 Vol. 2A, CALL).
#[inline]
pub(super) fn call_near(
    vcpu: &mut X86_64Vcpu,
    op_size: u8,
    address: u64,
    return_address: u64,
) -> Result<()> {
    let target = near_branch_target(vcpu, address, op_size)?;
    push_by_size(vcpu, op_size, return_address)?;
    vcpu.regs.rip = target;
    Ok(())
}

/// RET (0xC3)
pub fn ret(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // Near RET defaults to 64-bit operand size in long mode — it must pop the
    // same width the matching CALL pushed (see `near_branch_op_size`).
    let op_size = near_branch_op_size(vcpu, ctx);
    return_near(vcpu, op_size, 0)
}

/// RET imm16 (0xC2)
pub fn ret_imm16(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = near_branch_op_size(vcpu, ctx);
    let pop_bytes = ctx.consume_u16()?;
    return_near(vcpu, op_size, pop_bytes)
}

#[inline]
fn return_near(vcpu: &mut X86_64Vcpu, op_size: u8, pop_bytes: u16) -> Result<Option<VcpuExit>> {
    let rsp = vcpu.regs.rsp;
    let address = pop_by_size(vcpu, op_size)?;
    match near_branch_target(vcpu, address, op_size) {
        Ok(target) => vcpu.regs.rip = target,
        Err(fault) => {
            vcpu.regs.rsp = rsp;
            return Err(fault);
        }
    }
    if pop_bytes != 0 {
        let new_rsp = vcpu.stack_pointer_wrapping_add(u64::from(pop_bytes));
        vcpu.set_stack_pointer_offset(new_rsp);
    }
    Ok(None)
}

fn retf_long_mode(vcpu: &mut X86_64Vcpu, op_size: u8, pop_bytes: u16) -> Result<Option<VcpuExit>> {
    let width = match op_size {
        2 => OpWidth::W16,
        4 => OpWidth::W32,
        8 => OpWidth::W64,
        _ => {
            return Err(Error::Emulator(format!(
                "RETF invalid long-mode operand size: {op_size}"
            )));
        }
    };
    match vcpu.return_far_long_mode(width, pop_bytes, false) {
        Ok(()) => Ok(None),
        Err(fault) => deliver_return_fault(vcpu, fault),
    }
}

pub(super) fn deliver_return_fault(
    vcpu: &mut X86_64Vcpu,
    fault: X86FarReturnLoadFault,
) -> Result<Option<VcpuExit>> {
    let (vector, code) = match fault {
        X86FarReturnLoadFault::Architectural(X86SystemDescriptorFault::GeneralProtection {
            error_code,
        }) => (13, error_code),
        X86FarReturnLoadFault::Architectural(X86SystemDescriptorFault::SegmentNotPresent {
            error_code,
        }) => (11, error_code),
        X86FarReturnLoadFault::StackSegment { error_code } => (12, error_code),
        X86FarReturnLoadFault::Memory(error) => return Err(error),
        X86FarReturnLoadFault::NativeDeopt => {
            return Err(Error::Emulator("invalid direct IA-32e return frame".into()));
        }
    };
    vcpu.inject_exception(vector, Some(u64::from(code)))?;
    Ok(None)
}

/// RETF - far return (0xCB)
pub fn retf(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    return_far(vcpu, ctx.op_size, 0)
}

/// RETF imm16 - far return with stack pop (0xCA)
pub fn retf_imm16(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let pop_bytes = ctx.consume_u16()?;
    return_far(vcpu, ctx.op_size, pop_bytes)
}

fn return_far(vcpu: &mut X86_64Vcpu, op_size: u8, pop_bytes: u16) -> Result<Option<VcpuExit>> {
    if vcpu.sregs.cs.l && vcpu.is_ia32e_mode() {
        return retf_long_mode(vcpu, op_size, pop_bytes);
    }
    let result = vcpu.return_far_segmented(operand_width(op_size), pop_bytes);
    complete(vcpu, result)
}

/// CALL FAR ptr16:16/ptr16:32 (0x9A)
/// Far call with immediate pointer - pushes CS:IP then jumps
/// Note: This opcode is invalid in 64-bit mode.
pub fn call_far_ptr(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    if vcpu.sregs.cs.l {
        vcpu.inject_exception(6, None)?;
        return Ok(None);
    }

    let offset = match ctx.op_size {
        2 => u64::from(ctx.consume_u16()?),
        _ => u64::from(ctx.consume_u32()?),
    };
    let selector = ctx.consume_u16()?;
    let return_rip = vcpu.regs.rip.wrapping_add(ctx.cursor as u64);
    let width = operand_width(ctx.op_size);
    let result = vcpu.call_far_segmented(selector, offset, width, return_rip);
    complete(vcpu, result)
}
