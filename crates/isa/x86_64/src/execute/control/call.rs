//! Call and return instructions: CALL, RET, RETF.

use crate::execute::system::X86SystemDescriptorFault;
use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};
use rax_core::width::OpWidth;

use crate::cpu::{InsnContext, X86_64Vcpu};

use super::X86FarReturnLoadFault;
use super::far::selector_error_code;

/// Operand size for near branches (CALL/RET near, JMP/Jcc near) and the stack
/// push/pop of the return address. A 64-bit code segment forces the operand
/// size of all near branches to 64 bits, regardless of 0x66 and REX.W (Intel
/// SDM Vol. 1 §6.4.7). In every other mode the general operand size
/// (`ctx.op_size`) applies. Using `ctx.op_size` directly is wrong in 64-bit
/// mode, where it is 32-bit without REX.W — a near CALL would then push a
/// 4-byte return address and misalign the callee's stack frame.
pub(super) fn near_branch_op_size(vcpu: &X86_64Vcpu, ctx: &InsnContext) -> u8 {
    if vcpu.sregs.cs.l { 8 } else { ctx.op_size }
}

/// #GP that names `selector`, or #GP(0) for a null selector.
fn selector_fault(selector: u16) -> Error {
    Error::GeneralProtection {
        error_code: u64::from(selector_error_code(selector)),
    }
}

/// Check that a far transfer outside 64-bit mode has a descriptor in its table.
pub(super) fn validate_far_selector(vcpu: &X86_64Vcpu, selector: u16) -> Result<()> {
    // Real mode (CR0.PE=0): a far selector is a raw segment value (CS.base =
    // selector<<4); there is no descriptor table to validate against.
    if vcpu.sregs.cr0 & 1 == 0 {
        return Ok(());
    }
    // The limit is the offset of the last byte, or 0 without an LDT.
    let limit = if selector & 0x4 != 0 {
        u32::from(vcpu.sregs.ldt.limit)
    } else {
        u32::from(vcpu.sregs.gdt.limit)
    };
    let is_null = selector & !0x3 == 0;
    if is_null || u32::from(selector | 0x7) > limit {
        return Err(selector_fault(selector));
    }
    Ok(())
}

/// Check that code of the privilege `level` can be in the segment of `selector`.
///
/// Intel SDM 086 Vol. 2A, CALL and IRET, and Vol. 2B, RET: a conforming segment
/// needs DPL <= level. Another one needs DPL = level and RPL <= level. The loader
/// takes a descriptor that is not one of present code for a flat segment, which
/// has no privilege of its own.
pub(super) fn validate_code_privilege(
    vcpu: &mut X86_64Vcpu,
    selector: u16,
    level: u16,
) -> Result<()> {
    let descriptor = vcpu.read_descriptor(selector)?.unwrap_or(0);
    // P, S and the type bit of code.
    let is_code = descriptor >> 40 & 0x98 == 0x98;
    let is_conforming = descriptor >> 42 & 1 != 0;
    let descriptor_level = (descriptor >> 45 & 0x3) as u16;
    let is_accessible = if is_conforming {
        descriptor_level <= level
    } else {
        descriptor_level == level && selector & 0x3 <= level
    };
    if is_code && !is_accessible {
        return Err(selector_fault(selector));
    }
    Ok(())
}

/// Check the privilege of a far return outside 64-bit mode, which can only go to
/// the same or a less privileged level.
pub(super) fn validate_far_return(vcpu: &mut X86_64Vcpu, selector: u16) -> Result<()> {
    let level = selector & 0x3;
    if level < vcpu.sregs.cs.selector & 0x3 {
        return Err(selector_fault(selector));
    }
    validate_code_privilege(vcpu, selector, level)
}

/// Far CALL outside 64-bit mode. It pushes CS and the return address and does not
/// change the privilege level, because call gates are not supported here.
pub(super) fn call_far_protected_or_real(
    vcpu: &mut X86_64Vcpu,
    op_size: u8,
    mut selector: u16,
    offset: u64,
    return_address: u64,
) -> Result<Option<VcpuExit>> {
    validate_far_selector(vcpu, selector)?;
    let old_cs = vcpu.get_sreg(1);
    if vcpu.sregs.cr0 & 1 != 0 {
        let level = old_cs & 0x3;
        validate_code_privilege(vcpu, selector, level)?;
        selector = selector & !0x3 | level;
    }
    vcpu.with_restartable_stack(|vcpu| {
        push_by_size(vcpu, op_size, u64::from(old_cs))?;
        push_by_size(vcpu, op_size, return_address)
    })?;
    // Flat segmentation without a descriptor of present code.
    vcpu.load_code_segment_lenient(selector);
    vcpu.regs.rip = offset;
    Ok(None)
}

fn pop_by_size(vcpu: &mut X86_64Vcpu, size: u8) -> Result<u64> {
    match size {
        2 => Ok(vcpu.pop16()? as u64),
        4 => Ok(vcpu.pop32()? as u64),
        8 => vcpu.pop64(),
        _ => Err(Error::Emulator(format!("invalid stack pop size: {}", size))),
    }
}

fn push_by_size(vcpu: &mut X86_64Vcpu, size: u8, value: u64) -> Result<()> {
    match size {
        2 => vcpu.push16(value as u16),
        4 => vcpu.push32(value as u32),
        8 => vcpu.push64(value),
        _ => Err(Error::Emulator(format!(
            "invalid stack push size: {}",
            size
        ))),
    }
}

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
    let ret_addr = vcpu.regs.rip + ctx.cursor as u64;
    let target = (vcpu.regs.rip as i64 + ctx.cursor as i64 + disp) as u64;
    vcpu.regs.rip = match op_size {
        2 => {
            vcpu.push16(ret_addr as u16)?;
            target & 0xFFFF
        }
        4 => {
            vcpu.push32(ret_addr as u32)?;
            target & 0xFFFF_FFFF
        }
        _ => {
            vcpu.push64(ret_addr)?;
            target
        }
    };
    Ok(None)
}

/// RET (0xC3)
pub fn ret(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // Near RET defaults to 64-bit operand size in long mode — it must pop the
    // same width the matching CALL pushed (see `near_branch_op_size`).
    let op_size = near_branch_op_size(vcpu, ctx);
    let ret_addr = pop_by_size(vcpu, op_size)?;
    vcpu.regs.rip = mask_ip(ret_addr, op_size);
    Ok(None)
}

/// RET imm16 (0xC2)
pub fn ret_imm16(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = near_branch_op_size(vcpu, ctx);
    let imm = ctx.consume_u16()?;
    let ret_addr = pop_by_size(vcpu, op_size)?;
    let new_rsp = vcpu.stack_pointer_wrapping_add(u64::from(imm));
    vcpu.set_stack_pointer_offset(new_rsp);
    vcpu.regs.rip = mask_ip(ret_addr, op_size);
    Ok(None)
}

/// Truncate an instruction pointer to the operand-size width (16-bit IP wraps).
fn mask_ip(ip: u64, op_size: u8) -> u64 {
    match op_size {
        2 => ip & 0xFFFF,
        4 => ip & 0xFFFF_FFFF,
        _ => ip,
    }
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
    let op_size = ctx.op_size;
    if vcpu.sregs.cs.l && vcpu.sregs.efer & (1 << 10) != 0 {
        return retf_long_mode(vcpu, op_size, 0);
    }
    vcpu.with_restartable_stack(|vcpu| retf_protected_or_real(vcpu, op_size, 0))
}

/// RETF outside IA-32e mode. It releases `imm` bytes behind the return address.
fn retf_protected_or_real(
    vcpu: &mut X86_64Vcpu,
    op_size: u8,
    imm: u16,
) -> Result<Option<VcpuExit>> {
    let ret_addr = pop_by_size(vcpu, op_size)?;
    let cs = pop_by_size(vcpu, op_size)? as u16;
    validate_far_selector(vcpu, cs)?;

    // Real mode (CR0.PE=0) has no privilege levels: a far return just pops
    // IP:CS (CS.base = selector<<4). The CPL/SS-switch logic below applies only
    // in protected mode — there a selector's low 2 bits are an RPL, but in real
    // mode they are part of the raw segment value and must not be misread.
    if vcpu.sregs.cr0 & 1 != 0 {
        validate_far_return(vcpu, cs)?;
        let old_cpl = vcpu.sregs.cs.selector & 0x3;
        let new_cpl = cs & 0x3;
        if new_cpl > old_cpl {
            let new_rsp = pop_by_size(vcpu, op_size)?;
            let new_ss = pop_by_size(vcpu, op_size)? as u16;
            vcpu.set_sreg(2, new_ss); // SS is segment register 2
            vcpu.regs.rsp = new_rsp;
        }
    }

    vcpu.regs.rsp = vcpu.regs.rsp.wrapping_add(imm as u64);
    vcpu.regs.rip = mask_ip(ret_addr, op_size);
    // Load CS from the real descriptor (falls back to flat segmentation when the
    // descriptor table slot is not a usable present code segment).
    vcpu.load_code_segment_lenient(cs);
    Ok(None)
}

/// RETF imm16 - far return with stack pop (0xCA)
pub fn retf_imm16(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let imm = ctx.consume_u16()?;
    let op_size = ctx.op_size;
    if vcpu.sregs.cs.l && vcpu.sregs.efer & (1 << 10) != 0 {
        return retf_long_mode(vcpu, op_size, imm);
    }
    vcpu.with_restartable_stack(|vcpu| retf_protected_or_real(vcpu, op_size, imm))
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
        2 => ctx.consume_u16()? as u64,
        4 => ctx.consume_u32()? as u64,
        _ => {
            return Err(Error::Emulator(format!(
                "CALL FAR ptr16:16/ptr16:32 invalid operand size: {}",
                ctx.op_size
            )));
        }
    };
    let selector = ctx.consume_u16()?;
    let ret_addr = vcpu.regs.rip + ctx.cursor as u64;
    call_far_protected_or_real(vcpu, ctx.op_size, selector, offset, ret_addr)
}

/// CALL FAR m16:16/m16:32/m16:64 (0xFF /3)
/// Far call with memory indirect - pushes CS:IP then jumps to address from memory.
/// Offset size follows the operand-size attribute (16/32 in non-64-bit, 16/32/64 in 64-bit).
pub fn call_far_mem(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let modrm_start = ctx.cursor;
    let _modrm = ctx.consume_u8()?;

    // Get memory address
    let (addr, extra) = vcpu.decode_modrm_addr(ctx, modrm_start)?;
    ctx.cursor = modrm_start + 1 + extra;

    let offset_size = ctx.op_size;

    // Read offset and selector from memory
    let offset = vcpu.read_mem(addr, offset_size)?;
    let selector = vcpu.mmu.read_u16(addr + offset_size as u64, &vcpu.sregs)?;
    let ret_addr = vcpu.regs.rip + ctx.cursor as u64;
    call_far_protected_or_real(vcpu, offset_size, selector, offset, ret_addr)
}
