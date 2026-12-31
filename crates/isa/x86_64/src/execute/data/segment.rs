//! Loads of ES, SS, DS, FS and GS: MOV, POP, LES, LDS, LSS, LFS and LGS.

use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};

use super::stack::stack_op_size;
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::decode::{MemoryOperand, Operand};
use crate::execute::system::{
    X86SegmentLoadTarget, X86SegmentSelectorLoadFault, deliver_descriptor_fault,
};
use crate::linear::is_canonical_range;

/// The segment register `number` of a MOV or POP, or `None` for CS and the
/// numbers without a register.
pub(crate) fn segment_load_target(number: u8) -> Option<X86SegmentLoadTarget> {
    match number {
        0 => Some(X86SegmentLoadTarget::Es),
        2 => Some(X86SegmentLoadTarget::Ss),
        3 => Some(X86SegmentLoadTarget::Ds),
        4 => Some(X86SegmentLoadTarget::Fs),
        5 => Some(X86SegmentLoadTarget::Gs),
        _ => None,
    }
}

/// Load `target` for `selector`. Returns false if the guest has received the
/// exception of the load.
fn load_segment(
    vcpu: &mut X86_64Vcpu,
    target: X86SegmentLoadTarget,
    selector: u16,
) -> Result<bool> {
    match vcpu.load_segment_selector(target, selector, false) {
        Ok(()) => return Ok(true),
        Err(X86SegmentSelectorLoadFault::Architectural(fault)) => {
            deliver_descriptor_fault(vcpu, fault)?;
        }
        Err(X86SegmentSelectorLoadFault::StackSegment { error_code }) => {
            vcpu.inject_exception(12, Some(u64::from(error_code)))?;
        }
        Err(X86SegmentSelectorLoadFault::Memory(error)) => return Err(error),
        Err(X86SegmentSelectorLoadFault::NativeDeopt) => {
            unreachable!("direct segment load cannot request native deoptimization")
        }
    }
    Ok(false)
}

/// MOV of `source` to a segment register. A source in memory has `size` bytes, of
/// which the lowest two are the selector. `length` is that of the instruction.
pub(crate) fn move_to_segment(
    vcpu: &mut X86_64Vcpu,
    target: X86SegmentLoadTarget,
    source: &Operand,
    size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let selector = match source {
        Operand::Register(register) => vcpu.get_reg(*register, 2),
        Operand::Memory(memory) => {
            let Some(address) = vcpu.canonical_address(memory, size.into())? else {
                return Ok(None);
            };
            vcpu.read_mem(address, size)?
        }
    };
    if !load_segment(vcpu, target, selector as u16)? {
        return Ok(None);
    }
    if matches!(target, X86SegmentLoadTarget::Ss) {
        vcpu.inhibit_events_after_stack_segment_load();
    }
    vcpu.regs.rip += length;
    Ok(None)
}

/// Load `target` and `register` from the far pointer at `source`, whose offset has
/// `op_size` bytes. `length` is that of the instruction.
pub(crate) fn load_far_pointer(
    vcpu: &mut X86_64Vcpu,
    target: X86SegmentLoadTarget,
    register: u8,
    source: &MemoryOperand,
    op_size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let Some(address) = vcpu.canonical_address(source, u64::from(op_size) + 2)? else {
        return Ok(None);
    };
    let offset = vcpu.read_mem(address, op_size)?;
    let selector_address = vcpu.segment_linear(address, u64::from(op_size));
    let selector = vcpu.read_mem(selector_address, 2)? as u16;
    if !load_segment(vcpu, target, selector)? {
        return Ok(None);
    }
    vcpu.set_reg(register, offset, op_size);
    vcpu.regs.rip += length;
    Ok(None)
}

/// POP of a segment register with a stack element of `op_size` bytes. `length` is
/// that of the instruction.
pub(crate) fn pop_segment(
    vcpu: &mut X86_64Vcpu,
    target: X86SegmentLoadTarget,
    op_size: u8,
    length: u64,
) -> Result<Option<VcpuExit>> {
    let stack_offset = vcpu.stack_pointer_offset();
    let stack_address_size = if vcpu.sregs.cs.l {
        8
    } else if vcpu.sregs.ss.db {
        4
    } else {
        2
    };
    let stack_address = if vcpu.sregs.cs.l {
        stack_offset
    } else {
        vcpu.segment_linear(vcpu.sregs.ss.base, stack_offset)
    };
    if vcpu.sregs.cs.l && !is_canonical_range(stack_address, op_size.into()) {
        vcpu.inject_exception(12, Some(0))?;
        return Ok(None);
    }
    let selector = vcpu.read_mem(stack_address, op_size)? as u16;
    if !load_segment(vcpu, target, selector)? {
        return Ok(None);
    }

    // POP SS can change SS.B. The stack read and pointer increment both use
    // the pre-instruction stack-address size, so commit without consulting the
    // newly loaded descriptor.
    let new_stack_offset = stack_offset.wrapping_add(op_size.into());
    vcpu.regs.rsp = match stack_address_size {
        2 => (vcpu.regs.rsp & !0xFFFF) | (new_stack_offset & 0xFFFF),
        4 => new_stack_offset & 0xFFFF_FFFF,
        _ => new_stack_offset,
    };
    if matches!(target, X86SegmentLoadTarget::Ss) {
        vcpu.inhibit_events_after_stack_segment_load();
    }
    vcpu.regs.rip += length;
    Ok(None)
}

/// Size of a selector in memory for MOV: W=1 selects an access of 8 bytes.
pub(crate) fn segment_source_size(ctx: &InsnContext) -> u8 {
    if ctx.any_rex_w() { 8 } else { 2 }
}

/// MOV Sreg, r/m16 or r/m64 (0x8E). Register sources always contribute their
/// low 16 bits; W=1 selects an 8-byte memory read and still loads only bits
/// 15:0. ModR/M.reg is not extended by REX/REX2.
pub fn mov_sreg_rm(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let modrm = ctx.peek_u8()?;
    // CS and /6-/7 are invalid before any source-memory access.
    let Some(target) = segment_load_target((modrm >> 3) & 7) else {
        return vcpu.inject_undefined_instruction();
    };
    let (_, source) = ctx.parse_modrm(vcpu)?;
    let size = segment_source_size(ctx);
    move_to_segment(vcpu, target, &source, size, ctx.cursor as u64)
}

/// POP Sreg (ES/SS/DS/FS/GS)
pub fn pop_sreg(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    sreg: u8,
) -> Result<Option<VcpuExit>> {
    let in_64bit_mode = vcpu.sregs.cs.l && vcpu.is_ia32e_mode();
    if in_64bit_mode && sreg < 4 {
        // POP ES/SS/DS are invalid in 64-bit mode.
        return vcpu.inject_undefined_instruction();
    }
    let target = segment_load_target(sreg)
        .ok_or_else(|| Error::Emulator(format!("invalid POP segment register: {sreg}")))?;
    let op_size = stack_op_size(vcpu, ctx);
    pop_segment(vcpu, target, op_size, ctx.cursor as u64)
}

fn load_pointer_to_segment(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    target: X86SegmentLoadTarget,
) -> Result<Option<VcpuExit>> {
    let (register, Operand::Memory(source)) = ctx.parse_modrm(vcpu)? else {
        return vcpu.inject_undefined_instruction();
    };
    let (op_size, length) = (ctx.op_size, ctx.cursor as u64);
    load_far_pointer(vcpu, target, register, &source, op_size, length)
}

/// LES r16/32, m16:16/32 (0xC4) - Load far pointer into ES and GPR.
pub fn les(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    load_pointer_to_segment(vcpu, ctx, X86SegmentLoadTarget::Es)
}

/// LDS r16/32, m16:16/32 (0xC5) - Load far pointer into DS and GPR.
pub fn lds(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    load_pointer_to_segment(vcpu, ctx, X86SegmentLoadTarget::Ds)
}

/// LSS r16/32/64, m16:16/32/64 (0F B2) - Load far pointer into SS and GPR.
pub fn lss(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    load_pointer_to_segment(vcpu, ctx, X86SegmentLoadTarget::Ss)
}

/// LFS r16/32/64, m16:16/32/64 (0F B4) - Load far pointer into FS and GPR.
pub fn lfs(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    load_pointer_to_segment(vcpu, ctx, X86SegmentLoadTarget::Fs)
}

/// LGS r16/32/64, m16:16/32/64 (0F B5) - Load far pointer into GS and GPR.
pub fn lgs(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    load_pointer_to_segment(vcpu, ctx, X86SegmentLoadTarget::Gs)
}
