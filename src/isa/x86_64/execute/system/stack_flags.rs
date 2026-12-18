//! Stack-based flag instructions: PUSHF, POPF.

use crate::error::Result;
use crate::vm::vcpu::VcpuExit;

use super::control_regs::current_cpl;
use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};
use crate::isa::x86_64::flags;

pub(crate) use rax_model_x86_64::system::stack_flags::{
    X86StackFlagsFault, X86StackFlagsState, evaluate_x86_pop_flags, evaluate_x86_push_flags,
    validate_x86_stack_flags_access,
};

const CR0_AM: u64 = 1 << 18;

fn pushf_popf_op_size(vcpu: &X86_64Vcpu, ctx: &InsnContext) -> u8 {
    let in_long_mode = (vcpu.sregs.efer & 0x400) != 0;
    let in_64bit_mode = in_long_mode && vcpu.sregs.cs.l;

    if in_64bit_mode {
        // REX.W/REX2.W takes precedence over 66H; otherwise 66H selects W16.
        if ctx.any_rex_w() || !ctx.operand_size_override {
            8
        } else {
            2
        }
    } else {
        let default_16bit = !vcpu.sregs.cs.db;
        let is_16bit = default_16bit ^ ctx.operand_size_override;
        if is_16bit { 2 } else { 4 }
    }
}

fn architectural_state(vcpu: &X86_64Vcpu) -> X86StackFlagsState {
    X86StackFlagsState {
        cr0: vcpu.sregs.cr0,
        cr4: vcpu.sregs.cr4,
        rflags: vcpu.regs.rflags,
        cpl: current_cpl(vcpu),
    }
}

fn raise_gp0(vcpu: &mut X86_64Vcpu) -> Result<Option<VcpuExit>> {
    vcpu.inject_exception(13, Some(0))?;
    Ok(None)
}

fn validate_long_mode_stack_address(vcpu: &mut X86_64Vcpu, width: u8, push: bool) -> Result<bool> {
    if vcpu.sregs.efer & (1 << 10) == 0 || !vcpu.sregs.cs.l {
        return Ok(true);
    }
    let offset = if push {
        vcpu.stack_pointer_wrapping_sub(u64::from(width))
    } else {
        vcpu.stack_pointer_offset()
    };
    // CS.L implies a flat SS base for linear-address generation.
    let address = offset;
    let canonical = address
        .checked_add(u64::from(width) - 1)
        .is_some_and(|last| super::is_canonical_48(address) && super::is_canonical_48(last));
    if !canonical {
        vcpu.inject_exception(12, Some(0))?;
        return Ok(false);
    }
    if address & (u64::from(width) - 1) != 0
        && vcpu.sregs.cr0 & CR0_AM != 0
        && vcpu.regs.rflags & flags::bits::AC != 0
        && current_cpl(vcpu) == 3
    {
        vcpu.inject_exception(17, Some(0))?;
        return Ok(false);
    }
    Ok(true)
}

/// PUSHF/PUSHFD/PUSHFQ (0x9C).
pub fn pushf(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    vcpu.materialize_flags();
    let width = pushf_popf_op_size(vcpu, ctx);
    let image = match evaluate_x86_push_flags(architectural_state(vcpu), width) {
        Ok(image) => image,
        Err(X86StackFlagsFault::GeneralProtection) => return raise_gp0(vcpu),
        Err(X86StackFlagsFault::InvalidWidth) => unreachable!("decoded PUSHF width"),
    };
    if !validate_long_mode_stack_address(vcpu, width, true)? {
        return Ok(None);
    }

    match width {
        2 => vcpu.push16(image as u16)?,
        4 => vcpu.push32(image as u32)?,
        8 => vcpu.push64(image)?,
        _ => unreachable!("decoded PUSHF width"),
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// POPF/POPFD/POPFQ (0x9D).
pub fn popf(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    vcpu.materialize_flags();
    let width = pushf_popf_op_size(vcpu, ctx);
    let state = architectural_state(vcpu);
    match validate_x86_stack_flags_access(state, width) {
        Ok(()) => {}
        Err(X86StackFlagsFault::GeneralProtection) => return raise_gp0(vcpu),
        Err(X86StackFlagsFault::InvalidWidth) => unreachable!("decoded POPF width"),
    }
    if !validate_long_mode_stack_address(vcpu, width, false)? {
        return Ok(None);
    }

    let old_rsp = vcpu.regs.rsp;
    let popped = match width {
        2 => u64::from(vcpu.pop16()?),
        4 => u64::from(vcpu.pop32()?),
        8 => vcpu.pop64()?,
        _ => unreachable!("decoded POPF width"),
    };
    let new_rflags = match evaluate_x86_pop_flags(state, width, popped) {
        Ok(rflags) => rflags,
        Err(X86StackFlagsFault::GeneralProtection) => {
            // VME checks VIP/IF and TF after the stack read. The read remains
            // observable, but neither RSP nor RFLAGS commits on #GP(0).
            vcpu.regs.rsp = old_rsp;
            return raise_gp0(vcpu);
        }
        Err(X86StackFlagsFault::InvalidWidth) => unreachable!("decoded POPF width"),
    };

    vcpu.regs.rflags = new_rflags;
    vcpu.clear_lazy_flags();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
