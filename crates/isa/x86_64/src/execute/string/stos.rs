//! Store string instructions: STOSB, STOSW, STOSD, STOSQ.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use super::blocks::{RepeatedString, StringSource};
use super::{
    StringAddressSize, address_size, advance_index, dec_count, index, normalize_count,
    normalize_index, rep_count,
};
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::flags;

/// STOSB (0xAA)
pub fn stosb(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    stos_common(vcpu, ctx, 1)
}

/// STOSW/STOSD/STOSQ (0xAB)
pub fn stos(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = ctx.op_size;
    stos_common(vcpu, ctx, op_size)
}

/// Shared STOS implementation for all operand sizes (1/2/4/8).
///
/// Runs forward `REP STOS` in [`blocks`](super::blocks) if it can; otherwise falls back to
/// the element-by-element loop. Both paths produce identical architectural
/// state (RDI/RCX and memory) and fault behavior.
#[inline]
fn stos_common(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    op_size: u8,
) -> Result<Option<VcpuExit>> {
    let is_rep = ctx.rep_prefix.is_some();
    let delta = op_size as u64;

    // The destination is always ES:[RDI] and is NOT segment-overridable.
    let addr_size = address_size(vcpu, ctx);

    // Fast path: REP-prefixed, forward (DF==0), count > 1, with 64-bit addresses.
    // The slow loop defines what the blocks of native code have to leave in all
    // other cases.
    if is_rep
        && !vcpu.user_single_step_enabled()
        && !vcpu.mmu.mem_rec_on()
        && !vcpu.jit_mem_trace_active()
        && addr_size == StringAddressSize::Addr64
        && (vcpu.regs.rflags & flags::bits::DF) == 0
        && vcpu.regs.rcx > 1
    {
        vcpu.run_string_in_registers(&RepeatedString {
            size: op_size,
            addresses: addr_size,
            is_down: false,
            source: StringSource::Accumulator(vcpu.regs.rax),
            destination_base: 0,
        })?;
        // The blocks end in front of an element in a page with code or a
        // device. The slow loop below resumes from the current registers.
    }

    // Slow path: element-by-element, bit-for-bit identical to the original loop.
    // Also serves as the tail/fallback for the fast path (RCX is already 0 when
    // the fast path fully completed, so this loop is a no-op in that case).
    let count = if is_rep {
        rep_count(vcpu.regs.rcx, addr_size)
    } else {
        1
    };
    if is_rep && count == 0 {
        vcpu.regs.rdi = normalize_index(vcpu.regs.rdi, addr_size);
        vcpu.regs.rcx = normalize_count(vcpu.regs.rcx, addr_size);
    }
    for _ in 0..count {
        if is_rep && rep_count(vcpu.regs.rcx, addr_size) == 0 {
            break;
        }
        let dst = vcpu.segment_linear(
            vcpu.get_segment_base(Some(0x26)),
            index(vcpu.regs.rdi, addr_size),
        );
        vcpu.write_mem(dst, vcpu.regs.rax, op_size)?;
        let forward = vcpu.regs.rflags & flags::bits::DF == 0;
        vcpu.regs.rdi = advance_index(vcpu.regs.rdi, delta, forward, addr_size);
        if is_rep {
            vcpu.regs.rcx = dec_count(vcpu.regs.rcx, addr_size);
            if rep_count(vcpu.regs.rcx, addr_size) != 0 {
                vcpu.user_repeat_step_trap()?;
            }
        }
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
