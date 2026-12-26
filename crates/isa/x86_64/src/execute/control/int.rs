//! Interrupt instructions: INT, INT1/ICEBP, INT3, INTO.

use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};

use super::call::{deliver_return_fault, validate_far_return, validate_far_selector};
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::flags;
use rax_core::width::OpWidth;

fn pop_by_size(vcpu: &mut X86_64Vcpu, size: u8) -> Result<u64> {
    match size {
        2 => Ok(vcpu.pop16()? as u64),
        4 => Ok(vcpu.pop32()? as u64),
        8 => vcpu.pop64(),
        _ => Err(Error::Emulator(format!(
            "invalid IRET stack pop size: {}",
            size
        ))),
    }
}

fn apply_iret_flags(vcpu: &mut X86_64Vcpu, size: u8, value: u64, old_cpl: u16) {
    use flags::bits::{AC, AF, CF, DF, ID, IF, IOPL_MASK, NT, OF, PF, RF, SF, TF, VIF, VIP, ZF};

    let current = vcpu.regs.rflags;
    vcpu.regs.rflags = if vcpu.sregs.efer & (1 << 10) != 0 {
        // Intel SDM Vol. 2A, IRET. Check permissions using the handler's
        // CPL and IOPL, before the saved CS and flags take effect.
        let mut writable = CF | PF | AF | ZF | SF | TF | DF | OF | NT;
        if size != 2 {
            writable |= RF | AC | ID;
        }
        if u64::from(old_cpl) <= (current & IOPL_MASK) >> 12 {
            writable |= IF;
        }
        if old_cpl == 0 {
            writable |= IOPL_MASK;
            if size != 2 {
                writable |= VIF | VIP;
            }
        }
        (current & !writable) | (value & writable) | 2
    } else if size == 2 {
        (current & !0xFFFF) | (value & 0xFFFF) | 2
    } else {
        (value & 0x0025_7FD5) | 2
    };
    // IRET restores RFLAGS wholesale into `regs.rflags`. Any pending lazy-flag op
    // left by the returning handler is now stale and MUST be invalidated, or the
    // resumed code would evaluate conditions from the HANDLER's CF/ZF/... instead
    // of the restored flags. That silently corrupts any flag-dependent loop an
    // interrupt landed in the middle of (e.g. memcpy_orig's `sub;jae`, vsnprintf's
    // digit `dec;jnz`), producing wrong copy lengths / digit counts and, over a
    // boot's worth of timer interrupts, scattered guest-memory corruption.
    vcpu.clear_lazy_flags();
}

/// INT3 (0xCC) - Debug breakpoint interrupt
/// This instruction invokes exception vector 3 (breakpoint exception)
pub fn int3(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // INT3 is a 1-byte instruction - RIP should point AFTER the INT3
    // (it's a trap, not a fault, so RIP points to next instruction)
    let fault_rip = vcpu.regs.rip;
    vcpu.regs.rip += ctx.cursor as u64;
    // Inject #BP exception (vector 3) into the guest via IDT
    if let Err(error) = vcpu.inject_software_interrupt(3, None, fault_rip) {
        vcpu.regs.rip = fault_rip;
        return Err(error);
    }
    Ok(None)
}

/// INT1/ICEBP (0xF1) - Debug exception
/// This one-byte instruction invokes exception vector 1 (#DB).
pub fn icebp(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    vcpu.regs.rip += ctx.cursor as u64;
    vcpu.inject_debug_trap()?;
    Ok(None)
}

/// INT imm8 (0xCD) - Software interrupt
pub fn int_imm8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let vector = ctx.consume_u8()?;
    let fault_rip = vcpu.regs.rip;
    vcpu.regs.rip += ctx.cursor as u64;
    // Real-mode BIOS interception: during a legacy boot (CR0.PE=0 with a boot CD
    // installed) the guest IDT is absent — service the well-known BIOS vectors
    // (INT 10h/13h/15h/16h) natively. Unhandled vectors fall through.
    if vcpu.sregs.cr0 & 1 == 0
        && super::super::super::bios::active(vcpu)
        && super::super::super::bios::service(vcpu, vector)?
    {
        return Ok(None);
    }
    // Inject the software interrupt via IDT
    if let Err(error) = vcpu.inject_software_interrupt(vector, None, fault_rip) {
        vcpu.regs.rip = fault_rip;
        return Err(error);
    }
    Ok(None)
}

/// INTO (0xCE) - Interrupt on Overflow
/// If OF=1, generates INT 4 (overflow exception)
/// If OF=0, does nothing and continues
/// Invalid in 64-bit mode (generates #UD)
pub fn into(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    // Check if we're in 64-bit mode
    let in_long_mode = (vcpu.sregs.efer & 0x400) != 0; // EFER.LMA = bit 10
    let in_64bit_mode = in_long_mode && vcpu.sregs.cs.l;

    if in_64bit_mode {
        // INTO is INVALID in 64-bit mode - inject #UD (vector 6, no error code)
        // instead of aborting the VM. Don't advance RIP: exception delivery
        // sets RIP to the handler, and the fault should point to this instruction.
        vcpu.inject_exception(6, None)?; // #UD = vector 6
        return Ok(None);
    }

    // Check overflow flag (materialize lazy flags first so arithmetic
    // instructions immediately preceding INTO are observed accurately).
    vcpu.materialize_flags();
    if vcpu.regs.rflags & flags::bits::OF != 0 {
        // OF=1: Generate INT 4 (overflow exception)
        let fault_rip = vcpu.regs.rip;
        vcpu.regs.rip += ctx.cursor as u64;
        if let Err(error) = vcpu.inject_software_interrupt(4, None, fault_rip) {
            vcpu.regs.rip = fault_rip;
            return Err(error);
        }
        Ok(None)
    } else {
        // OF=0: No interrupt, continue execution
        vcpu.regs.rip += ctx.cursor as u64;
        Ok(None)
    }
}

/// IRET/IRETD/IRETQ (0xCF) - Interrupt return
pub fn iret(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    use crate::cpu::log_if_transition;

    // Intel SDM 086 Vol. 3A, 7.7.1. IRET unmasks NMI even when the return faults.
    vcpu.nmi_blocked = false;
    let op_size = ctx.op_size;
    let old_cpl = vcpu.sregs.cs.selector & 3;
    let ia32e = vcpu.sregs.efer & (1 << 10) != 0;
    // Intel SDM 086 Vol. 2A, IRET, IA-32e mode. Task returns fault before
    // any stack access, including when executing in compatibility mode.
    if ia32e && vcpu.regs.rflags & flags::bits::NT != 0 {
        vcpu.inject_exception(13, Some(0))?;
        return Ok(None);
    }

    // A 64-bit handler may be returning to either compatibility mode or
    // 64-bit code. Reload CS and SS from the frame before resuming decode.
    let flags = if ia32e && vcpu.sregs.cs.l {
        let width = match op_size {
            2 => OpWidth::W16,
            4 => OpWidth::W32,
            8 => OpWidth::W64,
            _ => {
                return Err(Error::Emulator(format!(
                    "invalid IRET operand size: {op_size}"
                )));
            }
        };
        match vcpu.return_interrupt_long_mode(width) {
            Ok(flags) => flags,
            Err(fault) => return deliver_return_fault(vcpu, fault),
        }
    } else {
        vcpu.with_restartable_stack(|vcpu| {
            let ret_ip = pop_by_size(vcpu, op_size)?;
            let cs = pop_by_size(vcpu, op_size)? as u16;
            validate_far_selector(vcpu, cs)?;
            let flags = pop_by_size(vcpu, op_size)?;
            // The low bits of a segment address in real mode are not a privilege
            // level.
            if vcpu.sregs.cr0 & 1 != 0 {
                validate_far_return(vcpu, cs)?;
                if cs & 3 > old_cpl {
                    let new_rsp = pop_by_size(vcpu, op_size)?;
                    let new_ss = pop_by_size(vcpu, op_size)? as u16;
                    vcpu.set_sreg(2, new_ss);
                    vcpu.regs.rsp = new_rsp;
                }
            }
            vcpu.regs.rip = ret_ip;
            vcpu.set_sreg(1, cs);
            Ok(flags)
        })?
    };

    let if_before = vcpu.regs.rflags & flags::bits::IF != 0;
    apply_iret_flags(vcpu, op_size, flags, old_cpl);
    let if_after = vcpu.regs.rflags & flags::bits::IF != 0;
    log_if_transition(vcpu.regs.rip, if_before, if_after, "IRET");
    vcpu.serialize_instructions();
    Ok(None)
}

/// IRETQ in 64-bit mode with materialized flags. Returns false if the
/// instruction faults. It has then changed no register or segment, and
/// [`iret`] delivers the fault.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) fn try_iretq(vcpu: &mut X86_64Vcpu) -> bool {
    let old_cpl = vcpu.sregs.cs.selector & 3;
    if vcpu.regs.rflags & flags::bits::NT != 0 {
        return false;
    }
    let Ok(flags) = vcpu.return_interrupt_long_mode(OpWidth::W64) else {
        return false;
    };
    vcpu.nmi_blocked = false;
    apply_iret_flags(vcpu, OpWidth::W64.bytes() as u8, flags, old_cpl);
    vcpu.serialize_instructions();
    true
}
