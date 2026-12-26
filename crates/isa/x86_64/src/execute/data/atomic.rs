//! Atomic instructions: XADD, CMPXCHG.
//!
//! LOCK semantics: these read-modify-write forms may carry a LOCK prefix
//! (0xF0). On a real CPU LOCK guarantees the RMW is atomic w.r.t. other cores;
//! rax is a single-vCPU interpreter, so each instruction runs to completion
//! without interleaving and the RMW is already atomic regardless of LOCK.
//! The only architectural behaviour LOCK adds here is a decode-time legality
//! check (`X86_64Vcpu::enforce_lock_prefix`): a LOCK on a register-destination
//! XADD/CMPXCHG (ModR/M mod == 3) raises #UD before these handlers run, so the
//! register branches below are never reached with a LOCK prefix present.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::execute::system::is_canonical_48;
use crate::flags;

#[inline]
fn alignment_check_enabled(vcpu: &X86_64Vcpu) -> bool {
    const CR0_AM: u64 = 1 << 18;
    vcpu.sregs.cr0 & CR0_AM != 0
        && vcpu.regs.rflags & flags::bits::AC != 0
        && vcpu.sregs.cs.selector & 3 == 3
}

/// Original-VEX and APX-promoted-EVEX
/// `CMPccXADD r32/r64, r32/r64, m32/m64`.
///
/// The emulator's single-vCPU execution model makes the staged read/write one
/// non-interleaved instruction transaction. Both the successful-add and false
/// condition paths perform the architecturally required write. Architectural
/// registers, flags, and RIP commit only after that write succeeds.
pub(crate) fn cmpccxadd(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    add_register: u8,
    condition_code: u8,
) -> Result<Option<VcpuExit>> {
    if !vcpu.sregs.cs.l {
        return vcpu.inject_undefined_instruction();
    }
    let apx = ctx.is_apx();

    let modrm_start = ctx.cursor;
    let modrm = ctx.consume_u8()?;
    if modrm >> 6 == 3 {
        return vcpu.inject_undefined_instruction();
    }
    let cmp_register = ((modrm >> 3) & 7)
        | if apx {
            ctx.evex_dest_reg()
        } else {
            ctx.any_rex_r()
        };
    let (address, extra, stack_segment) =
        vcpu.decode_modrm_addr_with_stack_segment(ctx, modrm_start)?;
    ctx.cursor = modrm_start + 1 + extra;

    let size = ctx.op_size;
    debug_assert!(matches!(size, 4 | 8));
    let canonical_range = address
        .checked_add(u64::from(size - 1))
        .is_some_and(|last| is_canonical_48(address) && is_canonical_48(last));
    if !canonical_range {
        vcpu.inject_exception(if stack_segment { 12 } else { 13 }, Some(0))?;
        return Ok(None);
    }
    if address & u64::from(size - 1) != 0 {
        if apx {
            vcpu.inject_exception(13, Some(0))?;
            return Ok(None);
        }
        if alignment_check_enabled(vcpu) {
            vcpu.inject_exception(17, Some(0))?;
            return Ok(None);
        }
    }

    // Snapshot both register operands before the destination write; either may
    // also participate in effective-address calculation or alias the other.
    let cmp = vcpu.get_reg(cmp_register, size);
    let add = vcpu.get_reg(add_register, size);
    let mask = if size == 4 {
        u64::from(u32::MAX)
    } else {
        u64::MAX
    };
    let cmp = cmp & mask;
    let add = add & mask;
    let base_rflags = vcpu.regs.rflags;
    let mut final_rflags = base_rflags;
    let (old, _) = vcpu
        .mmu
        .atomic_cmpccxadd_mem(address, size, add, &vcpu.sregs, |observed| {
            let obs = observed & mask;
            let mut cand = base_rflags;
            flags::update_flags_sub(&mut cand, obs, cmp, obs.wrapping_sub(cmp) & mask, size);
            final_rflags = cand;
            flags::condition_holds(cand, condition_code)
        })?;

    vcpu.set_reg(cmp_register, old & mask, size);
    vcpu.regs.rflags = final_rflags;
    vcpu.clear_lazy_flags();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// XADD r/m8, r8 (0x0F 0xC0) - Exchange and Add
pub fn xadd_rm8_r8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let has_rex = ctx.has_any_rex();
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let src = vcpu.get_reg8(reg, has_rex) as u8;

    if is_memory {
        let (dst, sum) = if ctx.has_lock {
            let (old, new) = vcpu.mmu.atomic_rmw_mem(
                addr,
                1,
                rax_memory::atomic_ram::RamAtomicOp::Add,
                u64::from(src),
                &vcpu.sregs,
            )?;
            (old as u8, new as u8)
        } else {
            let dst = vcpu.mmu.read_u8(addr, &vcpu.sregs)?;
            let sum = dst.wrapping_add(src);
            vcpu.mmu.write_u8(addr, sum, &vcpu.sregs)?;
            (dst, sum)
        };
        vcpu.set_reg8(reg, dst as u64, has_rex);
        flags::update_flags_add(&mut vcpu.regs.rflags, dst as u64, src as u64, sum as u64, 1);
    } else {
        let dst = vcpu.get_reg8(rm, has_rex) as u8;
        let sum = dst.wrapping_add(src);
        // XADD: TEMP = SRC + DEST; SRC = DEST; DEST = TEMP. When reg == rm refer
        // to the same byte register, writing SRC = old DEST after DEST = sum
        // would clobber the sum back to the old value, so only the DEST = sum
        // write happens (matches hardware: the register ends up 2*old). The
        // AH/AL-style alias (different byte positions of the same GPR) is fine
        // since the two set_reg8 writes touch disjoint byte lanes.
        if reg == rm {
            vcpu.set_reg8(rm, sum as u64, has_rex);
        } else {
            vcpu.set_reg8(rm, sum as u64, has_rex);
            vcpu.set_reg8(reg, dst as u64, has_rex);
        }
        flags::update_flags_add(&mut vcpu.regs.rflags, dst as u64, src as u64, sum as u64, 1);
    }
    vcpu.clear_lazy_flags();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// XADD r/m, r (0x0F 0xC1) - Exchange and Add
pub fn xadd_rm_r(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = ctx.op_size;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let src = vcpu.get_reg(reg, op_size);

    if is_memory {
        let (dst, sum) = if ctx.has_lock {
            vcpu.mmu.atomic_rmw_mem(
                addr,
                op_size,
                rax_memory::atomic_ram::RamAtomicOp::Add,
                src,
                &vcpu.sregs,
            )?
        } else {
            let dst = vcpu.read_mem(addr, op_size)?;
            let sum = dst.wrapping_add(src);
            vcpu.write_mem(addr, sum, op_size)?;
            (dst, sum)
        };
        vcpu.set_reg(reg, dst, op_size);
        flags::update_flags_add(&mut vcpu.regs.rflags, dst, src, sum, op_size);
    } else {
        let dst = vcpu.get_reg(rm, op_size);
        let sum = dst.wrapping_add(src);
        // XADD: TEMP = SRC + DEST; SRC = DEST; DEST = TEMP
        // When reg == rm (same register), both SRC and DEST refer to the same register
        // so the result is just DEST = DEST + SRC = 2 * reg (SRC = DEST is a no-op)
        if reg == rm {
            vcpu.set_reg(rm, sum, op_size);
        } else {
            vcpu.set_reg(rm, sum, op_size);
            vcpu.set_reg(reg, dst, op_size);
        }
        flags::update_flags_add(&mut vcpu.regs.rflags, dst, src, sum, op_size);
    }
    vcpu.clear_lazy_flags();
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// CMPXCHG r/m8, r8 (0x0F 0xB0) - Compare and Exchange
pub fn cmpxchg_rm8_r8(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let has_rex = ctx.has_any_rex();
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let src = vcpu.get_reg8(reg, has_rex) as u8;
    let al = (vcpu.regs.rax & 0xFF) as u8;

    let (dst, matched) = if is_memory && ctx.has_lock {
        let (old, ok) =
            vcpu.mmu
                .atomic_cas_mem(addr, 1, u64::from(al), u64::from(src), &vcpu.sregs)?;
        (old as u8, ok)
    } else if is_memory {
        let dst = vcpu.mmu.read_u8(addr, &vcpu.sregs)?;
        let ok = al == dst;
        // Both comparison outcomes issue a write cycle.
        let new = if ok { src } else { dst };
        vcpu.mmu.write_u8(addr, new, &vcpu.sregs)?;
        (dst, ok)
    } else {
        let dst = vcpu.get_reg8(rm, has_rex) as u8;
        let ok = al == dst;
        if ok {
            vcpu.set_reg8(rm, src as u64, has_rex);
        }
        (dst, ok)
    };

    // Compare AL with destination
    let cmp_result = al.wrapping_sub(dst);
    flags::update_flags_sub(
        &mut vcpu.regs.rflags,
        al as u64,
        dst as u64,
        cmp_result as u64,
        1,
    );
    vcpu.clear_lazy_flags();

    if !matched {
        // ZF is clear, load destination into AL
        vcpu.regs.rax = (vcpu.regs.rax & !0xFF) | (dst as u64);
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// CMPXCHG r/m, r (0x0F 0xB1) - Compare and Exchange
pub fn cmpxchg_rm_r(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let op_size = ctx.op_size;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let src = vcpu.get_reg(reg, op_size);
    let rax = vcpu.get_reg(0, op_size);

    let (dst, matched) = if is_memory && ctx.has_lock {
        vcpu.mmu
            .atomic_cas_mem(addr, op_size, rax, src, &vcpu.sregs)?
    } else if is_memory {
        let dst = vcpu.read_mem(addr, op_size)?;
        let ok = rax == dst;
        // Both comparison outcomes issue a write cycle.
        let new = if ok { src } else { dst };
        vcpu.write_mem(addr, new, op_size)?;
        (dst, ok)
    } else {
        let dst = vcpu.get_reg(rm, op_size);
        let ok = rax == dst;
        if ok {
            vcpu.set_reg(rm, src, op_size);
        }
        (dst, ok)
    };

    // Compare rAX with destination
    let cmp_result = rax.wrapping_sub(dst);
    flags::update_flags_sub(&mut vcpu.regs.rflags, rax, dst, cmp_result, op_size);
    vcpu.clear_lazy_flags();

    if !matched {
        // ZF is clear, load destination into rAX
        vcpu.set_reg(0, dst, op_size);
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
