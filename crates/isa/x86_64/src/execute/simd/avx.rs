//! AVX (VEX-encoded) SIMD instruction implementations.
//!
//! VEX-encoded move operations for 128-bit (XMM) and 256-bit (YMM) registers.

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};

// =============================================================================
// VEX-encoded Move Operations
// =============================================================================

/// VMOVDQA, VMOVAPS and VMOVAPD load - VEX.66.0F 6F /r, VEX.0F 28 /r and
/// VEX.66.0F 28 /r (aligned)
pub fn vmovdqa_load(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    vex_l: u8,
) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;

    let alignment = if vex_l == 0 { 16 } else { 32 };
    if is_memory && addr & (alignment - 1) != 0 {
        vcpu.inject_exception(13, Some(0))?;
        return Ok(None);
    }
    load_ymm(vcpu, vex_l, reg, rm, is_memory, addr)?;
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// Copy the 128 or 256 bits at `addr` or of register `rm` to register `reg` and
/// clear the bits above. A fault leaves the register as it was.
fn load_ymm(
    vcpu: &mut X86_64Vcpu,
    vex_l: u8,
    reg: u8,
    rm: u8,
    is_memory: bool,
    addr: u64,
) -> Result<()> {
    let mut words = if is_memory {
        vcpu.load_ymm(addr, vex_l)?
    } else {
        vcpu.ymm_words(rm as usize)
    };
    if vex_l == 0 {
        words[2..].fill(0);
    }
    vcpu.set_ymm_words(reg as usize, words);
    Ok(())
}

/// Copy the low 128 or 256 bits of register `reg` to `addr`, or to register
/// `rm`, whose bits above become 0. A fault leaves the memory as it was.
fn store_ymm(
    vcpu: &mut X86_64Vcpu,
    vex_l: u8,
    reg: u8,
    rm: u8,
    is_memory: bool,
    addr: u64,
) -> Result<()> {
    let mut words = vcpu.ymm_words(reg as usize);
    if !is_memory {
        if vex_l == 0 {
            words[2..].fill(0);
        }
        vcpu.set_ymm_words(rm as usize, words);
        return Ok(());
    }
    if vex_l == 0 {
        vcpu.store_words(addr, [words[0], words[1]])
    } else {
        vcpu.store_words(addr, words)
    }
}

/// VMOVDQU, VMOVUPS and VMOVUPD load - VEX.F3.0F 6F /r, VEX.0F 10 /r and
/// VEX.66.0F 10 /r (unaligned)
pub fn vmovdqu_load(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    vex_l: u8,
) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    load_ymm(vcpu, vex_l, reg, rm, is_memory, addr)?;
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// VLDDQU load - VEX.F2.0F F0 /r (unaligned memory load only)
pub fn vlddqu_load(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    vex_l: u8,
    vvvv: u8,
) -> Result<Option<VcpuExit>> {
    if vvvv != 0 {
        return vcpu.inject_undefined_instruction();
    }

    let (reg, _rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    if !is_memory {
        return vcpu.inject_undefined_instruction();
    }

    let words = vcpu.load_ymm(addr, vex_l)?;
    vcpu.set_ymm_words(reg as usize, words);
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// VMOVDQA, VMOVAPS and VMOVAPD store - VEX.66.0F 7F /r, VEX.0F 29 /r and
/// VEX.66.0F 29 /r (aligned)
pub fn vmovdqa_store(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    vex_l: u8,
) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let alignment = if vex_l == 0 { 16 } else { 32 };
    if is_memory && addr & (alignment - 1) != 0 {
        vcpu.inject_exception(13, Some(0))?;
        return Ok(None);
    }
    store_ymm(vcpu, vex_l, reg, rm, is_memory, addr)?;
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// VMOVD/VMOVQ load - VEX.66.0F 6E /r (GPR or m32/m64 -> xmm, zero-extend to
/// 128 bits, clear the upper YMM lane). VEX.W selects D (32-bit) vs Q (64-bit).
pub fn vmovd_load(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    vex_w: u8,
) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let xmm_dst = reg as usize;
    let size: u8 = if vex_w == 1 { 8 } else { 4 };
    let value = if is_memory {
        vcpu.read_mem(addr, size)?
    } else {
        vcpu.get_reg(rm, size)
    };
    vcpu.regs.xmm[xmm_dst][0] = value;
    vcpu.regs.xmm[xmm_dst][1] = 0;
    vcpu.regs.ymm_high[xmm_dst][0] = 0;
    vcpu.regs.ymm_high[xmm_dst][1] = 0;
    vcpu.regs.zmm_high[xmm_dst] = [0; 4];
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// VMOVD/VMOVQ store - VEX.66.0F 7E /r (xmm -> GPR or m32/m64).
pub fn vmovd_store(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    vex_w: u8,
) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let xmm_src = reg as usize;
    let value = vcpu.regs.xmm[xmm_src][0];
    if vex_w == 1 {
        if is_memory {
            vcpu.write_mem(addr, value, 8)?;
        } else {
            vcpu.set_reg(rm, value, 8);
        }
    } else if is_memory {
        vcpu.write_mem(addr, value & 0xFFFF_FFFF, 4)?;
    } else {
        vcpu.set_reg(rm, value & 0xFFFF_FFFF, 4);
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// VMOVQ load - VEX.F3.0F 7E /r (xmm2/m64 -> xmm1, zero-extend 64->128, clear
/// upper YMM lane).
pub fn vmovq_load(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let xmm_dst = reg as usize;
    let value = if is_memory {
        vcpu.read_mem(addr, 8)?
    } else {
        vcpu.regs.xmm[rm as usize][0]
    };
    vcpu.regs.xmm[xmm_dst][0] = value;
    vcpu.regs.xmm[xmm_dst][1] = 0;
    vcpu.regs.ymm_high[xmm_dst][0] = 0;
    vcpu.regs.ymm_high[xmm_dst][1] = 0;
    vcpu.regs.zmm_high[xmm_dst] = [0; 4];
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// VMOVQ store - VEX.66.0F D6 /r (xmm1 -> xmm2/m64; register form zero-extends).
pub fn vmovq_store(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let xmm_src = reg as usize;
    let value = vcpu.regs.xmm[xmm_src][0];
    if is_memory {
        vcpu.write_mem(addr, value, 8)?;
    } else {
        let xmm_dst = rm as usize;
        vcpu.regs.xmm[xmm_dst][0] = value;
        vcpu.regs.xmm[xmm_dst][1] = 0;
        vcpu.regs.ymm_high[xmm_dst][0] = 0;
        vcpu.regs.ymm_high[xmm_dst][1] = 0;
        vcpu.regs.zmm_high[xmm_dst] = [0; 4];
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// VMOVDQU, VMOVUPS and VMOVUPD store - VEX.F3.0F 7F /r, VEX.0F 11 /r and
/// VEX.66.0F 11 /r (unaligned)
pub fn vmovdqu_store(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    vex_l: u8,
) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    store_ymm(vcpu, vex_l, reg, rm, is_memory, addr)?;
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
