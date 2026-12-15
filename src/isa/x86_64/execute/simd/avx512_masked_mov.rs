//! EVEX vector moves and element-granular memory reads.

use crate::error::{Error, Result};
use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};
use crate::vm::vcpu::VcpuExit;

use super::avx512::{evex_mask, evex_scaled_disp8_addr, read_reg_bytes, vl_bytes_of, write_vec_vl};

/// Load only active elements. Inactive lanes cannot fault or trigger MMIO.
/// Keep the entire operand local until every selected read has succeeded.
pub(super) fn load_masked_mem_bytes(
    vcpu: &mut X86_64Vcpu,
    addr: u64,
    vl_bytes: usize,
    elem_size: usize,
    mask: u64,
) -> Result<[u8; 64]> {
    let mut data = [0u8; 64];
    for (i, lane) in data[..vl_bytes].chunks_exact_mut(elem_size).enumerate() {
        if mask & (1u64 << i) != 0 {
            let address = addr.wrapping_add((i * elem_size) as u64);
            let value = vcpu.read_mem(address, elem_size as u8)?.to_le_bytes();
            lane.copy_from_slice(&value[..elem_size]);
        }
    }
    Ok(data)
}

/// EVEX masked move (VMOVDQA32/64, VMOVDQU8/16/32/64, VMOVUPS/PD) - load form
/// (reg <- reg/mem). `elem_size` is the masking granularity. `aligned` enforces
/// alignment for the A-forms when the operand is memory.
pub fn evex_mov_masked_load(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    elem_size: usize,
    aligned: bool,
) -> Result<Option<VcpuExit>> {
    let evex = ctx
        .evex
        .ok_or_else(|| Error::Emulator("EVEX masked move requires EVEX prefix".to_string()))?;

    let modrm_start = ctx.cursor;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let dest = (reg & 0x07) | if evex.r { 0 } else { 8 } | if evex.r_prime { 0 } else { 16 };
    let src_reg = (rm & 0x07) | if evex.b { 0 } else { 8 } | if evex.x { 0 } else { 16 };

    let vl_bytes = vl_bytes_of(evex.ll);
    let num_elems = vl_bytes / elem_size;
    let addr = if is_memory {
        evex_scaled_disp8_addr(ctx, modrm_start, addr, vl_bytes)
    } else {
        addr
    };

    if is_memory && aligned && (addr % vl_bytes as u64) != 0 {
        vcpu.inject_exception(13, Some(0))?;
        return Ok(None);
    }

    let mask = evex_mask(vcpu, evex.aaa, num_elems);
    let src_bytes = if is_memory {
        load_masked_mem_bytes(vcpu, addr, vl_bytes, elem_size, mask)?
    } else {
        read_reg_bytes(vcpu, src_reg, vl_bytes)
    };

    let dest_old = read_reg_bytes(vcpu, dest, vl_bytes);

    let mut result = [0u8; 64];
    for i in 0..num_elems {
        let base = i * elem_size;
        if (mask >> i) & 1 != 0 {
            result[base..base + elem_size].copy_from_slice(&src_bytes[base..base + elem_size]);
        } else if evex.z {
            // zeroing
        } else {
            result[base..base + elem_size].copy_from_slice(&dest_old[base..base + elem_size]);
        }
    }

    write_vec_vl(vcpu, dest, vl_bytes, &result);

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// EVEX masked move store form (reg/mem <- reg). For memory destinations only
/// active elements are written; for register destinations merge/zero applies.
pub fn evex_mov_masked_store(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    elem_size: usize,
    aligned: bool,
) -> Result<Option<VcpuExit>> {
    let evex = ctx
        .evex
        .ok_or_else(|| Error::Emulator("EVEX masked move requires EVEX prefix".to_string()))?;

    let modrm_start = ctx.cursor;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let src = (reg & 0x07) | if evex.r { 0 } else { 8 } | if evex.r_prime { 0 } else { 16 };
    let dest_reg = (rm & 0x07) | if evex.b { 0 } else { 8 } | if evex.x { 0 } else { 16 };

    let vl_bytes = vl_bytes_of(evex.ll);
    let num_elems = vl_bytes / elem_size;
    let addr = if is_memory {
        evex_scaled_disp8_addr(ctx, modrm_start, addr, vl_bytes)
    } else {
        addr
    };

    if is_memory && aligned && (addr % vl_bytes as u64) != 0 {
        vcpu.inject_exception(13, Some(0))?;
        return Ok(None);
    }

    let src_bytes = read_reg_bytes(vcpu, src, vl_bytes);
    let mask = evex_mask(vcpu, evex.aaa, num_elems);

    if is_memory {
        // Write only active elements; inactive lanes leave memory unchanged.
        for i in 0..num_elems {
            if (mask >> i) & 1 != 0 {
                let base = i * elem_size;
                let value = if elem_size == 4 {
                    u32::from_le_bytes([
                        src_bytes[base],
                        src_bytes[base + 1],
                        src_bytes[base + 2],
                        src_bytes[base + 3],
                    ]) as u64
                } else if elem_size == 8 {
                    u64::from_le_bytes([
                        src_bytes[base],
                        src_bytes[base + 1],
                        src_bytes[base + 2],
                        src_bytes[base + 3],
                        src_bytes[base + 4],
                        src_bytes[base + 5],
                        src_bytes[base + 6],
                        src_bytes[base + 7],
                    ])
                } else if elem_size == 2 {
                    u16::from_le_bytes([src_bytes[base], src_bytes[base + 1]]) as u64
                } else {
                    src_bytes[base] as u64
                };
                vcpu.write_mem(addr + (i * elem_size) as u64, value, elem_size as u8)?;
            }
        }
    } else {
        let dest_old = read_reg_bytes(vcpu, dest_reg, vl_bytes);
        let mut result = [0u8; 64];
        for i in 0..num_elems {
            let base = i * elem_size;
            if (mask >> i) & 1 != 0 {
                result[base..base + elem_size].copy_from_slice(&src_bytes[base..base + elem_size]);
            } else if evex.z {
                // zeroing
            } else {
                result[base..base + elem_size].copy_from_slice(&dest_old[base..base + elem_size]);
            }
        }
        write_vec_vl(vcpu, dest_reg, vl_bytes, &result);
    }

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
