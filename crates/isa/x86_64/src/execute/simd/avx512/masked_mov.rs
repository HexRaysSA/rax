//! EVEX vector moves and element-granular memory reads.

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::execute::simd::vector_memory::widest_elements;
use rax_contracts::VcpuExit;
use rax_core::error::{Error, MemoryAccessKind, Result};

use super::{evex_mask, evex_scaled_disp8_addr, read_reg_bytes, vl_bytes_of, write_vec_vl};

/// Load only active elements. Inactive lanes cannot fault or trigger MMIO.
/// Keep the entire operand local until every selected read has succeeded.
pub(super) fn load_masked_mem_bytes(
    vcpu: &mut X86_64Vcpu,
    addr: u64,
    vl_bytes: usize,
    elem_size: usize,
    mask: u64,
) -> Result<[u8; 64]> {
    vcpu.check_operand_alignment(addr, vl_bytes, MemoryAccessKind::Read)?;
    let mut data = [0u8; 64];
    let (elem_size, mask) = widest_elements(elem_size, mask, vl_bytes);
    for (i, lane) in data[..vl_bytes].chunks_exact_mut(elem_size).enumerate() {
        if mask & (1u64 << i) != 0 {
            let address = vcpu.segment_linear(addr, (i * elem_size) as u64);
            let value = vcpu.read_mem_part(address, elem_size as u8)?.to_le_bytes();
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

    write_selected(vcpu, dest, vl_bytes, elem_size, mask, evex.z, &src_bytes);

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// Write the elements of `source` that `mask` selects to register `dest`. The
/// others keep their value or become zero. `source` is zero above `vl_bytes`.
fn write_selected(
    vcpu: &mut X86_64Vcpu,
    dest: u8,
    vl_bytes: usize,
    elem_size: usize,
    mask: u64,
    zeroing: bool,
    source: &[u8; 64],
) {
    let (elem_size, mask) = widest_elements(elem_size, mask, vl_bytes);
    if mask == u64::MAX {
        write_vec_vl(vcpu, dest, vl_bytes, source);
        return;
    }
    let mut result = if zeroing {
        [0; 64]
    } else {
        read_reg_bytes(vcpu, dest, vl_bytes)
    };
    for start in (0..vl_bytes).step_by(elem_size) {
        if mask >> (start / elem_size) & 1 != 0 {
            let element = start..start + elem_size;
            result[element.clone()].copy_from_slice(&source[element]);
        }
    }
    write_vec_vl(vcpu, dest, vl_bytes, &result);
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
        vcpu.store_elements(addr, elem_size, mask, &src_bytes[..vl_bytes])?;
    } else {
        write_selected(
            vcpu, dest_reg, vl_bytes, elem_size, mask, evex.z, &src_bytes,
        );
    }

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
