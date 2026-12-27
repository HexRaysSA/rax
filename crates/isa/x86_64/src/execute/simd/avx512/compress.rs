//! AVX-512 instructions that pack the elements an opmask selects, and unpack them.

use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};

use super::operands::{
    evex_mask, evex_scaled_disp8_addr, evex_vl_bytes, load_mem_bytes, read_reg_bytes,
    write_reg_bytes,
};
use crate::cpu::{InsnContext, X86_64Vcpu};

/// Execute VCOMPRESSPS/PD or VPCOMPRESSB/W/D/Q.
///
/// The selected elements of the source move to the low elements of the
/// destination. A memory destination only receives the selected elements.
pub fn vcompress_evex(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    elem_size: usize,
    name: &str,
) -> Result<Option<VcpuExit>> {
    let evex = ctx
        .evex
        .ok_or_else(|| Error::Emulator(format!("{} requires EVEX prefix", name)))?;

    if evex.vvvv != 0xF {
        return vcpu.inject_undefined_instruction();
    }

    let modrm_start = ctx.cursor;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let addr = if is_memory {
        evex_scaled_disp8_addr(ctx, modrm_start, addr, elem_size)
    } else {
        addr
    };

    let src = (reg & 0x07) | if evex.r { 0 } else { 8 } | if evex.r_prime { 0 } else { 16 };
    let dest = (rm & 0x07) | if evex.b { 0 } else { 8 } | if evex.x { 0 } else { 16 };

    let vl_bytes = evex_vl_bytes(evex.ll);
    if elem_size == 0 || vl_bytes % elem_size != 0 {
        return Err(Error::Emulator(format!("{} invalid element size", name)));
    }
    let num_elems = vl_bytes / elem_size;
    let mask = evex_mask(vcpu, evex.aaa, num_elems);

    let src_bytes = read_reg_bytes(vcpu, src, vl_bytes);
    let mut out_bytes = [0u8; 64];
    let mut out_count = 0usize;

    for j in 0..num_elems {
        if (mask >> j) & 1 != 0 {
            let src_start = j * elem_size;
            let dst_start = out_count * elem_size;
            out_bytes[dst_start..dst_start + elem_size]
                .copy_from_slice(&src_bytes[src_start..src_start + elem_size]);
            out_count += 1;
        }
    }

    if is_memory {
        if evex.z {
            return vcpu.inject_undefined_instruction();
        }
        // A store of the vector whose opmask selects the first elements.
        let first_elements = ((1u128 << out_count) - 1) as u64;
        vcpu.store_elements(addr, elem_size, first_elements, &out_bytes[..vl_bytes])?;
    } else {
        let compressed_len = out_count * elem_size;
        if !evex.z && compressed_len < vl_bytes {
            let dest_bytes = read_reg_bytes(vcpu, dest, vl_bytes);
            out_bytes[compressed_len..vl_bytes]
                .copy_from_slice(&dest_bytes[compressed_len..vl_bytes]);
        }
        write_reg_bytes(vcpu, dest, vl_bytes, &out_bytes);
    }

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// Execute VEXPANDPS/PD or VPEXPANDB/W/D/Q.
///
/// The low elements of the source move to the selected elements of the
/// destination. The other elements keep their value or, with EVEX.z, become 0.
pub fn vexpand_evex(
    vcpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    elem_size: usize,
    name: &str,
) -> Result<Option<VcpuExit>> {
    let evex = ctx
        .evex
        .ok_or_else(|| Error::Emulator(format!("{} requires EVEX prefix", name)))?;

    if evex.vvvv != 0xF {
        return vcpu.inject_undefined_instruction();
    }

    let modrm_start = ctx.cursor;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let addr = if is_memory {
        evex_scaled_disp8_addr(ctx, modrm_start, addr, elem_size)
    } else {
        addr
    };

    let dest = (reg & 0x07) | if evex.r { 0 } else { 8 } | if evex.r_prime { 0 } else { 16 };
    let src = (rm & 0x07) | if evex.b { 0 } else { 8 } | if evex.x { 0 } else { 16 };

    let vl_bytes = evex_vl_bytes(evex.ll);
    if elem_size == 0 || vl_bytes % elem_size != 0 {
        return Err(Error::Emulator(format!("{} invalid element size", name)));
    }
    let num_elems = vl_bytes / elem_size;
    let mask = evex_mask(vcpu, evex.aaa, num_elems);

    let src_bytes = if is_memory {
        load_mem_bytes(vcpu, addr, elem_size, num_elems)?
    } else {
        read_reg_bytes(vcpu, src, vl_bytes)
    };

    let mut out_bytes = if evex.z {
        [0u8; 64]
    } else {
        read_reg_bytes(vcpu, dest, vl_bytes)
    };

    let mut src_index = 0usize;
    for j in 0..num_elems {
        let dst_start = j * elem_size;
        if (mask >> j) & 1 != 0 {
            let src_start = src_index * elem_size;
            out_bytes[dst_start..dst_start + elem_size]
                .copy_from_slice(&src_bytes[src_start..src_start + elem_size]);
            src_index += 1;
        } else if evex.z {
            out_bytes[dst_start..dst_start + elem_size].fill(0);
        }
    }

    write_reg_bytes(vcpu, dest, vl_bytes, &out_bytes);

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
