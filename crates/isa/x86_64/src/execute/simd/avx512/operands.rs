//! EVEX vector register, opmask and memory operand access.

use rax_core::error::Result;

use crate::cpu::{EvexPrefix, InsnContext, X86_64Vcpu};

/// Helper to get ZMM register value (all 8 qwords)
pub(super) fn get_zmm(vcpu: &X86_64Vcpu, reg: u8) -> [u64; 8] {
    if reg < 16 {
        // ZMM0-15: composed of xmm[0..2], ymm_high[0..2], zmm_high[0..4]
        let r = reg as usize;
        [
            vcpu.regs.xmm[r][0],
            vcpu.regs.xmm[r][1],
            vcpu.regs.ymm_high[r][0],
            vcpu.regs.ymm_high[r][1],
            vcpu.regs.zmm_high[r][0],
            vcpu.regs.zmm_high[r][1],
            vcpu.regs.zmm_high[r][2],
            vcpu.regs.zmm_high[r][3],
        ]
    } else {
        // ZMM16-31: stored in zmm_ext
        let r = (reg - 16) as usize;
        vcpu.regs.zmm_ext[r]
    }
}

/// Helper to set ZMM register value (all 8 qwords)
pub(super) fn set_zmm(vcpu: &mut X86_64Vcpu, reg: u8, val: [u64; 8]) {
    if reg < 16 {
        let r = reg as usize;
        vcpu.regs.xmm[r][0] = val[0];
        vcpu.regs.xmm[r][1] = val[1];
        vcpu.regs.ymm_high[r][0] = val[2];
        vcpu.regs.ymm_high[r][1] = val[3];
        vcpu.regs.zmm_high[r][0] = val[4];
        vcpu.regs.zmm_high[r][1] = val[5];
        vcpu.regs.zmm_high[r][2] = val[6];
        vcpu.regs.zmm_high[r][3] = val[7];
    } else {
        let r = (reg - 16) as usize;
        vcpu.regs.zmm_ext[r] = val;
    }
}

/// Helper to get XMM register value (2 qwords)
fn get_xmm(vcpu: &X86_64Vcpu, reg: u8) -> [u64; 2] {
    if reg < 16 {
        vcpu.regs.xmm[reg as usize]
    } else {
        let r = (reg - 16) as usize;
        [vcpu.regs.zmm_ext[r][0], vcpu.regs.zmm_ext[r][1]]
    }
}

/// Helper to set XMM register value (2 qwords), zeroing upper bits
pub(super) fn set_xmm_zero_upper(vcpu: &mut X86_64Vcpu, reg: u8, val: [u64; 2]) {
    if reg < 16 {
        let r = reg as usize;
        vcpu.regs.xmm[r] = val;
        vcpu.regs.ymm_high[r] = [0, 0];
        vcpu.regs.zmm_high[r] = [0, 0, 0, 0];
    } else {
        let r = (reg - 16) as usize;
        vcpu.regs.zmm_ext[r] = [val[0], val[1], 0, 0, 0, 0, 0, 0];
    }
}

/// Helper to get YMM register value (4 qwords)
fn get_ymm(vcpu: &X86_64Vcpu, reg: u8) -> [u64; 4] {
    if reg < 16 {
        let r = reg as usize;
        [
            vcpu.regs.xmm[r][0],
            vcpu.regs.xmm[r][1],
            vcpu.regs.ymm_high[r][0],
            vcpu.regs.ymm_high[r][1],
        ]
    } else {
        let r = (reg - 16) as usize;
        [
            vcpu.regs.zmm_ext[r][0],
            vcpu.regs.zmm_ext[r][1],
            vcpu.regs.zmm_ext[r][2],
            vcpu.regs.zmm_ext[r][3],
        ]
    }
}

/// Helper to set YMM register value (4 qwords), zeroing upper bits
pub(super) fn set_ymm_zero_upper(vcpu: &mut X86_64Vcpu, reg: u8, val: [u64; 4]) {
    if reg < 16 {
        let r = reg as usize;
        vcpu.regs.xmm[r][0] = val[0];
        vcpu.regs.xmm[r][1] = val[1];
        vcpu.regs.ymm_high[r][0] = val[2];
        vcpu.regs.ymm_high[r][1] = val[3];
        vcpu.regs.zmm_high[r] = [0, 0, 0, 0];
    } else {
        let r = (reg - 16) as usize;
        vcpu.regs.zmm_ext[r] = [val[0], val[1], val[2], val[3], 0, 0, 0, 0];
    }
}

pub(super) fn evex_vl_bytes(ll: u8) -> usize {
    match ll {
        0 => 16,
        1 => 32,
        2 => 64,
        _ => 16,
    }
}

pub(super) fn evex_mask(vcpu: &X86_64Vcpu, aaa: u8, num_elems: usize) -> u64 {
    let full_mask = if num_elems == 64 {
        u64::MAX
    } else {
        (1u64 << num_elems) - 1
    };
    if aaa == 0 {
        full_mask
    } else {
        vcpu.regs.k[aaa as usize] & full_mask
    }
}

pub(super) fn read_reg_bytes(vcpu: &X86_64Vcpu, reg: u8, vl_bytes: usize) -> [u8; 64] {
    let mut data = [0u8; 64];
    match vl_bytes {
        16 => {
            let vals = get_xmm(vcpu, reg);
            for i in 0..2 {
                let start = i * 8;
                data[start..start + 8].copy_from_slice(&vals[i].to_le_bytes());
            }
        }
        32 => {
            let vals = get_ymm(vcpu, reg);
            for i in 0..4 {
                let start = i * 8;
                data[start..start + 8].copy_from_slice(&vals[i].to_le_bytes());
            }
        }
        64 => {
            let vals = get_zmm(vcpu, reg);
            for i in 0..8 {
                let start = i * 8;
                data[start..start + 8].copy_from_slice(&vals[i].to_le_bytes());
            }
        }
        _ => {}
    }
    data
}

pub(super) fn write_reg_bytes(vcpu: &mut X86_64Vcpu, reg: u8, vl_bytes: usize, data: &[u8; 64]) {
    match vl_bytes {
        16 => {
            let mut vals = [0u64; 2];
            for i in 0..2 {
                let start = i * 8;
                vals[i] = u64::from_le_bytes([
                    data[start],
                    data[start + 1],
                    data[start + 2],
                    data[start + 3],
                    data[start + 4],
                    data[start + 5],
                    data[start + 6],
                    data[start + 7],
                ]);
            }
            set_xmm_zero_upper(vcpu, reg, vals);
        }
        32 => {
            let mut vals = [0u64; 4];
            for i in 0..4 {
                let start = i * 8;
                vals[i] = u64::from_le_bytes([
                    data[start],
                    data[start + 1],
                    data[start + 2],
                    data[start + 3],
                    data[start + 4],
                    data[start + 5],
                    data[start + 6],
                    data[start + 7],
                ]);
            }
            set_ymm_zero_upper(vcpu, reg, vals);
        }
        64 => {
            let mut vals = [0u64; 8];
            for i in 0..8 {
                let start = i * 8;
                vals[i] = u64::from_le_bytes([
                    data[start],
                    data[start + 1],
                    data[start + 2],
                    data[start + 3],
                    data[start + 4],
                    data[start + 5],
                    data[start + 6],
                    data[start + 7],
                ]);
            }
            set_zmm(vcpu, reg, vals);
        }
        _ => {}
    }
}

pub(super) fn load_mem_bytes(
    vcpu: &mut X86_64Vcpu,
    addr: u64,
    elem_size: usize,
    num_elems: usize,
) -> Result<[u8; 64]> {
    let mut data = [0u8; 64];
    for i in 0..num_elems {
        let value = vcpu.read_mem(addr + (i * elem_size) as u64, elem_size as u8)?;
        let start = i * elem_size;
        let bytes = value.to_le_bytes();
        data[start..start + elem_size].copy_from_slice(&bytes[..elem_size]);
    }
    Ok(data)
}

pub(crate) fn evex_scaled_disp8_addr(
    ctx: &InsnContext,
    modrm_start: usize,
    addr: u64,
    scale: usize,
) -> u64 {
    if scale <= 1 || modrm_start >= ctx.bytes_len {
        return addr;
    }

    let modrm = ctx.bytes[modrm_start];
    if modrm >> 6 != 1 {
        return addr;
    }

    let mut disp_idx = modrm_start + 1;
    if modrm & 0x07 == 4 {
        disp_idx += 1;
    }
    if disp_idx >= ctx.bytes_len {
        return addr;
    }

    let disp = ctx.bytes[disp_idx] as i8 as i64;
    let delta = disp.wrapping_mul(scale as i64 - 1);
    (addr as i64).wrapping_add(delta) as u64
}

pub(super) fn store_mem_bytes(
    vcpu: &mut X86_64Vcpu,
    addr: u64,
    elem_size: usize,
    num_elems: usize,
    data: &[u8; 64],
) -> Result<()> {
    for i in 0..num_elems {
        let start = i * elem_size;
        let mut bytes = [0u8; 8];
        bytes[..elem_size].copy_from_slice(&data[start..start + elem_size]);
        let value = u64::from_le_bytes(bytes);
        vcpu.write_mem(addr + (i * elem_size) as u64, value, elem_size as u8)?;
    }
    Ok(())
}

/// Resolve VL in bytes (16/32/64) from EVEX.L'L.
#[inline]
pub(super) fn vl_bytes_of(ll: u8) -> usize {
    match ll {
        0 => 16,
        1 => 32,
        2 => 64,
        _ => 16,
    }
}

/// Write a result byte-buffer back to the destination vector register with the
/// proper VL upper-zeroing semantics (128/256 zero the unused high bits).
#[inline]
pub(super) fn write_vec_vl(vcpu: &mut X86_64Vcpu, dest: u8, vl_bytes: usize, data: &[u8; 64]) {
    write_reg_bytes(vcpu, dest, vl_bytes, data);
}

/// Decode the three vector operands of a typical EVEX `op dest{k}, src1, src2/m`
/// instruction. Returns (dest, src1, src2 reg, is_memory, addr).
#[inline]
pub(super) fn evex_three_op(evex: &EvexPrefix, reg: u8, rm: u8) -> (u8, u8, u8) {
    let dest = (reg & 0x07) | if evex.r { 0 } else { 8 } | if evex.r_prime { 0 } else { 16 };
    let src1 = (evex.vvvv ^ 0xF) | if evex.v_prime { 0 } else { 16 };
    let src2 = (rm & 0x07) | if evex.b { 0 } else { 8 } | if evex.x { 0 } else { 16 };
    (dest, src1, src2)
}
