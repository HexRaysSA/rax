//! EVEX VCVTPS2PH and rounding to binary16.

use super::{
    evex_mask, evex_reg_vec, evex_rm_vec, evex_scaled_disp8_addr, read_fp_elem, read_reg_bytes,
    vl_bytes_of, write_masked_conversion_result,
};
use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::execute::f16c;
use rax_contracts::VcpuExit;
use rax_core::error::{Error, Result};

/// Round to the nearest binary16 number, ties to even.
pub(super) fn f64_to_f16(value: f64) -> u16 {
    let nearest = value as f32;
    if value.is_nan() || f64::from(nearest) == value {
        return f32_to_f16(nearest);
    }
    // Rounding twice to nearest can pass the middle of two binary16 numbers.
    // The odd one of the two adjacent binary32 numbers never is such a middle,
    // and it is on the same side as `value`.
    let below = if f64::from(nearest).abs() > value.abs() {
        nearest.to_bits() - 1
    } else {
        nearest.to_bits()
    };
    f32_to_f16(f32::from_bits(below | 1))
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let abs = bits & 0x7fff_ffff;
    let exp = (abs >> 23) as i32;
    let mant = abs & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return (sign | 0x7c00) as u16;
        }
        let payload = (mant >> 13).max(1);
        return (sign | 0x7c00 | payload) as u16;
    }

    if abs < 0x3300_0000 {
        return sign as u16;
    }

    if abs < 0x3880_0000 {
        let mant24 = mant | 0x0080_0000;
        let shift = (126 - exp) as u32;
        let round = 1u32 << (shift - 1);
        let half_mant = (mant24 + round - 1 + ((mant24 >> shift) & 1)) >> shift;
        return (sign | half_mant) as u16;
    }

    let mut half = (abs - 0x3800_0000) >> 13;
    let remainder = abs & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && (half & 1) != 0) {
        half += 1;
    }

    if half >= 0x7c00 {
        (sign | 0x7c00) as u16
    } else {
        (sign | half) as u16
    }
}

/// EVEX.66.0F3A.W0 1D /r ib: VCVTPS2PH.
///
/// The immediate selects the rounding mode or leaves it to MXCSR.RC. `{sae}`
/// implies 512 bits and records no status. Faults of selected memory elements
/// precede floating-point exceptions, and both leave the destination alone.
pub fn evex_vcvtps2ph(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let evex = ctx
        .evex
        .ok_or_else(|| Error::Emulator("EVEX VCVTPS2PH requires EVEX prefix".to_string()))?;
    if evex.vvvv != 0xF {
        return vcpu.inject_undefined_instruction();
    }

    let modrm_start = ctx.cursor;
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    if is_memory && (evex.z || evex.broadcast) {
        return vcpu.inject_undefined_instruction();
    }
    let suppress_exceptions = evex.broadcast;
    let source_bytes = if suppress_exceptions {
        64
    } else {
        vl_bytes_of(evex.ll)
    };
    let lanes = source_bytes / 4;
    let addr = if is_memory {
        evex_scaled_disp8_addr(ctx, modrm_start, addr, source_bytes / 2)
    } else {
        addr
    };
    let rounding = f16c::rounding(ctx.consume_u8()?, vcpu.mxcsr);
    let mask = evex_mask(vcpu, evex.aaa, lanes);
    let selected = |lane: &usize| (mask >> lane) & 1 != 0;
    if is_memory {
        for lane in (0..lanes).filter(selected) {
            vcpu.preflight_vector_store(vcpu.segment_linear(addr, lane as u64 * 2), 2)?;
        }
    }

    let source = read_reg_bytes(vcpu, evex_reg_vec(&evex, reg), source_bytes);
    let mxcsr = vcpu.mxcsr;
    let mut halves = [0u8; 64];
    let mut status = 0;
    for lane in (0..lanes).filter(selected) {
        let bits = read_fp_elem(&source, lane, 4) as u32;
        let converted = f16c::narrow(bits, rounding, mxcsr);
        halves[lane * 2..lane * 2 + 2].copy_from_slice(&converted.bits.to_le_bytes());
        status |= converted.status;
    }
    if !suppress_exceptions && vcpu.commit_vex_fp_status(status, mxcsr)? {
        return Ok(None);
    }

    if is_memory {
        for lane in (0..lanes).filter(selected) {
            let half = read_fp_elem(&halves, lane, 2);
            vcpu.write_mem(vcpu.segment_linear(addr, lane as u64 * 2), half, 2)?;
        }
    } else {
        // Results below 128 bits clear the rest of the register.
        let width = (source_bytes / 2).max(16);
        let destination = evex_rm_vec(&evex, rm);
        write_masked_conversion_result(vcpu, &evex, destination, 2, width, lanes, &halves);
    }

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}
