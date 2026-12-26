//! SSE comparison instructions: CMPPS, CMPPD, CMPSS, CMPSD.

use std::cmp::Ordering;

use rax_contracts::VcpuExit;
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};
use crate::flags;

// =============================================================================
// Helper functions for float comparison predicates
// =============================================================================

/// Whether predicate `pred` holds for the relation of two operands, which is
/// `None` when one of them is a NaN (Intel SDM Vol. 2A, CMPPD, Table 3-8).
/// Bit 2 negates the other predicates, and bit 4 selects only which NaN
/// operands signal.
fn predicate_holds(relation: Option<Ordering>, pred: u8) -> bool {
    use Ordering::{Equal, Greater, Less};
    let holds = match pred & 0xB {
        0x0 => relation == Some(Equal),
        0x1 => relation == Some(Less),
        0x2 => matches!(relation, Some(Less | Equal)),
        0x3 => relation.is_none(),
        0x8 => matches!(relation, None | Some(Equal)),
        // Not greater than or equal, and not greater than
        0x9 => !matches!(relation, Some(Greater | Equal)),
        0xA => relation != Some(Greater),
        _ => false,
    };
    holds != (pred & 4 != 0)
}

/// Float comparison predicate for f32 (bits 4:0 for AVX, 2:0 for SSE)
pub fn cmp_predicate_f32(a: f32, b: f32, pred: u8) -> bool {
    predicate_holds(a.partial_cmp(&b), pred)
}

/// Float comparison predicate for f64
pub fn cmp_predicate_f64(a: f64, b: f64, pred: u8) -> bool {
    predicate_holds(a.partial_cmp(&b), pred)
}

// =============================================================================
// SSE Compare Instructions
// =============================================================================

/// SSE CMPPS/CMPPD/CMPSS/CMPSD (0x0F 0xC2)
pub fn cmpps(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let imm8 = ctx.consume_u8()?;
    let xmm_dst = reg as usize;

    if ctx.rep_prefix == Some(0xF3) {
        // CMPSS - scalar single
        let src = if is_memory {
            f32::from_bits(vcpu.read_mem(addr, 4)? as u32)
        } else {
            f32::from_bits(vcpu.regs.xmm[rm as usize][0] as u32)
        };
        let dst = f32::from_bits(vcpu.regs.xmm[xmm_dst][0] as u32);
        let result = if cmp_predicate_f32(dst, src, imm8) {
            0xFFFFFFFFu32
        } else {
            0u32
        };
        vcpu.regs.xmm[xmm_dst][0] = (vcpu.regs.xmm[xmm_dst][0] & !0xFFFFFFFF) | result as u64;
    } else if ctx.rep_prefix == Some(0xF2) {
        // CMPSD - scalar double
        let src = if is_memory {
            f64::from_bits(vcpu.read_mem(addr, 8)?)
        } else {
            f64::from_bits(vcpu.regs.xmm[rm as usize][0])
        };
        let dst = f64::from_bits(vcpu.regs.xmm[xmm_dst][0]);
        let result = if cmp_predicate_f64(dst, src, imm8) {
            !0u64
        } else {
            0u64
        };
        vcpu.regs.xmm[xmm_dst][0] = result;
    } else if ctx.operand_size_override {
        // CMPPD - packed double
        let (src_lo, src_hi) = if is_memory {
            (vcpu.read_mem(addr, 8)?, vcpu.read_mem(addr + 8, 8)?)
        } else {
            (vcpu.regs.xmm[rm as usize][0], vcpu.regs.xmm[rm as usize][1])
        };
        let r0 = if cmp_predicate_f64(
            f64::from_bits(vcpu.regs.xmm[xmm_dst][0]),
            f64::from_bits(src_lo),
            imm8,
        ) {
            !0u64
        } else {
            0u64
        };
        let r1 = if cmp_predicate_f64(
            f64::from_bits(vcpu.regs.xmm[xmm_dst][1]),
            f64::from_bits(src_hi),
            imm8,
        ) {
            !0u64
        } else {
            0u64
        };
        vcpu.regs.xmm[xmm_dst][0] = r0;
        vcpu.regs.xmm[xmm_dst][1] = r1;
    } else {
        // CMPPS - packed single
        let (src_lo, src_hi) = if is_memory {
            (vcpu.read_mem(addr, 8)?, vcpu.read_mem(addr + 8, 8)?)
        } else {
            (vcpu.regs.xmm[rm as usize][0], vcpu.regs.xmm[rm as usize][1])
        };
        let dst_lo = vcpu.regs.xmm[xmm_dst][0];
        let dst_hi = vcpu.regs.xmm[xmm_dst][1];
        let r0 = if cmp_predicate_f32(
            f32::from_bits(dst_lo as u32),
            f32::from_bits(src_lo as u32),
            imm8,
        ) {
            0xFFFFFFFFu32
        } else {
            0
        };
        let r1 = if cmp_predicate_f32(
            f32::from_bits((dst_lo >> 32) as u32),
            f32::from_bits((src_lo >> 32) as u32),
            imm8,
        ) {
            0xFFFFFFFFu32
        } else {
            0
        };
        let r2 = if cmp_predicate_f32(
            f32::from_bits(dst_hi as u32),
            f32::from_bits(src_hi as u32),
            imm8,
        ) {
            0xFFFFFFFFu32
        } else {
            0
        };
        let r3 = if cmp_predicate_f32(
            f32::from_bits((dst_hi >> 32) as u32),
            f32::from_bits((src_hi >> 32) as u32),
            imm8,
        ) {
            0xFFFFFFFFu32
        } else {
            0
        };
        vcpu.regs.xmm[xmm_dst][0] = r0 as u64 | ((r1 as u64) << 32);
        vcpu.regs.xmm[xmm_dst][1] = r2 as u64 | ((r3 as u64) << 32);
    }
    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

/// UCOMISS/UCOMISD - Unordered Compare Scalar FP and set EFLAGS (0x0F 0x2E)
pub fn ucomiss_ucomisd(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    let (reg, rm, is_memory, addr, _) = vcpu.decode_modrm(ctx)?;
    let xmm_dst = reg as usize;

    let (unordered, greater, less) = if ctx.operand_size_override {
        let a = f64::from_bits(vcpu.regs.xmm[xmm_dst][0]);
        let b = if is_memory {
            f64::from_bits(vcpu.read_mem(addr, 8)?)
        } else {
            f64::from_bits(vcpu.regs.xmm[rm as usize][0])
        };
        (a.is_nan() || b.is_nan(), a > b, a < b)
    } else {
        let a = f32::from_bits(vcpu.regs.xmm[xmm_dst][0] as u32);
        let b = if is_memory {
            f32::from_bits(vcpu.read_mem(addr, 4)? as u32)
        } else {
            f32::from_bits(vcpu.regs.xmm[rm as usize][0] as u32)
        };
        (a.is_nan() || b.is_nan(), a > b, a < b)
    };

    let clear_mask = flags::bits::ZF
        | flags::bits::PF
        | flags::bits::CF
        | flags::bits::OF
        | flags::bits::AF
        | flags::bits::SF;
    // The flags are written directly: discard any pending lazy flags.
    vcpu.clear_lazy_flags();
    vcpu.regs.rflags &= !clear_mask;

    if unordered {
        vcpu.regs.rflags |= flags::bits::ZF | flags::bits::PF | flags::bits::CF;
    } else if greater {
        // ZF=PF=CF=0
    } else if less {
        vcpu.regs.rflags |= flags::bits::CF;
    } else {
        vcpu.regs.rflags |= flags::bits::ZF;
    }

    vcpu.regs.rip += ctx.cursor as u64;
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicates_match_the_table_of_the_manual() {
        // Results for A > B, A < B, A = B and unordered operands, from the
        // most significant bit.
        const RESULTS: [u8; 16] = [
            0b0010, 0b0100, 0b0110, 0b0001, 0b1101, 0b1011, 0b1001, 0b1110, //
            0b0011, 0b0101, 0b0111, 0b0000, 0b1100, 0b1010, 0b1000, 0b1111,
        ];
        for pred in 0..32u8 {
            let expected = RESULTS[usize::from(pred & 15)];
            let operands = [(2.0, 1.0), (1.0, 2.0), (1.0, 1.0), (f64::NAN, 1.0)];
            for (bit, (a, b)) in [8, 4, 2, 1].into_iter().zip(operands) {
                let holds = expected & bit != 0;
                assert_eq!(cmp_predicate_f64(a, b, pred), holds, "{pred:#x} {a} {b}");
                let (a, b) = (a as f32, b as f32);
                assert_eq!(cmp_predicate_f32(a, b, pred), holds, "{pred:#x} {a} {b}");
            }
        }
    }
}
