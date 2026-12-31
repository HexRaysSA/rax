//! Instruction dispatch modules for the x86_64 CPU emulator.
//!
//! This module contains the opcode dispatch logic, split by encoding:
//! - `legacy`: Single-byte opcode dispatch
//! - `twobyte`: Two-byte (0x0F-prefixed) opcode dispatch
//! - `vex`: VEX-encoded (AVX) instruction dispatch
//! - `evex`: EVEX-encoded (AVX-512) instruction dispatch
//! - `resolver`: maps a decoded opcode to a fn-pointer handler for the
//!   decode-cache fast path

mod evex;
mod legacy;
mod resolver;
mod twobyte;
mod vex;
mod xop;

pub(crate) use twobyte::{StateTransfer, group_15_memory_is_reserved};

/// Length in bytes of the immediate that follows the ModR/M operand of a
/// legacy, VEX, or EVEX opcode in map 1 (0F), 2 (0F38), 3 (0F3A), 5, or 6.
///
/// A RIP-relative operand is relative to the end of the whole instruction
/// (Intel SDM Vol. 2A section 2.2.1.6), so the ModR/M decoder must know how
/// many immediate bytes trail the displacement. The opcode maps (Intel SDM
/// Vol. 2D appendix A.3) place an `Ib` operand on every 0F3A opcode and, in
/// the 0F map, only on 70-73 (`PSHUF*` and shift groups 12-14), C2 (`CMP*`),
/// C4 (`PINSRW`), C5 (`PEXTRW`), and C6 (`SHUFP*`); no 0F38 opcode has one,
/// nor do the AVX512-FP16 maps 5 and 6, whose immediate forms are in 0F3A.
/// The legacy-only SHLD/SHRD (A4, AC) and group 8 (BA) forms set their
/// offsets in their handlers. APX map 4 sizes its immediates per instruction.
fn immediate_len(map: u8, opcode: u8) -> usize {
    match map {
        0x1 => usize::from(matches!(opcode, 0x70..=0x73 | 0xC2 | 0xC4..=0xC6)),
        0x3 => 1,
        _ => 0,
    }
}

/// Result of an arithmetic instruction that computes `result` from `a` and `b`.
///
/// Intel SDM Vol. 1, Table 4-7: the first NaN operand is returned quiet, and an
/// invalid operation without a NaN operand returns the QNaN floating-point
/// indefinite, which has its sign bit set. Hosts of other architectures choose
/// and sign NaNs differently.
#[inline(always)]
fn x86_nan_f32(a: f32, b: f32, result: f32) -> f32 {
    if !result.is_nan() {
        return result;
    }
    match [a, b].into_iter().find(|operand| operand.is_nan()) {
        Some(nan) => f32::from_bits(nan.to_bits() | 0x0040_0000),
        None => f32::from_bits(0xFFC0_0000),
    }
}

/// The `f64` counterpart of [`x86_nan_f32`].
#[inline(always)]
fn x86_nan_f64(a: f64, b: f64, result: f64) -> f64 {
    if !result.is_nan() {
        return result;
    }
    match [a, b].into_iter().find(|operand| operand.is_nan()) {
        Some(nan) => f64::from_bits(nan.to_bits() | 0x0008_0000_0000_0000),
        None => f64::from_bits(0xFFF8_0000_0000_0000),
    }
}

#[inline(always)]
fn x86_mul_f32_bits(lhs: u32, rhs: u32) -> u32 {
    let [lhs, rhs] = [lhs, rhs].map(f32::from_bits);
    x86_nan_f32(lhs, rhs, lhs * rhs).to_bits()
}

#[inline(always)]
fn x86_mul_f64_bits(lhs: u64, rhs: u64) -> u64 {
    let [lhs, rhs] = [lhs, rhs].map(f64::from_bits);
    x86_nan_f64(lhs, rhs, lhs * rhs).to_bits()
}

#[inline(always)]
fn x86_add_f32_bits(lhs: u32, rhs: u32) -> u32 {
    let [lhs, rhs] = [lhs, rhs].map(f32::from_bits);
    x86_nan_f32(lhs, rhs, lhs + rhs).to_bits()
}

#[inline(always)]
fn x86_add_f64_bits(lhs: u64, rhs: u64) -> u64 {
    let [lhs, rhs] = [lhs, rhs].map(f64::from_bits);
    x86_nan_f64(lhs, rhs, lhs + rhs).to_bits()
}

#[inline(always)]
fn x86_sub_f32_bits(lhs: u32, rhs: u32) -> u32 {
    let [lhs, rhs] = [lhs, rhs].map(f32::from_bits);
    x86_nan_f32(lhs, rhs, lhs - rhs).to_bits()
}

#[inline(always)]
fn x86_sub_f64_bits(lhs: u64, rhs: u64) -> u64 {
    let [lhs, rhs] = [lhs, rhs].map(f64::from_bits);
    x86_nan_f64(lhs, rhs, lhs - rhs).to_bits()
}

#[inline(always)]
fn x86_dpps_lane_result_bits(lhs: [u32; 4], rhs: [u32; 4], in_mask: u8, lane: usize) -> u32 {
    let p0 = if in_mask & 0x01 != 0 {
        x86_mul_f32_bits(lhs[0], rhs[0])
    } else {
        0
    };
    let p1 = if in_mask & 0x02 != 0 {
        x86_mul_f32_bits(lhs[1], rhs[1])
    } else {
        0
    };
    let p2 = if in_mask & 0x04 != 0 {
        x86_mul_f32_bits(lhs[2], rhs[2])
    } else {
        0
    };
    let p3 = if in_mask & 0x08 != 0 {
        x86_mul_f32_bits(lhs[3], rhs[3])
    } else {
        0
    };
    let low_pair = x86_add_f32_bits(p0, p1);
    let high_pair = x86_add_f32_bits(p2, p3);
    if lane < 2 {
        x86_add_f32_bits(low_pair, high_pair)
    } else {
        x86_add_f32_bits(high_pair, low_pair)
    }
}

#[inline(always)]
fn x86_dppd_lane_result_bits(lhs: [u64; 2], rhs: [u64; 2], in_mask: u8, lane: usize) -> u64 {
    let p0 = if in_mask & 0x01 != 0 {
        x86_mul_f64_bits(lhs[0], rhs[0])
    } else {
        0
    };
    let p1 = if in_mask & 0x02 != 0 {
        x86_mul_f64_bits(lhs[1], rhs[1])
    } else {
        0
    };
    if lane == 0 {
        x86_add_f64_bits(p0, p1)
    } else {
        x86_add_f64_bits(p1, p0)
    }
}
