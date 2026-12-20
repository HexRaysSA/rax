//! ARM VFP (Vector Floating Point) and NEON SIMD support.
//!
//! This module provides floating-point execution support for ARM processors,
//! including:
//! - VFPv2/VFPv3/VFPv4 scalar floating-point operations
//! - Basic NEON SIMD operations
//! - Floating-point state management (FPSCR, registers)
//!
//! # Register Organization
//!
//! VFP/NEON registers are aliased:
//! - S0-S31: 32-bit single-precision registers
//! - D0-D31: 64-bit double-precision registers (D0 = {S1, S0}, D1 = {S3, S2}, etc.)
//! - Q0-Q15: 128-bit quadword registers (Q0 = {D1, D0}, Q1 = {D3, D2}, etc.)
//!
//! # FPSCR (Floating-Point Status and Control Register)
//!
//! - Bits 31-28: N, Z, C, V condition flags
//! - Bit 27: QC (cumulative saturation)
//! - Bit 26: AHP (alternative half-precision format for conversions)
//! - Bit 25: DN (default NaN)
//! - Bit 24: FZ (flush-to-zero mode)
//! - Bits 23-22: Rounding mode
//! - Bits 21-20: Stride; bits 18-16: Len (deprecated short-vector controls)
//! - Bit 19: FZ16 (half-precision flushing, where implemented)
//! - Bit 15: IDE; bits 12-8: IXE, UFE, OFE, DZE, IOE (exception enables)
//! - Bit 7: IDC; bits 4-0: IXC, UFC, OFC, DZC, IOC (cumulative status)

pub use rax_isa_arm::aarch32::vfp::{Fpscr, RoundingMode, VfpState};

/// VFP data type for operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfpDataType {
    /// 32-bit single precision.
    F32,
    /// 64-bit double precision.
    F64,
}

// =============================================================================
// VFP Execution Helpers
// =============================================================================

mod arithmetic;
mod half;
mod half_conversion;
mod half_integer;
pub use arithmetic::*;
pub use half_conversion::*;
pub use half_integer::*;
mod fused;
mod fused_long;
pub use fused::*;
pub use fused_long::*;
mod selection;
pub use selection::*;
mod reciprocal;
pub use reciprocal::*;
mod rounding;
pub use rounding::{vrint_f32, vrint_f64};
mod integer;
pub use integer::*;
mod precision;
pub use precision::{vcvt_f32_f64, vcvt_f64_f32, vcvt_f64_f32_with_fpscr};

mod nonfused;
pub use nonfused::*;

/// Compare half-precision values, updating FPSCR flags.
pub fn vcmp_f16_bits(a: u16, b: u16, fpscr: &mut Fpscr) {
    vcmp_f16_bits_with_exception(a, b, false, fpscr);
}

/// Compare half-precision values, optionally signaling invalid operation for any NaN.
pub fn vcmp_f16_bits_with_exception(a: u16, b: u16, signal_all_nans: bool, fpscr: &mut Fpscr) {
    half::compare(a, b, signal_all_nans, fpscr);
}

/// Compare single-precision value with zero.
pub fn vcmpz_f32(a: f32, fpscr: &mut Fpscr) {
    vcmp_f32(a, 0.0, fpscr);
}

/// Compare double-precision value with zero.
pub fn vcmpz_f64(a: f64, fpscr: &mut Fpscr) {
    vcmp_f64(a, 0.0, fpscr);
}

fn is_snan_f32(value: f32) -> bool {
    let bits = value.to_bits();
    (bits & 0x7F80_0000) == 0x7F80_0000 && (bits & 0x007F_FFFF) != 0 && (bits & 0x0040_0000) == 0
}

fn is_snan_f64(value: f64) -> bool {
    let bits = value.to_bits();
    (bits & 0x7FF0_0000_0000_0000) == 0x7FF0_0000_0000_0000
        && (bits & 0x000F_FFFF_FFFF_FFFF) != 0
        && (bits & 0x0008_0000_0000_0000) == 0
}

/// Round half-precision bits to an integral half-precision floating-point value.
pub fn vrint_f16_bits(bits: u16, mode: RoundingMode, exact: bool, fpscr: &mut Fpscr) -> u16 {
    half::round_integral(bits, mode, exact, fpscr)
}

/// Expand an 8-bit VFP immediate to a single-precision bit pattern.
pub fn vfp_expand_imm_f32(imm8: u8) -> u32 {
    let imm8 = imm8 as u32;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    let exp = ((!b6 & 1) << 7) | ((if b6 != 0 { 0b11111 } else { 0 }) << 2) | ((imm8 >> 4) & 0x3);
    let mant = (imm8 & 0xF) << 19;
    (sign << 31) | (exp << 23) | mant
}

/// Expand an 8-bit VFP immediate to a half-precision bit pattern.
pub fn vfp_expand_imm_f16(imm8: u8) -> u16 {
    let imm8 = imm8 as u16;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    let exp = ((!b6 & 1) << 4) | ((if b6 != 0 { 0b11 } else { 0 }) << 2) | ((imm8 >> 4) & 0x3);
    let mant = (imm8 & 0xF) << 6;
    (sign << 15) | (exp << 10) | mant
}

/// Expand an 8-bit VFP immediate to a double-precision bit pattern.
pub fn vfp_expand_imm_f64(imm8: u8) -> u64 {
    let imm8 = imm8 as u64;
    let sign = (imm8 >> 7) & 1;
    let b6 = (imm8 >> 6) & 1;
    let exp = ((!b6 & 1) << 10) | ((if b6 != 0 { 0xFF } else { 0 }) << 2) | ((imm8 >> 4) & 0x3);
    let mant = (imm8 & 0xF) << 48;
    (sign << 63) | (exp << 52) | mant
}

/// Update FPSCR exception flags after a single-precision operation.
fn update_fpscr_after_op(result: f32, fpscr: &mut Fpscr) {
    if result.is_nan() {
        fpscr.set_ioc(true);
    }
    if result.is_infinite() {
        fpscr.set_ofc(true);
    }
    // Note: Proper underflow/inexact detection requires more sophisticated
    // tracking than Rust's f32/f64 types provide. This is a simplified version.
}

/// Update FPSCR exception flags after a double-precision operation.
fn update_fpscr_after_op_f64(result: f64, fpscr: &mut Fpscr) {
    if result.is_nan() {
        fpscr.set_ioc(true);
    }
    if result.is_infinite() {
        fpscr.set_ofc(true);
    }
}

// =============================================================================
// NEON SIMD Operations
// =============================================================================

/// NEON vector element size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeonSize {
    /// 8-bit elements.
    B8,
    /// 16-bit elements.
    H16,
    /// 32-bit elements.
    S32,
    /// 64-bit elements.
    D64,
}

impl NeonSize {
    /// Number of elements in a 64-bit register.
    pub fn elements_per_d(&self) -> usize {
        match self {
            NeonSize::B8 => 8,
            NeonSize::H16 => 4,
            NeonSize::S32 => 2,
            NeonSize::D64 => 1,
        }
    }

    /// Size in bits.
    pub fn bits(&self) -> u32 {
        match self {
            NeonSize::B8 => 8,
            NeonSize::H16 => 16,
            NeonSize::S32 => 32,
            NeonSize::D64 => 64,
        }
    }
}

/// NEON integer add (element-wise).
pub fn vadd_i(a: u64, b: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let mut result = 0u64;
            for i in 0..8 {
                let va = ((a >> (i * 8)) & 0xFF) as u8;
                let vb = ((b >> (i * 8)) & 0xFF) as u8;
                result |= (va.wrapping_add(vb) as u64) << (i * 8);
            }
            result
        }
        NeonSize::H16 => {
            let mut result = 0u64;
            for i in 0..4 {
                let va = ((a >> (i * 16)) & 0xFFFF) as u16;
                let vb = ((b >> (i * 16)) & 0xFFFF) as u16;
                result |= (va.wrapping_add(vb) as u64) << (i * 16);
            }
            result
        }
        NeonSize::S32 => {
            let mut result = 0u64;
            for i in 0..2 {
                let va = ((a >> (i * 32)) & 0xFFFF_FFFF) as u32;
                let vb = ((b >> (i * 32)) & 0xFFFF_FFFF) as u32;
                result |= (va.wrapping_add(vb) as u64) << (i * 32);
            }
            result
        }
        NeonSize::D64 => a.wrapping_add(b),
    }
}

/// NEON integer subtract (element-wise).
pub fn vsub_i(a: u64, b: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let mut result = 0u64;
            for i in 0..8 {
                let va = ((a >> (i * 8)) & 0xFF) as u8;
                let vb = ((b >> (i * 8)) & 0xFF) as u8;
                result |= (va.wrapping_sub(vb) as u64) << (i * 8);
            }
            result
        }
        NeonSize::H16 => {
            let mut result = 0u64;
            for i in 0..4 {
                let va = ((a >> (i * 16)) & 0xFFFF) as u16;
                let vb = ((b >> (i * 16)) & 0xFFFF) as u16;
                result |= (va.wrapping_sub(vb) as u64) << (i * 16);
            }
            result
        }
        NeonSize::S32 => {
            let mut result = 0u64;
            for i in 0..2 {
                let va = ((a >> (i * 32)) & 0xFFFF_FFFF) as u32;
                let vb = ((b >> (i * 32)) & 0xFFFF_FFFF) as u32;
                result |= (va.wrapping_sub(vb) as u64) << (i * 32);
            }
            result
        }
        NeonSize::D64 => a.wrapping_sub(b),
    }
}

/// NEON bitwise AND.
pub fn vand(a: u64, b: u64) -> u64 {
    a & b
}

/// NEON bitwise OR.
pub fn vorr(a: u64, b: u64) -> u64 {
    a | b
}

/// NEON bitwise XOR.
pub fn veor(a: u64, b: u64) -> u64 {
    a ^ b
}

/// NEON bitwise AND NOT (BIC).
pub fn vbic(a: u64, b: u64) -> u64 {
    a & !b
}

/// NEON bitwise OR NOT (ORN).
pub fn vorn(a: u64, b: u64) -> u64 {
    a | !b
}

/// NEON bitwise NOT (MVN).
pub fn vmvn(a: u64) -> u64 {
    !a
}

fn count_leading_sign_bits(value: u64, bits: u32) -> u64 {
    let sign_bit = 1u64 << (bits - 1);
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let value = value & mask;
    let inverted = if (value & sign_bit) == 0 {
        value
    } else {
        (!value) & mask
    };
    if inverted == 0 {
        return (bits - 1) as u64;
    }
    let leading = if bits == 64 {
        inverted.leading_zeros()
    } else {
        (inverted << (64 - bits)).leading_zeros()
    };
    leading.saturating_sub(1) as u64
}

/// NEON count leading sign bits (element-wise).
pub fn vcls_i(a: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let mut result = 0u64;
            for i in 0..8 {
                let value = (a >> (i * 8)) & 0xFF;
                result |= count_leading_sign_bits(value, 8) << (i * 8);
            }
            result
        }
        NeonSize::H16 => {
            let mut result = 0u64;
            for i in 0..4 {
                let value = (a >> (i * 16)) & 0xFFFF;
                result |= count_leading_sign_bits(value, 16) << (i * 16);
            }
            result
        }
        NeonSize::S32 => {
            let mut result = 0u64;
            for i in 0..2 {
                let value = (a >> (i * 32)) & 0xFFFF_FFFF;
                result |= count_leading_sign_bits(value, 32) << (i * 32);
            }
            result
        }
        NeonSize::D64 => count_leading_sign_bits(a, 64),
    }
}

/// NEON count leading zeros (element-wise).
pub fn vclz_i(a: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let mut result = 0u64;
            for i in 0..8 {
                let value = ((a >> (i * 8)) & 0xFF) as u8;
                result |= (value.leading_zeros() as u64) << (i * 8);
            }
            result
        }
        NeonSize::H16 => {
            let mut result = 0u64;
            for i in 0..4 {
                let value = ((a >> (i * 16)) & 0xFFFF) as u16;
                result |= (value.leading_zeros() as u64) << (i * 16);
            }
            result
        }
        NeonSize::S32 => {
            let mut result = 0u64;
            for i in 0..2 {
                let value = ((a >> (i * 32)) & 0xFFFF_FFFF) as u32;
                result |= (value.leading_zeros() as u64) << (i * 32);
            }
            result
        }
        NeonSize::D64 => a.leading_zeros() as u64,
    }
}

/// NEON population count (8-bit element-wise).
pub fn vcnt_i8(a: u64) -> u64 {
    let mut result = 0u64;
    for i in 0..8 {
        let value = ((a >> (i * 8)) & 0xFF) as u8;
        result |= (value.count_ones() as u64) << (i * 8);
    }
    result
}

/// NEON reverse elements within 16/32/64-bit containers.
pub fn vrev(a: u64, size: NeonSize, container_bits: u32) -> u64 {
    let esize = size.bits();
    debug_assert!(container_bits == 16 || container_bits == 32 || container_bits == 64);
    debug_assert!(container_bits % esize == 0);

    let elements_per_container = container_bits / esize;
    let containers = 64 / container_bits;
    let element_mask = if esize == 64 {
        u64::MAX
    } else {
        (1u64 << esize) - 1
    };
    let mut result = 0u64;

    for container in 0..containers {
        let base = container * elements_per_container;
        for element in 0..elements_per_container {
            let src_index = base + element;
            let dst_index = base + (elements_per_container - 1 - element);
            let value = (a >> (src_index * esize)) & element_mask;
            result |= value << (dst_index * esize);
        }
    }

    result
}

/// NEON duplicate scalar to all elements.
pub fn vdup(scalar: u64, size: NeonSize) -> u64 {
    match size {
        NeonSize::B8 => {
            let val = scalar as u8;
            u64::from_ne_bytes([val; 8])
        }
        NeonSize::H16 => {
            let val = scalar as u16;
            let bytes = val.to_ne_bytes();
            let mut result = [0u8; 8];
            for i in 0..4 {
                result[i * 2] = bytes[0];
                result[i * 2 + 1] = bytes[1];
            }
            u64::from_ne_bytes(result)
        }
        NeonSize::S32 => {
            let val = scalar as u32;
            ((val as u64) << 32) | (val as u64)
        }
        NeonSize::D64 => scalar,
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vfp_state_s_registers() {
        let mut vfp = VfpState::new();

        // Write to S0 (low half of D0)
        vfp.write_s(0, 1.5);
        assert_eq!(vfp.read_s(0), 1.5);

        // Write to S1 (high half of D0)
        vfp.write_s(1, 2.5);
        assert_eq!(vfp.read_s(1), 2.5);

        // S0 should be unchanged
        assert_eq!(vfp.read_s(0), 1.5);
    }

    #[test]
    fn test_vfp_state_d_registers() {
        let mut vfp = VfpState::new();

        vfp.write_d(0, std::f64::consts::PI);
        assert_eq!(vfp.read_d(0), std::f64::consts::PI);

        vfp.write_d(15, -std::f64::consts::E);
        assert_eq!(vfp.read_d(15), -std::f64::consts::E);
    }

    #[test]
    fn test_vfp_state_q_registers() {
        let mut vfp = VfpState::new();

        vfp.write_q(0, 0x1234_5678_9ABC_DEF0, 0xFEDC_BA98_7654_3210);
        let (low, high) = vfp.read_q(0);
        assert_eq!(low, 0x1234_5678_9ABC_DEF0);
        assert_eq!(high, 0xFEDC_BA98_7654_3210);
    }

    #[test]
    fn test_fpscr_flags() {
        let mut fpscr = Fpscr::default();

        fpscr.set_nzcv(true, false, true, false);
        assert!(fpscr.n());
        assert!(!fpscr.z());
        assert!(fpscr.c());
        assert!(!fpscr.v());

        fpscr.set_nzcv(false, true, false, true);
        assert!(!fpscr.n());
        assert!(fpscr.z());
        assert!(!fpscr.c());
        assert!(fpscr.v());
    }

    #[test]
    fn test_fpscr_rounding_mode() {
        let mut fpscr = Fpscr::default();

        fpscr.set_rmode(RoundingMode::RoundZero);
        assert_eq!(fpscr.rmode(), RoundingMode::RoundZero);

        fpscr.set_rmode(RoundingMode::RoundPlusInf);
        assert_eq!(fpscr.rmode(), RoundingMode::RoundPlusInf);
    }

    #[test]
    fn test_vadd_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vadd_f32(1.0, 2.0, &mut fpscr), 3.0);
        assert_eq!(vadd_f32(-1.5, 2.5, &mut fpscr), 1.0);
    }

    #[test]
    fn test_vsub_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vsub_f32(5.0, 3.0, &mut fpscr), 2.0);
        assert_eq!(vsub_f32(1.0, 2.0, &mut fpscr), -1.0);
    }

    #[test]
    fn test_vmul_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vmul_f32(3.0, 4.0, &mut fpscr), 12.0);
        assert_eq!(vmul_f32(-2.0, 3.0, &mut fpscr), -6.0);
    }

    #[test]
    fn test_vdiv_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vdiv_f32(10.0, 2.0, &mut fpscr), 5.0);
        assert!(!fpscr.dzc());

        // Division by zero
        let _ = vdiv_f32(1.0, 0.0, &mut fpscr);
        assert!(fpscr.dzc());
    }

    #[test]
    fn test_vcmp_f32() {
        let mut fpscr = Fpscr::default();

        // Equal
        vcmp_f32(1.0, 1.0, &mut fpscr);
        assert!(fpscr.z());
        assert!(fpscr.c());
        assert!(!fpscr.n());
        assert!(!fpscr.v());

        // Less than
        vcmp_f32(1.0, 2.0, &mut fpscr);
        assert!(!fpscr.z());
        assert!(!fpscr.c());
        assert!(fpscr.n());
        assert!(!fpscr.v());

        // Greater than
        vcmp_f32(3.0, 2.0, &mut fpscr);
        assert!(!fpscr.z());
        assert!(fpscr.c());
        assert!(!fpscr.n());
        assert!(!fpscr.v());

        // NaN
        vcmp_f32(f32::NAN, 1.0, &mut fpscr);
        assert!(!fpscr.z());
        assert!(fpscr.c());
        assert!(!fpscr.n());
        assert!(fpscr.v());
    }

    #[test]
    fn test_vcvt_f32_s32() {
        assert_eq!(vcvt_f32_s32(42), 42.0);
        assert_eq!(vcvt_f32_s32(-100), -100.0);
    }

    #[test]
    fn test_vcvt_s32_f32() {
        let mut fpscr = Fpscr::default();
        assert_eq!(vcvt_s32_f32(42.7, &mut fpscr), 42);
        assert_eq!(vcvt_s32_f32(-3.9, &mut fpscr), -3);
    }

    #[test]
    fn test_neon_vadd_i() {
        // 8-bit elements
        let a = 0x0102030405060708u64;
        let b = 0x0101010101010101u64;
        let result = vadd_i(a, b, NeonSize::B8);
        assert_eq!(result, 0x0203040506070809u64);

        // 32-bit elements
        let a = 0x0000000100000002u64;
        let b = 0x0000000300000004u64;
        let result = vadd_i(a, b, NeonSize::S32);
        assert_eq!(result, 0x0000000400000006u64);
    }

    #[test]
    fn test_neon_bitwise() {
        let a = 0xFFFF_0000_FFFF_0000u64;
        let b = 0xFF00_FF00_FF00_FF00u64;

        assert_eq!(vand(a, b), 0xFF00_0000_FF00_0000u64);
        assert_eq!(vorr(a, b), 0xFFFF_FF00_FFFF_FF00u64);
        assert_eq!(veor(a, b), 0x00FF_FF00_00FF_FF00u64);
        assert_eq!(vbic(a, b), 0x00FF_0000_00FF_0000u64);
    }

    #[test]
    fn test_vdup() {
        // Duplicate byte
        let result = vdup(0x42, NeonSize::B8);
        assert_eq!(result, 0x4242_4242_4242_4242u64);

        // Duplicate halfword
        let result = vdup(0x1234, NeonSize::H16);
        assert_eq!(result, 0x1234_1234_1234_1234u64);

        // Duplicate word
        let result = vdup(0xDEAD_BEEF, NeonSize::S32);
        assert_eq!(result, 0xDEAD_BEEF_DEAD_BEEFu64);
    }
}
