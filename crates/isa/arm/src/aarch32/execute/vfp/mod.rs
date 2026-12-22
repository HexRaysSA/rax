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

mod arithmetic;
mod fused;
mod fused_long;
mod half;
mod half_conversion;
mod half_integer;
mod integer;
mod neon;
mod nonfused;
mod precision;
mod reciprocal;
mod rounding;
mod selection;

#[cfg(test)]
mod tests;

pub use arithmetic::*;
pub use fused::*;
pub use fused_long::*;
pub use half_conversion::*;
pub use half_integer::*;
pub use integer::*;
pub use neon::*;
pub use nonfused::*;
pub use precision::{vcvt_f32_f64, vcvt_f64_f32, vcvt_f64_f32_with_fpscr};
pub use rax_model_arm::common::vfp::{Fpscr, RoundingMode, SHORT_VECTOR_CONTROL_MASK, VfpState};
pub use reciprocal::*;
pub use rounding::{vrint_f32, vrint_f64};
pub use selection::*;

/// VFP data type for operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfpDataType {
    /// 32-bit single precision.
    F32,
    /// 64-bit double precision.
    F64,
}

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
