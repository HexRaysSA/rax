//! Arm integer/fixed conversion and shared FPToFixed rounding intermediates.
//! Scale integer significands exactly; guest FPSCR never changes host FP state.
use super::{FpRoundMode, SmirInterpreter, X86_SIMD_F32, X86_SIMD_F64};

impl SmirInterpreter {
    pub fn arm_eval_fp_to_integer(
        raw: u64,
        double: bool,
        signed: bool,
        fractional_bits: u32,
        mode: FpRoundMode,
        control: u32,
    ) -> (u32, u32) {
        let (result, status) =
            Self::arm_eval_fp_to_fixed(raw, double, signed, 32, fractional_bits, mode, control);
        (result as u32, status)
    }

    pub fn arm_eval_half_to_integer(
        raw: u16,
        signed: bool,
        integer_bits: u32,
        mode: FpRoundMode,
        control: u32,
    ) -> (u32, u32) {
        debug_assert!(matches!(integer_bits, 16 | 32));
        let (bits, status) = Self::arm_eval_fp_to_fixed_format(
            u64::from(raw),
            super::X86_SIMD_F16,
            signed,
            integer_bits,
            0,
            mode,
            super::format::half_control(control),
        );
        (bits as u32, status)
    }

    /// A32 fixed conversion with explicit floating/integer widths and scale.
    pub fn arm_eval_a32_fixed_conversion(
        raw: u64,
        fp_bits: u32,
        integer_bits: u32,
        fractional_bits: u32,
        signed: bool,
        to_fixed: bool,
        control: u32,
    ) -> (u64, u32) {
        debug_assert!(matches!(integer_bits, 16 | 32));
        let format = match fp_bits {
            16 => super::X86_SIMD_F16,
            32 => X86_SIMD_F32,
            64 => X86_SIMD_F64,
            _ => unreachable!(),
        };
        let control = if fp_bits == 16 {
            super::format::half_control(control)
        } else {
            control
        };
        if to_fixed {
            let raw = if fp_bits < 64 {
                raw & ((1u64 << fp_bits) - 1)
            } else {
                raw
            };
            Self::arm_eval_fp_to_fixed_format(
                raw,
                format,
                signed,
                integer_bits,
                fractional_bits,
                FpRoundMode::RoundTowardZero,
                control,
            )
        } else {
            let input = if integer_bits == 16 {
                if signed {
                    raw as u16 as i16 as i32 as u32
                } else {
                    u32::from(raw as u16)
                }
            } else {
                raw as u32
            };
            // A32 fixed-to-floating conversion explicitly selects ties-to-even.
            Self::arm_eval_integer_to_fp_format(
                input,
                format,
                signed,
                fractional_bits,
                control & !(3 << 22),
            )
        }
    }

    pub(super) fn arm_eval_fp_to_fixed(
        raw: u64,
        double: bool,
        signed: bool,
        integer_bits: u32,
        fractional_bits: u32,
        mode: FpRoundMode,
        control: u32,
    ) -> (u64, u32) {
        Self::arm_eval_fp_to_fixed_format(
            raw,
            if double { X86_SIMD_F64 } else { X86_SIMD_F32 },
            signed,
            integer_bits,
            fractional_bits,
            mode,
            control,
        )
    }
    pub(super) fn arm_eval_fp_to_fixed_format(
        mut raw: u64,
        format: super::X86SimdFpFormat,
        signed: bool,
        integer_bits: u32,
        fractional_bits: u32,
        mut mode: FpRoundMode,
        control: u32,
    ) -> (u64, u32) {
        debug_assert!(matches!(integer_bits, 16 | 32 | 64));
        let source = format;
        let (sign, ..) = Self::x86_simd_fp_masks(source);
        let negative = raw & sign != 0;
        let saturated = if Self::x86_simd_fp_is_nan(raw, source) {
            0
        } else {
            match (signed, negative) {
                (true, true) => 1u64 << (integer_bits - 1),
                (true, false) => (1u64 << (integer_bits - 1)) - 1,
                (false, true) => 0,
                (false, false) => u64::MAX >> (64 - integer_bits),
            }
        };
        if Self::x86_simd_fp_is_nan(raw, source) || Self::x86_simd_fp_is_infinite(raw, source) {
            return (saturated, 1);
        }
        // Conversions to integers do not report the denormal operands that FPCR.AH
        // lets them keep.
        let status = Self::arm_flush_operands([&mut raw], format, control);
        if raw & !sign == 0 {
            return (0, status);
        }
        // Architectural immediates are <=32. For the legacy public helpers,
        // any larger shift beyond 2048 is equivalent: every nonzero finite
        // binary64 input is then outside even the 64-bit integer range.
        let scaled = super::X86SimdFpFormat {
            bias: source.bias - fractional_bits.min(2048) as i32,
            ..source
        };
        if mode == FpRoundMode::RoundNearestTiesAway {
            let value = Self::x86_simd_fp_decode(raw, scaled);
            let shift = value.exponent.unsigned_abs();
            let halfway = if value.exponent < 0 && shift <= 128 {
                let mask = if shift == 128 {
                    u128::MAX
                } else {
                    (1u128 << shift) - 1
                };
                value.significand & mask == 1u128 << (shift - 1)
            } else {
                false
            };
            mode = if halfway {
                if negative {
                    FpRoundMode::RoundDown
                } else {
                    FpRoundMode::RoundUp
                }
            } else {
                FpRoundMode::RoundNearest
            };
        }
        let converted = Self::x86_simd_fp_to_int(raw, scaled, integer_bits, signed, mode);
        if converted.status & 1 != 0 {
            (saturated, status | 1)
        } else {
            let inexact = converted.status & (1 << 5) != 0;
            (converted.bits, status | u32::from(inexact) << 4)
        }
    }

    pub fn arm_eval_integer_to_fp(
        raw: u32,
        double: bool,
        signed: bool,
        fractional_bits: u32,
        control: u32,
    ) -> (u64, u32) {
        Self::arm_eval_integer_to_fp_format(
            raw,
            if double { X86_SIMD_F64 } else { X86_SIMD_F32 },
            signed,
            fractional_bits,
            control,
        )
    }
    pub fn arm_eval_half_integer_to_fp(raw: u32, signed: bool, control: u32) -> (u16, u32) {
        let (bits, status) = Self::arm_eval_integer_to_fp_format(
            raw,
            super::X86_SIMD_F16,
            signed,
            0,
            super::format::half_control(control),
        );
        (bits as u16, status)
    }
    pub(super) fn arm_eval_integer_to_fp_format(
        raw: u32,
        format: super::X86SimdFpFormat,
        signed: bool,
        fractional_bits: u32,
        control: u32,
    ) -> (u64, u32) {
        let negative = signed && (raw as i32) < 0;
        let magnitude = if negative {
            (raw as i32).unsigned_abs()
        } else {
            raw
        };
        // Beyond 2048 fractional bits every 32-bit magnitude is below the
        // least binary64 subnormal. Directed rounding and FZ still apply.
        Self::arm_round_arithmetic(
            negative,
            u128::from(magnitude),
            -(fractional_bits.min(2048) as i32),
            false,
            format,
            super::arithmetic::rounding(control),
            control,
        )
    }

    /// AArch64 scalar `FpToInt` for F16/F32/F64 into 16/32/64-bit integer.
    pub fn arm_eval_scalar_fp_to_int(
        raw: u64,
        precision: rax_smir::ir::types::FpPrecision,
        integer_bits: u32,
        signed: bool,
        mode: FpRoundMode,
        control: u32,
    ) -> (u64, u32) {
        Self::arm_eval_scalar_fp_to_fixed(raw, precision, integer_bits, 0, signed, mode, control)
    }

    /// [`Self::arm_eval_scalar_fp_to_int`] with `fractional_bits` below the point.
    pub fn arm_eval_scalar_fp_to_fixed(
        raw: u64,
        precision: rax_smir::ir::types::FpPrecision,
        integer_bits: u32,
        fractional_bits: u32,
        signed: bool,
        mode: FpRoundMode,
        control: u32,
    ) -> (u64, u32) {
        use rax_smir::ir::types::FpPrecision;
        let (format, eff_control, masked_raw) = match precision {
            FpPrecision::F16 => (
                super::X86_SIMD_F16,
                super::format::half_control(control),
                raw & 0xffff,
            ),
            FpPrecision::F32 => (X86_SIMD_F32, control, raw & 0xffff_ffff),
            FpPrecision::F64 => (X86_SIMD_F64, control, raw),
            _ => return (0, 0),
        };
        let eff_mode = match mode {
            FpRoundMode::Dynamic => super::arithmetic::rounding(control),
            other => other,
        };
        Self::arm_eval_fp_to_fixed_format(
            masked_raw,
            format,
            signed,
            integer_bits,
            fractional_bits,
            eff_mode,
            eff_control,
        )
    }

    /// AArch64 scalar `IntToFp` from 32-bit or 64-bit integer into F16/F32/F64.
    pub fn arm_eval_scalar_int_to_fp(
        raw: u64,
        int_bits: u32,
        signed: bool,
        precision: rax_smir::ir::types::FpPrecision,
        control: u32,
    ) -> (u64, u32) {
        let (negative, magnitude) = match int_bits {
            8 => {
                let v = raw as u8;
                if signed {
                    let s = v as i8;
                    (s < 0, u128::from(s.unsigned_abs()))
                } else {
                    (false, u128::from(v))
                }
            }
            16 => {
                let v = raw as u16;
                if signed {
                    let s = v as i16;
                    (s < 0, u128::from(s.unsigned_abs()))
                } else {
                    (false, u128::from(v))
                }
            }
            32 => {
                let v = raw as u32;
                if signed {
                    let s = v as i32;
                    (s < 0, u128::from(s.unsigned_abs()))
                } else {
                    (false, u128::from(v))
                }
            }
            _ => {
                if signed {
                    let s = raw as i64;
                    (s < 0, u128::from(s.unsigned_abs()))
                } else {
                    (false, u128::from(raw))
                }
            }
        };
        Self::arm_eval_scalar_fixed_to_fp(negative, magnitude, 0, precision, control)
    }

    /// `FixedToFP`: `magnitude` with `fractional_bits` below the point, in one
    /// rounding.
    pub fn arm_eval_scalar_fixed_to_fp(
        negative: bool,
        magnitude: u128,
        fractional_bits: u32,
        precision: rax_smir::ir::types::FpPrecision,
        control: u32,
    ) -> (u64, u32) {
        use rax_smir::ir::types::FpPrecision;
        let (format, control) = match precision {
            FpPrecision::F16 => (super::X86_SIMD_F16, super::format::half_control(control)),
            FpPrecision::F32 => (X86_SIMD_F32, control),
            FpPrecision::F64 => (X86_SIMD_F64, control),
            _ => return (0, 0),
        };
        Self::arm_round_arithmetic(
            negative,
            magnitude,
            -(fractional_bits as i32),
            false,
            format,
            super::arithmetic::rounding(control),
            control,
        )
    }
}
