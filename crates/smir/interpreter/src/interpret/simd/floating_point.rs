//! Floating-point precision, scaling and arithmetic.

use super::*;

impl SmirInterpreter {
    pub(in crate::interpret) fn x86_simd_fp_convert_precision(
        bits: u64,
        from: X86SimdFpFormat,
        to: X86SimdFpFormat,
        mode: FpRoundMode,
        mxcsr: u32,
        report_fp16_denormal: bool,
    ) -> X86SimdFpResult {
        let source = if from.total_bits == 16 {
            X86SimdFpResult {
                bits,
                status: if report_fp16_denormal && Self::x86_simd_fp_is_denormal(bits, from) {
                    1 << 1
                } else {
                    0
                },
            }
        } else {
            Self::x86_simd_fp_apply_daz(bits, from, mxcsr)
        };
        let mut status = source.status;
        let (from_sign, _, from_fraction, _) = Self::x86_simd_fp_masks(from);
        let (to_sign, to_exponent, to_fraction, to_quiet) = Self::x86_simd_fp_masks(to);
        let sign = if source.bits & from_sign != 0 {
            to_sign
        } else {
            0
        };

        if Self::x86_simd_fp_is_nan(source.bits, from) {
            if Self::x86_simd_fp_is_snan(source.bits, from) {
                status |= 1;
            }
            let payload = source.bits & from_fraction;
            let payload = if to.fraction_bits >= from.fraction_bits {
                payload << (to.fraction_bits - from.fraction_bits)
            } else {
                payload >> (from.fraction_bits - to.fraction_bits)
            };
            return X86SimdFpResult {
                bits: sign | to_exponent | (payload & to_fraction) | to_quiet,
                status,
            };
        }
        if Self::x86_simd_fp_is_infinite(source.bits, from) {
            return X86SimdFpResult {
                bits: sign | to_exponent,
                status,
            };
        }
        if Self::x86_simd_fp_is_zero(source.bits, from) {
            return X86SimdFpResult { bits: sign, status };
        }

        let finite = Self::x86_simd_fp_decode(source.bits, from);
        let rounded = Self::x86_simd_fp_round_exact(
            finite.negative,
            finite.significand,
            finite.exponent,
            false,
            to,
            mode,
            mxcsr,
        );
        X86SimdFpResult {
            bits: rounded.bits,
            status: status | rounded.status,
        }
    }

    pub(in crate::interpret) fn x86_simd_fp_decode(
        bits: u64,
        format: X86SimdFpFormat,
    ) -> X86SimdFinite {
        let (sign, _, fraction_mask, _) = Self::x86_simd_fp_masks(format);
        let exponent_field =
            ((bits >> format.fraction_bits) & ((1u64 << format.exponent_bits) - 1)) as i32;
        let fraction = u128::from(bits & fraction_mask);
        if exponent_field == 0 {
            X86SimdFinite {
                negative: bits & sign != 0,
                significand: fraction,
                exponent: 1 - format.bias - format.fraction_bits as i32,
            }
        } else {
            X86SimdFinite {
                negative: bits & sign != 0,
                significand: fraction | (1u128 << format.fraction_bits),
                exponent: exponent_field - format.bias - format.fraction_bits as i32,
            }
        }
    }

    pub(in crate::interpret) fn x86_simd_fp_floor_bounded(
        bits: u64,
        format: X86SimdFpFormat,
    ) -> i32 {
        const LIMIT: u128 = 4096;
        let finite = Self::x86_simd_fp_decode(bits, format);
        let (integer, fractional) = if finite.exponent >= 0 {
            let shift = finite.exponent as u32;
            let integer = if shift >= u128::BITS || finite.significand > (LIMIT >> shift.min(12)) {
                LIMIT
            } else {
                (finite.significand << shift).min(LIMIT)
            };
            (integer, false)
        } else {
            let drop = (-finite.exponent) as u32;
            if drop >= u128::BITS {
                (0, finite.significand != 0)
            } else {
                let integer = finite.significand >> drop;
                let fractional = finite.significand & ((1u128 << drop) - 1) != 0;
                (integer.min(LIMIT), fractional)
            }
        };
        if finite.negative {
            -(integer as i32) - i32::from(fractional && integer < LIMIT)
        } else {
            integer as i32
        }
    }

    pub(in crate::interpret) fn x86_simd_scale_f(
        first_bits: u64,
        second_bits: u64,
        format: X86SimdFpFormat,
        mode: FpRoundMode,
        mxcsr: u32,
        scalar: bool,
    ) -> X86SimdFpResult {
        let (sign, exponent, _, _) = Self::x86_simd_fp_masks(format);
        let first_nan = Self::x86_simd_fp_is_nan(first_bits, format);
        let second_nan = Self::x86_simd_fp_is_nan(second_bits, format);
        let first_snan = first_nan && Self::x86_simd_fp_is_snan(first_bits, format);
        let second_snan = second_nan && Self::x86_simd_fp_is_snan(second_bits, format);
        if first_snan || (first_nan && second_snan) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(first_bits, format),
                status: 1,
            };
        }
        if second_snan {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(second_bits, format),
                status: 1,
            };
        }

        let second_infinite = Self::x86_simd_fp_is_infinite(second_bits, format);
        let second_negative = second_bits & sign != 0;
        // The VSCALEF special-case table treats a quiet NaN in SRC1 as
        // transparent when SRC2 is infinite: +Inf selects +Inf and -Inf
        // selects +0. Other quiet-NaN pairs retain operand priority.
        if first_nan {
            return X86SimdFpResult {
                bits: if second_infinite {
                    if second_negative { 0 } else { exponent }
                } else {
                    Self::x86_simd_fp_quiet_nan(first_bits, format)
                },
                status: 0,
            };
        }
        if second_nan {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(second_bits, format),
                status: 0,
            };
        }

        // AVX512-FP16 ignores DAZ. All formats report denormal input only for
        // src1; src2 still participates in scaling but never raises DE.
        let (first, second, status) = if format.total_bits == 16 {
            (
                first_bits,
                second_bits,
                u32::from(Self::x86_simd_fp_is_denormal(first_bits, format)) << 1,
            )
        } else {
            let first = Self::x86_simd_fp_apply_daz(first_bits, format, mxcsr);
            let second = Self::x86_simd_fp_apply_daz(second_bits, format, mxcsr);
            (first.bits, second.bits, first.status)
        };
        let first_sign = first & sign;
        let second_negative = second & sign != 0;
        if Self::x86_simd_fp_is_infinite(first, format) {
            if Self::x86_simd_fp_is_infinite(second, format) && second_negative {
                return X86SimdFpResult {
                    bits: Self::x86_simd_fp_indefinite(format),
                    status: status | 1,
                };
            }
            return X86SimdFpResult {
                bits: first,
                status,
            };
        }
        if Self::x86_simd_fp_is_zero(first, format) {
            if Self::x86_simd_fp_is_infinite(second, format) && !second_negative {
                return X86SimdFpResult {
                    bits: Self::x86_simd_fp_indefinite(format),
                    status: status | 1,
                };
            }
            return X86SimdFpResult {
                bits: first,
                status,
            };
        }
        if Self::x86_simd_fp_is_infinite(second, format) {
            return X86SimdFpResult {
                bits: if second_negative {
                    first_sign
                } else {
                    first_sign | exponent
                },
                status,
            };
        }

        let finite = Self::x86_simd_fp_decode(first, format);
        let scale = Self::x86_simd_fp_floor_bounded(second, format);
        // Intel specifies gradual underflow for packed VSCALEFPH, while the
        // scalar VSCALEFSH form explicitly honors MXCSR.FTZ.
        let round_mxcsr = if format.total_bits == 16 && !scalar {
            mxcsr & !(1 << 15)
        } else {
            mxcsr
        };
        let rounded = Self::x86_simd_fp_round_exact(
            finite.negative,
            finite.significand,
            finite.exponent.saturating_add(scale),
            false,
            format,
            mode,
            round_mxcsr,
        );
        X86SimdFpResult {
            bits: rounded.bits,
            status: status | rounded.status,
        }
    }

    pub(in crate::interpret) fn x86_simd_fp_to_int(
        bits: u64,
        format: X86SimdFpFormat,
        int_bits: u32,
        signed: bool,
        mode: FpRoundMode,
    ) -> X86SimdFpResult {
        let mask = if int_bits == 64 {
            u64::MAX
        } else {
            (1u64 << int_bits) - 1
        };
        let indefinite = if signed { 1u64 << (int_bits - 1) } else { mask };
        if Self::x86_simd_fp_is_nan(bits, format) || Self::x86_simd_fp_is_infinite(bits, format) {
            return X86SimdFpResult {
                bits: indefinite,
                status: 1,
            };
        }
        if Self::x86_simd_fp_is_zero(bits, format) {
            return X86SimdFpResult { bits: 0, status: 0 };
        }

        let finite = Self::x86_simd_fp_decode(bits, format);
        let (magnitude, inexact) = if finite.exponent >= 0 {
            let shift = finite.exponent as u32;
            if shift >= u128::BITS || finite.significand > (u128::MAX >> shift) {
                return X86SimdFpResult {
                    bits: indefinite,
                    status: 1,
                };
            }
            (finite.significand << shift, false)
        } else {
            let (rounded, rounded_exponent, inexact) = Self::x86_simd_fp_round_shift(
                finite.significand,
                finite.exponent,
                false,
                -finite.exponent,
                mode,
                finite.negative,
            );
            debug_assert_eq!(rounded_exponent, 0);
            (rounded, inexact)
        };

        let valid = if signed {
            let negative_limit = 1u128 << (int_bits - 1);
            if finite.negative {
                magnitude <= negative_limit
            } else {
                magnitude < negative_limit
            }
        } else {
            (!finite.negative || magnitude == 0) && magnitude <= u128::from(mask)
        };
        if !valid {
            return X86SimdFpResult {
                bits: indefinite,
                status: 1,
            };
        }

        let value = if finite.negative {
            0u128.wrapping_sub(magnitude) as u64 & mask
        } else {
            magnitude as u64 & mask
        };
        X86SimdFpResult {
            bits: value,
            status: if inexact { 1 << 5 } else { 0 },
        }
    }

    pub(crate) fn x86_simd_fp_round_up(mode: FpRoundMode, negative: bool, inexact: bool) -> bool {
        inexact
            && matches!(
                (mode, negative),
                (FpRoundMode::RoundUp, false) | (FpRoundMode::RoundDown, true)
            )
    }

    pub(crate) fn x86_simd_fp_round_shift(
        mut magnitude: u128,
        mut exponent: i32,
        sticky: bool,
        drop: i32,
        mode: FpRoundMode,
        negative: bool,
    ) -> (u128, i32, bool) {
        if drop <= 0 {
            let inexact = sticky;
            if Self::x86_simd_fp_round_up(mode, negative, inexact) {
                magnitude += 1;
            }
            return (magnitude, exponent, inexact);
        }
        let drop = drop as u32;
        let dropped = if drop >= 128 {
            magnitude
        } else {
            magnitude & ((1u128 << drop) - 1)
        };
        let half = if (1..=128).contains(&drop) {
            1u128 << (drop - 1)
        } else {
            0
        };
        magnitude = if drop >= 128 { 0 } else { magnitude >> drop };
        exponent += drop as i32;
        let inexact = dropped != 0 || sticky;
        let increment = match mode {
            FpRoundMode::RoundNearest => {
                let round_bit = half != 0 && dropped & half != 0;
                let rest = half != 0 && ((dropped & (half - 1)) != 0 || sticky);
                round_bit && (rest || magnitude & 1 != 0)
            }
            FpRoundMode::RoundUp | FpRoundMode::RoundDown => {
                Self::x86_simd_fp_round_up(mode, negative, inexact)
            }
            FpRoundMode::RoundTowardZero => false,
            _ => unreachable!("x86 SIMD arithmetic requires a resolved MXCSR rounding mode"),
        };
        if increment {
            magnitude += 1;
        }
        (magnitude, exponent, inexact)
    }

    pub(in crate::interpret) fn x86_simd_fp_unbounded_tiny(
        magnitude: u128,
        exponent: i32,
        sticky: bool,
        format: X86SimdFpFormat,
        mode: FpRoundMode,
        negative: bool,
    ) -> bool {
        let msb = 127 - magnitude.leading_zeros() as i32;
        let drop = msb - format.fraction_bits as i32;
        let (rounded, rounded_exponent, _) =
            Self::x86_simd_fp_round_shift(magnitude, exponent, sticky, drop, mode, negative);
        let rounded_msb = 127 - rounded.leading_zeros() as i32;
        rounded_msb + rounded_exponent < 1 - format.bias
    }

    pub(in crate::interpret) fn x86_simd_fp_round_exact(
        negative: bool,
        magnitude: u128,
        exponent: i32,
        sticky: bool,
        format: X86SimdFpFormat,
        mode: FpRoundMode,
        mxcsr: u32,
    ) -> X86SimdFpResult {
        let (sign_mask, exponent_mask, fraction_mask, _) = Self::x86_simd_fp_masks(format);
        let sign = if negative { sign_mask } else { 0 };
        if magnitude == 0 {
            return X86SimdFpResult {
                bits: sign,
                status: 0,
            };
        }

        let tiny =
            Self::x86_simd_fp_unbounded_tiny(magnitude, exponent, sticky, format, mode, negative);
        let msb = 127 - magnitude.leading_zeros() as i32;
        let unbiased = msb + exponent;
        let minimum_normal = 1 - format.bias;
        let minimum_subnormal = minimum_normal - format.fraction_bits as i32;
        let lowest_exponent = if unbiased < minimum_normal {
            minimum_subnormal
        } else {
            unbiased - format.fraction_bits as i32
        };
        let (rounded, rounded_exponent, inexact) = Self::x86_simd_fp_round_shift(
            magnitude,
            exponent,
            sticky,
            lowest_exponent - exponent,
            mode,
            negative,
        );
        let mut status = if inexact { 1 << 5 } else { 0 };
        if rounded == 0 {
            if tiny {
                if mxcsr & (1 << 11) == 0 || inexact {
                    status |= 1 << 4;
                }
                if mxcsr & (1 << 15) != 0 && mxcsr & (1 << 11) != 0 {
                    status |= (1 << 4) | (1 << 5);
                }
            }
            return X86SimdFpResult { bits: sign, status };
        }

        let rounded_msb = 127 - rounded.leading_zeros() as i32;
        let rounded_unbiased = rounded_msb + rounded_exponent;
        let maximum_unbiased = format.bias;
        if rounded_unbiased > maximum_unbiased {
            status |= (1 << 3) | (1 << 5);
            let infinity = sign | exponent_mask;
            let max_finite =
                sign | (exponent_mask - (1u64 << format.fraction_bits)) | fraction_mask;
            let bits = match (mode, negative) {
                (FpRoundMode::RoundNearest, _) => infinity,
                (FpRoundMode::RoundTowardZero, _) => max_finite,
                (FpRoundMode::RoundUp, false) | (FpRoundMode::RoundDown, true) => infinity,
                (FpRoundMode::RoundUp, true) | (FpRoundMode::RoundDown, false) => max_finite,
                _ => unreachable!(),
            };
            return X86SimdFpResult { bits, status };
        }

        if tiny {
            if mxcsr & (1 << 11) == 0 || inexact {
                status |= 1 << 4;
            }
            if mxcsr & (1 << 15) != 0 && mxcsr & (1 << 11) != 0 {
                return X86SimdFpResult {
                    bits: sign,
                    status: status | (1 << 4) | (1 << 5),
                };
            }
        }

        let bits = if rounded_unbiased < minimum_normal {
            let fraction = if rounded_exponent >= minimum_subnormal {
                rounded << (rounded_exponent - minimum_subnormal)
            } else {
                rounded >> (minimum_subnormal - rounded_exponent)
            };
            sign | (fraction as u64 & fraction_mask)
        } else {
            let shift = rounded_msb - format.fraction_bits as i32;
            let significand = if shift >= 0 {
                rounded >> shift
            } else {
                rounded << -shift
            };
            let biased = (rounded_unbiased + format.bias) as u64;
            sign | (biased << format.fraction_bits) | (significand as u64 & fraction_mask)
        };
        X86SimdFpResult { bits, status }
    }

    pub(in crate::interpret) fn x86_simd_fp_mul(
        first: u64,
        second: u64,
        format: X86SimdFpFormat,
        mode: FpRoundMode,
        mxcsr: u32,
    ) -> X86SimdFpResult {
        if let Some(result) = Self::x86_simd_fp_arithmetic_nan(first, second, format) {
            return result;
        }
        let first = Self::x86_simd_fp_apply_daz(first, format, mxcsr);
        let second = Self::x86_simd_fp_apply_daz(second, format, mxcsr);
        let status = first.status | second.status;
        let first_inf = Self::x86_simd_fp_is_infinite(first.bits, format);
        let second_inf = Self::x86_simd_fp_is_infinite(second.bits, format);
        let first_zero = Self::x86_simd_fp_is_zero(first.bits, format);
        let second_zero = Self::x86_simd_fp_is_zero(second.bits, format);
        if (first_inf && second_zero) || (second_inf && first_zero) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_indefinite(format),
                status: status | 1,
            };
        }
        let (sign_mask, exponent_mask, _, _) = Self::x86_simd_fp_masks(format);
        let negative = (first.bits ^ second.bits) & sign_mask != 0;
        if first_inf || second_inf {
            return X86SimdFpResult {
                bits: if negative { sign_mask } else { 0 } | exponent_mask,
                status,
            };
        }
        if first_zero || second_zero {
            return X86SimdFpResult {
                bits: if negative { sign_mask } else { 0 },
                status,
            };
        }
        let a = Self::x86_simd_fp_decode(first.bits, format);
        let b = Self::x86_simd_fp_decode(second.bits, format);
        let rounded = Self::x86_simd_fp_round_exact(
            negative,
            a.significand * b.significand,
            a.exponent + b.exponent,
            false,
            format,
            mode,
            mxcsr,
        );
        X86SimdFpResult {
            bits: rounded.bits,
            status: status | rounded.status,
        }
    }

    pub(in crate::interpret) fn x86_simd_fp_add(
        first: u64,
        second: u64,
        format: X86SimdFpFormat,
        mode: FpRoundMode,
        mxcsr: u32,
    ) -> X86SimdFpResult {
        if let Some(result) = Self::x86_simd_fp_arithmetic_nan(first, second, format) {
            return result;
        }
        let first = Self::x86_simd_fp_apply_daz(first, format, mxcsr);
        let second = Self::x86_simd_fp_apply_daz(second, format, mxcsr);
        let status = first.status | second.status;
        let first_inf = Self::x86_simd_fp_is_infinite(first.bits, format);
        let second_inf = Self::x86_simd_fp_is_infinite(second.bits, format);
        let (sign_mask, exponent_mask, _, _) = Self::x86_simd_fp_masks(format);
        if first_inf && second_inf && (first.bits ^ second.bits) & sign_mask != 0 {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_indefinite(format),
                status: status | 1,
            };
        }
        if first_inf || second_inf {
            return X86SimdFpResult {
                bits: if first_inf { first.bits } else { second.bits }
                    & (sign_mask | exponent_mask),
                status,
            };
        }
        let first_zero = Self::x86_simd_fp_is_zero(first.bits, format);
        let second_zero = Self::x86_simd_fp_is_zero(second.bits, format);
        if first_zero && second_zero {
            let negative = if (first.bits ^ second.bits) & sign_mask == 0 {
                first.bits & sign_mask != 0
            } else {
                mode == FpRoundMode::RoundDown
            };
            return X86SimdFpResult {
                bits: if negative { sign_mask } else { 0 },
                status,
            };
        }
        if first_zero || second_zero {
            return X86SimdFpResult {
                bits: if first_zero { second.bits } else { first.bits },
                status,
            };
        }
        let a = Self::x86_simd_fp_decode(first.bits, format);
        let b = Self::x86_simd_fp_decode(second.bits, format);
        let guard = if format.total_bits == 32 { 100 } else { 72 };
        let (negative, magnitude, exponent, sticky) = hr_add_scaled(
            a.negative,
            a.significand,
            a.exponent,
            b.negative,
            b.significand,
            b.exponent,
            guard,
        );
        if magnitude == 0 && !sticky {
            return X86SimdFpResult {
                bits: if mode == FpRoundMode::RoundDown {
                    sign_mask
                } else {
                    0
                },
                status,
            };
        }
        let rounded = Self::x86_simd_fp_round_exact(
            negative, magnitude, exponent, sticky, format, mode, mxcsr,
        );
        X86SimdFpResult {
            bits: rounded.bits,
            status: status | rounded.status,
        }
    }

    pub(crate) fn x86_simd_fp_unmasked(status: u32, mxcsr: u32) -> bool {
        status & 0x3F & !((mxcsr >> 7) & 0x3F) != 0
    }

    pub(crate) fn dynamic_fp_round_mode(&self, ctx: &SmirContext) -> FpRoundMode {
        match &ctx.arch_regs {
            ArchRegState::Aarch64(arm) => match (arm.fpcr >> 22) & 0x3 {
                0b00 => FpRoundMode::RoundNearest,
                0b01 => FpRoundMode::RoundUp,
                0b10 => FpRoundMode::RoundDown,
                _ => FpRoundMode::RoundTowardZero,
            },
            ArchRegState::X86_64(x86) => match (x86.mxcsr >> 13) & 0x3 {
                0b00 => FpRoundMode::RoundNearest,
                0b01 => FpRoundMode::RoundDown,
                0b10 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            },
            ArchRegState::RiscV(rv) => match (rv.fcsr >> 5) & 0x7 {
                0b000 => FpRoundMode::RoundNearest,
                0b001 => FpRoundMode::RoundTowardZero,
                0b010 => FpRoundMode::RoundDown,
                0b011 => FpRoundMode::RoundUp,
                0b100 => FpRoundMode::RoundNearestTiesAway,
                _ => FpRoundMode::RoundNearest,
            },
            _ => FpRoundMode::RoundNearest,
        }
    }

    pub(crate) fn round_fp_value(&self, ctx: &SmirContext, value: f64, mode: FpRoundMode) -> f64 {
        match match mode {
            FpRoundMode::Dynamic => self.dynamic_fp_round_mode(ctx),
            other => other,
        } {
            FpRoundMode::RoundNearest => value.round_ties_even(),
            FpRoundMode::RoundNearestTiesAway => value.round(),
            FpRoundMode::RoundTowardZero => value.trunc(),
            FpRoundMode::RoundUp => value.ceil(),
            FpRoundMode::RoundDown => value.floor(),
            FpRoundMode::Dynamic => unreachable!(),
        }
    }

    pub(crate) fn x86_f64_to_f32_bits(&self, ctx: &SmirContext, value: f64) -> u32 {
        self.x86_f64_to_f32_bits_mode(ctx, value, FpRoundMode::Dynamic)
    }

    pub(crate) fn x86_f64_to_f32_bits_mode(
        &self,
        ctx: &SmirContext,
        value: f64,
        mode: FpRoundMode,
    ) -> u32 {
        let nearest = value as f32;
        if value.is_nan() || value.is_infinite() || (nearest as f64) == value {
            return nearest.to_bits();
        }
        let (lo, hi) = if nearest.is_infinite() {
            if value.is_sign_negative() {
                (f32::NEG_INFINITY, -f32::MAX)
            } else {
                (f32::MAX, f32::INFINITY)
            }
        } else if (nearest as f64) < value {
            (nearest, Self::next_up_f32(nearest))
        } else {
            (Self::next_down_f32(nearest), nearest)
        };
        let mode = if mode == FpRoundMode::Dynamic {
            self.dynamic_fp_round_mode(ctx)
        } else {
            mode
        };
        let rounded = match mode {
            FpRoundMode::RoundDown => lo,
            FpRoundMode::RoundUp => hi,
            FpRoundMode::RoundTowardZero => {
                if value.is_sign_negative() {
                    hi
                } else {
                    lo
                }
            }
            _ => nearest,
        };
        rounded.to_bits()
    }

    pub(crate) fn next_up_f32(value: f32) -> f32 {
        if value == 0.0 {
            return f32::from_bits(1);
        }
        let bits = value.to_bits();
        f32::from_bits(if value.is_sign_negative() {
            bits - 1
        } else {
            bits + 1
        })
    }

    pub(crate) fn next_down_f32(value: f32) -> f32 {
        if value == 0.0 {
            return f32::from_bits(0x8000_0001);
        }
        let bits = value.to_bits();
        f32::from_bits(if value.is_sign_negative() {
            bits + 1
        } else {
            bits - 1
        })
    }

    pub(crate) fn next_up_f64(value: f64) -> f64 {
        if value == 0.0 {
            return f64::from_bits(1);
        }
        let bits = value.to_bits();
        f64::from_bits(if value.is_sign_negative() {
            bits - 1
        } else {
            bits + 1
        })
    }

    pub(crate) fn next_down_f64(value: f64) -> f64 {
        if value == 0.0 {
            return f64::from_bits(0x8000_0000_0000_0001);
        }
        let bits = value.to_bits();
        f64::from_bits(if value.is_sign_negative() {
            bits + 1
        } else {
            bits - 1
        })
    }
}
