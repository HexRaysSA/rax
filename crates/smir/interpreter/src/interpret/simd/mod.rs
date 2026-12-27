//! SIMD, packed, and floating-point vector interpretation

use crate::interpret::*;

use crate::context::{ArchRegState, SmirContext, VecValue};

mod floating_point;
mod lane;
mod minmax;
mod pair;
mod resize;
mod saturating;
mod vector;
mod x86_fma;
mod x86_sat_convert;

impl SmirInterpreter {
    pub(crate) fn x86_fp16_to_fp32_bits(bits: u16) -> u32 {
        let sign = u32::from(bits & 0x8000) << 16;
        let exponent = (bits >> 10) & 0x1F;
        let fraction = u32::from(bits & 0x03FF);
        match exponent {
            0 if fraction == 0 => sign,
            0 => {
                let shift = fraction.leading_zeros() - 21;
                let normalized = fraction << shift;
                let unbiased = -14 - shift as i32;
                sign | (((unbiased + 127) as u32) << 23) | ((normalized & 0x03FF) << 13)
            }
            0x1F if fraction == 0 => sign | 0x7F80_0000,
            0x1F => sign | 0x7FC0_0000 | (fraction << 13),
            _ => sign | ((((i32::from(exponent)) - 15 + 127) as u32) << 23) | (fraction << 13),
        }
    }

    pub(crate) fn x86_fp32_to_bf16_bits(bits: u32) -> u16 {
        let sign = (bits >> 16) as u16 & 0x8000;
        let exponent = bits & 0x7F80_0000;
        let fraction = bits & 0x007F_FFFF;
        if exponent == 0 {
            // BF16 conversion always applies DAZ and preserves the zero sign.
            sign
        } else if exponent == 0x7F80_0000 {
            let mut result = (bits >> 16) as u16;
            if fraction != 0 {
                result |= 1 << 6;
            }
            result
        } else {
            let lsb = (bits >> 16) & 1;
            (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
        }
    }

    pub(crate) fn x86_fp16_to_f32(bits: u16) -> f32 {
        let sign = (u32::from(bits & 0x8000)) << 16;
        let exp = (bits >> 10) & 0x1f;
        let frac = bits & 0x03ff;
        let value = if exp == 0 {
            if frac == 0 {
                sign
            } else {
                let shift = frac.leading_zeros() - 6;
                let normalized = (u32::from(frac) << (shift + 1)) & 0x03ff;
                sign | ((112 - shift) << 23) | (normalized << 13)
            }
        } else if exp == 0x1f {
            sign | 0x7f80_0000 | (u32::from(frac) << 13)
        } else {
            sign | ((u32::from(exp) + 112) << 23) | (u32::from(frac) << 13)
        };
        f32::from_bits(value)
    }

    pub(crate) fn x86_f32_to_fp16(value: f32, rounding: u8) -> u16 {
        let bits = value.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let negative = sign != 0;
        let abs = bits & 0x7fff_ffff;
        let exp = (abs >> 23) as i32;
        let mant = abs & 0x007f_ffff;
        if exp == 0xff {
            if mant == 0 {
                return (sign | 0x7c00) as u16;
            }
            return (sign | 0x7c00 | ((mant >> 13) | 0x0200).max(1)) as u16;
        }
        if abs < 0x3300_0000 {
            if abs != 0
                && (matches!(rounding & 3, 1 if negative) || matches!(rounding & 3, 2 if !negative))
            {
                return (sign | 1) as u16;
            }
            return sign as u16;
        }
        if abs < 0x3880_0000 {
            let mant24 = mant | 0x0080_0000;
            let shift = (126 - exp) as u32;
            let mut half_mant = mant24 >> shift;
            let remainder = mant24 & ((1u32 << shift) - 1);
            if Self::x86_fp16_round_increment(negative, half_mant, remainder, shift, rounding) {
                half_mant += 1;
            }
            return (sign | half_mant) as u16;
        }
        let mut half = (abs - 0x3800_0000) >> 13;
        let remainder = abs & 0x1fff;
        if Self::x86_fp16_round_increment(negative, half, remainder, 13, rounding) {
            half += 1;
        }
        if half >= 0x7c00 {
            let infinity = match rounding & 3 {
                0 => true,
                1 => negative,
                2 => !negative,
                _ => false,
            };
            if infinity {
                (sign | 0x7c00) as u16
            } else {
                (sign | 0x7bff) as u16
            }
        } else {
            (sign | half) as u16
        }
    }

    /// VRCPPH result of one element, or its VRSQRTPH result if `rsqrt`.
    ///
    /// The SDM limits only the error (Vol. 2C, Tables 5-26 and 5-36). Intel CPUs
    /// round the VRCP14 or VRSQRT14 estimate to the nearest FP16 value, and away
    /// from zero if there are two of them. A Xeon of the CI, on which other
    /// roundings differed in the last bit, confirms this for both instructions.
    pub fn x86_fp16_approx(bits: u16, rsqrt: bool) -> u16 {
        let magnitude = bits & 0x7FFF;
        if magnitude > 0x7C00 {
            // Both instructions quiet NaNs without changing the binary16
            // sign or payload. No SIMD floating-point exception is raised.
            return bits | 0x0200;
        }
        if rsqrt && bits & 0x8000 != 0 && magnitude != 0 {
            // This includes every negative finite nonzero value and -INF.
            return 0xFE00;
        }
        // No FP32 value of an FP16 operand is a denormal, so DAZ and FTZ have no
        // part in the estimate.
        let input = u64::from(Self::x86_fp16_to_f32(bits).to_bits());
        let estimate = if rsqrt {
            Self::x86_simd_rsqrt14(input, X86_SIMD_F32, 0)
        } else {
            Self::x86_simd_recip14(input, X86_SIMD_F32, 0)
        };
        let estimate = f32::from_bits(estimate.bits as u32);
        if estimate.is_infinite() {
            return (bits & 0x8000) | 0x7C00;
        }
        // The estimate has 17 significant bits. The lowest bit of the FP32
        // fraction puts a tie above the middle and changes no other result.
        Self::x86_f32_to_fp16(f32::from_bits(estimate.to_bits() | 1), 0)
    }

    pub(crate) fn x86_fp16_round_increment(
        negative: bool,
        base: u32,
        remainder: u32,
        shift: u32,
        rounding: u8,
    ) -> bool {
        if remainder == 0 {
            return false;
        }
        match rounding & 3 {
            0 => {
                let half = 1u32 << (shift - 1);
                remainder > half || (remainder == half && (base & 1) != 0)
            }
            1 => negative,
            2 => !negative,
            _ => false,
        }
    }

    pub(crate) fn x86_bf16_to_fp32_daz(bits: u16) -> u32 {
        if bits & 0x7F80 == 0 {
            u32::from(bits & 0x8000) << 16
        } else {
            u32::from(bits) << 16
        }
    }

    pub(crate) fn x86_fp32_ftz(bits: u32) -> u32 {
        if bits & 0x7F80_0000 == 0 {
            bits & 0x8000_0000
        } else {
            bits
        }
    }

    pub(crate) fn x86_bf16_is_nan(bits: u16) -> bool {
        bits & 0x7F80 == 0x7F80 && bits & 0x007F != 0
    }

    pub(crate) fn x86_bf16_quiet_nan(bits: u16) -> u32 {
        u32::from(bits | (1 << 6)) << 16
    }

    /// Sign-extend the low `bits` of `v` to a full i128.
    #[inline]
    pub(crate) fn sext128(v: u128, bits: u32) -> i128 {
        if bits >= 128 {
            v as i128
        } else {
            let shift = 128 - bits;
            ((v << shift) as i128) >> shift
        }
    }

    #[inline]
    pub(crate) fn scalar_shift_count_mask(source_arch: SourceArch, width: OpWidth) -> u64 {
        if matches!(source_arch, SourceArch::X86_64 | SourceArch::Ebpf) && width != OpWidth::W64 {
            0x1F
        } else {
            0x3F
        }
    }

    pub fn read_vec(ctx: &SmirContext, reg: VReg) -> VecValue {
        match reg {
            VReg::Virtual(id) => ctx.vregs.get_vec(id),
            VReg::Arch(ArchReg::X86(X86Reg::Mm(n))) => match &ctx.arch_regs {
                ArchRegState::X86_64(x86) => {
                    let mut value = [0; 16];
                    value[0] = x86.mm[n as usize & 0x7];
                    value
                }
                _ => [0; 16],
            },
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)))
            | VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)))
            | VReg::Arch(ArchReg::X86(X86Reg::Zmm(n))) => match &ctx.arch_regs {
                ArchRegState::X86_64(x86) => x86.xmm[n as usize],
                _ => [0; 16],
            },
            VReg::Arch(ArchReg::Arm(ArmReg::V(n))) => match &ctx.arch_regs {
                ArchRegState::Aarch64(arm) => {
                    let mut value = [0; 16];
                    value[0] = arm.v[n as usize][0];
                    value[1] = arm.v[n as usize][1];
                    value
                }
                _ => [0; 16],
            },
            VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n))) => match &ctx.arch_regs {
                ArchRegState::Hexagon(hex) => hex.get_v(n),
                _ => [0; 16],
            },
            VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(n))) => match &ctx.arch_regs {
                ArchRegState::Hexagon(hex) => hex.get_q(n),
                _ => [0; 16],
            },
            _ => [0; 16],
        }
    }

    pub fn write_vec(ctx: &mut SmirContext, reg: VReg, value: VecValue) {
        match reg {
            VReg::Virtual(id) => ctx.vregs.set_vec(id, value),
            VReg::Arch(ArchReg::X86(X86Reg::Mm(n))) => {
                if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                    x86.mm[n as usize & 0x7] = value[0];
                }
            }
            VReg::Arch(ArchReg::X86(X86Reg::Xmm(n)))
            | VReg::Arch(ArchReg::X86(X86Reg::Ymm(n)))
            | VReg::Arch(ArchReg::X86(X86Reg::Zmm(n))) => {
                if let ArchRegState::X86_64(x86) = &mut ctx.arch_regs {
                    x86.xmm[n as usize] = value;
                }
            }
            VReg::Arch(ArchReg::Arm(ArmReg::V(n))) => {
                if let ArchRegState::Aarch64(arm) = &mut ctx.arch_regs {
                    arm.v[n as usize][0] = value[0];
                    arm.v[n as usize][1] = value[1];
                }
            }
            VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n))) => {
                if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
                    hex.set_v(n, value);
                }
            }
            VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(n))) => {
                if let ArchRegState::Hexagon(hex) = &mut ctx.arch_regs {
                    hex.set_q(n, value);
                }
            }
            _ => {}
        }
    }

    /// Sign extend a value
    pub(crate) fn sign_extend(&self, val: u64, width: OpWidth) -> u64 {
        let sign_bit = width.sign_bit();
        if (val & sign_bit) != 0 {
            val | !width.mask()
        } else {
            val & width.mask()
        }
    }

    /// Read FP register as f64
    pub(crate) fn read_fp(&self, ctx: &SmirContext, vreg: VReg, precision: FpPrecision) -> f64 {
        let bits = ctx.read_vreg(vreg);
        match precision {
            FpPrecision::F16 => {
                // Simplified: treat as f32
                f32::from_bits(bits as u32) as f64
            }
            FpPrecision::F32 => f32::from_bits(bits as u32) as f64,
            FpPrecision::F64 => f64::from_bits(bits),
            FpPrecision::F80 => f64::from_bits(bits), // Simplified
        }
    }

    /// Write FP register from f64
    pub(crate) fn write_fp(
        &self,
        ctx: &mut SmirContext,
        vreg: VReg,
        value: f64,
        precision: FpPrecision,
    ) {
        let bits = match precision {
            FpPrecision::F16 | FpPrecision::F32 => (value as f32).to_bits() as u64,
            FpPrecision::F64 | FpPrecision::F80 => value.to_bits(),
        };
        ctx.write_vreg(vreg, bits);
    }

    pub(in crate::interpret) fn x86_simd_fp_masks(format: X86SimdFpFormat) -> (u64, u64, u64, u64) {
        let sign = 1u64 << (format.total_bits - 1);
        let fraction = (1u64 << format.fraction_bits) - 1;
        let exponent_field = (1u64 << format.exponent_bits) - 1;
        let exponent = exponent_field << format.fraction_bits;
        let quiet = 1u64 << (format.fraction_bits - 1);
        (sign, exponent, fraction, quiet)
    }

    pub(in crate::interpret) fn x86_simd_fp_is_nan(bits: u64, format: X86SimdFpFormat) -> bool {
        let (_, exponent, fraction, _) = Self::x86_simd_fp_masks(format);
        bits & exponent == exponent && bits & fraction != 0
    }

    pub(in crate::interpret) fn x86_simd_fp_is_snan(bits: u64, format: X86SimdFpFormat) -> bool {
        let (_, _, _, quiet) = Self::x86_simd_fp_masks(format);
        Self::x86_simd_fp_is_nan(bits, format) && bits & quiet == 0
    }

    pub(in crate::interpret) fn x86_simd_fp_is_infinite(
        bits: u64,
        format: X86SimdFpFormat,
    ) -> bool {
        let (_, exponent, fraction, _) = Self::x86_simd_fp_masks(format);
        bits & exponent == exponent && bits & fraction == 0
    }

    pub(in crate::interpret) fn x86_simd_fp_is_denormal(
        bits: u64,
        format: X86SimdFpFormat,
    ) -> bool {
        let (_, exponent, fraction, _) = Self::x86_simd_fp_masks(format);
        bits & exponent == 0 && bits & fraction != 0
    }

    pub(in crate::interpret) fn x86_simd_fp_is_zero(bits: u64, format: X86SimdFpFormat) -> bool {
        let (sign, _, _, _) = Self::x86_simd_fp_masks(format);
        bits & !sign == 0
    }

    pub(in crate::interpret) fn x86_simd_fp_quiet_nan(bits: u64, format: X86SimdFpFormat) -> u64 {
        let (_, _, _, quiet) = Self::x86_simd_fp_masks(format);
        bits | quiet
    }

    pub(in crate::interpret) fn x86_simd_fp_indefinite(format: X86SimdFpFormat) -> u64 {
        let (sign, exponent, _, quiet) = Self::x86_simd_fp_masks(format);
        sign | exponent | quiet
    }

    pub(in crate::interpret) fn x86_simd_fp_propagate_nan(
        first: u64,
        second: u64,
        format: X86SimdFpFormat,
    ) -> u64 {
        // Intel SDM Table 4-8: SSE/AVX forwards the first source when both
        // sources are NaNs; a sole NaN source is forwarded. SNaNs are quieted.
        if Self::x86_simd_fp_is_nan(first, format) {
            Self::x86_simd_fp_quiet_nan(first, format)
        } else {
            Self::x86_simd_fp_quiet_nan(second, format)
        }
    }

    pub(in crate::interpret) fn x86_simd_fp_apply_daz(
        bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
    ) -> X86SimdFpResult {
        if !Self::x86_simd_fp_is_denormal(bits, format) {
            return X86SimdFpResult { bits, status: 0 };
        }
        if mxcsr & (1 << 6) != 0 {
            let (sign, _, _, _) = Self::x86_simd_fp_masks(format);
            X86SimdFpResult {
                bits: bits & sign,
                status: 0,
            }
        } else {
            X86SimdFpResult {
                bits,
                status: 1 << 1,
            }
        }
    }

    pub(in crate::interpret) fn x86_simd_get_exponent(
        bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
    ) -> X86SimdFpResult {
        let (sign, exponent, _, _) = Self::x86_simd_fp_masks(format);
        if Self::x86_simd_fp_is_nan(bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(bits, format),
                status: u32::from(Self::x86_simd_fp_is_snan(bits, format)),
            };
        }
        if Self::x86_simd_fp_is_infinite(bits, format) {
            return X86SimdFpResult {
                bits: exponent,
                status: 0,
            };
        }
        if Self::x86_simd_fp_is_zero(bits, format) {
            return X86SimdFpResult {
                bits: sign | exponent,
                status: 0,
            };
        }

        let denormal = Self::x86_simd_fp_is_denormal(bits, format);
        if denormal && format.total_bits != 16 && mxcsr & (1 << 6) != 0 {
            return X86SimdFpResult {
                bits: sign | exponent,
                status: 0,
            };
        }

        let finite = Self::x86_simd_fp_decode(bits, format);
        let floor_log2 = (127 - finite.significand.leading_zeros() as i32) + finite.exponent;
        let negative = floor_log2 < 0;
        let magnitude = if negative {
            u128::from((-floor_log2) as u32)
        } else {
            u128::from(floor_log2 as u32)
        };
        let mut result = Self::x86_simd_fp_round_exact(
            negative,
            magnitude,
            0,
            false,
            format,
            FpRoundMode::RoundNearest,
            mxcsr,
        );
        debug_assert_eq!(result.status, 0, "GETEXP integer result must be exact");
        if denormal {
            // AVX512-FP16 does not apply MXCSR.DAZ to FP16 operands. FP32 and
            // FP64 reach this point only when DAZ is clear.
            result.status |= 1 << 1;
        }
        result
    }

    pub(in crate::interpret) fn x86_simd_get_mantissa(
        bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
        imm: u8,
    ) -> X86SimdFpResult {
        let (sign_mask, exponent_mask, fraction_mask, _) = Self::x86_simd_fp_masks(format);
        if Self::x86_simd_fp_is_nan(bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(bits, format),
                status: u32::from(Self::x86_simd_fp_is_snan(bits, format)),
            };
        }

        let sign_control = (imm >> 2) & 3;
        let normalization_interval = imm & 3;
        let force_positive = sign_control & 1 != 0;
        let reject_negative = sign_control & 2 != 0;
        let negative = bits & sign_mask != 0;
        let fraction = bits & fraction_mask;
        let exponent_field = (bits & exponent_mask) >> format.fraction_bits;
        let denormal = exponent_field == 0 && fraction != 0;
        let daz = format.total_bits != 16 && mxcsr & (1 << 6) != 0;
        let zero = exponent_field == 0 && (fraction == 0 || daz);
        let infinity = exponent_field == (1u64 << format.exponent_bits) - 1;
        let one = (format.bias as u64) << format.fraction_bits;

        if !negative && (zero || infinity) {
            return X86SimdFpResult {
                bits: one,
                status: 0,
            };
        }
        if negative {
            let signed_one = if force_positive { one } else { sign_mask | one };
            if zero {
                return X86SimdFpResult {
                    bits: signed_one,
                    status: 0,
                };
            }
            if infinity {
                return if reject_negative {
                    X86SimdFpResult {
                        bits: Self::x86_simd_fp_indefinite(format),
                        status: 1,
                    }
                } else {
                    X86SimdFpResult {
                        bits: signed_one,
                        status: 0,
                    }
                };
            }
            if reject_negative {
                return X86SimdFpResult {
                    bits: Self::x86_simd_fp_indefinite(format),
                    status: 1,
                };
            }
        }

        let (normalized_fraction, unbiased_exponent) = if denormal {
            let fraction_msb = 63 - fraction.leading_zeros() as i32;
            let shift = format.fraction_bits as i32 - fraction_msb;
            (
                (fraction << shift as u32) & fraction_mask,
                1 - format.bias - format.fraction_bits as i32 + fraction_msb,
            )
        } else {
            (fraction, exponent_field as i32 - format.bias)
        };
        let result_exponent = match normalization_interval {
            0 => format.bias,
            1 => {
                if unbiased_exponent & 1 != 0 {
                    format.bias - 1
                } else {
                    format.bias
                }
            }
            2 => format.bias - 1,
            3 => {
                let leading_fraction = 1u64 << (format.fraction_bits - 1);
                if normalized_fraction & leading_fraction != 0 {
                    format.bias - 1
                } else {
                    format.bias
                }
            }
            _ => unreachable!(),
        };
        X86SimdFpResult {
            bits: if force_positive { 0 } else { bits & sign_mask }
                | ((result_exponent as u64) << format.fraction_bits)
                | normalized_fraction,
            status: if denormal { 1 << 1 } else { 0 },
        }
    }

    pub(in crate::interpret) fn x86_simd_round_scale(
        bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
        imm: u8,
    ) -> X86SimdFpResult {
        if Self::x86_simd_fp_is_nan(bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(bits, format),
                status: u32::from(Self::x86_simd_fp_is_snan(bits, format)),
            };
        }
        if Self::x86_simd_fp_is_infinite(bits, format) || Self::x86_simd_fp_is_zero(bits, format) {
            return X86SimdFpResult { bits, status: 0 };
        }

        let (sign_mask, exponent_mask, _, _) = Self::x86_simd_fp_masks(format);
        // AVX-512 FP16 arithmetic ignores DAZ. FP32/FP64 RNDSCALE converts a
        // denormal operand to signed zero when MXCSR.DAZ is set, without a
        // precision result because the architecturally consumed input is zero.
        let bits = if format.total_bits != 16
            && mxcsr & (1 << 6) != 0
            && Self::x86_simd_fp_is_denormal(bits, format)
        {
            bits & sign_mask
        } else {
            bits
        };
        if Self::x86_simd_fp_is_zero(bits, format) {
            return X86SimdFpResult { bits, status: 0 };
        }

        let mode = if imm & 4 != 0 {
            match (mxcsr >> 13) & 3 {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        } else {
            match imm & 3 {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        };
        let finite = Self::x86_simd_fp_decode(bits, format);
        let grid_exponent = -i32::from(imm >> 4);
        if finite.exponent >= grid_exponent {
            // The least-significant source bit is already no finer than the
            // selected 2^-M grid, so scaling and rounding are exact no-ops.
            return X86SimdFpResult { bits, status: 0 };
        }

        let (magnitude, rounded_exponent, inexact) = Self::x86_simd_fp_round_shift(
            finite.significand,
            finite.exponent,
            false,
            grid_exponent - finite.exponent,
            mode,
            finite.negative,
        );
        debug_assert_eq!(rounded_exponent, grid_exponent);
        // FP16 RNDSCALE does not apply FTZ. The selected grid result is exact
        // in the source format; any loss is solely the grid-rounding step.
        let rounded = Self::x86_simd_fp_round_exact(
            finite.negative,
            magnitude,
            grid_exponent,
            false,
            format,
            mode,
            if format.total_bits == 16 {
                mxcsr & !(1 << 15)
            } else {
                mxcsr
            },
        );
        debug_assert_eq!(rounded.status & !((1 << 4) | (1 << 5)), 0);
        let mut status = rounded.status & (1 << 4);
        if inexact && imm & 8 == 0 {
            status |= 1 << 5;
        }
        // Only the FP16 forms can produce a tiny grid result: M = 15 selects
        // 2^-15, below the FP16 minimum normal 2^-14. Their operation reports
        // underflow independently of SPE when the grid rounding was inexact.
        // A tiny result is non-zero (SDM Vol. 1 4.9.1.5), so a grid result
        // rounded to signed zero reports only precision.
        if format.total_bits == 16
            && inexact
            && rounded.bits & exponent_mask == 0
            && rounded.bits & !sign_mask != 0
        {
            status |= 1 << 4;
        }
        X86SimdFpResult {
            bits: rounded.bits,
            status,
        }
    }

    pub(in crate::interpret) fn x86_simd_reduce(
        bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
        imm: u8,
    ) -> X86SimdFpResult {
        if Self::x86_simd_fp_is_nan(bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(bits, format),
                status: u32::from(Self::x86_simd_fp_is_snan(bits, format)),
            };
        }
        if Self::x86_simd_fp_is_infinite(bits, format) {
            return X86SimdFpResult { bits: 0, status: 0 };
        }

        let (sign_mask, _, _, _) = Self::x86_simd_fp_masks(format);
        // AVX-512 FP16 arithmetic ignores DAZ. FP32/FP64 REDUCE consumes a
        // denormal operand as signed zero when DAZ is enabled, but REDUCE does
        // not report the denormal-operand exception.
        let bits = if format.total_bits != 16
            && mxcsr & (1 << 6) != 0
            && Self::x86_simd_fp_is_denormal(bits, format)
        {
            bits & sign_mask
        } else {
            bits
        };
        let mode = if imm & 4 != 0 {
            match (mxcsr >> 13) & 3 {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        } else {
            match imm & 3 {
                0 => FpRoundMode::RoundNearest,
                1 => FpRoundMode::RoundDown,
                2 => FpRoundMode::RoundUp,
                _ => FpRoundMode::RoundTowardZero,
            }
        };
        if Self::x86_simd_fp_is_zero(bits, format) {
            return X86SimdFpResult {
                bits: if mode == FpRoundMode::RoundDown {
                    sign_mask
                } else {
                    0
                },
                status: 0,
            };
        }

        let grid = Self::x86_simd_round_scale(bits, format, mxcsr, imm);
        // The subtraction must not reinterpret its single architectural
        // source through DAZ. MXCSR.FTZ still controls a tiny result; REDUCE
        // then filters the helper's underflow status because its architectural
        // exception set contains only invalid and precision. FP16 ignores FTZ.
        let ignored = if format.total_bits == 16 {
            (1 << 6) | (1 << 15)
        } else {
            1 << 6
        };
        let mut remainder =
            Self::x86_simd_fp_add(bits, grid.bits ^ sign_mask, format, mode, mxcsr & !ignored);
        if format.total_bits != 16
            && mxcsr & (1 << 15) != 0
            && Self::x86_simd_fp_is_denormal(remainder.bits, format)
        {
            remainder.bits &= sign_mask;
            remainder.status |= (1 << 4) | (1 << 5);
        }
        // Intel hardware does not expose precision from the internal
        // round-to-grid step. Only the final subtraction (including an FTZ
        // flush above) contributes architectural precision status.
        let mut status = remainder.status & ((1 << 0) | (1 << 5));
        if imm & 8 != 0 {
            status &= !(1 << 5);
        }
        remainder.status = status;
        remainder
    }

    pub(in crate::interpret) fn x86_simd_range(
        first_bits: u64,
        second_bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
        imm: u8,
    ) -> X86SimdFpResult {
        let (sign, _, _, _) = Self::x86_simd_fp_masks(format);
        if Self::x86_simd_fp_is_snan(first_bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(first_bits, format),
                status: 1,
            };
        }
        if Self::x86_simd_fp_is_snan(second_bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(second_bits, format),
                status: 1,
            };
        }

        let first_qnan = Self::x86_simd_fp_is_nan(first_bits, format);
        let second_qnan = Self::x86_simd_fp_is_nan(second_bits, format);
        let first_daz = Self::x86_simd_fp_apply_daz(first_bits, format, mxcsr);
        let second_daz = Self::x86_simd_fp_apply_daz(second_bits, format, mxcsr);
        let first = first_daz.bits;
        let second = second_daz.bits;
        let mut status = 0;
        if !second_qnan {
            status |= first_daz.status;
        }
        if !first_qnan {
            status |= second_daz.status;
        }

        let first_magnitude = first & !sign;
        let second_magnitude = second & !sign;
        let first_negative = first & sign != 0;
        let second_negative = second & sign != 0;
        let compare = imm & 3;
        let selected = if second_qnan {
            first
        } else if first_qnan {
            second
        } else if first_magnitude == 0 && second_magnitude == 0 && first_negative != second_negative
        {
            if compare & 1 == 0 { sign } else { 0 }
        } else if first_magnitude == second_magnitude
            && first_magnitude != 0
            && first_negative != second_negative
            && compare >= 2
        {
            if compare == 2 {
                sign | first_magnitude
            } else {
                first_magnitude
            }
        } else {
            let first_le_second = if first_negative != second_negative {
                first_negative
            } else if first_negative {
                first_magnitude >= second_magnitude
            } else {
                first_magnitude <= second_magnitude
            };
            match compare {
                0 => {
                    if first_le_second {
                        first
                    } else {
                        second
                    }
                }
                1 => {
                    if first_le_second {
                        second
                    } else {
                        first
                    }
                }
                2 => {
                    if first_magnitude <= second_magnitude {
                        first
                    } else {
                        second
                    }
                }
                _ => {
                    if first_magnitude <= second_magnitude {
                        second
                    } else {
                        first
                    }
                }
            }
        };
        let selected_magnitude = selected & !sign;
        let result_sign = match (imm >> 2) & 3 {
            0 => first & sign,
            1 => selected & sign,
            2 => 0,
            _ => sign,
        };
        X86SimdFpResult {
            bits: result_sign | selected_magnitude,
            status,
        }
    }

    pub(in crate::interpret) fn x86_simd_fixup_imm(
        dest_bits: u64,
        src_bits: u64,
        table_bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
        imm: u8,
    ) -> X86SimdFpResult {
        let (sign_mask, exponent_mask, fraction_mask, quiet_mask) = Self::x86_simd_fp_masks(format);
        // DAZ makes every number with an exponent of zero a zero. The SDM writes
        // 0.0 for it without a sign, and processors keep the one of the operand.
        // VFIXUPIMM never reports the denormal exception.
        let src = if mxcsr & (1 << 6) != 0 && src_bits & exponent_mask == 0 {
            src_bits & sign_mask
        } else {
            src_bits
        };
        let exponent = src & exponent_mask;
        let fraction = src & fraction_mask;
        let is_nan = exponent == exponent_mask && fraction != 0;
        let token = if is_nan {
            if fraction & quiet_mask != 0 { 0 } else { 1 }
        } else if exponent == 0 && fraction == 0 {
            2
        } else {
            let positive_one = match format.total_bits {
                32 => 0x3F80_0000,
                64 => 0x3FF0_0000_0000_0000,
                _ => unreachable!("VFIXUPIMM supports FP32 and FP64"),
            };
            if src == positive_one {
                3
            } else if exponent == exponent_mask && src & sign_mask != 0 {
                4
            } else if exponent == exponent_mask {
                5
            } else if src & sign_mask != 0 {
                6
            } else {
                7
            }
        };
        let response = ((table_bits >> (token * 4)) & 0x0F) as u8;
        let (
            positive_infinity,
            indefinite_nan,
            positive_half,
            positive_ninety,
            positive_pi_2,
            max_finite,
        ) = match format.total_bits {
            32 => (
                0x7F80_0000,
                0xFFC0_0000,
                0x3F00_0000,
                0x42B4_0000,
                0x3FC9_0FDB,
                0x7F7F_FFFF,
            ),
            64 => (
                0x7FF0_0000_0000_0000,
                0xFFF8_0000_0000_0000,
                0x3FE0_0000_0000_0000,
                0x4056_8000_0000_0000,
                0x3FF9_21FB_5444_2D18,
                0x7FEF_FFFF_FFFF_FFFF,
            ),
            _ => unreachable!("VFIXUPIMM supports FP32 and FP64"),
        };
        let positive_one = match format.total_bits {
            32 => 0x3F80_0000,
            64 => 0x3FF0_0000_0000_0000,
            _ => unreachable!(),
        };
        let bits = match response {
            0x0 => dest_bits,
            0x1 => src,
            // QNaN(tsrc). A number keeps its sign and its fraction as the payload.
            0x2 => src | exponent_mask | quiet_mask,
            0x3 => indefinite_nan,
            0x4 => sign_mask | positive_infinity,
            0x5 => positive_infinity,
            0x6 => (src & sign_mask) | positive_infinity,
            0x7 => sign_mask,
            0x8 => 0,
            0x9 => sign_mask | positive_one,
            0xA => positive_one,
            0xB => positive_half,
            0xC => positive_ninety,
            0xD => positive_pi_2,
            0xE => max_finite,
            0xF => sign_mask | max_finite,
            _ => unreachable!(),
        };
        let status = match token {
            1 if imm & (1 << 4) != 0 => 1 << 0,
            2 => u32::from(imm & (1 << 1) != 0) << 0 | u32::from(imm & (1 << 0) != 0) << 2,
            3 => u32::from(imm & (1 << 3) != 0) << 0 | u32::from(imm & (1 << 2) != 0) << 2,
            4 if imm & (1 << 5) != 0 => 1 << 0,
            5 if imm & (1 << 7) != 0 => 1 << 0,
            6 if imm & (1 << 6) != 0 => 1 << 0,
            _ => 0,
        };
        X86SimdFpResult { bits, status }
    }

    pub(in crate::interpret) fn x86_simd_exp2(
        bits: u64,
        format: X86SimdFpFormat,
    ) -> X86SimdFpResult {
        let (sign, exponent, _, _) = Self::x86_simd_fp_masks(format);
        let one = (format.bias as u64) << format.fraction_bits;
        if Self::x86_simd_fp_is_nan(bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(bits, format),
                status: u32::from(Self::x86_simd_fp_is_snan(bits, format)),
            };
        }
        if Self::x86_simd_fp_is_denormal(bits, format) || Self::x86_simd_fp_is_zero(bits, format) {
            // VEXP2 consumes every denormal encoding as +0 independently of
            // DAZ. Both signs of zero and every denormal therefore produce +1.
            return X86SimdFpResult {
                bits: one,
                status: 0,
            };
        }
        if Self::x86_simd_fp_is_infinite(bits, format) {
            return X86SimdFpResult {
                bits: if bits & sign != 0 { 0 } else { exponent },
                status: 0,
            };
        }

        // Apply Intel's finite-domain cutoffs before fixed-point conversion.
        // VEXP2 never emits a denormal result: values below the minimum normal
        // output are flushed to +0 independently of MXCSR.FTZ.
        match format.total_bits {
            32 if bits & sign == 0 && bits > 0x42FF_FFFF => {
                return X86SimdFpResult {
                    bits: exponent,
                    status: 1 << 3,
                };
            }
            32 if bits & sign != 0 && bits > 0xC2FC_0000 => {
                return X86SimdFpResult { bits: 0, status: 0 };
            }
            64 => {
                let biased_exponent = (bits & exponent) >> format.fraction_bits;
                if biased_exponent >= (format.bias + 10) as u64 {
                    return X86SimdFpResult {
                        bits: if bits & sign == 0 { exponent } else { 0 },
                        status: u32::from(bits & sign == 0) << 3,
                    };
                }
            }
            _ => {}
        }

        let input = match format.total_bits {
            32 => f64::from(f32::from_bits(bits as u32)),
            64 => f64::from_bits(bits),
            _ => unreachable!("VEXP2 supports FP32 and FP64"),
        };

        // Intel's reference algorithm decomposes x into a signed scale and a
        // 24-bit fixed-point fraction. Multiplication by 2^24 is exact for the
        // finite domain above; the conversion is explicitly round-to-nearest,
        // ties-to-even and is therefore independent of MXCSR.RC.
        let scaled = input * 16_777_216.0;
        let rounded = scaled.round_ties_even();
        let fixed = rounded as i64;
        let scale = (fixed >> 24) as i32;
        let exact_integer = rounded == scaled && fixed & 0xFF_FFFF == 0;
        let (mut significand, fraction_exponent) = if exact_integer {
            (1u64 << 63, 1023)
        } else {
            Self::x86_exp2_emulate_fraction(((fixed as u64) << 4) & 0x0FFF_FFFF)
        };

        let bits = match format.total_bits {
            32 => {
                let mut final_scale = scale + fraction_exponent + 127 - 1023;
                final_scale = final_scale.max(-25);
                while final_scale <= 0 {
                    final_scale += 1;
                    significand = (significand >> 1) | (significand & 1);
                }

                // Round the normalized fixed-point significand to binary32,
                // preserving a sticky bit while handling a carry-out.
                let increment = 1u64 << 39;
                let mut round_state = (significand >> 39) & 3;
                if significand & (increment - 1) != 0 {
                    round_state |= 2;
                }
                if round_state == 3 {
                    significand = significand.wrapping_add(increment);
                }
                if significand < increment {
                    final_scale += 1;
                    significand = (significand >> 1) | (1u64 << 63);
                }

                let result = significand >> 40;
                if result < (1 << 23) {
                    0
                } else if final_scale > 254 {
                    return X86SimdFpResult {
                        bits: exponent,
                        status: 1 << 3,
                    };
                } else {
                    ((final_scale as u64) << 23) | (result & 0x7F_FFFF)
                }
            }
            64 => {
                // VEXP2PD deliberately returns about 23 significant bits even
                // though the destination is binary64.
                let half_ulp = 1u64 << 39;
                let increment = if significand & (half_ulp - 1) != 0 || (significand >> 39) & 3 == 3
                {
                    half_ulp
                } else {
                    0
                };
                significand = significand.wrapping_add(increment) & !0xFF_FFFF_FFFF;
                let mut final_scale = scale + fraction_exponent;
                if significand == 0 {
                    significand = 1u64 << 63;
                    final_scale += 1;
                }
                final_scale = final_scale.max(-54);
                while final_scale <= 0 {
                    final_scale += 1;
                    significand = (significand >> 1) | (significand & 1);
                }

                let result = significand >> 11;
                if result < (1u64 << 52) {
                    0
                } else if final_scale > 2046 {
                    return X86SimdFpResult {
                        bits: exponent,
                        status: 1 << 3,
                    };
                } else {
                    ((final_scale as u64) << 52) | (result & 0xF_FFFF_FFFF_FFFF)
                }
            }
            _ => unreachable!(),
        };
        X86SimdFpResult { bits, status: 0 }
    }

    pub(in crate::interpret) fn x86_simd_recip14(
        bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
    ) -> X86SimdFpResult {
        let (sign_mask, exponent_mask, fraction_mask, quiet_mask) = Self::x86_simd_fp_masks(format);
        if Self::x86_simd_fp_is_nan(bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(bits, format),
                status: 0,
            };
        }
        if Self::x86_simd_fp_is_infinite(bits, format) {
            return X86SimdFpResult {
                bits: bits & sign_mask,
                status: 0,
            };
        }
        if Self::x86_simd_fp_is_zero(bits, format) {
            return X86SimdFpResult {
                bits: (bits & sign_mask) | exponent_mask,
                status: 0,
            };
        }

        let sign = bits & sign_mask;
        let magnitude = bits & !sign_mask;
        let ftz = mxcsr & (1 << 15) != 0;
        let daz = mxcsr & (1 << 6) != 0;
        let max_biased_exponent = (1u64 << format.exponent_bits) - 1;
        let hidden = 1u64 << format.fraction_bits;

        let mut result = if Self::x86_simd_fp_is_denormal(bits, format) {
            let small_denormal_threshold = 1u64 << (format.fraction_bits - 2);
            if daz || magnitude <= small_denormal_threshold {
                sign | exponent_mask
            } else {
                // Intel's reference normalizes large denormals recursively and
                // starts the reciprocal exponent one below the largest normal.
                let mut normalized = magnitude;
                let mut output_exponent = max_biased_exponent - 3;
                while normalized & hidden == 0 {
                    normalized <<= 1;
                    output_exponent += 1;
                }
                let normalized_fraction = normalized & fraction_mask;
                let base = if normalized_fraction == 0 {
                    (format.bias as u64) << format.fraction_bits
                } else {
                    Self::x86_recip14_normalized_base(normalized_fraction, format)
                };
                if base == (format.bias as u64) << format.fraction_bits {
                    output_exponent += 1;
                }
                sign | (output_exponent << format.fraction_bits) | (base & fraction_mask)
            }
        } else {
            let input_exponent = (magnitude & exponent_mask) >> format.fraction_bits;
            let fraction = magnitude & fraction_mask;
            if fraction == 0 {
                if input_exponent == max_biased_exponent - 1 {
                    // The exact reciprocal of the largest power of two is a
                    // denormal whose sole set bit equals the NaN quiet bit.
                    sign | quiet_mask
                } else {
                    let output_exponent = 2 * format.bias as u64 - input_exponent;
                    sign | (output_exponent << format.fraction_bits)
                }
            } else {
                let base = Self::x86_recip14_normalized_base(fraction, format);
                let significand = hidden | (base & fraction_mask);
                if input_exponent == max_biased_exponent - 1 {
                    sign | (significand >> 2)
                } else if input_exponent == max_biased_exponent - 2 {
                    sign | (significand >> 1)
                } else {
                    let output_exponent = 2 * format.bias as u64 - 1 - input_exponent;
                    sign | (output_exponent << format.fraction_bits) | (base & fraction_mask)
                }
            }
        };

        if ftz && result & exponent_mask == 0 && result & fraction_mask != 0 {
            result = sign;
        }
        X86SimdFpResult {
            bits: result,
            status: 0,
        }
    }

    pub(in crate::interpret) fn x86_recip14_normalized_base(
        fraction: u64,
        format: X86SimdFpFormat,
    ) -> u64 {
        let segment = (fraction >> (format.fraction_bits - 6)) as usize;
        let retained_fraction = fraction & !((1u64 << (format.fraction_bits - 16)) - 1);
        let center = ((2 * segment + 1) as u64) << (format.fraction_bits - 7);
        let delta = retained_fraction as i128 - center as i128;
        let denominator = 1i128 << (format.fraction_bits - 8);
        let (slope, free_term) = X86_RCP14_COEFFICIENTS[segment];
        let numerator = free_term as i128 * denominator - slope as i128 * delta;
        let significand = numerator >> (format.fraction_bits - 7);
        debug_assert!((1 << 16..=1 << 17).contains(&significand));
        if significand == 1 << 17 {
            (format.bias as u64) << format.fraction_bits
        } else {
            ((format.bias as u64 - 1) << format.fraction_bits)
                | ((significand as u64 - (1 << 16)) << (format.fraction_bits - 16))
        }
    }

    pub(in crate::interpret) fn x86_simd_rsqrt14(
        bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
    ) -> X86SimdFpResult {
        let (sign_mask, exponent_mask, fraction_mask, quiet_mask) = Self::x86_simd_fp_masks(format);
        if Self::x86_simd_fp_is_nan(bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(bits, format),
                status: 0,
            };
        }

        let sign = bits & sign_mask;
        let magnitude = bits & !sign_mask;
        if Self::x86_simd_fp_is_denormal(bits, format) && mxcsr & (1 << 6) != 0 {
            return X86SimdFpResult {
                bits: sign | exponent_mask,
                status: 0,
            };
        }
        if sign != 0 && magnitude != 0 {
            return X86SimdFpResult {
                bits: sign_mask | exponent_mask | quiet_mask,
                status: 0,
            };
        }
        if Self::x86_simd_fp_is_infinite(bits, format) {
            return X86SimdFpResult { bits: 0, status: 0 };
        }
        if Self::x86_simd_fp_is_zero(bits, format) {
            return X86SimdFpResult {
                bits: sign | exponent_mask,
                status: 0,
            };
        }

        let hidden = 1u64 << format.fraction_bits;
        let input_exponent = (magnitude & exponent_mask) >> format.fraction_bits;
        let (unbiased_exponent, fraction) = if input_exponent == 0 {
            let mut exponent = 1 - format.bias;
            let mut significand = magnitude & fraction_mask;
            while significand & hidden == 0 {
                significand <<= 1;
                exponent -= 1;
            }
            (exponent, significand & fraction_mask)
        } else {
            (
                input_exponent as i32 - format.bias,
                magnitude & fraction_mask,
            )
        };
        let odd_exponent = unbiased_exponent & 1 != 0;
        let base = if !odd_exponent && fraction == 0 {
            // Every exact even power of two recursively reaches 1.0, for
            // which Intel's reference specifies the exact result 1.0.
            (format.bias as u64) << format.fraction_bits
        } else {
            Self::x86_rsqrt14_normalized_base(fraction, odd_exponent, format)
        };
        let scale = if odd_exponent {
            (unbiased_exponent - 1) / 2
        } else {
            unbiased_exponent / 2
        };
        let scaled = base as i128 - scale as i128 * (1i128 << format.fraction_bits);
        debug_assert!((0..=u64::MAX as i128).contains(&scaled));
        X86SimdFpResult {
            bits: scaled as u64,
            status: 0,
        }
    }

    pub(in crate::interpret) fn x86_rsqrt14_normalized_base(
        fraction: u64,
        odd_exponent: bool,
        format: X86SimdFpFormat,
    ) -> u64 {
        let segment = (fraction >> (format.fraction_bits - 5)) as usize;
        let retained_fraction = fraction & !((1u64 << (format.fraction_bits - 15)) - 1);
        let center = ((2 * segment + 1) as u64) << (format.fraction_bits - 6);
        let delta = retained_fraction as i128 - center as i128;
        let denominator = 1i128 << format.fraction_bits;
        let coefficient = 2 * segment + usize::from(odd_exponent);
        let (slope, free_term) = X86_RSQRT14_COEFFICIENTS[coefficient];
        // Both reference branches reduce to the same scale: [1,2) multiplies
        // its slope by 2^8, while [2,4) multiplies by 2^7 and has twice the
        // centered significand displacement. Dividing by 2^19 and truncating
        // to 17 significant bits is therefore an integer division by 2^2.
        let numerator = free_term as i128 * denominator - 256 * slope as i128 * delta;
        let significand = numerator >> (format.fraction_bits + 2);
        debug_assert!((1 << 16..=1 << 17).contains(&significand));
        if significand == 1 << 17 {
            (format.bias as u64) << format.fraction_bits
        } else {
            ((format.bias as u64 - 1) << format.fraction_bits)
                | ((significand as u64 - (1 << 16)) << (format.fraction_bits - 16))
        }
    }

    pub(in crate::interpret) fn x86_simd_recip28(
        bits: u64,
        format: X86SimdFpFormat,
    ) -> X86SimdFpResult {
        let (sign, exponent, _, _) = Self::x86_simd_fp_masks(format);
        if Self::x86_simd_fp_is_nan(bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(bits, format),
                status: u32::from(Self::x86_simd_fp_is_snan(bits, format)),
            };
        }
        if Self::x86_simd_fp_is_denormal(bits, format) || Self::x86_simd_fp_is_zero(bits, format) {
            return X86SimdFpResult {
                bits: (bits & sign) | exponent,
                status: 1 << 2,
            };
        }
        if Self::x86_simd_fp_is_infinite(bits, format) {
            return X86SimdFpResult {
                bits: bits & sign,
                status: 0,
            };
        }

        let (_, _, fraction_mask, _) = Self::x86_simd_fp_masks(format);
        let biased_exponent = ((bits & exponent) >> format.fraction_bits) as i32;
        let input_scale = biased_exponent - format.bias;
        let fraction = bits & fraction_mask;
        let (significand, polynomial_exponent) = if fraction == 0 {
            (1u64 << 63, 1023)
        } else {
            let argument = match format.total_bits {
                32 => ((bits as u32).wrapping_shl(7) & 0x3FFF_FFFF) as u64,
                64 => (bits >> 22) & 0x3FFF_FFFF,
                _ => unreachable!("VRCP28 supports FP32 and FP64"),
            };
            Self::x86_approx28_emulate(argument, &X86_RCP28_COEFFICIENTS)
        };
        X86SimdFpResult {
            bits: Self::x86_approx28_finish(
                bits & sign,
                significand,
                polynomial_exponent,
                -input_scale,
                format,
            ),
            status: 0,
        }
    }

    pub(in crate::interpret) fn x86_simd_rsqrt28(
        bits: u64,
        format: X86SimdFpFormat,
    ) -> X86SimdFpResult {
        let (sign, exponent, _, _) = Self::x86_simd_fp_masks(format);
        if Self::x86_simd_fp_is_nan(bits, format) {
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(bits, format),
                status: u32::from(Self::x86_simd_fp_is_snan(bits, format)),
            };
        }
        if Self::x86_simd_fp_is_denormal(bits, format) || Self::x86_simd_fp_is_zero(bits, format) {
            return X86SimdFpResult {
                bits: (bits & sign) | exponent,
                status: 1 << 2,
            };
        }
        if bits & sign != 0 {
            return X86SimdFpResult {
                bits: match format.total_bits {
                    32 => 0xFFC0_0000,
                    64 => 0xFFF8_0000_0000_0000,
                    _ => unreachable!("VRSQRT28 supports FP32 and FP64"),
                },
                status: 1,
            };
        }
        if Self::x86_simd_fp_is_infinite(bits, format) {
            return X86SimdFpResult { bits: 0, status: 0 };
        }

        let (_, _, fraction_mask, _) = Self::x86_simd_fp_masks(format);
        let biased_exponent = ((bits & exponent) >> format.fraction_bits) as i32;
        let input_scale = biased_exponent - format.bias;
        let fraction = bits & fraction_mask;
        let exact_even_power = fraction == 0 && biased_exponent & 1 != 0;
        let (significand, polynomial_exponent) = if exact_even_power {
            (1u64 << 63, 1023)
        } else {
            let argument = match format.total_bits {
                32 => ((bits as u32).wrapping_shl(7) & 0x7FFF_FFFF) as u64,
                64 => (bits >> 22) & 0x7FFF_FFFF,
                _ => unreachable!("VRSQRT28 supports FP32 and FP64"),
            };
            Self::x86_approx28_emulate(argument, &X86_RSQRT28_COEFFICIENTS)
        };
        X86SimdFpResult {
            bits: Self::x86_approx28_finish(
                0,
                significand,
                polynomial_exponent,
                -(input_scale >> 1),
                format,
            ),
            status: 0,
        }
    }

    /// VEXP2 result bits of a binary64 or, unless `binary64`, binary32 element.
    pub fn x86_exp2_approx(bits: u64, binary64: bool) -> u64 {
        Self::x86_simd_exp2(bits, Self::x86_estimate_format(binary64)).bits
    }

    /// VRCP28 result bits, or VRSQRT28 result bits if `rsqrt`, of one element.
    pub fn x86_approx28(bits: u64, binary64: bool, rsqrt: bool) -> u64 {
        let format = Self::x86_estimate_format(binary64);
        if rsqrt {
            Self::x86_simd_rsqrt28(bits, format).bits
        } else {
            Self::x86_simd_recip28(bits, format).bits
        }
    }

    fn x86_estimate_format(binary64: bool) -> X86SimdFpFormat {
        if binary64 { X86_SIMD_F64 } else { X86_SIMD_F32 }
    }
}
