//! Arm FPRoundInt for binary16/binary32/binary64 with explicit control and sticky flags.
use super::{FpRoundMode, SmirInterpreter, X86_SIMD_F32, X86_SIMD_F64};
impl SmirInterpreter {
    pub fn arm_eval_round_integral(
        raw: u64,
        double: bool,
        mode: FpRoundMode,
        exact: bool,
        control: u32,
    ) -> (u64, u32) {
        Self::arm_eval_round_integral_format(
            raw,
            if double { X86_SIMD_F64 } else { X86_SIMD_F32 },
            mode,
            exact,
            control,
        )
    }
    pub fn arm_eval_half_round_integral(
        raw: u16,
        mode: FpRoundMode,
        exact: bool,
        control: u32,
    ) -> (u16, u32) {
        let (bits, status) = Self::arm_eval_round_integral_format(
            u64::from(raw),
            super::X86_SIMD_F16,
            mode,
            exact,
            super::format::half_control(control),
        );
        (bits as u16, status)
    }
    pub(super) fn arm_eval_round_integral_format(
        mut raw: u64,
        format: super::X86SimdFpFormat,
        mode: FpRoundMode,
        exact: bool,
        control: u32,
    ) -> (u64, u32) {
        let (sign, ..) = Self::x86_simd_fp_masks(format);
        if let Some(nan) = Self::arm_select_nan(&[raw], format, control) {
            return nan;
        }
        let input_status = Self::arm_flush_operands([&mut raw], format, control);
        if Self::x86_simd_fp_is_infinite(raw, format) || raw & !sign == 0 {
            return (raw, input_status);
        }
        let value = Self::x86_simd_fp_decode(raw, format);
        if value.exponent >= 0 {
            return (raw, 0);
        }
        // Fractional binary16/binary32/binary64 magnitudes are <2^10/<2^23/<2^52.
        // Their rounded integer, including a carry, therefore fits signed 64 bits.
        let (integer, status) =
            Self::arm_eval_fp_to_fixed_format(raw, format, true, 64, 0, mode, control);
        debug_assert_eq!(status & 1, 0);
        let (result, additional) = Self::arm_round_arithmetic(
            raw & sign != 0,
            u128::from((integer as i64).unsigned_abs()),
            0,
            false,
            format,
            FpRoundMode::RoundTowardZero,
            control,
        );
        debug_assert_eq!(additional, 0);
        (result, if exact { status } else { status & !(1 << 4) })
    }
}
