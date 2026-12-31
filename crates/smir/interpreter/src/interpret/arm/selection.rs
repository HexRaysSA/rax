//! Arm scalar FPCompare and FPMaxNum/FPMinNum with bit-preserving classification.
use super::format::{ALTERNATE_HANDLING, FLUSH};
use super::{SmirInterpreter, X86_SIMD_F32, X86_SIMD_F64};
use std::cmp::Ordering;

fn ordered(first: u64, second: u64, sign: u64) -> Ordering {
    if first == second || (first & !sign == 0 && second & !sign == 0) {
        Ordering::Equal
    } else if (first ^ second) & sign != 0 {
        if first & sign != 0 {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    } else if first & sign == 0 {
        first.cmp(&second)
    } else {
        second.cmp(&first)
    }
}

impl SmirInterpreter {
    pub fn arm_eval_minmax(
        first: u64,
        second: u64,
        double: bool,
        maximum: bool,
        number: bool,
        control: u32,
    ) -> (u64, u32) {
        Self::arm_eval_minmax_format(
            first,
            second,
            if double { X86_SIMD_F64 } else { X86_SIMD_F32 },
            maximum,
            number,
            control,
        )
    }
    pub fn arm_eval_half_minmax(
        first: u16,
        second: u16,
        maximum: bool,
        number: bool,
        control: u32,
    ) -> (u16, u32) {
        let (bits, status) = Self::arm_eval_minmax_format(
            u64::from(first),
            u64::from(second),
            super::X86_SIMD_F16,
            maximum,
            number,
            super::format::half_control(control),
        );
        (bits as u16, status)
    }
    pub(super) fn arm_eval_minmax_format(
        mut first: u64,
        mut second: u64,
        format: super::X86SimdFpFormat,
        maximum: bool,
        number: bool,
        control: u32,
    ) -> (u64, u32) {
        let mut status = Self::arm_flush_operands([&mut first, &mut second], format, control);
        let (sign, exponent, fraction, _) = Self::x86_simd_fp_masks(format);
        let nan1 = Self::x86_simd_fp_is_nan(first, format);
        let nan2 = Self::x86_simd_fp_is_nan(second, format);
        let zeros = first & !sign == 0 && second & !sign == 0;
        if control & ALTERNATE_HANDLING != 0 && !number && (nan1 || nan2 || zeros) {
            // FPMax and FPMin give their second operand for NaNs and zeros.
            return (second, status | u32::from(nan1 || nan2));
        }
        let snan1 = Self::x86_simd_fp_is_snan(first, format);
        let snan2 = Self::x86_simd_fp_is_snan(second, format);
        // A single quiet NaN is replaced by the non-selecting infinity;
        // signaling NaNs still propagate through FPProcessNaNs and raise IOC.
        // With FPCR.AH two NaNs keep their order.
        let ordered_nans = control & ALTERNATE_HANDLING != 0 && nan1 && nan2;
        let quiet1 = nan1 && !snan1 && !ordered_nans;
        let quiet2 = nan2 && !snan2 && !ordered_nans;
        let identity = exponent | if maximum { sign } else { 0 };
        if number && quiet1 && !quiet2 {
            first = identity;
        }
        if number && quiet2 && !quiet1 {
            second = identity;
        }
        let inputs = [first, second];
        if let Some((nan, raised)) = Self::arm_select_nan(&inputs, format, control) {
            return (nan, status | raised);
        }
        status |= Self::arm_denormal_status(&inputs, format, control);
        if zeros {
            return (
                if maximum {
                    (first & second) & sign
                } else {
                    (first | second) & sign
                },
                status,
            );
        }
        let order = ordered(first, second, sign);
        let selected =
            if (maximum && order == Ordering::Greater) || (!maximum && order == Ordering::Less) {
                first
            } else {
                second
            };
        if selected & exponent == 0 && selected & fraction != 0 {
            // FPRound of a denormal number, which only FPCR.AH leaves among the
            // operands of a CPU that flushes. FPMax and FPMin then clear FZ.
            if number && control & FLUSH != 0 {
                return (selected & sign, status | 1 << 3 | 1 << 4);
            }
            if control & (1 << 11) != 0 {
                status |= 1 << 3;
            }
        }
        (selected, status)
    }

    pub fn arm_eval_compare(
        first: u64,
        second: u64,
        double: bool,
        signal_all_nans: bool,
        control: u32,
    ) -> (u32, u32) {
        Self::arm_eval_compare_format(
            first,
            second,
            if double { X86_SIMD_F64 } else { X86_SIMD_F32 },
            signal_all_nans,
            control,
        )
    }
    pub fn arm_eval_half_compare(
        first: u16,
        second: u16,
        signal_all_nans: bool,
        control: u32,
    ) -> (u32, u32) {
        Self::arm_eval_compare_format(
            u64::from(first),
            u64::from(second),
            super::X86_SIMD_F16,
            signal_all_nans,
            super::format::half_control(control),
        )
    }
    pub(super) fn arm_eval_compare_format(
        mut first: u64,
        mut second: u64,
        format: super::X86SimdFpFormat,
        signal_all_nans: bool,
        control: u32,
    ) -> (u32, u32) {
        let mut status = Self::arm_flush_operands([&mut first, &mut second], format, control);
        if Self::x86_simd_fp_is_nan(first, format) || Self::x86_simd_fp_is_nan(second, format) {
            status |= u32::from(
                signal_all_nans
                    || Self::x86_simd_fp_is_snan(first, format)
                    || Self::x86_simd_fp_is_snan(second, format),
            );
            return (3 << 28, status);
        }
        status |= Self::arm_denormal_status(&[first, second], format, control);
        let (sign, _, _, _) = Self::x86_simd_fp_masks(format);
        let flags = match ordered(first, second, sign) {
            Ordering::Equal => 6,
            Ordering::Less => 8,
            Ordering::Greater => 2,
        };
        (flags << 28, status)
    }
}
