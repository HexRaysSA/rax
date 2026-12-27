//! `VMINMAX`, the minimum and maximum operations of IEEE 754-2019.

use super::*;

impl SmirInterpreter {
    /// `minmax` of the AVX10.2 specification (361050-001, section 5, figure 5.9).
    pub(in crate::interpret) fn x86_simd_minmax(
        first_bits: u64,
        second_bits: u64,
        format: X86SimdFpFormat,
        mxcsr: u32,
        imm: u8,
    ) -> X86SimdFpResult {
        const DAZ: u32 = 1 << 6;
        const INVALID: u32 = 1;
        let (sign, ..) = Self::x86_simd_fp_masks(format);
        // The FP16 forms ignore DAZ.
        let mxcsr = if format.total_bits == 16 {
            mxcsr & !DAZ
        } else {
            mxcsr
        };
        let is_nan = |bits| Self::x86_simd_fp_is_nan(bits, format);
        let is_signaling = |bits| Self::x86_simd_fp_is_snan(bits, format);
        let first_nan = is_nan(first_bits);
        let second_nan = is_nan(second_bits);
        let first = Self::x86_simd_fp_apply_daz(first_bits, format, mxcsr);
        let second = Self::x86_simd_fp_apply_daz(second_bits, format, mxcsr);
        let status = if is_signaling(first_bits) || is_signaling(second_bits) {
            INVALID
        } else if first_nan || second_nan {
            0
        } else {
            first.status | second.status
        };

        let returns_number = imm & 0x10 != 0 && first_nan != second_nan;
        if (first_nan || second_nan) && !returns_number {
            // A signaling NaN comes before a quiet one.
            let selects_first =
                is_signaling(first_bits) || (first_nan && !is_signaling(second_bits));
            let nan = if selects_first {
                first_bits
            } else {
                second_bits
            };
            return X86SimdFpResult {
                bits: Self::x86_simd_fp_quiet_nan(nan, format),
                status,
            };
        }

        let (first, second) = (first.bits, second.bits);
        // A negative operand is smaller than a positive one of the same magnitude,
        // also if both are zeros.
        let magnitude = |bits: u64| (bits & !sign) as i64;
        let value = |bits: u64| {
            if bits & sign != 0 {
                -1 - magnitude(bits)
            } else {
                magnitude(bits)
            }
        };
        let first_is_smaller = if imm & 2 == 0 {
            value(first) <= value(second)
        } else {
            (magnitude(first), value(first)) <= (magnitude(second), value(second))
        };
        let selects_maximum = imm & 1 != 0;
        let selected = if first_nan {
            second
        } else if second_nan || first_is_smaller != selects_maximum {
            first
        } else {
            second
        };
        let bits = match imm >> 2 & 3 {
            0 if !first_nan => (selected & !sign) | (first & sign),
            2 => selected & !sign,
            3 => selected | sign,
            _ => selected,
        };
        X86SimdFpResult { bits, status }
    }
}
