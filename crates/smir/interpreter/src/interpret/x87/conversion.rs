//! Rounding, format conversion and environment images.

use super::*;

impl SmirInterpreter {
    /// Round an unsigned integer divided by `2^shift` according to an x87 RC
    /// field. The final boolean reports an increment of the truncated
    /// magnitude, which is the x87 definition used for C1 on precision loss.
    pub(crate) fn x86_x87_round_shift(
        value: u128,
        shift: i32,
        rounding: u16,
        sign: bool,
    ) -> (u128, bool, bool) {
        if shift <= 0 {
            let left = (-shift) as u32;
            return (
                if left >= 128 {
                    u128::MAX
                } else {
                    value.checked_shl(left).unwrap_or(u128::MAX)
                },
                false,
                false,
            );
        }

        let (truncated, inexact, half_cmp) = if shift >= 128 {
            let half_bit = shift - 1;
            (
                0,
                value != 0,
                if half_bit >= 128 {
                    Ordering::Less
                } else {
                    value.cmp(&(1u128 << half_bit))
                },
            )
        } else {
            let shift = shift as u32;
            let remainder = value & ((1u128 << shift) - 1);
            (
                value >> shift,
                remainder != 0,
                remainder.cmp(&(1u128 << (shift - 1))),
            )
        };
        let increment = inexact
            && match rounding & 3 {
                0 => {
                    half_cmp == Ordering::Greater
                        || (half_cmp == Ordering::Equal && truncated & 1 != 0)
                }
                1 => sign,
                2 => !sign,
                3 => false,
                _ => unreachable!(),
            };
        (
            truncated.saturating_add(u128::from(increment)),
            inexact,
            increment,
        )
    }

    /// Narrow a supported x87 binary80 value to an IEEE interchange payload.
    /// This uses integer arithmetic exclusively, including gradual underflow,
    /// and therefore cannot inherit host floating-point rounding or exception
    /// state. `exponent_bits`/`fraction_bits` are `(8, 23)` or `(11, 52)`.
    pub(in crate::interpret) fn x86_x87_to_ieee(
        raw: &[u8; 10],
        exponent_bits: u32,
        fraction_bits: u32,
        rounding: u16,
    ) -> X87FloatConversion {
        let info = Self::x86_x87_raw_info(raw);
        let significand = u64::from_le_bytes(raw[..8].try_into().unwrap());
        let exponent_sign = u16::from_le_bytes(raw[8..].try_into().unwrap());
        let exponent = exponent_sign & 0x7FFF;
        let sign_bit = (info.sign as u64) << (exponent_bits + fraction_bits);
        let exponent_mask = (1u64 << exponent_bits) - 1;
        let fraction_mask = (1u64 << fraction_bits) - 1;

        if info.unsupported {
            return X87FloatConversion {
                bits: (1u64 << (exponent_bits + fraction_bits))
                    | (exponent_mask << fraction_bits)
                    | (1u64 << (fraction_bits - 1)),
                invalid: true,
                overflow: false,
                underflow: false,
                inexact: false,
                rounded_up: false,
            };
        }
        if info.nan {
            let payload = ((significand & 0x7FFF_FFFF_FFFF_FFFF) >> (63 - fraction_bits))
                | (1u64 << (fraction_bits - 1));
            return X87FloatConversion {
                bits: sign_bit | (exponent_mask << fraction_bits) | payload,
                invalid: info.signaling_nan,
                overflow: false,
                underflow: false,
                inexact: false,
                rounded_up: false,
            };
        }
        if exponent == 0x7FFF {
            return X87FloatConversion {
                bits: sign_bit | (exponent_mask << fraction_bits),
                invalid: false,
                overflow: false,
                underflow: false,
                inexact: false,
                rounded_up: false,
            };
        }
        if info.zero {
            return X87FloatConversion {
                bits: sign_bit,
                invalid: false,
                overflow: false,
                underflow: false,
                inexact: false,
                rounded_up: false,
            };
        }

        // True and pseudo-denormals both use the minimum binary80 exponent;
        // the explicit integer bit determines their leading-value exponent.
        let effective_exponent = if exponent == 0 { 1 } else { exponent };
        let extended_unbiased = effective_exponent as i32 - 16383;
        let highest = 63 - significand.leading_zeros() as i32;
        let value_exponent = extended_unbiased - 63 + highest;
        let target_bias = (1i32 << (exponent_bits - 1)) - 1;
        let minimum_normal_exponent = 1 - target_bias;
        let maximum_normal_exponent = target_bias;
        let precision = fraction_bits + 1;

        let overflow = |rounded_up: bool| {
            let infinity = match rounding & 3 {
                0 => true,
                1 => info.sign,
                2 => !info.sign,
                3 => false,
                _ => unreachable!(),
            };
            let magnitude = if infinity {
                exponent_mask << fraction_bits
            } else {
                ((exponent_mask - 1) << fraction_bits) | fraction_mask
            };
            X87FloatConversion {
                bits: sign_bit | magnitude,
                invalid: false,
                overflow: true,
                underflow: false,
                inexact: true,
                rounded_up,
            }
        };

        if value_exponent > maximum_normal_exponent {
            return overflow(match rounding & 3 {
                0 => true,
                1 => info.sign,
                2 => !info.sign,
                3 => false,
                _ => unreachable!(),
            });
        }

        if value_exponent >= minimum_normal_exponent {
            let shift = highest + 1 - precision as i32;
            let (mut rounded, inexact, increment) =
                Self::x86_x87_round_shift(significand as u128, shift, rounding, info.sign);
            let mut result_exponent = value_exponent;
            if rounded >= 1u128 << precision {
                rounded >>= 1;
                result_exponent += 1;
            }
            if result_exponent > maximum_normal_exponent {
                let infinity = match rounding & 3 {
                    0 => true,
                    1 => info.sign,
                    2 => !info.sign,
                    3 => false,
                    _ => unreachable!(),
                };
                if infinity {
                    return overflow(increment);
                }
                return X87FloatConversion {
                    bits: sign_bit | ((exponent_mask - 1) << fraction_bits) | fraction_mask,
                    invalid: false,
                    overflow: false,
                    underflow: false,
                    inexact: true,
                    rounded_up: increment,
                };
            }
            let fraction = (rounded as u64) & fraction_mask;
            return X87FloatConversion {
                bits: sign_bit
                    | ((result_exponent + target_bias) as u64) << fraction_bits
                    | fraction,
                invalid: false,
                overflow: false,
                underflow: false,
                inexact,
                rounded_up: increment,
            };
        }

        // Subnormal payload units are 2^(emin-fraction_bits). Divide the
        // binary80 integer significand by that unit, then round once.
        let shift = 63 + minimum_normal_exponent - fraction_bits as i32 - extended_unbiased;
        let (rounded, inexact, increment) =
            Self::x86_x87_round_shift(significand as u128, shift, rounding, info.sign);
        let (encoded_exponent, fraction) = if rounded >= 1u128 << fraction_bits {
            (1u64, 0u64)
        } else {
            (0u64, rounded as u64)
        };
        // The result is tiny if the value rounded to the precision of the
        // destination with an unbounded exponent is below the minimum normal
        // magnitude (SDM Vol. 1, 4.9.1.5).
        let (normal, _, _) = Self::x86_x87_round_shift(
            significand as u128,
            highest + 1 - precision as i32,
            rounding,
            info.sign,
        );
        let is_tiny = value_exponent + 1 < minimum_normal_exponent || normal < 1u128 << precision;
        X87FloatConversion {
            bits: sign_bit | (encoded_exponent << fraction_bits) | fraction,
            invalid: false,
            overflow: false,
            underflow: inexact && is_tiny,
            inexact,
            rounded_up: increment,
        }
    }

    /// Widen an IEEE binary32/binary64 payload into x87 double-extended
    /// precision without host floating-point conversion. Returns the raw
    /// binary80 value plus source SNaN and denormal classifications. SNaNs are
    /// quieted in the returned masked-response value.
    pub(crate) fn x86_x87_widen_ieee(
        bits: u64,
        exponent_bits: u32,
        fraction_bits: u32,
    ) -> ([u8; 10], bool, bool) {
        let sign = bits >> (exponent_bits + fraction_bits) & 1;
        let exponent_mask = (1u64 << exponent_bits) - 1;
        let fraction_mask = (1u64 << fraction_bits) - 1;
        let exponent = (bits >> fraction_bits) & exponent_mask;
        let fraction = bits & fraction_mask;
        let bias = (1i32 << (exponent_bits - 1)) - 1;
        let (significand, extended_exponent, signaling_nan, denormal) = if exponent == exponent_mask
        {
            let signaling_nan = fraction != 0 && fraction & (1 << (fraction_bits - 1)) == 0;
            let mut significand = (1u64 << 63) | (fraction << (63 - fraction_bits));
            if signaling_nan {
                significand |= 1u64 << 62;
            }
            (significand, 0x7FFF, signaling_nan, false)
        } else if exponent == 0 {
            if fraction == 0 {
                (0, 0, false, false)
            } else {
                let highest = 63 - fraction.leading_zeros();
                let unbiased = 1 - bias - fraction_bits as i32 + highest as i32;
                (
                    fraction << (63 - highest),
                    (unbiased + 16383) as u16,
                    false,
                    true,
                )
            }
        } else {
            (
                ((1u64 << fraction_bits) | fraction) << (63 - fraction_bits),
                (exponent as i32 - bias + 16383) as u16,
                false,
                false,
            )
        };
        let exponent_sign = extended_exponent | ((sign as u16) << 15);
        let mut raw = [0u8; 10];
        raw[..8].copy_from_slice(&significand.to_le_bytes());
        raw[8..].copy_from_slice(&exponent_sign.to_le_bytes());
        (raw, signaling_nan, denormal)
    }

    /// Return the architecturally rounded 80-bit encoding of an x87 load
    /// constant. Values were cross-checked byte-for-byte for all FCW.RC modes
    /// against an x86-64 execution probe. Every constant is positive, so RC=01
    /// (down) and RC=11 (truncate) select the lower neighbor, while RC=10 (up)
    /// selects the upper neighbor. FLD1 and FLDZ are exact.
    pub(crate) fn x86_x87_constant(constant: X86X87Constant, control_word: u16) -> [u8; 10] {
        let rc = (control_word >> 10) & 3;
        let (nearest, lower, upper, exponent): (u64, u64, u64, u16) = match constant {
            X86X87Constant::One => (
                0x8000_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x3FFF,
            ),
            X86X87Constant::Log2Ten => (
                0xD49A_784B_CD1B_8AFE,
                0xD49A_784B_CD1B_8AFE,
                0xD49A_784B_CD1B_8AFF,
                0x4000,
            ),
            X86X87Constant::Log2E => (
                0xB8AA_3B29_5C17_F0BC,
                0xB8AA_3B29_5C17_F0BB,
                0xB8AA_3B29_5C17_F0BC,
                0x3FFF,
            ),
            X86X87Constant::Pi => (
                0xC90F_DAA2_2168_C235,
                0xC90F_DAA2_2168_C234,
                0xC90F_DAA2_2168_C235,
                0x4000,
            ),
            X86X87Constant::Log10Two => (
                0x9A20_9A84_FBCF_F799,
                0x9A20_9A84_FBCF_F798,
                0x9A20_9A84_FBCF_F799,
                0x3FFD,
            ),
            X86X87Constant::LnTwo => (
                0xB172_17F7_D1CF_79AC,
                0xB172_17F7_D1CF_79AB,
                0xB172_17F7_D1CF_79AC,
                0x3FFE,
            ),
            X86X87Constant::Zero => (0, 0, 0, 0),
        };
        let significand = match rc {
            0 => nearest,
            1 | 3 => lower,
            2 => upper,
            _ => unreachable!(),
        };
        let mut raw = [0u8; 10];
        raw[..8].copy_from_slice(&significand.to_le_bytes());
        raw[8..].copy_from_slice(&exponent.to_le_bytes());
        raw
    }

    /// The exact binary80 encoding of `value` (every binary64 value is
    /// representable).
    pub fn x86_x87_from_f64(value: f64) -> [u8; 10] {
        Self::x86_x87_widen_ieee(value.to_bits(), 11, 52).0
    }

    /// `raw` rounded to the nearest binary64 value (ties to even), as FST
    /// m64fp stores it with round-to-nearest.
    pub fn x86_x87_to_f64(raw: &[u8; 10]) -> f64 {
        f64::from_bits(Self::x86_x87_to_ieee(raw, 11, 52, 0).bits)
    }

    pub fn x86_x87_environment_len(width: X86X87EnvWidth) -> usize {
        match width {
            X86X87EnvWidth::W16 => 14,
            X86X87EnvWidth::W32 => 28,
        }
    }

    /// Construct the protected-mode legacy x87 environment image used in
    /// 64-bit mode. Legacy formats save only 16 or 32 pointer-offset bits and
    /// do not preserve the upper halves of FIP/FDP. Segment selectors are not
    /// represented by SMIR and are stored as zero (the architecturally
    /// permitted value on processors that deprecate FCS/FDS).
    pub fn x86_x87_environment_image(
        state: &crate::context::X86X87State,
        width: X86X87EnvWidth,
    ) -> ([u8; 28], usize) {
        let mut image = [0u8; 28];
        match width {
            X86X87EnvWidth::W16 => {
                image[0..2].copy_from_slice(&state.control_word.to_le_bytes());
                image[2..4].copy_from_slice(&state.status_word.to_le_bytes());
                image[4..6].copy_from_slice(&state.tag_word.to_le_bytes());
                image[6..8].copy_from_slice(&(state.instr_ptr as u16).to_le_bytes());
                // 8:10 is FCS, which is modeled as zero.
                image[10..12].copy_from_slice(&(state.data_ptr as u16).to_le_bytes());
                // 12:14 is FDS, which is modeled as zero. The protected-mode
                // 16-bit format has no FOP field.
            }
            X86X87EnvWidth::W32 => {
                image[0..2].copy_from_slice(&state.control_word.to_le_bytes());
                image[4..6].copy_from_slice(&state.status_word.to_le_bytes());
                image[8..10].copy_from_slice(&state.tag_word.to_le_bytes());
                image[12..16].copy_from_slice(&(state.instr_ptr as u32).to_le_bytes());
                // 16:18 is FCS; FOP occupies bits 26:16 of this dword.
                image[18..20].copy_from_slice(&(state.last_opcode & 0x07FF).to_le_bytes());
                image[20..24].copy_from_slice(&(state.data_ptr as u32).to_le_bytes());
                // 24:26 is FDS and all remaining fields are reserved zero.
            }
        }
        (image, Self::x86_x87_environment_len(width))
    }

    pub fn restore_x86_x87_environment(
        state: &mut crate::context::X86X87State,
        image: &[u8],
        width: X86X87EnvWidth,
    ) {
        match width {
            X86X87EnvWidth::W16 => {
                state.control_word = u16::from_le_bytes(image[0..2].try_into().unwrap());
                state.status_word = u16::from_le_bytes(image[2..4].try_into().unwrap());
                state.tag_word = u16::from_le_bytes(image[4..6].try_into().unwrap());
                state.instr_ptr = u16::from_le_bytes(image[6..8].try_into().unwrap()) as u64;
                state.data_ptr = u16::from_le_bytes(image[10..12].try_into().unwrap()) as u64;
                // No FOP is present in the protected-mode 16-bit image; retain
                // the current opcode register rather than inventing a source.
            }
            X86X87EnvWidth::W32 => {
                state.control_word = u16::from_le_bytes(image[0..2].try_into().unwrap());
                state.status_word = u16::from_le_bytes(image[4..6].try_into().unwrap());
                state.tag_word = u16::from_le_bytes(image[8..10].try_into().unwrap());
                state.instr_ptr = u32::from_le_bytes(image[12..16].try_into().unwrap()) as u64;
                state.last_opcode = u16::from_le_bytes(image[18..20].try_into().unwrap()) & 0x07FF;
                state.data_ptr = u32::from_le_bytes(image[20..24].try_into().unwrap()) as u64;
            }
        }
        // The new masks decide which flags are pending, not ES of the image.
        state.update_error_summary();
    }

    pub fn x86_x87_state_image(
        state: &crate::context::X86X87State,
        width: X86X87EnvWidth,
    ) -> ([u8; 108], usize) {
        let (environment, environment_len) = Self::x86_x87_environment_image(state, width);
        let mut image = [0u8; 108];
        image[..environment_len].copy_from_slice(&environment[..environment_len]);
        // Unlike the full tag word, register payloads are serialized in
        // logical ST(0)..ST(7) order relative to the saved TOP.
        for logical in 0..8u8 {
            let physical = state.physical_index(logical);
            let offset = environment_len + logical as usize * 10;
            image[offset..offset + 10].copy_from_slice(&state.regs[physical]);
        }
        (image, environment_len + 80)
    }

    pub fn restore_x86_x87_state(
        state: &mut crate::context::X86X87State,
        image: &[u8],
        width: X86X87EnvWidth,
    ) {
        let environment_len = Self::x86_x87_environment_len(width);
        Self::restore_x86_x87_environment(state, &image[..environment_len], width);
        for logical in 0..8u8 {
            let physical = state.physical_index(logical);
            let offset = environment_len + logical as usize * 10;
            state.regs[physical].copy_from_slice(&image[offset..offset + 10]);
        }
    }
}
