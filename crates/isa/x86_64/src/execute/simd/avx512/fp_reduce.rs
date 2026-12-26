//! VREDUCE of one element.
//!
//! Intel SDM Vol. 2C, VREDUCEPD: the result is the source minus the source
//! rounded to imm8[7:4] fraction bits. Both steps use the rounding mode that
//! imm8[2:0] selects, so the difference is not always exact and the sign of a
//! zero result depends on the mode.

const MXCSR_DAZ: u32 = 1 << 6;
const MXCSR_FTZ: u32 = 1 << 15;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rounding {
    Nearest,
    Down,
    Up,
    TowardZero,
}

impl Rounding {
    fn selected(imm: u8, mxcsr: u32) -> Self {
        let control = if imm & 4 != 0 {
            mxcsr >> 13
        } else {
            u32::from(imm)
        };
        match control & 3 {
            0 => Rounding::Nearest,
            1 => Rounding::Down,
            2 => Rounding::Up,
            _ => Rounding::TowardZero,
        }
    }

    /// Whether a discarded part increments the magnitude of a value.
    fn increments(self, negative: bool, odd: bool, against_half: std::cmp::Ordering) -> bool {
        use std::cmp::Ordering::{Equal, Greater};

        match self {
            Rounding::Nearest => against_half == Greater || (against_half == Equal && odd),
            Rounding::Down => negative,
            Rounding::Up => !negative,
            Rounding::TowardZero => false,
        }
    }
}

/// Reduces a zero, finite or infinite element. The caller resolves NaNs.
pub(super) fn fp_reduce_bits(bits: u64, elem_size: usize, imm: u8, mxcsr: u32) -> u64 {
    let (fraction_bits, exponent_bits) = match elem_size {
        2 => (10, 5),
        4 => (23, 8),
        8 => (52, 11),
        _ => return bits,
    };
    let sign = 1u64 << (fraction_bits + exponent_bits);
    let hidden = 1u64 << fraction_bits;
    let infinity = sign - hidden;
    let bias = (1i32 << (exponent_bits - 1)) - 1;

    let magnitude = bits & (sign - 1);
    if magnitude == infinity {
        return 0;
    }
    let rounding = Rounding::selected(imm, mxcsr);
    let exact_zero = if rounding == Rounding::Down { sign } else { 0 };
    // FP16 arithmetic ignores DAZ and FTZ.
    let denormal_is_zero = elem_size != 2 && mxcsr & MXCSR_DAZ != 0;
    if magnitude == 0 || (denormal_is_zero && magnitude < hidden) {
        return exact_zero;
    }

    // |source| = significand * 2^exponent
    let negative = bits & sign != 0;
    let (significand, exponent) = match magnitude >> fraction_bits {
        0 => (magnitude, 1 - bias - fraction_bits as i32),
        biased => (
            magnitude & (hidden - 1) | hidden,
            biased as i32 - bias - fraction_bits as i32,
        ),
    };
    let grid = -i32::from(imm >> 4);
    if exponent >= grid {
        return exact_zero;
    }

    // Units of 2^exponent in one grid step.
    let shift = (grid - exponent) as u32;
    let (kept, discarded) = if shift < 64 {
        (significand >> shift, significand & ((1 << shift) - 1))
    } else {
        (0, significand)
    };
    if discarded == 0 {
        return exact_zero;
    }
    let against_half = if shift <= 64 {
        discarded.cmp(&(1 << (shift - 1)))
    } else {
        std::cmp::Ordering::Less
    };
    let format = Format {
        fraction_bits,
        bias,
        rounding,
    };
    let (result_negative, result) = if rounding.increments(negative, kept & 1 != 0, against_half) {
        // The grid value has the larger magnitude, so the difference has the
        // opposite sign.
        let (difference, exponent) = grid_step_minus(discarded, shift, exponent);
        let negative = !negative;
        (negative, format.encode(negative, difference, exponent))
    } else {
        let discarded = u128::from(discarded);
        (negative, format.encode(negative, discarded, exponent))
    };
    let result_sign = if result_negative { sign } else { 0 };
    if elem_size != 2 && mxcsr & MXCSR_FTZ != 0 && result < hidden {
        return result_sign;
    }
    result_sign | result
}

/// `2^shift - part` in units of `2^exponent`, with the exponent of the result.
/// A difference that needs more than 127 bits is truncated, and its lowest bit
/// records that bits were lost.
fn grid_step_minus(part: u64, shift: u32, exponent: i32) -> (u128, i32) {
    const WIDTH: u32 = 126;

    if shift <= WIDTH {
        return ((1 << shift) - u128::from(part), exponent);
    }
    let excess = shift - WIDTH;
    let whole = part.checked_shr(excess).unwrap_or(0);
    let lost = excess >= 64 || part & ((1 << excess) - 1) != 0;
    let difference = (1 << WIDTH) - u128::from(whole);
    let difference = if lost {
        (difference - 1) | 1
    } else {
        difference
    };
    (difference, exponent + excess as i32)
}

struct Format {
    fraction_bits: u32,
    bias: i32,
    rounding: Rounding,
}

impl Format {
    /// Encodes `magnitude * 2^exponent`, which is below 2 in every format.
    fn encode(&self, negative: bool, magnitude: u128, exponent: i32) -> u64 {
        let top = u128::BITS - 1 - magnitude.leading_zeros();
        // Exponent of the lowest significand bit of the result.
        let smallest = 1 - self.bias - self.fraction_bits as i32;
        let lowest = (exponent + top as i32 - self.fraction_bits as i32).max(smallest);
        let significand = if lowest <= exponent {
            (magnitude as u64) << (exponent - lowest)
        } else {
            let shift = (lowest - exponent) as u32;
            let kept = (magnitude >> shift) as u64;
            let discarded = magnitude & ((1 << shift) - 1);
            let against_half = discarded.cmp(&(1 << (shift - 1)));
            let increment = discarded != 0
                && self
                    .rounding
                    .increments(negative, kept & 1 != 0, against_half);
            kept + u64::from(increment)
        };
        // The hidden bit of a normal significand and a carry out of the
        // significand both increment the exponent field.
        (((lowest - smallest) as u64) << self.fraction_bits) + significand
    }
}

#[cfg(test)]
mod tests {
    use super::fp_reduce_bits;

    const NEAREST: u8 = 0;
    const DOWN: u8 = 1;
    const UP: u8 = 2;
    const TOWARD_ZERO: u8 = 3;

    fn reduce(value: f32, fraction: u8, rounding: u8) -> f32 {
        let imm = fraction << 4 | rounding;
        f32::from_bits(fp_reduce_bits(value.to_bits().into(), 4, imm, 0x1F80) as u32)
    }

    #[test]
    fn sign_of_an_exact_difference_follows_the_rounding_mode() {
        for value in [0.0f32, -0.0, 1.0, -3.0, 1.0e30] {
            for (rounding, expected) in
                [(NEAREST, 0), (DOWN, 0x8000_0000), (UP, 0), (TOWARD_ZERO, 0)]
            {
                assert_eq!(reduce(value, 0, rounding).to_bits(), expected, "{value}");
            }
        }
        assert_eq!(fp_reduce_bits(0x7f80_0000, 4, DOWN, 0x1F80), 0);
        assert_eq!(fp_reduce_bits(0xff80_0000, 4, DOWN, 0x1F80), 0);
    }

    #[test]
    fn exact_remainders() {
        for (value, fraction, rounding, expected) in [
            (1.75f32, 0, NEAREST, -0.25f32),
            (1.75, 0, DOWN, 0.75),
            (1.75, 0, UP, -0.25),
            (-1.75, 0, TOWARD_ZERO, -0.75),
            (-1.75, 0, UP, -0.75),
            (-1.75, 0, DOWN, 0.25),
            (0.5, 0, NEAREST, 0.5),
            (1.5, 0, NEAREST, -0.5),
            (1.6875, 2, NEAREST, -0.0625),
            (1.6875, 3, DOWN, 0.0625),
        ] {
            assert_eq!(
                reduce(value, fraction, rounding),
                expected,
                "{value} {rounding}"
            );
        }
    }

    #[test]
    fn inexact_difference_uses_the_selected_rounding_mode() {
        // 2^-149 - 1 lies between -1 and the next value toward zero.
        assert_eq!(fp_reduce_bits(1, 4, UP, 0x1F80), 0xbf7f_ffff);
        assert_eq!(fp_reduce_bits(0x8000_0001, 4, DOWN, 0x1F80), 0x3f7f_ffff);
        // The same with the mode of MXCSR.
        assert_eq!(fp_reduce_bits(1, 4, 4, 0x1F80 | 2 << 13), 0xbf7f_ffff);
        assert_eq!(
            fp_reduce_bits(1, 8, UP, 0x1F80),
            (-1.0f64).to_bits() - 1,
            "2^-1074 - 1"
        );
        let tiny = 2.0f64.powi(-300).to_bits();
        assert_eq!(
            fp_reduce_bits(tiny, 8, 0xF0 | UP, 0x1F80),
            (-(2.0f64.powi(-15))).to_bits() - 1
        );
    }

    #[test]
    fn denormal_controls() {
        let daz = 0x1F80 | super::MXCSR_DAZ;
        let ftz = 0x1F80 | super::MXCSR_FTZ;
        assert_eq!(fp_reduce_bits(1, 4, UP, daz), 0);
        assert_eq!(fp_reduce_bits(1, 4, DOWN, daz), 0x8000_0000);
        assert_eq!(
            fp_reduce_bits(0x8000_0001, 4, TOWARD_ZERO, ftz),
            0x8000_0000
        );
        assert_eq!(
            fp_reduce_bits(0x8000_0001, 4, TOWARD_ZERO, 0x1F80),
            0x8000_0001
        );
        // FP16 ignores both controls.
        assert_eq!(fp_reduce_bits(1, 2, DOWN, daz | ftz), 1);
    }

    /// The f64 difference is exact for these FP16 and FP32 sources.
    #[test]
    fn matches_exact_arithmetic_on_a_sweep() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let value = f32::from_bits((state as u32 & 0x87ff_ffff) | 0x3800_0000);
            let imm = (state >> 40) as u8 & 0xF3;
            let scale = f64::from(1u32 << (imm >> 4));
            let wide = f64::from(value) * scale;
            let grid = match imm & 3 {
                0 => wide.round_ties_even(),
                1 => wide.floor(),
                2 => wide.ceil(),
                _ => wide.trunc(),
            };
            let expected = f64::from(value) - grid / scale;
            if expected == 0.0 || f64::from(expected as f32) != expected {
                continue;
            }
            let result = fp_reduce_bits(value.to_bits().into(), 4, imm, 0x1F80);
            assert_eq!(
                result as u32,
                (expected as f32).to_bits(),
                "{value} imm={imm:#04x}"
            );
        }
    }
}
