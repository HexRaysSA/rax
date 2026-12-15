//! Exact significands and the shared rounding step for binary32 and binary64.
//! The low bit of a finite value has weight 2^exponent. A sticky bit denotes
//! a nonzero residual below that bit, always in the direction of larger magnitude.

use super::{FpStatus, USR_FPINPF, USR_FPOVFF, USR_FPUNFF};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Rounding {
    NearestEven,
    TowardZero,
    Down,
    Up,
}

impl Rounding {
    pub(super) fn from_usr(usr: u32) -> Self {
        match (usr >> 22) & 3 {
            0 => Self::NearestEven,
            1 => Self::TowardZero,
            2 => Self::Down,
            _ => Self::Up,
        }
    }

    pub(super) fn outward(self, negative: bool) -> bool {
        matches!((self, negative), (Self::Up, false) | (Self::Down, true))
    }

    /// Divide by 2^shift and round the magnitude once. A shift larger than
    /// the accumulator width can still produce one unit in a directed mode.
    pub(super) fn shift(
        self,
        negative: bool,
        value: u128,
        shift: u32,
        sticky: bool,
    ) -> (u128, bool) {
        let kept = value.checked_shr(shift).unwrap_or(0);
        let half = shift
            .checked_sub(1)
            .and_then(|n| 1u128.checked_shl(n))
            .unwrap_or(0);
        let guard = value & half != 0;
        let below = sticky || (shift != 0 && value & half.wrapping_sub(1) != 0);
        let inexact = guard || below;
        let increment = match self {
            Self::NearestEven => guard && (below || kept & 1 != 0),
            _ => inexact && self.outward(negative),
        };
        (kept + u128::from(increment), inexact)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Format {
    pub sign: u64,
    pub inf: u64,
    pub fraction: u32,
    pub bias: i32,
}

pub(crate) const HALF: Format = Format {
    sign: 0x8000,
    inf: 0x7c00,
    fraction: 10,
    bias: 15,
};
pub(crate) const SINGLE: Format = Format {
    sign: 0x8000_0000,
    inf: 0x7f80_0000,
    fraction: 23,
    bias: 127,
};
pub(crate) const DOUBLE: Format = Format {
    sign: 0x8000_0000_0000_0000,
    inf: 0x7ff0_0000_0000_0000,
    fraction: 52,
    bias: 1023,
};

#[derive(Clone, Copy)]
pub(super) struct Finite {
    pub negative: bool,
    pub significand: u128,
    pub exponent: i32,
}

impl Format {
    pub fn magnitude(self, raw: u64) -> u64 {
        raw & (self.sign - 1)
    }

    pub fn nan(self) -> u64 {
        self.sign | (self.sign - 1)
    }

    pub fn signaling(self, raw: u64) -> bool {
        self.magnitude(raw) > self.inf && raw & (1 << (self.fraction - 1)) == 0
    }

    /// Decode finite inputs after the caller has handled NaNs and infinities.
    pub(super) fn finite(self, raw: u64) -> Finite {
        let exp = ((raw & self.inf) >> self.fraction) as i32;
        let hidden = 1u64 << self.fraction;
        let fraction = raw & (hidden - 1);
        Finite {
            negative: raw & self.sign != 0,
            significand: u128::from(if exp == 0 {
                fraction
            } else {
                fraction | hidden
            }),
            exponent: exp.max(1) - self.bias - self.fraction as i32,
        }
    }

    pub fn sign_bit(self, negative: bool) -> u64 {
        if negative { self.sign } else { 0 }
    }

    /// IEEE exact cancellation produces -0 only in round-down mode.
    /// Two equal-sign zeros always retain their common sign.
    pub fn zero_sum(self, left: bool, right: bool, status: &FpStatus) -> u64 {
        self.sign_bit(if left == right {
            left
        } else {
            status.mode == Rounding::Down
        })
    }

    pub(super) fn round(self, value: Finite, sticky: bool, status: &mut FpStatus) -> u64 {
        let Finite {
            negative,
            significand,
            exponent,
        } = value;
        let sign = self.sign_bit(negative);
        if significand == 0 && !sticky {
            return sign;
        }

        // Do the precision and subnormal shifts together, avoiding a second
        // rounding at the smallest normal. Detect tininess before rounding.
        let mut top = 127 - significand.leading_zeros() as i32 + exponent;
        let min_normal = 1 - self.bias;
        let tiny = top < min_normal;
        let low = top.max(min_normal) - self.fraction as i32;
        let shift = low - exponent;
        let (mut rounded, inexact) = if shift < 0 {
            // A left shift is bounded by the number of fraction bits.
            (significand << (-shift as u32), sticky)
        } else {
            status
                .mode
                .shift(negative, significand, shift as u32, sticky)
        };
        if inexact {
            status.flags |= USR_FPINPF;
            if tiny {
                status.flags |= USR_FPUNFF;
            }
        }
        if tiny {
            // A carry to the first exponent bit is the smallest normal.
            return sign | rounded as u64;
        }
        if rounded >= 2u128 << self.fraction {
            rounded >>= 1;
            top += 1;
        }
        if top > self.bias {
            status.flags |= USR_FPOVFF | USR_FPINPF;
            let infinite = status.mode == Rounding::NearestEven || status.mode.outward(negative);
            return sign | if infinite { self.inf } else { self.inf - 1 };
        }
        let biased = (top + self.bias) as u64;
        let fraction = (rounded as u64) & ((1u64 << self.fraction) - 1);
        sign | (biased << self.fraction) | fraction
    }
}

impl Finite {
    /// At most 53 bits per operand, or 48 for a binary32 product. Align
    /// to 126 bits, leaving a carry and a sign bit for signed addition.
    /// Only the smaller exponent can have a discarded tail. If that tail
    /// opposes the sum, decrement the retained magnitude before rounding.
    pub fn add(self, other: Self) -> (Self, bool) {
        if self.significand == 0 {
            return (other, false);
        }
        if other.significand == 0 {
            return (self, false);
        }
        let exponent = self.exponent.max(other.exponent) - 73;
        let split = |v: Self| {
            let shift = v.exponent - exponent;
            let (magnitude, remainder) = if shift >= 0 {
                (v.significand << shift, false)
            } else {
                let right = -shift as u32;
                let kept = v.significand.checked_shr(right).unwrap_or(0);
                let tail = kept.checked_shl(right).unwrap_or(0) != v.significand;
                (kept, tail)
            };
            let signed = if v.negative {
                -(magnitude as i128)
            } else {
                magnitude as i128
            };
            (signed, remainder)
        };
        let (a, ar) = split(self);
        let (b, br) = split(other);
        let sum = a + b;
        let negative = sum < 0;
        let opposite = (ar && negative != self.negative) || (br && negative != other.negative);
        // A nonzero residual requires an exponent gap of at least 74 bits.
        // Such operands cannot cancel in the aligned 53-bit input range.
        let significand = sum.unsigned_abs() - u128::from(opposite);
        (
            Self {
                negative,
                significand,
                exponent,
            },
            ar || br,
        )
    }
}
