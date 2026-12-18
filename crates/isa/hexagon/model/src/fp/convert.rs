//! Scalar conversions. Both integer bounds and exact input magnitudes stay
//! in integer form, including the last representable values below 2^63/2^64.

use super::round::{Finite, Format, Rounding};
use super::{FpStatus, USR_FPINPF, USR_FPINVF};

impl Format {
    pub fn from_integer(self, value: i128, status: &mut FpStatus) -> u64 {
        self.round(
            Finite {
                negative: value < 0,
                significand: value.unsigned_abs(),
                exponent: 0,
            },
            false,
            status,
        )
    }

    pub fn convert(self, raw: u64, dest: Self, status: &mut FpStatus) -> u64 {
        let abs = self.magnitude(raw);
        if abs > self.inf {
            if self.signaling(raw) {
                status.flags |= USR_FPINVF;
            }
            return dest.nan();
        }
        if abs == self.inf {
            return dest.sign_bit(raw & self.sign != 0) | dest.inf;
        }
        dest.round(self.finite(raw), false, status)
    }

    pub fn to_integer(
        self,
        raw: u64,
        bits: u32,
        signed: bool,
        chop: bool,
        status: &mut FpStatus,
    ) -> u64 {
        let abs = self.magnitude(raw);
        let mask = (1u128 << bits) - 1;
        if abs > self.inf {
            status.flags |= USR_FPINVF;
            return mask as u64;
        }
        let negative = raw & self.sign != 0;
        if negative && !signed && abs != 0 {
            status.flags |= USR_FPINVF;
            return 0;
        }
        let limit = if signed {
            (1u128 << (bits - 1)) - u128::from(!negative)
        } else {
            mask
        };
        let value = self.finite(raw);
        let (magnitude, inexact) = if abs == self.inf || value.exponent >= 64 {
            (limit + 1, false)
        } else if value.exponent >= 0 {
            (value.significand << value.exponent, false)
        } else {
            let mode = if chop {
                Rounding::TowardZero
            } else {
                status.mode
            };
            mode.shift(negative, value.significand, -value.exponent as u32, false)
        };
        // Invalid conversion saturates and suppresses a new inexact flag.
        let result = if magnitude > limit {
            status.flags |= USR_FPINVF;
            limit
        } else {
            if inexact {
                status.flags |= USR_FPINPF;
            }
            magnitude
        };
        let encoded = if negative {
            result.wrapping_neg()
        } else {
            result
        };
        (encoded & mask) as u64
    }
}
