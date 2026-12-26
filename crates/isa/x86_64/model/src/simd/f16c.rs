//! Integer-bit conversions shared by direct x86 execution and Intel HVF MMIO.

const MXCSR_STATUS_MASK: u32 = 0x3f;
const MXCSR_INVALID: u32 = 1 << 0;
const MXCSR_DENORMAL: u32 = 1 << 1;
const MXCSR_OVERFLOW: u32 = 1 << 3;
const MXCSR_UNDERFLOW: u32 = 1 << 4;
const MXCSR_PRECISION: u32 = 1 << 5;
const MXCSR_DAZ: u32 = 1 << 6;
const MXCSR_UNDERFLOW_MASK: u32 = 1 << 11;

pub fn widen(bits: u16) -> (u32, u32) {
    (
        f16_to_f32_bits(bits),
        u32::from(f16_is_snan(bits)) * MXCSR_INVALID,
    )
}

pub fn rounding(control: u8, mxcsr: u32) -> u8 {
    if control & 4 != 0 {
        ((mxcsr >> 13) & 3) as u8
    } else {
        control & 3
    }
}

pub fn unmasked(status: u32, mxcsr: u32) -> bool {
    status & !((mxcsr >> 7) & MXCSR_STATUS_MASK) != 0
}

#[inline]
fn f16_is_snan(bits: u16) -> bool {
    bits & 0x7C00 == 0x7C00 && bits & 0x03FF != 0 && bits & 0x0200 == 0
}

fn f16_to_f32_bits(bits: u16) -> u32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = (bits & 0x03ff) as u32;

    match exp {
        0 => {
            if frac == 0 {
                sign
            } else {
                let mut mant = frac;
                let mut unbiased_exp = -14i32;
                while (mant & 0x0400) == 0 {
                    mant <<= 1;
                    unbiased_exp -= 1;
                }
                mant &= 0x03ff;
                sign | (((unbiased_exp + 127) as u32) << 23) | (mant << 13)
            }
        }
        0x1f => {
            if frac == 0 {
                sign | 0x7f80_0000
            } else {
                sign | 0x7f80_0000 | 0x0040_0000 | (frac << 13)
            }
        }
        _ => sign | ((((exp as i32) - 15 + 127) as u32) << 23) | (frac << 13),
    }
}

fn f16_round_increment(
    negative: bool,
    base: u32,
    remainder: u32,
    shift: u32,
    rounding: u8,
) -> bool {
    if remainder == 0 {
        return false;
    }
    match rounding & 0x03 {
        0 => {
            let half = 1u32 << (shift - 1);
            remainder > half || (remainder == half && (base & 1) != 0)
        }
        1 => negative,
        2 => !negative,
        _ => false,
    }
}

fn f16_overflow_bits(sign: u32, negative: bool, rounding: u8) -> u16 {
    let round_to_infinity = match rounding & 0x03 {
        0 => true,
        1 => negative,
        2 => !negative,
        _ => false,
    };
    if round_to_infinity {
        (sign | 0x7c00) as u16
    } else {
        (sign | 0x7bff) as u16
    }
}

#[derive(Clone, Copy)]
pub struct F16Conversion {
    pub bits: u16,
    pub status: u32,
}

pub fn narrow(bits: u32, rounding: u8, mxcsr: u32) -> F16Conversion {
    let sign = (bits >> 16) & 0x8000;
    let negative = sign != 0;
    let abs = bits & 0x7fff_ffff;
    let exp = (abs >> 23) as i32;
    let mant = abs & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return F16Conversion {
                bits: (sign | 0x7c00) as u16,
                status: 0,
            };
        }
        let payload = (mant >> 13) | 0x0200;
        return F16Conversion {
            bits: (sign | 0x7c00 | payload) as u16,
            status: u32::from(mant & 0x0040_0000 == 0) * MXCSR_INVALID,
        };
    }

    if exp == 0 && mant == 0 {
        return F16Conversion {
            bits: sign as u16,
            status: 0,
        };
    }
    if exp == 0 && mxcsr & MXCSR_DAZ != 0 {
        return F16Conversion {
            bits: sign as u16,
            status: 0,
        };
    }

    let mut status = if exp == 0 { MXCSR_DENORMAL } else { 0 };
    if abs < 0x3300_0000 {
        let increment =
            matches!(rounding & 0x03, 1 if negative) || matches!(rounding & 0x03, 2 if !negative);
        status |= MXCSR_UNDERFLOW | MXCSR_PRECISION;
        return F16Conversion {
            bits: (sign | u32::from(increment)) as u16,
            status,
        };
    }

    if abs < 0x3880_0000 {
        let mant24 = mant | 0x0080_0000;
        let shift = (126 - exp) as u32;
        let mut half_mant = mant24 >> shift;
        let remainder = mant24 & ((1u32 << shift) - 1);
        if f16_round_increment(negative, half_mant, remainder, shift, rounding) {
            half_mant += 1;
        }
        let inexact = remainder != 0;
        if inexact {
            status |= MXCSR_PRECISION;
        }
        // The exponent has no limit for this decision (Intel SDM Vol. 1,
        // 4.9.1.5), so a tiny number can still round to the least normal one.
        let significand = mant24 >> 13;
        let rest = mant24 & 0x1fff;
        let reaches_normal = exp == 112
            && significand == 0x07ff
            && f16_round_increment(negative, significand, rest, 13, rounding);
        if !reaches_normal && (mxcsr & MXCSR_UNDERFLOW_MASK == 0 || inexact) {
            status |= MXCSR_UNDERFLOW;
        }
        return F16Conversion {
            bits: (sign | half_mant) as u16,
            status,
        };
    }

    let mut half = (abs - 0x3800_0000) >> 13;
    let remainder = abs & 0x1fff;
    if f16_round_increment(negative, half, remainder, 13, rounding) {
        half += 1;
    }

    if half >= 0x7c00 {
        F16Conversion {
            bits: f16_overflow_bits(sign, negative, rounding),
            status: status | MXCSR_OVERFLOW | MXCSR_PRECISION,
        }
    } else {
        if remainder != 0 {
            status |= MXCSR_PRECISION;
        }
        F16Conversion {
            bits: (sign | half) as u16,
            status,
        }
    }
}
